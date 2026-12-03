"""Closed-loop episode: differential-drive robot, front camera, 2-D LiDAR, VLM at every decision node.

Rates (config): physics 60 Hz (unicycle integration, acceleration limits), control 20 Hz (path
following, speed profile, safe-stop rule), camera and LiDAR 10 Hz. The robot follows the route it knows
so far; at each decision node the query is sent at the first camera frame after the trigger point
(the node's D_safe, else config D_safe, before its decision boundary) with the last n_img frames
at the node's input size (scenario `workload`, else config camera / vlm.n_txt), and only one query runs at a
time (a node right after another one is queried as soon as the previous answer is in). The answer is
LEFT / RIGHT / STRAIGHT (extends the route) or STOP (the robot stops; episode ends).
With vlm.follow = truth (config) the robot takes the correct action whatever the VLM answered: the request,
its timing and its energy stay real and the answer is still logged and scored, but every policy drives the
same path (comparing policies on hardware without the VLM's accuracy noise).

Two timing modes:
    event (default)  sim time; the answer arrives at t_send + measured latency. Fast, deterministic.
                     pace=True paces it to the wall clock (for display); time spent inside a blocking VLM
                     query (e.g. a local model) is not counted, so sim timing stays the measured one.
    realtime         wall-clock paced at config rtf; the VLM (render + query) runs in a parallel thread,
                     so its real latency on the Jetson decides when the robot learns the answer.

viewer (optional, e.g. env_hil.isaac_view.IsaacViewer): viewer.capture(t, x, y, th) returns the camera
image at each camera tick (replaces the ray-cast camera); viewer.update(t, x, y, th, v, info) is called
after every physics step and returns False to abort (window closed).
"""
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from env_hil.camera import render
from env_hil.config import image_size
from env_hil.lidar import Footprint, Lidar
from env_hil.robot import DiffDrive, pure_pursuit
from env_hil.scenario import STOP, Polyline


@dataclass
class Query:
    node: str
    truth: str
    t_send: float
    latency: float = np.nan
    answer: str | None = None
    energy: float = 0.0
    text: str = ""
    point: tuple = ()           # DVFS point (cpu, gpu) of the request
    v_plan: float = np.nan      # cruise speed chosen for the segment of this decision
    meta: dict = field(default_factory=dict)   # backend extras (remote: board_s, overhead_s)


@dataclass
class Episode:
    scenario: str
    outcome: str            # success | wrong_goal | stopped | no_decision | collision | timeout | aborted
    v: float
    D_safe: float
    goal: str | None
    queries: list
    braked: bool            # had to brake for a late answer at least once
    t_total: float
    dist: float
    e_req: float            # VLM requests [J]
    e_idle: float           # board idle over the rest of the episode [J]
    e_mech: float           # motors [J]
    min_gap: float          # closest approach to a decision boundary before its answer [m]
    min_clear: float        # smallest LiDAR range [m]
    rtf: float              # achieved real-time factor (realtime mode), else nan
    traj: dict = field(repr=False, default_factory=dict)
    n_brake: int = 0        # brakings for a late answer
    t_stop: float = 0.0     # time standing still waiting for an answer [s]

    @property
    def e_comp(self):
        return self.e_req + self.e_idle

    @property
    def e_total(self):
        return self.e_comp + self.e_mech

    @property
    def j_per_m(self):
        return self.e_total / max(self.dist, 1e-6)

    @property
    def latency(self):
        return float(np.nanmean([q.latency for q in self.queries])) if self.queries else np.nan


def run_episode(scn, cfg, vlm, realtime=False, t_max=None, viewer=None, pace=False, policy=None):
    """policy (env_hil.policy.ClosedLoopPolicy): before every decision segment it sets the VLM's DVFS point
    and the cruise speed; None keeps config speed and the backend's point."""
    rb = DiffDrive.from_cfg(cfg["robot"])
    if t_max is None:                                # long generated routes: scale with the route length
        t_max = max(300.0, 120.0 + scn.route_to().length / 0.3)
    v_cruise, D = float(cfg["speed"]), float(cfg["D_safe"])
    follow_truth = cfg["vlm"].get("follow", "vlm") == "truth"
    cam, rates = cfg["camera"], cfg["rates"]
    W, H = image_size(cfg)
    dt = 1.0 / rates["physics_hz"]
    n_ctrl = max(1, round(rates["physics_hz"] / rates["control_hz"]))
    n_cam = max(1, round(rates["physics_hz"] / cam["hz"]))
    n_lid = max(1, round(rates["physics_hz"] / cfg["lidar"]["hz"]))
    lidar = Lidar(scn, cfg["lidar"]["beams"], cfg["lidar"]["range"], cfg["lidar"]["height"])
    foot = Footprint(scn, rb.radius)

    # known route: start + root path; pieces carry the speed limit of their node
    path = Polyline([scn.start] + scn.root.path)
    limits = [(0.0, path.length, scn.root.v_max)]
    node = scn.root                                  # current node (decision pending unless leaf)
    s_bound = path.length - node.boundary if not node.is_leaf else np.inf

    def plan(n, D_avail=None, t_now=0.0):
        if policy is None or n.is_leaf:
            return v_cruise
        pt, v = policy.decide(scn, n, D_avail)
        vlm.set_point(*pt)
        plans.append((t_now, pt, v))
        return float(v)

    plans = []
    e_idle = 0.0
    v_cruise = plan(node)
    x, y = scn.start
    th, vel, kappa = scn.start_heading, 0.0, 0.0
    s, k, t = 0.0, 0, 0.0
    cmds = deque([(0.0, 0.0, 0.0)])                  # (t_apply, v_cmd, kappa)
    n_img_max = max([int(cam["n_img"])] + [scn.workload_of(n, cfg)[1] for n in scn.decision_nodes()])
    frames = deque(maxlen=n_img_max)                 # (t, x, y, th, image or None) at camera ticks
    queries, pending, thread_box = [], None, {}
    braking = braked = stop_req = failed = collided = False
    n_brake, t_stop = 0, 0.0
    min_gap, min_clear = np.inf, np.inf
    e_mech = dist = 0.0
    T, X, Y, V = [], [], [], []
    wall0 = time.monotonic()

    def frames_for(fr, W=W, H=H):
        out = []
        for _, fx, fy, fth, im in fr:
            if im is None:
                im = render(scn, (fx, fy), fth, W, H, cam["fov_deg"], cam["height"])
            elif im.shape[:2] != (H, W):                 # viewer renders at the config size
                from PIL import Image
                im = np.asarray(Image.fromarray(im).resize((W, H), Image.BILINEAR))
            out.append(im)
        return out

    def node_D(n):
        return scn.D_of(n, D)

    aborted = False

    while t < t_max:
        # ---- sensors ----------------------------------------------------------------------------
        if k % n_cam == 0:
            frames.append((t, x, y, th, viewer.capture(t, x, y, th) if viewer is not None else None))
            if (not node.is_leaf and pending is None and not (stop_req or failed)
                    and s >= s_bound - node_D(node)):
                res, n_img, n_txt = scn.workload_of(node, cfg)
                Wn, Hn = res, res * 3 // 4
                if hasattr(vlm, "set_workload"):
                    vlm.set_workload((Wn, Hn), n_img, n_txt)
                fr = list(frames)[-n_img:]
                fr = [fr[0]] * (n_img - len(fr)) + fr                   # pad at the start of the run
                q = Query(node.id, scn.truth(node), t, point=tuple(getattr(vlm, "point", ())),
                          v_plan=v_cruise)
                queries.append(q)
                if realtime:
                    def work(fr=fr, n=node, Wn=Wn, Hn=Hn):
                        t0 = time.monotonic()
                        r = vlm.query(scn, n, frames_for(fr, Wn, Hn))
                        if getattr(vlm, "simulated", False):           # trace: wait out the measured latency
                            time.sleep(max(0.0, r.latency_s - (time.monotonic() - t0)))
                        thread_box["res"] = r
                    thread_box.clear()
                    th_ = threading.Thread(target=work, daemon=True)
                    th_.start()
                    pending = (q, node, th_)
                else:
                    w0 = time.monotonic()
                    r = vlm.query(scn, node, frames_for(fr, Wn, Hn))
                    if pace:                                   # sim time stands still during the query
                        wall0 += time.monotonic() - w0
                    pending = (q, node, t + r.latency_s, r)
        if k % n_lid == 0:
            min_clear = min(min_clear, float(lidar.scan(x, y, th).min()))

        # ---- answer -------------------------------------------------------------------------------
        if pending is not None:
            done = (not pending[2].is_alive()) if realtime else t >= pending[2]
            if done:
                q, n = pending[0], pending[1]
                r = thread_box["res"] if realtime else pending[3]
                q.latency = (t - q.t_send) if realtime else r.latency_s
                q.answer, q.energy, q.text, q.meta = r.answer, r.energy_j, r.text, dict(r.meta)
                pending = None
                act = q.truth if follow_truth else r.answer     # truth: same path for every policy
                if act is None or (act != STOP and act not in n.actions):
                    failed = True
                elif act == STOP:
                    stop_req = True
                else:
                    child = n.actions[act]
                    s0 = path.length
                    path = path.extend(child.path)
                    limits.append((s0, path.length, child.v_max))
                    node = child
                    s_bound = path.length - node.boundary if not node.is_leaf else np.inf
                    braking = False
                    v_cruise = plan(node, s_bound - s, t)

        # ---- control (20 Hz) -------------------------------------------------------------------------
        if k % n_ctrl == 0:
            s = path.project(np.array([x, y]), s)
            undecided = not node.is_leaf
            if undecided:
                gap = s_bound - s
                min_gap = min(min_gap, gap)
                if not braking and gap <= rb.stop_dist(vel):
                    braking = True                       # late answer: stop short of the boundary
                    n_brake += vel > 0
            v_lim = v_cruise
            for s0, s1, vm in limits:                    # speed limits, approached at a_max
                if np.isfinite(vm) and s < s1:
                    v_lim = min(v_lim, np.sqrt(vm ** 2 + 2 * rb.a * max(s0 - s, 0.0)))
            for sc, ang in path.corners():               # slow down for corners ahead
                if sc > s - 0.3:
                    v_lim = min(v_lim, np.sqrt(rb.corner_speed(ang) ** 2 + 2 * rb.a * max(sc - s, 0.0)))
            if node.is_leaf:                             # stop at the goal
                v_lim = min(v_lim, np.sqrt(2 * rb.a * max(path.length - s - 0.05, 0.0)))
            if braking or stop_req or failed:
                v_lim = 0.0
            kap = pure_pursuit(path, s, x, y, th, vel)
            if abs(kap) > 1e-6:
                v_lim = min(v_lim, np.sqrt(rb.a_lat_max / abs(kap)))
            v_lim = rb.wheel_limit(v_lim, kap)
            cmds.append((t + rb.t_act, v_lim, kap))
            braked |= braking and vel > 0
            if foot.collides(x, y):
                collided = True

        # ---- physics (60 Hz) ---------------------------------------------------------------------------
        while len(cmds) > 1 and cmds[1][0] <= t:
            cmds.popleft()
        _, v_cmd, kappa = cmds[0]
        vel = min(vel + rb.a * dt, v_cmd) if v_cmd > vel else max(vel - rb.a * dt, v_cmd)
        om = vel * kappa
        x += vel * np.cos(th) * dt
        y += vel * np.sin(th) * dt
        th += om * dt
        e_mech += rb.p_mech(vel) * dt
        if braking and vel < 1e-3 and pending is not None:
            t_stop += dt
        if pending is None:                            # board idle at the current DVFS point
            e_idle += vlm.p_idle * dt
        dist += vel * dt
        t += dt
        k += 1
        T.append(t), X.append(x), Y.append(y), V.append(vel)

        if viewer is not None:
            info = dict(node=None if node.is_leaf else node.id, goal=node.goal if node.is_leaf else None,
                        gap=(s_bound - s) if not node.is_leaf else np.nan, braking=braking or stop_req or failed,
                        pending=pending[0] if pending is not None else None, queries=queries,
                        e_mech=e_mech, e_req=sum(q_.energy for q_ in queries), dist=dist)
            if viewer.update(t, x, y, th, vel, info) is False:
                aborted = True
                break
        if collided:
            break
        if vel < 1e-3 and v_cmd == 0.0 and (node.is_leaf and s >= path.length - 0.2 or stop_req or failed) \
                and pending is None:
            break
        if realtime or pace:
            ahead = wall0 + t / cfg["rtf"] - time.monotonic()
            if ahead > 0:
                time.sleep(ahead)

    if aborted:
        outcome = "aborted"
    elif collided:
        outcome = "collision"
    elif t >= t_max:
        outcome = "timeout"
    elif failed:
        outcome = "no_decision"
    elif stop_req:
        outcome = "stopped"
    else:
        outcome = "success" if node.goal == scn.target else "wrong_goal"
    e_req = sum(q.energy for q in queries)
    rtf = t / (time.monotonic() - wall0) if (realtime or pace) else np.nan
    return Episode(scn.name, outcome, float(cfg["speed"]) if policy is None else float(np.mean([p[2] for p in plans]))
                   if plans else v_cruise, D, node.goal if node.is_leaf else None, queries, braked, t,
                   dist, e_req, e_idle, e_mech, min_gap, min_clear, rtf,
                   dict(t=np.array(T), x=np.array(X), y=np.array(Y), v=np.array(V),
                        q=[(q.t_send, q.t_send + q.latency, q.answer) for q in queries],
                        plans=[(tp, pt[1], v) for tp, pt, v in plans]), n_brake=int(n_brake), t_stop=float(t_stop))
