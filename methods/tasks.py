"""Task models of EnVE: environment -> (VLM workload, staleness budget) for the three tasks, and the unified
inference-cycle energy model.

Inference cycle (all tasks). One VLM request is in flight at a time; a request is triggered every T_c >= L
seconds (T_c = L: back-to-back). The answer of the request triggered at t0 arrives at t0 + L and is used until
the next answer arrives at t0 + T_c + L, so the information the robot acts on is up to
    A = T_c + L                                         (age of the newest answer, worst case)
old. Each task turns its environment e and motion decision m into a staleness budget tau(e, m): the task stays
valid while A <= tau. Decisions per cycle: GPU clock of the request f and of the idle gap f_idle (CPU clock
fixed; switching takes milliseconds), motion m (speed v for T1 / T2, following distance d for T3: the robot's
speed is the target's there), and T_c. Energy per cycle and objective (energy per unit of task progress,
rho(m) = progress per second):
    E_cyc = E_req(f, w) + P_idle(f_idle) (T_c - L(f, w)) + P_mech(m) T_c
    J     = E_cyc / (rho(m) T_c),          s.t.  L + T_c <= tau(e, m),  T_c >= L
On the Orin NX E_req falls monotonically with f for every measured VLM / input (race-to-idle), and P_idle rises
with f, so the clock pair that matters is (fast request, slow idle); the solver still enumerates both.
J falls with T_c (E_req is shared by more progress), so the best trigger takes all the slack:
    T_c* = tau(e, m) - L      (feasible iff 2 L <= tau)
Stop-and-look (T1 / T2, tasks whose robot may stand still): drive the whole budget distance D' = v tau(e, v)
at speed v, stop, query, wait for the answer, repeat. Per cycle: one request, progress D', time D'/v + L:
    J_sl = [E_req + P_idle(f_idle) D'/v + P_mech(v) D'/v + c0 L + k_a v^2] / D'
(the board runs the request while the robot stands; c0 = P_mech(0); k_a v^2 = the DARO acceleration term over the
braking and re-acceleration ramps, 2 x k_a v^2 / 2). P_mech is the DARO motor model (methods/loco.py). It uses all of D' per
request (smooth motion only D' - v L) and its speed is not capped by the latency, so it wins when L is long
against D'. A trigger between the two (drive on, stop only if the answer is late) has a linear-fractional cost
in the trigger point, so one of the two extremes is optimal: the solver enumerates mode x f x m
(methods.task_policies.solve_task).

Tasks (workload w = (input, N_out): input = image size x images x text tokens, one of the measured inputs):

T1 Vision-Language Navigation (VLN): instruction + recent frames -> local waypoints (N_out ~ 8 waypoints).
    environment: effective trajectory distance D_traj (how far the predicted waypoints stay valid: long in a
    corridor, short in clutter / crowds) and history need (frames per query: more at junctions / doors).
    tau(v) = (D_traj - d_stop(v)) / v,   d_stop = v t_act + v^2 / 2a + margin;   rho = v.
T2 Semantic Inspection: preset route, judge equipment / environment anomalies in view.
    environment: items in view k (semantic complexity: N_out = n0 + n_item k, high resolution for gauges),
    visibility range R_vis (lighting, item size). An item must be judged before the robot passes the point
    R_min before it where it can still stop to inspect closer:
    tau(v) = (R_vis - R_min - d_stop(v)) / v;   rho = v.
    An anomaly stops the robot for a detailed query (stationary: E_req(f) + c0 L(f), method stationary_clock).
T3 Dynamic Object Following: find and keep following a language-described moving target. A 2-4B VLM answers
    in seconds, far slower than a walking person moves, so the robot steers with a camera-rate box tracker
    (CPU, its power is in P_idle) and the VLM (re-)identifies the described target among the candidates: it
    must re-verify before the tracker can drift to a distractor.
    environment: target class (speed u, speed fluctuation: acceleration std sigma_a with correlation time
    T_corr, height h_t), distractors k, identity holding time of the tracker tau_0 (open space; occlusions
    shorten it). N_out = n0 + n_cand k; pixels on the target needed by the VLM p_req = p_min + p_cand k.
    motion decision: following distance d >= d_stop(u). Identity budget: the tracker holds the identity
        tau(d) = tau_0 / (1 + beta k) * min(1, p_cam(d) / p_ref),   p_cam = h_t F_cam / d
    (fewer camera pixels on a farther target -> weaker tracker). Resolution: the VLM image must give the target
    p_req pixels: h_t (W / (2 tan(fov/2))) / d >= p_req -> smallest measured width W that does (farther ->
    larger image -> longer L). Motion: v = u plus the acceleration the robot copies from the target, low-passed
    by the headway T_f = d / u: sigma_r = sigma_a / sqrt(1 + T_f / T_corr); the DARO acceleration term k_a |a| v
    with E|a| = sigma_r sqrt(2 / pi) adds P_acc = k_a u sigma_r sqrt(2 / pi) (inside DARO's thermal factor). So a farther target is cheaper to drive behind and dearer to see.
    rho = u (metres of the target's path followed).
"""
from dataclasses import dataclass, field, replace

import numpy as np

from methods.loco import DARO, DaroMotor

RES = ((224, 168), (336, 252), (448, 336), (672, 504))       # measured image sizes (exps/vlm_bench.py)


def inp_key(res, n_img, n_txt):
    return f"{res[0]}x{res[1]} x{n_img} t{n_txt}"


@dataclass(frozen=True)
class Work:
    inp: str        # measured input key, e.g. "448x336 x1 t128"
    n_out: int      # output tokens until the answer is usable


# ---------------------------------------------------------------------------------------------------------
# environments (one per zone / segment; the simulator switches them along the route or over time)
# ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class VLNEnv:
    name: str = "corridor"
    D_traj: float = 7.0         # effective trajectory distance of a plan [m]
    n_img: int = 1              # frames per query (history need; without an accuracy model)
    obj_px: float = 80.0        # size of the landmark the instruction refers to [px at the 1344 px base width]
    k: int = 1                  # similar landmarks (distractors)
    hist: bool = False          # the decision needs motion history (approach probe: several frames)


@dataclass(frozen=True)
class InspEnv:
    name: str = "bay"
    k: int = 2                  # items in view
    R_vis: float = 6.0          # range at which an item / anomaly can be judged [m]
    res: tuple = (672, 504)     # image size needed for the details (gauges, labels)
    p_anom: float = 0.05        # probability that an item is anomalous
    r1: float = 120.0           # gauge / hazard size at 1 m [px at the 1344 px base width] (dim light: smaller)


@dataclass(frozen=True)
class FollowEnv:
    name: str = "person"
    u: float = 1.2              # target speed [m/s]
    sigma_a: float = 0.3        # target acceleration std [m/s^2]
    T_corr: float = 2.0         # its correlation time [s]
    h_t: float = 1.7            # target height [m]
    k: int = 0                  # distractors in view
    tau_0: float = 12.0         # tracker identity holding time without distractors [s]


# ---------------------------------------------------------------------------------------------------------
# tasks
# ---------------------------------------------------------------------------------------------------------
@dataclass
class Task:
    """Common interface. motions(): candidate motion decisions; tau(env, m); work(env, m) -> Work;
    v(env, m): robot speed; rho(env, m): progress per second."""
    name: str = "task"
    can_stop: bool = True       # the robot may stand still between answers (stop-and-look mode)
    t_act: float = 0.05
    a: float = 2.0
    margin: float = 0.3
    acc: object = None          # methods.accuracy.AccModel of the VLM: workload decision + answer errors
    A_req: float = 0.9          # required accuracy of an answer
    A_margin: float = 0.03      # if the VLM never reaches A_req: require its best accuracy minus this
    worst: object = None        # worst-case environment
    fixed: object = None        # fixed workload of the workload-unaware policies (set_static_work)

    def d_stop(self, v):
        return v * self.t_act + v ** 2 / (2 * self.a) + self.margin

    def A_eff(self, best):
        return min(self.A_req, best - self.A_margin)

    def j_factor(self, env, m, w):
        """Energy per progress is divided by the probability that an answer is usable (1 if not modelled)."""
        return 1.0

    def accuracy(self, env, m, w, dist=None):
        return 1.0

    def work(self, env, m):
        """Workload of the workload-unaware policies: with an accuracy model the fixed workload (self.fixed,
        set by methods.task_policies.set_static_work: the best single workload for the scenario mix), else the
        environment's nominal workload (self.nominal_work)."""
        if self.acc is None or self.fixed is None:
            return self.nominal_work(env, m)
        return replace(self.fixed, n_out=self.n_out_of(env))

    def works(self, env, m):
        """Candidate workloads of the workload-aware policies (accuracy requirement met)."""
        return [self.work(env, m)] if self.acc is None else self.candidates(env, m)


@dataclass
class VLN(Task):
    name: str = "VLN"
    res: tuple = (336, 252)
    n_txt: int = 128            # instruction + output format
    n_out: int = 16             # 5 waypoints as integer (dx, dy) in decimetres, ~3 tokens each
    v_grid: tuple = tuple(np.round(np.arange(0.3, 2.0001, 0.05), 3))

    def motions(self, env):
        return self.v_grid

    def v(self, env, m):
        return m

    def rho(self, env, m):
        return m

    def tau(self, env, m, w=None):
        return (env.D_traj - self.d_stop(m)) / m

    def nominal_work(self, env, m):
        return Work(inp_key(self.res, env.n_img, self.n_txt), self.n_out)

    def n_out_of(self, env):
        return self.n_out

    def accuracy(self, env, m, w, dist=None):
        if self.acc is None:
            return 1.0
        W, n = _parse(w.inp)
        a = self.acc.a("vln", env.obj_px * W / 1344, env.k)
        return a * (self.acc.hist("approach", n, W) if env.hist else 1.0)

    def j_factor(self, env, m, w):
        return 1.0 / max(self.accuracy(env, m, w), 1e-3)

    def _all(self):
        return [Work(inp_key(r, n, self.n_txt), self.n_out) for r in RES for n in N_IMG]

    def candidates(self, env, m):
        """Every input: a wrong plan only costs a replan, which j_factor (1 / accuracy) prices in."""
        return self._all()



@dataclass
class Inspection(Task):
    name: str = "Inspection"
    R_min: float = 1.0          # closest useful inspection distance [m]
    n_txt: int = 128            # checklist prompt
    n0: int = 8                 # "no anomaly" answer
    n_item: int = 12            # per item in view: id + state
    detail: Work = Work("672x504 x2 t128", 64)    # stationary detailed query on an anomaly
    v_grid: tuple = tuple(np.round(np.arange(0.3, 2.0001, 0.05), 3))

    def motions(self, env):
        return self.v_grid

    def v(self, env, m):
        return m

    def rho(self, env, m):
        return m

    def R_eff(self, env, w):
        """Range at which items are judged with the required accuracy (resolution-dependent); the line of
        sight env.R_vis caps it. Without an accuracy model: env.R_vis."""
        if self.acc is None or w is None:
            return env.R_vis
        W, _ = _parse(w.inp)
        kf = max(env.k, 1)                     # empty zone: floor hazards, one at a time
        p = self.acc.p_req("insp", kf, self.A_eff(self.acc.best("insp", kf)))
        # floor: an item can always be judged from close up (with the accuracy there; no deadlock)
        return max(min(env.R_vis, env.r1 * W / 1344 / p), self.R_min + 0.3)

    def tau(self, env, m, w=None):
        return (self.R_eff(env, w) - self.R_min - self.d_stop(m)) / m

    def nominal_work(self, env, m):
        return Work(inp_key(env.res, 1, self.n_txt), self.n_out_of(env))

    def n_out_of(self, env):
        return self.n0 + self.n_item * env.k

    def accuracy(self, env, m, w, dist=None):
        """Probability of a correct judgment of an item at distance dist [m]."""
        if self.acc is None:
            return 1.0
        W, _ = _parse(w.inp)
        return self.acc.a("insp", env.r1 / max(dist, 0.1) * W / 1344, max(env.k, 1))

    def candidates(self, env, m):
        return [Work(inp_key(r, 1, self.n_txt), self.n_out_of(env)) for r in RES]

    def _all(self):
        return [Work(inp_key(r, 1, self.n_txt), 0) for r in RES]


@dataclass
class Following(Task):
    name: str = "Following"
    can_stop: bool = False
    fov_deg: float = 90.0
    cam_w: int = 640            # tracker camera width [px]
    d_max: float = 6.0          # farthest before the target counts as lost [m]
    beta: float = 0.4           # identity holding time lost per distractor (relative)
    p_ref: float = 120.0        # camera pixels on the target for a full-strength tracker
    n_txt: int = 128            # target description + output format
    n0: int = 16                # bounding box + id
    n_cand: int = 6             # per distractor: compare / reject
    p_min: int = 32             # VLM image pixels on the target's height to recognise it
    p_cand: int = 8             # more per distractor (fine-grained attributes)
    d_grid: tuple = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)
    d_nom: float = 2.5          # following distance of the motion-unaware baselines

    def _half(self):
        return np.tan(np.radians(self.fov_deg) / 2)

    def motions(self, env):
        return tuple(d for d in self.d_grid if d >= self.d_stop(env.u))

    def v(self, env, m):
        return env.u

    def rho(self, env, m):
        return env.u

    def tau(self, env, m, w=None):
        p_cam = env.h_t * (self.cam_w / (2 * self._half())) / m
        return env.tau_0 / (1 + self.beta * env.k) * min(1.0, p_cam / self.p_ref)

    def sigma_r(self, env, m):
        return env.sigma_a / np.sqrt(1 + (m / env.u) / env.T_corr)

    def res(self, env, d):
        """Smallest measured image whose target height in pixels meets p_req; None if even 672 px fails."""
        p_req = self.p_min + self.p_cand * env.k
        for W, H in RES:
            if env.h_t * (W / (2 * self._half())) / d >= p_req:
                return (W, H)
        return None

    def nominal_work(self, env, m):
        r = self.res(env, m)
        return None if r is None else Work(inp_key(r, 1, self.n_txt), self.n_out_of(env))

    def n_out_of(self, env):
        return self.n0 + self.n_cand * env.k

    def px(self, env, d, W):
        """Target height in pixels of a W-wide VLM image at distance d."""
        return env.h_t * (W / (2 * self._half())) / d

    def accuracy(self, env, m, w, dist=None):
        """Probability that a verification picks the described target among the k distractors."""
        if self.acc is None:
            return 1.0
        W, _ = _parse(w.inp)
        return self.acc.a("follow", self.px(env, m, W), max(env.k, 1))

    def candidates(self, env, m):
        ws = [Work(inp_key(r, 1, self.n_txt), self.n_out_of(env)) for r in RES]
        A = self.A_eff(self.acc.best("follow", max(env.k, 1)))
        return [w for w in ws if self.accuracy(env, m, w) >= A - 1e-9]

    def _all(self):
        return [Work(inp_key(r, 1, self.n_txt), 0) for r in RES]


TASKS = {"vln": VLN, "inspection": Inspection, "following": Following}
N_IMG = (1, 2, 4)


def _parse(inp):
    """(width, frames) of an input key "WxH xN tT"."""
    r, n, _ = inp.split()
    return int(r.split("x")[0]), int(n[1:])


def _cost(w):
    W, n = _parse(w.inp)
    return W * W * n


# ---------------------------------------------------------------------------------------------------------
# cycle energy model
# ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Motor:
    """Drive power: the DARO motor model (methods/loco.py; user decision 2026-12-05). Coefficients are DARO's
    (illustrative, not calibrated on the target robot)."""
    model: DaroMotor = DARO

    def p(self, v, sigma_r=0.0, acc=None):
        """Drive power [W] at speed v: with acceleration acc, or with Gaussian speed fluctuations of acceleration
        std sigma_r (mean |a| = sigma_r sqrt(2 / pi))."""
        a = abs(acc) if acc is not None else sigma_r * np.sqrt(2 / np.pi)
        return float(self.model.p(v, a))

    @property
    def c0(self):
        """Standstill drive power [W] (DARO b0 with its thermal factor)."""
        return float(self.model.p(0.0))

    def stop_go(self, v):
        """Acceleration-term energy of braking from v to 0 and re-accelerating to v [J]."""
        return 2 * self.model.ramp_extra(0.0, v)


def p_motion(task, env, m, motor=Motor()):
    sr = task.sigma_r(env, m) if hasattr(task, "sigma_r") else 0.0
    return motor.p(task.v(env, m), sr)


def stoplook_J(L, E_req, p_idle, v, D, motor=Motor()):
    """Energy per metre of a stop-and-look cycle over budget distance D at speed v: (J, J_comp, J_mech)."""
    e_comp = E_req + p_idle * D / v
    e_mech = motor.p(v) * D / v + motor.c0 * L + motor.stop_go(v)
    return (e_comp + e_mech) / D, e_comp / D, e_mech / D


def cycle_J(L, E_req, p_idle, p_mot, rho, T_c):
    """Energy per unit progress of one cycle with period T_c (>= L): (J, J_comp, J_mech).
    p_idle: board power in the idle gap (at the idle clock); p_mot: motion power."""
    e_comp = E_req + p_idle * (T_c - L)
    e_mech = p_mot * T_c
    prog = rho * T_c
    return (e_comp + e_mech) / prog, e_comp / prog, e_mech / prog
