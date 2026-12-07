"""Closed-loop simulation of the three tasks (methods.tasks) with a policy (methods.task_policies) and the VLM's
measured latency / energy on the Jetson (data/vlm_matrix*.csv).

Time-stepped at dt (default 0.05 s). One VLM request is in flight at a time: at a trigger the policy decides
(request clock, idle clock, motion, T_c) from its estimate of the current environment (the nominal values of
the zone the robot is in: what EnVE's environment analysis reads from the last frame); the request's latency and
board energy are drawn from the measured repetitions of (clock, input) (latency / energy after N_out tokens:
utils.vlm_data.at_tokens). The board then idles at P_idle(idle clock) until the next trigger at
t0 + max(T_c, L) (B2B: at the answer). The true environment differs from the estimate by a log-normal factor
(env_noise) on the task's budget-defining quantity (D_traj, R_vis, tau_0).

Robot: speed command with acceleration limit a; motion power = the DARO motor model P(v, a) (methods/loco.py:
steady-speed polynomial + 1.5 |a| v acceleration term, steady-state winding thermal factor).
T1 VLN       the plan of the request triggered at s0 is valid to s0 + D_traj(true); the robot brakes so it stops
             margin before the end of its newest plan; stop = it had to stand still waiting for a plan.
T2 Inspection known items (map) at item spacing R_vis / k in a zone, anomalous with p_anom; unknown floor hazards
             at random positions. An item / hazard is judged by a request triggered while it was in view
             (x - R_vis <= s0 <= x - R_min). The robot never passes x - R_min of an unjudged known item (it waits);
             a hazard passed unjudged is a miss. An anomalous item: stop there, one detailed query at the policy's
             stationary clock (methods.tasks.Inspection.detail), then go on.
T3 Following the target's speed u + OU fluctuation (sigma_a, T_corr); the robot holds the gap d with a headway
             controller (time constant d / u) on the tracker's measurements. Identity: lost when the age of the
             newest verification exceeds tau(true); then the robot stops, runs a recovery query (largest image,
             highest clock) and catches up at v_max. Progress = metres of the target's path.

episode(task_name, policy, prof, raw, scenario, seed) -> dict of metrics (energy per progress J and its
compute / motion parts, stops / waits / misses / losses, queries, clocks, mean motion).
Scenario generators: vln_route, inspection_route, following_run (seeded); their zones, weights and lengths are in
env_hil/scenarios/tasks.yaml.
"""
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml

from methods.tasks import RES, FollowEnv, InspEnv, Motor, VLNEnv, Work, inp_key
from utils.vlm_data import MEASURED, at_tokens


# ---------------------------------------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------------------------------------
SCENARIOS = Path(__file__).resolve().parent / "scenarios/tasks.yaml"
SPEC = yaml.safe_load(SCENARIOS.read_text())


def _vln_env(n, z):
    return VLNEnv(n, float(z["D_traj"]), int(z["n_img"]), float(z.get("obj_px", 80)), int(z.get("k", 1)),
                  bool(z.get("hist", False)))


def _insp_env(n, z):
    return InspEnv(n, int(z["k"]), float(z["R_vis"]), tuple(z["res"]), float(z.get("p_anom", 0.0)),
                   float(z.get("r1", 120)))


def _follow_env(n, z, k=0):
    return FollowEnv(n, float(z["u"]), float(z["sigma_a"]), float(z["T_corr"]), float(z["h_t"]),
                     int(z.get("k", k)), float(SPEC["following"]["tau_0"]))


VLN_ZONES = {n: _vln_env(n, z) for n, z in SPEC["vln"]["zones"].items()}
INSP_ZONES = {n: _insp_env(n, z) for n, z in SPEC["inspection"]["zones"].items()}
TARGETS = {n: _follow_env(n, z) for n, z in SPEC["following"]["targets"].items()}


def scenario_mix(task_key):
    """[(env, weight)] of the environments a task's scenarios draw (T3: every target x distractor count)."""
    if task_key == "vln":
        return list(zip(VLN_ZONES.values(), _weights(SPEC["vln"])))
    if task_key == "inspection":
        return list(zip(INSP_ZONES.values(), _weights(SPEC["inspection"])))
    ks = SPEC["following"]["distractors"]
    return [(replace(t, k=int(k)), 1.0 / (len(TARGETS) * len(ks))) for t in TARGETS.values() for k in ks]
WORST = {"vln": _vln_env("worst", SPEC["vln"]["worst"]), "inspection": _insp_env("worst", SPEC["inspection"]["worst"]),
         "following": _follow_env("worst", SPEC["following"]["worst"])}


@dataclass
class Scenario:
    zones: list                 # [(start, end, env)]: metres (T1 / T2) or seconds (T3)
    length: float               # route length [m] or episode duration [s]
    items: list = field(default_factory=list)      # T2: [(x, anomalous, known)]
    name: str = ""


def _zones(rng, kinds, weights, length, lo, hi):
    out, x = [], 0.0
    while x < length:
        n = float(rng.uniform(lo, hi))
        out.append((x, min(x + n, length), kinds[rng.choice(len(kinds), p=weights)]))
        x += n
    return out


def _weights(spec):
    w = np.array([z["weight"] for z in spec["zones"].values()], float)
    return w / w.sum()


def vln_route(seed, length=None):
    sp = SPEC["vln"]
    rng = np.random.default_rng(seed)
    length = length or float(sp["route_m"])
    return Scenario(_zones(rng, list(VLN_ZONES.values()), _weights(sp), length, *sp["zone_len"]), length,
                    name=f"vln_{seed}")


def inspection_route(seed, length=None):
    sp = SPEC["inspection"]
    rng = np.random.default_rng(seed)
    length, hazard_every = length or float(sp["route_m"]), float(sp["hazard_every_m"])
    zones = _zones(rng, list(INSP_ZONES.values()), _weights(sp), length, *sp["zone_len"])
    items = []
    for a, b, e in zones:
        if e.k > 0:
            sp = e.R_vis / e.k
            for x in np.arange(a + sp / 2, b, sp):
                items.append((float(x), bool(rng.random() < e.p_anom), True))
    for x in rng.uniform(5, length, int(rng.poisson(length / hazard_every))):
        items.append((float(x), False, False))
    return Scenario(zones, length, sorted(items), name=f"insp_{seed}")


def following_run(seed, duration=None, target=None):
    sp = SPEC["following"]
    rng = np.random.default_rng(seed)
    duration = duration or float(sp["duration_s"])
    tgt = TARGETS[target or list(TARGETS)[seed % len(TARGETS)]]
    zones, t = [], 0.0
    while t < duration:
        n = float(rng.uniform(*sp["zone_len"]))
        k = int(rng.choice(sp["distractors"]))
        zones.append((t, min(t + n, duration), replace(tgt, name=f"{tgt.name}_k{k}", k=k)))
        t += n
    return Scenario(zones, duration, name=f"follow_{tgt.name}_{seed}")


def zone_at(sc, x):
    for a, b, e in sc.zones:
        if a <= x < b:
            return e
    return sc.zones[-1][2]


# ---------------------------------------------------------------------------------------------------------
# board: measured latency / energy samples
# ---------------------------------------------------------------------------------------------------------
class Board:
    def __init__(self, prof, raw, rng):
        self.prof, self.rng = prof, rng
        cpu = prof.cpu
        self.samples = {}
        for (c, g, inp), d in raw.groupby(["cpu", "gpu", "inp"]):
            if c in (cpu, 0):
                L = d[[f"tta_{n}" for n in MEASURED]].values / 1000
                E = d[[f"energy_{n}" for n in MEASURED]].values
                self.samples[(int(g), inp)] = (L, E)

    def request(self, point, w):
        """Sampled (latency [s], energy [J]) of a request with N_out = w.n_out at the request clocks."""
        L, E = self.samples[(int(point[1]), w.inp)]
        i = self.rng.integers(len(L))
        return (float(at_tokens(w.n_out, list(L[i]), MEASURED)), float(at_tokens(w.n_out, list(E[i]), MEASURED)))

    def p_idle(self, point):
        return self.prof.p_idle[int(point[1])]


# ---------------------------------------------------------------------------------------------------------
# episode
# ---------------------------------------------------------------------------------------------------------
@dataclass
class SimCfg:
    dt: float = 0.05
    a: float = 2.0              # acceleration / braking [m/s^2]
    v_max: float = 2.0          # robot speed limit (T3 catch-up) [m/s]
    env_noise: float = 0.15     # log-normal sigma of the true budget-defining quantity vs the estimate
    t_max: float = 3000.0       # safety stop of a run [s]


class _Acc:
    """Energy / event accounting."""

    def __init__(self, motor):
        self.motor = motor
        self.e_req = self.e_idle = self.e_mech = 0.0
        self.n_q = self.stops = self.misses = self.losses = self.inspections = 0
        self.errors = self.false_alarms = 0          # wrong answers (accuracy model), false anomaly alarms
        self.t_wait = 0.0
        self.clocks, self.motions, self.periods, self.modes, self.inputs = [], [], [], [], []

    def mech(self, v, acc, dt, sigma_r=0.0):
        m = self.motor
        self.e_mech += m.p(v, acc=acc) * dt


class _Runner:
    """Board timeline shared by the tasks: trigger -> request -> idle gap -> next trigger."""

    def __init__(self, policy, board, acc):
        self.pol, self.board, self.acc = policy, board, acc
        self.busy_until = 0.0         # end of the request in flight
        self.next_trigger = 0.0
        self.pending = None           # (t_answer, info) of the request in flight
        self.idle_point = (0, 0)
        self.blocked = False          # no scanning (T2 detailed query)
        self.dec = None

    def step(self, t, dt, estimate, on_trigger):
        """Advance the board by dt; returns the info of an answer that arrived in (t, t + dt] or None."""
        out = None
        if self.pending is not None and self.pending[0] <= t + dt:
            out = self.pending[1]
            self.pending = None
        if self.pending is None and not self.blocked and t + dt >= self.next_trigger:
            d = self.pol.decide(estimate())
            self.dec = d
            L, E = self.board.request(d.point, d.work)
            self.acc.e_req += E
            self.acc.n_q += 1
            self.acc.clocks.append(d.point[1])
            self.acc.motions.append(d.m)
            self.acc.periods.append(max(d.T_c or L, L))
            self.acc.modes.append(d.mode == "stoplook")
            self.acc.inputs.append(d.work.inp)
            info = on_trigger(t, d)
            self.pending = (t + L, info)
            self.busy_until = t + L
            self.next_trigger = np.inf if d.mode == "stoplook" else t + max(d.T_c or L, L)
            self.idle_point = d.idle
        # idle power whenever no request runs
        idle_dt = dt - min(dt, max(0.0, self.busy_until - t))
        self.acc.e_idle += self.board.p_idle(self.idle_point) * idle_dt
        return out

    @property
    def stoplook(self):
        return self.dec is not None and self.dec.mode == "stoplook"

    def kick(self, t):
        """Stop-and-look: trigger the next request now (the robot stands at the end of its plan / look)."""
        if self.pending is None and self.stoplook:
            self.next_trigger = min(self.next_trigger, t)

    def stationary_query(self, t, w):
        """Blocking query while standing still (T2 detail / T3 recovery): returns its latency."""
        p = self.pol.stationary_clock(w)
        L, E = self.board.request(p, w)
        self.acc.e_req += E
        self.acc.n_q += 1
        return L


def _drive(v, v_cmd, a, dt):
    nv = min(v_cmd, v + a * dt) if v_cmd > v else max(v_cmd, v - a * dt)
    return nv, (nv - v) / dt


def run_vln(task, pol, board, sc, rng, cfg=SimCfg(), motor=Motor()):
    acc, R = _Acc(motor), _Runner(pol, board, None)
    R.acc = acc
    s = v = t = 0.0
    s_end = 0.0                    # end of the newest valid plan
    v_set = 0.3
    stopped = True

    def on_trigger(t0, d):
        nonlocal v_set
        v_set = d.m
        e = zone_at(sc, s)
        if rng.random() >= task.accuracy(e, d.m, d.work):      # wrong plan: unusable, the robot replans
            acc.errors += 1
            return s
        return s + e.D_traj * float(np.exp(rng.normal(0, cfg.env_noise)))

    while s < sc.length and t < cfg.t_max:
        ans = R.step(t, cfg.dt, lambda: zone_at(sc, s), on_trigger)
        if ans is not None:
            s_end = max(s_end, ans)
        room = s_end - s - task.margin - v * task.t_act
        v_lim = np.sqrt(2 * cfg.a * max(room, 0.0))
        v, a_ = _drive(v, min(v_set, v_lim), cfg.a, cfg.dt)
        s += v * cfg.dt
        acc.mech(v, a_, cfg.dt)
        if v < 0.02 and room < 0.15:
            R.kick(t + cfg.dt)
        if v < 0.02:
            acc.t_wait += cfg.dt
            if not stopped and t > 1.0:
                acc.stops += 1
            stopped = True
        elif v > 0.1:
            stopped = False
        t += cfg.dt
    return acc, t, s


def run_inspection(task, pol, board, sc, rng, cfg=SimCfg(), motor=Motor()):
    acc, R = _Acc(motor), _Runner(pol, board, None)
    R.acc = acc
    s = v = t = 0.0
    v_set = 0.3
    judged = [False] * len(sc.items)
    noise = [float(np.exp(rng.normal(0, cfg.env_noise))) for _ in sc.items]
    stopped = True
    detail_until, inspecting = -1.0, None
    s_cov = 0.0                      # end of the newest look's coverage (stop-and-look stops there)

    def on_trigger(t0, d):
        nonlocal v_set
        v_set = d.m
        cov = s + task.R_eff(zone_at(sc, s), d.work) * float(np.exp(rng.normal(0, cfg.env_noise))) - task.R_min
        seen = [j for j, (x, _, _) in enumerate(sc.items)        # in view (0.1 m: the stop's creep)
                if not judged[j] and x - max(task.R_eff(zone_at(sc, x), d.work) * noise[j], task.R_min + 0.05)
                <= s <= x - task.R_min + 0.1]
        # each judgment is right with the accuracy at the item's distance
        ok = {j: rng.random() < task.accuracy(zone_at(sc, sc.items[j][0]), d.m, d.work, sc.items[j][0] - s)
              for j in seen}
        return cov, seen, ok

    while s < sc.length and t < cfg.t_max:
        if inspecting is not None and 0 <= detail_until <= t:     # detailed query done
            R.blocked, inspecting, detail_until = False, None, -1.0
            R.next_trigger = t
        ans = R.step(t, cfg.dt, lambda: zone_at(sc, s), on_trigger)
        if ans:
            s_cov = max(s_cov, ans[0])
            for j in ans[1]:
                judged[j] = True
                x, anom, known = sc.items[j]
                right = ans[2][j]
                if not right:
                    acc.errors += 1
                if (anom or not known) and not right:              # anomaly / hazard judged normal: missed
                    acc.misses += 1
                    continue
                if not known:
                    continue
                if (anom or not right) and inspecting is None:     # anomaly (or false alarm): inspect in detail
                    acc.false_alarms += int(not anom)
                    inspecting = j
                    R.blocked = True                               # no new scan until the detail is done
        # stop point: next unjudged known item (or the anomaly being inspected)
        stop_at = np.inf
        for j, (x, anom, known) in enumerate(sc.items):
            if x - task.R_min < s - 0.1:
                if not judged[j] and not known:            # unknown hazard passed unjudged
                    acc.misses += 1
                    judged[j] = True
                continue
            if known and (not judged[j] or j == inspecting):
                stop_at = x - task.R_min
                break
        if R.stoplook:
            stop_at = min(stop_at, s_cov - task.margin)
        room = stop_at - s - v * task.t_act
        v_lim = np.sqrt(2 * cfg.a * max(room, 0.0))
        v, a_ = _drive(v, min(v_set, v_lim), cfg.a, cfg.dt)
        s += v * cfg.dt
        acc.mech(v, a_, cfg.dt)
        if v < 0.02 and room < 0.15 and inspecting is None:
            R.kick(t + cfg.dt)
        if inspecting is not None and v < 0.02 and detail_until < t and R.pending is None:
            L = R.stationary_query(t, task.detail)
            detail_until = t + L
            R.busy_until = t + L
            acc.inspections += 1
        if v < 0.02:
            acc.t_wait += cfg.dt
            if not stopped and t > 1.0:
                acc.stops += 1
            stopped = True
        elif v > 0.1:
            stopped = False
        t += cfg.dt
    return acc, t, s


def run_following(task, pol, board, sc, rng, cfg=SimCfg(), motor=Motor()):
    acc, R = _Acc(motor), _Runner(pol, board, None)
    R.acc = acc
    t = 0.0
    e0 = zone_at(sc, 0.0)
    u_dev = 0.0                       # OU speed deviation of the target
    a_t = 0.0
    v = e0.u
    gap = d_set = 2.5
    t_verified = None                 # trigger time of the newest verification answer
    lost_until = -1.0
    tau_noise = float(np.exp(rng.normal(0, cfg.env_noise)))
    prog = 0.0
    wmax = Work(inp_key(RES[-1], 1, task.n_txt), task.n0 + task.n_cand * 3)

    def on_trigger(t0, d):
        nonlocal d_set
        d_set = d.m
        return t0, d.m, d.work

    def recover(t):
        L = R.stationary_query(t, wmax)
        acc.losses += 1
        return t + L

    lost_until = recover(0.0)         # initial acquisition
    R.busy_until = lost_until
    R.next_trigger = lost_until
    t_verified = lost_until
    while t < sc.length and t < cfg.t_max:
        e = zone_at(sc, t)
        # target: OU acceleration on its speed
        a_t += (-a_t / e.T_corr) * cfg.dt + e.sigma_a * np.sqrt(2 * cfg.dt / e.T_corr) * rng.normal()
        u_dev = float(np.clip(u_dev + a_t * cfg.dt, -0.6 * e.u, 0.6 * e.u))
        u = e.u + u_dev
        prog += u * cfg.dt
        if t < lost_until:                                # recovering: robot stands, target walks away
            v, a_ = _drive(v, 0.0, cfg.a, cfg.dt)
            R.blocked = True
        else:
            R.blocked = False
            ans = R.step(t, cfg.dt, lambda: zone_at(sc, t), on_trigger)
            if ans is not None:
                t_verified = ans[0]
                tau_noise = float(np.exp(rng.normal(0, cfg.env_noise)))
                if rng.random() >= task.accuracy(e, ans[1], ans[2]):     # wrong person verified: identity lost
                    acc.errors += 1
                    t_verified = -np.inf
            # headway controller on the tracker's measurement (time constant d / u)
            T_f = max(d_set / e.u, 0.5)
            v_cmd = float(np.clip(u + (gap - d_set) / T_f, 0.0, cfg.v_max))
            v_cmd = v + (v_cmd - v) * min(1.0, cfg.dt / T_f)
            v, a_ = _drive(v, v_cmd, cfg.a, cfg.dt)
            # identity: age of the newest verification vs the tracker's holding time
            if t - t_verified > task.tau(e, d_set) * tau_noise:
                lost_until = recover(t)       # the request in flight is aborted (its energy stays charged)
                t_verified = lost_until
                R.pending = None
                R.busy_until = R.next_trigger = lost_until
        gap += (u - v) * cfg.dt
        acc.mech(v, a_, cfg.dt)
        if t < lost_until:
            acc.t_wait += cfg.dt
        t += cfg.dt
    acc.losses -= 1                   # the initial acquisition is not a loss
    return acc, t, prog


RUN = {"vln": run_vln, "inspection": run_inspection, "following": run_following}


def episode(task_key, task, pol, prof, raw, sc, seed, cfg=SimCfg(), motor=Motor()):
    rng = np.random.default_rng(seed)
    board = Board(prof, raw, rng)
    acc, T, prog = RUN[task_key](task, pol, board, sc, rng, cfg, motor)
    e_comp = acc.e_req + acc.e_idle
    E = e_comp + acc.e_mech
    return dict(J=E / prog, J_comp=e_comp / prog, J_mech=acc.e_mech / prog, E=E, T=T, progress=prog,
                n_q=acc.n_q, stops=acc.stops, wait=acc.t_wait, misses=acc.misses, losses=acc.losses,
                inspections=acc.inspections, errors=acc.errors, false_alarms=acc.false_alarms, gpu=float(np.median(acc.clocks)) if acc.clocks else np.nan,
                motion=float(np.mean(acc.motions)) if acc.motions else np.nan,
                q_per_100=100 * acc.n_q / prog,
                T_c=float(np.mean(acc.periods)) if acc.periods else np.nan,
                stoplook=float(np.mean(acc.modes)) if acc.modes else np.nan,
                idle_gpu=np.nan)
