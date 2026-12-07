"""Policies for the three tasks (methods.tasks): per inference cycle, decide the GPU clock of the request f and
of the idle gap f_idle, the motion m (speed v, or following distance d) and the cycle period T_c from the
task's environment estimate.

    solve_task   exact solution of methods.tasks' cycle problem: enumerate f x m (T_c* = tau - L, f_idle* =
                 argmin P_idle: the idle gap only costs P_idle (T_c - L))

Policies (decide(env) -> Decision). "Nominal" motion: v_nom = 1 m/s (T1 / T2), d_nom (T3). "B2B": back-to-back
requests (T_c = L, the usual way a VLM runs on a robot). Single-clock policies idle at their request clock.
    Gov-B2B          stock governors (schedutil / nvhost_podgov), nominal motion, B2B
    Max-B2B          highest GPU clock, nominal motion, B2B
    Max-Motion       highest GPU clock; motion and trigger optimised (motion-aware, no DVFS)
    DVFS-B2B         nominal motion, B2B; lowest-energy clock that keeps 2 L <= tau (computation-only DVFS)
    Decoupled        motion first (lowest motion energy per progress, then the clock and trigger; motion only
                     gives way if that is infeasible)
    EnVE-B2B         EnVE without trigger control (ablation)
    EnVE-1Clk        EnVE with one clock for request and idle (ablation of the idle down-clock)
    EnVE-NoStop      EnVE without the stop-and-look mode (smooth motion only; ablation)
    EnVE-Static      EnVE planned once for the task's worst-case environment (environment-unaware ablation)
    EnVE             joint f, f_idle, m, T_c or stop-and-look with the current environment estimate and predicted latency /
                     energy (methods.enve.Predictor: unseen workloads, calibrated latency guard)
    EnVE-Meas        EnVE's solver on the measured latency quantile / energy of the actual workload instead of
                     the predictions (isolates the predictor; not an upper bound in closed loop, where latencies
                     and environments are random)
All optimising policies plan with the budget tau * TAU_SCALE (5 % quantile of the environment estimate's
error). If nothing is feasible, the optimising policies take the fastest clock, the motion with the longest budget
and B2B (the simulator accounts the stops / misses / losses that follow).
"""
from dataclasses import dataclass, replace

import numpy as np

from methods.enve import Predictor
from methods.tasks import Motor, cycle_J, p_motion, stoplook_J

ENV_SIGMA = 0.15                                   # log-normal error of the environment estimate (calibrated)
TAU_SCALE = float(np.exp(-1.645 * ENV_SIGMA))      # plan with its 5 % quantile: tau * 0.78


@dataclass(frozen=True)
class Decision:
    point: tuple        # request clocks (cpu, gpu) MHz; (0, 0) = stock governors
    idle: tuple         # clocks in the idle gap
    m: float            # motion: speed [m/s] (T1 / T2) or following distance [m] (T3)
    T_c: float | None   # cycle period [s]; None = back-to-back (T_c = L) or stop-and-look
    work: object        # methods.tasks.Work of this cycle
    feasible: bool = True
    mode: str = "smooth"   # smooth | stoplook (drive the budget, stop, query)


def solve_task(task, env, gpus, LE, p_idle, motor=Motor(), motions=None, trigger="opt", idle_gpus=None,
               tau_scale=1.0, stoplook=False, lam=0.0, works=None):
    """Best (f, f_idle, m, T_c, J, w, mode) or None if no (f, m) keeps 2 L <= tau (smooth) and stop-and-look
    is not allowed (stoplook and task.can_stop) or has no positive budget.
    LE(f, work) -> (L, E_req); trigger "opt" (T_c = tau - L) or "b2b" (T_c = L, no idle gap);
    idle_gpus: clocks allowed in the idle gap (None: the request clock); tau_scale: budget planned with
    (environment estimate error quantile, TAU_SCALE); lam [J/s]: weight of mission time, the objective is
    J + lam * (seconds per unit progress) (4.6 energy-time trade-off); works(env, m) -> candidate workloads
    (None: the task's workload task.work)."""
    best = None
    for m in (task.motions(env) if motions is None else motions):
        cands = [task.work(env, m)] if works is None else works(env, m)
        rho, pm = task.rho(env, m), p_motion(task, env, m, motor)
        for w in cands:
            if w is None:
                continue
            tau = task.tau(env, m, w) * tau_scale
            jf = task.j_factor(env, m, w)
            for f in gpus:
                L, E = LE(f, w)
                fi = f if idle_gpus is None else min(idle_gpus, key=lambda g: p_idle[g])
                if 2 * L <= tau:
                    T_c = tau - L if trigger == "opt" else L
                    J = cycle_J(L, E, p_idle[fi], pm, rho, T_c)[0] * jf + lam / rho
                    if best is None or J < best[4]:
                        best = (f, fi, m, (T_c if trigger == "opt" else None), J, w, "smooth")
                if stoplook and task.can_stop and tau > 0:
                    v = task.v(env, m)
                    D = v * tau
                    J = stoplook_J(L, E, p_idle[fi], v, D, motor)[0] * jf + lam * (D / v + L + v / task.a) / D
                    if best is None or J < best[4]:
                        best = (f, fi, m, None, J, w, "stoplook")
    return best


def longest_budget_motion(task, env):  # noqa: D103
    ms = [m for m in task.motions(env) if task.work(env, m) is not None]
    return max(ms, key=lambda m: task.tau(env, m))


class _Policy:
    name = "policy"
    trigger = "opt"
    two_clock = False
    stoplook = False
    tau_scale = TAU_SCALE

    m_nom = None        # nominal motion override (speed / distance sweeps of the baselines)
    adaptive = False    # chooses the workload per environment (task.works) instead of the fixed task.work

    def __init__(self, task, prof, motor=Motor()):
        self.task, self.prof, self.motor = task, prof, motor

    def LE(self, f, w):
        return self.prof.L(f, w.inp, w.n_out), self.prof.E(f, w.inp, w.n_out)

    def nominal(self, env):
        t = self.task
        if self.m_nom is not None:
            ms = t.motions(env)
            return self.m_nom if self.m_nom in ms else min(ms, key=lambda m: abs(m - self.m_nom))
        if t.name == "Following":
            ms = t.motions(env)
            return t.d_nom if t.d_nom in ms else min(ms)
        return 1.0

    def _work(self, env, m):
        return self.task.work(env, m) or self.task.work(env, longest_budget_motion(self.task, env))

    def _solve(self, env, gpus=None, motions=None, trigger=None):
        gpus = self.prof.gpus if gpus is None else gpus
        idle = self.prof.gpus if self.two_clock else None
        r = solve_task(self.task, env, gpus, self.LE, self.prof.p_idle, self.motor, motions,
                       trigger or self.trigger, idle, self.tau_scale, self.stoplook,
                       works=self.task.works if self.adaptive else None)
        if r is None:
            m = longest_budget_motion(self.task, env) if motions is None else motions[0]
            w = self._work(env, m)
            f = min(gpus, key=lambda g: self.LE(g, w)[0])
            return Decision(self.prof.point(f), self.prof.point(f), m, None, w, False)
        f, fi, m, T_c, _, w, mode = r
        return Decision(self.prof.point(f), self.prof.point(fi), m, T_c, w, True, mode)

    def stationary_clock(self, w):
        """Clock for a query while the robot stands (T2 detailed inspection): min E_req + c0 L."""
        g = min(self.prof.gpus, key=lambda f: self.LE(f, w)[1] + self.motor.c0 * self.LE(f, w)[0])
        return self.prof.point(g)


class GovB2B(_Policy):
    name = "Gov-B2B"

    def decide(self, env):
        m = self.nominal(env)
        return Decision((0, 0), (0, 0), m, None, self._work(env, m))

    def stationary_clock(self, w):
        return (0, 0)


class MaxB2B(_Policy):
    name = "Max-B2B"

    def decide(self, env):
        m = self.nominal(env)
        p = self.prof.point(max(self.prof.gpus))
        return Decision(p, p, m, None, self._work(env, m))

    def stationary_clock(self, w):
        return self.prof.point(max(self.prof.gpus))


class MaxMotion(_Policy):
    name = "Max-Motion"

    def decide(self, env):
        return self._solve(env, gpus=[max(self.prof.gpus)])

    def stationary_clock(self, w):
        return self.prof.point(max(self.prof.gpus))


class DVFSB2B(_Policy):
    name = "DVFS-B2B"
    trigger = "b2b"

    def decide(self, env):
        return self._solve(env, motions=[self.nominal(env)])


class Decoupled(_Policy):
    name = "Decoupled"

    def decide(self, env):
        t = self.task
        ms = [m for m in t.motions(env) if t.work(env, m) is not None]
        m = min(ms, key=lambda m: p_motion(t, env, m, self.motor) / t.rho(env, m))
        d = self._solve(env, motions=[m])
        return d if d.feasible else self._solve(env)


class EnVE(_Policy):
    """Joint f, f_idle, m, T_c / stop-and-look on predicted latency (calibrated guard) / energy, environment
    estimate per cycle."""
    name = "EnVE"
    two_clock = True
    stoplook = True
    adaptive = True

    def __init__(self, task, prof, motor=Motor(), loo=True):
        super().__init__(task, prof, motor)
        self.loo, self._pred = loo, {}

    def predictor(self, inp):
        k = inp if self.loo else None
        if k not in self._pred:
            self._pred[k] = Predictor(self.prof, exclude=(inp,) if self.loo else ())
        return self._pred[k]

    def LE(self, f, w):
        r = self.prof.inputs.loc[w.inp]
        return self.predictor(w.inp)(f, r.n_vis, r.n_txt, w.n_out)

    def decide(self, env):
        return self._solve(env)


class EnVEB2B(EnVE):
    name = "EnVE-B2B"
    trigger = "b2b"


class EnVE1Clk(EnVE):
    name = "EnVE-1Clk"
    two_clock = False


class EnVENoStop(EnVE):
    name = "EnVE-NoStop"
    stoplook = False


class EnVEStatic(EnVE):
    """Planned once for the worst-case environment (no environment analysis); the decision is applied in every
    environment (the workload follows the actual environment)."""
    name = "EnVE-Static"

    def __init__(self, task, prof, worst_env, motor=Motor(), loo=True):
        super().__init__(task, prof, motor, loo)
        self.plan = self._solve(worst_env)

    def decide(self, env):
        p = self.plan
        m = p.m if p.m in self.task.motions(env) else longest_budget_motion(self.task, env)
        return Decision(p.point, p.idle, m, p.T_c, self._work(env, m), p.feasible, p.mode)


class EnVEMeas(_Policy):
    name = "EnVE-Meas"
    two_clock = True
    stoplook = True
    adaptive = True

    def decide(self, env):
        return self._solve(env)


class Knobs(EnVE):
    """EnVE with each decision switched on or off (4.7 ablation); off = what Max-B2B does:
        dvfs      request and idle clocks optimised (off: highest GPU clock for both)
        speed     motion optimised (off: nominal speed / following distance)
        schedule  trigger T_c and stop-and-look optimised (off: back-to-back)
        workload  input (resolution, frames) chosen per environment (off: the task's fixed workload)
    tau_scale: planning quantile of the budget (QoS knob, 4.3); lam [J/s]: mission-time weight (4.6)."""

    def __init__(self, task, prof, name, dvfs=True, speed=True, schedule=True, workload=True,
                 tau_scale=TAU_SCALE, lam=0.0, motor=Motor(), loo=True):
        super().__init__(task, prof, motor, loo)
        self.name, self.dvfs, self.speed, self.schedule, self.workload = name, dvfs, speed, schedule, workload
        self.tau_scale, self.lam = tau_scale, lam
        self.trigger, self.stoplook, self.two_clock = ("opt" if schedule else "b2b"), schedule, dvfs

    def decide(self, env):
        gpus = self.prof.gpus if self.dvfs else [max(self.prof.gpus)]
        motions = None if self.speed else [self.nominal(env)]
        works = self.task.works if self.workload else None
        idle = self.prof.gpus if self.dvfs else None
        # without trigger control the requests run back-to-back; where 2 L > tau the robot then stands until
        # the answer arrives, which the stop-and-look cost approximates: cost both, execute back-to-back
        r = solve_task(self.task, env, gpus, self.LE, self.prof.p_idle, self.motor, motions, self.trigger, idle,
                       self.tau_scale, True if not self.schedule else self.stoplook, self.lam, works)
        if r is None:
            m = longest_budget_motion(self.task, env) if motions is None else motions[0]
            f = max(gpus)
            ws = [w for w in (works(env, m) if works else []) if w is not None]
            w = min(ws, key=lambda w: self.LE(f, w)[0]) if ws else self._work(env, m)
            return Decision(self.prof.point(f), self.prof.point(f), m, None, w, False)
        f, fi, m, T_c, _, w, mode = r
        if not self.schedule:
            T_c, mode = None, "smooth"
        return Decision(self.prof.point(f), self.prof.point(fi), m, T_c, w, True, mode)

    def stationary_clock(self, w):
        return super().stationary_clock(w) if self.dvfs else self.prof.point(max(self.prof.gpus))


class FixedInterval(_Policy):
    """Highest clock, nominal motion, a request every T seconds (T_c = max(T, L)); 4.5 interval sweep."""

    def __init__(self, task, prof, T, motor=Motor()):
        super().__init__(task, prof, motor)
        self.T, self.name = T, f"T={T:g}s"

    def decide(self, env):
        m = self.nominal(env)
        p = self.prof.point(max(self.prof.gpus))
        return Decision(p, p, m, self.T, self._work(env, m))

    def stationary_clock(self, w):
        return self.prof.point(max(self.prof.gpus))


ABLATION = (("Max-B2B", False, False, False, False), ("EnVE-DVFS", True, False, False, False),
            ("EnVE-Motion", False, True, False, False), ("EnVE-Schedule", False, False, True, False),
            ("EnVE-Workload", False, False, False, True), ("EnVE w/o DVFS", False, True, True, True),
            ("Full EnVE", True, True, True, True))


def make_ablation(task, prof, motor=Motor(), loo=True, **kw):
    """The 4.7 ablation (name, dvfs, speed, schedule, workload); kw: tau_scale, lam."""
    return [Knobs(task, prof, n, *flags, motor=motor, loo=loo, **kw) for n, *flags in ABLATION]


def set_static_work(task, envs, prof, motor=Motor()):
    """Fixed workload of the workload-unaware policies: the single input with the lowest expected energy per
    progress over the scenario mix envs [(env, weight)] when run as Max-B2B does (highest clock, nominal motion,
    back-to-back; standing still when the answer is late, as the simulator does), on the measured latency /
    energy. The best static choice, tuned offline: the workload ablation then measures only the gain of
    adapting it per environment. Sets task.fixed and returns it."""
    if task.acc is None:
        return None
    pol = _Policy(task, prof, motor)
    f = max(prof.gpus)

    def cost(w):
        tot = 0.0
        for env, wt in envs:
            m = pol.nominal(env)
            we = replace(w, n_out=task.n_out_of(env))
            r = solve_task(task, env, [f], pol.LE, prof.p_idle, motor, [m], "b2b", None, 1.0, task.can_stop,
                           works=lambda e, mm: [we])
            tot += wt * (r[4] if r is not None else 1e6)
        return tot

    task.fixed = min(task._all(), key=cost)
    return task.fixed


def make_policies(task, prof, worst_env, motor=Motor(), loo=True):
    return [GovB2B(task, prof, motor), MaxB2B(task, prof, motor), MaxMotion(task, prof, motor),
            DVFSB2B(task, prof, motor), Decoupled(task, prof, motor), EnVEB2B(task, prof, motor, loo),
            EnVE1Clk(task, prof, motor, loo), EnVENoStop(task, prof, motor, loo),
            EnVEStatic(task, prof, worst_env, motor, loo),
            EnVE(task, prof, motor, loo), EnVEMeas(task, prof, motor)]
