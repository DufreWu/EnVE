"""EnVE: joint GPU-frequency / speed selection (methods.problem), plus the Oracle with measured values.

Per event, for every GPU clock f in F_GPU (CPU clock fixed):
    L_q(f, w), E_req(f, w)   predicted (EnVE) or measured (Oracle) latency quantile / request energy
    v(f)                     = clip(v°(P_idle(f)), v_min, min(v_max, v_cap(L_q(f, w))))     (exact, J convex)
    J(f)                     = J(f, v(f))
and the clock with the lowest J is chosen.

If no clock can answer in time even at v_min, the stop is unavoidable and (f, v) minimising J with the
wait is taken.

EnVE's predictor (Predictor) is profiled offline per (f, n_act): small regression models of the
workload for L_q and E_req with a calibrated latency guard; with loo, the event's own workload is left out
of the fit (evaluation on unseen workloads). P_idle(f) is measured once per clock.
"""
import numpy as np

from methods.problem import Robot

class Profile:
    """Measured table at a fixed CPU clock: p-quantile latency, median request energy, idle power."""

    def __init__(self, agg, cpu, nact=(8, 16, 32)):
        d = agg[(agg.cpu == cpu)]
        g = agg[(agg.cpu == 0) & (agg.gpu == 0)]            # stock governors
        self.cpu, self.nact = cpu, tuple(nact)
        self.gpus = sorted(int(x) for x in d.gpu.unique())
        self.inputs = (d.drop_duplicates("inp").set_index("inp")[["n_vis", "n_txt_target"]]
                       .rename(columns={"n_txt_target": "n_txt"}))
        self.tab = {}
        for src, gk in ((d, None), (g, 0)):
            for _, r in src.iterrows():
                for n in nact:
                    self.tab[(gk if gk is not None else int(r.gpu), r.inp, n)] = (
                        r[f"q_{n}"] / 1000, float(r[f"energy_{n}"]))
        self.p_idle = {int(r.gpu): float(r.p_idle) for _, r in d.drop_duplicates("gpu").iterrows()}
        if not g.empty:
            self.p_idle[0] = float(g.p_idle.iloc[0])

    def L(self, gpu, inp, n):
        return self.tab[(gpu, inp, n)][0]

    def E(self, gpu, inp, n):
        return self.tab[(gpu, inp, n)][1]

    def point(self, gpu):
        return (0, 0) if gpu == 0 else (self.cpu, gpu)


def _X(n_vis, n_txt):
    v, t = np.atleast_1d(n_vis).astype(float) / 1000, np.atleast_1d(n_txt).astype(float) / 1000
    return np.column_stack([np.ones_like(v), v, t, v ** 2])


def _fit(X, y):
    """Least squares on relative error (weights 1/y): small workloads count as much as large ones."""
    w = 1 / y
    return np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]


class Predictor:
    """Per-(GPU clock, n_act) latency / energy models fitted on the profile:
        L_q(f, w), E_req(f, w) = c0 + c1 N_vis + c2 N_txt + c3 N_vis^2
    (prefill is linear in the prompt tokens plus a quadratic attention term over the image tokens; decode
    adds a constant per n_act). calibrate: per clock, the latency guard g_f = q-quantile of the relative
    under-prediction in leave-one-out over the fitting workloads; predictions are L_q (1 + g_f)."""

    def __init__(self, prof, exclude=(), calibrate=True, q=0.95):
        ins = prof.inputs.drop(index=[k for k in exclude if k in prof.inputs.index])
        X = _X(ins.n_vis.values, ins.n_txt.values)
        self.coef, self.guard = {}, {}
        for f in prof.gpus:
            under = []
            for n in prof.nact:
                yL = np.array([prof.L(f, k, n) for k in ins.index])
                yE = np.array([prof.E(f, k, n) for k in ins.index])
                self.coef[(f, n)] = (_fit(X, yL), _fit(X, yE))
                if calibrate:
                    for i in range(len(yL)):
                        m = np.arange(len(yL)) != i
                        under.append(max(0.0, yL[i] / (X[i] @ _fit(X[m], yL[m])) - 1))
            self.guard[f] = float(np.quantile(under, q)) if under else 0.0

    def __call__(self, f, n_vis, n_txt, n, guard=True):
        cL, cE = self.coef[(f, n)]
        x = _X(n_vis, n_txt)[0]
        return float(x @ cL) * (1 + (self.guard[f] if guard else 0.0)), float(x @ cE)


def solve(ev, gpus, LE, p_idle, robot: Robot, v_grid=None):
    """Exact joint solution given latency / energy per clock: LE(f) -> (L, E). Returns (f, v, J, feasible).
    If no clock meets the deadline at v_min, the stop is unavoidable: minimise J including the wait."""
    best = None
    for f in gpus:
        L, E = LE(f)
        v, ok = robot.best_v(L, p_idle[f], ev.D_safe, ev.v_max)
        if ok:
            J = robot.J(L, E, p_idle[f], v, ev)
            if best is None or J < best[2]:
                best = (f, v, J, True)
    if best is not None:
        return best
    vhi = min(robot.v_max, ev.v_max)
    vs = np.arange(min(robot.v_min, vhi), vhi + 1e-9, 0.05) if v_grid is None else v_grid
    for f in gpus:
        L, E = LE(f)
        for v in vs:
            J = robot.J(L, E, p_idle[f], float(v), ev)
            if best is None or J < best[2]:
                best = (f, float(v), J, False)
    return best


class EnVE:
    name = "EnVE"

    def __init__(self, prof, robot, loo=True, l_margin=0.0):
        """loo: predict each workload with models fitted without it. l_margin: extra relative latency
        guard on top of the calibrated one."""
        self.prof, self.robot, self.loo, self.l_margin = prof, robot, loo, l_margin
        self._pred = {} if loo else {None: Predictor(prof)}

    def predictor(self, inp):
        k = inp if self.loo else None
        if k not in self._pred:
            self._pred[k] = Predictor(self.prof, exclude=(inp,))
        return self._pred[k]

    def decide(self, ev):
        P = self.predictor(ev.inp)

        def LE(f):
            L, E = P(f, ev.n_vis, ev.n_txt, ev.n_act)
            return L * (1 + self.l_margin), E
        f, v, _, _ = solve(ev, self.prof.gpus, LE, self.prof.p_idle, self.robot)
        return self.prof.point(f), v


class Oracle:
    """Same exact solver on the measured p-quantile latency and median energy of the event's workload."""
    name = "Oracle"

    def __init__(self, prof, robot):
        self.prof, self.robot = prof, robot

    def decide(self, ev):
        p = self.prof
        f, v, _, _ = solve(ev, p.gpus, lambda f: (p.L(f, ev.inp, ev.n_act), p.E(f, ev.inp, ev.n_act)), p.p_idle,
                           self.robot)
        return p.point(f), v
