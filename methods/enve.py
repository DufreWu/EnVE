"""EnVE: joint GPU-frequency / speed selection (methods.problem), plus the Oracle with measured values.

Per event, for every GPU clock f in F_GPU (CPU clock fixed), with the gap power P_gap = P_idle(f_idle) of the
idle clock (lowest-power clock; idle_clock=False: the request clock):
    L_q(f, w), E_req(f, w)   predicted (EnVE) or measured (Oracle) latency quantile / request energy
    v(f)                     = clip(v°(P_gap), v_min, min(v_max, v_cap(L_q(f, w)), D / L_q))   best no-stop speed
    J(f)                     = min( J(f, v(f)),  min over a speed grid of J with the planned stop )
and the (clock, speed) with the lowest J is chosen: a planned stop at the boundary wins when it is cheaper than
crawling the whole segment (energy first; methods.problem).

EnVE's predictor (Predictor) is profiled offline per (f, n_act): small regression models of the
workload for L_q and E_req with a calibrated latency guard; with loo, the event's own workload is left out
of the fit (evaluation on unseen workloads). P_idle(f) is measured once per clock.
"""
import numpy as np

from methods.problem import Robot
from utils.vlm_data import MEASURED, at_tokens

class Profile:
    """Measured table at a fixed CPU clock: p-quantile latency, median request energy, idle power.
    L / E for any output length n: measured at nact, between and beyond them via utils.vlm_data.at_tokens
    (decode cost linear in the output tokens: methods.problem)."""

    def __init__(self, agg, cpu, nact=MEASURED):
        d = agg[(agg.cpu == cpu)]
        g = agg[(agg.cpu == 0) & (agg.gpu == 0)]            # stock governors
        # tables at the measured counts; any other n (e.g. a protocol's 2 or 64 tokens) is interpolated
        self.req = tuple(n for n in nact if f"q_{n}" in agg)       # requested measured counts (guard calibration)
        nact = tuple(sorted(n for n in set(nact) | set(MEASURED) if f"q_{n}" in agg))
        self.cpu, self.nact = cpu, nact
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

    def _at(self, gpu, inp, n, k):
        if (gpu, inp, n) in self.tab:
            return self.tab[(gpu, inp, n)][k]
        return float(at_tokens(n, [self.tab[(gpu, inp, m)][k] for m in self.nact], self.nact))

    def L(self, gpu, inp, n):
        return self._at(gpu, inp, n, 0)

    def E(self, gpu, inp, n):
        return self._at(gpu, inp, n, 1)

    def point(self, gpu):
        return (0, 0) if gpu == 0 else (self.cpu, gpu)


def n_img_of(inp):
    """Number of input images of a workload key '<W>x<H> x<n> t<T>'."""
    return int(str(inp).split(" x")[1].split(" ")[0])


def _X(n_vis, n_txt, n_img=None):
    """Features: 1, N_vis, N_txt, N_vis^2 (token-based); with n_img also the number of images (frame-aware:
    each image adds a fixed encoder / pre-processing cost that the token count does not carry)."""
    v, t = np.atleast_1d(n_vis).astype(float) / 1000, np.atleast_1d(n_txt).astype(float) / 1000
    cols = [np.ones_like(v), v, t, v ** 2]
    if n_img is not None:
        cols.append(np.atleast_1d(n_img).astype(float))
    return np.column_stack(cols)


def _fit(X, y):
    """Least squares on relative error (weights 1/y): small workloads count as much as large ones."""
    w = 1 / y
    return np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]


class Predictor:
    """Per-(GPU clock, n_act) latency / energy models fitted on the profile:
        L_q(f, w), E_req(f, w) = c0 + c1 N_vis + c2 N_txt + c3 N_vis^2
    (prefill is linear in the prompt tokens plus a quadratic attention term over the image tokens; decode
    adds a constant per n_act). calibrate: per clock, the latency guard g_f = q-quantile of the relative
    under-prediction in leave-one-out over the fitting workloads; predictions are L_q (1 + g_f).
    frames: frame-aware model (+ c4 n_img). q = 1: conservative guard (largest leave-one-out under-prediction;
    an empirical margin, not a deadline guarantee)."""

    def __init__(self, prof, exclude=(), calibrate=True, q=0.95, frames=False):
        ins = prof.inputs.drop(index=[k for k in exclude if k in prof.inputs.index])
        self.frames = frames
        X = _X(ins.n_vis.values, ins.n_txt.values, [n_img_of(k) for k in ins.index] if frames else None)
        self.coef, self.guard = {}, {}
        for f in prof.gpus:
            under = []
            for n in prof.nact:
                yL = np.array([prof.L(f, k, n) for k in ins.index])
                yE = np.array([prof.E(f, k, n) for k in ins.index])
                self.coef[(f, n)] = (_fit(X, yL), _fit(X, yE))
                if calibrate and n in (getattr(prof, "req", ()) or prof.nact):
                    for i in range(len(yL)):
                        m = np.arange(len(yL)) != i
                        under.append(max(0.0, yL[i] / (X[i] @ _fit(X[m], yL[m])) - 1))
            self.guard[f] = float(np.quantile(under, q)) if under else 0.0

    def __call__(self, f, n_vis, n_txt, n, guard=True, n_img=1):
        """(L_q, E_req) predicted for n output tokens; n between / beyond the profiled counts: the per-count
        predictions interpolated / extrapolated linearly in n (utils.vlm_data.at_tokens). n_img: frame-aware only."""
        x = _X(n_vis, n_txt, n_img if self.frames else None)[0]
        ns = sorted(m for (g, m) in self.coef if g == f)
        L = at_tokens(n, [float(x @ self.coef[(f, m)][0]) for m in ns], ns)
        E = at_tokens(n, [float(x @ self.coef[(f, m)][1]) for m in ns], ns)
        return float(L) * (1 + (self.guard[f] if guard else 0.0)), float(E)


def idle_clock(gpus, p_idle):
    """Lowest-power GPU clock for the gaps between requests."""
    return min(gpus, key=lambda g: p_idle[g])


def solve(ev, gpus, LE, p_idle, robot: Robot, v_grid=None, f_idle=None):
    """Exact joint solution given latency / energy per clock: LE(f) -> (L, E). Returns (f, v, J, no_stop).
    f_idle: clock of the gaps between requests (None: each request clock idles at itself). Per clock the best
    no-stop speed (closed form, J unimodal) and every speed of the grid (5 cm/s; with a planned stop where the
    answer is late or the request outlasts the segment) are costed; the lowest J wins."""
    vhi = min(robot.v_max, ev.v_max)
    vs = np.arange(min(robot.v_min, vhi), vhi + 1e-9, 0.05) if v_grid is None else v_grid
    best = None
    for f in gpus:
        L, E = LE(f)
        pg = p_idle[f if f_idle is None else f_idle]
        cands = [float(v) for v in vs]
        v0, ok = robot.best_v(L, pg, ev.D_safe, ev.v_max, ev.D)
        if ok:
            cands.append(v0)
        for v in cands:
            s = robot.segment(L, E, pg, v, ev)
            if best is None or s["J"] < best[2] - 1e-12:
                best = (f, v, s["J"], not s["stop"])
    return best


class EnVE:
    name = "EnVE"

    def __init__(self, prof, robot, loo=True, l_margin=0.0, two_clock=True, frames=False, guard_q=0.95):
        """loo: predict each workload with models fitted without it. l_margin: extra relative latency
        guard on top of the calibrated one. two_clock: idle at the lowest-power clock between requests.
        frames: frame-aware latency / energy model; guard_q: quantile of the leave-one-out under-prediction used
        as the latency guard (1.0 = conservative: the largest one)."""
        self.prof, self.robot, self.loo, self.l_margin = prof, robot, loo, l_margin
        self.frames, self.guard_q = frames, guard_q
        self.idle_gpu = idle_clock(prof.gpus, prof.p_idle) if two_clock else None
        self._pred = {} if loo else {None: Predictor(prof, q=guard_q, frames=frames)}

    def predictor(self, inp):
        k = inp if self.loo else None
        if k not in self._pred:
            self._pred[k] = Predictor(self.prof, exclude=(inp,), q=self.guard_q, frames=self.frames)
        return self._pred[k]

    def predict(self, ev, f):
        """Planned (latency incl. guard and l_margin, request energy) of event ev at GPU clock f."""
        L, E = self.predictor(ev.inp)(f, ev.n_vis, ev.n_txt, ev.n_act, n_img=n_img_of(ev.inp))
        return L * (1 + self.l_margin), E

    def decide(self, ev):
        def LE(f):
            return self.predict(ev, f)
        f, v, _, _ = solve(ev, self.prof.gpus, LE, self.prof.p_idle, self.robot, f_idle=self.idle_gpu)
        return self.prof.point(f), v


class Oracle:
    """Same exact solver on the measured p-quantile latency and median energy of the event's workload."""
    name = "Oracle"

    def __init__(self, prof, robot, two_clock=True):
        self.prof, self.robot = prof, robot
        self.idle_gpu = idle_clock(prof.gpus, prof.p_idle) if two_clock else None

    def decide(self, ev):
        p = self.prof
        f, v, _, _ = solve(ev, p.gpus, lambda f: (p.L(f, ev.inp, ev.n_act), p.E(f, ev.inp, ev.n_act)), p.p_idle,
                           self.robot, f_idle=self.idle_gpu)
        return p.point(f), v
