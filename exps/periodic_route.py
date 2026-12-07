r"""Periodic VLM inference along the waypoint routes with a position-dependent semantic horizon R_i.

Environmental Semantic Horizon (definition for image i taken at arc position s_i):
    R_i = min(R_VLM, D_visible(s_i), D_semantic(s_i))
    R_VLM          reliable semantic recognition distance of the VLM (swept; an ASSUMPTION until the offline
                   recognition-distance experiment exists)
    D_visible(s)   effective line of sight along the path: orthogonal corridors, so the far wall of the next
                   turn, (leg end - s) + w/2 (map geometry; no dynamic occluders)
    D_semantic(s)  distance to the next place that needs a navigation-decision update: the decision boundary of
                   the next unresolved junction (the goal is the end of the last leg, a stop point). A junction counts as resolved by image i when its
                   sign is legible from s_i: (junction - s_i) <= R_sign = 224 h / p_req (448 px, 90 deg FOV,
                   text cap height h of that junction, p_req pixels; geometric legibility, not measured accuracy)
Variants: v2 = full definition (primary); v1 = min(R_VLM, D_visible) (simplified); v0 = R_VLM only
(environment-unaware; its plan is checked against v2 to count violations). D_visible is only a proxy for the
semantic horizon: equivalence is not assumed and needs navigation-task validation.

Fixed: VLM, input 448x336 x1 t128, 16 output tokens (as exps/periodic_opt.py MAIN_INPUT). Decision per image i:
(Delta s_i, v_i, f_act, f_idle), receding horizon, chosen by the closed-form interval of exps/periodic_opt.py at the
local R_i plus discrete search over v (0.05 m/s) and the clock pairs:
    C1  Delta s >= v L(f_act)
    C2  Delta s + v (L + t_act) + v^2/2a + margin <= R_i          (answer i+1 arrives before leaving R_i)
    C2' v_a (L + t_act) + v_a^2/2a + margin <= R_{i-1} - Delta s_{i-1}
        two-phase step: v_a while request i is in flight (0 = wait in place), cruise v_b after answer i arrives
        (C2, C1 use v_b; stationary v_a = v_b)
    C4  0.1 <= v <= v_max (robot 5.0 m/s; current leg, and the next leg if its start is inside R_i; slow zones /
        site cap; sensitivity caps="robot": slow zones only)
The route is one continuous arc: images can be taken anywhere and corners are driven through (no turning time /
lateral-acceleration model); near a blind corner D_visible shrinks to w/2 and C2 / C2' force a slow pass. The robot
starts with a standstill image and stops at the goal: when the goal is inside R_i - margin the run ends without
further requests. If no point is feasible the robot stops at the farthest safe point and takes a standstill image
(stop-and-look); a junction whose sign is not legible even from that point is counted as unresolvable and passed.
Energy per step: E_req(f_act) + P_idle(f_idle)(T - L) + P_mech(v) T (+ P_mech(0) L at standstill) + DARO ramp
energy of every speed change (stops included). Latency for planning: largest measured repetition (q = 1).

Policies (all horizon-aware with the same constraints; v1 and v2 for all, v0 for EnVE-P):
    Max-Rate        918/918, back-to-back, v <= 1 m/s (largest feasible)
    Speed-only      918/918, back-to-back, v optimised (latency-aware speed limit, Falanga et al. style)
    Speed+DVFS      back-to-back, (v, f) optimised, one clock (prior work: Shahsavari et al. T-RO 2025, pNav)
    Interval+Speed  918/918, (Delta s, v) optimised
    I+S+Active      single clock f_act = f_idle searched
    I+S+Idle        f_act = 918, f_idle searched
    EnVE-P          (Delta s, v, f_act, f_idle) searched

  python exps/periodic_route.py -> results/periodic_route.csv, results/periodic_route_summary.csv,
                                   paper/figs/periodic_route.pdf, paper/figs/periodic_route_trace.pdf
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exps.eval_tasks import MODELS  # noqa: E402
from exps.periodic_opt import INPUTS, MAIN_INPUT, RB, VLMS, Model  # noqa: E402
from utils.paths import PAPER, RESULTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WP = ROOT / "env_hil" / "scenarios" / "waypoints"
SITES = yaml.safe_load(open(ROOT / "env_hil" / "scenarios" / "waypoint_sites.yaml"))["sites"]
R_VLM_GRID = (5.0, 8.0, 12.0, 20.0, np.inf)
PX_GRID = (10, 15, 20)
PX_MAIN = 10
CAPS = ("site", "robot")
POLICIES = ["Max-Rate", "Speed-only", "Speed+DVFS", "Interval+Speed", "I+S+Active", "I+S+Idle", "EnVE-P"]
B2B = ("Max-Rate", "Speed-only", "Speed+DVFS")
RUNS = [(p, "v2") for p in POLICIES] + [(p, "v1") for p in POLICIES] + [("EnVE-P", "v0")]
GRID = 0.05
PM0 = RB.p_mech(0.0)
VR = np.round(np.arange(RB.v_min, RB.v_max + 1e-9, 0.05), 3)   # robot range 0.1-5.0 m/s


def stopd(v, L):
    return v * (L + RB.t_act) + v ** 2 / (2 * RB.a) + RB.margin


class Solver:
    """Per-step discrete search, cached on rounded (conservative) arguments.

    A step has two phases: while request i is in flight (L) the robot drives at v_a, limited by C2' (the newest
    arrived answer, budget prev; v_a = 0, waiting in place, is always admissible; at a standstill image v_a = 0);
    after answer i arrives it cruises at v_b until the next image, limited by C2 at R_i. Stationary: v_a = v_b.
    Returns (J, f_act, f_idle, Delta s, v_b, v_a, T)."""

    def __init__(self, m):
        self.m, self.fmax = m, max(m.gpus)
        self.pairs = {"Max-Rate": [(self.fmax, self.fmax)], "Speed-only": [(self.fmax, self.fmax)],
                      "Speed+DVFS": [(f, f) for f in m.gpus], "Interval+Speed": [(self.fmax, self.fmax)],
                      "I+S+Active": [(f, f) for f in m.gpus], "I+S+Idle": [(self.fmax, fi) for fi in m.gpus],
                      "EnVE-P": [(f, fi) for f in m.gpus for fi in m.gpus]}
        self.step = lru_cache(maxsize=None)(self._step)
        self.final = lru_cache(maxsize=None)(self._final)

    def va_max(self, L, prev, stand):
        if stand:
            return 0.0
        if not np.isfinite(prev):
            return np.inf
        ok = VR[stopd(VR, L) <= prev + 1e-9]
        return float(ok[-1]) if ok.size else 0.0

    def _step(self, pol, R, cap, vmax, prev, stand):
        m, out = self.m, None
        vs = VR[VR <= vmax + 1e-9]
        if pol == "Max-Rate":
            vs = vs[vs <= RB.v_nom + 1e-9]
        if vs.size == 0:
            return None
        pm = np.array([m_pm(v) for v in vs])
        for f, fi in self.pairs[pol]:
            L, E, Pi = m.L[f], m.E[f], m.P[fi]
            vam = self.va_max(L, prev, stand)
            va = np.minimum(vs, vam)
            pma = np.array([m_pm(v) for v in va])
            sd = stopd(vs, L)
            dmax = np.floor(np.minimum(cap, R - sd) / GRID + 1e-9) * GRID
            # back-to-back policies: interval v_b L (back-to-back once v_a = v_b); others: the largest allowed by C2
            ds = np.round(vs * L, 6) if pol in B2B else dmax
            ok = (ds >= np.maximum(va * L, GRID) - 1e-9) & (ds <= dmax + 1e-9)
            T = L + (ds - va * L) / vs
            if not ok.any():
                continue
            Jn = (E + Pi * (T - L) + pma * L + pm * (T - L)) / np.maximum(ds, 1e-9)
            if pol == "Max-Rate":           # largest feasible speed, not the energy optimum
                k = np.flatnonzero(ok)[-1]
            else:
                Jn = np.where(ok, Jn, np.inf)
                k = int(np.argmin(Jn))
            if out is None or Jn[k] < out[0]:
                out = (float(Jn[k]), f, fi, float(ds[k]), float(vs[k]), float(va[k]), float(T[k]))
        return out

    def _final(self, pol, rem, vmax, prev, stand):
        """Drive the remaining rem metres to the goal (no further request) and stop."""
        m, out = self.m, None
        vs = VR[VR <= vmax + 1e-9]
        if pol == "Max-Rate":
            vs = vs[vs <= RB.v_nom + 1e-9]
        pm = np.array([m_pm(v) for v in vs])
        for f, fi in self.pairs[pol]:
            L, E, Pi = m.L[f], m.E[f], m.P[fi]
            va = np.minimum(vs, self.va_max(L, prev, stand))
            pma = np.array([m_pm(v) for v in va])
            da = np.minimum(va * L, rem)                       # distance covered while the request runs
            T = L + (rem - da) / vs
            e = E + Pi * (T - L) + pma * L + pm * (T - L)
            Jn = e / rem
            k = int(np.argmin(Jn)) if pol != "Max-Rate" else vs.size - 1
            if out is None or Jn[k] < out[0]:
                out = (float(Jn[k]), f, fi, rem, float(vs[k]), float(va[k]), float(T[k]))
        return out


@lru_cache(maxsize=None)
def m_pm(v):
    return RB.p_mech(float(v))


def ramp(v0, v1):
    return float(RB.motor.ramp_extra(v0, v1))


def load_route(path, caps="site"):
    """caps 'site': site speed cap (office 2.0, warehouse 3.0, hospital 1.2 m/s) + slow zones; 'robot': only the
    slow zones, every other leg up to the robot maximum (sensitivity)."""
    r = yaml.safe_load(open(path))
    site = SITES[r["site"]]
    ends = np.cumsum([lg["length"] for lg in r["legs"]])
    starts = np.concatenate([[0.0], ends[:-1]])
    vdef = float(min(site["v_cap"], RB.v_max)) if caps == "site" else RB.v_max
    vmax_leg = [vdef] * len(r["legs"])
    junctions = []                      # (leg, s_junction, s_boundary, h)
    for e in r["events"]:
        if e.get("slow", False) or caps == "site":
            vmax_leg[e["leg"]] = float(min(e["v_max"], RB.v_max))
        junctions.append((e["leg"], float(ends[e["leg"]]), float(e["s_boundary"]), float(e["sign_text_h"])))
    return dict(caps=caps, name=r["name"], site=r["site"], w=float(r["corridor_width"]), length=float(ends[-1]), starts=starts,
                ends=ends, vmax=vmax_leg, junctions=junctions)


def leg_of(route, s):
    return int(min(np.searchsorted(route["ends"], s + 1e-9, side="right"), len(route["ends"]) - 1))


class Horizon:
    """R_i components and junction resolution along one route."""

    def __init__(self, route, R_vlm, px):
        self.r, self.R_vlm, self.px = route, R_vlm, px
        self.resolved = {j[0]: False for j in route["junctions"]}
        self.unresolvable = 0

    def legible(self, j, s):
        return (j[1] - s) <= 224 * j[3] / self.px + 1e-9

    def resolve(self, s):
        new = []
        for j in self.r["junctions"]:
            if not self.resolved[j[0]] and j[2] >= s - 1e-9 and self.legible(j, s):
                self.resolved[j[0]] = True
                new.append(j)
        return new

    def d_sem(self, s):
        for j in self.r["junctions"]:
            if not self.resolved[j[0]] and j[2] >= s - 1e-9:
                return j[2] - s
        return np.inf                   # the goal is the end of the last leg: a stop point like every corner

    def comps(self, s, leg):
        return self.R_vlm, self.r["ends"][leg] - s + self.r["w"] / 2, self.d_sem(s)

    def R(self, s, leg, variant):
        rv, dv, dsem = self.comps(s, leg)
        return {"v0": rv, "v1": min(rv, dv), "v2": min(rv, dv, dsem)}[variant]


def simulate(sol, route, R_vlm, px, pol, variant, trace=False):
    hz = Horizon(route, R_vlm, px)
    m = sol.m
    E = T = 0.0
    prev_true = np.inf
    n_req = n_sal = n_viol = late = 0
    dist_viol = 0.0
    clocks, rows = {}, []
    late_seen = set()
    ends, n_leg, Lr = route["ends"], len(route["ends"]), route["length"]
    s, v_prev, stand, prev = 0.0, 0.0, True, np.inf
    guard = 0
    while Lr - s > 1e-6:
        guard += 1
        if guard > 20000:
            raise RuntimeError("no progress")
        leg = leg_of(route, s)
        new = hz.resolve(s)                     # image i: junction signs legible from s_i are read by answer i
        R = hz.R(s, leg, variant)
        Rtrue = hz.R(s, leg, "v2")
        rv, dv, dsem = hz.comps(s, leg)
        rem = Lr - s                            # to the goal (stop point)
        vmax = route["vmax"][leg]
        if leg + 1 < n_leg and ends[leg] - s < R:   # a slower leg inside the horizon
            vmax = min(vmax, route["vmax"][leg + 1])
        Rq = np.floor(R / GRID) * GRID if np.isfinite(R) else 1e6
        prevq = np.floor(prev / GRID) * GRID if np.isfinite(prev) else np.inf
        cap = np.inf if rem > Rq else np.floor(rem * 100) / 100
        n_req += 1
        fin = sol.final(pol, round(rem, 6), vmax, prevq, stand) if rem + RB.margin <= R + 1e-9 else None
        st = sol.step(pol, Rq, cap, vmax, prevq, stand)
        use_final = fin is not None and (pol not in B2B or st is None)
        if use_final or st is not None:
            J, f, fi, ds, v, va, Ts = fin if use_final else st
            L = m.L[f]
            e = J * ds + ramp(v_prev, va) + ramp(va, v) + (ramp(v, 0.0) if use_final else 0.0)
            bad = (rem + RB.margin > Rtrue + 1e-9) if use_final else (ds + stopd(v, L) > Rtrue + 1e-9)
            if bad or (not stand and stopd(va, L) > prev_true + 1e-9):
                n_viol += 1
                dist_viol += ds
            kind = "final" if use_final else ("stand" if stand else "move")
            rec = dict(kind=kind, ds=ds, v=v, va=va, f=f, fi=fi)
            if use_final:
                s_next, v_prev, stand, prev = Lr, 0.0, True, np.inf
            else:
                s_next, v_prev, stand, prev = s + ds, v, False, R - ds
        else:
            # stop-and-look: stop at the farthest safe point inside the verified range, then a standstill image
            v = min(0.3, vmax)
            f = fi = sol.fmax
            L = m.L[f]
            lim = min(R, prev + stopd(v, L) if np.isfinite(prev) else R)
            go = max(min(lim - RB.margin - v ** 2 / (2 * RB.a), rem), 0.0)
            if go < GRID:
                # stuck in front of a junction whose sign is not legible from any safe point: count, pass
                for j in route["junctions"]:
                    if not hz.resolved[j[0]] and j[2] >= s - 1e-9:
                        hz.resolved[j[0]] = True
                        hz.unresolvable += 1
                        break
                else:
                    raise RuntimeError(f"stuck at s={s:.2f} R={R:.2f}")
                n_req -= 1
                continue
            tm = go / v
            Ts = max(tm, L)
            e = m.E[f] + m.P[fi] * max(tm - L, 0) + m_pm(v) * tm + PM0 * (Ts - tm) + ramp(v_prev, v) + ramp(v, 0)
            n_sal += 1
            rec = dict(kind="stop-look", ds=go, v=v, va=v, f=f, fi=fi)
            s_next, v_prev, stand, prev = s + go, 0.0, True, np.inf
        # late decision: (a) the answer that resolves a junction arrives when the robot can no longer stop
        # before its decision boundary (moving image); (b) a boundary is passed while still unresolved
        if rec["kind"] in ("move", "final"):
            for j in new:
                if s + stopd(rec["va"], m.L[rec["f"]]) > j[2] + 1e-9 and j[0] not in late_seen:
                    late += 1
                    late_seen.add(j[0])
        for j in route["junctions"]:
            if s + 1e-9 < j[2] <= s_next - 1e-9 and not hz.resolved[j[0]] and j[0] not in late_seen:
                late += 1
                late_seen.add(j[0])
        prev_true = (Rtrue - rec["ds"]) if rec["kind"] in ("move", "stand") else np.inf
        E += e
        T += Ts
        clocks[(rec["f"], rec["fi"])] = clocks.get((rec["f"], rec["fi"]), 0) + 1
        if trace:
            rows.append(dict(s=s, R=R, R_vlm=rv, D_vis=dv, D_sem=dsem, late=len(late_seen), **rec))
        s = s_next
    out = dict(E=E, T=T, J=E / route["length"], n_req=n_req, req_per_m=n_req / route["length"],
               stop_look=n_sal, viol_steps=n_viol, viol_dist_share=dist_viol / route["length"],
               late_decisions=late, unresolvable=hz.unresolvable, n_junctions=len(route["junctions"]),
               f_act_mode=max(clocks, key=clocks.get)[0], f_idle_mode=max(clocks, key=clocks.get)[1],
               share_918=sum(c for (f, _), c in clocks.items() if f == sol.fmax) / max(sum(clocks.values()), 1))
    return (out, pd.DataFrame(rows)) if trace else out


def run():
    routes = [load_route(p, c) for c in CAPS for p in sorted(WP.glob("*.yaml"))]
    rows = []
    for vk in VLMS:
        m = Model(vk, *INPUTS[MAIN_INPUT], q=1.0)
        sol = Solver(m)
        for rt in routes:
            for R_vlm in R_VLM_GRID:
                for px in PX_GRID:
                    for pol, var in RUNS:
                        o = simulate(sol, rt, R_vlm, px, pol, var)
                        rows.append(dict(caps=rt["caps"], vlm=MODELS[vk][0], route=rt["name"], site=rt["site"], length=rt["length"],
                                         R_vlm=R_vlm, px=px, policy=pol, variant=var, **o))
        print(vk, "done", flush=True)
    return pd.DataFrame(rows)


def summarize(D):
    k = ["caps", "vlm", "route", "R_vlm", "px"]
    ref = D[(D.policy == "Max-Rate") & (D.variant == "v2")].set_index(k).J
    ref2 = D[(D.policy == "Interval+Speed") & (D.variant == "v2")].set_index(k).J
    ref3 = D[(D.policy == "Speed+DVFS") & (D.variant == "v2")].set_index(k).J
    D = D.set_index(k)
    D["save_vs_maxrate"] = 100 * (1 - D.J / ref.reindex(D.index))
    D["save_vs_interval_speed"] = 100 * (1 - D.J / ref2.reindex(D.index))
    D["save_vs_speed_dvfs"] = 100 * (1 - D.J / ref3.reindex(D.index))
    D = D.reset_index()
    S = D.groupby(["caps", "vlm", "site", "R_vlm", "px", "policy", "variant"]).agg(
        J=("J", "mean"), T=("T", "mean"), req_per_m=("req_per_m", "mean"), stop_look=("stop_look", "mean"),
        save_vs_maxrate=("save_vs_maxrate", "mean"), save_vs_maxrate_min=("save_vs_maxrate", "min"),
        save_vs_maxrate_max=("save_vs_maxrate", "max"), save_vs_is=("save_vs_interval_speed", "mean"),
        save_vs_is_min=("save_vs_interval_speed", "min"), save_vs_is_max=("save_vs_interval_speed", "max"),
        save_vs_sd=("save_vs_speed_dvfs", "mean"), save_vs_sd_min=("save_vs_speed_dvfs", "min"),
        save_vs_sd_max=("save_vs_speed_dvfs", "max"),
        viol_steps=("viol_steps", "sum"), viol_dist_share=("viol_dist_share", "mean"),
        late_decisions=("late_decisions", "sum"), unresolvable=("unresolvable", "sum"),
        n_junctions=("n_junctions", "sum"), share_918=("share_918", "mean")).reset_index()
    return D, S


def figures(D, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    col = {"Max-Rate": "#7f7f7f", "Speed-only": "#9edae5", "Speed+DVFS": "#17becf", "Interval+Speed": "#2a6fdb", "I+S+Active": "#8c6bb1", "I+S+Idle": "#2ca02c",
           "EnVE-P": "#d62728"}
    s = S[(S.px == PX_MAIN) & (S.caps == "site")]
    vlms = list(dict.fromkeys(s.vlm))
    sites = ["office", "warehouse", "hospital"]
    xs = list(range(len(R_VLM_GRID)))
    xl = [f"{r:g}" if np.isfinite(r) else "∞" for r in R_VLM_GRID]
    fig, ax = plt.subplots(3, len(sites) * len(vlms), figsize=(13, 7.5), sharex=True, squeeze=False)
    for j, (site, v) in enumerate([(st, v) for st in sites for v in vlms]):
        g = s[(s.site == site) & (s.vlm == v)]
        for pol in POLICIES:
            h = g[(g.policy == pol) & (g.variant == "v2")].set_index("R_vlm").reindex(R_VLM_GRID)
            ax[0, j].plot(xs, h.J, "-o", ms=3, lw=1.4, color=col[pol], label=pol)
            if pol in ("I+S+Active", "I+S+Idle", "EnVE-P"):
                ax[1, j].plot(xs, h.save_vs_is, "-o", ms=3, lw=1.4, color=col[pol])
        for var, ls in (("v2", "-"), ("v1", "--"), ("v0", ":")):
            h = g[(g.policy == "EnVE-P") & (g.variant == var)].set_index("R_vlm").reindex(R_VLM_GRID)
            ax[2, j].plot(xs, h.J, ls, marker="o", ms=3, lw=1.4, color="#d62728", label=f"EnVE-P {var}")
        ax[0, j].set_title(f"{site} — {v}", fontsize=8)
        ax[2, j].set_xticks(xs, xl)
        ax[2, j].set_xlabel("R_VLM [m] (assumed)")
        for a in ax[:, j]:
            a.grid(alpha=.3, lw=.5)
    ax[0, 0].set_ylabel("J [J/m] (route mean, v2)")
    ax[1, 0].set_ylabel("DVFS gain vs\nInterval+Speed [%]")
    ax[2, 0].set_ylabel("EnVE-P J [J/m]\nby horizon variant")
    h1, l1 = ax[0, 0].get_legend_handles_labels()
    h2, l2 = ax[2, 0].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, frameon=False, ncol=8, loc="lower center")
    fig.suptitle("Periodic inference on the waypoint routes, R_i = min(R_VLM, D_visible, D_semantic) "
                 f"(v2; v1 without D_semantic; v0 R_VLM only), sign legibility {PX_MAIN} px", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(PAPER / "figs" / "periodic_route.pdf")
    plt.close(fig)
    # trace of one route
    m = Model(VLMS[0], *INPUTS[MAIN_INPUT], q=1.0)
    sol = Solver(m)
    rt = load_route(WP / "office_000.yaml")
    fig, ax = plt.subplots(3, 1, figsize=(10, 6.4), sharex=True)
    for pol, var, c in (("EnVE-P", "v2", "#d62728"), ("Interval+Speed", "v2", "#2a6fdb"), ("Max-Rate", "v2", "#7f7f7f")):
        _, tr = simulate(sol, rt, 12.0, PX_MAIN, pol, var, trace=True)
        if pol == "EnVE-P":
            ax[0].step(tr.s, tr.D_vis.clip(upper=30), where="post", color="#9edae5", lw=1.2, label="D_visible")
            ax[0].step(tr.s, tr.D_sem.clip(upper=30), where="post", color="#ffbb78", lw=1.2, label="D_semantic")
            ax[0].axhline(12.0, color="#999", lw=.8, ls=":", label="R_VLM = 12 m")
            ax[0].step(tr.s, tr.R, where="post", color="k", lw=1.6, label="R_i (v2)")
            ax[2].step(tr.s, tr.f, where="post", color=c, lw=1.4, label="EnVE-P f_act")
            ax[2].step(tr.s, tr.fi, where="post", color=c, lw=1.4, ls="--", label="EnVE-P f_idle")
        ax[1].step(tr.s, tr.v, where="post", color=c, lw=1.3, label=f"{pol} v")
        ax[1].plot(tr.s, np.zeros(len(tr)) + {"EnVE-P": 3.1, "Interval+Speed": 3.25, "Max-Rate": 3.4}[pol], "|",
                   color=c, ms=5)
    for b in rt["ends"]:
        for a in ax:
            a.axvline(b, color="#ccc", lw=.6)
    for j in rt["junctions"]:
        ax[0].axvline(j[2], color="#ff7f0e", lw=.6, ls="--")
    ax[0].set_ylabel("[m]")
    ax[1].set_ylabel("v [m/s] (ticks: requests)")
    ax[2].set_ylabel("clock [MHz]")
    ax[2].set_xlabel("arc length s [m] (grey: leg ends / turns, orange dashed: decision boundaries)")
    for a in ax:
        a.legend(frameon=False, fontsize=7, ncol=5, loc="upper right")
        a.grid(alpha=.3, lw=.5)
    fig.suptitle(f"{rt['name']}, {MODELS[VLMS[0]][0]}, R_VLM 12 m, {PX_MAIN} px: semantic horizon and decisions",
                 fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PAPER / "figs" / "periodic_route_trace.pdf")
    plt.close(fig)


def main():
    D = run()
    D, S = summarize(D)
    D.to_csv(RESULTS / "periodic_route.csv", index=False)
    S.to_csv(RESULTS / "periodic_route_summary.csv", index=False)
    figures(D, S)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(S[S.px == PX_MAIN].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
