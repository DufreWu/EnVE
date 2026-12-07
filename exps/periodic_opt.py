r"""Periodic VLM inference: joint spatial inference interval, speed and GPU clock (Delta s, v, f).

Fixed per run: VLM, input (resolution, frames, prompt) and output format (n_act tokens until the action).
The robot drives at constant speed v and sends one request every Delta s metres (period T = Delta s / v); the
GPU runs the request at clock f_act and drops to f_idle between requests. Decision vector (Delta s, v, f_act, f_idle);
f_idle = f_act is the single-clock special case. Clock switches are taken as free (the waypoint study measured them
as negligible against L); the switch back to f_act is assumed issued at request start.

Measured models (Jetson Orin NX, CPU 576 MHz; data/vlm_matrix*.csv): latency L(f) (planning quantile of the
repetitions, default the largest), request energy E_req(f) (median), idle board power P_idle(f); DARO drive
power P_mech(v) (methods/loco.py; steady-speed fit measured on the lab robot).

Constraints (environment: perception / clearance range R, local speed limit v_max, semantic coverage
Delta s_max):
    C1  one request at a time          T = Delta s / v >= L(f)
    C2  timely + safe                  Delta s + v (L(f) + t_act) + v^2 / (2 a) + margin <= R
        (just before a new answer arrives, the newest answer is from an image taken Delta s + v L metres
        back; that image verified R metres ahead, and the rest must still hold the stopping distance)
    C3  semantic coverage              Delta s <= Delta s_max
    C4  speed                          v_min <= v <= min(v_max_robot, v_max), robot range 0.1-5.0 m/s
Objective: energy per metre
    J = [E_req(f_act) + P_idle(f_idle) (T - L(f_act)) + P_mech(v) T] / Delta s
      = [E_req(f_act) - P_idle(f_idle) L(f_act)] / Delta s + [P_idle(f_idle) + P_mech(v)] / v
J falls with Delta s for fixed (v, f) (E_req > P_idle L), so the optimum sits on C2 or C3: Delta s*(v, f) =
min(Delta s_max, R - margin - v (L + t_act) - v^2/2a); the search then trades speed (less time per metre)
against a shorter interval (more requests per metre) and the clock against latency (net request energy
E_req - P_idle L vs a shorter feasible Delta s).
Solution: exhaustive discrete search over Delta s (0.05 m grid), v (0.05 m/s grid) and the 7 GPU clocks
(model-predictive on the measured tables; no learning). Validation: each solution is replayed on every measured
repetition of its (clock, input); a repetition whose latency exceeds the planned budget
min(T, (R - margin - Delta s - v t_act - v^2/2a) / v) violates C1 / C2 (timeliness / safety violation).

Policies (all under the same constraints; infeasible = no feasible point):
    Max-Rate        f_act = f_idle = 918 MHz, v = 1 m/s (lower if C2 needs it), back-to-back (Delta s = v L)
    Speed-only      918/918, back-to-back, v optimised (latency-aware speed limit, Falanga et al. RA-L 2019 style)
    Speed+DVFS      back-to-back, (v, f) optimised, one clock (prior work: joint motor speed + processor DVFS with
                    continuously running perception, Shahsavari et al. T-RO 2025, pNav arXiv 2511.20467)
    Interval-only   918/918, v = 1 m/s, Delta s optimised
    Interval+Speed  918/918, (Delta s, v) optimised                              (no DVFS)
    DVFS-only       v = 1 m/s, back-to-back, (f_act, f_idle) optimised
    I+S+Active      (Delta s, v, f) optimised, single clock f_act = f_idle         (old "EnVE-P")
    I+S+Idle        (Delta s, v, f_idle) optimised, f_act = 918
    EnVE-P          (Delta s, v, f_act, f_idle) optimised

  python exps/periodic_opt.py -> results/periodic_opt.csv, results/periodic_opt_summary.csv,
                                 paper/figs/periodic_opt.pdf, paper/figs/periodic_landscape.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exps.eval_tasks import MODELS  # noqa: E402
from methods.enve import Profile  # noqa: E402
from methods.problem import Robot  # noqa: E402
from utils.paths import PAPER, RESULTS  # noqa: E402
from utils.vlm_data import MEASURED, Safety, at_tokens, load  # noqa: E402

VLMS = ("qwen25vl3b", "qwen3vl4b")
INPUTS = {"448 x1 t128, 16 tok": ("448x336 x1 t128", 16), "224 x1 t128, 16 tok": ("224x168 x1 t128", 16),
          "672 x1 t128, 16 tok": ("672x504 x1 t128", 16), "448 x1 t128, 32 tok": ("448x336 x1 t128", 32)}
MAIN_INPUT = "448 x1 t128, 16 tok"
R_GRID = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 30.0)
VMAX_ENV = (1.2, 3.0, 5.0)
DSMAX_ENV = (2.0, np.inf)
POLICIES = ["Max-Rate", "Speed-only", "Speed+DVFS", "Interval-only", "Interval+Speed", "DVFS-only", "I+S+Active", "I+S+Idle",
            "EnVE-P"]
RB = Robot(v_min=0.1, v_max=5.0)      # robot speed range of the periodic studies (user, 2026-12-06)
DS = np.round(np.arange(0.05, 30.0001, 0.05), 3)
VS = np.round(np.arange(RB.v_min, RB.v_max + 1e-9, 0.05), 3)


class Model:
    def __init__(self, vlm, inp, n_act, q=1.0, cpu=576):
        raw, agg, _ = load(MODELS[vlm][1], Safety(q=q))
        p = Profile(agg, cpu, MEASURED)
        self.gpus, self.inp, self.n_act = p.gpus, inp, n_act
        self.L = {f: p.L(f, inp, n_act) for f in p.gpus}
        self.E = {f: p.E(f, inp, n_act) for f in p.gpus}
        self.P = dict(p.p_idle)
        self.f_lo = min(p.gpus, key=lambda f: p.p_idle[f])
        r = raw[(raw.cpu == cpu) & (raw.inp == inp)]
        self.reps = {f: np.array([float(at_tokens(n_act, list(x), MEASURED)) / 1000
                                  for x in g[[f"tta_{m}" for m in MEASURED]].values]) for f, g in r.groupby("gpu")}
        self.pm = {float(v): RB.p_mech(v) for v in VS}


def J_grid(m, f, R, vmax, dsmax, idle=None, v_fix=None, ds_mode="opt"):
    """J over the (Delta s, v) grid for clock f; inf where infeasible. ds_mode 'b2b': Delta s = v L only."""
    L, E = m.L[f], m.E[f]
    Pi = m.P[idle if idle is not None else f]
    vs = VS[VS <= min(RB.v_max, vmax) + 1e-9] if v_fix is None else np.array([min(v_fix, vmax)])
    pm = np.array([RB.p_mech(v) for v in vs])
    if ds_mode == "b2b":
        ds = (vs * L)[None, :]
    else:
        ds = DS[:, None]
    V = vs[None, :]
    T = ds / V
    ok = (T >= L - 1e-9) & (ds + V * (L + RB.t_act) + V ** 2 / (2 * RB.a) + RB.margin <= R + 1e-9) & (ds <= dsmax + 1e-9)
    J = (E + Pi * (T - L) + pm[None, :] * T) / ds
    return np.where(ok, J, np.inf), np.broadcast_to(ds, J.shape), np.broadcast_to(V, J.shape)


def best(m, R, vmax, dsmax, gpus, idles="same", v_fix=None, ds_mode="opt"):
    """idles: 'same' (f_idle = f_act) or an iterable of idle clocks searched jointly with f_act."""
    out = None
    pairs = [(f, f) for f in gpus] if idles == "same" else [(f, fi) for f in gpus for fi in idles]
    for f, idle in pairs:
        J, ds, V = J_grid(m, f, R, vmax, dsmax, idle, v_fix, ds_mode)
        if v_fix is not None and not np.isfinite(J).any():
            # fixed-speed policies slow down only as far as C2 needs (the largest feasible speed below v_fix)
            for vv in VS[::-1]:
                if vv > v_fix:
                    continue
                J, ds, V = J_grid(m, f, R, vmax, dsmax, idle, vv, ds_mode)
                if np.isfinite(J).any():
                    break
        k = np.unravel_index(np.argmin(J), J.shape)
        if np.isfinite(J[k]) and (out is None or J[k] < out[0]):
            out = (float(J[k]), f, idle, float(ds[k]), float(V[k]))
    return out


def solve_policy(m, pol, R, vmax, dsmax):
    fmax = max(m.gpus)
    if pol == "Max-Rate":
        return best(m, R, vmax, dsmax, [fmax], v_fix=RB.v_nom, ds_mode="b2b")
    if pol == "Speed-only":
        return best(m, R, vmax, dsmax, [fmax], ds_mode="b2b")
    if pol == "Speed+DVFS":
        return best(m, R, vmax, dsmax, m.gpus, ds_mode="b2b")
    if pol == "Interval-only":
        return best(m, R, vmax, dsmax, [fmax], v_fix=RB.v_nom)
    if pol == "Interval+Speed":
        return best(m, R, vmax, dsmax, [fmax])
    if pol == "DVFS-only":
        return best(m, R, vmax, dsmax, m.gpus, m.gpus, v_fix=RB.v_nom, ds_mode="b2b")
    if pol == "I+S+Active":
        return best(m, R, vmax, dsmax, m.gpus)
    if pol == "I+S+Idle":
        return best(m, R, vmax, dsmax, [fmax], m.gpus)
    if pol == "EnVE-P":
        return best(m, R, vmax, dsmax, m.gpus, m.gpus)
    raise ValueError(pol)


def replay(m, pol, sol, R):
    """Energy per metre and violation share on every measured repetition (actual latency, median energy)."""
    _, f, fi, ds, v = sol
    Pi = m.P[fi]
    T = ds / v
    budget = min(T, (R - RB.margin - ds - v * RB.t_act - v ** 2 / (2 * RB.a)) / v)
    Ls = m.reps[f]
    viol = float((Ls > budget + 1e-9).mean())
    J = np.mean([(m.E[f] + Pi * max(T - l, 0) + RB.p_mech(v) * T) / ds for l in Ls])
    return J, viol, budget


def run(q=1.0):
    rows = []
    for vk in VLMS:
        for ik, (inp, n) in INPUTS.items():
            m = Model(vk, inp, n, q)
            for vmax in VMAX_ENV:
                for dsmax in DSMAX_ENV:
                    for R in R_GRID:
                        for pol in POLICIES:
                            sol = solve_policy(m, pol, R, vmax, dsmax)
                            r = dict(vlm=MODELS[vk][0], input=ik, q_plan=q, R=R, v_max=vmax, ds_max=dsmax, policy=pol,
                                     feasible=sol is not None)
                            if sol is not None:
                                J, f, fi, ds, v = sol
                                Jr, viol, budget = replay(m, pol, sol, R)
                                L = m.L[f]
                                r.update(J=J, gpu=f, idle_gpu=fi, ds=ds, v=v, T=ds / v, L=L, duty=L / (ds / v), rate_per_m=1 / ds,
                                         J_replay=Jr, viol=viol, slack=budget - L,
                                         J_board=(m.E[f] + m.P[fi] * (ds / v - L)) / ds,
                                         J_mech=RB.p_mech(v) / v)
                            rows.append(r)
    return pd.DataFrame(rows)


def summarize(S):
    k = ["vlm", "input", "q_plan", "R", "v_max", "ds_max"]
    ref = S[S.policy == "Max-Rate"].set_index(k).J
    ref2 = S[S.policy == "Interval+Speed"].set_index(k).J
    ref3 = S[S.policy == "Speed+DVFS"].set_index(k).J
    S = S.set_index(k)
    S["save_vs_maxrate"] = 100 * (1 - S.J / ref.reindex(S.index))
    S["save_vs_interval_speed"] = 100 * (1 - S.J / ref2.reindex(S.index))
    S["save_vs_speed_dvfs"] = 100 * (1 - S.J / ref3.reindex(S.index))
    return S.reset_index()


def figures(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    col = {"Max-Rate": "#7f7f7f", "Speed-only": "#9edae5", "Speed+DVFS": "#17becf", "Interval-only": "#ffbb78", "Interval+Speed": "#2a6fdb",
           "DVFS-only": "#c5b0d5", "I+S+Active": "#8c6bb1", "I+S+Idle": "#2ca02c", "EnVE-P": "#d62728"}
    d = S[(S.input == MAIN_INPUT) & (S.q_plan == 1.0)]
    vlms = list(dict.fromkeys(d.vlm))
    envs = [(5.0, np.inf), (3.0, np.inf), (1.2, np.inf), (5.0, 2.0)]
    fig, ax = plt.subplots(6, len(envs) * len(vlms), figsize=(17, 11.5), sharex=True)
    for j, ((vmax, dsm), v) in enumerate([(e, v) for e in envs for v in vlms]):
        g = d[(d.vlm == v) & (d.v_max == vmax) & (d.ds_max == dsm)]
        for pol in POLICIES:
            h = g[g.policy == pol].sort_values("R")
            ax[0, j].plot(h.R, h.J, "-o", ms=2.5, lw=1.3, color=col[pol], label=pol)
            if pol in ("Interval+Speed", "I+S+Active", "EnVE-P", "Max-Rate"):
                ax[1, j].plot(h.R, h.ds, "-o", ms=2.5, lw=1.3, color=col[pol])
                ax[2, j].plot(h.R, h.v, "-o", ms=2.5, lw=1.3, color=col[pol])
                ax[3, j].plot(h.R, h.gpu, "-o", ms=2.5, lw=1.3, color=col[pol])
                ax[4, j].plot(h.R, h.idle_gpu, "-o", ms=2.5, lw=1.3, color=col[pol])
            if pol in ("I+S+Active", "I+S+Idle", "EnVE-P", "Speed+DVFS"):
                ax[5, j].plot(h.R, h.save_vs_interval_speed, "-o", ms=2.5, lw=1.3, color=col[pol])
        ax[0, j].set_title(f"{v}\nv_max {vmax} m/s, Δs_max {'∞' if not np.isfinite(dsm) else f'{dsm:g} m'}", fontsize=8)
        ax[5, j].set_xlabel("semantic horizon R [m]")
        for a in ax[:, j]:
            a.grid(alpha=.3, lw=.5)
    for a, lab in zip(ax[:, 0], ["J [J/m]", "Δs* [m]", "v* [m/s]", "f_act* [MHz]", "f_idle* [MHz]", "DVFS gain vs\nInterval+Speed [%]"]):
        a.set_ylabel(lab)
    h, l_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, ncol=9, loc="lower center")
    fig.suptitle(f"Periodic inference: optimal (Δs, v, f_act, f_idle) vs environment ({MAIN_INPUT}; measured Jetson tables, "
                 "latency = largest of the repetitions; DARO drive model)", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(PAPER / "figs" / "periodic_opt.pdf")
    plt.close(fig)
    # landscape: J over (Delta s, v) for 918 MHz and the EnVE-P clock, R = 8 m
    m = Model(VLMS[0], *INPUTS[MAIN_INPUT])
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for a, f in zip(ax, (918, 612, 306)):
        J, ds, V = J_grid(m, f, 8.0, 3.0, np.inf)
        Jm = np.ma.masked_invalid(np.where(np.isfinite(J), J, np.nan))
        im = a.pcolormesh(VS[VS <= 3.0 + 1e-9], DS, Jm, shading="auto", cmap="viridis", vmin=np.nanmin(Jm), vmax=np.nanmin(Jm) * 2.5)
        k = np.unravel_index(np.nanargmin(np.where(np.isfinite(J), J, np.nan)), J.shape)
        a.plot(V[k], ds[k], "r*", ms=10)
        a.set_title(f"{f} MHz\nJ* = {J[k]:.2f} J/m at Δs {ds[k]:.2f} m, v {V[k]:.2f} m/s", fontsize=8)
        a.set_xlabel("v [m/s]")
        a.set_ylim(0, 8)
    ax[0].set_ylabel("Δs [m]")
    fig.colorbar(im, ax=ax, label="J [J/m] (white: infeasible)")
    fig.suptitle(f"{MODELS[VLMS[0]][0]}, {MAIN_INPUT}, R = 8 m: feasible region (C1: Δs ≥ vL, C2: safety / freshness) "
                 "and energy", fontsize=8.5, y=1.02)
    fig.savefig(PAPER / "figs" / "periodic_landscape.pdf")
    plt.close(fig)


def main():
    S = pd.concat([summarize(run(1.0)), summarize(run(0.5))], ignore_index=True)
    S.to_csv(RESULTS / "periodic_opt.csv", index=False)
    figures(S)
    d = S[(S.input == MAIN_INPUT) & (S.q_plan == 1.0) & (S.ds_max == np.inf)]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    print(d[["vlm", "v_max", "R", "policy", "feasible", "J", "gpu", "ds", "v", "duty", "save_vs_maxrate",
             "save_vs_interval_speed", "viol"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
