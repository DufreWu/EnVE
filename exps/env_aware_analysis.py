"""Environment-aware optimisation directions under the current power models (analysis only, no new measurements).

Models: measured Jetson Orin NX tables (data/vlm_matrix*.csv: p95 latency, median request energy, idle power per
GPU clock at a fixed CPU clock) + DARO drive model (methods/loco.py), segment model of methods/problem.py with the
robot's braking rule  v (L + t_act) + v^2 / 2a + margin <= D_safe.  Knobs: GPU clock f, speed v.

Environment = what the scene sets per decision:
    D_safe   safe / free distance ahead (clearance, visibility)          [m]
    D        distance between VLM decisions (decision density)           [m]
    workload input resolution / output tokens (scene complexity)
    v_lim    local speed limit (site rule)

For each environment point: the exact optimum (f*, v*) (methods.enve.solve, measured values = Oracle) and the
energy of environment-unaware policies, all with the same braking rule (late answers stop and wait):
    Max-Race     f = max, v = largest safe speed                  (race-to-idle + fastest safe motion)
    Max-Speed    f = max, v optimised                             (speed adaptation only)
    DVFS-only    v = v_nom (1 m/s, or the largest safe speed if lower), f optimised
    Nominal-opt  (f, v) optimal for the nominal environment (D_safe = 5 m, D = 10 m), applied everywhere

  python exps/env_aware_analysis.py   -> results/env_aware_sweep.csv, results/env_aware_summary.csv,
                                         paper/figs/env_aware_regimes.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exps.eval_tasks import _load  # noqa: E402
from methods.enve import solve  # noqa: E402
from methods.problem import Event, Robot  # noqa: E402
from utils.paths import RESULTS  # noqa: E402

VLMS = {"qwen25vl3b": "Qwen2.5-VL-3B", "qwen3vl4b": "Qwen3-VL-4B"}
CPU = 576
D_SAFE = np.round(np.geomspace(1.0, 20.0, 25), 3)
D_SEG = (2.0, 5.0, 10.0, 20.0)
WORK = {"224 direct": ("224x168 x1 t128", 8), "448 direct": ("448x336 x1 t128", 8),
        "448 reason": ("448x336 x1 t128", 32), "672 reason": ("672x504 x1 t128", 32)}
NOMINAL = dict(D_safe=5.0, D=10.0)
FIG = Path(__file__).resolve().parents[1] / "paper" / "figs" / "env_aware_regimes.pdf"


def evaluate(rb, prof, ev, f, v):
    L, E = prof.L(f, ev.inp, ev.n_act), prof.E(f, ev.inp, ev.n_act)
    return rb.segment(L, E, prof.p_idle[f], v, ev)


def v_safe(rb, prof, ev, f):
    L = prof.L(f, ev.inp, ev.n_act)
    return min(rb.v_max, ev.v_max, rb.v_cap(L, ev.D_safe, ev.D))


def run():
    rb = Robot(constraint="braking")
    rows = []
    for vk, vname in VLMS.items():
        _, prof = _load(vk, CPU, 0.95)
        gpus = prof.gpus
        LEm = lambda ev: (lambda f: (prof.L(f, ev.inp, ev.n_act), prof.E(f, ev.inp, ev.n_act)))  # noqa: E731
        for wk, (inp, n) in WORK.items():
            n_vis, n_txt = (int(x) for x in prof.inputs.loc[inp])
            mk = lambda D_safe, D: Event(inp, n_vis, n_txt, n, D_safe, D)  # noqa: E731
            ev0 = mk(**NOMINAL)
            f0, v0, _, _ = solve(ev0, gpus, LEm(ev0), prof.p_idle, rb)
            for D in D_SEG:
                for Ds in D_SAFE:
                    ev = mk(Ds, D)
                    f, v, J, ok = solve(ev, gpus, LEm(ev), prof.p_idle, rb)
                    s = evaluate(rb, prof, ev, f, v)
                    fmax = max(gpus)
                    pols = {}
                    vr = max(v_safe(rb, prof, ev, fmax), rb.v_min)
                    pols["Max-Race"] = evaluate(rb, prof, ev, fmax, vr)
                    fm, vm, _, _ = solve(ev, [fmax], LEm(ev), prof.p_idle, rb)
                    pols["Max-Speed"] = evaluate(rb, prof, ev, fm, vm)
                    best = None
                    for g in gpus:
                        vv = max(min(rb.v_nom, v_safe(rb, prof, ev, g)), rb.v_min)
                        r = evaluate(rb, prof, ev, g, vv)
                        if best is None or r["J"] < best["J"]:
                            best = r
                    pols["DVFS-only"] = best
                    pols["Nominal-opt"] = evaluate(rb, prof, ev, f0, v0)
                    L = prof.L(f, inp, n)
                    cap = rb.v_cap(L, Ds)
                    v_unc = rb.v_unc(prof.p_idle[f])
                    regime = ("stop" if not ok else "v_max" if v >= rb.v_max - 1e-6 and cap > rb.v_max
                              else "safety-bound" if cap < v_unc else "free")
                    row = dict(vlm=vname, work=wk, D=D, D_safe=Ds, f=f, v=v, J=J, J_comp=s["J_comp"],
                               J_mech=s["J_mech"], T_per_m=s["T"] / D, feasible=ok, regime=regime,
                               L=L, f_nominal=f0, v_nominal=v0)
                    for k, r in pols.items():
                        row[f"J_{k}"] = r["J"]
                        row[f"regret_{k}_pct"] = 100 * (r["J"] / J - 1)
                        row[f"stop_{k}"] = r["stop"]
                    rows.append(row)
    return pd.DataFrame(rows)


def figure(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = S[(S.D == 10.0) & (S.work == "448 reason")]
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True)
    col = {"Qwen2.5-VL-3B": "#2a6fdb", "Qwen3-VL-4B": "#d9822b"}
    for vname, g in d.groupby("vlm"):
        c = col[vname]
        ax[0, 0].plot(g.D_safe, g.f, "-o", ms=3, color=c, label=vname)
        ax[0, 1].plot(g.D_safe, g.v, "-o", ms=3, color=c)
        ax[1, 0].plot(g.D_safe, g.J, "-", color=c, lw=2)
        ax[1, 0].plot(g.D_safe, g.J_comp, "--", color=c, lw=1)
        for k, ls in (("Max-Race", "-"), ("DVFS-only", ":"), ("Nominal-opt", "--")):
            ax[1, 1].plot(g.D_safe, g[f"regret_{k}_pct"], ls, color=c, lw=1.5,
                          label=k if vname == "Qwen2.5-VL-3B" else None)
    ax[0, 0].set_ylabel("optimal GPU clock [MHz]")
    ax[0, 1].set_ylabel("optimal speed [m/s]")
    ax[1, 0].set_ylabel("J* [J/m] (dashed: compute part)")
    ax[1, 1].set_ylabel("extra energy vs optimum [%]")
    ax[1, 1].set_yscale("symlog", linthresh=10)
    ax[0, 0].legend(fontsize=7, frameon=False)
    ax[1, 1].legend(fontsize=7, frameon=False)
    for a in ax.flat:
        a.set_xscale("log")
        a.grid(alpha=.3, lw=.5)
    for a in ax[1]:
        a.set_xlabel("safe distance D_safe [m]")
    fig.suptitle("448 px, reasoning answer (32 tok), decision every 10 m, braking rule", fontsize=9)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG)


def main():
    S = run()
    S.to_csv(RESULTS / "env_aware_sweep.csv", index=False)
    pols = ["Max-Race", "Max-Speed", "DVFS-only", "Nominal-opt"]
    agg = S.groupby(["vlm", "work", "D", "regime"]).agg(
        n=("J", "size"), Ds_lo=("D_safe", "min"), Ds_hi=("D_safe", "max"), f=("f", "median"),
        v=("v", "median"), J=("J", "median"),
        **{f"regret_{k}": (f"regret_{k}_pct", "median") for k in pols}).reset_index()
    agg.to_csv(RESULTS / "env_aware_summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    print(agg.round(2).to_string(index=False))
    figure(S)


if __name__ == "__main__":
    main()
