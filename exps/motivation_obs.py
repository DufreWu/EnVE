r"""Motivation figures for Observations 2 and 3 (existing measured data; no new measurements).

Observation 2  GPU frequency x workload -> inference latency and energy (Jetson Orin NX, CPU 576 MHz,
               data/vlm_matrix*.csv): latency L(f) (median of the repetitions, band = min-max), request energy
               E_req(f) (median), net energy above idle E_req(f) - P_idle(306) L(f), and idle board power P_idle(f).
Observation 3  Motion speed x inference interval -> energy per distance (EPD, J/m), on the measured tables and the
               measured steady-speed drive-power fit (methods/loco.py): (a) EPD vs v for fixed intervals (no safety
               constraint), (b) EPD along the safety / freshness boundary C2 for several semantic horizons R
               (Delta s = Delta s*(v) = R - margin - v (L + t_act) - v^2 / 2a), 918 MHz requests, idle at 306 MHz.

  python exps/motivation_obs.py -> paper/figs/motivation_obs2_compute.pdf, paper/figs/motivation_obs3_motion.pdf,
                                    results/motivation_obs2.csv, results/motivation_obs3.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exps.eval_tasks import MODELS  # noqa: E402
from exps.periodic_opt import RB, Model  # noqa: E402
from utils.paths import PAPER, RESULTS  # noqa: E402

VLMS = ("qwen25vl3b", "qwen3vl4b")
WORK = {"224 px, 128 prompt tok": ("224x168 x1 t128", 16), "448 px, 128 prompt tok": ("448x336 x1 t128", 16),
        "672 px, 128 prompt tok": ("672x504 x1 t128", 16)}
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]          # categorical slots 1-3 (+ violet for a 4th line)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MAIN = "448x336 x1 t128"


def style(plt):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
                         "legend.frameon": False})


def obs2():
    rows = []
    for vk in VLMS:
        for wk, (inp, n) in WORK.items():
            m = Model(vk, inp, n, q=0.5)
            for f in m.gpus:
                r = m.reps[f]
                rows.append(dict(vlm=MODELS[vk][0], workload=wk, gpu=f, L=m.L[f], L_min=r.min(), L_max=r.max(),
                                 E=m.E[f], P_idle=m.P[f], E_net_idle306=m.E[f] - m.P[m.f_lo] * m.L[f],
                                 E_net_same=m.E[f] - m.P[f] * m.L[f], n_rep=len(r)))
    return pd.DataFrame(rows)


def obs3():
    rows = []
    vs = np.round(np.arange(0.1, 5.0 + 1e-9, 0.05), 3)
    for vk in VLMS:
        m = Model(vk, MAIN, 16, q=1.0)
        f, fi = max(m.gpus), m.f_lo
        L, E, Pi = m.L[f], m.E[f], m.P[fi]
        pm = np.array([RB.p_mech(v) for v in vs])
        for name, ds in (("back-to-back (Δs = vL)", vs * L), ("Δs = 2 m", np.full(vs.size, 2.0)),
                         ("Δs = 5 m", np.full(vs.size, 5.0)), ("Δs = 10 m", np.full(vs.size, 10.0))):
            T = ds / vs
            ok = T >= L - 1e-9
            J = (E + Pi * (T - L) + pm * T) / ds
            for v, j, o, d in zip(vs, J, ok, ds):
                rows.append(dict(vlm=MODELS[vk][0], panel="fixed interval", curve=name, v=v, ds=d,
                                 J=j if o else np.nan))
        for R in (5.0, 10.0, 20.0):
            ds = R - RB.margin - vs * (L + RB.t_act) - vs ** 2 / (2 * RB.a)
            ok = (ds >= vs * L) & (ds > 0)
            T = np.where(ok, ds / vs, np.nan)
            J = (E + Pi * (T - L) + pm * T) / np.where(ok, ds, np.nan)
            for v, j, d in zip(vs, J, ds):
                rows.append(dict(vlm=MODELS[vk][0], panel="C2 boundary", curve=f"R = {R:g} m", v=v,
                                 ds=d if d > 0 else np.nan, J=j))
    return pd.DataFrame(rows)


def fig2(D, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    vlms = list(dict.fromkeys(D.vlm))
    fig, ax = plt.subplots(len(vlms), 4, figsize=(11, 4.9), sharex=True)
    for i, v in enumerate(vlms):
        g = D[D.vlm == v]
        for c, wk in zip(SERIES, WORK):
            h = g[g.workload == wk].sort_values("gpu")
            ax[i, 0].fill_between(h.gpu, h.L_min, h.L_max, color=c, alpha=.15, lw=0)
            ax[i, 0].plot(h.gpu, h.L, "-o", ms=4, color=c, label=wk)
            ax[i, 1].plot(h.gpu, h.E, "-o", ms=4, color=c)
            ax[i, 2].plot(h.gpu, h.E_net_idle306, "-o", ms=4, color=c)
        h = g[g.workload == list(WORK)[0]].sort_values("gpu")
        ax[i, 3].plot(h.gpu, h.P_idle, "-o", ms=4, color=INK2)
        ax[i, 0].set_ylabel(f"{v}\nlatency L [s]")
        ax[i, 1].set_ylabel("request energy E_req [J]")
        ax[i, 2].set_ylabel("E_req − P_idle(306)·L [J]")
        ax[i, 3].set_ylabel("idle board power [W]")
        for a in ax[i]:
            a.set_ylim(bottom=0) if a is not ax[i, 3] else None
    for a in ax[-1]:
        a.set_xlabel("GPU clock [MHz]")
    ax[0, 0].set_title("(a) latency (band: min–max of reps)", fontsize=8, loc="left")
    ax[0, 1].set_title("(b) energy per request", fontsize=8, loc="left")
    ax[0, 2].set_title("(c) energy above idle at 306 MHz", fontsize=8, loc="left")
    ax[0, 3].set_title("(d) idle power", fontsize=8, loc="left")
    h, l_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=3, loc="lower center")
    fig.suptitle("Observation 2: GPU clock and workload set inference latency and energy (Jetson Orin NX, CPU 576 MHz, "
                 "16 output tokens, measured)", fontsize=8.5, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(path)
    plt.close(fig)


def fig3(D, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    vlms = list(dict.fromkeys(D.vlm))
    fig, ax = plt.subplots(len(vlms), 2, figsize=(9, 5.2), sharex=True)
    for i, v in enumerate(vlms):
        for j, panel in enumerate(("fixed interval", "C2 boundary")):
            g = D[(D.vlm == v) & (D.panel == panel)]
            for c, (curve, h) in zip(SERIES, g.groupby("curve", sort=False)):
                a = ax[i, j]
                a.plot(h.v, h.J, color=c, label=curve)
                k = h.J.idxmin()
                if np.isfinite(h.J[k]):
                    a.plot(h.v[k], h.J[k], "o", ms=6, color=c, mec="white", mew=1.5)
            ax[i, j].set_ylim(0, 40)
        ax[i, 0].set_ylabel(f"{v}\nenergy per distance [J/m]")
    ax[0, 0].set_title("(a) fixed interval Δs, no safety constraint", fontsize=8, loc="left")
    ax[0, 1].set_title("(b) largest safe interval Δs*(v) under horizon R (C2)", fontsize=8, loc="left")
    for a in ax[-1]:
        a.set_xlabel("speed v [m/s]")
    for j in range(2):
        ax[0, j].legend(ncol=2, fontsize=7, loc="upper right")
    fig.suptitle("Observation 3: speed and inference interval jointly set energy per distance (dot: optimum)\n"
                 "448 px, 918 MHz requests, idle 306 MHz; measured Jetson tables, measured drive-power fit", fontsize=8.5,
                 color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def main():
    D2, D3 = obs2(), obs3()
    D2.to_csv(RESULTS / "motivation_obs2.csv", index=False)
    D3.to_csv(RESULTS / "motivation_obs3.csv", index=False)
    fig2(D2, PAPER / "figs" / "motivation_obs2_compute.pdf")
    fig3(D3, PAPER / "figs" / "motivation_obs3_motion.pdf")
    pd.set_option("display.width", 200)
    print(D2.round(2).to_string(index=False))
    s = D3.dropna(subset=["J"]).loc[lambda d: d.groupby(["vlm", "panel", "curve"]).J.idxmin()]
    print(s.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
