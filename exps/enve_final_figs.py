"""Publication figures of the consolidated EnVE evaluation (existing measurements and result tables only).

    paper/figs/final_hw.pdf          hardware characterisation: request latency and energy vs GPU clock (per input
                                     class), idle board power vs GPU clock (Jetson, measured)
    paper/figs/final_predictor.pdf   latency predictor on held-out workloads: max under-estimation and mean
                                     over-prediction per predictor (LOO / leave-group-out)
    paper/figs/final_qos.pdf         energy saving vs Max-Fixed [class] and vs Max-Adaptive [opt] on the common
                                     serviceable set, with event coverage, for three observability models
    paper/figs/final_ablation.pdf    incremental saving: resolution, speed, active DVFS + predictor, idle clock
    paper/figs/final_feasibility.pdf event / complete-route feasibility vs QoS requirement

  python exps/enve_final_figs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exps.eval_tasks import MODELS  # noqa: E402
from methods.enve import Profile  # noqa: E402
from utils.paths import PAPER, RESULTS  # noqa: E402
from utils.vlm_data import MEASURED, Safety, load  # noqa: E402

FIG = PAPER / "figs"
VLM_COL = {"Qwen2.5-VL-3B": "#2a6fdb", "Qwen3-VL-4B": "#d9822b"}
SITES = ["office", "warehouse", "hospital"]
CFGS = {"geo10": "ideal geometric (10 px)", "insp-nominal-q0.90": "synthetic insp, nominal, q=0.90",
        "insp-conservative-q0.70": "synthetic insp, conservative, q=0.70"}
POL_COL = {"Max-Adaptive [class]": "#aec7e8", "Max-Adaptive [opt]": "#2a6fdb", "EnVE-1Clk [opt]": "#17becf",
           "EnVE-cons [opt]": "#d62728", "Oracle [opt]": "#2ca02c"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def hw():
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.0))
    for v in ("qwen25vl3b", "qwen3vl4b"):
        name = MODELS[v][0]
        _, agg, _ = load(MODELS[v][1], Safety(q=0.95))
        p = Profile(agg, 576, MEASURED)
        for inp, ls in (("224x168 x1 t128", ":"), ("448x336 x1 t128", "-"), ("672x504 x2 t512", "--")):
            ax[0].plot(p.gpus, [p.L(f, inp, 16) for f in p.gpus], ls, marker="o", ms=3, color=VLM_COL[name],
                       label=f"{name}, {inp}")
            ax[1].plot(p.gpus, [p.E(f, inp, 16) for f in p.gpus], ls, marker="o", ms=3, color=VLM_COL[name])
        ax[2].plot(p.gpus, [p.p_idle[f] for f in p.gpus], "-", marker="o", ms=3, color=VLM_COL[name], label=name)
    ax[0].set_ylabel("request latency, p95 [s]")
    ax[1].set_ylabel("request energy (VDD_IN) [J]")
    ax[2].set_ylabel("idle board power [W]")
    ax[0].set_yscale("log")
    ax[1].set_yscale("log")
    for a in ax:
        a.set_xlabel("GPU clock [MHz] (CPU 576 MHz)")
        a.grid(alpha=.3, lw=.5)
    ax[2].legend(frameon=False)
    h, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, ncol=3, loc="lower center", fontsize=7)
    fig.suptitle("Jetson Orin NX, measured (16 output tokens): latency x2.5-2.7 from 918 to 306 MHz, request energy "
                 "lowest at 918 MHz for all 36 inputs; idle 5.68 -> 4.87 W", fontsize=8)
    fig.tight_layout(rect=(0, 0.14, 1, 0.94))
    fig.savefig(FIG / "final_hw.pdf")
    plt.close(fig)


def predictor():
    M = pd.read_csv(RESULTS / "latency_predictor_eval.csv")
    order = ["token", "token-cons", "frame", "frame-cons"]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.0), sharey=True)
    for j, sch in enumerate(("LOO", "LGO")):
        a = ax[j]
        y = np.arange(len(order))
        for i, (v, col) in enumerate(VLM_COL.items()):
            d = M[(M.scheme == sch) & (M.vlm == v)].set_index("predictor").reindex(order)
            a.barh(y + (i - .5) * .38, 100 * d.max_under_rel, .36, color=col, label=f"{v}: max under-estimation")
            a.barh(y + (i - .5) * .38, 100 * d.mean_over_rel, .36, color=col, alpha=.35,
                   label=f"{v}: mean over-prediction (energy margin)")
        a.axvline(0, color="#444", lw=.6)
        a.set_yticks(y)
        a.set_yticklabels(order)
        a.invert_yaxis()
        a.set_title({"LOO": "leave one input out", "LGO": "leave one (resolution, frames) group out"}[sch])
        a.set_xlabel("guarded latency vs measured p100 [%]")
        a.grid(axis="x", alpha=.3, lw=.5)
    h, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, ncol=2, loc="lower center", fontsize=7)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(FIG / "final_predictor.pdf")
    plt.close(fig)


def qos(M):
    pols = ["Max-Adaptive [class]", "Max-Adaptive [opt]", "EnVE-1Clk [opt]", "EnVE-cons [opt]", "Oracle [opt]"]
    vlms = list(VLM_COL)
    fig, ax = plt.subplots(2, len(CFGS), figsize=(11, 6.2), sharey="row")
    for j, (cfg, title) in enumerate(CFGS.items()):
        for row, (metric, lab) in enumerate((("save_mf", "saving vs Max-Fixed [class] [%]"),
                                             ("save_ma", "saving vs Max-Adaptive [opt] [%]"))):
            a = ax[row, j]
            x = np.arange(len(SITES) * len(vlms))
            w = 0.8 / len(pols)
            for k, pol in enumerate(pols):
                vals, lo, hi = [], [], []
                for s in SITES:
                    for v in vlms:
                        r = M[(M.config == cfg) & (M.site == s) & (M.vlm == v) & (M.policy == pol)]
                        vals.append(r[metric].iloc[0] if len(r) else np.nan)
                        lo.append(r[metric + "_lo"].iloc[0] if len(r) else np.nan)
                        hi.append(r[metric + "_hi"].iloc[0] if len(r) else np.nan)
                vals, lo, hi = map(np.array, (vals, lo, hi))
                a.bar(x + (k - 2) * w, vals, w * .9, color=POL_COL[pol], label=pol,
                      yerr=[vals - lo, hi - vals], error_kw=dict(lw=.6, capsize=1))
            a.axhline(0, color="#444", lw=.6)
            a.set_xticks(x)
            labs = []
            for s in SITES:
                for v in vlms:
                    r = M[(M.config == cfg) & (M.site == s) & (M.vlm == v) & (M.policy == "EnVE-cons [opt]")]
                    cov = r.common_events.iloc[0] / r.n_events.iloc[0] if len(r) else np.nan
                    labs.append(f"{s[:4]}\n{v.split('-')[0][4:]}\ncov {cov:.0%}" if np.isfinite(cov) else
                                f"{s[:4]}\n{v.split('-')[0][4:]}\ninfeasible")
            a.set_xticklabels(labs, fontsize=6.5)
            a.grid(axis="y", alpha=.3, lw=.5)
            if j == 0:
                a.set_ylabel(lab)
            if row == 0:
                a.set_title(title, fontsize=8)
    h, l_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, ncol=5, loc="lower center")
    fig.suptitle("Energy saving on the common serviceable decision set (cov = share of decisions served by every "
                 "main policy; 95 % CI over routes)", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(FIG / "final_qos.pdf")
    plt.close(fig)


def ablation(M):
    steps = [("Max-Fixed [class]", "Max-Adaptive [class]", "speed"),
             ("Max-Adaptive [class]", "Max-Adaptive [opt]", "resolution"),
             ("Max-Adaptive [opt]", "EnVE-1Clk [opt]", "active DVFS + predictor"),
             ("EnVE-1Clk [opt]", "EnVE-cons [opt]", "idle clock"),
             ("EnVE-cons [opt]", "Oracle [opt]", "gap to measured-table reference")]
    cols = ["#9edae5", "#ffbb78", "#c5b0d5", "#d62728", "#c7c7c7"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for j, cfg in enumerate(("geo10", "insp-nominal-q0.90")):
        a = ax[j]
        labels, xs = [], 0
        for s in SITES:
            for v in VLM_COL:
                d = M[(M.config == cfg) & (M.site == s) & (M.vlm == v)].set_index("policy")
                if d.J_common.isna().all():
                    continue
                ref = d.loc["Max-Fixed [class]", "J_common"]
                bottom = 0.0
                for (p0, p1, lab), c in zip(steps, cols):
                    inc = 100 * (d.loc[p0, "J_common"] - d.loc[p1, "J_common"]) / ref
                    a.bar(xs, inc, .7, bottom=bottom if inc >= 0 else bottom + inc, color=c,
                          label=lab if xs == 0 else None, edgecolor="white", lw=.5)
                    bottom += inc if inc >= 0 else 0
                labels.append(f"{s[:4]}\n{v.split('-')[0][4:]}")
                xs += 1
        a.set_xticks(range(len(labels)))
        a.set_xticklabels(labels, fontsize=7)
        a.set_title(CFGS[cfg], fontsize=8)
        a.grid(axis="y", alpha=.3, lw=.5)
        a.axhline(0, color="#444", lw=.6)
    ax[0].set_ylabel("share of Max-Fixed [class] energy saved [%]")
    h, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, ncol=5, loc="lower center", fontsize=7)
    fig.suptitle("Where the saving comes from (common serviceable set; steps add up to the Oracle saving; "
                 "negative steps drawn below 0)", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(FIG / "final_ablation.pdf")
    plt.close(fig)


def feasibility(M):
    fig, ax = plt.subplots(2, 3, figsize=(10, 5), sharex=True, sharey=True)
    xs = [("geo10", "geo\n10px"), ("insp-nominal-q0.70", "0.70"), ("insp-nominal-q0.80", "0.80"),
          ("insp-nominal-q0.90", "0.90"), ("insp-nominal-q0.95", "0.95")]
    for i, v in enumerate(VLM_COL):
        for j, s in enumerate(SITES):
            a = ax[i, j]
            for var, ls in (("nominal", "-"), ("conservative", "--")):
                cf = [c.replace("nominal", var) for c, _ in xs]
                for pol, col, metric, lab in (("Max-Fixed [class]", "#7f7f7f", "event_feasibility", "class res.: events"),
                                              ("EnVE-cons [opt]", "#d62728", "event_feasibility", "any res.: events"),
                                              ("EnVE-cons [opt]", "#ff9896", "route_feasibility", "any res.: complete routes")):
                    y = [M[(M.config == c) & (M.vlm == v) & (M.site == s) & (M.policy == pol)][metric].mean() for c in cf]
                    a.plot(range(len(xs)), y, ls, marker="o", ms=3, color=col, label=f"{lab} ({var})")
            a.set_xticks(range(len(xs)))
            a.set_xticklabels([l_ for _, l_ in xs])
            a.set_ylim(-0.03, 1.03)
            a.grid(alpha=.3, lw=.5)
            if i == 0:
                a.set_title(s)
            if j == 0:
                a.set_ylabel(f"{v}\nfeasible share")
            if i == 1:
                a.set_xlabel("required success q_min (synthetic insp model)")
    h, l_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, ncol=3, loc="lower center", fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "final_feasibility.pdf")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    hw()
    predictor()
    M = pd.read_csv(RESULTS / "enve_final_metrics.csv")
    qos(M)
    ablation(M)
    feasibility(M)


if __name__ == "__main__":
    main()
