"""Does inference density change what each EnVE mechanism contributes? (model-based; measured Jetson tables,
segment model of methods/problem.py, DARO drive model; no new measurements, no accuracy model)

One request per segment of length D (distance per inference); the next request cannot start before the previous
one ends (a request longer than the segment slows or stops the robot). Two application modes share the model:
    Mode A  semantic navigation, event-triggered: the answer is due D_safe = min(D, 5 m) before the decision
            boundary (scene-given deadline distance), braking rule v (L + t_act) + v^2/2a + margin <= D_safe
    Mode B  continuous semantic perception, periodic / motion-triggered: a fresh semantic update every D metres
            (freshness: the answer of one update must be in before the robot has moved D), D_safe = D, no braking
            margin (constraint "paper": v L <= D)
Sweeping D from 0.5 m to 40 m moves from dense (back-to-back inference) to sparse inference; the realised
inference duty cycle rho = L / T (share of time the VLM is running, EnVE's solution) is reported.
Workload: 1 frame, 128 prompt tokens, 16 output tokens; class resolution 448 px, resolution knob over
{336, 448, 672} (one step down allowed: semantic feasibility of 224 px is not assumed); sensitivity: 32 output
tokens / 512 prompt tokens, and resolution over all four widths.
Ablation chain (all policies plan on the MEASURED tables, so the steps isolate mechanisms, not predictors):
    Max-Fixed [class]     918 MHz, idles at 918, 1 m/s (stops when late)
    Max-Adaptive [class]  + speed
    Max-Adaptive [opt]    + resolution
    EnVE-1Clk [opt]       + active DVFS (request clock = idle clock, chosen per segment)
    EnVE [opt]            + idle clock (idle at the lowest-power clock, 306 MHz)
The two DVFS mechanisms interact (a single shared clock that is lowered also lowers the idle power), so their
split is order-dependent: besides the order above (active first) the reverse order goes through
    Max-Adaptive+Idle [opt]  918 MHz requests, idle at 306 MHz
(idle first), and the reported split is the average of both orders (two-player Shapley value); both orders are
kept in the CSV. Contribution of a step = energy it removes, in % of Max-Fixed [class] energy at the same (mode, D).
Why lower request clocks can pay although E_req is lowest at 918 MHz: between requests the board idles anyway, so
the relevant cost of a request is its energy above idle, E_req(f) - P_idle(f_idle) L(f); with latency slack (a loose
deadline) a slower request replaces idle time.

  python exps/density_sweep.py -> results/density_sweep.csv, paper/figs/density_sweep.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exps.eval_tasks import MODELS  # noqa: E402
from methods.enve import Profile, idle_clock, solve  # noqa: E402
from methods.problem import Event, Robot  # noqa: E402
from utils.paths import PAPER, RESULTS  # noqa: E402
from utils.vlm_data import MEASURED, Safety, load  # noqa: E402

VLMS = ("qwen25vl3b", "qwen3vl4b")
D_GRID = np.round(np.geomspace(0.5, 40, 17), 3)
RES = {224: "224x168", 336: "336x252", 448: "448x336", 672: "672x504"}
WORK = {"base": (1, 128, 16, (336, 448, 672)), "long-out": (1, 128, 32, (336, 448, 672)),
        "long-prompt": (1, 512, 16, (336, 448, 672)), "all-res": (1, 128, 16, (224, 336, 448, 672))}
STEPS = ["speed", "resolution", "active DVFS", "idle clock"]
CHAIN = ["Max-Fixed [class]", "Max-Adaptive [class]", "Max-Adaptive [opt]", "EnVE-1Clk [opt]", "EnVE [opt]"]


def sweep():
    rows = []
    for vk in VLMS:
        _, agg, _ = load(MODELS[vk][1], Safety(q=0.95))
        p = Profile(agg, 576, MEASURED)
        fmax, fidle = max(p.gpus), idle_clock(p.gpus, p.p_idle)
        for wk, (n_img, n_txt, n_act, Ws) in WORK.items():
            for mode in ("A", "B"):
                rb = Robot(constraint="braking" if mode == "A" else "paper")
                for D in D_GRID:
                    Ds = min(D, 5.0) if mode == "A" else D

                    def ev_of(W):
                        inp = f"{RES[W]} x{n_img} t{n_txt}"
                        nv, nt = (int(x) for x in p.inputs.loc[inp])
                        return Event(inp, nv, nt, n_act, float(Ds), float(D))
                    LE = lambda ev: (lambda f: (p.L(f, ev.inp, n_act), p.E(f, ev.inp, n_act)))  # noqa: E731
                    evc = ev_of(448)
                    res = {}
                    s = rb.segment(*LE(evc)(fmax), p.p_idle[fmax], min(rb.v_nom, rb.v_max), evc)
                    res["Max-Fixed [class]"] = (s, fmax, fmax, rb.v_nom, 448)
                    f, v, _, _ = solve(evc, [fmax], LE(evc), p.p_idle, rb)
                    res["Max-Adaptive [class]"] = (rb.segment(*LE(evc)(f), p.p_idle[f], v, evc), f, f, v, 448)
                    for name, gpus, fi in (("Max-Adaptive [opt]", [fmax], None), ("EnVE-1Clk [opt]", p.gpus, None),
                                           ("Max-Adaptive+Idle [opt]", [fmax], fidle), ("EnVE [opt]", p.gpus, fidle)):
                        best = None
                        for W in Ws:
                            ev = ev_of(W)
                            f, v, J, _ = solve(ev, gpus, LE(ev), p.p_idle, rb, f_idle=fi)
                            if best is None or J < best[0]:
                                gi = fi if fi is not None else f
                                best = (J, rb.segment(*LE(ev)(f), p.p_idle[gi], v, ev), f, gi, v, W)
                        res[name] = best[1:]
                    base = res["Max-Fixed [class]"][0]["J"]
                    for name, (s, f, gi, v, W) in res.items():
                        L = p.L(f, f"{RES[W]} x{n_img} t{n_txt}", n_act)
                        rows.append(dict(vlm=MODELS[vk][0], work=wk, mode=mode, D=D, D_safe=Ds, policy=name, J=s["J"],
                                         J_comp=s["J_comp"], J_mech=s["J_mech"], T=s["T"], stop=s["stop"], gpu=f,
                                         idle_gpu=gi, v=v, W=W, L=L, duty=min(L / s["T"], 1.0),
                                         idle_share=max(s["T"] - L, 0) / s["T"],
                                         save_pct=100 * (1 - s["J"] / base)))
    S = pd.DataFrame(rows)
    # step contributions
    piv = S.pivot_table(index=["vlm", "work", "mode", "D"], columns="policy", values="J")
    for a, b, st in zip(CHAIN[:-1], CHAIN[1:], STEPS):
        piv[st] = 100 * (piv[a] - piv[b]) / piv["Max-Fixed [class]"]
    ref = piv["Max-Fixed [class]"]
    piv["active_first:active"], piv["active_first:idle"] = piv["active DVFS"], piv["idle clock"]
    piv["idle_first:idle"] = 100 * (piv["Max-Adaptive [opt]"] - piv["Max-Adaptive+Idle [opt]"]) / ref
    piv["idle_first:active"] = 100 * (piv["Max-Adaptive+Idle [opt]"] - piv["EnVE [opt]"]) / ref
    piv["active DVFS"] = (piv["active_first:active"] + piv["idle_first:active"]) / 2
    piv["idle clock"] = (piv["active_first:idle"] + piv["idle_first:idle"]) / 2
    C = piv[STEPS + ["active_first:active", "idle_first:active", "active_first:idle", "idle_first:idle"]].reset_index()
    duty = S[S.policy == "EnVE [opt]"].set_index(["vlm", "work", "mode", "D"])[["duty", "idle_share", "v", "W", "gpu"]]
    C = C.merge(duty.reset_index(), on=["vlm", "work", "mode", "D"])
    C["total"] = C[STEPS].sum(axis=1)
    return S, C


def figure(C, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    col = {"speed": "#9edae5", "resolution": "#ff9f43", "active DVFS": "#8c6bb1", "idle clock": "#d62728"}
    d = C[C.work == "base"]
    vlms = list(dict.fromkeys(d.vlm))
    fig, ax = plt.subplots(3, 4, figsize=(11, 7.2), sharex=True,
                           gridspec_kw=dict(height_ratios=[1.3, 1.3, 0.8]))
    for a in ax.flat:
        a.set_xscale("log")
    for j, (v, mode) in enumerate([(v, m) for m in ("A", "B") for v in vlms]):
        g = d[(d.vlm == v) & (d["mode"] == mode)].sort_values("D")
        a = ax[0, j]
        for st in STEPS:
            a.plot(g.D, g[st], "-o", ms=3, lw=1.6, color=col[st], label=st)
        a.axhline(0, color="#444", lw=.6)
        a.set_title(f"Mode {mode} ({'navigation, D_safe=min(D,5m)' if mode == 'A' else 'continuous, freshness D'})\n{v}",
                    fontsize=8)
        a.grid(alpha=.3, lw=.5)
        b = ax[1, j]
        for st in ("resolution", "active DVFS", "idle clock"):
            b.plot(g.D, g[st], "-o", ms=3, lw=1.6, color=col[st])
        for st, k in (("active DVFS", "active"), ("idle clock", "idle")):
            b.fill_between(g.D, g[[f"active_first:{k}", f"idle_first:{k}"]].min(axis=1),
                           g[[f"active_first:{k}", f"idle_first:{k}"]].max(axis=1), color=col[st], alpha=.15, lw=0)
        b.axhline(0, color="#444", lw=.6)
        b.grid(alpha=.3, lw=.5)
        c = ax[2, j]
        c.plot(g.D, g.duty, "-", color="#444", lw=1.6, label="inference duty cycle L/T")
        c.set_ylim(0, 1.05)
        c.set_xlabel("metres per inference D (dense → sparse)")
        c.grid(alpha=.3, lw=.5)
        if j == 0:
            a.set_ylabel("contribution [% of Max-Fixed energy]")
            b.set_ylabel("zoom [%] (band: either order)")
            c.set_ylabel("EnVE duty cycle")
    h, l_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, ncol=4, loc="lower center")
    fig.suptitle("Mechanism contributions vs inference density (measured Jetson tables, segment model, DARO drive model; "
                 "448 px class, resolution 336-672, 16 output tokens)", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(path)


def main():
    S, C = sweep()
    S.to_csv(RESULTS / "density_sweep_policies.csv", index=False)
    C.to_csv(RESULTS / "density_sweep.csv", index=False)
    figure(C, PAPER / "figs" / "density_sweep.pdf")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(C[C.work == "base"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
