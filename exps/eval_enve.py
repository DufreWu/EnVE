"""Trace-driven evaluation of EnVE and the joint baselines (methods/) on the measured Jetson data.

Events: every measured workload w = (N_vis, N_txt) x n_act x D_safe x segment length D. Each policy picks
(GPU clock, speed) per event (CPU clock fixed, --cpu); the choice is replayed on every measured request of
that (clock, workload) (data/vlm_matrix.csv, 5 repetitions): latency TTA(n_act), request energy, idle
power, with the segment model of methods/problem.py (late answer or request longer than the segment -> stop and
wait at the boundary; EnVE / Oracle idle at the lowest-power clock between requests, the baselines at their
request clock).

Metrics per policy: energy per metre J [J/m] (= J_comp + J_mech), saving vs Gov-Fixed / Max-Fixed [%],
gap to Oracle [%], stop rate (requests whose answer came late) [%], mean wait [s], chosen speed / clock.
EnVE predicts unseen workloads (leave-one-workload-out linear models) unless --no-loo.

Outputs: results/enve_events.csv, results/enve_summary.csv, paper/tables/enve.tex,
paper/figs/enve_vs_dsafe.pdf
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from methods.enve import EnVE, Oracle, Predictor, Profile  # noqa: E402
from methods.joint_baselines import BASELINES  # noqa: E402
from methods.problem import Event, Robot  # noqa: E402
from utils.paths import DATA, PAPER, RESULTS  # noqa: E402
from utils.vlm_data import NACT, Safety, load  # noqa: E402


def floats(s):
    return [float(x) for x in s.split(",") if x]


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--csv", default=str(DATA / "vlm_matrix.csv"))
p.add_argument("--cpu", type=int, default=576, help="fixed CPU clock [MHz] (CPU barely affects latency)")
p.add_argument("--dsafe", default="4,6,8,10,15", help="safe decision distances D_safe [m]")
p.add_argument("--seg", default="20", help="segment lengths D [m] (one navigation event per segment)")
p.add_argument("--nact", default=",".join(map(str, NACT)), help="output tokens for an actionable decision")
p.add_argument("--vmin", type=float, default=0.5)
p.add_argument("--vmax", type=float, default=3.0)
p.add_argument("--vnom", type=float, default=1.0, help="cruise speed of the fixed-speed baselines")
p.add_argument("--q", type=float, default=1.0, help="latency quantile the policies plan with (1 = max of the repetitions)")
p.add_argument("--constraint", choices=["paper", "braking"], default="paper")
p.add_argument("--no-loo", action="store_true", help="EnVE models fitted on all workloads (incl. the test one)")
p.add_argument("--l-margin", type=float, default=0.0, help="EnVE relative latency guard on predictions")
p.add_argument("--paper", default=str(PAPER))
a = p.parse_args()

raw, agg, _ = load(a.csv, Safety(q=a.q))
NA = [int(x) for x in a.nact.split(",")]
prof = Profile(agg, a.cpu, NA)
robot = Robot(v_min=a.vmin, v_max=a.vmax, v_nom=a.vnom, constraint=a.constraint)
policies = [B(prof, robot) for B in BASELINES] + [EnVE(prof, robot, loo=not a.no_loo, l_margin=a.l_margin),
                                                  Oracle(prof, robot)]
NAMES = [x.name for x in policies]
SAMPLES = {k: d for k, d in raw.groupby(["cpu", "gpu", "inp"])}

# ---- predictor accuracy (leave-one-workload-out) ---------------------------------------------------
acc = []
for k, r in prof.inputs.iterrows():
    P = Predictor(prof, exclude=() if a.no_loo else (k,))
    for f in prof.gpus:
        for n in NA:
            L, E = P(f, r.n_vis, r.n_txt, n, guard=False)
            Lg = L * (1 + P.guard[f])
            acc.append(dict(eL=abs(L / prof.L(f, k, n) - 1), eE=abs(E / prof.E(f, k, n) - 1),
                            under=Lg < prof.L(f, k, n), guard=P.guard[f]))
acc = pd.DataFrame(acc)

# ---- events ----------------------------------------------------------------------------------------------
rows = []
for k, r in prof.inputs.iterrows():
    for n in NA:
        for Ds in floats(a.dsafe):
            for D in floats(a.seg):
                ev = Event(k, int(r.n_vis), int(r.n_txt), n, Ds, max(D, Ds))
                for pol in policies:
                    (c, g), v = pol.decide(ev)
                    s = SAMPLES[(c, g, k)]
                    gi = pol.idle_gpu if pol.idle_gpu is not None else g     # idle clock (EnVE / Oracle)
                    segs = [robot.segment(L / 1000, E, prof.p_idle[gi], v, ev)
                            for L, E in zip(s[f"tta_{n}"], s[f"energy_{n}"])]
                    m = pd.DataFrame(segs).mean()
                    rows.append(dict(policy=pol.name, inp=k, n_vis=ev.n_vis, n_txt=ev.n_txt, n_act=n, D_safe=Ds,
                                     D=ev.D, cpu=c, gpu=g, idle_gpu=gi, v=v, J=m.J, J_comp=m.J_comp, J_mech=m.J_mech,
                                     stop=m.stop, wait=m.wait, T=m["T"]))
R = pd.DataFrame(rows)
EVK = ["inp", "n_act", "D_safe", "D"]
Ri = R.set_index(EVK)
for ref, col in (("Gov-Fixed", "save_gov"), ("Max-Fixed", "save_max"), ("Oracle", "gap_oracle")):
    base = R[R.policy == ref].set_index(EVK).J
    rel = Ri.J / base.reindex(Ri.index).values
    R[col] = (rel.values - 1) * 100 if col == "gap_oracle" else (1 - rel.values) * 100

summ = R.groupby("policy", sort=False).agg(
    J=("J", "mean"), J_comp=("J_comp", "mean"), J_mech=("J_mech", "mean"), save_gov=("save_gov", "mean"),
    save_max=("save_max", "mean"), gap_oracle=("gap_oracle", "mean"), stop=("stop", "mean"),
    wait=("wait", "mean"), v=("v", "mean"), gpu=("gpu", "median")).reindex(NAMES)
summ["stop"] *= 100
by_d = R.pivot_table(index="D_safe", columns="policy", values="J")[NAMES]
by_dv = R.pivot_table(index="D_safe", columns="policy", values="v")[NAMES]

RESULTS.mkdir(exist_ok=True)
R.to_csv(RESULTS / "enve_events.csv", index=False)
summ.reset_index().to_csv(RESULTS / "enve_summary.csv", index=False)
pd.set_option("display.width", 220)
n_ev = len(R) // len(NAMES)
print(f"{n_ev} events: {len(prof.inputs)} workloads x n_act {NA} x D_safe {a.dsafe} m x D {a.seg} m; "
      f"CPU {a.cpu} MHz, GPU {prof.gpus} MHz, v in [{a.vmin}, {a.vmax}] m/s (fixed-speed baselines {a.vnom}), "
      f"constraint {a.constraint}, plan with p{int(100 * a.q)} latency")
print(f"EnVE predictor ({'all workloads' if a.no_loo else 'unseen workload, LOO'}): latency MAPE "
      f"{100 * acc.eL.mean():.1f}% (p95 {100 * acc.eL.quantile(.95):.1f}%), energy MAPE {100 * acc.eE.mean():.1f}%;"
      f" calibrated latency guard {100 * acc.guard.mean():.1f}%, guarded prediction below the measured latency in"
      f" {100 * acc.under.mean():.1f}% of cases")
print("\nJ [J/m], savings / gap [%], stop = late answers [%], wait [s], v [m/s], median GPU clock [MHz]")
print(summ.round(2).to_string())
print("\nJ [J/m] by D_safe")
print(by_d.round(2).to_string())
print("\nspeed [m/s] by D_safe")
print(by_dv.round(2).to_string())

# ---- paper assets ----------------------------------------------------------------------------------------
paper = Path(a.paper)
for d in ("tables", "figs"):
    (paper / d).mkdir(parents=True, exist_ok=True)
L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
     r"Policy & $J$ [J/m] & $J_\mathrm{comp}$ & $J_\mathrm{mech}$ & Saving [\%] & Stops [\%] & $\bar v$ [m/s] \\",
     r"\midrule"]
for nm in NAMES:
    r = summ.loc[nm]
    if nm == "EnVE":
        L.append(r"\midrule")
    L.append(f"{nm} & {r.J:.2f} & {r.J_comp:.2f} & {r.J_mech:.2f} & {r.save_gov:.1f} & {r.stop:.1f} & {r.v:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(paper / "tables/enve.tex").write_text("\n".join(L) + "\n")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils import plot_style

    plot_style.apply()
    fig, ax = plt.subplots(1, 2, figsize=plot_style.FIG2)
    for nm, mk in zip(NAMES, "osv^Dx*P"):
        ax[0].plot(by_d.index, by_d[nm], marker=mk, ms=5, lw=1.5, label=nm)
        ax[1].plot(by_dv.index, by_dv[nm], marker=mk, ms=5, lw=1.5)
    ax[0].set(xlabel=r"$D_\mathrm{safe}$ [m]", ylabel="energy per metre [J/m]")
    ax[1].set(xlabel=r"$D_\mathrm{safe}$ [m]", ylabel="speed [m/s]")
    for x_ in ax:
        x_.grid(alpha=.3)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .82))
    fig.savefig(paper / "figs/enve_vs_dsafe.pdf")
    print("\nwrote", paper / "figs/enve_vs_dsafe.pdf")
except ImportError:
    pass
print("wrote", RESULTS / "enve_events.csv", RESULTS / "enve_summary.csv", paper / "tables/enve.tex")
