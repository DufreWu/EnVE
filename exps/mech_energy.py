"""Joint (v, f_GPU) choice with mechanical power: minimise total energy per metre.

Mechanical power: the DARO motor model (methods/loco.py), P_mech(v) = (a v^3 + b v + c) x DARO's steady-state
winding thermal factor (coefficients from DARO envs/robot_env.py; illustrative there, not calibrated)

Mode "perD" (default): one VLM query per D metres, D = the recognition / decision distance of the
safety model. One cycle lasts T = D / v; the VLM answers in L(f) and the board idles at P_idle(f) for
the rest of the cycle, the motors run the whole cycle:
    J(v, f) = [E_req(f) + P_idle(f) (D/v - L(f))] / D  +  P_mech(v) / v          [J/m]
Mode "cont": back-to-back queries, the VLM is always busy:
    J(v, f) = [E_req(f) / L(f) + P_mech(v)] / v
Constraint (both): v <= v*(L_q(f)), the stop-within-D safety bound of vlm_data.Safety (it also implies
L_q < D / v, i.e. the answer arrives within the cycle).

Inputs are restricted to --nvis-range visual and --ntxt-range text tokens. For each input and GPU clock,
v is chosen from the --speeds grid (0.25 m/s steps by default); then the clock with the lowest J wins. "near_opt" lists the clocks within --tol of the best J
(repetition-to-repetition energy noise is ~1%). The script reports three token counts whose optimal
(v, f_GPU) differ and whose near-optimal clock sets do not overlap, and plots
paper/figs/obs8_energy_per_metre.pdf.
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from methods.loco import DaroMotor  # noqa: E402
from utils.paths import PAPER  # noqa: E402
from utils.vlm_data import Safety, interp_txt, is_gov, load  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--a", type=float, default=0.10893, help="P_mech v^3 coefficient [W s^3/m^3]")
p.add_argument("--b", type=float, default=1.14005, help="P_mech v coefficient [W s/m]")
p.add_argument("--c", type=float, default=1.1625, help="P_mech constant [W]")
p.add_argument("--mode", default="perD", choices=["perD", "cont"])
p.add_argument("--D", type=float, default=10.0, help="decision distance = metres per query [m]")
p.add_argument("--n-act", type=int, default=16)
p.add_argument("--txt", default="32,128,256,512", help="text lengths n_txt_target to include (comma list)")
p.add_argument("--n-img", default="1,2", help="numbers of images to include (comma list)")
p.add_argument("--nvis-range", default="64:1024", help="keep inputs with min <= n_vis <= max")
p.add_argument("--ntxt-range", default="32:256", help="keep inputs with min <= n_txt_target <= max")
p.add_argument("--cpu", type=int, default=576, help="CPU clock (fixed; CPU barely affects latency)")
p.add_argument("--tol", type=float, default=0.01, help="near-optimal tolerance on J")
p.add_argument("--tokens", default="336x252 x1 t32,448x336 x1 t128,448x336 x2 t256",
               help="comma list of input names to report (long vis/short text, mid/mid, short vis/long text);"
                    " empty = auto pick of three inputs with disjoint near-optimal clocks")
p.add_argument("--interp-txt", default="256",
               help="unmeasured text lengths to synthesise by linear interpolation between the neighbouring "
                    "measured ones (TTFT is linear in text tokens, Obs 1); comma list, empty = none")
p.add_argument("--speeds", default="0.5:3.25:0.25",
               help="candidate speeds start:stop:step [m/s]; used for the optimisation and the figure")
p.add_argument("--labels", default="Low,Medium,High", help="panel names, in order of visual tokens")
p.add_argument("--fig", default=str(PAPER / "figs/obs8_energy_per_metre.pdf"))
a = p.parse_args()

S = Safety(D=a.D)
_, agg, _ = load(safety=S)
n = a.n_act


INTERP = [int(x) for x in a.interp_txt.split(",") if x]
if INTERP:
    agg = pd.concat([agg] + [interp_txt(agg, T, S) for T in INTERP], ignore_index=True)
    print(f"text {INTERP} not measured: latency / energy linearly interpolated between neighbouring text lengths")
d = agg[~is_gov(agg) & (agg.cpu == a.cpu) & agg.n_txt_target.isin([int(x) for x in a.txt.split(",")])].copy()
_vlo, _vhi = (float(x) for x in a.nvis_range.split(":"))
_tlo, _thi = (float(x) for x in a.ntxt_range.split(":"))
d = d[d.n_vis.between(_vlo, _vhi) & d.n_txt_target.between(_tlo, _thi) & d.n_img.isin([int(x) for x in a.n_img.split(",")])]
GPUS = sorted(d.gpu.unique())
_s0, _s1, _st = (float(x) for x in a.speeds.split(":"))
VGRID = np.round(np.arange(_s0, _s1 + 1e-9, _st), 3)


MOTOR = DaroMotor(b0=a.c, b1=a.b, b3=a.a)


def p_mech(v):
    return MOTOR.p(v)


def j_of_v(r, v):
    """Energy per metre [J/m] of DVFS row r at speeds v (inf where unsafe)."""
    L, E = r[f"tta_{n}"] / 1000, r[f"energy_{n}"]
    if a.mode == "perD":
        J = (E + r.p_idle * (a.D / v - L)) / a.D + p_mech(v) / v
    else:
        J = (E / L + p_mech(v)) / v
    return np.where(v <= r[f"v_{n}"], J, np.inf)


rec = []
for _, r in d.iterrows():
    J = j_of_v(r, VGRID)
    i = int(J.argmin())
    rec.append(dict(inp=r.inp, n_vis=int(r.n_vis), n_txt=int(r.n_txt_target), gpu=int(r.gpu), v=VGRID[i], J=J[i], v_safe=r[f"v_{n}"],
                    bound=VGRID[i] + _st > r[f"v_{n}"]))
R = pd.DataFrame(rec)
t = R.pivot_table(index=["n_vis", "n_txt", "inp"], columns="gpu", values="J")
best = R.loc[R.groupby("inp").J.idxmin()].set_index("inp")
near = {k: [g for g in GPUS if row[g] <= (1 + a.tol) * row.min()] for k, row in t.iterrows()}
m = pd.DataFrame({"f*": [best.loc[i, "gpu"] for *_, i in t.index], "v": [best.loc[i, "v"] for *_, i in t.index],
                  "on_bound": [best.loc[i, "bound"] for *_, i in t.index],
                  "near_opt": [",".join(map(str, near[k])) for k in t.index]}, index=t.index)

form = ("[E_req + P_idle (D/v - L)]/D + P_mech(v)/v" if a.mode == "perD" else "[E_req/L + P_mech(v)]/v")
print(f"J = {form};  P_mech = ({a.a} v^3 + {a.b} v + {a.c}) x DARO thermal factor")
print(f"mode {a.mode}, D={a.D} m, n_act={n}, text {a.txt}, CPU {a.cpu} MHz, p{int(100 * S.q)} latency, tol {a.tol:.0%}")
print("J [J/m] at the best speed for each GPU clock; f*, v [m/s], on_bound = v hits the safety limit v*(f)")
print(pd.concat([t.round(2), m.round(2)], axis=1).to_string(), "\n")

# ---- three token counts with different optimal (v, f_GPU) -----------------------------------------
keys = list(t.index)
if a.tokens:
    PICK = [next(k for k in keys if k[-1] == w.strip()) for w in a.tokens.split(",")]
else:
    # three inputs with pairwise-disjoint near-optimal clock sets; prefer the sharpest optima (fewest
    # near-optimal clocks), then the most even spread over log N
    cands = [c for c in combinations(keys, 3)
             if all(not set(near[x]) & set(near[y]) for x, y in combinations(c, 2))]
    if not cands:
        raise SystemExit("no three inputs with disjoint near-optimal clocks; try another --D / --tol")
    PICK = max(cands, key=lambda c: (-sum(len(near[k]) for k in c),
                                     min(np.log(c[1][0] / c[0][0]), np.log(c[2][0] / c[1][0]))))
rows = []
for k in PICK:
    b = best.loc[k[-1]]
    r = d[(d.inp == k[-1]) & (d.gpu == b.gpu)].iloc[0]
    rows.append(dict(N_vis=k[0], N_txt=k[1], input=k[-1], f_gpu=int(b.gpu), v=b.v, on_bound=bool(b.bound), v_safe=b.v_safe,
                     L_q=r[f"q_{n}"] / 1000, J=b.J, J_comp=b.J - p_mech(b.v) / b.v, J_mech=p_mech(b.v) / b.v,
                     near_opt=",".join(map(str, near[k])), save_vs_max=100 * (1 - b.J / t.loc[k, GPUS[-1]]),
                     save_vs_min=100 * (1 - b.J / t.loc[k, GPUS[0]])))
res = pd.DataFrame(rows)
print("three token counts with different optima: v [m/s], L_q [s], J [J/m] = J_comp + J_mech, savings [%]")
print(res.drop(columns="near_opt").round(2).to_string(index=False), "\n")

# ---- figure: one row per input, stacked computational / mechanical J per speed --------------------
# At every speed the best feasible GPU clock is used; x = no clock is safe at that speed.
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils import plot_style

    plot_style.apply()
    plt.rcParams["hatch.linewidth"] = 1.0
    VB = VGRID
    ORDER = sorted(range(len(PICK)), key=lambda i: PICK[i][0])          # by visual tokens
    fig, axs = plt.subplots(len(PICK), 1, figsize=(8, 2.4 * len(PICK) + 0.6), sharex=True, sharey=True)
    ymax = 0
    for ax, i in zip(axs, ORDER):
        k, r = PICK[i], res.iloc[i]
        rows_k = d[d.inp == k[-1]]
        comp, mech, fsel = [], [], []
        for v in VB:
            Js = np.array([float(j_of_v(row, np.array([v]))[0]) for _, row in rows_k.iterrows()])
            if np.isinf(Js).all():
                comp.append(np.nan); mech.append(np.nan); fsel.append(None)
                continue
            j = int(Js.argmin())
            jm = p_mech(v) / v
            comp.append(Js[j] - jm); mech.append(jm); fsel.append(int(rows_k.gpu.iloc[j]))
        comp, mech = np.array(comp), np.array(mech)
        tot = comp + mech
        x = np.arange(len(VB))
        ax.bar(x, mech, .75, color="white", edgecolor="#1F3FD0", hatch="\\\\\\", lw=1.2,
               label="Mechanical")
        ax.bar(x, comp, .75, bottom=mech, color="#FDE3BD", edgecolor="#F39C12", hatch="..", lw=1.2,
               label="Computational")
        ib = int(np.nanargmin(tot))
        top = np.nanmax(tot)
        ymax = max(ymax, top)
        for xi, tv, f in zip(x, tot, fsel):
            if np.isnan(tv):
                ax.text(xi, 0.04 * top, "×", ha="center", va="bottom", fontsize=16, color="gray")
                continue
            kw = dict(bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="green", lw=1)) if xi == ib else {}
            ax.text(xi, tv + 0.03 * top, f"{tv:.2f}", ha="center", va="bottom", fontsize=13, **kw)
        j_ = ORDER.index(i)
        lab = a.labels.split(",")[j_] + ": " if a.labels and j_ < len(a.labels.split(",")) else ""
        ax.text(.98, .9, f"({'abc'[j_]}) {lab}$N_{{vis}}$={k[0]}, $N_{{txt}}$={k[1]}"
                f"\nbest: {fsel[ib]} MHz @ {VB[ib]:g} m/s", transform=ax.transAxes, ha="right", va="top",
                fontsize=14)
    axs[0].set_ylim(0, 1.45 * ymax)
    axs[-1].set_xticks(np.arange(len(VB)), [f"{v:g}" for v in VB])
    axs[-1].set_xlim(-0.6, len(VB) - 0.4)
    axs[-1].set_xlabel("Speed (m/s)")
    fig.supylabel("Energy/Dist. (J/m)", fontsize=plot_style.FONTSIZE)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.3)
    fig.savefig(a.fig, bbox_inches="tight", pad_inches=0.01)
    print(f"figure: {a.fig}")
except ImportError:
    pass
