r"""Obs. 1.3 - simulation-based physical-distance-dependent perception (colour-conditioned target search, YES / NO).

Objects (real Isaac Sim / NVIDIA assets, one solid colour), physical size S, distance D, yaw, lateral offset, lighting
and scene are controlled; rendering: exps/obs13_render.py (Isaac Sim, ZED Mini-like camera, 448 x 336 input).
Each image gets one positive query (true colour) and one hard negative (same object class, another of the six
colours); no other object of the class is in view (category props of the scene are deactivated).

Splits (no shared scene and no shared object instance):
    pilot        warehouse scene, calibration instances; only used to set the formal distance grid / sample size
    calibration  warehouse + office scenes, calibration instances (box_card, toolbox_a1, chair_office)
    validation   hospital + room scenes, validation instances (box_b, toolbox_a3, chair_desk)
Size conditions: box 0.2 / 0.4 / 0.8 m (largest edge), toolbox (rolling tool chest) 1.0 m high, chair 0.88 m high.
(The Hospital 'SM_Toolkit' assets are stethoscopes, not toolboxes; the tool chest A03 used for validation is a variant
of the calibration chest A01, so object-instance independence is weaker for this class.)
Distance per image from a target input size p_target (D = f448 S_front / p_target, f448 = 298.67 px); the
measured p (sqrt(w h) of the visible target mask box in the 448 x 336 input) is what the analysis uses.

  python exps/obs13_sim.py design --phase pilot|calibration|validation   -> data/obs13/design_<phase>.csv
  (Isaac Sim) exps/obs13_render.py --design data/obs13/design_<phase>.csv -> data/obs13/{full,images,mask}, render_meta.csv
  python exps/obs13_sim.py prepare --phase <phase>                       -> data/obs13/{samples,vlm_manifest}_<phase>.csv
  (Jetson) sudo -E python3 exps/phase5_accuracy.py --vlm <vlm> --mode render --manifest data/obs13/vlm_manifest_<phase>.csv
           --tag obs13_<phase> --levels 448 --resume                    -> copy raw_obs13_<phase>_<vlm>.csv to data/obs13/
  python exps/obs13_sim.py analyze                                       -> results/obs13_*.csv, figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import obs11_grefcoco as O     # noqa: E402  PROMPT, parse, wilson

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "obs13"
RESULTS = ROOT / "results"
FIGS = ROOT / "paper" / "figs"
COLS = ["red", "blue", "green", "yellow", "white", "black"]
F448 = 640 * 448 / 960
INST = {   # name -> (class noun, asset, size_ref)
    "box_card": ("box", "/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxA_01.usd", "max"),
    "toolbox_a1": ("toolbox", "/NVIDIA/Assets/DigitalTwin/Assets/Warehouse/Equipment/Carts/ToolboxCart_A/ToolBoxCart_A01_01.usd", "height"),
    "chair_office": ("chair", "/Isaac/Environments/Office/Props/SM_Chair.usd", "height"),
    "box_b": ("box", "/Isaac/Environments/Office/Props/SM_BoxA.usd", "max"),
    "toolbox_a3": ("toolbox", "/NVIDIA/Assets/DigitalTwin/Assets/Warehouse/Equipment/Carts/ToolboxCart_A/ToolBoxCart_A03_01.usd", "height"),
    "chair_desk": ("chair", "/NVIDIA/Assets/ArchVis/Residential/Furniture/Chairs/Chair_Desk.usd", "height"),
}
CONDS = {  # split group -> list of (instance, size_m)
    "cal": [("box_card", 0.2), ("box_card", 0.4), ("box_card", 0.8), ("toolbox_a1", 1.0), ("chair_office", 0.88)],
    "val": [("box_b", 0.2), ("box_b", 0.4), ("box_b", 0.8), ("toolbox_a3", 1.0), ("chair_desk", 0.88)],
}
PHASES = {   # phase -> (instance group, scenes, p_target grid, replicates per p level)
    "pilot": ("cal", ["warehouse"], {8: 3, 16: 3, 32: 3, 64: 3, 128: 3}),
}
YAWS = [0, 45, 90, 135]
S_APPROX = {"box": 0.93, "toolbox": 1.07, "chair": 0.97}     # S_front / size_m (from test renders)
D_RANGE = (1.8, 16.0)       # camera sees the floor from ~1.6 m (h 1.0 m, pitch -10 deg); scene sight lines ~14-18 m
LATS = [-0.5, 0.0, 0.5]
LIGHTS = [1.0, 0.5]


def design(phase):
    grp, scenes, grid = PHASES[phase]
    rng = np.random.default_rng({"pilot": 1, "calibration": 2, "validation": 3}[phase])
    rows, i = [], 0
    for inst, size in CONDS[grp]:
        noun, asset, sref = INST[inst]
        for p, n in grid.items():
            Dp = F448 * S_APPROX[noun] * size / p
            if not D_RANGE[0] <= Dp <= D_RANGE[1]:
                continue
            for j in range(n):
                ci = int(rng.integers(6))
                nc = COLS[(ci + 1 + int(rng.integers(5))) % 6]
                rows.append(dict(sid=f"{phase[:3]}_{i:04d}", phase=phase, split=grp, scene=scenes[i % len(scenes)],
                                 obj=inst, noun=noun, asset=asset, size_ref=sref, size_m=size, p_target=p,
                                 colour=COLS[ci], neg_colour=nc, yaw_rel=YAWS[int(rng.integers(len(YAWS)))],
                                 lateral=LATS[int(rng.integers(len(LATS)))],
                                 light=LIGHTS[int(rng.integers(len(LIGHTS)))]))
                i += 1
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / f"design_{phase}.csv", index=False)
    print(D.groupby(["obj", "size_m"]).size().to_string(), "\nimages:", len(D))


def prepare(phase):
    M = pd.read_csv(OUT / "render_meta.csv")
    M = M[M.phase == phase]
    rows = []
    for r in M.itertuples():
        for lab, c in (("YES", r.colour), ("NO", r.neg_colour)):
            e = f"{c} {r.noun}"
            rows.append(dict(qid=f"{r.sid}_{lab}", pair=r.sid, phase=phase, split=r.split, scene=r.scene, obj=r.obj,
                             noun=r.noun, size_m=r.size_m, S_front=r.S_front, colour=r.colour, query_colour=c,
                             label=lab, D=r.D, p=r.p, p_target=r.p_target, yaw_rel=r.yaw_rel, light=r.light,
                             image=f"obs13/images/{r.sid}.png", expr=e,
                             prompt=O.PROMPT.format(art="an" if e[0] in "aeiou" else "a", expr=e)))
    Q = pd.DataFrame(rows)
    Q.to_csv(OUT / f"samples_{phase}.csv", index=False)
    Q.assign(render_id=Q.qid, n_decode=8)[["render_id", "image", "prompt", "label", "n_decode"]] \
        .to_csv(OUT / f"vlm_manifest_{phase}.csv", index=False)
    print("queries:", len(Q), "images:", Q.pair.nunique())


# ----------------------------------------------------------------------------------------------------------- analysis
MODEL = {"qwen25vl3b": ("Qwen2.5-VL-3B", "#257de0"), "qwen3vl4b": ("Qwen3-VL-4B", "#f47230")}
CCOL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]       # categorical slots 1-5, fixed per size condition
MARK = {"box": "s", "toolbox": "D", "chair": "^"}
QOS = [0.6, 0.7, 0.8, 0.9, 0.95]
OBS12_EDGES = [0, 8, 16, 32, 64, 96, np.inf]


def cond_label(r):
    return f"{r.noun} {r.size_m:g} m"


def load(phases):
    S = pd.concat([pd.read_csv(f) for ph in phases for f in [OUT / f"samples_{ph}.csv"] if f.exists()])
    rows = []
    for ph in phases:
        for f in sorted(OUT.glob(f"raw_obs13_{ph}_*.csv")):
            R = pd.read_csv(f, keep_default_na=False, na_values=[""])
            rows.append(R[R.status == "ok"][["vlm", "id", "text"]])
    D = pd.concat(rows).rename(columns={"id": "qid"}).merge(S, on="qid")
    D["answer"] = D.text.map(O.parse)
    D["correct"] = (D.answer == D.label).astype(int)
    D["yes"] = (D.answer == "YES").astype(int)
    D["cond"] = [cond_label(r) for r in D.itertuples()]
    D["sd"] = D.S_front / D.D                      # angular size S/D (rad)
    return D


def edges_from(levels):
    """Bin edges at the geometric midpoints of the design p levels (each image's measured p falls in its level's bin)."""
    lv = np.sort(np.asarray(levels, float))
    return np.r_[0, np.sqrt(lv[1:] * lv[:-1]), np.inf]


def rates(g, by):
    out = []
    for key, h in g.groupby(by, sort=True):
        m = O.metrics(h)
        pc = h.groupby("pair").correct.min()
        plo, phi = O.wilson(int(pc.sum()), len(pc))
        key = key if isinstance(key, tuple) else (key,)
        out.append(dict(zip(by, key), pairs=len(pc), p_med=h.p.median(), D_med=h.D.median(), sd_med=h.sd.median(),
                        TPR=m["TPR"], TPR_lo=m["TPR_lo"], TPR_hi=m["TPR_hi"], FPR=m["FPR"], FPR_lo=m["FPR_lo"],
                        FPR_hi=m["FPR_hi"], BA=m["balanced_acc"], pair_acc=pc.mean(), pair_lo=plo, pair_hi=phi,
                        invalid=m["invalid_rate"]))
    return pd.DataFrame(out)


def logit_ll(X, y, ridge=1e-4, it=60):
    """Max log-likelihood of a logistic model by IRLS (tiny ridge keeps separated cells finite)."""
    b = np.zeros(X.shape[1])
    for _ in range(it):
        mu = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = mu * (1 - mu) + 1e-9
        H = X.T @ (W[:, None] * X) + ridge * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - mu) - ridge * b)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    mu = np.clip(1 / (1 + np.exp(-X @ b)), 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu)))


def lrt(g, binvar):
    """Does the size condition add information beyond the (categorical) bin of `binvar`?  LRT, df = #cond - 1.
    No functional form is imposed on the bin effect."""
    from scipy.stats import chi2
    B = pd.get_dummies(g[binvar].astype(str), drop_first=False).to_numpy(float)
    C = pd.get_dummies(g.cond, drop_first=True).to_numpy(float)
    y = g.yes.to_numpy(float)
    l0, l1 = logit_ll(B, y), logit_ll(np.c_[B, C], y)
    st, df = 2 * (l1 - l0), C.shape[1]
    return dict(n=len(g), LR=st, df=df, p_value=float(chi2.sf(max(st, 0), df)))


def recog_range(T, q, key="D_med"):
    """Largest tested distance level such that it and every nearer level meet QoS q (TPR >= q and hard-neg FPR <=
    1 - q).  'point' uses point estimates, 'conf' the Wilson bounds (TPR_lo >= q, FPR_hi <= 1 - q).  No extrapolation:
    returns ('<', D_min) if the nearest level fails and ('>=', D_max) if all levels pass."""
    T = T.sort_values(key)
    res = {}
    for kind, ok in (("point", (T.TPR >= q) & (T.FPR <= 1 - q)),
                     ("conf", (T.TPR_lo >= q) & (T.FPR_hi <= 1 - q))):
        ok = ok.to_numpy()
        if not ok[0]:
            res[kind] = ("<", T[key].iloc[0])
        else:
            k = len(ok) if ok.all() else int(np.argmin(ok))
            res[kind] = (">=" if ok.all() else "", T[key].iloc[k - 1])
    return res


def analyze(cal=("pilot",), val=()):
    RESULTS.mkdir(exist_ok=True)
    D = load(list(cal) + list(val))
    D["set"] = np.where(D.phase.isin(cal), "cal", "val")
    D.to_csv(RESULTS / "obs13_raw.csv", index=False)
    levels = sorted(set(D.p_target))
    E = edges_from(levels)
    D["pbin"] = pd.cut(D.p, E, right=False, labels=[f"{x:g}" for x in levels]).astype(str)
    k = float(np.exp(np.median(np.log(D.p / (F448 * D.sd)))))
    D["sdbin"] = pd.cut(D.sd, E / (F448 * k), right=False, labels=[f"{x:g}" for x in levels]).astype(str)
    D["obs12bin"] = pd.cut(D.p, OBS12_EDGES, right=False,
                           labels=["0-8", "8-16", "16-32", "32-64", "64-96", ">=96"]).astype(str)
    pd.set_option("display.width", 250)
    C = D[D.set == "cal"]
    out = {}

    # 1 geometry: p vs f448 S/D (one row per image)
    G = D.drop_duplicates("pair")
    x, y = F448 * G.sd, G.p
    out["geom"] = pd.DataFrame([dict(set=s, n=len(h), k_median=np.exp(np.median(np.log(h.p / (F448 * h.sd)))),
                                     k_p10=(h.p / (F448 * h.sd)).quantile(.1), k_p90=(h.p / (F448 * h.sd)).quantile(.9),
                                     slope_origin=float((F448 * h.sd * h.p).sum() / ((F448 * h.sd) ** 2).sum()),
                                     R2_log=np.corrcoef(np.log(F448 * h.sd), np.log(h.p))[0, 1] ** 2)
                                for s, h in [("all", G)] + list(G.groupby("set"))])
    # 2 per size condition vs distance (grid level), 3 vs S/D bin, 4 vs size at matched distance
    out["dist"] = rates(C, ["vlm", "cond", "noun", "size_m", "p_target"])
    out["sd"] = rates(C, ["vlm", "sdbin"])
    out["sd_cond"] = rates(C, ["vlm", "cond", "sdbin"])
    C = C.assign(dbin=pd.cut(C.D, [0, 3, 5, 8, 12, 17], right=False).astype(str))
    out["size"] = rates(C, ["vlm", "dbin", "cond", "size_m"])
    # 5 collapse: size-condition term beyond S/D bin (should be n.s.) vs beyond distance bin (expected significant)
    tests = []
    for v, h in C.groupby("vlm"):
        for lab, g in (("positives (TPR)", h[h.label == "YES"]), ("hard negatives (FPR)", h[h.label == "NO"])):
            for bv in ("sdbin", "dbin"):
                tests.append(dict(vlm=v, queries=lab, bin_by=bv, **lrt(g, bv)))
    out["collapse"] = pd.DataFrame(tests)
    # 6 recognition range per QoS level and size condition
    rr = []
    for (v, c), T in out["dist"].groupby(["vlm", "cond"]):
        for q in QOS:
            r = recog_range(T, q)
            rr.append(dict(vlm=v, cond=c, size_m=T.size_m.iloc[0], qos=q, D_point=f"{r['point'][0]}{r['point'][1]:.2f}",
                           D_conf=f"{r['conf'][0]}{r['conf'][1]:.2f}", D_tested=f"{T.D_med.min():.2f}-{T.D_med.max():.2f}"))
    out["range"] = pd.DataFrame(rr)
    # 7 sim (colour, all sets) vs Obs. 1.2 real-image colour curve, same pixel bins
    sim = rates(D, ["vlm", "obs12bin"]).rename(columns={"obs12bin": "bin"}).assign(source="sim (Obs1.3)")
    f12 = RESULTS / "obs12_metrics.csv"
    if f12.exists():
        R = pd.read_csv(f12)
        R = R[R.kind == "colour"].rename(columns={"hardneg_FPR": "FPR", "size_median": "p_med"})
        out["sim2real"] = pd.concat([sim, R.assign(source="real (Obs1.2)")])[
            ["source", "vlm", "bin", "pairs", "p_med", "TPR", "TPR_lo", "TPR_hi", "FPR", "FPR_lo", "FPR_hi"]]
    # 8 calibration -> validation: binned cal curve (per S/D bin) predicts val; observed val with Wilson CI
    if val and (D.set == "val").any():
        pc = rates(D[D.set == "cal"], ["vlm", "sdbin"])
        pv = rates(D[D.set == "val"], ["vlm", "sdbin"])
        m = pc.merge(pv, on=["vlm", "sdbin"], suffixes=("_cal", "_val"))
        m["TPR_in_valCI"] = (m.TPR_cal >= m.TPR_lo_val) & (m.TPR_cal <= m.TPR_hi_val)
        m["FPR_in_valCI"] = (m.FPR_cal >= m.FPR_lo_val) & (m.FPR_cal <= m.FPR_hi_val)
        out["calval"] = m[["vlm", "sdbin", "pairs_cal", "pairs_val", "TPR_cal", "TPR_val", "TPR_lo_val", "TPR_hi_val",
                           "TPR_in_valCI", "FPR_cal", "FPR_val", "FPR_lo_val", "FPR_hi_val", "FPR_in_valCI"]]
    tag = "_".join(cal) + ("_" + "_".join(val) if val else "")
    for name, T in out.items():
        T.to_csv(RESULTS / f"obs13_{name}_{tag}.csv", index=False)
        print(f"\n== {name}\n" + T.round(3).to_string(index=False))
    plot(D, out, tag)
    return out


def plot(D, out, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    conds = list(dict.fromkeys(out["dist"].sort_values(["noun", "size_m"]).cond))
    cc = {c: CCOL[i % len(CCOL)] for i, c in enumerate(conds)}
    vlms = [v for v in MODEL if v in set(D.vlm)]

    def eb(ax, x, T, col, mk, lab, what):
        lo, hi = T[f"{what}_lo"], T[f"{what}_hi"]
        ax.errorbar(x, T[what], yerr=[np.clip(T[what] - lo, 0, 1), np.clip(hi - T[what], 0, 1)], color=col, marker=mk, ms=4.5, lw=1.6,
                    ls="-" if what == "TPR" else "--", mfc=col if what == "TPR" else "white", capsize=2,
                    elinewidth=.7, label=lab)

    # A: geometry
    G = D.drop_duplicates("pair")
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for c in conds:
        h = G[G.cond == c]
        ax.scatter(F448 * h.sd, h.p, s=12, color=cc[c], marker=MARK[h.noun.iloc[0]], label=c, alpha=.85)
    lim = [4, G.p.max() * 1.2]
    k = out["geom"].query("set == 'all'").k_median.iloc[0]
    ax.plot(lim, lim, color="#9c9c9c", lw=1, ls=":", label="p = f S/D")
    ax.plot(lim, np.array(lim) * k, color="#555", lw=1, label=f"p = {k:.2f} f S/D")
    ax.set(xscale="log", yscale="log", xlabel="f$_{448}$ · S$_{front}$ / D  (px)", ylabel="measured p (px)")
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / f"obs13_geom_{tag}.png", dpi=200)
    plt.close(fig)

    # B: rows = model; cols = vs distance (per condition), vs S/D (per condition)
    fig, axes = plt.subplots(len(vlms), 2, figsize=(7.0, 2.6 * len(vlms)), sharey=True, squeeze=False)
    for r, v in enumerate(vlms):
        for j, (xkey, Tn, xl) in enumerate((("D_med", "dist", "distance D (m)"),
                                             ("sd_med", "sd_cond", "angular size S/D (rad)"))):
            ax = axes[r, j]
            for c in conds:
                T = out[Tn].query("vlm == @v and cond == @c").sort_values(xkey)
                if T.empty:
                    continue
                mk = MARK[D[D.cond == c].noun.iloc[0]]
                eb(ax, T[xkey], T, cc[c], mk, c, "TPR")
                eb(ax, T[xkey], T, cc[c], mk, None, "FPR")
            ax.set(xscale="log", xlabel=xl, ylim=(-0.03, 1.03), title=f"{MODEL[v][0]}")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xticks([2, 3, 5, 8, 12, 16] if j == 0 else [0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
            if j == 0:
                ax.set_ylabel("TPR (solid) / hard-neg FPR (dashed)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(conds), frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(RESULTS / f"obs13_curves_{tag}.png", dpi=200)
    plt.close(fig)

    # C: sim vs real (colour), shared pixel bins
    if "sim2real" in out:
        S2 = out["sim2real"]
        bins = ["0-8", "8-16", "16-32", "32-64", "64-96", ">=96"]
        fig, axes = plt.subplots(1, len(vlms), figsize=(7.0, 2.7), sharey=True, squeeze=False)
        for ax, v in zip(axes[0], vlms):
            for j, (src, col) in enumerate((("real (Obs1.2)", "#9c9c9c"), ("sim (Obs1.3)", MODEL[v][1]))):
                T = S2.query("vlm == @v and source == @src").set_index("bin").reindex(bins).dropna(subset=["TPR"])
                x = np.array([bins.index(b) for b in T.index]) + (j - .5) * .15
                eb(ax, x, T, col, "o", f"{src} TPR", "TPR")
                eb(ax, x, T, col, "o", f"{src} FPR", "FPR")
            ax.set_xticks(range(len(bins)), bins)
            ax.set(xlabel="effective target size p (px, 448×336 input)", ylim=(-0.03, 1.03), title=MODEL[v][0])
        axes[0, 0].set_ylabel("rate")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(RESULTS / f"obs13_sim2real_{tag}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["design", "prepare", "analyze"])
    ap.add_argument("--phase", default="pilot")
    ap.add_argument("--cal", nargs="+", default=["pilot"])
    ap.add_argument("--val", nargs="*", default=[])
    a = ap.parse_args()
    if a.step == "design":
        design(a.phase)
    elif a.step == "prepare":
        prepare(a.phase)
    else:
        analyze(a.cal, a.val)
