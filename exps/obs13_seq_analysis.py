r"""Obs. 1.3 main experiment (seqmain): planned analysis on top of obs13_seq.py outputs.

Inputs (already produced by obs13_seq.py): replay_<phase>.csv (all phases, 0.1 m grid), trajmetrics_<phase>.csv,
qmodels_<phase>.csv, feasible_<phase>.csv, frame table (predictions x GT).  Unit of inference = independent layout
(whole trajectories; interference conditions are paired within a layout; sampling phases are never samples).
Calibration (rep 0) and validation (reps 1-2) are always reported separately; nothing here is tuned on validation.

    python exps/obs13_seq_analysis.py --phase seqmain
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import obs13_seq as S  # noqa: E402

RES = S.RESULTS
QOS_MAIN = (0.9, 0.1)
VLMS = ("qwen3vl4b", "qwen25vl3b")
COL = {0: "#257de0", 1: "#f47230"}                     # interference absent / present (validated categorical slots 1-2)
DSTYLE = {"low": ":", "med": "--", "high": "-"}
rng = np.random.default_rng(0)


def boot_ci(df, val, unit="layout", n=4000):
    """Cluster bootstrap over `unit`: mean of per-unit means."""
    m = df.groupby(unit)[val].mean().dropna().to_numpy()
    if len(m) == 0:
        return np.nan, np.nan, np.nan, 0
    if len(m) == 1:
        return m[0], np.nan, np.nan, 1
    b = rng.choice(m, (n, len(m))).mean(1)
    return m.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), len(m)


def signflip(d, n=20000):
    """Two-sided exact/MC sign-flip permutation test of mean(d) = 0 (paired differences, one per layout)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0 or np.all(d == 0):
        return np.nan if len(d) == 0 else 1.0
    if len(d) <= 14:
        sg = np.array(np.meshgrid(*[[-1, 1]] * len(d))).reshape(len(d), -1).T
    else:
        sg = rng.choice([-1, 1], (n, len(d)))
    null = np.abs((sg * d).mean(1))
    return float((null >= abs(d.mean()) - 1e-12).mean())


def perm2(a, b, n=20000):
    """Two-sample permutation test of difference in means (independent layouts)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    x = np.r_[a, b]
    obs = a.mean() - b.mean()
    c = 0
    for _ in range(n):
        p = rng.permutation(x)
        c += abs(p[:len(a)].mean() - p[len(a):].mean()) >= abs(obs) - 1e-12
    return float(c / n)


def spearman_perm(x, y, groups=None, n=10000):
    """Spearman rho with a permutation p (permuting layout-level values when groups given)."""
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, len(x)
    rho = spearmanr(x, y).statistic
    null = np.array([spearmanr(x, rng.permutation(y)).statistic for _ in range(n // 10)])
    return rho, float((np.abs(null) >= abs(rho) - 1e-12).mean()), len(x)


# ------------------------------------------------------------------------------------------------------------ data
def load(phase):
    R = pd.read_csv(RES / f"obs13seq_replay_{phase}.csv")
    R = R[(R.p_min == S.NOMINAL[0]) & (R.f_min == S.NOMINAL[1])].copy()
    R["cond"] = R.window + "/" + R.density + "/I" + R.interference.astype(str)
    return R


def traj_outcomes(R, qos=QOS_MAIN):
    """Per (vlm, traj, q): feasible set at QoS (trajectory level), max feasible ds (0 if none), plus fixed-ds values."""
    rmin, fmax = qos
    rows = []
    for key, g in R.groupby(["vlm", "traj", "q"]):
        g = g.sort_values("ds")
        ok = g[(g.recall >= rmin) & (g.fpr.fillna(0) <= fmax)].ds.tolist()
        f = g.iloc[0]
        d = dict(zip(["vlm", "traj", "q"], key), layout=f.layout, window=f.window, density=f.density,
                 interference=f.interference, clutter=f.clutter, rep=f.rep, split=f.split,
                 feasible=",".join(f"{x:g}" for x in ok), none_feasible=int(not ok),
                 max_feasible=max(ok) if ok else 0.0, min_feasible=min(ok) if ok else np.nan,
                 contiguous_from_min=int(ok == g.ds.tolist()[:len(ok)]) if ok else 0,
                 frame_fpr=g.fpr.mean(), fp_per_m=g.fp_per_m.mean())
        for ds in (0.1, 0.5, 1.0, 2.0, 3.0):
            h = g[np.isclose(g.ds, ds)]
            if len(h):
                d[f"recall_{ds:g}"] = h.recall.iloc[0]
                d[f"mission_{ds:g}"] = h.mission.iloc[0]
                d[f"mrec_{ds:g}"] = h.mission_recall.iloc[0]
        rows.append(d)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- frame-level
def frame_stats(phase):
    X = S.frame_table(phase)
    T = S.trajs(phase)
    X = X.merge(T[["traj", "window", "density", "interference", "split"]], on="traj")
    rows = []
    for key, g in X.groupby(["vlm", "q", "split", "window", "interference"]):
        for lab, nm in (("YES", "TPR"), ("NO", "FPR"), ("AMB", "AMB_yes")):
            h = g[g.label == lab]
            m, lo, hi, nl = boot_ci(h, "yes")
            rows.append(dict(zip(["vlm", "q", "split", "window", "interference"], key), metric=nm, value=m, lo=lo,
                             hi=hi, n_frames=len(h), n_layouts=nl))
        h = g[(g.label == "NO")]
        for dv, nm in ((True, "FPR_dis_visible"), (False, "FPR_dis_not_visible")):
            hh = h[h.dvis == dv]
            m, lo, hi, nl = boot_ci(hh, "yes")
            rows.append(dict(zip(["vlm", "q", "split", "window", "interference"], key), metric=nm, value=m, lo=lo,
                             hi=hi, n_frames=len(hh), n_layouts=nl))
    F = pd.DataFrame(rows)
    F.to_csv(RES / f"obs13seq_framestats_{phase}.csv", index=False)
    return F, X


# ------------------------------------------------------------------------------------------------------ figures
def fig_curves(R, phase, split=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = R if split is None else R[R.split == split]
    tag = "all" if split is None else split
    for metric, ylab in (("recall", "event recall"), ("fpr", "task FPR (NO frames)"), ("mission", "mission success")):
        fig, axs = plt.subplots(2, 4, figsize=(15, 6.4), sharex=True, sharey=True)
        for i, v in enumerate(VLMS):
            for j, (q, w) in enumerate([(q, w) for q in "AB" for w in ("short", "long")]):
                ax = axs[i, j]
                for (I, den), g in D[(D.vlm == v) & (D.q == q) & (D.window == w) & (D.clutter == 1)].groupby(
                        ["interference", "density"]):
                    m = g.groupby(["ds", "layout"])[metric].mean().groupby("ds")
                    mu = m.mean()
                    ax.plot(mu.index, mu.values, DSTYLE[den], color=COL[int(I)], lw=2, marker="o", ms=3,
                            label=f"I{I} {den}")
                ax.set_xscale("log")
                ax.set_xticks([0.1, 0.3, 1, 3])
                ax.set_xticklabels(["0.1", "0.3", "1", "3"])
                ax.grid(alpha=0.25, lw=0.5)
                ax.set_title(f"{v}  {q}={'green box' if q == 'A' else 'blue chair'}  window={w}", fontsize=9)
                if metric != "fpr":
                    ax.axhline(0.9, color="#999", lw=0.8, ls="-.")
                else:
                    ax.axhline(0.1, color="#999", lw=0.8, ls="-.")
                    ax.axhline(0.05, color="#bbb", lw=0.8, ls="-.")
                if i == 1:
                    ax.set_xlabel("spatial inference interval Δs (m)")
                if j == 0:
                    ax.set_ylabel(ylab)
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, frameon=False)
        fig.suptitle(f"{phase} [{tag}] {ylab} vs Δs (mean over layouts, all phases; clutter on) — PRELIMINARY",
                     y=0.995, fontsize=10)
        fig.tight_layout(rect=(0, 0.05, 1, 0.96))
        fig.savefig(RES / f"obs13seq_curve_{metric}_{phase}_{tag}.png", dpi=130)
        plt.close(fig)


def fig_fp_accum(R, phase):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, v in zip(axs, VLMS):
        for I in (0, 1):
            g = R[(R.vlm == v) & (R.interference == I) & (R.clutter == 1)]
            a = g.groupby("ds")[["mission", "mission_recall"]].mean()
            ax.plot(a.index, a.mission_recall, "--", color=COL[I], lw=2, label=f"I{I}: all events detected")
            ax.plot(a.index, a.mission, "-", color=COL[I], lw=2, marker="o", ms=3, label=f"I{I}: and 0 false positives")
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.3, 1, 3])
        ax.set_xticklabels(["0.1", "0.3", "1", "3"])
        ax.set_title(v, fontsize=10)
        ax.set_xlabel("Δs (m)")
        ax.grid(alpha=0.25, lw=0.5)
    axs[0].set_ylabel("fraction of trajectory runs")
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle("False-positive accumulation: miss-free vs mission success (both queries, all densities) — PRELIMINARY",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / f"obs13seq_fp_accumulation_{phase}.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------- tests
def effect_tests(Y):
    rows = []

    def add(name, split, vlm, q, est, lo, hi, p, n, note=""):
        rows.append(dict(test=name, split=split, vlm=vlm, q=q, estimate=est, lo=lo, hi=hi, p=p, n_units=n,
                         note=note))

    for split in ("cal", "val"):
        for v in VLMS:
            for q in "AB":
                Z = Y[(Y.vlm == v) & (Y.q == q) & (Y.split == split) & (Y.clutter == 1)]
                # interference: paired within layout
                P = Z.pivot_table(index="layout", columns="interference",
                                  values=["frame_fpr", "recall_1", "recall_2", "recall_3", "mission_0.1",
                                          "mission_1", "max_feasible", "none_feasible"])
                for m in ("frame_fpr", "recall_1", "recall_2", "recall_3", "mission_0.1", "mission_1",
                          "max_feasible", "none_feasible"):
                    d = (P[(m, 1)] - P[(m, 0)]).dropna().to_numpy()
                    b = rng.choice(d, (4000, len(d))).mean(1) if len(d) > 1 else np.array([np.nan])
                    add(f"interference I1-I0: {m}", split, v, q, d.mean(), np.nanpercentile(b, 2.5),
                        np.nanpercentile(b, 97.5), signflip(d), len(d), "paired by layout, sign-flip")
                # window: independent layouts (layout means over interference)
                L = Z.groupby(["layout", "window"])[["max_feasible", "recall_2", "recall_3", "none_feasible"]].mean() \
                    .reset_index()
                for m in ("max_feasible", "recall_2", "recall_3", "none_feasible"):
                    a, bb = L[L.window == "long"][m].to_numpy(), L[L.window == "short"][m].to_numpy()
                    add(f"window long-short: {m}", split, v, q, a.mean() - bb.mean(), np.nan, np.nan,
                        perm2(a, bb, 5000), len(a) + len(bb), "independent layouts, permutation")
                # density: Spearman over layouts
                L = Z.groupby(["layout", "density"])[["mission_0.1", "mission_1", "mission_3", "mrec_3",
                                                      "max_feasible"]].mean().reset_index()
                dn = L.density.map({"low": 1, "med": 2, "high": 4})
                for m in ("mission_0.1", "mission_1", "mission_3", "mrec_3", "max_feasible"):
                    rho, p, n = spearman_perm(dn, L[m])
                    add(f"density rho: {m}", split, v, q, rho, np.nan, np.nan, p, n, "Spearman over layouts")
        # VLM difference paired by trajectory x query
        for q in "AB":
            Z = Y[(Y.split == split) & (Y.q == q)]
            P = Z.pivot_table(index=["layout", "traj"], columns="vlm",
                              values=["max_feasible", "frame_fpr", "recall_2", "recall_3"])
            for m in ("max_feasible", "frame_fpr", "recall_2", "recall_3"):
                dd = (P[(m, "qwen3vl4b")] - P[(m, "qwen25vl3b")]).groupby(level=0).mean().dropna().to_numpy()
                b = rng.choice(dd, (4000, len(dd))).mean(1)
                add(f"VLM qwen3-qwen25: {m}", split, "both", q, dd.mean(), np.percentile(b, 2.5),
                    np.percentile(b, 97.5), signflip(dd), len(dd), "paired by layout, sign-flip")
    T = pd.DataFrame(rows)
    return T


def env_predict(Y, phase):
    """Predictive power of environment metrics for trajectory-level QoS outcomes.
    Spearman (cal and val separately) + cal->val transfer of a univariate linear fit (R^2 on val)."""
    M = pd.read_csv(RES / f"obs13seq_trajmetrics_{phase}.csv")
    M["rel_area_med"] = M.rel_area_med.fillna(0)
    D = Y.merge(M[["traj", "q", "dis_exposure", "dis_n_mean", "rel_area_med", "cooccur_frac", "event_density",
                   "W_mean", "elig_frac", "amb_frac", "entropy", "dssim_per_m", "semvar_per_m"]], on=["traj", "q"])
    preds = ["entropy", "dssim_per_m", "semvar_per_m", "dis_exposure", "dis_n_mean", "rel_area_med", "event_density",
             "W_mean", "elig_frac"]
    outs = ["max_feasible", "frame_fpr", "recall_3", "mission_0.5", "none_feasible"]
    rows = []
    for v in VLMS:
        for o in outs:
            for x in preds:
                r = dict(vlm=v, outcome=o, predictor=x,
                         group="generic visual" if x in ("entropy", "dssim_per_m", "semvar_per_m") else
                         ("task interference" if x.startswith(("dis_", "rel_")) else "semantic observability"))
                for split in ("cal", "val"):
                    Z = D[(D.vlm == v) & (D.split == split)]
                    rho, p, n = spearman_perm(Z[x], Z[o])
                    r[f"rho_{split}"], r[f"p_{split}"], r[f"n_{split}"] = rho, p, n
                C, V = D[(D.vlm == v) & (D.split == "cal")], D[(D.vlm == v) & (D.split == "val")]
                if C[x].std() > 0:
                    b = np.polyfit(C[x], C[o], 1)
                    pr = np.polyval(b, V[x])
                    ss = ((V[o] - V[o].mean()) ** 2).sum()
                    r["R2_cal_to_val"] = 1 - ((V[o] - pr) ** 2).sum() / ss if ss > 0 else np.nan
                rows.append(r)
    E = pd.DataFrame(rows)
    E.to_csv(RES / f"obs13seq_envpredict_{phase}.csv", index=False)
    D.to_csv(RES / f"obs13seq_trajoutcomes_env_{phase}.csv", index=False)
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="seqmain")
    a = ap.parse_args()
    ph = a.phase
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    R = load(ph)
    Y = traj_outcomes(R)
    Y.to_csv(RES / f"obs13seq_trajoutcomes_{ph}.csv", index=False)
    for qos in S.QOS:
        if qos != QOS_MAIN:
            traj_outcomes(R, qos).to_csv(RES / f"obs13seq_trajoutcomes_{ph}_r{qos[0]:g}_f{qos[1]:g}.csv", index=False)
    F, _ = frame_stats(ph)
    print("\n== frame-level rates (layout-cluster bootstrap)")
    print(F.pivot_table(index=["vlm", "q", "window", "interference"], columns=["metric", "split"], values="value")
          .round(3).to_string())
    fig_curves(R, ph)
    fig_curves(R, ph, "cal")
    fig_curves(R, ph, "val")
    fig_fp_accum(R, ph)
    T = effect_tests(Y)
    T.to_csv(RES / f"obs13seq_tests_{ph}.csv", index=False)
    print("\n== effect tests")
    print(T.round(3).to_string(index=False))
    E = env_predict(Y, ph)
    print("\n== environment-metric predictive power")
    print(E.round(3).to_string(index=False))
    print("\n== none-feasible trajectories (QoS 0.9/0.1)")
    print(Y[Y.none_feasible == 1][["vlm", "traj", "q", "window", "density", "interference", "split", "frame_fpr",
                                   "recall_0.1"]].to_string(index=False))


if __name__ == "__main__" and "--incremental" not in sys.argv:
    main()


def env_incremental(phase):
    """Does a metric add predictive value beyond the design factors? Leave-one-layout-out CV R^2 of OLS:
    base = window + interference + density (+ query), base + metric, metric alone; plus Spearman within strata
    (interference fixed for FPR/mission, window fixed for max_feasible/recall)."""
    from scipy.stats import spearmanr
    D = pd.read_csv(RES / f"obs13seq_trajoutcomes_env_{phase}.csv")
    D["w_long"] = (D.window == "long").astype(float)
    D["den"] = D.density.map({"low": 1, "med": 2, "high": 4}).astype(float)
    D["qB"] = (D.q == "B").astype(float)
    base = ["w_long", "interference", "den", "qB"]
    mets = ["entropy", "dssim_per_m", "semvar_per_m", "dis_exposure", "dis_n_mean", "rel_area_med", "W_mean",
            "elig_frac"]
    outs = ["max_feasible", "frame_fpr", "recall_3", "mission_0.5"]

    def cv_r2(Z, cols, o):
        lay = Z.layout.unique()
        pr = np.full(len(Z), np.nan)
        for l in lay:
            tr, te = (Z.layout != l).to_numpy(), (Z.layout == l).to_numpy()
            A = np.c_[np.ones(tr.sum()), Z.loc[tr, cols].to_numpy(float)] if cols else np.ones((tr.sum(), 1))
            B = np.c_[np.ones(te.sum()), Z.loc[te, cols].to_numpy(float)] if cols else np.ones((te.sum(), 1))
            b = np.linalg.lstsq(A, Z.loc[tr, o].to_numpy(float), rcond=None)[0]
            pr[te] = B @ b
        y = Z[o].to_numpy(float)
        return 1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    rows = []
    for v in VLMS:
        Z = D[D.vlm == v].reset_index(drop=True)
        for o in outs:
            rb = cv_r2(Z, base, o)
            rows.append(dict(vlm=v, outcome=o, predictor="(design factors only)", cv_r2_alone=np.nan,
                             cv_r2_base=rb, cv_r2_base_plus=rb, delta=0.0))
            for m in mets:
                ra, rp = cv_r2(Z, [m], o), cv_r2(Z, base + [m], o)
                strat = "interference" if o in ("frame_fpr", "mission_0.5") else "window"
                rhos = []
                for s, h in Z.groupby(strat):
                    if h[m].std() > 0 and h[o].std() > 0:
                        rhos.append(f"{s}:{spearmanr(h[m], h[o]).statistic:+.2f}")
                rows.append(dict(vlm=v, outcome=o, predictor=m, cv_r2_alone=ra, cv_r2_base=rb, cv_r2_base_plus=rp,
                                 delta=rp - rb, rho_within_strata=" ".join(rhos), strata=strat))
    E = pd.DataFrame(rows)
    E.to_csv(RES / f"obs13seq_envincremental_{phase}.csv", index=False)
    return E


if __name__ == "__main__" and "--incremental" in sys.argv:
    pd.set_option("display.width", 250)
    print(env_incremental(sys.argv[sys.argv.index("--phase") + 1] if "--phase" in sys.argv else "seqmain")
          .round(3).to_string(index=False))
