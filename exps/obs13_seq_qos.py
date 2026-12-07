r"""Obs. 1.3 seqmain: task-level QoS, decision-rule sensitivity and simple environment models (offline, cached
predictions only; no VLM is re-run).

Decision rules on the sampled sequence at interval ds (samples k = 0, 1, ... of one sampling phase):
  R1 any      : declare at k if YES_k
  R2 consec2  : declare at k if YES_k and YES_{k-1}
  R3 2of3     : declare at k if YES_k and (YES_{k-1} or YES_{k-2})      (>= 2 YES among the latest 3, issued on a YES)
A declaration is supported by the YES responses it uses ({k} / {k-1, k} / YES samples among {k-2, k-1, k}).
  false alarm : a declaration all of whose supporting YES responses fall on NO-labelled frames (R1: = original FP)
  detection   : event e is detected if some declaration has a supporting YES inside [s0, s1]; delay = s_k - s0
Mission (one trajectory run, one query, one phase): false alarm if >= 1 false alarm; success if every covered event
detected and 0 false alarms.  All sampling phases are evaluated; they are not independent samples.

Exploratory task-level QoS (fixed a priori, 2026-12-07, before inspecting these results):
  primary  : event recall >= 0.9 and mission false-alarm rate <= 0.1
  sensitivity: (0.9, 0.2), (0.8, 0.2)
The original criterion (event recall >= 0.9, frame FPR <= 0.1) is kept unchanged alongside.

    python exps/obs13_seq_qos.py replay|summary|models|all --phase seqmain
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
RULES = ("R1_any", "R2_consec2", "R3_2of3")
QOS_MISSION = [(0.9, 0.1), (0.9, 0.2), (0.8, 0.2)]          # (recall >=, mission false-alarm rate <=)
QOS_FRAME = (0.9, 0.1)                                      # original (recall >=, frame FPR <=)
VLMS = ("qwen3vl4b", "qwen25vl3b")
rng = np.random.default_rng(0)


# ------------------------------------------------------------------------------------------------------- replay
def apply_rule(y, rule):
    """y: bool array of YES responses on the sampled sequence. Returns fire (bool) and support index lists."""
    n = len(y)
    fire = np.zeros(n, bool)
    sup = [[] for _ in range(n)]
    for k in range(n):
        if not y[k]:
            continue
        if rule == "R1_any":
            fire[k], sup[k] = True, [k]
        elif rule == "R2_consec2":
            if k >= 1 and y[k - 1]:
                fire[k], sup[k] = True, [k - 1, k]
        elif rule == "R3_2of3":
            prev = [j for j in (k - 2, k - 1) if j >= 0 and y[j]]
            if prev:
                fire[k], sup[k] = True, prev + [k]
    return fire, sup


def replay_rules(phase, grid=0.1):
    T, F, G = S.load_gt(phase)
    P = S.load_pred(phase)
    step = float(T.step.iloc[0])
    L = S.frame_labels(T, F, G)
    E = S.events(T, G, step)
    E = E[E.covered == 1]
    rows = []
    for v, Pv in P.groupby("vlm"):
        for t in T.itertuples():
            for q in ("A", "B"):
                pv = Pv[(Pv.traj == t.traj) & (Pv.q == q)]
                pred = pd.Series(pv.answer.to_numpy(), index=np.round(pv.frame * step, 3))
                lq = L[(L.traj == t.traj) & (L.q == q)]
                lab = pd.Series(lq.label.to_numpy(), index=np.round(lq.s, 3))
                ev = E[(E.traj == t.traj) & (E.q == q)]
                Lm = float(t.length)
                grid_s = np.round(np.arange(0, Lm + 1e-6, grid), 3)
                for ds in S.INTERVALS:
                    k = int(round(ds / grid))
                    for rule in RULES:
                        acc = []
                        for ph in range(k):
                            smp = grid_s[ph::k]
                            y = (pred.reindex(smp) == "YES").to_numpy()
                            lb = lab.reindex(smp).to_numpy()
                            fire, sup = apply_rule(y, rule)
                            fa = sum(1 for i in np.where(fire)[0] if all(lb[j] == "NO" for j in sup[i]))
                            n_no = int((lb == "NO").sum())
                            det, dly = [], []
                            for e in ev.itertuples():
                                hit = [i for i in np.where(fire)[0]
                                       if any(e.s0 - 1e-6 <= smp[j] <= e.s1 + 1e-6 for j in sup[i])]
                                det.append(bool(hit))
                                dly.append(smp[hit[0]] - e.s0 if hit else np.nan)
                            det = np.array(det, bool)
                            acc.append((det.mean() if len(det) else np.nan, int(fa > 0), fa, fa / n_no if n_no else np.nan,
                                        int(det.all() and fa == 0), int(det.all()),
                                        np.nanmean(dly) if det.any() else np.nan, len(smp)))
                        a = np.array(acc, float)
                        rows.append(dict(vlm=v, traj=t.traj, layout=t.layout, q=q, window=t.window, density=t.density,
                                         interference=t.interference, clutter=t.clutter, rep=t.rep, split=t.split,
                                         rule=rule, ds=ds, phases=k, n_events=len(ev), length=Lm,
                                         recall=np.nanmean(a[:, 0]), mission_far=a[:, 1].mean(),
                                         fa_per_mission=a[:, 2].mean(), decl_fpr=np.nanmean(a[:, 3]),
                                         mission=a[:, 4].mean(), mission_recall=a[:, 5].mean(),
                                         delay=np.nanmean(a[:, 6]) if np.isfinite(a[:, 6]).any() else np.nan,
                                         calls=a[:, 7].mean()))
    D = pd.DataFrame(rows)
    D.to_csv(RES / f"obs13seq_rules_replay_{phase}.csv", index=False)
    # consistency check: R1 must reproduce the original replay
    O = pd.read_csv(RES / f"obs13seq_replay_{phase}.csv")
    O = O[(O.p_min == S.NOMINAL[0]) & (O.f_min == S.NOMINAL[1])]
    m = D[D.rule == "R1_any"].merge(O, on=["vlm", "traj", "q", "ds"], suffixes=("", "_o"))
    print("R1 vs original replay: n", len(m), "max|d recall|", (m.recall - m.recall_o).abs().max(),
          "max|d mission|", (m.mission - m.mission_o).abs().max(), "max|d fpr|", (m.decl_fpr - m.fpr).abs().max(),
          "max|d fa/m|", (m.fa_per_mission / m.length - m.fp_per_m).abs().max())
    return D


# ------------------------------------------------------------------------------------------------------ summary
def feas_list(g, rmin, fmax, fcol):
    g = g.sort_values("ds")
    ok = g[(g.recall >= rmin) & (g[fcol].fillna(0) <= fmax)].ds.tolist()
    return ok


def summary(phase):
    D = pd.read_csv(RES / f"obs13seq_rules_replay_{phase}.csv")
    D = D[D.clutter == 1]
    mets = ["recall", "mission_far", "fa_per_mission", "decl_fpr", "mission", "mission_recall", "delay"]
    # (a) aggregated levels with layout-bootstrap CIs, split kept separate
    agg = []
    for key, g in D.groupby(["vlm", "rule", "q", "window", "interference", "split", "ds"]):
        lm = g.groupby("layout")[mets].mean()
        rec = dict(zip(["vlm", "rule", "q", "window", "interference", "split", "ds"], key), n_layouts=len(lm))
        for m in mets:
            x = lm[m].dropna().to_numpy()
            rec[m] = x.mean() if len(x) else np.nan
            if len(x) > 1:
                b = rng.choice(x, (2000, len(x))).mean(1)
                rec[f"{m}_lo"], rec[f"{m}_hi"] = np.percentile(b, 2.5), np.percentile(b, 97.5)
        agg.append(rec)
    A = pd.DataFrame(agg)
    A.to_csv(RES / f"obs13seq_taskqos_agg_{phase}.csv", index=False)
    # (b) feasible sets per design condition (mean over layouts), original + mission criteria
    keys = ["vlm", "rule", "q", "window", "density", "interference", "split"]
    C = D.groupby(keys + ["ds"])[mets].mean().reset_index()
    fe = []
    for key, g in C.groupby(keys):
        crit = [("frame", QOS_FRAME[0], QOS_FRAME[1], "decl_fpr")] + \
               [("mission", r, f, "mission_far") for r, f in QOS_MISSION]
        for kind, r, f, col in crit:
            ok = feas_list(g, r, f, col)
            fe.append(dict(zip(keys, key), criterion=f"{kind}:R>={r:g},F<={f:g}", feasible=",".join(f"{x:g}" for x in ok),
                           max_feasible=max(ok) if ok else np.nan, min_feasible=min(ok) if ok else np.nan,
                           none_feasible=int(not ok),
                           best_mission_ds=g.loc[g.mission.idxmax(), "ds"], best_mission=g.mission.max(),
                           mission_at_0p1=g[np.isclose(g.ds, 0.1)].mission.iloc[0]))
    Fe = pd.DataFrame(fe)
    Fe.to_csv(RES / f"obs13seq_taskqos_feasible_{phase}.csv", index=False)
    # (c) trajectory-level feasibility (each traj x query)
    tr = []
    for key, g in D.groupby(["vlm", "rule", "traj", "q", "split", "window", "density", "interference"]):
        for kind, r, f, col in [("frame", *QOS_FRAME, "decl_fpr")] + [("mission", r, f, "mission_far")
                                                                      for r, f in QOS_MISSION]:
            ok = feas_list(g, r, f, col)
            tr.append(dict(zip(["vlm", "rule", "traj", "q", "split", "window", "density", "interference"], key),
                           criterion=f"{kind}:R>={r:g},F<={f:g}", feasible=",".join(f"{x:g}" for x in ok),
                           max_feasible=max(ok) if ok else 0.0, none_feasible=int(not ok)))
    Tr = pd.DataFrame(tr)
    Tr.to_csv(RES / f"obs13seq_taskqos_trajfeasible_{phase}.csv", index=False)
    # (d) inverted-U test per rule: mission at ds=0.1 vs at the best fixed ds chosen on CAL, evaluated on VAL (paired)
    ut = []
    for (v, rule, I), g in D.groupby(["vlm", "rule", "interference"]):
        cal = g[g.split == "cal"].groupby("ds").mission.mean()
        dsb = float(cal.idxmax())
        val = g[g.split == "val"].groupby(["layout", "ds"]).mission.mean().unstack()
        d = (val[dsb] - val[0.1]).to_numpy()
        ut.append(dict(vlm=v, rule=rule, interference=I, best_ds_cal=dsb, val_mission_0p1=val[0.1].mean(),
                       val_mission_best=val[dsb].mean(), diff=d.mean(), p=_signflip(d), n_layouts=len(d),
                       val_argmax=float(val.mean().idxmax())))
    U = pd.DataFrame(ut)
    U.to_csv(RES / f"obs13seq_taskqos_invU_{phase}.csv", index=False)
    return A, Fe, Tr, U


def _signflip(d, n=20000):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    if np.all(d == 0):
        return 1.0
    sg = rng.choice([-1, 1], (n, len(d)))
    return float((np.abs((sg * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


# ------------------------------------------------------------------------------------------------------- models
FEATS = {
    "M0_base": [],
    "M1_window": ["logW"],
    "M2_interf": ["interf"],
    "M3_win+interf": ["logW", "interf"],
    "M4_+density": ["logW", "interf", "density"],
    "M5_+complexity": ["logW", "interf", "density", "entropy", "dssim_per_m", "semvar_per_m"],
}
INPUT_SOURCE = {
    "logW": "log mean visibility window W (m) of the query's events: SIMULATOR GT here; before deployment only "
            "approximable from map geometry + route + camera model (D_visible-type proxy)",
    "interf": "same-colour distractor exposure (fraction of frames with one visible): SIMULATOR GT here; before "
              "deployment needs a prior semantic map of confusable objects (rarely available)",
    "density": "events per metre: SIMULATOR GT here; before deployment from the mission/map prior",
    "entropy/dssim/semvar": "image statistics: computable from camera images without GT (causal online, or from a "
                            "prior survey run)",
    "log ds": "the decision variable (always known)",
    "query intercept": "target/VLM recognisability, calibrated offline per (VLM, query)",
}


def _fit_glm(X, y, w, fam, off=None, ridge=1e-2, it=200):
    """IRLS for binomial (y in [0,1], weights w = trials) or Poisson (offset off) with a small ridge."""
    n, p = X.shape
    b = np.zeros(p)
    off = np.zeros(n) if off is None else off
    R = ridge * np.eye(p)
    R[0, 0] = 0
    for _ in range(it):
        eta = X @ b + off
        if fam == "binomial":
            mu = 1 / (1 + np.exp(-np.clip(eta, -30, 30)))
            W = w * mu * (1 - mu) + 1e-9
            z = eta - off + (y - mu) / (mu * (1 - mu) + 1e-9)
        else:
            mu = np.exp(np.clip(eta, -30, 30))
            W = w * mu + 1e-9
            z = eta - off + (y - mu) / (mu + 1e-9)
        bn = np.linalg.solve(X.T @ (W[:, None] * X) + R, X.T @ (W * z))
        if np.max(np.abs(bn - b)) < 1e-8:
            b = bn
            break
        b = bn
    return b


def _design(D, feats, zs):
    cols = [np.ones(len(D)), (D.q == "B").astype(float).to_numpy(), np.log(D.ds.to_numpy())]
    for f in feats:
        x = D[f].to_numpy(float)
        cols.append((x - zs[f][0]) / zs[f][1])
    return np.column_stack(cols)


def models(phase, rule_list=RULES):
    D = pd.read_csv(RES / f"obs13seq_rules_replay_{phase}.csv")
    M = pd.read_csv(RES / f"obs13seq_trajmetrics_{phase}.csv")
    D = D.merge(M[["traj", "q", "W_mean", "dis_exposure", "event_density", "entropy", "dssim_per_m",
                   "semvar_per_m"]], on=["traj", "q"])
    D["logW"] = np.log(D.W_mean)
    D["interf"] = D.dis_exposure
    D["density"] = D.event_density
    out, pr = [], []
    for v in VLMS:
        for rule in rule_list:
            Z = D[(D.vlm == v) & (D.rule == rule)].copy()
            C, V = Z[Z.split == "cal"], Z[Z.split == "val"].copy()
            zs = {f: (C[f].mean(), C[f].std() if C[f].std() > 0 else 1.0)
                  for f in ["logW", "interf", "density", "entropy", "dssim_per_m", "semvar_per_m"]}
            for mname, feats in FEATS.items():
                Xc, Xv = _design(C, feats, zs), _design(V, feats, zs)
                br = _fit_glm(Xc, C.recall.to_numpy(), C.n_events.to_numpy(float), "binomial")
                # Poisson for false alarms per mission, offset log(calls); interference enters as log(exposure+0.01)
                Xc2, Xv2 = Xc.copy(), Xv.copy()
                if "interf" in feats:
                    j = 3 + feats.index("interf")
                    Xc2[:, j] = np.log(C.interf + 0.01)
                    Xv2[:, j] = np.log(V.interf + 0.01)
                bf = _fit_glm(Xc2, C.fa_per_mission.to_numpy(), np.ones(len(C)), "poisson",
                              off=np.log(C.calls.to_numpy()))
                rec_p = 1 / (1 + np.exp(-(Xv @ br)))
                fa_p = np.exp(Xv2 @ bf + np.log(V.calls.to_numpy()))
                far_p = 1 - np.exp(-fa_p)
                mis_p = rec_p ** V.n_events.to_numpy() * (1 - far_p)
                V = V.assign(rec_p=rec_p, fa_p=fa_p, far_p=far_p, mis_p=mis_p, model=mname)
                pr.append(V[["vlm", "rule", "model", "traj", "layout", "q", "window", "density", "interference",
                             "ds", "recall", "rec_p", "fa_per_mission", "fa_p", "mission_far", "far_p", "mission",
                             "mis_p"]])
                # feasibility agreement per (traj, q) on validation, primary mission criterion
                agree, mfe, none_ok = [], [], []
                for _, g in V.groupby(["traj", "q"]):
                    ob = (g.recall >= 0.9) & (g.mission_far <= 0.1)
                    pdn = (g.rec_p >= 0.9) & (g.far_p <= 0.1)
                    agree.append((ob == pdn).mean())
                    mo = g.ds[ob].max() if ob.any() else 0.0
                    mp = g.ds[pdn].max() if pdn.any() else 0.0
                    mfe.append(abs(mo - mp))
                    none_ok.append(int((not ob.any()) == (not pdn.any())))
                n_par = 3 + len(feats)
                out.append(dict(vlm=v, rule=rule, model=mname, n_params_each=n_par,
                                recall_mae=np.abs(V.recall - rec_p).mean(),
                                far_mae=np.abs(V.mission_far - far_p).mean(),
                                fa_mae=np.abs(V.fa_per_mission - fa_p).mean(),
                                mission_mae=np.abs(V.mission - mis_p).mean(),
                                feas_ds_agreement=np.mean(agree), maxfeas_abs_err=np.mean(mfe),
                                none_feasible_agreement=np.mean(none_ok),
                                cal_recall_mae=np.abs(C.recall - 1 / (1 + np.exp(-(Xc @ br)))).mean(),
                                cal_far_mae=np.abs(C.mission_far - (1 - np.exp(-np.exp(Xc2 @ bf + np.log(C.calls))))).mean()))
    O = pd.DataFrame(out)
    O.to_csv(RES / f"obs13seq_envmodels_{phase}.csv", index=False)
    pd.concat(pr).to_csv(RES / f"obs13seq_envmodels_pred_{phase}.csv", index=False)
    pd.DataFrame([dict(input=k, source=s) for k, s in INPUT_SOURCE.items()]).to_csv(
        RES / f"obs13seq_envmodels_inputs_{phase}.csv", index=False)
    return O


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["replay", "summary", "models", "all"])
    ap.add_argument("--phase", default="seqmain")
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    if a.step in ("replay", "all"):
        replay_rules(a.phase)
    if a.step in ("summary", "all"):
        A, Fe, Tr, U = summary(a.phase)
        print(U.round(3).to_string(index=False))
    if a.step in ("models", "all"):
        print(models(a.phase).round(3).to_string(index=False))


if __name__ == "__main__":
    main()


# --------------------------------------------------------------------------------- segments (mission length study)
SEG_LENS = (6.0, 10.0)                 # plus the full trajectory; non-overlapping sub-trajectories from s = 0


def replay_segments(phase, grid=0.1, base=S.OUT):
    """Like replay_rules, but missions are also evaluated on non-overlapping sub-trajectories of 6 m and 10 m (and
    the full length).  Per segment: events fully inside it count for recall; declarations at samples inside it count
    as false alarms; mission FAR = P(>= 1 false alarm), success = all contained events detected and 0 false alarms;
    interference exposure is recomputed inside the segment.  No independence assumption is used anywhere."""
    T, F, G = S.load_gt(phase, base)
    P = S.load_pred(phase, base)
    step = float(T.step.iloc[0])
    L = S.frame_labels(T, F, G)
    E = S.events(T, G, step)
    E = E[E.covered == 1]
    ex = pd.read_csv(base / f"exposure_{phase}.csv")[["traj", "frame", "q", "dis_n"]]
    ex["s"] = np.round(ex.frame * step, 3)
    rows = []
    for v, Pv in P.groupby("vlm"):
        for t in T.itertuples():
            Lm = float(t.length)
            segs = [(Lm, 0.0, Lm + 0.01)] + [(sl, a, a + sl) for sl in SEG_LENS if sl < Lm
                                            for a in np.arange(0, Lm - sl + 1e-6, sl)]
            for q in ("A", "B"):
                pv = Pv[(Pv.traj == t.traj) & (Pv.q == q)]
                pred = pd.Series(pv.answer.to_numpy(), index=np.round(pv.frame * step, 3))
                lq = L[(L.traj == t.traj) & (L.q == q)]
                lab = pd.Series(lq.label.to_numpy(), index=np.round(lq.s, 3))
                ev = E[(E.traj == t.traj) & (E.q == q)]
                eq = ex[(ex.traj == t.traj) & (ex.q == q)]
                grid_s = np.round(np.arange(0, Lm + 1e-6, grid), 3)
                for ds in S.INTERVALS:
                    k = int(round(ds / grid))
                    for rule in RULES:
                        acc = {si: [] for si in range(len(segs))}
                        for ph in range(k):
                            smp = grid_s[ph::k]
                            y = (pred.reindex(smp) == "YES").to_numpy()
                            lb = lab.reindex(smp).to_numpy()
                            fire, sup = apply_rule(y, rule)
                            fa_at = np.array([fire[i] and all(lb[j] == "NO" for j in sup[i]) for i in range(len(y))])
                            for si, (sl, a, b) in enumerate(segs):
                                inseg = (smp >= a - 1e-6) & (smp < b - 1e-6)
                                fa = int((fa_at & inseg).sum())
                                n_no = int(((lb == "NO") & inseg).sum())
                                det = []
                                for e in ev.itertuples():
                                    if e.s0 < a - 1e-6 or e.s1 >= b - 1e-6:
                                        continue
                                    det.append(any(e.s0 - 1e-6 <= smp[j] <= e.s1 + 1e-6
                                                   for i in np.where(fire)[0] for j in sup[i]))
                                det = np.array(det, bool)
                                acc[si].append((det.mean() if len(det) else np.nan, int(fa > 0), fa,
                                                fa / n_no if n_no else np.nan, int(det.all() and fa == 0), len(det),
                                                int(inseg.sum()), int(det.all())))
                        for si, (sl, a, b) in enumerate(segs):
                            A_ = np.array(acc[si], float)
                            es = eq[(eq.s >= a - 1e-6) & (eq.s < b - 1e-6)]
                            rows.append(dict(vlm=v, traj=t.traj, layout=t.layout, q=q, window=t.window,
                                             density=t.density, interference=t.interference, clutter=t.clutter,
                                             split=t.split, rule=rule, ds=ds, seg_len=round(sl, 3),
                                             seg_start=round(a, 3), full=int(si == 0), phases=k,
                                             n_events=int(A_[0, 5]), recall=np.nanmean(A_[:, 0]) if A_[0, 5] else np.nan,
                                             mission_far=A_[:, 1].mean(), fa_per_mission=A_[:, 2].mean(),
                                             frame_fpr=np.nanmean(A_[:, 3]), mission=A_[:, 4].mean(),
                                             calls=A_[:, 6].mean(),
                                             mission_allrec=A_[:, 7].mean() if A_[0, 5] else np.nan, interf_seg=float((es.dis_n > 0).mean())
                                             if len(es) else 0.0))
    D = pd.DataFrame(rows)
    D["fa_per_10m"] = D.fa_per_mission / D.seg_len * 10
    D.to_csv(RES / f"obs13seq_segments_{phase}.csv", index=False)
    return D


# ------------------------------------------------------------------------------------- M3: frozen QoS model
M3_FORM = {
    "recall": "logit(recall) = b0 + b1*[q=B] + b2*log(ds) + b3*z(log W) + b4*z(E)   (binomial IRLS, weight = number "
              "of events in the mission; small ridge 1e-2 on non-intercept terms)",
    "mission_far": "cloglog(FAR) = a0 + a1*[q=B] + a2*log(ds) + a3*z(log W) + a4*log(E + 0.01) [+ g*log(len/10)]  "
                   "(binomial IRLS on the empirical per-mission false-alarm frequency over sampling phases, weight 1 "
                   "per mission row; FAR is modelled directly, no independence / Poisson conversion)",
    "fa_count": "log E[FA] = log(calls) + c0 + c1*[q=B] + c2*log(ds) + c3*z(log W) + c4*log(E + 0.01)   (Poisson IRLS)",
    "inputs": "W = mean rendered visibility window (m) of the query's events in the trajectory (oracle: simulator GT); "
              "E = fraction of frames in the mission with a same-colour distractor of the query visible (oracle: "
              "simulator GT); ds = spatial inference interval (m); len = mission length (m); q = query (A green box, "
              "B blue chair); z() = standardisation with the fitting data's mean / sd (stored)",
    "fit": "separately per VLM x decision rule; recall on full-length warehouse missions; FAR and FA count on "
           "warehouse missions of 6 m, 10 m and 20 m (non-overlapping sub-trajectories from s = 0, all phases)",
}


def _glm_cloglog(X, y, off=None, ridge=1e-2, it=300):
    n, p = X.shape
    off = np.zeros(n) if off is None else off
    b = np.zeros(p)
    b[0] = np.log(-np.log(1 - np.clip(y.mean(), 1e-3, 1 - 1e-3)))
    R = ridge * np.eye(p)
    R[0, 0] = 0
    for _ in range(it):
        eta = np.clip(X @ b + off, -20, 3)
        mu = np.clip(1 - np.exp(-np.exp(eta)), 1e-9, 1 - 1e-9)
        d = np.exp(eta) * np.exp(-np.exp(eta)) + 1e-12
        W = d * d / (mu * (1 - mu))
        z = eta - off + (y - mu) / d
        bn = np.linalg.solve(X.T @ (W[:, None] * X) + R, X.T @ (W * z))
        if np.max(np.abs(bn - b)) < 1e-8:
            return bn
        b = 0.5 * b + 0.5 * bn if _ > 50 else bn
    return b


def _m3_X(D, zs, kind, length_mode="fit"):
    cols = [np.ones(len(D)), (D.q == "B").astype(float).to_numpy(), np.log(D.ds.to_numpy()),
            (np.log(D.W_mean.to_numpy()) - zs["logW"][0]) / zs["logW"][1]]
    if kind == "recall":
        cols.append((D.E.to_numpy() - zs["E"][0]) / zs["E"][1])
    else:
        cols.append(np.log(D.E.to_numpy() + 0.01))
        if kind == "far" and length_mode == "fit":
            cols.append(np.log(D.seg_len.to_numpy() / 10.0))
    return np.column_stack(cols)


def m3_fit(Dfull, Dseg, length_mode="fit"):
    """Dfull: full-length mission rows (recall); Dseg: mission rows of all lengths (FAR, FA). Returns a param dict."""
    zs = {"logW": (float(np.log(Dfull.W_mean).mean()), float(np.log(Dfull.W_mean).std())),
          "E": (float(Dfull.E.mean()), float(Dfull.E.std()))}
    r = Dfull.dropna(subset=["recall"])
    br = _fit_glm(_m3_X(r, zs, "recall"), r.recall.to_numpy(), r.n_events.to_numpy(float), "binomial")
    off = np.log(Dseg.seg_len.to_numpy() / 10.0) if length_mode == "fixed1" else None
    bf = _glm_cloglog(_m3_X(Dseg, zs, "far", length_mode), Dseg.mission_far.to_numpy(), off)
    bc = _fit_glm(_m3_X(Dseg, zs, "fa"), Dseg.fa_per_mission.to_numpy(), np.ones(len(Dseg)), "poisson",
                  off=np.log(Dseg.calls.to_numpy()))
    return dict(zscore=zs, recall=br.tolist(), far=bf.tolist(), fa=bc.tolist(), length_mode=length_mode)


def m3_predict(par, D):
    zs = par["zscore"]
    rec = 1 / (1 + np.exp(-(_m3_X(D, zs, "recall") @ np.array(par["recall"]))))
    eta = _m3_X(D, zs, "far", par["length_mode"]) @ np.array(par["far"])
    if par["length_mode"] == "fixed1":
        eta = eta + np.log(D.seg_len.to_numpy() / 10.0)
    far = 1 - np.exp(-np.exp(np.clip(eta, -30, 5)))
    fa = np.exp(_m3_X(D, zs, "fa") @ np.array(par["fa"]) + np.log(D.calls.to_numpy()))
    return rec, far, fa


def attach_inputs(D, phase, base=S.OUT):
    M = pd.read_csv(RES / f"obs13seq_trajmetrics_{phase}.csv")[["traj", "q", "W_mean"]]
    D = D.merge(M, on=["traj", "q"], how="left")
    D["E"] = D.interf_seg
    return D


def feas_eval(D, rmin=0.9, fmax=0.1):
    """D: rows (traj, q, ds) with observed recall / mission_far and predicted rec_p / far_p (one mission length).
    Per-ds classification: positive = feasible (recall >= rmin and FAR <= fmax)."""
    D = D.dropna(subset=["recall"]).copy()
    D["obs"] = (D.recall >= rmin) & (D.mission_far <= fmax)
    D["pred"] = (D.rec_p >= rmin) & (D.far_p <= fmax)
    tp, fp = int((D.obs & D.pred).sum()), int((~D.obs & D.pred).sum())
    fn, tn = int((D.obs & ~D.pred).sum()), int((~D.obs & ~D.pred).sum())
    per, op_viol = [], []
    for _, g in D.groupby(["vlm", "traj", "q"]):
        mo = g.ds[g.obs].max() if g.obs.any() else 0.0
        mp = g.ds[g.pred].max() if g.pred.any() else 0.0
        per.append(dict(maxfeas_obs=mo, maxfeas_pred=mp, none_obs=int(not g.obs.any()), none_pred=int(not g.pred.any()),
                        feas_obs=",".join(f"{x:g}" for x in g.ds[g.obs]), feas_pred=",".join(f"{x:g}" for x in g.ds[g.pred])))
        if g.pred.any():                                  # operate at the largest predicted-feasible interval
            op_viol.append(int(not g.obs[g.ds == mp].iloc[0]))
    Pp = pd.DataFrame(per)
    nt = int(((Pp.none_obs == 1) & (Pp.none_pred == 1)).sum())
    return dict(n_ds=len(D), recall_mae=float((D.recall - D.rec_p).abs().mean()),
                far_mae=float((D.mission_far - D.far_p).abs().mean()),
                far_bias=float((D.far_p - D.mission_far).mean()),
                precision=tp / (tp + fp) if tp + fp else np.nan, recall_cls=tp / (tp + fn) if tp + fn else np.nan,
                false_feasible_rate=fp / (fp + tn) if fp + tn else np.nan,
                qos_violation_rate=fp / (tp + fp) if tp + fp else np.nan,
                op_violation_rate=float(np.mean(op_viol)) if op_viol else np.nan,
                maxfeas_mae=float((Pp.maxfeas_obs - Pp.maxfeas_pred).abs().mean()),
                maxfeas_bias=float((Pp.maxfeas_pred - Pp.maxfeas_obs).mean()),
                none_obs=int(Pp.none_obs.sum()), none_pred=int(Pp.none_pred.sum()), none_tp=nt,
                none_precision=nt / Pp.none_pred.sum() if Pp.none_pred.sum() else np.nan,
                none_recall=nt / Pp.none_obs.sum() if Pp.none_obs.sum() else np.nan, n_missions=len(Pp))
