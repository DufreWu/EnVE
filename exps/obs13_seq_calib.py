r"""Obs. 1.3 few-layout perception-capability calibration of the semantic QoS model (EXPLORATORY ADAPTATION).

Office / Simple Room data were already used to diagnose the frozen-M3 transfer failure, so everything here is an
exploratory adaptation analysis, not confirmatory validation. Cached predictions only; no VLM re-run.

Perception-capability parameters (per VLM x query; gamma also per decision rule):
  r     = per-frame detection probability on eligible target frames of *detectable* events (>= 1 YES at the 0.1 m grid)
  c     = per-frame confusion probability: YES rate on NO frames with a same-colour distractor of another class visible
  gamma = empirical dense-sampling recall ceiling: event recall at ds = 0.1 m (every grid frame) under the rule.
          Finite-sample empirical ceiling, not a theoretical upper bound.
Environment characteristics stay W (visibility window) and E (interference exposure), as in M3.

Baselines (all keep the M3 structure except B6):
  B0 frozen warehouse M3
  B1 c-update:      cloglog(FAR) += log(c_s / c_wh)                    (FA intensity proportional to confusion)
  B2 gamma-update:  recall = clip(recall_M3 * gamma_s / gamma_wh, 0, 1)
  B3 B1 + B2
  B4 B3 + recall logit shifted by logit(r_s) - logit(r_wh) before the gamma scaling
  B5 full scene-specific M3 refit on the calibration layouts (warehouse z-scores kept, same ridge)
  B6 empirical QoS lookup table (VLM x rule x query x window x interference x ds x mission type; window pooled when the
     calibration layouts do not contain the test window)

Fixed a priori (not tuned on results):
  shrinkage toward warehouse values: c and r with 20 pseudo-frames, gamma with 2 pseudo-events
  splits: every combination of k = 1, 2, 3 calibration layouts; test = remaining layouts of the scene (main
          conditions); room long_scaled (exploratory) layouts are always test only
  conservative bounds: one-sided 90 % Beta quantiles; frame counts deflated by the design effect
          (frames per distractor-exposure episode for c, frames per event for r); B6 with Jeffreys priors on events
          (recall) and missions (FAR). Not a strict QoS guarantee: frames / missions are correlated and samples small.

    python exps/obs13_seq_calib.py
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as Beta

sys.path.insert(0, str(Path(__file__).parent))
import obs13_seq as S  # noqa: E402
import obs13_seq_qos as Q  # noqa: E402
import obs13_seq_heldout as H  # noqa: E402

RES = S.RESULTS
FROZEN = RES / "obs13seq_M3_frozen.json"
M_C, M_R, M_G = 20.0, 20.0, 2.0          # shrinkage pseudo-counts
ALPHA = 0.10                            # one-sided bound level
KS = (1, 2, 3)
RULES = Q.RULES
MODELS = ("B0", "B1", "B2", "B3", "B4", "B5", "B6")


# ------------------------------------------------------------------------------------------------ perception counts
def _runs(b):
    b = np.asarray(b, bool)
    return int(((b[1:] & ~b[:-1]).sum() + b[0])) if len(b) else 0


def perception_counts(phase):
    """Per (vlm, layout, traj, q): frame counts for c and r, event counts. Rule-specific gamma counts come from the
    dense (ds = 0.1) full-mission replay."""
    X = S.frame_table(phase)
    T, F, G = S.load_gt(phase)
    Ev = S.events(T, G, float(T.step.iloc[0]))
    Ev = Ev[Ev.covered == 1]
    rows = []
    for (v, traj, q), g in X.groupby(["vlm", "traj", "q"]):
        g = g.sort_values("s")
        no_d = g[(g.label == "NO") & g.dvis]
        # distractor-exposure episodes: runs of dvis frames (on NO frames)
        epi = _runs(((g.label == "NO") & g.dvis).to_numpy())
        r_k = r_n = n_ev = n_det = n_evfr = 0
        for e in Ev[(Ev.traj == traj) & (Ev.q == q)].itertuples():
            w = g[(g.s >= e.s0 - 1e-6) & (g.s <= e.s1 + 1e-6) & (g.label == "YES")]
            n_ev += 1
            if w.yes.sum() > 0:
                n_det += 1
                r_k += int(w.yes.sum())
                r_n += len(w)
                n_evfr += 1
        rows.append(dict(vlm=v, traj=traj, layout=g.layout.iloc[0], q=q, c_k=int(no_d.yes.sum()), c_n=len(no_d),
                         c_epi=epi, r_k=r_k, r_n=r_n, r_events=n_evfr, n_ev=n_ev, n_det_r1grid=n_det))
    C = pd.DataFrame(rows)
    Sg = pd.read_csv(RES / f"obs13seq_segments_{phase}.csv")
    Sg = Sg[(Sg.full == 1) & np.isclose(Sg.ds, 0.1)][["vlm", "traj", "q", "rule", "n_events", "recall"]]
    Sg["g_k"] = Sg.recall * Sg.n_events
    Sg = Sg.rename(columns={"n_events": "g_n"})[["vlm", "traj", "q", "rule", "g_k", "g_n"]]
    return C, Sg


def estimate(C, Sg, ref=None):
    """Point estimates and one-sided bounds per (vlm, q) [+ rule for gamma] from the given rows.
    ref: warehouse values (prior centre); None = raw estimates (used for the warehouse reference itself)."""
    out = {}
    for (v, q), g in C.groupby(["vlm", "q"]):
        ck, cn, ce = g.c_k.sum(), g.c_n.sum(), max(g.c_epi.sum(), 1)
        rk, rn, re_ = g.r_k.sum(), g.r_n.sum(), max(g.r_events.sum(), 1)
        if ref is None:
            c, r = (ck + 0.5) / (cn + 1), (rk + 0.5) / (rn + 1)
            out[(v, q)] = dict(c=c, r=r, c_k=ck, c_n=cn, r_k=rk, r_n=rn)
            continue
        c0, r0 = ref[(v, q)]["c"], ref[(v, q)]["r"]
        a, b = ck + M_C * c0, cn - ck + M_C * (1 - c0)
        c = a / (a + b)
        deff = max(cn / ce, 1.0)
        c_hi = Beta.ppf(1 - ALPHA, a / deff, b / deff)
        a, b = rk + M_R * r0, rn - rk + M_R * (1 - r0)
        r = a / (a + b)
        deff = max(rn / re_, 1.0)
        r_lo = Beta.ppf(ALPHA, a / deff, b / deff)
        out[(v, q)] = dict(c=c, c_hi=c_hi, r=r, r_lo=r_lo, c_k=ck, c_n=cn, c_epi=ce, r_k=rk, r_n=rn)
    for (v, q, rule), g in Sg.groupby(["vlm", "q", "rule"]):
        k, n = g.g_k.sum(), g.g_n.sum()
        d = out[(v, q)]
        if ref is None:
            d[f"g|{rule}"] = k / n
            continue
        g0 = min(ref[(v, q)][f"g|{rule}"], 1 - 1e-6)
        a, b = k + M_G * g0, n - k + M_G * (1 - g0)
        d[f"g|{rule}"] = a / (a + b)
        d[f"glo|{rule}"] = Beta.ppf(ALPHA, a, b)
        d[f"g_n|{rule}"] = n
    return out


# ------------------------------------------------------------------------------------------------------ prediction
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def predict_param(D, frozen, ref, est, model, conservative=False):
    """B0-B4 on mission rows D (one vlm x rule)."""
    v, rule = D.vlm.iloc[0], D.rule.iloc[0]
    par = frozen["models"][f"{v}|{rule}"]
    zs = par["zscore"]
    eta_r = Q._m3_X(D, zs, "recall") @ np.array(par["recall"])
    eta_f = Q._m3_X(D, zs, "far", par["length_mode"]) @ np.array(par["far"])
    qs = D.q.to_numpy()
    upd_c = model in ("B1", "B3", "B4")
    upd_g = model in ("B2", "B3", "B4")
    upd_r = model == "B4"
    sfx = "_hi" if conservative else ""
    if upd_r:
        rv = np.array([est[(v, q)]["r_lo" if conservative else "r"] for q in qs])
        r0 = np.array([ref[(v, q)]["r"] for q in qs])
        eta_r = eta_r + _logit(rv) - _logit(r0)
    rec = 1 / (1 + np.exp(-eta_r))
    if upd_g:
        gk = f"glo|{rule}" if conservative else f"g|{rule}"
        gv = np.array([est[(v, q)][gk] for q in qs])
        g0 = np.array([ref[(v, q)][f"g|{rule}"] for q in qs])
        rec = np.clip(rec * gv / g0, 0, 1)
    if upd_c:
        cv = np.array([est[(v, q)]["c" + sfx] for q in qs])
        c0 = np.array([ref[(v, q)]["c"] for q in qs])
        eta_f = eta_f + np.log(cv / c0)
    far = 1 - np.exp(-np.exp(np.clip(eta_f, -30, 5)))
    return rec, far


def fit_b5(Dcal, frozen, v, rule):
    """Scene-specific M3 refit; warehouse z-scores and fitting procedure kept."""
    zs = frozen["models"][f"{v}|{rule}"]["zscore"]
    full = Dcal[Dcal.full == 1].dropna(subset=["recall"])
    br = Q._fit_glm(Q._m3_X(full, zs, "recall"), full.recall.to_numpy(), full.n_events.to_numpy(float), "binomial")
    bf = Q._glm_cloglog(Q._m3_X(Dcal, zs, "far", "fit"), Dcal.mission_far.to_numpy())
    return dict(zscore=zs, recall=br.tolist(), far=bf.tolist(), length_mode="fit")


def predict_b5(par, D):
    zs = par["zscore"]
    rec = 1 / (1 + np.exp(-(Q._m3_X(D, zs, "recall") @ np.array(par["recall"]))))
    eta = Q._m3_X(D, zs, "far", "fit") @ np.array(par["far"])
    return rec, 1 - np.exp(-np.exp(np.clip(eta, -30, 5)))


def predict_b6(Dcal, D, conservative=False):
    keys = ["vlm", "rule", "q", "interference", "ds", "mission_type"]
    Dcal = Dcal.dropna(subset=["recall"]).assign(ek=lambda x: x.recall * x.n_events)

    def table(kk):
        A = Dcal.groupby(kk).agg(ek=("ek", "sum"), en=("n_events", "sum"), fk=("mission_far", "sum"),
                                 fn=("mission_far", "size")).reset_index()
        if conservative:
            A["rec_t"] = Beta.ppf(ALPHA, A.ek + 0.5, A.en - A.ek + 0.5)
            A["far_t"] = Beta.ppf(1 - ALPHA, A.fk + 0.5, A.fn - A.fk + 0.5)
        else:
            A["rec_t"] = A.ek / A.en
            A["far_t"] = A.fk / A.fn
        return A[kk + ["rec_t", "far_t"]]

    M = D.merge(table(keys + ["window"]), on=keys + ["window"], how="left")
    P = M.merge(table(keys), on=keys, how="left", suffixes=("", "_pool"))
    miss = P.rec_t.isna()
    P.loc[miss, "rec_t"] = P.loc[miss, "rec_t_pool"]
    P.loc[miss, "far_t"] = P.loc[miss, "far_t_pool"]
    return P.rec_t.to_numpy(), P.far_t.to_numpy(), float(miss.mean())


# ------------------------------------------------------------------------------------------------------------ data
def load_phase(ph):
    D = H.load_missions(ph)
    D["mission_type"] = np.where(D.full == 1, "full", np.where(D.unified6 == 1, "6m", "other"))
    if ph == "seqroom":
        D = D[D.full == 1].assign(mission_type="6m")
    else:
        D = D[D.mission_type.isin(["full", "6m"])]
    return D


def cost(Dcal_traj, phase):
    T = pd.read_csv(S.OUT / f"trajectories_{phase}.csv")
    T = T[T.traj.isin(Dcal_traj)]
    fr = (T.length / T.step).round().astype(int) + 1
    return dict(cal_traj=len(T), cal_frames=int(fr.sum()), cal_vlm_calls=int(2 * fr.sum()), cal_m=float(T.length.sum()))


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    frozen = json.load(open(FROZEN))
    print("frozen M3", hashlib.md5(open(FROZEN, "rb").read()).hexdigest())

    # --- perception parameters: warehouse reference + per-scene / per-layout descriptive table (Task 2)
    Cw, Sw = perception_counts("seqmain")
    ref = estimate(Cw, Sw)
    par_rows = []

    def add_rows(C, Sg, scene, unit, unit_val, window=None):
        e = estimate(C, Sg)
        for (v, q), d in e.items():
            row = dict(scene=scene, unit=unit, unit_val=unit_val, window=window, vlm=v, q=q, r=d["r"], c=d["c"],
                       c_frames=d["c_n"], r_frames=d["r_n"])
            for rule in RULES:
                row[f"gamma_{rule}"] = d.get(f"g|{rule}", np.nan)
            par_rows.append(row)

    CS, SS = {"seqmain": (Cw, Sw)}, {}
    for ph in ("seqoffice", "seqroom"):
        CS[ph] = perception_counts(ph)
    for ph, (C, Sg) in CS.items():
        T = pd.read_csv(S.OUT / f"trajectories_{ph}.csv")[["traj", "window", "exploratory"] if ph != "seqmain"
                                                            else ["traj", "window"]]
        if ph == "seqmain":
            T["exploratory"] = 0
        C2, S2 = C.merge(T, on="traj"), Sg.merge(T, on="traj")
        sc = H.SCENE[ph]
        add_rows(C2, S2, sc, "scene", "all")
        for w in C2.window.unique():
            add_rows(C2[C2.window == w], S2[S2.window == w], sc, "window", w, w)
        for lay in C2.layout.unique():
            tr = C2[C2.layout == lay].traj.unique()
            add_rows(C2[C2.layout == lay], S2[S2.traj.isin(tr)], sc, "layout", lay, C2[C2.layout == lay].window.iloc[0])
    Par = pd.DataFrame(par_rows)
    Par.to_csv(RES / "obs13seq_calib_perception_params.csv", index=False)
    # rule-level declaration confusion: false declarations at ds 0.1 per distractor-exposure episode (descriptive)
    dc = []
    for ph, (C, Sg) in CS.items():
        Sx = pd.read_csv(RES / f"obs13seq_segments_{ph}.csv")
        Sx = Sx[(Sx.full == 1) & np.isclose(Sx.ds, 0.1) & (Sx.interference == 1)]
        epi = C.groupby(["vlm", "traj", "q"]).c_epi.sum().reset_index()
        m = Sx.merge(epi, on=["vlm", "traj", "q"])
        for (v, q, rule), g in m.groupby(["vlm", "q", "rule"]):
            dc.append(dict(scene=H.SCENE[ph], vlm=v, q=q, rule=rule, fa_decl=g.fa_per_mission.sum(),
                           episodes=g.c_epi.sum(), decl_per_episode=g.fa_per_mission.sum() / max(g.c_epi.sum(), 1)))
    pd.DataFrame(dc).to_csv(RES / "obs13seq_calib_decl_confusion.csv", index=False)

    # --- few-layout calibration (Task 3 / 4 / 5)
    ev_rows, pred_rows = [], []
    for ph in ("seqoffice", "seqroom"):
        D = load_phase(ph)
        C, Sg = CS[ph]
        main_lay = sorted(D[D.exploratory == 0].layout.unique())
        expl = D[D.exploratory == 1]
        for k in KS:
            for cal in itertools.combinations(main_lay, k):
                cal = list(cal)
                Dcal = D[D.layout.isin(cal)]
                Dtest = D[(D.exploratory == 0) & ~D.layout.isin(cal)]
                strat = int(Dcal.window.nunique() > 1) if ph == "seqoffice" else 1
                ctr = sorted(Dcal.traj.unique())
                est = estimate(C[C.traj.isin(ctr)], Sg[Sg.traj.isin(ctr)], ref)
                cst = cost(ctr, ph)
                for test_name, Dt in (("main", Dtest), ("long_scaled", expl)):
                    if Dt.empty:
                        continue
                    for (v, rule), g in Dt.groupby(["vlm", "rule"]):
                        gc = Dcal[(Dcal.vlm == v) & (Dcal.rule == rule)]
                        b5 = fit_b5(gc, frozen, v, rule)
                        for model in MODELS:
                            for cons in ((False, True) if model in ("B1", "B2", "B3", "B4", "B6") else (False,)):
                                fb = np.nan
                                if model == "B5":
                                    rec, far = predict_b5(b5, g)
                                elif model == "B6":
                                    rec, far, fb = predict_b6(gc, g, cons)
                                else:
                                    rec, far = predict_param(g, frozen, ref, est, model, cons)
                                G = g.assign(rec_p=rec, far_p=far)
                                for mt, h in G.groupby("mission_type"):
                                    e = Q.feas_eval(h)
                                    e.update(scene=H.SCENE[ph], test=test_name, k=k, cal="+".join(cal),
                                             stratified=strat, vlm=v, rule=rule, model=model,
                                             estimate="conservative" if cons else "point", mission_type=mt,
                                             b6_fallback=fb, **cst)
                                    ev_rows.append(e)
                                if k == 3 or (ph == "seqroom" and k == 3):
                                    pred_rows.append(G[["vlm", "rule", "traj", "q", "ds", "mission_type", "recall",
                                                        "mission_far", "rec_p", "far_p"]].assign(
                                        scene=H.SCENE[ph], test=test_name, k=k, cal="+".join(cal), model=model,
                                        estimate="conservative" if cons else "point"))
        print(ph, "done")
    E = pd.DataFrame(ev_rows)
    E.to_csv(RES / "obs13seq_calib_eval_splits.csv", index=False)
    pd.concat(pred_rows).to_csv(RES / "obs13seq_calib_pred_k3.csv", index=False)
    met = ["recall_mae", "far_mae", "far_bias", "precision", "recall_cls", "false_feasible_rate", "qos_violation_rate",
           "op_violation_rate", "maxfeas_mae", "maxfeas_bias", "none_recall", "none_precision"]
    A = E.groupby(["scene", "test", "mission_type", "model", "estimate", "vlm", "rule", "k"])[met + ["cal_frames"]].mean()
    A["n_splits"] = E.groupby(["scene", "test", "mission_type", "model", "estimate", "vlm", "rule", "k"]).size()
    A.reset_index().to_csv(RES / "obs13seq_calib_eval_summary.csv", index=False)
    # pooled over vlm x rule, for a compact view
    P = E.groupby(["scene", "test", "mission_type", "model", "estimate", "k"])[met].mean().reset_index()
    P.to_csv(RES / "obs13seq_calib_eval_pooled.csv", index=False)
    print(P.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
