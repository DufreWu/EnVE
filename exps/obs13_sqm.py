r"""Frozen candidate Semantic QoS Model (SQM) of Obs. 1.3: freeze, frozen-adaptation validation on NEW layouts
(oracle and Mode B inputs), and the event-number analysis.

Model (structure = frozen warehouse M3; perception capability recalibrated per scene from HISTORY layouts):
  environment   W  semantic visibility window, E  task-relevant distractor exposure, D  mission distance (known)
  perception    c  confusion probability (scene history), r  detection probability, gamma  empirical dense-
                sampling recall ceiling (r, gamma only with independent ground truth / audit)
  recall(ds) = clip( sigmoid( b . [1, qB, log ds, z(log W), z(E)] + logit r_s - logit r_wh ) * gamma_s / gamma_wh, 0, 1)
  FAR(ds)    = 1 - exp(-exp( a . [1, qB, log ds, z(log W), log(E + 0.01), log(D / 10)] + log(c_s / c_wh) ))
  Variants: B4c (primary: r -> lower bound, gamma -> lower bound, c -> upper bound), B1 (c point only, low cost),
            B1c, B4 (point), B0 (frozen warehouse M3, control), B6 (empirical lookup of the history missions, control).
  QoS check per candidate ds: recall_lo >= R_min AND FAR_hi <= F_max; the full discrete feasible set is kept and may
  be empty. Bounds are empirical one-sided 90 % Beta quantiles, NOT statistically guaranteed confidence bounds.

    python exps/obs13_sqm.py freeze            # writes results/obs13seq_SQM_frozen.json (refuses to overwrite)
    python exps/obs13_sqm.py events            # event number: expected recall vs P(mission meets recall threshold)
    python exps/obs13_sqm.py validate          # new layouts seqoffice2 / seqroom2, oracle and Mode B inputs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import obs13_seq as S  # noqa: E402
import obs13_seq_calib as C  # noqa: E402
import obs13_seq_heldout as H  # noqa: E402
import obs13_seq_qos as Q  # noqa: E402
import obs13_modeb as MB  # noqa: E402

RES = S.RESULTS
FROZEN = RES / "obs13seq_SQM_frozen.json"
HISTORY = {"warehouse": ["seqmain"], "office": ["seqoffice"], "simple_room": ["seqroom"]}
NEW = {"seqoffice2": "office", "seqroom2": "simple_room"}
QOS = [(0.9, 0.1), (0.9, 0.2), (0.8, 0.2)]
VARIANTS = ["B0", "B1", "B1c", "B4", "B4c", "B6", "B6c"]


def _md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def history_missions(scene):
    out = []
    for ph in HISTORY[scene]:
        D = C.load_phase(ph)
        D["phase"] = ph
        out.append(D)
    return pd.concat(out)


def freeze():
    if FROZEN.exists():
        raise FileExistsError(f"{FROZEN} exists: the SQM is frozen")
    Cw, Sw = C.perception_counts("seqmain")
    ref = C.estimate(Cw, Sw)
    cal = {}
    for scene, phs in HISTORY.items():
        Cs, Ss = zip(*[C.perception_counts(p) for p in phs])
        est = C.estimate(pd.concat(Cs), pd.concat(Ss), ref)
        cal[scene] = {f"{v}|{q}": {k: float(x) for k, x in d.items()} for (v, q), d in est.items()}
    # Mode B secondary variant: additive W bias of the primary geometric estimator, estimated on warehouse only
    Wb = pd.read_csv(RES / "obs13seq_modeb_W_seqmain.csv")
    Wb = Wb[Wb.variant == "primary"].merge(pd.read_csv(RES / "obs13seq_trajmetrics_seqmain.csv")[["traj", "q", "W_mean"]],
                                          on=["traj", "q"])
    w_bias = float((Wb.W_mean_est - Wb.W_mean).mean())
    spec = dict(
        created="2026-12-07", status="frozen candidate Semantic QoS Model (before any new-layout VLM result)",
        m3=dict(file="results/obs13seq_M3_frozen.json", md5=_md5(RES / "obs13seq_M3_frozen.json"),
                note="structure and warehouse coefficients unchanged; see its function_form"),
        perception_definitions=dict(
            r="per-frame YES rate on eligible target frames of events detectable at the 0.1 m grid",
            c="per-frame YES rate on NO frames with a same-colour distractor of another class visible",
            gamma="event recall at ds = 0.1 m under the decision rule (empirical finite-sample ceiling, not a "
                  "theoretical bound)"),
        calibration_method=dict(
            shrinkage_pseudo_counts=dict(c=C.M_C, r=C.M_R, gamma=C.M_G), prior_centre="warehouse values",
            bound="one-sided %.0f %% Beta quantile" % (100 * (1 - C.ALPHA)),
            design_effect="c: frames per distractor-exposure episode; r: frames per detectable event; gamma: events",
            updates=dict(c="cloglog(FAR) += log(c_s / c_wh)", gamma="recall *= gamma_s / gamma_wh",
                         r="logit(recall) += logit(r_s) - logit(r_wh) (before the gamma scaling)"),
            lookup="B6: empirical recall / FAR of the history missions per VLM x rule x query x window x interference "
                   "x ds x mission type (window pooled if absent); B6c: Jeffreys one-sided 90 % bounds"),
        variants=dict(primary="B4c", low_cost="B1", controls=["B0", "B6"], also_reported=["B1c", "B4", "B6c"]),
        qos=dict(primary=QOS[0], sensitivity=QOS[1:], rule="recall_lo >= R_min and FAR_hi <= F_max for every "
                 "candidate ds; full discrete feasible set kept; empty set = infeasible"),
        decision_rules=list(Q.RULES), ds_candidates=list(S.INTERVALS),
        warehouse_reference={f"{v}|{q}": {k: float(x) for k, x in d.items()} for (v, q), d in ref.items()},
        scene_calibration_from_history=cal, history_phases=HISTORY,
        validation=dict(new_phases=list(NEW), note="seqoffice2 / seqroom2: new seeds and prefixes, never used; "
                        "calibration = all earlier layouts of the scene; test only"),
        mode_b=dict(module="exps/obs13_modeb.py", md5=_md5(Path(__file__).parent / "obs13_modeb.py"),
                    variants=MB.VARIANTS, primary="primary", K_pts=MB.K_PTS, vis_frac_min=MB.VF_MIN, p_min=MB.P_MIN,
                    merge_gap=MB.MERGE, secondary_W_bias_correction=dict(value=w_bias, estimated_on="warehouse seqmain "
                    "(primary variant) only", applied="W_est - value")),
        guarantee="Empirical conservative bounds; no strict statistical QoS guarantee is claimed.")
    json.dump(spec, open(FROZEN, "w"), indent=1)
    print("frozen", FROZEN, _md5(FROZEN), "W bias (warehouse)", round(w_bias, 3))


# ------------------------------------------------------------------------------------------------ prediction
def _est(spec, scene):
    return {tuple(k.split("|")): d for k, d in spec["scene_calibration_from_history"][scene].items()}


def _ref(spec):
    return {tuple(k.split("|")): d for k, d in spec["warehouse_reference"].items()}


def sqm_predict(spec, frozen_m3, variant, scene, D, hist=None):
    """D: mission rows of ONE vlm x rule with q, ds, W_mean, E, seg_len (+ window, interference, mission_type for B6)."""
    if variant in ("B6", "B6c"):
        v, rule = D.vlm.iloc[0], D.rule.iloc[0]
        h = hist[(hist.vlm == v) & (hist.rule == rule)]
        rec, far, _ = C.predict_b6(h, D, variant == "B6c")
        return rec, far
    model = {"B0": "B0", "B1": "B1", "B1c": "B1", "B4": "B4", "B4c": "B4"}[variant]
    return C.predict_param(D, frozen_m3, _ref(spec), _est(spec, scene), model, variant.endswith("c"))


def feasible_set(rec, far, ds, rmin, fmax):
    ok = (np.asarray(rec) >= rmin) & (np.asarray(far) <= fmax)
    return [float(x) for x, o in zip(ds, ok) if o]


# ------------------------------------------------------------------------------------------------ event number
def events_analysis():
    """Expected event recall vs the probability that a single mission meets the recall threshold. With n events,
    recall >= 0.9 needs all n detected when n <= 9. P(all detected) >= 1 - n (1 - recall) (union / Bonferroni bound,
    no independence assumed); the independence value recall^n is shown for reference only."""
    rows = []
    for ph in ("seqmain", "seqoffice", "seqroom"):
        D = pd.read_csv(RES / f"obs13seq_segments_{ph}.csv")
        D = D[D.n_events > 0].dropna(subset=["recall"])
        D["scene"] = H.SCENE[ph]
        D["union_lb"] = np.clip(1 - D.n_events * (1 - D.recall), 0, 1)
        D["indep"] = D.recall ** D.n_events
        D["meets09"] = D.mission_allrec                      # n <= 9 everywhere here
        for (sc, v, rule, n), g in D.groupby(["scene", "vlm", "rule", "n_events"]):
            for lo, hi, lab in ((0.0, 0.9, "<0.9"), (0.9, 0.97, "0.90-0.97"), (0.97, 0.999, "0.97-0.999"),
                                (0.999, 1.01, ">=0.999")):
                h = g[(g.recall >= lo) & (g.recall < hi)]
                if len(h):
                    rows.append(dict(scene=sc, vlm=v, rule=rule, n_events=n, recall_bin=lab, n_missions=len(h),
                                     exp_recall=h.recall.mean(), p_meets=h.meets09.mean(), union_lb=h.union_lb.mean(),
                                     indep=h.indep.mean(), union_lb_violated=(h.meets09 < h.union_lb - 1e-9).mean(),
                                     mission_success=h.mission.mean()))
    R = pd.DataFrame(rows)
    R.to_csv(RES / "obs13seq_sqm_eventnumber.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.groupby(["n_events", "recall_bin"])[["n_missions", "exp_recall", "p_meets", "union_lb", "indep",
                                                 "union_lb_violated", "mission_success"]]
          .agg({"n_missions": "sum", "exp_recall": "mean", "p_meets": "mean", "union_lb": "mean", "indep": "mean",
                "union_lb_violated": "max", "mission_success": "mean"}).round(3).to_string())
    return R


# ------------------------------------------------------------------------------------------------ validation
def validate(phases=tuple(NEW)):
    spec = json.load(open(FROZEN))
    print("SQM frozen", _md5(FROZEN))
    m3 = json.load(open(RES / "obs13seq_M3_frozen.json"))
    assert _md5(RES / "obs13seq_M3_frozen.json") == spec["m3"]["md5"]
    wb = spec["mode_b"]["secondary_W_bias_correction"]["value"]
    ev, pr = [], []
    for ph in phases:
        scene = NEW[ph]
        hist = history_missions(scene)
        D0 = C.load_phase(ph)
        inputs = {"oracle": D0}
        for mbv in ("primary", "exact", "noisy"):
            inputs[f"modeB_{mbv}"] = MB.attach_modeb(D0.copy(), ph, mbv)
        inputs["modeB_primary_whbias"] = inputs["modeB_primary"].assign(
            W_mean=lambda x: np.maximum(x.W_mean_est.fillna(0.5) - wb, 0.3))
        for inp, D in inputs.items():
            for (v, rule), g in D.groupby(["vlm", "rule"]):
                for var in VARIANTS:
                    rec, far = sqm_predict(spec, m3, var, scene, g, hist)
                    G = g.assign(rec_p=rec, far_p=far)
                    pr.append(G[["vlm", "rule", "traj", "layout", "q", "window", "interference", "ds", "mission_type",
                                 "seg_start", "recall", "mission_far", "mission", "W_mean", "E", "rec_p", "far_p"]]
                              .assign(phase=ph, scene=scene, inputs=inp, variant=var))
                    for (rmin, fmax) in QOS:
                        for mt, h in G.groupby("mission_type"):
                            e = Q.feas_eval(h, rmin, fmax)
                            e.update(phase=ph, scene=scene, inputs=inp, vlm=v, rule=rule, variant=var, qos=f"{rmin}/{fmax}",
                                     mission_type=mt)
                            ev.append(e)
        print(ph, "done")
    E = pd.DataFrame(ev)
    E.to_csv(RES / "obs13seq_sqm_validation_eval.csv", index=False)
    pd.concat(pr).to_csv(RES / "obs13seq_sqm_validation_pred.csv", index=False)
    met = ["recall_mae", "far_mae", "far_bias", "precision", "recall_cls", "false_feasible_rate", "qos_violation_rate",
           "op_violation_rate", "maxfeas_mae", "maxfeas_bias", "none_obs", "none_pred", "none_tp"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    P = E[E.qos == "0.9/0.1"]
    print(P.groupby(["scene", "mission_type", "inputs", "variant"])[met].mean().round(3).to_string())
    return E


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["freeze", "events", "validate"])
    a = ap.parse_args()
    {"freeze": freeze, "events": events_analysis, "validate": validate}[a.step]()
