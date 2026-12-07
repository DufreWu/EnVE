r"""Obs. 1.3 independent-scene validation (Office = seqoffice, Simple Room = seqroom) of the frozen M3 QoS model.

Oracle validation (mode A): M3 inputs W (rendered visibility window) and E (distractor exposure) from simulator GT.
Nothing here refits M3, changes thresholds or decision rules: parameters are read from results/obs13seq_M3_frozen.json.

    python exps/obs13_seq_heldout.py --phases seqoffice seqroom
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
import obs13_seq_qos as Q  # noqa: E402

RES = S.RESULTS
FROZEN = RES / "obs13seq_M3_frozen.json"
SCENE = {"seqmain": "warehouse", "seqoffice": "office", "seqroom": "simple_room",
         "seqoffice2": "office", "seqroom2": "simple_room"}   # *2: new validation layouts (never in calibration history)
rng = np.random.default_rng(0)


def _signflip(d, n=20000):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    if np.all(d == 0):
        return 1.0
    sg = rng.choice([-1, 1], (n, len(d)))
    return float((np.abs((sg * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def load_missions(phase):
    D = pd.read_csv(RES / f"obs13seq_segments_{phase}.csv")
    D = Q.attach_inputs(D, phase)
    D["scene"] = SCENE[phase]
    if phase != "seqmain":
        T = pd.read_csv(S.OUT / f"trajectories_{phase}.csv")[["traj", "exploratory"]]
        D = D.merge(T, on="traj")
    else:
        D["exploratory"] = 0
    # unified 6 m missions: warehouse / office 6 m sub-trajectories, room full 6 m trajectory
    D["unified6"] = np.isclose(D.seg_len, 6.0).astype(int)
    return D


def predict(D, frozen):
    out = []
    for (v, rule), g in D.groupby(["vlm", "rule"]):
        par = frozen["models"][f"{v}|{rule}"]
        rec, far, fa = Q.m3_predict(par, g)
        out.append(g.assign(rec_p=rec, far_p=far, fa_p=fa))
    return pd.concat(out)


def empirical_table(D):
    """Event recall, frame FPR, FA count, FA / 10 m, mission FAR, mission success per scene x VLM x rule x condition x ds
    (means over trajectories; layout-bootstrap CI for mission FAR / success)."""
    keys = ["scene", "vlm", "rule", "mission_type", "window", "interference", "exploratory", "ds"]
    rows = []
    for key, g in D.groupby(keys):
        lm = g.groupby("layout")[["recall", "frame_fpr", "fa_per_mission", "fa_per_10m", "mission_far", "mission"]].mean()
        rec = dict(zip(keys, key), n_layouts=len(lm), n_missions=len(g), mission_len=g.seg_len.iloc[0])
        for m in lm.columns:
            x = lm[m].dropna().to_numpy()
            rec[m] = x.mean() if len(x) else np.nan
            if m in ("mission_far", "mission", "recall") and len(x) > 1:
                b = rng.choice(x, (2000, len(x))).mean(1)
                rec[f"{m}_lo"], rec[f"{m}_hi"] = np.percentile(b, 2.5), np.percentile(b, 97.5)
        rows.append(rec)
    return pd.DataFrame(rows)


def effects(D):
    """Pre-registered direction checks per scene (main conditions only): window long-short (max feasible ds, recall
    at ds 2 / 3; independent layouts) and interference I1-I0 (mission FAR, FA / 10 m; paired by layout)."""
    rows = []
    F = D[(D.mission_type == "full") & (D.exploratory == 0)]
    for (sc, v, rule), g in F.groupby(["scene", "vlm", "rule"]):
        # trajectory-level max feasible ds (primary task QoS)
        mf = []
        for (traj, q), h in g.groupby(["traj", "q"]):
            ok = h[(h.recall >= 0.9) & (h.mission_far <= 0.1)].ds
            mf.append(dict(traj=traj, q=q, layout=h.layout.iloc[0], window=h.window.iloc[0],
                           interference=h.interference.iloc[0], maxfeas=ok.max() if len(ok) else 0.0,
                           rec2=h[np.isclose(h.ds, 2.0)].recall.mean(), rec3=h[np.isclose(h.ds, 3.0)].recall.mean()))
        M = pd.DataFrame(mf)
        if M.window.nunique() > 1:
            Lm = M.groupby(["layout", "window"])[["maxfeas", "rec2", "rec3"]].mean().reset_index()
            for m in ("maxfeas", "rec2", "rec3"):
                a, b = Lm[Lm.window == "long"][m], Lm[Lm.window == "short"][m]
                rows.append(dict(scene=sc, vlm=v, rule=rule, test=f"window long-short {m}", estimate=a.mean() - b.mean(),
                                 n_units=len(Lm), p=np.nan, note="independent layouts; descriptive (3 vs 3)"))
        for m, col in (("mission FAR @0.1", 0.1), ("mission FAR @0.5", 0.5), ("mission FAR @1.5", 1.5)):
            h = g[np.isclose(g.ds, col)].groupby(["layout", "interference"]).mission_far.mean().unstack()
            d = (h[1] - h[0]).to_numpy()
            rows.append(dict(scene=sc, vlm=v, rule=rule, test=f"interference I1-I0 {m}", estimate=np.nanmean(d),
                             n_units=len(d), p=_signflip(d), note="paired by layout, sign-flip"))
        h = g.groupby(["layout", "interference"]).fa_per_10m.mean().unstack()
        d = (h[1] - h[0]).to_numpy()
        rows.append(dict(scene=sc, vlm=v, rule=rule, test="interference I1-I0 FA/10m (all ds)", estimate=np.nanmean(d),
                         n_units=len(d), p=_signflip(d), note="paired by layout, sign-flip"))
    return pd.DataFrame(rows)


def fp_source(phase):
    """Are false positives (R1, every grid frame) confined to frames with a same-colour distractor visible?"""
    X = S.frame_table(phase)
    X = X[X.label == "NO"]
    return X.groupby(["vlm", "q", "dvis"]).yes.agg(["sum", "count", "mean"]).reset_index().assign(scene=SCENE[phase])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", nargs="+", default=["seqoffice", "seqroom"])
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    frozen = json.load(open(FROZEN))
    md5 = hashlib.md5(open(FROZEN, "rb").read()).hexdigest()
    print("frozen M3:", FROZEN.name, md5)
    ref = frozen["warehouse_reference_cal_to_val"]
    allD, ev, tr, fs = [], [], [], []
    for ph in a.phases:
        D = load_missions(ph)
        D["mission_type"] = np.where(D.full == 1, "full", np.where(D.unified6 == 1, "6m", "other"))
        if ph == "seqroom":                              # room full mission is itself the unified 6 m mission
            D6 = D[D.full == 1].assign(mission_type="6m")
            D = pd.concat([D, D6])
        D = predict(D[D.mission_type.isin(["full", "6m"])], frozen)
        allD.append(D)
        fs.append(fp_source(ph))
        for (v, rule, mt, expl), g in D.groupby(["vlm", "rule", "mission_type", "exploratory"]):
            e = Q.feas_eval(g)
            r = ref[f"{v}|{rule}|{'full' if mt == 'full' else '6m'}"]
            e.update(scene=SCENE[ph], vlm=v, rule=rule, mission_type=mt, exploratory=expl,
                     ref_recall_mae=r["recall_mae"], ref_far_mae=r["far_mae"],
                     ratio_recall=e["recall_mae"] / r["recall_mae"], ratio_far=e["far_mae"] / r["far_mae"])
            e["transfer_pass"] = int(e["ratio_recall"] <= 1.5 and e["ratio_far"] <= 1.5)
            ev.append(e)
            for (traj, q), h in g.dropna(subset=["recall"]).groupby(["traj", "q"]):
                ob = h.ds[(h.recall >= 0.9) & (h.mission_far <= 0.1)]
                pr = h.ds[(h.rec_p >= 0.9) & (h.far_p <= 0.1)]
                tr.append(dict(scene=SCENE[ph], vlm=v, rule=rule, mission_type=mt, traj=traj, q=q,
                               window=h.window.iloc[0], interference=h.interference.iloc[0], exploratory=expl,
                               feasible_obs=",".join(f"{x:g}" for x in ob), feasible_pred=",".join(f"{x:g}" for x in pr),
                               none_obs=int(ob.empty), none_pred=int(pr.empty)))
    D = pd.concat(allD)
    D.to_csv(RES / "obs13seq_heldout_missions_pred.csv", index=False)
    E = pd.DataFrame(ev)
    E.to_csv(RES / "obs13seq_heldout_M3_eval.csv", index=False)
    pd.DataFrame(tr).to_csv(RES / "obs13seq_heldout_feasible_sets.csv", index=False)
    Emp = empirical_table(D)
    Emp.to_csv(RES / "obs13seq_heldout_qos_table.csv", index=False)
    Ef = effects(D)
    Ef.to_csv(RES / "obs13seq_heldout_effects.csv", index=False)
    Fs = pd.concat(fs)
    Fs.to_csv(RES / "obs13seq_heldout_fp_source.csv", index=False)
    cols = ["scene", "vlm", "rule", "mission_type", "exploratory", "recall_mae", "ref_recall_mae", "ratio_recall",
            "far_mae", "ref_far_mae", "ratio_far", "transfer_pass", "precision", "recall_cls", "false_feasible_rate",
            "qos_violation_rate", "op_violation_rate", "maxfeas_mae", "maxfeas_bias", "none_obs", "none_pred",
            "none_tp", "n_missions"]
    print(E[cols].round(3).to_string(index=False))
    print(Ef.round(3).to_string(index=False))
    print(Fs.to_string(index=False))


if __name__ == "__main__":
    main()
