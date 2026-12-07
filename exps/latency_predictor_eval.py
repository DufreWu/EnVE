"""Latency / energy predictor comparison on held-out workloads (existing measured matrix, no new measurements).

Predictors (methods.enve.Predictor), each fitted per (GPU clock, output-token count) on the profile's latency
quantile (q = 1.0: the largest of the measured repetitions, the value the waypoint policies plan with):
    token        c0 + c1 N_vis + c2 N_txt + c3 N_vis^2, guard q = 0.95       (EnVE as published)
    token-cons   token, guard q = 1 (largest leave-one-out under-prediction)  (EnVE-cons of the QoS study)
    frame        token + c4 n_img, guard q = 0.95
    frame-cons   frame, guard q = 1                                           (final default)
Held-out schemes (the evaluated workload is never in the fit, nor in the guard calibration):
    LOO   leave one input out (36 inputs: W x n_img x n_txt)
    LGO   leave one (W, n_img) group out (its 3 prompt lengths; 12 groups): an unseen resolution / frame count
Metrics per VLM / predictor / scheme over all (input, GPU clock, n_act in {8, 16, 32}): MAE / RMSE [s] and the
relative error of the guarded latency vs the planning quantile, its maximum under-estimation, the 95th / 99th
percentile of the absolute relative error, the share of under-predicted cells, and the share of individual
measured repetitions longer than the prediction (per-request tail); energy MAE [J]. The guard is an empirical
margin from leave-one-out residuals, not a formal deadline guarantee.

  python exps/latency_predictor_eval.py -> results/latency_predictor_eval.csv, latency_predictor_cells.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exps.eval_tasks import MODELS  # noqa: E402
from methods.enve import Predictor, Profile, n_img_of  # noqa: E402
from utils.paths import RESULTS  # noqa: E402
from utils.vlm_data import MEASURED, Safety, at_tokens, load  # noqa: E402

VLMS = ("qwen25vl3b", "qwen3vl4b")
NACT = (8, 16, 32)
VARIANTS = {"token": (False, 0.95), "token-cons": (False, 1.0), "frame": (True, 0.95), "frame-cons": (True, 1.0)}


def cells(vlm, cpu=576):
    raw, agg, _ = load(MODELS[vlm][1], Safety(q=1.0))
    prof = Profile(agg, cpu, MEASURED)
    keys = list(prof.inputs.index)
    groups = {}
    for k in keys:
        groups.setdefault((k.split(" ")[0], n_img_of(k)), []).append(k)
    reps = {kk: d for kk, d in raw[raw.cpu == cpu].groupby(["gpu", "inp"])}
    rows = []
    for scheme, held in (("LOO", [[k] for k in keys]), ("LGO", list(groups.values()))):
        for out in held:
            for vname, (frames, q) in VARIANTS.items():
                P = Predictor(prof, exclude=tuple(out), q=q, frames=frames)
                for k in out:
                    nv, nt, ni = int(prof.inputs.loc[k].n_vis), int(prof.inputs.loc[k].n_txt), n_img_of(k)
                    for f in prof.gpus:
                        r = reps[(f, k)]
                        for n in NACT:
                            Lg, Ep = P(f, nv, nt, n, n_img=ni)
                            L0 = P(f, nv, nt, n, guard=False, n_img=ni)[0]
                            Lrep = np.array([float(at_tokens(n, list(x), MEASURED)) / 1000
                                             for x in r[[f"tta_{m}" for m in MEASURED]].values])
                            rows.append(dict(vlm=MODELS[vlm][0], scheme=scheme, predictor=vname, inp=k, W=int(k.split("x")[0]),
                                             n_img=ni, gpu=f, n_act=n, L_meas=prof.L(f, k, n), L_pred=Lg, L_point=L0,
                                             E_meas=prof.E(f, k, n), E_pred=Ep, guard=P.guard[f],
                                             rep_over=float((Lrep > Lg + 1e-12).mean())))
    return pd.DataFrame(rows)


def metrics(C):
    C = C.assign(err=C.L_pred - C.L_meas, rel=C.L_pred / C.L_meas - 1, err0=C.L_point - C.L_meas,
                 rel0=C.L_point / C.L_meas - 1)
    out = []
    for kv, g in C.groupby(["vlm", "scheme", "predictor"]):
        mf = g[(g.n_img > 1) & (g.W <= 336)]
        out.append(dict(zip(["vlm", "scheme", "predictor"], kv), n=len(g),
                        MAE_point_s=g.err0.abs().mean(), RMSE_point_s=np.sqrt((g.err0 ** 2).mean()),
                        MAPE_point=g.rel0.abs().mean(), p95_abs_rel_point=g.rel0.abs().quantile(.95),
                        p99_abs_rel_point=g.rel0.abs().quantile(.99),
                        MAE_guarded_s=g.err.abs().mean(), RMSE_guarded_s=np.sqrt((g.err ** 2).mean()),
                        mean_over_rel=g.rel.mean(), max_under_rel=min(0.0, g.rel.min()),
                        under_rate=(g.rel < -1e-9).mean(), rep_over_rate=g.rep_over.mean(),
                        under_rate_multiframe_lowres=(mf.rel < -1e-9).mean(),
                        max_under_multiframe_lowres=min(0.0, mf.rel.min()),
                        MAE_energy_J=(g.E_pred - g.E_meas).abs().mean(),
                        MAPE_energy=(g.E_pred / g.E_meas - 1).abs().mean()))
    return pd.DataFrame(out)


def main():
    C = pd.concat([cells(v) for v in VLMS], ignore_index=True)
    C.to_csv(RESULTS / "latency_predictor_cells.csv", index=False)
    M = metrics(C)
    M.to_csv(RESULTS / "latency_predictor_eval.csv", index=False)
    pd.set_option("display.width", 260)
    print(M.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
