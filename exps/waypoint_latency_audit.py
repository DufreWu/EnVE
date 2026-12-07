"""Latency-prediction audit for the waypoint study (exps/eval_waypoint_qos.py): how far EnVE's predictor
(methods.enve.Predictor, leave-one-workload-out, calibrated guard) is off per measured input, and whether the
error is a distribution shift or a missing model term.

Every one of the 36 inputs (W in {224, 336, 448, 672} x n_img in {1, 2, 4} x n_txt in {32, 128, 512}) is measured
on the Jetson at every GPU clock (data/vlm_matrix*.csv), so no configuration is unmeasured; "unseen" means the
input is left out of the predictor's fit (EnVE's evaluation mode). Groups:
    in-distribution (ID)    W in {336, 448}: the left-out input has measured neighbours at a lower and a higher
                            resolution with the same frames and prompt (interpolation)
    out-of-distribution (OOD) W in {224, 672}: an end of the resolution range (extrapolation per frame count)
    multi-frame low-res     224 / 336 px with n_img >= 2 (N_vis equals a single higher-resolution frame,
                            e.g. 224 x4 = 448 x1 = 192 visual tokens, but each frame adds a fixed encoder cost)
Predictors compared (all leave-one-out, latency quantile q as in the waypoint study):
    base       c0 + c1 N_vis + c2 N_txt + c3 N_vis^2              (methods.enve.Predictor, EnVE as published)
    +img       base + c4 n_img                                    (per-frame encoder cost; audit only)
    base-cons  base with the guard at the largest leave-one-out under-prediction per clock (q = 1)

  python exps/waypoint_latency_audit.py   -> results/waypoint_latency_audit.csv (+ printed summary)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exps.eval_tasks import MODELS  # noqa: E402
from methods.enve import Predictor, Profile, _fit  # noqa: E402
from utils.paths import RESULTS  # noqa: E402
from utils.vlm_data import MEASURED, Safety, load  # noqa: E402

VLMS = ("qwen25vl3b", "qwen3vl4b")
NACT = (8, 16, 32)


def n_img_of(inp):
    return int(inp.split(" x")[1].split(" ")[0])


def X_img(n_vis, n_txt, n_img):
    v, t = np.asarray(n_vis, float) / 1000, np.asarray(n_txt, float) / 1000
    return np.column_stack([np.ones_like(v), v, t, v ** 2, np.asarray(n_img, float)])


def groups(prof):
    ins = prof.inputs.copy()
    ins["n_img"] = [n_img_of(k) for k in ins.index]
    ins["W"] = [int(k.split("x")[0]) for k in ins.index]
    out = {}
    for k, r in ins.iterrows():
        out[k] = dict(n_img=int(r.n_img), W=int(r.W), n_vis=int(r.n_vis), n_txt=int(r.n_txt),
                      dist="OOD" if r.W in (224, 672) else "ID", mf_lowres=bool(r.W <= 336 and r.n_img >= 2))
    return out


def audit(vlm, cpu=576, q=1.0):
    raw, agg, _ = load(MODELS[vlm][1], Safety(q=q))
    prof = Profile(agg, cpu, MEASURED)
    G = groups(prof)
    keys = list(prof.inputs.index)
    rows = []
    for k in keys:
        P = Predictor(prof, exclude=(k,))
        # guard at q = 1 of the leave-one-out under-prediction (fit without k, then LOO inside the rest)
        Pc = Predictor(prof, exclude=(k,), q=1.0)
        others = [o for o in keys if o != k]
        Xo = X_img(prof.inputs.loc[others].n_vis, prof.inputs.loc[others].n_txt, [n_img_of(o) for o in others])
        xk = X_img([prof.inputs.loc[k].n_vis], [prof.inputs.loc[k].n_txt], [n_img_of(k)])[0]
        nv, nt = int(prof.inputs.loc[k].n_vis), int(prof.inputs.loc[k].n_txt)
        for f in prof.gpus:
            for n in NACT:
                Lm = prof.L(f, k, n)
                Lb_raw = P(f, nv, nt, n, guard=False)[0]
                Lb = P(f, nv, nt, n)[0]
                Lc = Pc(f, nv, nt, n)[0]
                yL = np.array([prof.L(f, o, n) for o in others])
                Li = float(xk @ _fit(Xo, yL))
                rows.append(dict(vlm=MODELS[vlm][0], inp=k, gpu=f, n_act=n, **G[k], L_meas=Lm,
                                 L_base_raw=Lb_raw, L_base=Lb, L_base_cons=Lc, L_img_raw=Li,
                                 guard=P.guard[f], guard_cons=Pc.guard[f]))
    D = pd.DataFrame(rows)
    for m in ("base_raw", "base", "base_cons", "img_raw"):
        D[f"err_{m}"] = D[f"L_{m}"] / D.L_meas - 1            # > 0: over-prediction (safe), < 0: under (late)
        D[f"under_{m}"] = D[f"err_{m}"] < -1e-9
    return D


def main():
    D = pd.concat([audit(v) for v in VLMS], ignore_index=True)
    RESULTS.mkdir(exist_ok=True)
    D.to_csv(RESULTS / "waypoint_latency_audit.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    D["group"] = D.dist + np.where(D.mf_lowres, " / multi-frame low-res", "")
    agg = {f"{s}_{m}": (f"{s}_{m}", fn) for m in ("base_raw", "base", "base_cons", "img_raw")
           for s, fn in (("err", "median"), ("under", "mean"))}
    print(D.groupby(["vlm", "group"]).agg(n=("inp", "nunique"), **agg).round(3).to_string())
    print()
    w = D[D.under_base].groupby(["vlm", "inp"]).agg(n=("gpu", "size"), worst=("err_base", "min")).sort_values("worst")
    print(w.head(15).round(3).to_string())


if __name__ == "__main__":
    main()
