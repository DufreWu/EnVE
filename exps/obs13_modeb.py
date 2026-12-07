r"""Minimal Mode B: deployment-oriented estimates of the environment inputs W and E of the Semantic QoS Model.

Inputs a deployed robot could have BEFORE a mission (never the current mission's images, GT or predictions):
  * known map: the static wall / gap / fin structure (from the design's wall rows; clutter is NOT in the map)
  * planned route: straight path at lat 0 from s = 0 to s = L, camera as rendered (FX 640 px, crop 960 px ->
    horizontal half-FOV atan(480/640) = 36.87 deg, input scale 448/960)
  * candidate target regions: each target's position known only approximately (map candidate region): the true
    position + Gaussian error (sigma_s along the route, sigma_lat across), drawn once per layout and object
  * historical semantic prior: positions of same-colour confusable objects (the query's distractors) with Gaussian
    position error sigma_d; each prior object is missing with probability p_miss. No prior objects when the mission's
    environment contains none (I0).
Estimators (2D ray casting, no learning):
  W_est: per candidate target, route positions (0.1 m) where >= 1 of K points across the target footprint is inside
         the horizontal FOV, the unoccluded fraction of the in-FOV points is >= 0.3 and the projected size
         p = 298.7 * sqrt(w_vis * h) / d >= 4 px (the GT eligibility thresholds); runs merged across gaps <= 0.3 m;
         W = run length + step; W_mean_est = mean over the query's targets (targets never visible are dropped, as in
         the GT event definition).
  E_est: fraction of route positions inside the mission segment where >= 1 prior distractor of the query has >= 1
         visible point (in FOV, unoccluded) and p >= 4 px (GT exposure: vis_px > 0 and p >= 4).
All parameters are fixed here before the new-layout VLM results exist (frozen in results/obs13seq_SQM_frozen.json).

    python exps/obs13_modeb.py --phases seqmain seqoffice seqroom seqoffice2 seqroom2
"""
from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import obs13_seq as S  # noqa: E402

RES = S.RESULTS
HFOV = np.arctan(480 / 640)
PSCALE = 640 * 448 / 960            # px per (m / m) in the VLM input
K_PTS, VF_MIN, P_MIN, MERGE = 9, 0.3, 4.0, 0.3
VARIANTS = {                        # sigma_s, sigma_lat (targets), sigma_d (distractor prior), p_miss
    "primary": dict(sig_s=0.5, sig_lat=0.2, sig_d=0.5, p_miss=0.0),
    "exact": dict(sig_s=0.0, sig_lat=0.0, sig_d=0.0, p_miss=0.0),
    "noisy": dict(sig_s=1.0, sig_lat=0.3, sig_d=1.0, p_miss=0.25),
}
HEIGHT = {"box": 1.0, "chair": 1.0, "cone": 1.0, "barrel": 1.0}   # h = size_m x factor (size_m = max dim / height)


def wall_segs(O):
    segs = []
    for r in O[O.role == "wall"].itertuples():
        if int(r.yaw_rel) % 180 == 0:
            segs.append((r.s - r.size_m / 2, r.lat, r.s + r.size_m / 2, r.lat))
        else:
            segs.append((r.s, r.lat - r.size_m / 2, r.s, r.lat + r.size_m / 2))
    return np.array(segs, float).reshape(-1, 4)


def _blocked(cx, P, segs):
    """Rays from camera (cx, 0) to points P (K, 2): blocked by any segment? -> (K,) bool."""
    if len(segs) == 0:
        return np.zeros(len(P), bool)
    ax, ay = cx, 0.0
    bx, by = P[:, 0][:, None], P[:, 1][:, None]
    x1, y1, x2, y2 = (segs[:, i][None, :] for i in range(4))
    d1x, d1y = bx - ax, by - ay
    d2x, d2y = x2 - x1, y2 - y1
    den = d1x * d2y - d1y * d2x
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((x1 - ax) * d2y - (y1 - ay) * d2x) / den
        u = ((x1 - ax) * d1y - (y1 - ay) * d1x) / den
    hit = (np.abs(den) > 1e-12) & (t > 1e-6) & (t < 1 - 1e-6) & (u >= 0) & (u <= 1)
    return hit.any(1)


def _view(cx, obj, segs):
    """Visibility of an object (s, lat, radius, h) from camera at (cx, 0): (any_visible_point, vis_frac, p)."""
    s, lat, rad, h = obj
    dx, dy = s - cx, lat
    d = np.hypot(dx, dy)
    if dx <= 0.05:
        return False, 0.0, 0.0
    nx, ny = -dy / d, dx / d                       # perpendicular to the line of sight
    off = np.linspace(-rad, rad, K_PTS)
    P = np.stack([s + off * nx, lat + off * ny], 1)
    ang = np.arctan2(P[:, 1], P[:, 0] - cx)
    infov = (P[:, 0] > cx) & (np.abs(ang) <= HFOV)
    if not infov.any():
        return False, 0.0, 0.0
    vis = infov & ~_blocked(cx, P, segs)
    vf = vis.sum() / infov.sum()
    w_vis = 2 * rad * vis.sum() / K_PTS
    p = PSCALE * np.sqrt(max(w_vis, 0) * h) / d
    return bool(vis.any()), float(vf), float(p)


def _rng(*key):
    return np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode()))


def estimate_phase(phase, variant="primary", step=0.1):
    V = VARIANTS[variant]
    T = pd.read_csv(S.OUT / f"trajectories_{phase}.csv")
    O = pd.read_csv(S.OUT / f"objects_{phase}.csv")
    W_rows, E_rows = [], []
    for t in T.itertuples():
        Ot = O[O.traj == t.traj]
        segs = wall_segs(Ot)
        L = float(t.length)
        xs = np.round(np.arange(0, L + 1e-6, step), 3)
        for q in ("A", "B"):
            # candidate target regions (same draw for the paired I0 / I1 trajectories of a layout)
            Ws = []
            for r in Ot[Ot.role == q].itertuples():
                g = _rng(variant, t.layout, r.oid, "t")
                obj = (r.s + g.normal(0, V["sig_s"]), r.lat + g.normal(0, V["sig_lat"]),
                       S.FOOT.get(r.cls, 0.5) * r.size_m, r.size_m * HEIGHT.get(r.cls, 1.0))
                el = []
                for cx in xs:
                    anyv, vf, p = _view(cx, obj, segs)
                    el.append(anyv and vf >= VF_MIN and p >= P_MIN)
                ss = xs[np.array(el, bool)]
                if len(ss) == 0:
                    continue
                cuts = np.where(np.diff(ss) > MERGE + 1e-6)[0]
                starts, ends = np.r_[ss[0], ss[cuts + 1]], np.r_[ss[cuts], ss[-1]]
                Ws += [b - a + step for a, b in zip(starts, ends)]
            W_rows.append(dict(traj=t.traj, layout=t.layout, q=q, W_mean_est=np.mean(Ws) if Ws else np.nan,
                               n_win_est=len(Ws)))
            # historical semantic prior of confusable objects
            prior = []
            for r in Ot[Ot.role == f"d{q}"].itertuples():
                g = _rng(variant, t.layout, r.oid, "d")
                if g.uniform() < V["p_miss"]:
                    continue
                prior.append((r.s + g.normal(0, V["sig_d"]), r.lat + g.normal(0, V["sig_d"]),
                              S.FOOT.get(r.cls, 0.5) * r.size_m, r.size_m * HEIGHT.get(r.cls, 1.0)))
            ex = np.zeros(len(xs), bool)
            for i, cx in enumerate(xs):
                for obj in prior:
                    anyv, vf, p = _view(cx, obj, segs)
                    if anyv and p >= P_MIN:
                        ex[i] = True
                        break
            E_rows.append(pd.DataFrame(dict(traj=t.traj, q=q, s=xs, exp_est=ex.astype(int))))
    Wd = pd.DataFrame(W_rows).assign(phase=phase, variant=variant)
    Ed = pd.concat(E_rows).assign(phase=phase, variant=variant)
    return Wd, Ed


def attach_modeb(D, phase, variant="primary"):
    """Replace the oracle W_mean / E of mission rows D (segments) by the Mode B estimates."""
    Wd = pd.read_csv(RES / f"obs13seq_modeb_W_{phase}.csv")
    Wd = Wd[Wd.variant == variant][["traj", "q", "W_mean_est"]]
    Ed = pd.read_csv(RES / f"obs13seq_modeb_E_{phase}.csv")
    Ed = Ed[Ed.variant == variant]
    D = D.merge(Wd, on=["traj", "q"], how="left")
    e = []
    for (traj, q, a, sl), g in D.groupby(["traj", "q", "seg_start", "seg_len"]):
        h = Ed[(Ed.traj == traj) & (Ed.q == q)]
        b = a + sl + (0.01 if g.full.iloc[0] else 0.0)
        hh = h[(h.s >= a - 1e-6) & (h.s < b - 1e-6)]
        e.append(dict(traj=traj, q=q, seg_start=a, seg_len=sl, E_est=hh.exp_est.mean() if len(hh) else 0.0))
    D = D.merge(pd.DataFrame(e), on=["traj", "q", "seg_start", "seg_len"], how="left")
    D["W_mean_oracle"], D["E_oracle"] = D.W_mean, D.E
    # a query whose targets are all predicted invisible gets the smallest window seen in the reference data
    D["W_mean"] = D.W_mean_est.fillna(0.5)
    D["E"] = D.E_est
    return D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", nargs="+", default=["seqmain", "seqoffice", "seqroom"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    a = ap.parse_args()
    for ph in a.phases:
        Ws, Es = [], []
        for v in a.variants:
            Wd, Ed = estimate_phase(ph, v)
            Ws.append(Wd)
            Es.append(Ed)
        W = pd.concat(Ws)
        E = pd.concat(Es)
        W.to_csv(RES / f"obs13seq_modeb_W_{ph}.csv", index=False)
        E.to_csv(RES / f"obs13seq_modeb_E_{ph}.csv", index=False)
        # accuracy vs the rendered (oracle) inputs: W per (traj, q); E per full trajectory
        M = pd.read_csv(RES / f"obs13seq_trajmetrics_{ph}.csv")[["traj", "q", "W_mean", "dis_exposure"]]
        Ef = E.groupby(["variant", "traj", "q"]).exp_est.mean().rename("E_est").reset_index()
        C = W.merge(M, on=["traj", "q"]).merge(Ef, on=["variant", "traj", "q"])
        rows = []
        for v, g in C.groupby("variant"):
            rows.append(dict(phase=ph, variant=v, W_mae=(g.W_mean_est - g.W_mean).abs().mean(),
                             W_bias=(g.W_mean_est - g.W_mean).mean(),
                             W_mape=((g.W_mean_est - g.W_mean).abs() / g.W_mean).mean(),
                             W_nan=g.W_mean_est.isna().mean(),
                             E_mae=(g.E_est - g.dis_exposure).abs().mean(), E_bias=(g.E_est - g.dis_exposure).mean(),
                             E_corr=np.corrcoef(g.E_est, g.dis_exposure)[0, 1] if g.E_est.std() > 0 else np.nan,
                             n=len(g)))
        R = pd.DataFrame(rows)
        print(R.round(3).to_string(index=False))
        R.to_csv(RES / f"obs13seq_modeb_accuracy_{ph}.csv", index=False)


if __name__ == "__main__":
    main()
