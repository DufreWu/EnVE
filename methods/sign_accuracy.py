"""PROVISIONAL, SYNTHETIC-DATA-BASED semantic success model for reading a junction sign (waypoint QoS study,
exps/eval_waypoint_qos.py). Not a validated real-world navigation accuracy model.

Source: the synthetic probes measured on the Jetson (exps/probes.py -> data/vlm_accuracy_<vlm>.csv, 12 probes per
(family, size, k, width) cell). Two proxy families, each mapped to the text cap height p [px] in the image the
VLM sees:
    insp  (primary)  read k two-digit displays, answer yes / no (chance 1/2). Text proxy: p = digit glyph height =
                     0.755 * font size * W / 1344 (DejaVu Sans Mono Bold, measured with PIL).
    vln              find the sign with a given colour + shape among k distractors, answer its position (chance
                     1/3). Symbol proxy (no text): p = symbol height = 0.70 * sign height * W / 1344; telling a
                     colour / shape apart is easier than reading a code, so vln is the optimistic proxy.
The Phase 5B MeasureBench / Isaac Sim meter-reading fits are NOT used (a different task: exact numeric reading).
Model per (family, k): cells pooled per p (accuracy assumed to depend on the pixel height, not on W itself),
monotone non-decreasing fit in p (pool-adjacent-violators, equal neighbours pooled), interpolated in ln p, flat
outside the measured range (no extrapolation in p). Chance-corrected recognition probability
    r = clip((a - c) / (1 - c), 0, 1)
is the per-decision semantic success probability (a correct guess does not count: conservative).
    nominal       a = pooled block mean
    conservative  a = one-sided 95 % Wilson lower bound of each pooled block (then made monotone again)
k (labels): the nearest measured k (ties: the larger); more labels than measured -> the largest measured k and
extrapolated() is True (likely optimistic). Multi-frame inputs: no accuracy change (no supporting data).

SignModel(vlm, family, variant).r(p, labels), .p_req(q, labels) -> smallest p with r >= q (inf if never).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from utils.paths import DATA

BASE_W = 1344
GLYPH = {"insp": 0.755, "vln": 0.70}       # target pixel height / probe scale
CHANCE = {"insp": 1 / 2, "vln": 1 / 3}
Z95 = 1.6449


def _pava_blocks(x, n):
    """Monotone non-decreasing pooling of successes x / trials n; equal neighbours are pooled too.
    Returns per input point (block successes, block trials)."""
    B = [[float(a), float(b), 1] for a, b in zip(x, n)]
    i = 0
    while i < len(B) - 1:
        if B[i][0] / B[i][1] >= B[i + 1][0] / B[i + 1][1] - 1e-12:
            B[i] = [B[i][0] + B[i + 1][0], B[i][1] + B[i + 1][1], B[i][2] + B[i + 1][2]]
            del B[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    xs = np.concatenate([[b[0]] * b[2] for b in B])
    ns = np.concatenate([[b[1]] * b[2] for b in B])
    return xs, ns


def _pava(y, w):
    B = [[float(v), float(u), 1] for v, u in zip(y, w)]
    i = 0
    while i < len(B) - 1:
        if B[i][0] > B[i + 1][0] + 1e-12:
            a, b = B[i], B[i + 1]
            B[i] = [(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]]
            del B[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[v] * k for v, _, k in B])


def wilson_lo(x, n, z=Z95):
    p = x / n
    c = p + z * z / (2 * n)
    s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - s) / (1 + z * z / n)


class SignModel:
    def __init__(self, vlm, family="insp", variant="nominal"):
        self.vlm, self.family, self.variant = vlm, family, variant
        d = pd.read_csv(DATA / f"vlm_accuracy_{vlm}.csv")
        d = d[d.family == family].assign(p=lambda t: GLYPH[family] * t.scale * t.res_w / BASE_W)
        c = CHANCE[family]
        self.curves, self.table = {}, []
        for k, g in d.groupby("k"):
            t = g.groupby("p").correct.agg(["sum", "size"]).sort_index()
            xs, ns = _pava_blocks(t["sum"].values, t["size"].values)
            a = xs / ns if variant == "nominal" else _pava(wilson_lo(xs, ns), ns)
            r = np.clip((a - c) / (1 - c), 0, 1)
            self.curves[int(k)] = (np.log(t.index.values), r)
            for p, raw, n, aa, rr in zip(t.index, t["sum"] / t["size"], t["size"], a, r):
                self.table.append(dict(vlm=vlm, family=family, variant=variant, k=int(k), p=float(p),
                                       acc_raw=float(raw), n=int(n), acc_fit=float(aa), r=float(rr)))
        self.ks = sorted(self.curves)

    def k_of(self, labels):
        return min(self.ks, key=lambda x: (abs(x - labels), -x))

    def extrapolated(self, labels):
        return labels > max(self.ks)

    def r(self, p, labels):
        x, y = self.curves[self.k_of(labels)]
        return float(np.interp(np.log(max(p, 1e-6)), x, y))

    def r_max(self, labels):
        return float(self.curves[self.k_of(labels)][1].max())

    def p_req(self, q, labels):
        x, y = self.curves[self.k_of(labels)]
        if y.max() < q - 1e-9:
            return np.inf
        if y[0] >= q:
            return float(np.exp(x[0]))
        i = int(np.argmax(y >= q - 1e-9))
        f = (q - y[i - 1]) / max(y[i] - y[i - 1], 1e-9)
        return float(np.exp(x[i - 1] + f * (x[i] - x[i - 1])))


@lru_cache(maxsize=None)
def get(vlm, family="insp", variant="nominal"):
    return SignModel(vlm, family, variant)
