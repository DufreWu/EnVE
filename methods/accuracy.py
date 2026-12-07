"""Task accuracy of a VLM vs its input, from the synthetic probes measured on the Jetson (exps/vlm_accuracy.py,
data/vlm_accuracy_<vlm>.csv): the link between the workload decision (image resolution, frames) and the task's
QoS (methods.tasks, env_hil.task_sim).

Single-frame probes (vln, insp, follow): accuracy depends on the object's size in pixels of the image the VLM
sees, p = scale * W / 1344 (scale: size at the probes' 1344 px base width, W: tested width), and on the number
of similar distractors k. Per (family, k) the mean accuracy per p is made monotone in p (pool-adjacent-
violators, weighted by the number of probes) and interpolated linearly in ln p, flat outside the measured range.
k outside the measured values uses the nearest measured k.
History probes (motion, approach): accuracy per (frames n, width W), nearest measured W.
A family whose overall accuracy is not at least MARGIN above chance (1 / number of answer options) carries no
visual signal (the model answers by prior, e.g. always "no"): it is marked uninformative. hist() of an uninformative family is 1.0 (no measured effect of the frames);
load() returns None (no accuracy model) when every single-frame family of the VLM is uninformative.

AccModel(vlm).a(family, p, k); .hist(family, n, W); .p_req(family, k, A) -> smallest p with accuracy >= A
(inf if never); .best(family, k) -> highest accuracy reached.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from utils.paths import DATA

BASE_W = 1344
SINGLE = ("vln", "insp", "follow")
MARGIN = 0.10              # overall accuracy above chance needed for a family to count as informative


def _pava(y, w):
    """Non-decreasing least-squares fit of y with weights w."""
    blocks = [[float(v), float(wt), 1] for v, wt in zip(y, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0] + 1e-12:
            a, b = blocks[i], blocks[i + 1]
            wt = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / wt, wt, a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[v] * n for v, _, n in blocks])


class AccModel:
    def __init__(self, vlm: str, path=None):
        self.vlm = vlm
        d = pd.read_csv(path or DATA / f"vlm_accuracy_{vlm}.csv")
        self.informative = {f: g.correct.mean() >= 1 / g.answer.nunique() + MARGIN
                            for f, g in d.groupby("family")}
        self.curves = {}
        s = d[d.family.isin(SINGLE)].assign(p=lambda x: x.scale * x.res_w / BASE_W)
        for (fam, k), g in s.groupby(["family", "k"]):
            t = g.groupby("p").correct.agg(["mean", "size"]).sort_index()
            self.curves[(fam, int(k))] = (np.log(t.index.values), _pava(t["mean"].values, t["size"].values))
        h = d[~d.family.isin(SINGLE)]
        self.hist_tab = h.groupby(["family", "n_img", "res_w"]).correct.mean().to_dict()
        self.ks = {f: sorted(k for ff, k in self.curves if ff == f) for f in SINGLE}

    def _curve(self, fam, k):
        ks = self.ks[fam]
        return self.curves[(fam, min(ks, key=lambda x: (abs(x - k), -x)))]

    def a(self, fam, p, k):
        x, y = self._curve(fam, k)
        return float(np.interp(np.log(max(p, 1e-6)), x, y))

    def best(self, fam, k):
        return float(self._curve(fam, k)[1].max())

    def p_req(self, fam, k, A):
        """Smallest object size [px] with accuracy >= A (linear in ln p between the measured points)."""
        x, y = self._curve(fam, k)
        if y.max() < A - 1e-9:
            return np.inf
        if y[0] >= A:
            return float(np.exp(x[0]))
        i = int(np.argmax(y >= A))
        f = (A - y[i - 1]) / max(y[i] - y[i - 1], 1e-9)
        return float(np.exp(x[i - 1] + f * (x[i] - x[i - 1])))

    def hist(self, fam, n, W):
        if not self.informative.get(fam, False):
            return 1.0
        ws = sorted({w for f, nn, w in self.hist_tab if f == fam and nn == n})
        if not ws:
            ns = sorted({nn for f, nn, _ in self.hist_tab if f == fam})
            n = min(ns, key=lambda v: abs(v - n))
            ws = sorted({w for f, nn, w in self.hist_tab if f == fam and nn == n})
        return float(self.hist_tab[(fam, n, min(ws, key=lambda w: abs(w - W)))])


@lru_cache(maxsize=None)
def load(vlm: str) -> AccModel | None:
    p = DATA / f"vlm_accuracy_{vlm}.csv"
    if not p.exists():
        return None
    m = AccModel(vlm, p)
    return m if any(m.informative.get(f, False) for f in SINGLE) else None
