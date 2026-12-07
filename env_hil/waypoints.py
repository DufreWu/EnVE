"""Waypoint routes for the joint GPU-clock / speed problem (methods.problem segment model), without a simulator.

A route is a self-avoiding polyline on the plane (90-degree turns): legs that end in a decision junction (one VLM
query: which branch to take) or in a plain corner (no query). Site parameters: env_hil/scenarios/waypoint_sites.yaml.

Per decision junction k (path position s_k of its decision boundary = junction centre - w/2 - boundary_offset):
    D_safe_k   straight approach before the boundary (the leg, minus the boundary set-back), clipped to the site's
               dsafe range, then legibility: the sign text (cap height h, drawn per junction from the site's
               sign_text_h range) must be >= legibility_px pixels high,
               h * (W / (2 tan(fov / 2))) / d >= px  ->  readable distance R(W) = h W / (2 tan(fov/2) px).
               The decision can only be made once the sign is readable at the class's resolution W_c:
               D_safe_k = min(approach, R(W_c)); only if R(W_c) < dsafe_min is the resolution raised to the
               smallest measured width with R(W) >= dsafe_min (672 px and D_safe_k = R(672) if none).
    trigger    t_k = s_k - D_safe_k (the VLM request is sent there; D_safe_k for the class resolution)
    D_k        segment length = s_k - s_{k-1} (from the previous decision boundary, route start for k = 0): it
               holds the whole approach, so it is the same whatever resolution (D_safe) a policy picks
    v_max_k    site limit, or the slow-zone speed with probability p_slow
    workload   class (res, frames, prompt tokens, output tokens) drawn with the class weights
Corners and turns are not modelled as speed limits (the segment model drives each segment at one speed).
exps/eval_waypoints.py recomputes D_safe for every candidate resolution from approach and sign_text_h
(candidates(): D_safe(W) = min(approach, dsafe_max, R(W))).

Reproducible: route s of a site uses rng seed 1000 * site_index + s; files env_hil/scenarios/waypoints/<site>_<s>.yaml
(waypoints [x, y] in metres, legs, events) and env_hil/scenarios/waypoints/manifest.csv.

  python env_hil/waypoints.py --n 10                 # 10 routes per site
  python env_hil/waypoints.py --site office --n 3
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
SPEC_FILE = HERE / "scenarios" / "waypoint_sites.yaml"
OUT = HERE / "scenarios" / "waypoints"
RES = {224: "224x168", 336: "336x252", 448: "448x336", 672: "672x504"}
DIRS = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)], float)


def load_spec():
    return yaml.safe_load(SPEC_FILE.read_text())


def readable(h, W, fov_deg, px):
    """Distance [m] up to which text of cap height h [m] is >= px pixels high in a W-wide image."""
    return h * W / (2 * np.tan(np.radians(fov_deg) / 2) * px)


def _segments_cross(p, q, pts, w):
    """Does the axis-aligned segment p-q come within w of an earlier (non-adjacent) segment of pts?"""
    lo, hi = np.minimum(p, q) - w, np.maximum(p, q) + w
    for a, b in zip(pts[:-2], pts[1:-1]):
        alo, ahi = np.minimum(a, b), np.maximum(a, b)
        if np.all(hi >= alo) and np.all(lo <= ahi):
            return True
    return False


def _legs(rng, site, n_events):
    """[(length, kind)] with n_events decision legs (kind 'decision' | 'corner')."""
    L, k = [], 0
    bins = np.array([b[2] for b in site["legs"]], float)
    while k < n_events:
        if L and rng.random() < site["p_corner"]:
            L.append((float(rng.uniform(*site["corner_leg"])), "corner"))
            continue
        lo, hi, _ = site["legs"][rng.choice(len(bins), p=bins / bins.sum())]
        L.append((float(rng.uniform(lo, hi)), "decision"))
        k += 1
    L.append((float(rng.uniform(*site["corner_leg"])), "goal"))
    return L


def _geometry(rng, legs, w, tries=200):
    """Waypoints of a self-avoiding polyline with the given leg lengths (random left / right turns)."""
    for _ in range(tries):
        pts, h = [np.zeros(2)], 0
        ok = True
        for i, (length, _) in enumerate(legs):
            if i > 0:
                turns = [1, -1]
                rng.shuffle(turns)
                for t in turns:
                    hh = (h + t) % 4
                    q = pts[-1] + DIRS[hh] * length
                    if not _segments_cross(pts[-1], q, pts, w):
                        break
                else:
                    ok = False
                    break
                h = hh
            q = pts[-1] + DIRS[h] * length
            pts.append(q)
        if ok:
            return np.array(pts)
    raise RuntimeError("no self-avoiding layout found")


def candidates(e, site, cam):
    """{W: D_safe} for every measured resolution W at junction event e: the sign is readable up to R(W);
    the trigger cannot be farther than the straight approach (or dsafe_max)."""
    a = min(float(e["approach"]), float(site["dsafe"][1]))
    return {W: min(a, float(readable(e["sign_text_h"], W, cam["fov_deg"], cam["legibility_px"]))) for W in sorted(RES)}


def make_route(site_name, seed, spec=None):
    spec = spec or load_spec()
    site, cam = spec["sites"][site_name], spec["camera"]
    idx = list(spec["sites"]).index(site_name)
    rng = np.random.default_rng(1000 * idx + seed)
    w = float(site["corridor_width"])
    n_ev = int(rng.integers(site["events"][0], site["events"][1] + 1))
    legs = _legs(rng, site, n_ev)
    pts = _geometry(rng, legs, w)
    cls_names = list(site["classes"])
    cls_p = np.array([site["classes"][c]["p"] for c in cls_names], float)
    s, events, junction = 0.0, [], []
    setback = w / 2 + float(spec["boundary_offset"])
    for i, (length, kind) in enumerate(legs):
        s += length
        if kind != "decision":
            continue
        c = cls_names[rng.choice(len(cls_names), p=cls_p / cls_p.sum())]
        C = site["classes"][c]
        approach = length - setback
        h_txt = float(rng.uniform(*site["sign_text_h"]))
        ds = float(np.clip(approach, *site["dsafe"]))
        res = int(C["res"])
        R = lambda W: float(readable(h_txt, W, cam["fov_deg"], cam["legibility_px"]))  # noqa: E731
        # the decision can only be made once the sign is readable at the class's resolution: the trigger moves
        # to min(approach, readable distance); only if that is below dsafe_min is the resolution raised to the
        # smallest measured width reading the sign at dsafe_min (672 px and a shorter D_safe if none does)
        res_ev = res
        if R(res) < site["dsafe"][0]:
            res_ev = next((W for W in sorted(RES) if W >= res and R(W) >= site["dsafe"][0]), 672)
        ds = min(ds, R(res_ev))
        slow = bool(rng.random() < site["p_slow"])
        events.append(dict(leg=i, junction_xy=[round(float(x), 3) for x in pts[i + 1]], s_boundary=round(s - setback, 3),
                           D_safe=round(ds, 3), approach=round(approach, 3), sign_text_h=round(h_txt, 3), cls=c, res=res_ev, res_class=res,
                           n_img=int(C["n_img"]), n_txt=int(C["n_txt"]), n_act=int(C["n_act"]),
                           inp=f"{RES[res_ev]} x{int(C['n_img'])} t{int(C['n_txt'])}",
                           v_max=float(site["v_slow"] if slow else site["v_cap"]), slow=slow))
    length_total = s
    prev = 0.0
    for e in events:
        # segment of the event: from the previous decision boundary (route start) to this one; it holds the whole
        # approach, so D >= D_safe for any resolution, and it does not depend on the decisions
        e["trigger_s"] = round(e["s_boundary"] - e["D_safe"], 3)
        e["D"] = round(e["s_boundary"] - prev, 3)
        prev = e["s_boundary"]
    return dict(name=f"{site_name}_{seed:03d}", site=site_name, seed=seed, rng_seed=1000 * idx + seed,
                corridor_width=w, length=round(length_total, 3), n_events=len(events),
                waypoints=[[round(float(x), 3), round(float(y), 3)] for x, y in pts],
                legs=[dict(length=round(L, 3), kind=k) for L, k in legs], events=events, site_cfg=site)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    spec = load_spec()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["name,site,seed,n_events,length_m,sha256"]
    for site in a.site or list(spec["sites"]):
        for s in range(a.n):
            r = make_route(site, s, spec)
            txt = yaml.safe_dump(r, sort_keys=False)
            (OUT / f"{r['name']}.yaml").write_text(txt)
            rows.append(f"{r['name']},{site},{s},{r['n_events']},{r['length']},{hashlib.sha256(txt.encode()).hexdigest()[:16]}")
    (OUT / "manifest.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    sys.exit(main())
