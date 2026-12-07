r"""Obs. 1.3-S - continuous RGB sequences along predefined trajectories: how environment characteristics and
task-relevant semantic variation affect the required spatial VLM inference interval and task-level success.

Pipeline (data in data/obs13seq/, results in results/obs13seq_*):
  python exps/obs13_seq.py design --phase seqpilot            -> trajectories_<phase>.csv, objects_<phase>.csv
  (Isaac) exps/obs13_seq_render.py --phase seqpilot           -> <traj>/img/<frame>.png (448x336 input),
                                                                  <traj>/frames.csv, <traj>/objects_gt.csv
  python exps/obs13_seq.py prepare --phase seqpilot --grid 0.2 -> vlm_manifest_<phase>.csv (both queries per frame)
  (Jetson) phase5_accuracy.py --mode render --manifest data/obs13seq/vlm_manifest_<phase>.csv --tag obs13seq_<phase>
  python exps/obs13_seq.py envmetrics --phase seqpilot         -> envmetrics_<phase>.csv (entropy, SSIM, features)
  python exps/obs13_seq.py replay --phase seqpilot             -> results/obs13seq_replay_<phase>*.csv

Layouts are given in path coordinates (s along the trajectory, lat > 0 to the right of the heading). The renderer picks a
free straight corridor in the scene (floor map from exps/obs13_scene_probe.py) and maps them to the world. All 8 cells
of the controlled pilot (palette x distractors x clutter) share the trajectory and the target layout of their layout id.

Ground truth is recorded raw per frame and object (in_fov, visible px, effective size p, unoccluded px, visible fraction,
truncation); semantic existence / geometric visibility / eligibility are derived at analysis time with adjustable
thresholds (nominal p >= 4 px and visible fraction >= 0.3; sensitivity grid in replay).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import obs11_grefcoco as O     # noqa: E402  PROMPT, parse, wilson

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "obs13seq"
RESULTS = ROOT / "results"
WH = "/Isaac/Environments/Simple_Warehouse/Props/"
ASSET = {   # class -> (asset, size_ref)   size_ref: height | max
    "box": ("/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxA_01.usd", "max"),
    "toolbox": ("/NVIDIA/Assets/DigitalTwin/Assets/Warehouse/Equipment/Carts/ToolboxCart_A/ToolBoxCart_A01_01.usd",
                "height"),
    "chair": ("/Isaac/Environments/Office/Props/SM_Chair.usd", "height"),
    "barrel": (WH + "SM_BarelPlastic_A_01.usd", "height"),
    "cone": (WH + "S_TrafficCone.usd", "height"),
    "bucket": (WH + "SM_BucketPlastic_B.usd", "height"),
    "pallet": (WH + "SM_PaletteA_01.usd", "max"),
    "bottle": (WH + "SM_BottlePlasticA_01.usd", "height"),
    "pushcart": (WH + "SM_PushcartA_02.usd", "height"),
    "wall": ("cube", "wall"),     # exact cuboid (length along its line, 0.2 m thick, 2.5 m high)
}
PALETTE = {   # diffuse colour; 'real' = desaturated / less pure (with +-8 % per-object jitter), rougher
    "sat": {"red": (0.70, 0.03, 0.03), "blue": (0.03, 0.12, 0.70), "green": (0.04, 0.45, 0.08),
            "yellow": (0.85, 0.68, 0.03), "white": (0.85, 0.85, 0.85), "black": (0.025, 0.025, 0.025)},
    "real": {"red": (0.42, 0.09, 0.07), "blue": (0.09, 0.16, 0.34), "green": (0.13, 0.27, 0.10),
             "yellow": (0.62, 0.48, 0.12), "white": (0.62, 0.62, 0.58), "black": (0.05, 0.05, 0.05)},
}
PALETTE["real"]["red"] = (0.30, 0.045, 0.035)       # brick red (0.42, 0.09, 0.07 rendered salmon / pink)
ROUGH = {"sat": 0.55, "real": 0.75}
NEUTRAL = {"grey": (0.30, 0.30, 0.30), "beige": (0.50, 0.44, 0.34), "brown": (0.28, 0.18, 0.10),
           "darkgrey": (0.14, 0.14, 0.14)}
WALL_RGB = (0.55, 0.55, 0.53)
CLUTTER = {"open": [("pallet", 1.2), ("bottle", 0.30), ("barrel", 0.6), ("bucket", 0.3), ("bottle", 0.25)],
           "narrow": [("bottle", 0.30), ("bucket", 0.3), ("barrel", 0.5), ("bottle", 0.25), ("bucket", 0.25)]}

# ---------------------------------------------------------------------------------------------------------- layouts
WALL_LAT_, WALL_T = 1.35, 0.05


def behind_gap(g_centre, lat, x_c):
    """Target position behind a wall gap: seen through the gap centre from forward distance x_c.
    k = inner wall face / |lat|; s_t = g + x_c (1 - k)."""
    k = (WALL_LAT_ - WALL_T / 2) / abs(lat)
    return round(g_centre + x_c * (1 - k), 3), lat

# objects: (role, class, size_m, colour key, s, lat, yaw_rel)  role: A / B (task targets), dA / dB (same-colour
# distractor of another class for query A / B; only in distractor cells), wall (layout structure, every cell).
LAYOUTS = {
    # open floor, sparse events with long visibility windows: A = one 0.1 m box, B = one chair; after a target leaves
    # the field of view no matching instance is visible (NO frames for the task-level false-positive rate)
    "L1_open": dict(length=12.0, qA=("red", "box"), qB=("blue", "chair"), objects=[
        ("A", "box", 0.1, "A", 8.0, 0.6, -30),
        ("B", "chair", 0.88, "B", 9.5, -1.5, 30),
        ("dA", "barrel", 0.9, "A", 5.0, 1.4, 0), ("dA", "cone", 0.7, "A", 11.0, -1.1, 0),
        ("dB", "bucket", 0.35, "B", 3.5, -0.8, 0), ("dB", "box", 0.3, "B", 8.0, -1.2, 45),
    ], clutter_zone=(1.0, 15.0, 0.8, 2.6), clutter="open", walls=[]),
    # corridor with wall openings (doorway-like, thin 0.05 m walls): each target stands behind the wall (k = inner wall
    # face / target lateral ~0.51-0.53) and is visible only through its own gap (a fin at the rear edge of every gap
    # blocks sight lines through earlier gaps) -> windows W ~ g / (1 - k) of different lengths; 3 events per query
    "L2_corridor": dict(length=12.0, qA=("green", "box"), qB=("yellow", "toolbox"), objects=[
        *[("A", "box", 0.4, "A", *behind_gap(g, -2.5, 4.0), y) for g, y in ((4.12, 15), (8.12, -20), (12.12, 30))],
        *[("B", "toolbox", 1.0, "B", *behind_gap(g, 2.6, 4.5), 180) for g in (6.09, 10.09, 13.59)],
        ("dA", "barrel", 0.6, "A", 3.0, 0.75, 0), ("dA", "cone", 0.7, "A", 10.5, -0.75, 0),
        ("dB", "bucket", 0.35, "B", 6.0, -0.75, 0), ("dB", "box", 0.3, "B", 13.0, 0.75, 30),
    ], clutter_zone=(0.5, 15.0, 0.6, 0.95), clutter="narrow",
        # (side, gap centres, gap widths) -> wall segments at |lat| = WALL_LAT over s in WALL_S
        walls=[(-1, [4.12, 8.12, 12.12], [0.6, 1.0, 1.6]), (1, [6.09, 10.09, 13.59], [0.8, 1.2, 2.0])]),
}
WALL_LAT, WALL_S, WALL_H = 1.35, (-1.5, 16.0), 2.5
PHASES = {"seqpilot": dict(scene="warehouse", layouts=["L1_open", "L2_corridor"], step=0.05, seed=11)}


FIN = (WALL_LAT + 0.0, 3.0)    # perpendicular fin at the rear edge of each gap, |lat| from the wall line outward


def wall_segments(walls, s_range=None):
    """Wall segments along the path at |lat| = WALL_LAT with the given gaps, plus one perpendicular fin (yaw_rel 90)
    at the rear edge of every gap: a straight sight line only moves forward in s, so the fin stops a target from being
    seen through any gap behind its own."""
    out = []
    for side, centres, widths in walls:
        a0, a1 = s_range or WALL_S
        edges = [a0] + [x for c, g in zip(centres, widths) for x in (c - g / 2, c + g / 2)] + [a1]
        for a, b in zip(edges[0::2], edges[1::2]):
            out.append(("wall", "wall", round(b - a, 3), "wall", round((a + b) / 2, 3), side * WALL_LAT, 0))
        for c, g in zip(centres, widths):
            out.append(("wall", "wall", round(FIN[1] - FIN[0], 3), "wall", round(c - g / 2 - WALL_T / 2, 3),
                        side * round((FIN[0] + FIN[1]) / 2, 3), 90))
    return out


def design(phase):
    P = PHASES[phase]
    rng = np.random.default_rng(P["seed"])
    trajs, objs = [], []
    for li, lay in enumerate(P["layouts"]):
        L = LAYOUTS[lay]
        # clutter positions fixed per layout (same in every clutter cell); avoid targets / distractors by 0.7 m
        s0, s1, l0, l1 = L["clutter_zone"]
        fixed = [(o[4], o[5]) for o in L["objects"]]
        clutter = []
        while len(clutter) < 10:
            s, lat = rng.uniform(s0, s1), rng.choice([-1, 1]) * rng.uniform(l0, l1)
            if all(np.hypot(s - a, lat - b) > 0.9 for a, b in fixed + [(c[4], c[5]) for c in clutter]):
                cl = CLUTTER[L["clutter"]]
                cls, size = cl[len(clutter) % len(cl)]
                clutter.append(("clutter", cls, size, list(NEUTRAL)[len(clutter) % 4], round(s, 2), round(lat, 2),
                                int(rng.integers(0, 360))))
        jit = {i: rng.uniform(0.92, 1.08, 3) for i in range(len(L["objects"]))}
        for pal in ("sat", "real"):
            for dis in (0, 1):
                for clu in (0, 1):
                    tid = f"{phase[:3]}{li}_{pal}_d{dis}_c{clu}"
                    trajs.append(dict(traj=tid, phase=phase, layout=lay, scene=P["scene"], length=L["length"],
                                      step=P["step"], palette=pal, distractors=dis, clutter=clu,
                                      qA_colour=L["qA"][0], qA_noun=L["qA"][1], qB_colour=L["qB"][0],
                                      qB_noun=L["qB"][1]))
                    rows = [o for o in L["objects"] if dis or o[0] in ("A", "B")] + wall_segments(L["walls"]) \
                        + (clutter if clu else [])
                    for row in rows:
                        role, cls, size, ck, s, lat, yaw = row
                        if ck in ("A", "B"):
                            cname = L["q" + ck][0]
                            rgb = np.array(PALETTE[pal][cname])
                            i = L["objects"].index((role, cls, size, ck, s, lat, yaw))
                            if pal == "real":
                                rgb = np.clip(rgb * jit[i], 0, 1)
                            rough = ROUGH[pal]
                        elif ck == "wall":
                            cname, rgb, rough = "wall", np.array(WALL_RGB), 0.8
                        else:
                            cname, rgb, rough = ck, np.array(NEUTRAL[ck]), 0.8
                        asset, sref = ASSET[cls]
                        if role == "wall":
                            oid = f"w{wall_segments(L['walls']).index(row):02d}"
                        elif role == "clutter":
                            oid = f"c{clutter.index(row):02d}"
                        else:
                            oid = f"t{L['objects'].index(row):02d}"
                        objs.append(dict(traj=tid, oid=oid, role=role, cls=cls, asset=asset, size_ref=sref,
                                         size_m=size, colour=cname, r=round(rgb[0], 4), g=round(rgb[1], 4),
                                         b=round(rgb[2], 4), roughness=rough, s=s, lat=lat, yaw_rel=yaw,
                                         query=role[-1] if role in ("A", "B", "dA", "dB") else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    T, Ob = pd.DataFrame(trajs), pd.DataFrame(objs)
    T.to_csv(OUT / f"trajectories_{phase}.csv", index=False)
    Ob.to_csv(OUT / f"objects_{phase}.csv", index=False)
    print(T[["traj", "layout", "palette", "distractors", "clutter"]].to_string(index=False))
    print(Ob.groupby(["traj"]).role.value_counts().unstack(fill_value=0).to_string())


# --------------------------------------------------------------------------------------------- asset screening
# Candidate target / distractor categories x colours (no yellow: the warehouse has yellow shelf bases). One object per
# image, straight ahead at p ~ 64-90 px (p ~ 1.11 f448 S / D), two viewpoints, a different corridor (background) per
# image; every image is asked all 12 (colour, class) questions -> per-VLM confusion matrix (positive + negatives that
# share the colour or the class).  Human verification of category / colour: human_check_screen.csv (left blank).
SCREEN_CLS = {"box": 0.4, "chair": 0.88, "barrel": 0.75, "cone": 0.7}
SCREEN_COL = ("red", "green", "blue")
SCREEN_P = (66.0, 90.0)
KP = 1.11 * 298.67                                     # p ~ KP * S / D (Obs. 1.3 static fit)


def design_screen(phase="screen"):
    trajs, objs = [], []
    k = 0
    for cls, size in SCREEN_CLS.items():
        for col in SCREEN_COL:
            for v, (p, yaw) in enumerate(zip(SCREEN_P, (25, -60))):
                tid = f"scr{k:02d}_{cls}_{col}_v{v}"
                D = round(KP * size / p, 2)
                trajs.append(dict(traj=tid, phase=phase, layout=f"scr{k:02d}", scene="warehouse", length=0.0,
                                  step=0.05, palette="real", distractors=0, clutter=0, qA_colour=col, qA_noun=cls,
                                  qB_colour="", qB_noun="", p_nominal=p, dist=D))
                rgb = PALETTE["real"][col]
                asset, sref = ASSET[cls]
                objs.append(dict(traj=tid, oid="t00", role="A", cls=cls, asset=asset, size_ref=sref, size_m=size,
                                 colour=col, r=rgb[0], g=rgb[1], b=rgb[2], roughness=ROUGH["real"], s=D, lat=0.0,
                                 yaw_rel=yaw, query="A"))
                k += 1
    # v2 (added after v0 measured 54-62 px < 64): nominal 115 px, third yaw; box no closer than 1.47 m (frame bottom)
    for cls, size in SCREEN_CLS.items():
        for col in SCREEN_COL:
            tid = f"scr{k:02d}_{cls}_{col}_v2"
            D = round(max(KP * size / 115.0, 1.47 if cls == "box" else 0), 2)
            trajs.append(dict(traj=tid, phase=phase, layout=f"scr{k:02d}", scene="warehouse", length=0.0, step=0.05,
                              palette="real", distractors=0, clutter=0, qA_colour=col, qA_noun=cls, qB_colour="",
                              qB_noun="", p_nominal=115.0, dist=D))
            rgb = PALETTE["real"][col]
            asset, sref = ASSET[cls]
            objs.append(dict(traj=tid, oid="t00", role="A", cls=cls, asset=asset, size_ref=sref, size_m=size,
                             colour=col, r=rgb[0], g=rgb[1], b=rgb[2], roughness=ROUGH["real"], s=D, lat=0.0,
                             yaw_rel=120, query="A"))
            k += 1
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trajs).to_csv(OUT / f"trajectories_{phase}.csv", index=False)
    pd.DataFrame(objs).to_csv(OUT / f"objects_{phase}.csv", index=False)
    print(pd.DataFrame(trajs)[["traj", "p_nominal", "dist"]].to_string(index=False))


def prepare_screen(phase="screen"):
    T = trajs(phase)
    rows, hum = [], []
    for t in T.itertuples():
        img = f"obs13seq/{t.traj}/img/f0000.png"
        for cls in SCREEN_CLS:
            for col in SCREEN_COL:
                rows.append(dict(render_id=f"{t.traj}__{col}_{cls}", image=img, prompt=prompt(col, cls),
                                 label="YES" if (cls, col) == (t.qA_noun, t.qA_colour) else "NO", n_decode=8))
        hum.append(dict(image=img, traj=t.traj, rendered_as=f"{t.qA_colour} {t.qA_noun}", human_category="",
                        human_colour="", category_unambiguous_yes_no="", colour_unambiguous_yes_no="", notes=""))
    M = pd.DataFrame(rows)
    M.to_csv(OUT / f"vlm_manifest_{phase}.csv", index=False)
    hp = OUT / f"human_check_{phase}.csv"
    if not hp.exists():                                # never overwrite a sheet that may already hold human input
        pd.DataFrame(hum).to_csv(hp, index=False)
    print("queries:", len(M), "images:", M.image.nunique(), M.label.value_counts().to_dict())


def analyze_screen(phase="screen"):
    rows = []
    for f in sorted(OUT.glob(f"raw_obs13seq_{phase}_*.csv")):
        R = pd.read_csv(f, keep_default_na=False, na_values=[""])
        rows.append(R[R.status == "ok"][["vlm", "id", "text"]])
    P = pd.concat(rows)
    P[["traj", "qcol", "qcls"]] = P.id.str.extract(r"^(.*)__(\w+?)_(\w+)$")
    P["yes"] = (P.text.map(O.parse) == "YES").astype(int)
    T = trajs(phase).set_index("traj")
    P["cls"], P["col"] = P.traj.map(T.qA_noun), P.traj.map(T.qA_colour)
    P["kind"] = np.select([(P.qcls == P.cls) & (P.qcol == P.col), P.qcls == P.cls, P.qcol == P.col],
                          ["positive", "neg_same_class", "neg_same_colour"], "neg_other")
    S = P.groupby(["vlm", "cls", "col", "kind"]).yes.mean().unstack("kind").reset_index()
    # same-colour other-class confusions (the distractor relation): P(YES to 'colour X' | object of class Y, colour)
    Cf = P[P.kind == "neg_same_colour"].groupby(["vlm", "cls", "qcls"]).yes.mean().unstack("qcls")
    RESULTS.mkdir(exist_ok=True)
    S.to_csv(RESULTS / f"obs13seq_screen_{phase}.csv", index=False)
    Cf.to_csv(RESULTS / f"obs13seq_screen_confusion_{phase}.csv")
    pd.set_option("display.width", 200)
    print(S.round(2).to_string(index=False))
    print("\nP(YES | object class (rows), asked same colour + other class (cols))\n" + Cf.round(2).to_string())
    return S


# ----------------------------------------------------------------------------------------------- main experiment
# Factors (per layout, both queries): visibility window W (short ~1.5 m / long ~3.5 m, set by the wall-gap width:
# W ~ g / (1 - k)), event density (1 / 2 / 4 events per query per 20 m), task-relevant semantic interference (absent /
# present: 3 same-colour other-class distractors per query in the corridor, paired on the same layout).  Each (W, D)
# cell has 3 independent target layouts (rep; own gap positions, distractor positions and corridor = background);
# rep 0 = calibration, reps 1-2 = validation.  Clutter (neutral props + scene clutter-type props) is on in every main
# trajectory; a clean control (clutter off) is rendered for rep 1 of the medium-density cells.
# Distractors / clutter are placed by rejection: their footprint disc must not cut any 2-D sight line from the camera
# path to a target during that target's window (+-0.5 m) -> the target windows are identical with and without
# interference (checked again on the rendered ground truth).
MAIN_TGT = {"A": ("green", "box", 0.4, -2.5), "B": ("blue", "chair", 0.88, 2.6)}   # colour, class, size, lat
# A: no barrel - asset screening: Qwen3-VL answered YES to 'a <colour> box' for a same-colour barrel 8/9 (Qwen2.5 1/9)
MAIN_DIS = {"A": [("chair", 0.88), ("cone", 0.55)], "B": [("barrel", 0.9), ("cone", 0.7)]}
MAIN_WIN = {"short": (1.5, 5.0), "long": (3.5, 6.0)}          # target window W (m), forward distance at centre x_c
MAIN_DEN = {"low": 1, "med": 2, "high": 4}
MAIN_CLUTTER = [("pallet", 0.9), ("bottle", 0.3), ("bucket", 0.3), ("bottle", 0.25), ("bucket", 0.25)]
PHASES["seqmain"] = dict(scene="warehouse", length=20.0, step=0.05, seed=23, reps=3, n_dis=3, n_clutter=8)


FOOT = {"box": 0.71, "chair": 0.45, "barrel": 0.36, "cone": 0.33, "bottle": 0.35, "bucket": 0.6}  # radius / size


def _radius(size, cls="box"):
    """Footprint radius (half diagonal of the asset's ground footprint, from its size reference) + 0.05 m margin."""
    return FOOT.get(cls, 0.5) * size + 0.05


def _cuts_sightline(s, lat, r, tg, step=0.1):
    """Does a disc (s, lat, r) cut a sight line from the camera path (lat 0) to any target during its window?"""
    for (st, lt, w0, w1) in tg:
        cs = np.arange(w0 - 0.5, w1 + 0.5 + 1e-9, step)
        for e in (-0.3, 0.0, 0.3):
            a = np.stack([cs, np.zeros_like(cs)], 1)
            b = np.array([st + e, lt])
            d = b - a
            t = np.clip(((np.array([s, lat]) - a) * d).sum(1) / (d * d).sum(1), 0, 1)
            if (np.hypot(*(a + t[:, None] * d - np.array([s, lat])).T) < r).any():
                return True
    return False


def design_main(phase="seqmain"):
    P = PHASES[phase]
    rng = np.random.default_rng(P["seed"])
    L = P["length"]
    trajs, objs, evd = [], [], []
    li = 0
    for wname, (W, xc) in MAIN_WIN.items():
        for dname, n in MAIN_DEN.items():
            for rep in range(P["reps"]):
                lay = f"mn{li:02d}_{wname}_{dname}_r{rep}"
                tgts, walls, tg = [], [], []
                for q, (col, cls, size, lat) in MAIN_TGT.items():
                    k = (WALL_LAT_ - WALL_T / 2) / abs(lat)
                    g = W * (1 - k)
                    sep = max(W + 1.0, xc * (1 - k) + g / 2 + 0.6)     # windows apart; no sight line via next gap
                    lo, hi = 0.6 + W / 2, L - 0.6 - W / 2
                    slack = (hi - lo) - (n - 1) * sep
                    assert slack > 0, (lay, q)
                    parts = rng.dirichlet(np.ones(n + 1)) * slack
                    wc = lo + parts[0] + np.arange(n) * sep + np.cumsum(np.r_[0, parts[1:n]])
                    gc = wc + k * xc
                    for j, (w, c) in enumerate(zip(wc, gc)):
                        st = round(c + xc * (1 - k), 3)
                        tgts.append((q, cls, size, q, st, lat, int(rng.integers(-40, 41)) + (180 if q == "B" else 0)))
                        tg.append((st, lat, w - W / 2, w + W / 2))
                        evd.append(dict(layout=lay, q=q, j=j, window=wname, density=dname, W_design=W,
                                        w0=round(w - W / 2, 3), w1=round(w + W / 2, 3), gap_centre=round(c, 3),
                                        gap_width=round(g, 3), s_t=st, lat=lat))
                    walls.append((int(np.sign(lat)), [round(c, 3) for c in gc], [round(g, 3)] * n))
                wl = wall_segments(walls, (-2.0, L + 6.0))
                dis, placed = [], [(o[4], o[5], _radius(o[2], o[1])) for o in tgts]
                for q in ("A", "B"):
                    cl = MAIN_DIS[q]
                    order = [cl[(i + int(rng.integers(0, 2))) % len(cl)] for i in range(P["n_dis"])]
                    for cls, size in order:
                        for _ in range(5000):
                            r = _radius(size, cls)
                            s, lat = rng.uniform(1.0, L + 2.0), rng.choice([-1, 1]) * rng.uniform(0.5, 1.28 - r)
                            if all(np.hypot(s - a, lat - b) > r + rb + 0.3 for a, b, rb in placed) \
                                    and not _cuts_sightline(s, lat, r, tg):
                                break
                        else:
                            raise RuntimeError(f"no distractor position {lay} {q}")
                        dis.append(("d" + q, cls, size, q, round(s, 2), round(lat, 2), int(rng.integers(0, 360))))
                        placed.append((s, lat, r))
                clutter = []
                for i in range(P["n_clutter"]):
                    cls, size = MAIN_CLUTTER[i % len(MAIN_CLUTTER)]
                    for _ in range(5000):
                        r = _radius(size, cls) if cls != "pallet" else 0.3
                        s, lat = rng.uniform(0.5, L + 3.0), rng.choice([-1, 1]) * rng.uniform(0.5, 1.28 - r)
                        if all(np.hypot(s - a, lat - b) > r + rb + 0.2 for a, b, rb in placed) \
                                and not _cuts_sightline(s, lat, r, tg):
                            break
                    else:
                        raise RuntimeError(f"no clutter position {lay}")
                    clutter.append(("clutter", cls, size, list(NEUTRAL)[i % 4], round(s, 2), round(lat, 2),
                                    int(rng.integers(0, 360))))
                    placed.append((s, lat, r))
                base = tgts + dis
                jit = {i: rng.uniform(0.92, 1.08, 3) for i in range(len(base))}
                conds = [(1, 1), (0, 1)] + ([(1, 0), (0, 0)] if rep == 1 and dname == "med" else [])
                for I, C in sorted(conds):
                    tid = f"mn{li:02d}_i{I}_c{C}"
                    trajs.append(dict(traj=tid, phase=phase, layout=lay, scene=P["scene"], length=L, step=P["step"],
                                      palette="real", window=wname, density=dname, rep=rep,
                                      split="cal" if rep == 0 else "val", interference=I, distractors=I, clutter=C,
                                      qA_colour=MAIN_TGT["A"][0], qA_noun=MAIN_TGT["A"][1],
                                      qB_colour=MAIN_TGT["B"][0], qB_noun=MAIN_TGT["B"][1]))
                    rows = [(f"t{i:02d}", o) for i, o in enumerate(base) if I or o[0] in ("A", "B")] \
                        + [(f"w{i:02d}", o) for i, o in enumerate(wl)] \
                        + ([(f"c{i:02d}", o) for i, o in enumerate(clutter)] if C else [])
                    for oid, (role, cls, size, ck, s, lat, yaw) in rows:
                        if ck in ("A", "B"):
                            cname = MAIN_TGT[ck][0]
                            rgb = np.clip(np.array(PALETTE["real"][cname]) * jit[int(oid[1:])], 0, 1)
                            rough = ROUGH["real"]
                        elif ck == "wall":
                            cname, rgb, rough = "wall", np.array(WALL_RGB), 0.8
                        else:
                            cname, rgb, rough = ck, np.array(NEUTRAL[ck]), 0.8
                        asset, sref = ASSET[cls]
                        objs.append(dict(traj=tid, oid=oid, role=role, cls=cls, asset=asset, size_ref=sref,
                                         size_m=size, colour=cname, r=round(rgb[0], 4), g=round(rgb[1], 4),
                                         b=round(rgb[2], 4), roughness=rough, s=s, lat=lat, yaw_rel=yaw,
                                         query=role[-1] if role in ("A", "B", "dA", "dB") else ""))
                li += 1
    OUT.mkdir(parents=True, exist_ok=True)
    T, Ob, Ed = pd.DataFrame(trajs), pd.DataFrame(objs), pd.DataFrame(evd)
    T.to_csv(OUT / f"trajectories_{phase}.csv", index=False)
    Ob.to_csv(OUT / f"objects_{phase}.csv", index=False)
    Ed.to_csv(OUT / f"events_design_{phase}.csv", index=False)
    pd.set_option("display.width", 200)
    print(T[["traj", "layout", "split", "interference", "clutter"]].to_string(index=False))
    print(len(T), "trajectories;", T.layout.nunique(), "layouts")
    print(Ed.groupby(["window", "density", "q"]).agg(n=("j", "size"), W=("W_design", "mean"),
                                                    gap=("gap_width", "mean")).to_string())


# ------------------------------------------------------------------------------------- held-out scenes (validation)
# Office / Simple Room: same controlled structure as seqmain (synthetic walls + gaps, same targets, distractors,
# clutter classes, prompt, GT thresholds); pure test sets (split 'test'), no calibration in these scenes.
# Room: interior ~8.3 x 7.8 m free floor after deactivating the central low table (table_low; logged), so the
# trajectory is 6 m, one event per query, the window is placed near the start (target x_c ahead of the window centre)
# and the walls stop 0.3 m past the farthest target.  'long_scaled' (W 2.2 m, x_c 4.6 m: window starts 3.5 m ahead,
# the crop's half-FOV limit for a target at lat 2.6) is exploratory.  Measured (rendered) W is what is analysed.
PHASES["seqoffice"] = dict(scene="office", length=16.0, step=0.1, seed=31, reps=3, n_dis=3, n_clutter=6, prefix="of",
                           windows={"short": (1.5, 5.0), "long": (3.5, 6.0)}, n_events=2, st_max=18.5,
                           wall_pad=0.5, dis_s=(1.0, 17.0), wc_slack_max=None, exploratory=(),
                           render=dict(margin_s=0.5, margin_l=0.5, hide_extra=""))
PHASES["seqroom"] = dict(scene="room", length=6.0, step=0.1, seed=37, reps=4, n_dis=3, n_clutter=3, prefix="rm",
                         windows={"short": (1.5, 5.0), "long_scaled": (2.2, 4.6)}, n_events=1, st_max=None,
                         wall_pad=0.3, dis_s=(0.5, 6.3), wc_slack_max=0.5, exploratory=("long_scaled",),
                         render=dict(margin_s=0.2, margin_l=0.5, hide_extra="^table_low"))
# Frozen-adaptation validation (2026-12-07): small sets of NEW, previously unused layouts (new seeds / prefixes).
# Calibration "history" = all earlier seqoffice / seqroom layouts; these layouts are test only.
PHASES["seqoffice2"] = dict(PHASES["seqoffice"], seed=41, reps=2, prefix="oa")
PHASES["seqroom2"] = dict(PHASES["seqroom"], seed=43, reps=4, prefix="rb", windows={"short": (1.5, 5.0)},
                          exploratory=())


def design_heldout(phase):
    P = PHASES[phase]
    rng = np.random.default_rng(P["seed"])
    L, n = P["length"], P["n_events"]
    trajs, objs, evd = [], [], []
    li = 0
    for wname, (W, xc) in P["windows"].items():
        for rep in range(P["reps"]):
            lay = f"{P['prefix']}{li:02d}_{wname}_r{rep}"
            for attempt in range(200):
                try:
                    tgts, walls, tg, ev_l = [], [], [], []
                    for q, (col, cls, size, lat) in MAIN_TGT.items():
                        k = (WALL_LAT_ - WALL_T / 2) / abs(lat)
                        g = W * (1 - k)
                        sep = max(W + 1.0, xc * (1 - k) + g / 2 + 0.6)
                        lo = 0.6 + W / 2
                        hi = L - 0.6 - W / 2
                        if P["st_max"] is not None:
                            hi = min(hi, P["st_max"] - xc)      # target s_t = window centre + x_c
                        slack = (hi - lo) - (n - 1) * sep
                        assert slack > 0, (lay, q)
                        if P["wc_slack_max"] is not None:
                            slack = min(slack, P["wc_slack_max"])
                        parts = rng.dirichlet(np.ones(n + 1)) * slack
                        wc = lo + parts[0] + np.arange(n) * sep + np.cumsum(np.r_[0, parts[1:n]])
                        gc = wc + k * xc
                        for j, (w, c) in enumerate(zip(wc, gc)):
                            st = round(c + xc * (1 - k), 3)
                            tgts.append((q, cls, size, q, st, lat, int(rng.integers(-40, 41)) + (180 if q == "B" else 0)))
                            tg.append((st, lat, w - W / 2, w + W / 2))
                            ev_l.append(dict(layout=lay, q=q, j=j, window=wname, density=f"n{n}", W_design=W, x_c=xc,
                                             w0=round(w - W / 2, 3), w1=round(w + W / 2, 3), gap_centre=round(c, 3),
                                             gap_width=round(g, 3), s_t=st, lat=lat))
                        walls.append((int(np.sign(lat)), [round(c, 3) for c in gc], [round(g, 3)] * n))
                    s_end = max(o[4] for o in tgts) + P["wall_pad"]
                    wl = wall_segments(walls, (-P["wall_pad"], s_end))
                    dis, placed = [], [(o[4], o[5], _radius(o[2], o[1])) for o in tgts]
                    for q in ("A", "B"):
                        cl = MAIN_DIS[q]
                        order = [cl[(i + int(rng.integers(0, 2))) % len(cl)] for i in range(P["n_dis"])]
                        for cls, size in order:
                            for _ in range(5000):
                                r = _radius(size, cls)
                                sd, lat = rng.uniform(*P["dis_s"]), rng.choice([-1, 1]) * rng.uniform(0.5, 1.28 - r)
                                if all(np.hypot(sd - a, lat - b) > r + rb + 0.3 for a, b, rb in placed) \
                                        and not _cuts_sightline(sd, lat, r, tg):
                                    break
                            else:
                                raise RuntimeError("dis")
                            dis.append(("d" + q, cls, size, q, round(sd, 2), round(lat, 2), int(rng.integers(0, 360))))
                            placed.append((sd, lat, r))
                    clutter = []
                    for i in range(P["n_clutter"]):
                        cls, size = MAIN_CLUTTER[i % len(MAIN_CLUTTER)]
                        for _ in range(5000):
                            r = _radius(size, cls) if cls != "pallet" else 0.3
                            sd, lat = rng.uniform(*P["dis_s"]), rng.choice([-1, 1]) * rng.uniform(0.5, 1.28 - r)
                            if all(np.hypot(sd - a, lat - b) > r + rb + 0.2 for a, b, rb in placed) \
                                    and not _cuts_sightline(sd, lat, r, tg):
                                break
                        else:
                            raise RuntimeError("clutter")
                        clutter.append(("clutter", cls, size, list(NEUTRAL)[i % 4], round(sd, 2), round(lat, 2),
                                        int(rng.integers(0, 360))))
                        placed.append((sd, lat, r))
                    break
                except RuntimeError:
                    continue
            else:
                raise RuntimeError(f"no placement for {lay}")
            evd += ev_l
            base = tgts + dis
            jit = {i: rng.uniform(0.92, 1.08, 3) for i in range(len(base))}
            for I in (0, 1):
                tid = f"{P['prefix']}{li:02d}_i{I}_c1"
                trajs.append(dict(traj=tid, phase=phase, layout=lay, scene=P["scene"], length=L, step=P["step"],
                                  palette="real", window=wname, density=f"n{n}", rep=rep, split="test",
                                  exploratory=int(wname in P["exploratory"]), interference=I, distractors=I, clutter=1,
                                  qA_colour=MAIN_TGT["A"][0], qA_noun=MAIN_TGT["A"][1],
                                  qB_colour=MAIN_TGT["B"][0], qB_noun=MAIN_TGT["B"][1]))
                rows = [(f"t{i:02d}", o) for i, o in enumerate(base) if I or o[0] in ("A", "B")] \
                    + [(f"w{i:02d}", o) for i, o in enumerate(wl)] + [(f"c{i:02d}", o) for i, o in enumerate(clutter)]
                for oid, (role, cls, size, ck, sd, lat, yaw) in rows:
                    if ck in ("A", "B"):
                        cname = MAIN_TGT[ck][0]
                        rgb = np.clip(np.array(PALETTE["real"][cname]) * jit[int(oid[1:])], 0, 1)
                        rough = ROUGH["real"]
                    elif ck == "wall":
                        cname, rgb, rough = "wall", np.array(WALL_RGB), 0.8
                    else:
                        cname, rgb, rough = ck, np.array(NEUTRAL[ck]), 0.8
                    asset, sref = ASSET[cls]
                    objs.append(dict(traj=tid, oid=oid, role=role, cls=cls, asset=asset, size_ref=sref,
                                     size_m=size, colour=cname, r=round(rgb[0], 4), g=round(rgb[1], 4),
                                     b=round(rgb[2], 4), roughness=rough, s=sd, lat=lat, yaw_rel=yaw,
                                     query=role[-1] if role in ("A", "B", "dA", "dB") else ""))
            li += 1
    OUT.mkdir(parents=True, exist_ok=True)
    T, Ob, Ed = pd.DataFrame(trajs), pd.DataFrame(objs), pd.DataFrame(evd)
    for f, D in ((f"trajectories_{phase}.csv", T), (f"objects_{phase}.csv", Ob), (f"events_design_{phase}.csv", Ed)):
        if (OUT / f).exists():
            raise FileExistsError(f"{f} exists: keep the frozen design (delete deliberately to regenerate)")
    T.to_csv(OUT / f"trajectories_{phase}.csv", index=False)
    Ob.to_csv(OUT / f"objects_{phase}.csv", index=False)
    Ed.to_csv(OUT / f"events_design_{phase}.csv", index=False)
    json.dump(dict(phase=phase, **{k: v for k, v in P.items()}), open(OUT / f"phase_cfg_{phase}.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print(T[["traj", "layout", "window", "exploratory", "interference"]].to_string(index=False))
    print(Ed.groupby(["window", "q"]).agg(n=("j", "size"), W=("W_design", "mean"), s_t_max=("s_t", "max"),
                                         gap=("gap_width", "mean")).to_string())


# ------------------------------------------------------------------------------------------- ground truth / events
NOMINAL = (4.0, 0.3)                                  # p_min (px, 448 input), visible-fraction min
SENS = [(4.0, 0.3), (2.0, 0.1), (4.0, 0.5), (8.0, 0.3), (8.0, 0.5), (16.0, 0.3)]
INTERVALS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]
FACTORS = ("window", "density", "interference", "rep", "split")


def trajs(phase, base=OUT):
    T = pd.read_csv(base / f"trajectories_{phase}.csv")
    return T[[(base / t / "frames.csv").exists() for t in T.traj]]


def load_gt(phase, base=OUT):
    T = trajs(phase, base)
    G = pd.concat([pd.read_csv(base / t / "objects_gt.csv") for t in T.traj])
    F = pd.concat([pd.read_csv(base / t / "frames.csv") for t in T.traj])
    return T, F, G


def frame_labels(T, F, G, p_min=NOMINAL[0], f_min=NOMINAL[1]):
    """Per frame and query (A / B): semantic existence (a matching instance projects into the crop, occlusion ignored),
    geometric visibility (any visible pixel), effective size of the best-visible matching instance, its visible
    fraction, evaluation eligibility (p >= p_min and vis_frac >= f_min), and the evaluation label
    YES (eligible) / NO (no matching pixel visible) / AMB (visible but not eligible; kept, reported separately)."""
    tg = G[G.role.isin(["A", "B"])].copy()
    tg["elig"] = (tg.vis_px > 0) & (tg.p >= p_min) & (tg.vis_frac >= f_min)
    rows = []
    for (tr, q), g in tg.groupby(["traj", "role"]):
        a = g.groupby("frame").agg(exists=("in_fov", "max"), vis_px=("vis_px", "max"), p=("p", "max"),
                                   vis_frac=("vis_frac", "max"), elig=("elig", "max"),
                                   n_elig=("elig", "sum"))
        a["traj"], a["q"] = tr, q
        rows.append(a.reset_index())
    L = pd.concat(rows)
    L["visible"] = L.vis_px > 0
    L["label"] = np.where(L.elig, "YES", np.where(~L.visible, "NO", "AMB"))
    L = L.merge(F[["traj", "frame", "s"]], on=["traj", "frame"])
    # queries with no instance at all in a trajectory would be missing: add as all-NO
    full = F[["traj", "frame", "s"]].merge(pd.DataFrame({"q": ["A", "B"]}), how="cross")
    L = full.merge(L.drop(columns="s"), on=["traj", "frame", "q"], how="left")
    for c, v in (("exists", 0), ("vis_px", 0.0), ("p", 0.0), ("vis_frac", 0.0), ("elig", False), ("n_elig", 0),
                 ("visible", False), ("label", "NO")):
        L[c] = L[c].fillna(v)
    return L


def events(T, G, step, p_min=NOMINAL[0], f_min=NOMINAL[1], merge_gap=0.3):
    """Semantic events: maximal runs of eligible frames of one matching instance (runs closer than merge_gap merged).
    Instances never eligible are kept as 'not covered' rows (event_id empty)."""
    tg = G[G.role.isin(["A", "B"])].copy()
    tg["elig"] = (tg.vis_px > 0) & (tg.p >= p_min) & (tg.vis_frac >= f_min)
    out = []
    for (tr, q, oid), g in tg.groupby(["traj", "role", "oid"]):
        g = g.sort_values("s")
        ss = g.s[g.elig].to_numpy()
        base = dict(traj=tr, q=q, oid=oid, cls=g.cls.iloc[0], size_m=g.size_m.iloc[0],
                    max_p=g.p.max(), max_vis_frac=g.vis_frac.max(), visible_frames=int((g.vis_px > 0).sum()))
        if len(ss) == 0:
            out.append(dict(base, event="", covered=0))
            continue
        cuts = np.where(np.diff(ss) > merge_gap + 1e-6)[0]
        starts, ends = np.r_[ss[0], ss[cuts + 1]], np.r_[ss[cuts], ss[-1]]
        for k, (a, b) in enumerate(zip(starts, ends)):
            w = g[(g.s >= a - 1e-6) & (g.s <= b + 1e-6)]
            out.append(dict(base, event=f"{tr}:{q}:{oid}:{k}", covered=1, s0=a, s1=b, W=round(b - a + step, 3),
                            elig_frames=int(w.elig.sum()), p_med=w.p[w.elig].median(),
                            vis_frac_med=w.vis_frac[w.elig].median()))
    E = pd.DataFrame(out)
    # same-query overlap check (a binary YES cannot be attributed to one instance inside an overlap)
    E["overlap"] = 0
    for (tr, q), g in E[E.covered == 1].groupby(["traj", "q"]):
        for i, r in g.iterrows():
            o = g[(g.index != i) & (g.s0 <= r.s1) & (g.s1 >= r.s0)]
            E.loc[i, "overlap"] = int(len(o) > 0)
    return E


# ------------------------------------------------------------------------------------------------------------ prepare
def prompt(colour, noun):
    e = f"{colour} {noun}"
    return O.PROMPT.format(art="an" if e[0] in "aeiou" else "a", expr=e)


def prepare(phase, grid):
    T, F, G = load_gt(phase)
    L = frame_labels(T, F, G)
    rows = []
    for t in T.itertuples():
        step = float(t.step)
        k = int(round(grid / step))
        f = F[(F.traj == t.traj) & (F.frame % k == 0)]
        for q in ("A", "B"):
            pr = prompt(getattr(t, f"q{q}_colour"), getattr(t, f"q{q}_noun"))
            lab = L[(L.traj == t.traj) & (L.q == q)].set_index("frame").label
            for r in f.itertuples():
                rows.append(dict(render_id=f"{t.traj}__f{r.frame:04d}__{q}", image=r.image, prompt=pr,
                                 label=lab.get(r.frame, "NO"), n_decode=8))
    M = pd.DataFrame(rows)
    old = OUT / f"vlm_manifest_{phase}.csv"
    if old.exists():                                   # keep earlier rows (a denser grid only appends new frames)
        M = pd.concat([pd.read_csv(old), M]).drop_duplicates("render_id")
    M.to_csv(old, index=False)
    print("queries:", len(M), "frames:", M.image.nunique(), M.label.value_counts().to_dict())


def load_pred(phase, base=OUT):
    rows = []
    for f in sorted(base.glob(f"raw_obs13seq_{phase}_*.csv")):
        R = pd.read_csv(f, keep_default_na=False, na_values=[""])
        rows.append(R[R.status == "ok"][["vlm", "id", "text"]])
    P = pd.concat(rows)
    P[["traj", "frame", "q"]] = P.id.str.extract(r"^(.*)__f(\d+)__([AB])$")
    P["frame"] = P.frame.astype(int)
    P["answer"] = P.text.map(O.parse)
    return P[["vlm", "traj", "frame", "q", "answer"]]


# ------------------------------------------------------------------------------------------------------------- replay
def q_ref(r, W, ds):
    """Uniform sampling phase, independent single-frame errors: n = floor(W/ds), eta = W/ds - n,
    Q = 1 - (1-r)^n (1 - eta r).  Theoretical baseline only."""
    n = np.floor(W / ds + 1e-9)
    eta = W / ds - n
    return 1 - (1 - r) ** n * (1 - eta * r)


def replay_one(pred, lab, ev, L, grid, ds):
    """One single-query task (trajectory, query) at interval ds, every distinct sampling phase on the cached grid.
    pred / lab: Series indexed by s (rounded, on the prediction grid)."""
    k = int(round(ds / grid))
    grid_s = np.round(np.arange(0, L + 1e-6, grid), 3)
    out = []
    for ph in range(k):
        smp = grid_s[ph::k]
        a = pred.reindex(smp)
        y = lab.reindex(smp)
        yes = (a == "YES").to_numpy()
        n_no = int((y == "NO").sum())
        fp = int(((y == "NO").to_numpy() & yes).sum())
        amb_yes = int(((y == "AMB").to_numpy() & yes).sum())
        det, delay = [], []
        for e in ev.itertuples():
            m = (smp >= e.s0 - 1e-6) & (smp <= e.s1 + 1e-6) & yes
            det.append(bool(m.any()))
            delay.append(float(smp[m][0] - e.s0) if m.any() else np.nan)
        det = np.array(det, bool)
        out.append(dict(phase=ph, calls=len(smp), n_no=n_no, fp=fp, amb_yes=amb_yes, n_events=len(ev),
                        detected=int(det.sum()), missed=int((~det).sum()),
                        recall=det.mean() if len(det) else np.nan,
                        fpr=fp / n_no if n_no else np.nan,
                        mission=int(det.all() and fp == 0), mission_recall=int(det.all()),
                        delay_mean=np.nanmean(delay) if det.any() else np.nan,
                        det_vec="".join("1" if d else "0" for d in det)))
    return pd.DataFrame(out)


def replay(phase, grid=0.2, intervals=None, base=OUT, tag=""):
    T, F, G = load_gt(phase, base)
    P = load_pred(phase, base)
    step = float(T.step.iloc[0])
    intervals = [d for d in (intervals or INTERVALS) if abs(d / grid - round(d / grid)) < 1e-6]
    RESULTS.mkdir(exist_ok=True)
    allrows, evrows, cover = [], [], []
    for (pm, fm) in SENS:
        L = frame_labels(T, F, G, pm, fm)
        E = events(T, G, step, pm, fm)
        cov = E.groupby(["traj", "q"]).agg(instances=("oid", "nunique"),
                                           covered_inst=("oid", lambda x: x[E.loc[x.index, "covered"] == 1].nunique()),
                                           events=("covered", "sum"), overlap_events=("overlap", "sum")).reset_index()
        amb = L.groupby(["traj", "q"]).label.apply(lambda x: (x == "AMB").mean()).rename("amb_frac").reset_index()
        cover.append(cov.merge(amb, on=["traj", "q"]).assign(p_min=pm, f_min=fm))
        for v, Pv in P.groupby("vlm"):
            for t in T.itertuples():
                for q in ("A", "B"):
                    pv = Pv[(Pv.traj == t.traj) & (Pv.q == q)]
                    if pv.empty:
                        continue
                    pred = pd.Series(pv.answer.to_numpy(), index=np.round(pv.frame * step, 3))
                    lq = L[(L.traj == t.traj) & (L.q == q)]
                    lab = pd.Series(lq.label.to_numpy(), index=np.round(lq.s, 3))
                    ev = E[(E.traj == t.traj) & (E.q == q) & (E.covered == 1)]
                    # per-event single-frame hit rate on the grid (for the reference model)
                    for e in ev.itertuples():
                        m = (pred.index >= e.s0 - 1e-6) & (pred.index <= e.s1 + 1e-6)
                        r = float((pred[m] == "YES").mean()) if m.any() else np.nan
                        evrows.append(dict(vlm=v, traj=t.traj, q=q, event=e.event, W=e.W, r=r, n_grid=int(m.sum()),
                                           p_min=pm, f_min=fm))
                    for ds in intervals:
                        R = replay_one(pred, lab, ev, float(t.length), grid, ds)
                        dv = np.array([[c == "1" for c in x] for x in R.det_vec]) if len(ev) else np.zeros((len(R), 0))
                        allrows.append(dict(vlm=v, traj=t.traj, layout=t.layout, palette=t.palette,
                                            distractors=t.distractors, clutter=t.clutter, q=q,
                                            **{c: getattr(t, c) for c in FACTORS if hasattr(t, c)},
                                            task=f"{getattr(t, f'q{q}_colour')} {getattr(t, f'q{q}_noun')}",
                                            p_min=pm, f_min=fm, ds=ds, phases=len(R), length=float(t.length),
                                            n_events=len(ev), recall=R.recall.mean(), fpr=R.fpr.mean(),
                                            mission=R.mission.mean(), mission_recall=R.mission_recall.mean(),
                                            missed_per_m=R.missed.mean() / float(t.length),
                                            calls_per_m=R.calls.mean() / float(t.length),
                                            fp_per_m=R.fp.mean() / float(t.length),
                                            amb_yes_per_m=R.amb_yes.mean() / float(t.length),
                                            delay_mean=R.delay_mean.mean(),
                                            never_detected_frac=float((~dv.any(0)).mean()) if dv.size else np.nan,
                                            event_det_prob=";".join(f"{x:.3f}" for x in dv.mean(0))))
    Rp = pd.DataFrame(allrows)
    Ev = pd.DataFrame(evrows)
    Cv = pd.concat(cover)
    Rp.to_csv(RESULTS / f"obs13seq_replay_{phase}{tag}.csv", index=False)
    Ev.to_csv(RESULTS / f"obs13seq_events_{phase}{tag}.csv", index=False)
    Cv.to_csv(RESULTS / f"obs13seq_coverage_{phase}{tag}.csv", index=False)
    # reference model vs empirical per-event detection probability (nominal thresholds)
    ref = []
    nom = Rp[(Rp.p_min == NOMINAL[0]) & (Rp.f_min == NOMINAL[1])]
    for r in nom.itertuples():
        evs = Ev[(Ev.vlm == r.vlm) & (Ev.traj == r.traj) & (Ev.q == r.q) & (Ev.p_min == NOMINAL[0])
                 & (Ev.f_min == NOMINAL[1])]
        emp = [float(x) for x in r.event_det_prob.split(";")] if r.event_det_prob else []
        for e, pe in zip(evs.itertuples(), emp):
            ref.append(dict(vlm=r.vlm, traj=r.traj, q=r.q, ds=r.ds, event=e.event, W=e.W, r=e.r,
                            Q_emp=pe, Q_ref=q_ref(e.r, e.W, r.ds) if np.isfinite(e.r) else np.nan))
    pd.DataFrame(ref).to_csv(RESULTS / f"obs13seq_qref_{phase}{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    print(Cv[(Cv.p_min == NOMINAL[0]) & (Cv.f_min == NOMINAL[1])].to_string(index=False))
    show = nom.groupby(["vlm"] + (["window", "density", "interference"] if "window" in nom else ["layout"])
                       + ["q", "ds"])[["recall", "fpr", "mission", "missed_per_m", "calls_per_m",
                                                      "delay_mean"]].mean().round(3)
    print(show.to_string())
    return Rp


def feasible(Rp, recall_min=0.9, fpr_max=0.1, by=("vlm", "traj", "q")):
    """Feasible intervals = every ds meeting both requirements (listed explicitly: not assumed monotone/contiguous)."""
    out = []
    for key, g in Rp.groupby(list(by)):
        ok = g[(g.recall >= recall_min) & (g.fpr.fillna(0) <= fpr_max)].ds.tolist()
        out.append(dict(zip(by, key), feasible=",".join(f"{d:g}" for d in ok), max_feasible=max(ok) if ok else np.nan,
                        contiguous=int(ok == sorted(g.ds)[:len(ok)]) if ok else 0))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------------------------- environment metrics
def _ssim(a, b, sigma=1.5):
    from scipy.ndimage import gaussian_filter
    a, b = a.astype(np.float64), b.astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = gaussian_filter(a, sigma), gaussian_filter(b, sigma)
    saa = gaussian_filter(a * a, sigma) - mu_a ** 2
    sbb = gaussian_filter(b * b, sigma) - mu_b ** 2
    sab = gaussian_filter(a * b, sigma) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))
    return float(m.mean())


def envmetrics(phase, window=1.0, base=OUT):
    """Per frame (0.05 m): grey-level entropy, 1-SSIM to the previous frame (per metre).  Causal = trailing window over
    frames already observed (s - window .. s); oracle = forward window (s .. s + window, uses future frames: analysis
    only, never an online input)."""
    from PIL import Image
    T = trajs(phase, base)
    rows = []
    for t in T.itertuples():
        F = pd.read_csv(base / t.traj / "frames.csv")
        prev = None
        for r in F.itertuples():
            g = np.asarray(Image.open(ROOT / "data" / r.image).convert("L"))
            h = np.bincount(g.ravel(), minlength=256) / g.size
            ent = float(-(h[h > 0] * np.log2(h[h > 0])).sum())
            dssim = (1 - _ssim(prev, g)) / float(t.step) if prev is not None else np.nan
            rows.append(dict(traj=t.traj, frame=r.frame, s=r.s, entropy=ent, dssim_per_m=dssim))
            prev = g
    M = pd.DataFrame(rows)
    out = []
    for tr, g in M.groupby("traj"):
        g = g.sort_values("s").copy()
        n = int(round(window / float(T.step.iloc[0])))
        for c in ("entropy", "dssim_per_m"):
            g[f"{c}_causal"] = g[c].rolling(n + 1, min_periods=1).mean()
            g[f"{c}_oracle"] = g[c][::-1].rolling(n + 1, min_periods=1).mean()[::-1]
        out.append(g)
    M = pd.concat(out)
    M.to_csv(base / f"envmetrics_{phase}.csv", index=False)
    print(M.groupby("traj")[["entropy", "dssim_per_m"]].mean().round(3).to_string())
    return M


def semfeatures(phase, base=OUT, model_dir=None):
    """Semantic feature variation (offline analysis only): Qwen2.5-VL-3B vision-encoder features (mean-pooled merger
    output) per frame; cosine distance to the previous frame per metre (causal) and forward window (oracle)."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    mid = model_dir or "Qwen/Qwen2.5-VL-3B-Instruct"
    proc = AutoProcessor.from_pretrained(mid, local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(mid, torch_dtype=torch.float16,
                                                               local_files_only=True).to("cuda").eval()
    vis = model.visual if hasattr(model, "visual") else model.model.visual
    T = trajs(phase, base)
    rows = []
    for t in T.itertuples():
        F = pd.read_csv(base / t.traj / "frames.csv")
        prev = None
        for r in F.itertuples():
            im = Image.open(ROOT / "data" / r.image).convert("RGB")
            x = proc.image_processor(images=[im], return_tensors="pt")
            with torch.no_grad():
                e = vis(x["pixel_values"].to("cuda", torch.float16), grid_thw=x["image_grid_thw"].to("cuda"))
            if not torch.is_tensor(e):              # transformers >= 5: output object (merger output = pooler)
                e = e.pooler_output if getattr(e, "pooler_output", None) is not None else e.last_hidden_state
            e = e.float().reshape(-1, e.shape[-1]).mean(0)
            e = (e / e.norm()).cpu().numpy()
            d = float(1 - e @ prev) / float(t.step) if prev is not None else np.nan
            rows.append(dict(traj=t.traj, frame=r.frame, s=r.s, semvar_per_m=d))
            prev = e
    M = pd.DataFrame(rows)
    out = []
    for tr, g in M.groupby("traj"):
        g = g.sort_values("s").copy()
        n = int(round(1.0 / float(T.step.iloc[0])))
        g["semvar_causal"] = g.semvar_per_m.rolling(n + 1, min_periods=1).mean()
        g["semvar_oracle"] = g.semvar_per_m[::-1].rolling(n + 1, min_periods=1).mean()[::-1]
        out.append(g)
    M = pd.concat(out)
    M.to_csv(base / f"semfeatures_{phase}.csv", index=False)
    return M


# ------------------------------------------------------------------------------------------------- pilot analysis
PBINS = [4, 8, 16, 32, 64, np.inf]


def frame_table(phase, base=OUT, p_min=NOMINAL[0], f_min=NOMINAL[1]):
    """Per (vlm, frame on the prediction grid, query): prediction, evaluation label, best matching-instance size and
    whether a same-colour distractor of another class (dA / dB of that query) is visible (p >= 4 px)."""
    T, F, G = load_gt(phase, base)
    L = frame_labels(T, F, G, p_min, f_min)
    P = load_pred(phase, base)
    d = G[G.role.isin(["dA", "dB"])].copy()
    d["q"] = d.role.str[-1]
    d["dvis"] = (d.vis_px > 0) & (d.p >= 4)
    dv = d.groupby(["traj", "frame", "q"]).dvis.max().reset_index()
    X = P.merge(L, on=["traj", "frame", "q"]).merge(dv, on=["traj", "frame", "q"], how="left")
    X["dvis"] = X.dvis.fillna(False).astype(bool)
    X = X.merge(T[["traj", "layout", "palette", "distractors", "clutter"]], on="traj")
    X["yes"] = (X.answer == "YES").astype(int)
    return X


def rate(g, lab):
    h = g[g.label == lab]
    k, n = int(h.yes.sum()), len(h)
    lo, hi = O.wilson(k, n)
    return k / n if n else np.nan, lo, hi, n


def analyze(phase, base=OUT):
    X = frame_table(phase, base)
    rows = []
    for key, g in X.groupby(["vlm", "layout", "palette", "distractors", "clutter"]):
        t, tl, th, nt = rate(g, "YES")
        f, fl, fh, nf = rate(g, "NO")
        a, _, _, na = rate(g, "AMB")
        rows.append(dict(zip(["vlm", "layout", "palette", "distractors", "clutter"], key), TPR=t, TPR_lo=tl, TPR_hi=th,
                         n_yes=nt, FPR=f, FPR_lo=fl, FPR_hi=fh, n_no=nf, amb_yes_rate=a, n_amb=na,
                         invalid=(g.answer == "INVALID").mean()))
    C = pd.DataFrame(rows)
    # paired main effects: difference of the level means over the other factors (same layout / frames)
    eff = []
    for v, g in C.groupby("vlm"):
        for fac, (l0, l1) in (("palette", ("sat", "real")), ("distractors", (0, 1)), ("clutter", (0, 1))):
            for m in ("TPR", "FPR"):
                a, b = g[g[fac] == l0][m].mean(), g[g[fac] == l1][m].mean()
                eff.append(dict(vlm=v, factor=fac, metric=m, level0=l0, level1=l1, mean0=a, mean1=b, diff=b - a))
    Ef = pd.DataFrame(eff)
    # false positives on NO frames: with vs without a same-colour other-class distractor in view
    dv = []
    for (v, dvis), g in X[X.label == "NO"].groupby(["vlm", "dvis"]):
        f, fl, fh, n = rate(g, "NO")
        dv.append(dict(vlm=v, distractor_visible=int(dvis), FPR=f, FPR_lo=fl, FPR_hi=fh, n_no=n))
    Dv = pd.DataFrame(dv)
    # TPR vs effective size of the best matching instance (eligible frames), by palette
    Y = X[X.label == "YES"].copy()
    Y["pbin"] = pd.cut(Y.p, PBINS, right=False).astype(str)
    sz = []
    for (v, pal, b), g in Y.groupby(["vlm", "palette", "pbin"]):
        t, tl, th, n = rate(g, "YES")
        sz.append(dict(vlm=v, palette=pal, pbin=b, TPR=t, TPR_lo=tl, TPR_hi=th, n=n, p_med=g.p.median()))
    Sz = pd.DataFrame(sz)
    for name, T_ in (("cells", C), ("effects", Ef), ("distractor_fp", Dv), ("tpr_size", Sz)):
        T_.to_csv(RESULTS / f"obs13seq_{name}_{phase}.csv", index=False)
        print(f"\n== {name}\n" + T_.round(3).to_string(index=False))
    print("\nNOTE: frame-level Wilson intervals treat frames as independent; consecutive frames are correlated, so the"
          " intervals are optimistic. Trajectory-level resampling is used for the replay metrics.")
    return C


# ------------------------------------------------------------------------------- main: environment / exposure metrics
def exposure(phase, base=OUT, window=1.0):
    """Task-relevant interference and observability metrics (ground truth, 0.05 m frames).
    Per frame and query: number of same-query distractors visible (vis_px > 0, p >= 4 px), their summed visible pixel
    area, relative distractor-to-target area (frames where the target is eligible), and causal (trailing) / oracle
    (forward) means over `window` m.  Per trajectory and query: exposure fraction, mean / max count, distinct distractors
    seen, median relative area when co-visible, co-occurrence with eligible target frames, visibility-window statistics,
    event density; joined with the comparison metrics (entropy, SSIM variation, semantic feature variation)."""
    T, F, G = load_gt(phase, base)
    L = frame_labels(T, F, G)
    E = events(T, G, float(T.step.iloc[0]))
    d = G[G.role.isin(["dA", "dB"])].copy()
    d["q"] = d.role.str[-1]
    d = d[(d.vis_px > 0) & (d.p >= 4)]
    dd = d.groupby(["traj", "frame", "q"]).agg(dis_n=("oid", "nunique"), dis_px=("vis_px", "sum")).reset_index()
    tg = G[G.role.isin(["A", "B"])].groupby(["traj", "frame", "role"]).vis_px.max().rename("tgt_px").reset_index()
    X = L.merge(dd, on=["traj", "frame", "q"], how="left").merge(
        tg.rename(columns={"role": "q"}), on=["traj", "frame", "q"], how="left")
    X[["dis_n", "dis_px", "tgt_px"]] = X[["dis_n", "dis_px", "tgt_px"]].fillna(0)
    X["rel_area"] = np.where((X.label == "YES") & (X.dis_n > 0), X.dis_px / X.tgt_px.where(X.tgt_px > 0), np.nan)
    out = []
    n = int(round(window / float(T.step.iloc[0])))
    for _, g in X.groupby(["traj", "q"]):
        g = g.sort_values("s").copy()
        g["dis_n_causal"] = g.dis_n.rolling(n + 1, min_periods=1).mean()
        g["dis_n_oracle"] = g.dis_n[::-1].rolling(n + 1, min_periods=1).mean()[::-1]
        out.append(g)
    X = pd.concat(out)
    X.to_csv(base / f"exposure_{phase}.csv", index=False)
    rows = []
    Ec = E[E.covered == 1]
    for t in T.itertuples():
        for q in ("A", "B"):
            g = X[(X.traj == t.traj) & (X.q == q)]
            e = Ec[(Ec.traj == t.traj) & (Ec.q == q)]
            dq = d[(d.traj == t.traj) & (d.q == q)]
            y = g.label == "YES"
            rows.append(dict(traj=t.traj, q=q, dis_exposure=(g.dis_n > 0).mean(), dis_n_mean=g.dis_n.mean(),
                             dis_n_max=g.dis_n.max(), dis_distinct=dq.oid.nunique(),
                             rel_area_med=g.rel_area.median(), cooccur_frac=(g.dis_n[y] > 0).mean() if y.any() else 0,
                             n_events=len(e), event_density=len(e) / float(t.length),
                             W_mean=e.W.mean(), W_min=e.W.min(), W_max=e.W.max(), elig_frac=y.mean(),
                             amb_frac=(g.label == "AMB").mean()))
    M = pd.DataFrame(rows)
    for f, cols in ((f"envmetrics_{phase}.csv", ["entropy", "dssim_per_m"]), (f"semfeatures_{phase}.csv",
                                                                               ["semvar_per_m"])):
        if (base / f).exists():
            M = M.merge(pd.read_csv(base / f).groupby("traj")[cols].mean().reset_index(), on="traj", how="left")
    M = T[["traj"] + [c for c in FACTORS + ("layout", "clutter") if c in T]].merge(M, on="traj")
    M.to_csv(RESULTS / f"obs13seq_trajmetrics_{phase}.csv", index=False)
    pd.set_option("display.width", 220)
    keys = [c for c in ("window", "density", "interference", "clutter") if c in M]
    print(M.groupby(keys + ["q"])[["dis_exposure", "dis_n_mean", "rel_area_med", "cooccur_frac", "n_events",
                                   "W_mean", "entropy", "dssim_per_m", "semvar_per_m"]
                                  if "semvar_per_m" in M else ["dis_exposure", "n_events", "W_mean"]].mean()
          .round(3).to_string())
    return M


# ----------------------------------------------------------------------------------- main: reference models
def _irls(X, y, ridge=1e-3, it=100):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        mu = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = mu * (1 - mu) + 1e-9
        step = np.linalg.solve(X.T @ (W[:, None] * X) + ridge * np.eye(len(b)), X.T @ (y - mu) - ridge * b)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def _xpos(p, dvis):
    lp = np.log2(np.maximum(p, 1.0))
    return np.c_[np.ones_like(lp), lp, lp ** 2, dvis.astype(float)]


def qmodels(phase, grid=0.1, base=OUT, tag=""):
    """Event detection probability vs interval: empirical (all phases) vs three reference models, on the validation
    split; model parameters come from the calibration split only.
      const_in : constant TPR, r = the event's own grid hit rate (in-sample; the earlier Q_ref)
      const_cal: constant TPR, r = calibration mean TPR of (vlm, query, interference)
      pos_cal  : position-dependent TPR(p, distractor co-visible) = logistic in log2 p (+ quadratic) fitted on the
                 calibration eligible frames; Q = mean over phases of 1 - prod_k (1 - TPR(p_k)) over the sampled frames
                 of the window (independent errors given p).
    Residual Q_emp - Q_pos_cal mixes correlated errors with factors the model omits (viewpoint, visible fraction,
    background, ...): it is not attributed to correlation alone."""
    T, F, G = load_gt(phase, base)
    X = frame_table(phase, base)
    X = X.merge(T[["traj", "split", "interference"]], on="traj", suffixes=("", "_t"))
    ex = pd.read_csv(base / f"exposure_{phase}.csv")[["traj", "frame", "q", "dis_n"]]
    X = X.merge(ex, on=["traj", "frame", "q"], how="left")
    X["dvis2"] = X.dis_n.fillna(0) > 0
    Rp = pd.read_csv(RESULTS / f"obs13seq_replay_{phase}{tag}.csv")
    Rp = Rp[(Rp.p_min == NOMINAL[0]) & (Rp.f_min == NOMINAL[1])]
    E = events(T, G, float(T.step.iloc[0]))
    E = E[E.covered == 1]
    step = float(T.step.iloc[0])
    rows, cal = [], {}
    for (v, q), g in X[(X.label == "YES") & (X.split == "cal")].groupby(["vlm", "q"]):
        cal[(v, q, "b")] = _irls(_xpos(g.p.to_numpy(), g.dvis2.to_numpy()), g.yes.to_numpy(float))
        for i, h in g.groupby("interference"):
            cal[(v, q, "r", int(i))] = h.yes.mean()
    for r in Rp[Rp.split == "val"].itertuples():
        evs = E[(E.traj == r.traj) & (E.q == r.q)].sort_values("s0")
        emp = [float(x) for x in str(r.event_det_prob).split(";")] if isinstance(r.event_det_prob, str) else []
        Xg = X[(X.vlm == r.vlm) & (X.traj == r.traj) & (X.q == r.q)].set_index("frame")
        b = cal.get((r.vlm, r.q, "b"))
        rc = cal.get((r.vlm, r.q, "r", int(r.interference)))
        k = int(round(r.ds / grid))
        for e, pe in zip(evs.itertuples(), emp):
            fr = Xg[(Xg.s >= e.s0 - 1e-6) & (Xg.s <= e.s1 + 1e-6)]
            r_in = fr.yes.mean() if len(fr) else np.nan
            tp = 1 / (1 + np.exp(-_xpos(fr.p.to_numpy(), fr.dvis2.to_numpy()) @ b)) if b is not None else None
            gi = np.round(fr.s.to_numpy() / grid).astype(int)
            qp = np.mean([1 - np.prod(1 - tp[gi % k == ph]) for ph in range(k)]) if tp is not None and len(fr) \
                else np.nan
            rows.append(dict(vlm=r.vlm, traj=r.traj, q=r.q, window=r.window, density=r.density,
                             interference=r.interference, clutter=r.clutter, ds=r.ds, event=e.event, W=e.W,
                             r_in=r_in, r_cal=rc, Q_emp=pe, Q_const_in=q_ref(r_in, e.W, r.ds),
                             Q_const_cal=q_ref(rc, e.W, r.ds) if rc is not None else np.nan, Q_pos_cal=qp))
    Q = pd.DataFrame(rows)
    Q.to_csv(RESULTS / f"obs13seq_qmodels_{phase}{tag}.csv", index=False)
    S = []
    for key, g in Q.groupby(["vlm", "window", "interference"]):
        for m in ("Q_const_in", "Q_const_cal", "Q_pos_cal"):
            dlt = g.Q_emp - g[m]
            S.append(dict(zip(["vlm", "window", "interference"], key), model=m, bias=dlt.mean(),
                          mae=dlt.abs().mean(), n_event_ds=len(g)))
    S = pd.DataFrame(S)
    S.to_csv(RESULTS / f"obs13seq_qmodels_summary_{phase}{tag}.csv", index=False)
    print(S.pivot_table(index=["vlm", "window", "interference"], columns="model", values="mae").round(3).to_string())
    return Q


# ----------------------------------------------------------------------------------- main: semantic QoS summary
QOS = [(0.9, 0.05), (0.9, 0.1), (0.8, 0.1), (0.95, 0.05)]       # (event recall >=, task-level FPR <=)


def summarize(phase, base=OUT, tag="", n_boot=2000, seed=0):
    """Per (vlm, query, window, density, interference, clutter, split) and interval: trajectory-level means of event
    recall, mission success, task FPR, missed events / m, calls / m, delay, never-detected fraction, with bootstrap
    intervals over independent layouts (whole trajectories resampled; phases are not samples).  Feasible interval set
    per QoS requirement = every ds whose mean recall and FPR both meet it (listed explicitly; may be empty,
    non-contiguous, or exclude the smallest ds); 'robust' = bootstrap lower recall bound and upper FPR bound meet it."""
    Rp = pd.read_csv(RESULTS / f"obs13seq_replay_{phase}{tag}.csv")
    Rp = Rp[(Rp.p_min == NOMINAL[0]) & (Rp.f_min == NOMINAL[1])]
    rng = np.random.default_rng(seed)
    keys = ["vlm", "q", "window", "density", "interference", "clutter", "split"]
    mets = ["recall", "mission", "mission_recall", "fpr", "missed_per_m", "calls_per_m", "fp_per_m", "delay_mean",
            "never_detected_frac"]
    rows = []
    for key, g in Rp.groupby(keys + ["ds"]):
        lays = g.layout.unique()
        rec = dict(zip(keys + ["ds"], key), n_layouts=len(lays), **{m: g[m].mean() for m in mets})
        if len(lays) > 1:
            gl = g.set_index("layout")
            bs = np.array([[gl.loc[rng.choice(lays, len(lays))][m].mean() for m in ("recall", "fpr", "mission")]
                           for _ in range(n_boot)])
            lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
            rec.update(recall_lo=lo[0], recall_hi=hi[0], fpr_lo=lo[1], fpr_hi=hi[1], mission_lo=lo[2],
                       mission_hi=hi[2])
        rows.append(rec)
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS / f"obs13seq_summary_{phase}{tag}.csv", index=False)
    fe = []
    for key, g in S.groupby(keys):
        g = g.sort_values("ds")
        for rmin, fmax in QOS:
            ok = g[(g.recall >= rmin) & (g.fpr.fillna(0) <= fmax)].ds.tolist()
            rob = g[(g.get("recall_lo", g.recall) >= rmin) & (g.get("fpr_hi", g.fpr).fillna(0) <= fmax)].ds.tolist()
            fe.append(dict(zip(keys, key), recall_min=rmin, fpr_max=fmax, feasible=",".join(f"{d:g}" for d in ok),
                           max_feasible=max(ok) if ok else np.nan, none_feasible=int(not ok),
                           contiguous_from_min=int(ok == g.ds.tolist()[:len(ok)]) if ok else 0,
                           robust=",".join(f"{d:g}" for d in rob), fpr_min_any_ds=g.fpr.min(),
                           recall_at_min_ds=g.recall.iloc[0]))
    Fe = pd.DataFrame(fe)
    Fe.to_csv(RESULTS / f"obs13seq_feasible_{phase}{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    show = Fe[(Fe.recall_min == 0.9) & (Fe.fpr_max == 0.1)]
    print(show[keys + ["feasible", "max_feasible", "none_feasible", "robust"]].to_string(index=False))
    return S, Fe


# ----------------------------------------------------------------------------------------------- design vs render
def check_events(phase, base=OUT):
    """Rendered ground truth vs design: events per query = designed density, each designed window matched by one
    rendered event (overlap in s), W_rendered vs W_design, same-query overlaps, and identical events (s0, s1) with and
    without interference / clutter on the same layout (factor independence)."""
    T, F, G = load_gt(phase, base)
    E = events(T, G, float(T.step.iloc[0]))
    D = pd.read_csv(base / f"events_design_{phase}.csv")
    Ec = E[E.covered == 1].merge(T[["traj", "layout", "interference", "clutter"]], on="traj")
    rows = []
    for t in T.itertuples():
        for q in ("A", "B"):
            d = D[(D.layout == t.layout) & (D.q == q)]
            e = Ec[(Ec.traj == t.traj) & (Ec.q == q)]
            for r in d.itertuples():
                m = e[(e.s0 <= r.w1) & (e.s1 >= r.w0)]
                rows.append(dict(traj=t.traj, layout=t.layout, q=q, j=r.j, W_design=r.W_design, matched=len(m),
                                 W_rendered=m.W.sum() if len(m) else 0.0, s0=m.s0.min() if len(m) else np.nan,
                                 s1=m.s1.max() if len(m) else np.nan, w0=r.w0, w1=r.w1))
            rows.append(dict(traj=t.traj, layout=t.layout, q=q, j=-1, n_design=len(d), n_rendered=len(e),
                             overlaps=int(e.overlap.sum()), uncovered=int((E[(E.traj == t.traj) & (E.q == q)]
                                                                          .covered == 0).sum())))
    C = pd.DataFrame(rows)
    ev = C[C.j >= 0]
    tot = C[C.j < 0]
    print("per-trajectory counts:\n" + tot[["traj", "q", "n_design", "n_rendered", "overlaps", "uncovered"]]
          .to_string(index=False))
    print("\nwindow match: matched==1 for", int((ev.matched == 1).sum()), "/", len(ev),
          "; W_rendered / W_design median", round((ev.W_rendered / ev.W_design).median(), 2),
          "range", round((ev.W_rendered / ev.W_design).min(), 2), "-", round((ev.W_rendered / ev.W_design).max(), 2))
    same = []
    for (lay, q), g in Ec.groupby(["layout", "q"]):
        sig = g.groupby("traj").apply(lambda h: tuple(np.round(np.sort(h.s0.to_numpy()), 2)) +
                                      tuple(np.round(np.sort(h.s1.to_numpy()), 2)))
        same.append(dict(layout=lay, q=q, n_traj=len(sig), identical=int(sig.nunique() == 1)))
    S = pd.DataFrame(same)
    print("\nidentical events across interference / clutter conditions:", int(S.identical.sum()), "/", len(S))
    if (S.identical == 0).any():
        print(S[S.identical == 0].to_string(index=False))
    C.to_csv(RESULTS / f"obs13seq_eventcheck_{phase}.csv", index=False)
    return C, S


# ----------------------------------------------------------------------------------------------- human review pack
def review_pack(phase, per_kind=8, seed=5, base=OUT):
    """Representative frames for human review before the full inference run: positive (target eligible), negative (no
    matching instance visible, no distractor), distractor (no target, same-colour other-class distractor visible),
    ambiguous (target visible but below the eligibility thresholds).  Copies each frame plus a copy with the ground-truth
    boxes drawn (green = target of the query, orange = its distractors) to human_review_<phase>/ and writes a sheet
    whose human columns are left blank (never filled by Claude)."""
    from PIL import Image, ImageDraw
    T, F, G = load_gt(phase, base)
    L = frame_labels(T, F, G)
    ex = pd.read_csv(base / f"exposure_{phase}.csv")[["traj", "frame", "q", "dis_n"]]
    L = L.merge(ex, on=["traj", "frame", "q"], how="left").merge(F[["traj", "frame", "image"]], on=["traj", "frame"])
    L = L.merge(T[["traj", "qA_colour", "qA_noun", "qB_colour", "qB_noun", "interference"]], on="traj")
    rng = np.random.default_rng(seed)
    kinds = {"positive": (L.label == "YES"), "negative": (L.label == "NO") & (L.dis_n == 0),
             "distractor": (L.label == "NO") & (L.dis_n > 0), "ambiguous": (L.label == "AMB")}
    od = base / f"human_review_{phase}"
    (od / "img").mkdir(parents=True, exist_ok=True)
    rows = []
    for kind, m in kinds.items():
        for q in ("A", "B"):
            c = L[m & (L.q == q)]
            if c.empty:
                continue
            pick = c.iloc[rng.choice(len(c), min(per_kind // 2, len(c)), replace=False)]
            for r in pick.itertuples():
                qtxt = f"{getattr(r, f'q{q}_colour')} {getattr(r, f'q{q}_noun')}"
                name = f"{kind}_{r.traj}_f{r.frame:04d}_{q}"
                im = Image.open(ROOT / "data" / r.image).convert("RGB")
                im.save(od / "img" / f"{name}.png")
                dr = ImageDraw.Draw(im)
                g = G[(G.traj == r.traj) & (G.frame == r.frame) & (G.role.isin([q, "d" + q])) & (G.vis_px > 0)]
                for o in g.itertuples():
                    if pd.notna(o.bbox_x0) and o.bbox_x0 != "":
                        dr.rectangle([float(o.bbox_x0), float(o.bbox_y0), float(o.bbox_x1), float(o.bbox_y1)],
                                     outline=(0, 255, 0) if o.role == q else (255, 140, 0), width=2)
                im.save(od / "img" / f"{name}_gt.png")
                rows.append(dict(item=name, kind=kind, query=qtxt, gt_label=r.label, target_p=round(r.p, 1),
                                 target_vis_frac=round(r.vis_frac, 2), distractors_visible=int(r.dis_n or 0),
                                 image=f"img/{name}.png", image_gt_boxes=f"img/{name}_gt.png",
                                 human_answer_yes_no="", human_target_category_ok="", human_target_colour_ok="",
                                 human_distractor_clearly_other_category="", human_gt_label_ok="", notes=""))
    sheet = od / "human_review_sheet.csv"
    if sheet.exists():
        print("sheet exists - not overwritten:", sheet)
        sheet = od / "human_review_sheet_new.csv"
    pd.DataFrame(rows).to_csv(sheet, index=False)
    print(len(rows), "items ->", sheet)


def review_diag(phase, base=OUT, half=6, strip=4):
    """Per review item: ground truth of the queried target(s) over frames +-half (in_fov / proj_p = semantic existence
    in the crop, vis_px raw = geometric visibility (raw 1280x720 pixel count recovered from the 448-scaled value: vis_px /
    SC^2, exact to < 0.05 px), p, vis_frac, eligibility, label), a strip of frames +-strip with GT boxes, and
    seg_frames.csv (item frame +-2) for the mask re-render (obs13_seq_render.py --seg-frames ... --out .../masks).
    Writes only into human_review_<phase>/diag/; the sheets and the ground truth are not modified."""
    from PIL import Image, ImageDraw
    sc = 448 / 960
    rv = base / f"human_review_{phase}"
    R = pd.read_csv(rv / "human_review_sheet.csv")
    T, F, G = load_gt(phase, base)
    L = frame_labels(T, F, G)
    od = rv / "diag"
    od.mkdir(exist_ok=True)
    seg, tabs = [], []
    for r in R.itertuples():
        kind, rest = r.item.split("_", 1)
        tr, fr, q = re.match(r"(.*)_f(\d+)_([AB])$", rest).groups()
        fr = int(fr)
        g = G[(G.traj == tr) & (G.role == q) & (G.frame.between(fr - half, fr + half))].copy()
        g["vis_px_raw"] = (g.vis_px / sc ** 2).round(1)
        g["unocc_px_raw"] = (g.unocc_px / sc ** 2).round(1)
        g["elig"] = (g.vis_px > 0) & (g.p >= NOMINAL[0]) & (g.vis_frac >= NOMINAL[1])
        lab = L[(L.traj == tr) & (L.q == q)].set_index("frame").label
        g["frame_label"] = g.frame.map(lab)
        g.insert(0, "item", r.item)
        g["is_item_frame"] = (g.frame == fr).astype(int)
        tabs.append(g[["item", "frame", "is_item_frame", "s", "oid", "in_fov", "proj_p", "vis_px_raw", "unocc_px_raw",
                       "p", "vis_frac", "truncated", "elig", "frame_label"]])
        seg += [dict(traj=tr, frame=f) for f in range(max(fr - 2, 0), fr + 3)]
        ims = []
        for f in range(fr - strip, fr + strip + 1):
            pth = ROOT / "data" / f"obs13seq/{tr}/img/f{f:04d}.png"
            if not pth.exists():
                continue
            im = Image.open(pth).convert("RGB")
            dr = ImageDraw.Draw(im)
            for o in G[(G.traj == tr) & (G.frame == f) & (G.role == q) & (G.vis_px > 0)].itertuples():
                dr.rectangle([float(o.bbox_x0), float(o.bbox_y0), float(o.bbox_x1), float(o.bbox_y1)],
                             outline=(0, 255, 0) if f != fr else (255, 0, 255), width=2)
            dr.rectangle([0, 0, 200, 14], fill=(0, 0, 0))
            dr.text((3, 2), f"f{f} {lab.get(f, 'NO')}", fill=(255, 255, 255))
            ims.append(im.resize((224, 168)))
        sh = Image.new("RGB", (224 * len(ims), 168))
        for k, im in enumerate(ims):
            sh.paste(im, (224 * k, 0))
        sh.save(od / f"{r.item}_strip.jpg", quality=90)
    pd.concat(tabs).to_csv(od / "neighbourhood_gt.csv", index=False)
    pd.DataFrame(seg).drop_duplicates().to_csv(od / "seg_frames.csv", index=False)
    print(len(R), "items ->", od)


def integrity(phase, base=OUT):
    """Data-integrity gate before full inference.  Returns True only if every designed trajectory is rendered and
    complete (done marker, frame count, readable 448x336 images, GT rows = frames x tracked objects, no missing key
    values, corridor found) and the rendered events match the design (counts, every window matched, no same-query
    overlap, identical events across interference / clutter conditions).  Report -> results/obs13seq_integrity_*.txt"""
    from PIL import Image
    Td = pd.read_csv(base / f"trajectories_{phase}.csv")
    Ob = pd.read_csv(base / f"objects_{phase}.csv")
    msg, ok = [], True

    def bad(s):
        nonlocal ok
        ok = False
        msg.append("FAIL " + s)
    for t in Td.itertuples():
        d = base / t.traj
        n = int(round(t.length / t.step)) + 1
        if not (d / "done").exists():
            bad(f"{t.traj}: not done")
            continue
        F = pd.read_csv(d / "frames.csv")
        G = pd.read_csv(d / "objects_gt.csv")
        ntr = int(Ob[(Ob.traj == t.traj) & Ob.role.isin(["A", "B", "dA", "dB"])].shape[0])
        if len(F) != n or F.frame.tolist() != list(range(n)):
            bad(f"{t.traj}: frames {len(F)} != {n}")
        if len(G) != n * ntr:
            bad(f"{t.traj}: GT rows {len(G)} != {n}x{ntr}")
        if G[["vis_px", "p", "vis_frac", "in_fov", "unocc_px"]].isna().any().any():
            bad(f"{t.traj}: missing GT values")
        for f in F.image:
            try:
                with Image.open(ROOT / "data" / f) as im:
                    if im.size != (448, 336):
                        bad(f"{f}: size {im.size}")
            except Exception as e:                     # noqa: BLE001
                bad(f"{f}: {e}")
        meta = json.load(open(d / "meta.json"))
        if meta.get("corridor", {}).get("x") is None:
            bad(f"{t.traj}: no corridor")
    if ok:
        C, S = check_events(phase, base)
        ev, tot = C[C.j >= 0], C[C.j < 0]
        if (tot.n_design != tot.n_rendered).any():
            bad("event counts differ from design: " + ",".join(tot[tot.n_design != tot.n_rendered].traj))
        if (ev.matched != 1).any():
            bad(f"{int((ev.matched != 1).sum())} designed windows not matched by exactly one event")
        if tot.overlaps.sum() > 0:
            bad(f"{int(tot.overlaps.sum())} same-query overlapping events")
        if (S.identical == 0).any():
            bad("events differ across interference / clutter: " + ",".join(S[S.identical == 0].layout))
        msg.append(f"events: {int(tot.n_rendered.sum())} rendered; W_rendered/W_design median "
                   f"{(ev.W_rendered / ev.W_design).median():.2f} range {(ev.W_rendered / ev.W_design).min():.2f}-"
                   f"{(ev.W_rendered / ev.W_design).max():.2f}")
    msg.insert(0, f"{phase}: {len(Td)} trajectories designed; integrity {'PASS' if ok else 'FAIL'}")
    (RESULTS / f"obs13seq_integrity_{phase}.txt").write_text("\n".join(msg) + "\n")
    print("\n".join(msg))
    return ok


def import_review(phase, src, source="ai_assisted", base=OUT):
    """Import an external review sheet verbatim (never overwriting; the original sheet and the ground truth stay
    unchanged) and write review_records_<phase>.csv: generated sheet + every imported review with columns prefixed by
    its source ('ai_assisted' = AI-assisted visual review; 'researcher' = independent human review).  The two sources
    are kept in separate columns and never merged into one label."""
    import shutil
    rv = base / f"human_review_{phase}"
    dst = rv / f"{source}_review_sheet_{phase}.csv"
    if dst.exists():
        dst = rv / f"{source}_review_sheet_{phase}_{pd.Timestamp.now():%Y%m%d%H%M%S}.csv"
    shutil.copy2(src, dst)
    base_sheet = pd.read_csv(rv / "human_review_sheet.csv")
    out = base_sheet[["item", "kind", "query", "gt_label", "target_p", "target_vis_frac", "distractors_visible"]]
    for f in sorted(rv.glob("*_review_sheet_*.csv")):
        srcname = f.name.split("_review_sheet_")[0]
        if srcname not in ("ai_assisted", "researcher"):
            continue                                   # e.g. the user's original download, kept as is
        S = pd.read_csv(f)
        keep = [c for c in S.columns if c not in out.columns or c == "item"]
        # sheet columns are named human_* (template); the record name carries the real source instead
        S = S[keep].rename(columns={c: f"{srcname}__{c.removeprefix('human_')}" for c in keep if c != "item"})
        S.insert(1, f"{srcname}__file", f.name)
        out = out.merge(S, on="item", how="left")
    out.to_csv(rv / f"review_records_{phase}.csv", index=False)
    print("imported", src, "->", dst, "; records:", rv / f"review_records_{phase}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["design", "prepare", "envmetrics", "semfeatures", "replay", "analyze",
                                     "design_screen", "prepare_screen", "analyze_screen", "design_main", "exposure", "qmodels",
                                     "summarize", "review_pack", "check_events",
                                     "review_diag", "integrity", "design_heldout"])
    ap.add_argument("--phase", default="seqpilot")
    ap.add_argument("--grid", type=float, default=0.2)
    a = ap.parse_args()
    if a.step.endswith("_screen"):
        {"design_screen": design_screen, "prepare_screen": prepare_screen,
         "analyze_screen": analyze_screen}[a.step]("screen")
    elif a.step == "integrity":
        sys.exit(0 if integrity(a.phase) else 1)
    elif a.step == "review_diag":
        review_diag(a.phase)
    elif a.step == "check_events":
        check_events(a.phase)
    elif a.step == "review_pack":
        review_pack(a.phase)
    elif a.step == "exposure":
        exposure(a.phase)
    elif a.step == "qmodels":
        qmodels(a.phase, a.grid)
    elif a.step == "summarize":
        summarize(a.phase)
    elif a.step == "design_heldout":
        design_heldout(a.phase)
    elif a.step == "design_main":
        design_main(a.phase)
    elif a.step == "design":
        design(a.phase)
    elif a.step == "prepare":
        prepare(a.phase, a.grid)
    elif a.step == "envmetrics":
        envmetrics(a.phase)
    elif a.step == "semfeatures":
        semfeatures(a.phase)
    elif a.step == "replay":
        replay(a.phase, a.grid)
    elif a.step == "analyze":
        analyze(a.phase)
