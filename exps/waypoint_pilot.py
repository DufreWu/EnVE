r"""Small independent validation pilot for the waypoint QoS study: warehouse junction decisions rendered by a
generator that shares no code with the synthetic probes the accuracy model is fitted on (exps/probes.py ->
data/vlm_accuracy_*.csv). SYNTHETIC RENDERS, not real-world images; used only to check whether the provisional
accuracy model (methods/sign_accuracy.py) is optimistic, never to fit it.

Scene: pinhole camera (HFOV 90 deg = env_hil/scenarios/waypoint_sites.yaml camera, 1344 x 1008 base image,
f = 672 px, height 1.5 m) looking down a warehouse aisle; at distance d an overhead gantry carries three sign
boards (LEFT / MIDDLE / RIGHT corridor, arrow + 1 or 2 aisle codes each, text cap height h metres, fronto-
parallel, so its cap height in the base image is f h / d px). Racks with box labels line both sides
(perspective, labels shrink with depth). Optics / sensor: Gaussian blur, a lighting gradient, sensor noise.
Factors (32 events, seeded): d in {3, 5, 8, 12} m x distractor level {low, high} x codes per board {1, 2} x 2
replicates. h is drawn from the warehouse sign_text_h range [0.25, 0.60] m, capped so the gantry fits the view.
    low distractors   board codes differ from the target in letter and number; few rack labels
    high distractors  board codes differ from the target in one character (C14 vs C41 / G14 / C17); many rack
                      labels, some sharing the target's letter
Question: which corridor leads to aisle <code>: LEFT, MIDDLE or RIGHT (chance 1/3; target position balanced).
Visual-dependence controls (448 level): blank (uniform grey) and shuffled (the image of another event, fixed
seeded derangement, scored against the event's own answer).

  python exps/waypoint_pilot.py prepare     -> data/waypoint_pilot/<id>.png, data/waypoint_pilot/manifest.csv,
                                               data/waypoint_pilot/vlm_manifest.csv (levels 224-672),
                                               data/waypoint_pilot/control_manifest.csv (blank / shuffled, 448)
  (Jetson, serial)
    sudo -E python3 exps/vlm_accuracy.py --vlm <vlm> --mode render --manifest data/waypoint_pilot/vlm_manifest.csv \
         --tag wppilot --power
    sudo -E python3 exps/vlm_accuracy.py --vlm <vlm> --mode render --manifest data/waypoint_pilot/control_manifest.csv \
         --tag wppilot_ctrl --levels 448
    (outputs data/phase5b/raw_wppilot_<vlm>.csv, raw_wppilot_ctrl_<vlm>.csv; copied to data/waypoint_pilot/)
  python exps/waypoint_pilot.py analyze     -> results/waypoint_pilot_raw.csv, results/waypoint_pilot_summary.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.paths import DATA, RESULTS  # noqa: E402

OUT = DATA / "waypoint_pilot"
W0, H0 = 1344, 1008
F = W0 / 2 / np.tan(np.radians(90) / 2)             # 672 px
CAM_H = 1.5
SIGN_Y = 3.2                                         # sign centre height [m]
LEVELS = (224, 336, 448, 672)
SLOTS = ("LEFT", "MIDDLE", "RIGHT")
FONT = "/usr/share/fonts/truetype/crosextra/Carlito-Bold.ttf"
LETTERS = "ABCDEFGHKLMNPRSTUVWXYZ"
SEED = 20261206
PROMPT = ("You are a warehouse robot at a junction. Your destination is aisle {code}. The hanging signs show which "
          "aisles are down the LEFT, MIDDLE and RIGHT corridors. Which corridor leads to aisle {code}? "
          "Answer with LEFT, MIDDLE, or RIGHT.")


def font_px(cap_px):
    """Font size whose capital / digit height is cap_px pixels (measured on 'H0')."""
    f = ImageFont.truetype(FONT, 200)
    b = f.getbbox("H0")
    return 200 * cap_px / (b[3] - b[1])


def proj(X, Y, Z):
    """World (X right, Y up, Z forward; camera at (0, CAM_H, 0)) -> base-image pixel."""
    return W0 / 2 + F * X / Z, H0 / 2 - F * (Y - CAM_H) / Z


def codes(rng, target, level, n):
    """Codes of the two other boards (n per board) and the target board's extra codes."""
    L, num = target[0], int(target[1:])

    def near():
        k = int(rng.integers(3))
        if k == 0:
            return target[0] + target[2] + target[1] if target[1] != target[2] else L + f"{(num + 27) % 90 + 10}"
        if k == 1:
            return str(rng.choice([c for c in LETTERS if c != L])) + target[1:]
        return L + target[1] + str((int(target[2]) + int(rng.integers(1, 9))) % 10)

    def far():
        return str(rng.choice([c for c in LETTERS if c != L])) + f"{int(rng.integers(10, 99))}"

    used = {target}
    out = []
    for _ in range(2 * n + (n - 1)):
        while True:
            c = near() if level == "high" else far()
            if c not in used and c[1:].isdigit() and len(c) == 3:
                break
        used.add(c)
        out.append(c)
    return out[:n], out[n:2 * n], out[2 * n:]


def board(d, code_lines, arrow, cap_px, ss=4):
    """Sign board image (supersampled) for the given cap height in base pixels."""
    fs = font_px(cap_px * ss)
    fnt = ImageFont.truetype(FONT, max(4, int(round(fs))))
    tw = max(int(fnt.getlength(c)) for c in code_lines)
    lh = int(cap_px * ss * 1.6)
    aw = int(cap_px * ss * 1.4)
    pad = int(cap_px * ss * 0.5)
    w, h = pad * 3 + aw + tw, pad * 2 + lh * len(code_lines)
    im = Image.new("RGB", (w, h), (18, 70, 140))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, w - 1, h - 1], outline=(240, 240, 240), width=max(1, ss))
    cx, cy, s = pad + aw // 2, h // 2, aw // 2
    pts = {"LEFT": [(cx - s, cy), (cx, cy - s), (cx, cy - s // 2), (cx + s, cy - s // 2), (cx + s, cy + s // 2),
                    (cx, cy + s // 2), (cx, cy + s)],
           "RIGHT": [(cx + s, cy), (cx, cy - s), (cx, cy - s // 2), (cx - s, cy - s // 2), (cx - s, cy + s // 2),
                     (cx, cy + s // 2), (cx, cy + s)],
           "MIDDLE": [(cx, cy - s), (cx + s, cy), (cx + s // 2, cy), (cx + s // 2, cy + s), (cx - s // 2, cy + s),
                      (cx - s // 2, cy), (cx - s, cy)]}[arrow]
    dr.polygon(pts, fill=(245, 245, 245))
    for i, c in enumerate(code_lines):
        dr.text((pad * 2 + aw, pad + lh * i + lh // 2), c, font=fnt, fill=(250, 250, 250), anchor="lm")
    return im


def render(ev, rng):
    d, h = ev["distance_m"], ev["text_h_m"]
    im = Image.new("RGB", (W0, H0), (0, 0, 0))
    dr = ImageDraw.Draw(im)
    # ceiling / floor / far wall
    zf = d + 14.0
    dr.rectangle([0, 0, W0, H0 // 2], fill=tuple(int(v) for v in rng.integers(150, 185, 3)))
    dr.rectangle([0, H0 // 2, W0, H0], fill=tuple(int(v) for v in rng.integers(105, 135, 3)))
    # racks on both sides: X = +-2.2 m, from z = 1 to the junction and beyond, shelves every 0.9 m, labels
    n_lab = {"low": 10, "high": 34}[ev["distractor"]]
    for side in (-1, 1):
        X = side * 2.2
        z0, z1 = 1.0, zf
        poly = [proj(X, 0, z0), proj(X, 4.0, z0), proj(X, 4.0, z1), proj(X, 0, z1)]
        dr.polygon(poly, fill=(62, 82, 118) if side < 0 else (68, 88, 122))
        for yb in np.arange(0.4, 4.0, 0.9):
            dr.line([proj(X, yb, z0), proj(X, yb, z1)], fill=(230, 120, 30), width=3)
        for zb in np.arange(z0, z1, 2.7):
            dr.line([proj(X, 0, zb), proj(X, 4.0, zb)], fill=(40, 50, 70), width=max(1, int(F * 0.08 / zb)))
        for _ in range(n_lab // 2):                   # box labels: small white tags with codes
            z = float(rng.uniform(1.5, d + 6))
            y = float(rng.choice(np.arange(0.55, 3.8, 0.9))) + 0.05
            if ev["distractor"] == "high" and rng.random() < 0.5:
                c = ev["target"][0] + f"{int(rng.integers(10, 99))}"
            else:
                c = str(rng.choice(list(LETTERS))) + f"{int(rng.integers(10, 99))}"
            if c == ev["target"]:
                continue
            x, yy = proj(X, y, z)
            cap = F * 0.07 / z
            if cap < 1.5:
                continue
            fnt = ImageFont.truetype(FONT, max(3, int(round(font_px(cap)))))
            tw = fnt.getlength(c)
            x = x - side * (tw / 2 + 4)
            dr.rectangle([x - tw / 2 - cap * .3, yy - cap, x + tw / 2 + cap * .3, yy + cap * .6], fill=(235, 235, 225))
            dr.text((x, yy - cap * .2), c, font=fnt, fill=(20, 20, 20), anchor="mm")
    # gantry at depth d
    gl, gr = proj(-2.2, SIGN_Y + 0.9 * h * 2, d), proj(2.2, SIGN_Y + 0.9 * h * 2, d)
    dr.line([gl, gr], fill=(70, 70, 70), width=max(2, int(F * 0.08 / d)))
    cap_px = F * h / d
    gap = F * 0.4 * h / d
    boards = [board(d, ev[f"codes_{s.lower()}"].split(), s, cap_px) for s in SLOTS]
    bw = [b.width / 4 for b in boards]
    total = sum(bw) + 2 * gap
    x = W0 / 2 - total / 2
    _, yc = proj(0, SIGN_Y, d)
    for b, w in zip(boards, bw):
        hh = b.height / 4
        sm = b.resize((max(1, int(round(w))), max(1, int(round(hh)))), Image.LANCZOS)
        im.paste(sm, (int(round(x)), int(round(yc - hh / 2))))
        dr.line([(x + w / 2, yc - hh / 2), (x + w / 2, gl[1])], fill=(70, 70, 70), width=max(1, int(F * 0.02 / d)))
        x += w + gap
    # optics and sensor: blur, lighting gradient, noise
    im = im.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.6, 1.0))))
    a = np.asarray(im).astype(float)
    g = np.linspace(float(rng.uniform(0.8, 1.0)), float(rng.uniform(0.9, 1.1)), W0)[None, :, None]
    a = a * g + rng.normal(0, 4.0, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), float(total)


def prepare():
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, k = [], 0
    for rep in range(2):
        for d in (3.0, 5.0, 8.0, 12.0):
            for lev in ("low", "high"):
                for n in (1, 2):
                    h = float(rng.uniform(0.25, 0.60))
                    # the gantry (about 3 boards x (n chars + arrow + pads) ~ 13 h wide) must fit 80 % of the view
                    h = min(h, 0.8 * 2 * d / 13.0)
                    target = str(rng.choice(list(LETTERS))) + f"{int(rng.integers(10, 99))}"
                    while target[1] == target[2]:
                        target = str(rng.choice(list(LETTERS))) + f"{int(rng.integers(10, 99))}"
                    pos = SLOTS[k % 3]
                    o1, o2, extra = codes(rng, target, lev, n)
                    tcodes = sorted([target] + extra)
                    others = [s for s in SLOTS if s != pos]
                    ev = dict(event_id=f"wp{k:02d}", rep=rep, distance_m=d, distractor=lev, codes_per_board=n,
                              text_h_m=round(h, 3), target=target, label=pos,
                              **{f"codes_{pos.lower()}": " ".join(tcodes), f"codes_{others[0].lower()}": " ".join(o1),
                                 f"codes_{others[1].lower()}": " ".join(o2)})
                    im, gw = render(ev, rng)
                    im.save(OUT / f"{ev['event_id']}.png")
                    ev["cap_px_base"] = round(F * h / d, 3)
                    ev["gantry_px_base"] = round(gw, 1)
                    for W in LEVELS:
                        ev[f"cap_px_{W}"] = round(F * h / d * W / W0, 3)
                    ev["n_labels"] = 3 * n
                    rows.append(ev)
                    k += 1
    M = pd.DataFrame(rows)
    M.to_csv(OUT / "manifest.csv", index=False)
    V = pd.DataFrame(dict(render_id=M.event_id, image=[f"waypoint_pilot/{i}.png" for i in M.event_id],
                          prompt=[PROMPT.format(code=c) for c in M.target], label=M.label))
    V.to_csv(OUT / "vlm_manifest.csv", index=False)
    grey = Image.new("RGB", (W0, H0), (128, 128, 128))
    grey.save(OUT / "blank.png")
    perm = np.roll(np.arange(len(M)), 1 + int(np.random.default_rng(SEED + 1).integers(len(M) - 1)))
    C = pd.concat([
        pd.DataFrame(dict(render_id=[f"{i}__blank" for i in M.event_id], image="waypoint_pilot/blank.png",
                          prompt=V.prompt, label=M.label)),
        pd.DataFrame(dict(render_id=[f"{i}__shuffled" for i in M.event_id],
                          image=[f"waypoint_pilot/{M.event_id[j]}.png" for j in perm], prompt=V.prompt, label=M.label,
                          image_from=list(M.event_id[perm])))])
    C.to_csv(OUT / "control_manifest.csv", index=False)
    print(M[["event_id", "distance_m", "distractor", "codes_per_board", "text_h_m", "target", "label", "cap_px_224",
             "cap_px_672"]].to_string(index=False))
    print(f"labels {M.label.value_counts().to_dict()}; shuffled donors with the same answer: "
          f"{int((M.label.values == M.label.values[perm]).sum())}")


def parse(text):
    t = str(text).upper()
    hits = [(t.find(o), o) for o in SLOTS if o in t]
    return min(hits)[1] if hits else "INVALID"


def analyze():
    """Pilot accuracy per level / factor and the provisional model's prediction for the same queries."""
    from methods.sign_accuracy import SignModel
    M = pd.read_csv(OUT / "manifest.csv").set_index("event_id")
    rows = []
    for vlm in ("qwen25vl3b", "qwen3vl4b"):
        for tag in ("wppilot", "wppilot_ctrl"):
            p = OUT / f"raw_{tag}_{vlm}.csv"
            if not p.exists():
                print("missing", p)
                continue
            R = pd.read_csv(p, keep_default_na=False, na_values=[""])
            for r in R.itertuples():
                eid, cond = (r.id.split("__") + ["image"])[:2]
                m = M.loc[eid]
                pred = parse(r.text) if r.status == "ok" else "INVALID"
                rows.append(dict(vlm=vlm, event_id=eid, condition=cond if tag == "wppilot_ctrl" else f"res{r.level}",
                                 level=int(r.level), distance_m=m.distance_m, distractor=m.distractor,
                                 codes_per_board=m.codes_per_board, n_labels=m.n_labels, text_h_m=m.text_h_m,
                                 cap_px=m.cap_px_base * int(r.level) / W0, label=m.label, pred=pred,
                                 correct=int(pred == m.label), text=r.text, status=r.status, t_ms=r.t_ms))
    D = pd.DataFrame(rows)
    for variant in ("nominal", "conservative"):
        for fam in ("insp", "vln"):
            mods = {v: SignModel(v, fam, variant) for v in D.vlm.unique()}
            D[f"pred_r_{fam}_{variant}"] = [mods[r.vlm].r(r.cap_px, r.n_labels) if r.condition.startswith("res")
                                            else np.nan for r in D.itertuples()]
    D["r_obs"] = (D.correct - 1 / 3) / (2 / 3)          # chance-corrected (per query; mean over a group = r)
    D.to_csv(RESULTS / "waypoint_pilot_raw.csv", index=False)
    S = D.groupby(["vlm", "condition"]).agg(n=("correct", "size"), acc=("correct", "mean"), r_obs=("r_obs", "mean"),
                                            invalid=("pred", lambda x: (x == "INVALID").mean()),
                                            **{c: (c, "mean") for c in D.columns if c.startswith("pred_r_")})
    S = S.reset_index()
    rng = np.random.default_rng(SEED)
    lo, hi = [], []
    for (v, c), g in D.groupby(["vlm", "condition"]):
        x = g.correct.values
        b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
        lo.append(np.quantile(b, 0.025))
        hi.append(np.quantile(b, 0.975))
    S["acc_lo"], S["acc_hi"] = lo, hi
    S.to_csv(RESULTS / "waypoint_pilot_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(3).to_string(index=False))
    res = D[D.condition.str.startswith("res")]
    print(res.groupby(["vlm", "distance_m", "level"]).correct.mean().unstack().round(2).to_string())
    print(res.groupby(["vlm", "distractor", "codes_per_board"]).correct.mean().unstack().round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "analyze"])
    a = ap.parse_args()
    prepare() if a.cmd == "prepare" else analyze()
