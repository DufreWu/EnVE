r"""Obs. 1.2 - pixel-dependent perception: attribute-conditioned target search (YES / NO) vs. target pixel size.

Tasks (frozen after Obs. 1.1b): colour and attribute / state only; spatial relation and object association excluded.
Each pair = one native image (no synthetic down-scaling, no crop, no ROI), one positive query "<attr> <noun>" and one
hard negative "<attr'> <noun>" about the SAME single target instance:

  colour  white car -> black car        (neg colour plausible for the category, not visually similar to the pos)
  state   open door -> closed door, sitting man -> standing man, standing cow -> lying cow, full glass -> empty glass

Source: Visual Genome attribute annotations (gRefCOCO is not usable here: RefCOCO images are chosen to hold >= 2
instances of the referent's category, so a same-image hard negative is not false by construction, and its referents
are large). The noun must occur once in the VG image (people / clothes: one person in the image). Where the VG image
is a COCO image and the noun maps to a COCO category, the exhaustive COCO instance annotation must hold exactly one
instance of it and its box must match the VG box (IoU >= 0.5); the COCO box is then used ("coco"-verified), else the
VG box ("vg"). Boxes touching the image border (truncated) and boxes with aspect ratio > 5 are excluded.

Pixel size = sqrt(w x h) of the target box in the FINAL 448 x 336 letterboxed input; bins 0-8, 8-16, 16-32, 32-64,
64-96, >= 96 px. Images of Obs. 1.1 and of every Obs. 1.1b candidate are excluded (by COCO id and VG id); one pair per
image. Candidates were viewed by Claude (NOT a human) on a sheet showing the 448 x 336 input and a native-resolution
crop; kept only if the positive is true at native resolution and the negative false; verdict keep_local marks a
target whose attribute is shown by a local region much smaller than the box (e.g. the content of a glass, an open
laptop screen). data/obs12/human_check.csv is left for humans.

  python exps/obs12_pixel.py candidates --sheets DIR   -> data/obs12/candidates.csv, images in data/obs12/vgimg
  (verdicts: data/obs12/screen.csv  rid, verdict[keep|keep_local|drop], note)
  python exps/obs12_pixel.py prepare                   -> data/obs12/{images, samples.csv, vlm_manifest.csv, human_check.csv}
  (Jetson) sudo -E python3 exps/phase5_accuracy.py --vlm <vlm> --mode render --manifest data/obs12/vlm_manifest.csv
               --tag obs12 --levels 448 --resume       -> data/phase5b/raw_obs12_<vlm>.csv (copy to data/obs12/)
  python exps/obs12_pixel.py analyze                   -> results/obs12_{raw,metrics}.csv, paper/figs/obs12_pixel.pdf
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import obs11_grefcoco as O          # noqa: E402  letterbox, PROMPT, parse, metrics, wilson
import obs11b_hardneg as B          # noqa: E402  VG helpers

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "obs12"
RESULTS = ROOT / "results"
FIGS = ROOT / "paper" / "figs"
VG = DATA / "vg"
COCO_ANN = DATA / "coco_ann" / "annotations"
IW, IH = 448, 336
EDGES = [0, 8, 16, 32, 64, 96, np.inf]
BINS = ["0-8", "8-16", "16-32", "32-64", "64-96", ">=96"]
N_PAIRS = 25
N_CAND = {"colour": 40, "state": 45}
CAT_CAP = {"colour": 4, "state": 7}          # candidates per category per bin
ATTR_CAP = {"colour": 9, "state": 14}        # candidates per attribute value per bin

COLOURS = ["white", "black", "red", "blue", "green", "yellow", "brown", "pink", "orange", "purple", "gray"]
NEAR = {"white": {"gray"}, "gray": {"white", "black"}, "black": {"gray", "brown"},
        "brown": {"black", "orange", "red"}, "red": {"orange", "pink", "brown", "purple"},
        "orange": {"red", "yellow", "brown"}, "yellow": {"orange", "green"}, "green": {"blue", "yellow"},
        "blue": {"purple", "green"}, "pink": {"red", "purple"}, "purple": {"blue", "pink", "red"}}
COLOUR_NOUNS = {"car", "truck", "bus", "van", "bike", "bicycle", "motorcycle", "boat", "train", "umbrella", "kite",
                "frisbee", "bag", "backpack", "suitcase", "chair", "bench", "couch", "pillow", "cup", "mug", "bowl",
                "plate", "vase", "bottle", "sign", "hat", "cap", "helmet", "shirt", "jacket", "coat", "shorts",
                "dress", "skirt", "scarf", "tie", "towel", "blanket", "bucket", "box", "book", "clock", "phone",
                "flag", "balloon", "cat", "dog", "horse", "cow", "bird", "teddy bear", "door", "fire hydrant",
                "trash can", "surfboard", "skateboard", "toothbrush", "jersey", "sweater", "hoodie", "vest", "tent",
                "basket", "lamp", "tablecloth", "curtain", "sheep", "airplane", "plane", "laptop", "remote"}
CLOTHES = {"hat", "cap", "helmet", "shirt", "jacket", "coat", "shorts", "dress", "skirt", "scarf", "tie", "jersey",
           "sweater", "hoodie", "vest"}
HUMAN = B.HUMAN - {"people", "men", "women"}
ANIMALS = {"cat", "dog", "cow", "sheep", "horse", "zebra", "giraffe", "elephant", "bear", "bird"}
STATE = {   # attr -> {noun: opposite}
    "open": {n: "closed" for n in B.VG_STATE["open"][1]},
    "closed": {n: "open" for n in B.VG_STATE["closed"][1]},
    "empty": {n: "full" for n in B.VG_STATE["empty"][1]},
    "full": {n: "empty" for n in B.VG_STATE["full"][1]},
    "sitting": {**{n: "standing" for n in HUMAN}, **{n: "standing" for n in ("cat", "dog", "bird", "bear")}},
    "standing": {**{n: "sitting" for n in HUMAN}, **{n: "lying" for n in ANIMALS - {"bird"}}},
    "lying": {n: "standing" for n in ANIMALS - {"bird"}},
    "sliced": {n: "whole" for n in B.VG_STATE["sliced"][1]},
}
COCO_OF = {**{h: {"person"} for h in HUMAN}, **{c: {"person"} for c in CLOTHES},
           "bike": {"bicycle"}, "bicycle": {"bicycle"}, "car": {"car"}, "truck": {"truck"}, "bus": {"bus"},
           "motorcycle": {"motorcycle"}, "boat": {"boat"}, "train": {"train"}, "umbrella": {"umbrella"},
           "kite": {"kite"}, "frisbee": {"frisbee"}, "bag": {"handbag", "backpack", "suitcase"},
           "backpack": {"backpack"}, "suitcase": {"suitcase"}, "chair": {"chair"}, "bench": {"bench"},
           "couch": {"couch"}, "cup": {"cup"}, "mug": {"cup"}, "bowl": {"bowl"}, "vase": {"vase"},
           "bottle": {"bottle"}, "cat": {"cat"}, "dog": {"dog"}, "horse": {"horse"}, "cow": {"cow"},
           "bird": {"bird"}, "sheep": {"sheep"}, "zebra": {"zebra"}, "giraffe": {"giraffe"},
           "elephant": {"elephant"}, "bear": {"bear"}, "teddy bear": {"teddy bear"}, "clock": {"clock"},
           "laptop": {"laptop"}, "book": {"book"}, "phone": {"cell phone"}, "fire hydrant": {"fire hydrant"},
           "surfboard": {"surfboard"}, "skateboard": {"skateboard"}, "toothbrush": {"toothbrush"},
           "airplane": {"airplane"}, "plane": {"airplane"}, "remote": {"remote"}, "refrigerator": {"refrigerator"},
           "fridge": {"refrigerator"}, "oven": {"oven"}, "microwave": {"microwave"}, "toilet": {"toilet"},
           "apple": {"apple"}, "orange": {"orange"}, "banana": {"banana"}, "cake": {"cake"}}
COCO_NOUN_ONLY_IF_VERIFIED = set()


def size_bin(s):
    return BINS[int(np.searchsorted(EDGES, s, side="right")) - 1]


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
    i = iw * ih
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def used_images():
    coco = set(pd.read_csv(DATA / "obs11" / "samples.csv").image_id)
    vg = set()
    for f in ("candidates.csv", "candidates_b2.csv"):
        coco |= set(pd.read_csv(DATA / "obs11b" / f).image_id)
    for f in ("vg_candidates.csv", "vg_candidates_b2.csv"):
        vg |= set(pd.read_csv(DATA / "obs11b" / f).image_id)
    return {int(x) for x in coco}, {int(x) for x in vg}


def load_coco():
    imgs, inst = {}, collections.defaultdict(list)
    for sp in ("train2017", "val2017"):
        J = json.loads((COCO_ANN / f"instances_{sp}.json").read_text())
        cats = {c["id"]: c["name"] for c in J["categories"]}
        for im in J["images"]:
            imgs[im["id"]] = (im["width"], im["height"])
        for a in J["annotations"]:
            inst[a["image_id"]].append((cats[a["category_id"]], a["bbox"], a["iscrowd"]))
    return imgs, inst


def colour_freq(A):
    f = collections.defaultdict(collections.Counter)
    for im in A:
        for o in im["attributes"]:
            cs = {("gray" if a.strip().lower() == "grey" else a.strip().lower()) for a in o.get("attributes") or []}
            cs &= set(COLOURS)
            if len(cs) == 1:
                f[B.vg_name(o)][cs.pop()] += 1
    return f


def neg_colour(cat, pos, freq, rng):
    f = freq[cat]
    tot = sum(f.values())
    opts = [(c, n) for c, n in f.items() if c != pos and c not in NEAR.get(pos, set()) and n / tot >= 0.04]
    if not opts:
        return None
    c, n = zip(*opts)
    p = np.array(n, float)
    return str(rng.choice(c, p=p / p.sum()))


def candidates(sheet_dir=""):
    A = json.loads((VG / "attributes.json").read_text())
    I = {i["image_id"]: i for i in json.loads((VG / "image_data.json").read_text())}
    cimgs, cinst = load_coco()
    used_coco, used_vg = used_images()
    freq = colour_freq(A)
    rng = np.random.default_rng(0)
    rows = []
    for im in A:
        i = im["image_id"]
        info = I[i]
        cid = info["coco_id"]
        if i in used_vg or (cid and int(cid) in used_coco):
            continue
        W, H = info["width"], info["height"]
        sc = min(IW / W, IH / H)
        names = collections.Counter(B.vg_name(o) for o in im["attributes"])
        attrs = collections.defaultdict(set)
        for o in im["attributes"]:
            attrs[B.vg_name(o)] |= {a.strip().lower() for a in o.get("attributes") or []}
        humans = sum(names[h] for h in B.HUMAN)
        for o in im["attributes"]:
            n = B.vg_name(o)
            if names[n] != 1:
                continue
            at = {a.strip().lower() for a in o.get("attributes") or []}
            at = {"gray" if a == "grey" else ("lying" if a in ("laying", "lying down") else a) for a in at}
            cols = at & set(COLOURS)
            jobs = []
            if n in COLOUR_NOUNS and len(cols) == 1 and not (at & {"silver", "dark", "light", "tan", "beige"}):
                pc = next(iter(cols))
                nc = neg_colour(n, pc, freq, rng)
                if nc:
                    jobs.append(("colour", pc, nc))
            for a in at & set(STATE):
                if n in STATE[a]:
                    opp = STATE[a][n]
                    if opp in attrs[n] or (a == "standing" and n in HUMAN and "walking" in at):
                        continue
                    jobs.append(("state", a, opp))
            if not jobs:
                continue
            if (n in HUMAN or n in CLOTHES) and humans != 1:
                continue
            x, y, w, h = o["x"], o["y"], o["w"], o["h"]
            if w < 1 or h < 1 or max(w / h, h / w) > 5:
                continue
            if x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2:
                continue
            ver = "vg"
            if cid and n in COCO_OF and int(cid) in cimgs:
                cw, _ = cimgs[int(cid)]
                k = W / cw
                same = [(b, cr) for c, b, cr in cinst[int(cid)] if c in COCO_OF[n]]
                if len(same) != 1 or same[0][1]:
                    continue
                b = [v * k for v in same[0][0]]
                if n in CLOTHES:          # one person in the image; the garment box is VG's
                    ver = "coco_person"
                else:
                    if iou((x, y, w, h), b) < 0.5:
                        continue
                    x, y, w, h = b
                    ver = "coco"
            s = (w * h) ** .5 * sc
            for kind, pa, na in jobs:
                rows.append(dict(kind=kind, image_id=i, coco_id=cid, url=info["url"], W=W, H=H, cat=n,
                                 pos_attr=pa, neg_attr=na, pos=f"{pa} {n}", neg=f"{na} {n}",
                                 x=round(x, 1), y=round(y, 1), w=round(w, 1), h=round(h, 1), size=round(s, 2),
                                 bin=size_bin(s), verified=ver))
    C = pd.DataFrame(rows).drop_duplicates(["image_id", "kind", "pos"])
    print("raw pool:\n", C.groupby(["kind", "bin"]).size().unstack()[BINS].to_string())
    # selection per (kind, bin): prefer coco-verified, then categories that span many bins (category control)
    span = C.groupby(["kind", "cat"]).bin.nunique()
    C["span"] = [span[(k, c)] for k, c in zip(C.kind, C.cat)]
    C["vrank"] = C.verified.map({"coco": 0, "coco_person": 1, "vg": 2})
    C["r"] = rng.random(len(C))
    C = C.sort_values(["vrank", "span", "r"], ascending=[True, False, True])
    taken, out = set(), []
    order = [(k, b) for b in BINS[:3] for k in ("state", "colour")] + [(k, b) for b in BINS[3:] for k in ("state", "colour")]
    for k, b in order:          # scarce cells (small sizes, state) pick images first
        g = C[(C.kind == k) & (C.bin == b) & ~C.image_id.isin(taken)]
        pc, pa, n = collections.Counter(), collections.Counter(), 0
        for r in g.itertuples():
            if r.image_id in taken or pc[r.cat] >= CAT_CAP[k] or pa[r.pos_attr] >= ATTR_CAP[k]:
                continue
            pc[r.cat] += 1
            pa[r.pos_attr] += 1
            taken.add(r.image_id)
            out.append(r._asdict())
            n += 1
            if n >= N_CAND[k]:
                break
    V = pd.DataFrame(out).drop(columns=["Index", "r", "vrank"]).reset_index(drop=True)
    V = V.sort_values(["kind", "size"]).reset_index(drop=True)
    V["rid"] = [f"{k[0]}{BINS.index(b)}_{j:03d}" for j, (k, b) in enumerate(zip(V.kind, V.bin))]
    OUT.mkdir(parents=True, exist_ok=True)
    V.to_csv(OUT / "candidates.csv", index=False)
    print("candidates:\n", V.groupby(["kind", "bin"]).size().unstack()[BINS].to_string())
    print(V.groupby(["kind", "verified"]).size().to_string())
    fetch_all(V)
    if sheet_dir:
        sheets(V, sheet_dir)
    return V


def fetch_all(V):
    (OUT / "vgimg").mkdir(parents=True, exist_ok=True)

    def get(r):
        dst = OUT / "vgimg" / f"{r.image_id}.jpg"
        if not dst.exists():
            urllib.request.urlretrieve(r.url, dst)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, V.itertuples()))


def load_img(r):
    im = Image.open(OUT / "vgimg" / f"{r.image_id}.jpg").convert("RGB")
    k = im.width / r.W                        # VG metadata vs file (normally 1)
    return im, k


def box448(r, im, k):
    s = min(IW / im.width, IH / im.height)
    ox, oy = (IW - round(im.width * s)) // 2, (IH - round(im.height * s)) // 2
    return (r.x * k * s + ox, r.y * k * s + oy, r.w * k * s, r.h * k * s)


def sheets(V, dst):
    Path(dst).mkdir(parents=True, exist_ok=True)
    CW, CH, PER = 400, 214, 15
    for (k, b), g in V.groupby(["kind", "bin"], sort=False):
        g = g.reset_index(drop=True)
        for s0 in range(0, len(g), PER):
            can = Image.new("RGB", (3 * CW, 5 * CH), "white")
            d = ImageDraw.Draw(can)
            for j, r in enumerate(g.iloc[s0:s0 + PER].itertuples()):
                im, kk = load_img(r)
                lb = O.letterbox(im)
                bx = box448(r, im, kk)
                dl = ImageDraw.Draw(lb)
                m = 3
                dl.rectangle([bx[0] - m, bx[1] - m, bx[0] + bx[2] + m, bx[1] + bx[3] + m], outline=(255, 0, 0))
                X, Y = (j % 3) * CW, (j // 3) * CH
                can.paste(lb.resize((224, 168)), (X, Y + 30))
                cx, cy = (r.x + r.w / 2) * kk, (r.y + r.h / 2) * kk
                side = max(3 * max(r.w, r.h) * kk, 40)
                crop = im.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)))
                can.paste(crop.resize((168, 168), Image.NEAREST if side < 168 else Image.LANCZOS), (X + 228, Y + 30))
                d.text((X + 2, Y + 2), f"{r.rid} {r.size:.1f}px {r.verified}  +{r.pos}", fill="darkgreen")
                d.text((X + 2, Y + 15), f"      -{r.neg}", fill="darkred")
            can.save(Path(dst) / f"o12_{k}_{BINS.index(b)}_{s0 // PER}.png")


def prepare():
    hc = OUT / "human_check.csv"
    if hc.exists() and (pd.read_csv(hc, dtype=str, keep_default_na=False).get("human_answer", pd.Series(dtype=str)) != "").any():
        raise SystemExit(f"{hc} already holds human answers; refusing to overwrite it (move it away first).")
    C = pd.read_csv(OUT / "candidates.csv")
    V = pd.read_csv(OUT / "screen.csv").drop_duplicates("rid", keep="last")
    C = C.merge(V, on="rid")
    C = C[C.verdict.isin(["keep", "keep_local"])]
    rng = np.random.default_rng(1)
    S = pd.concat([g.iloc[rng.permutation(len(g))].head(N_PAIRS) for _, g in C.groupby(["kind", "bin"])])
    print("kept pairs:\n", S.groupby(["kind", "bin"]).size().unstack().reindex(columns=BINS).to_string())
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in S.itertuples():
        pid = r.rid
        im, k = load_img(r)
        O.letterbox(im).save(OUT / "images" / f"{pid}.png")
        bx = box448(r, im, k)
        size = (bx[2] * bx[3]) ** .5
        assert abs(size - r.size) < 0.5, (pid, size, r.size)
        for lab, e in (("YES", r.pos), ("NO", r.neg)):
            rows.append(dict(qid=f"{pid}_{lab}", pair=pid, kind=r.kind, bin=r.bin, size=round(size, 2), cat=r.cat,
                             attr=r.pos_attr, neg_attr=r.neg_attr, local=int(r.verdict == "keep_local"),
                             verified=r.verified, image_id=r.image_id, coco_id=r.coco_id, expr=e, label=lab,
                             bx=round(bx[0], 1), by=round(bx[1], 1), bw=round(bx[2], 1), bh=round(bx[3], 1),
                             image="obs12/images/" + pid + ".png",
                             prompt=O.PROMPT.format(art="an" if e[0] in "aeiou" else "a", expr=e)))
    Q = pd.DataFrame(rows)
    Q.to_csv(OUT / "samples.csv", index=False)
    Q.assign(render_id=Q.qid, n_decode=8)[["render_id", "image", "prompt", "label", "n_decode"]] \
        .to_csv(OUT / "vlm_manifest.csv", index=False)
    Q.assign(image_file=Q.image, human_answer="", human_unclear="", human_notes="")[
        ["qid", "kind", "image_file", "prompt", "human_answer", "human_unclear", "human_notes"]] \
        .sample(frac=1, random_state=0).to_csv(OUT / "human_check.csv", index=False)
    print("queries:", len(Q), " images:", Q.image_id.nunique(), " local:", Q[Q.local == 1].pair.nunique())


def analyze(merge=None):
    S = pd.read_csv(OUT / "samples.csv")
    if merge:                                    # e.g. {"state": {"0-8": "0-16", "8-16": "0-16"}}
        for k, m in merge.items():
            S.loc[S.kind == k, "bin"] = S.loc[S.kind == k, "bin"].replace(m)
    rows = []
    for f in sorted(OUT.glob("raw_obs12_*.csv")):
        R = pd.read_csv(f, keep_default_na=False, na_values=[""])
        rows.append(R[R.status == "ok"][["vlm", "id", "text"]])
    D = pd.concat(rows).rename(columns={"id": "qid"}).merge(S, on="qid")
    D["answer"] = D.text.map(O.parse)
    D["correct"] = (D.answer == D.label).astype(int)
    D.to_csv(RESULTS / "obs12_raw.csv", index=False)
    out = []
    order = {b: i for i, b in enumerate(list(dict.fromkeys(BINS + sorted(set(S.bin) - set(BINS)))))}
    for (v, k, b), g in D.groupby(["vlm", "kind", "bin"]):
        m = O.metrics(g)
        pc = g.groupby("pair").correct.min()
        plo, phi = O.wilson(int(pc.sum()), len(pc))
        out.append(dict(vlm=v, kind=k, bin=b, pairs=len(pc), size_median=g["size"].median(),
                        TPR=m["TPR"], TPR_lo=m["TPR_lo"], TPR_hi=m["TPR_hi"],
                        hardneg_FPR=m["FPR"], FPR_lo=m["FPR_lo"], FPR_hi=m["FPR_hi"],
                        balanced_acc=m["balanced_acc"], pair_acc=pc.mean(), pair_lo=plo, pair_hi=phi,
                        invalid_rate=m["invalid_rate"], yes_rate=m["yes_rate"]))
    M = pd.DataFrame(out)
    M["o"] = M.bin.map(lambda b: EDGES[BINS.index(b)] if b in BINS else float(b.split("-")[0]))
    M = M.sort_values(["vlm", "kind", "o"]).drop(columns="o")
    M.to_csv(RESULTS / "obs12_metrics.csv", index=False)
    pd.set_option("display.width", 250)
    print(M.round(3).to_string(index=False))
    plot(M)
    return M


MODEL = {"qwen25vl3b": ("Qwen2.5-VL-3B", "#257de0"), "qwen3vl4b": ("Qwen3-VL-4B", "#f47230")}


def plot(M):
    """TPR (solid, filled marker) and hard-negative FPR (dashed, open marker) per pixel bin, Wilson 95 % CI bars.
    Bins on an ordinal x axis (labels give the px range); no curve is fitted."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax, (k, title) in zip(axes, (("colour", "Colour"), ("state", "State"))):
        g = M[M.kind == k]
        bins = list(dict.fromkeys(g.bin))
        x = {b: i for i, b in enumerate(bins)}
        for j, (v, (name, c)) in enumerate(MODEL.items()):
            h = g[g.vlm == v]
            if h.empty:
                continue
            xs = np.array([x[b] for b in h.bin]) + (j - .5) * 0.12
            ax.errorbar(xs, h.TPR, yerr=[h.TPR - h.TPR_lo, h.TPR_hi - h.TPR], color=c, lw=2, marker="o", ms=5,
                        capsize=2, elinewidth=.8, label=f"{name} TPR")
            ax.errorbar(xs, h.hardneg_FPR, yerr=[h.hardneg_FPR - h.FPR_lo, h.FPR_hi - h.hardneg_FPR], color=c,
                        lw=2, ls="--", marker="o", mfc="white", ms=5, capsize=2, elinewidth=.8,
                        label=f"{name} hard-neg FPR")
        n = g.groupby("bin", sort=False).pairs.first()
        ax.set_xticks(range(len(bins)), [f"{b}\n(n={n[b]})" for b in bins])
        ax.set_xlabel("target size in 448×336 input, √(w·h) px")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", color="#e6e6e6", lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("rate")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, ncol=4, loc="lower center")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "obs12_pixel.pdf")
    fig.savefig(RESULTS / "obs12_pixel.png", dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["candidates", "sheets", "prepare", "analyze"])
    ap.add_argument("--sheets", default="")
    a = ap.parse_args()
    if a.step == "candidates":
        candidates(a.sheets)
    elif a.step == "sheets":
        sheets(pd.read_csv(OUT / "candidates.csv"), a.sheets)
    elif a.step == "prepare":
        prepare()
    else:
        analyze({"state": {"0-8": "0-16", "8-16": "0-16"}})     # state 0-8 has 3 kept pairs: merged with 8-16
