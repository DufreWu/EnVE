r"""Obs. 1.1 - zero-shot task capability: language-conditioned target search (YES / NO) on gRefCOCO.

Data: gRefCOCO (Liu et al., GRES, CVPR 2023; grefs(unc).json + instances.json from the HF mirror
KeepParallel/gRefCOCO) on MS-COCO train2014 images (downloaded per image from images.cocodataset.org).
gRefCOCO gives, per image, referring expressions with their target objects or a no-target flag; it does NOT give
difficulty levels. The levels are assigned here by strict templates on the expression and every sample is checked
against the COCO instance annotations of its image (exhaustive for the 80 categories):

  L1  "<noun>"                               object category only            e.g. "chair"
  L2  "<colour> <noun>"                      category + colour attribute     e.g. "red chair"
  L3  "[<colour>] <noun> <rel> <noun2>"      category + relation to object  e.g. "chair next to table"
      rel in REL; nouns map to COCO categories through NOUNS; no image-position words (left, top, ...).

Positive (YES): a gRefCOCO expression with a target; its noun's category is among the target categories (L3: noun2's
category is also present in the image).
Negative (NO): a gRefCOCO no-target expression, verified against the instance annotations:
  L1  the noun's category has NO instance in the image                 (absence)
  L2  the noun's category IS present in the image                       (hard: object there, colour wrong)
  L3  the noun's category is present; preferably noun2's too (neg_type a_both_present: objects there, relation /
      colour wrong); only 24 such no-target expressions exist, so the rest are b_cat2_absent (subject there, the
      related object not): reported separately
Visual screening (L2 / L3 negatives; by Claude looking at every candidate image, NOT by a human): gRefCOCO no-target
labels are noisy for attributes (e.g. "blue toothbrush" with a blue toothbrush in view), and annotations cannot check
colour or relation. Every L2 / L3 negative candidate was viewed and kept only if the expression is clearly false
(dropped: true, ambiguous colour, nonsensical expression); verdicts in data/obs11/screen.csv. Only 25 of 64 gRefCOCO
L2 negatives survived, so L2 is topped up with colour-swap negatives: an L2 positive's colour replaced by a contrasting
one (swap_candidates.csv, then rarer colours in swap2_candidates.csv; person excluded), viewed and kept only if no
object of that colour and category is visible. The 100 selected L2 / L3 positives were also viewed: all judged true. Person + white / black / brown is dropped
(skin colour). human_check.csv is the sheet for an independent human check.
Selection: plural subjects dropped; one sample per image; every image used once over the whole set; at most
CAT_CAP samples of one category per (level, label); seeded. 50 positives + 50 negatives per level.
Input: the whole photo letterboxed into 448 x 336 (grey padding), no ROI. Prompt: Is there <a/an> <expr> in the image?
Answer YES or NO.

  python exps/obs11_grefcoco.py prepare   -> data/obs11/{images/*.png, samples.csv, vlm_manifest.csv,
                                              human_check.csv, preview_*.png}
  (Jetson, serial) sudo -E python3 exps/phase5_accuracy.py --vlm <vlm> --mode render \
        --manifest data/obs11/vlm_manifest.csv --tag obs11 --levels 448 --resume
        -> data/phase5b/raw_obs11_<vlm>.csv (copy to data/obs11/)
  python exps/obs11_grefcoco.py analyze   -> results/obs11_{raw,metrics}.csv
Metrics per (model, level) and pooled: TPR (recall), FPR, balanced accuracy, invalid rate, YES rate (bias); an
invalid answer counts as wrong (a miss on positives, NOT a false alarm on negatives; the YES rate is over all
queries). Wilson 95 % intervals.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.paths import DATA, RESULTS  # noqa: E402

SRC = DATA / "grefcoco"
OUT = DATA / "obs11"
IW, IH = 448, 336
N_PER = 50
CAT_CAP = 8
CAT_CAP_L3_PERSON = 42      # L3 relations in RefCOCO are mostly about people (55 of 65 screened negatives)
SEED = 0
COCO_URLS = ("http://images.cocodataset.org/train2014/{f}", "http://images.cocodataset.org/train2017/{i:012d}.jpg",
             "http://images.cocodataset.org/val2017/{i:012d}.jpg")   # same pixels, later COCO releases
PROMPT = "Is there {art} {expr} in the image? Answer YES or NO."
COLOURS = set("white black red blue green yellow brown pink orange purple gray grey silver".split())
REL = ["next to", "in front of", "on top of", "beside", "near", "behind", "under", "holding", "on", "with", "by"]
POSWORDS = set("left right middle center centre front back top bottom side corner far closest nearest second first "
               "third last".split())
NOUNS = {"man": "person", "woman": "person", "guy": "person", "girl": "person", "boy": "person", "lady": "person",
         "kid": "person", "child": "person", "person": "person", "baby": "person", "player": "person",
         "bike": "bicycle", "motorbike": "motorcycle", "sofa": "couch", "plane": "airplane", "doughnut": "donut",
         "phone": "cell phone", "television": "tv", "table": "dining table", "mug": "cup"}   # no "glass(es)": eyeglasses
PLURAL = {"men": "man", "women": "woman", "people": "person", "children": "child", "guys": "guy", "girls": "girl",
          "boys": "boy", "ladies": "lady", "kids": "kid", "benches": "bench", "buses": "bus",
          "sandwiches": "sandwich", "knives": "knife", "sheep": "sheep"}


def lexicon(cats):
    lex = dict(NOUNS)
    for c in cats.values():
        lex.setdefault(c.replace(" ", ""), c)
        if " " not in c:
            lex.setdefault(c, c)
    lex["teddy"] = "teddy bear"
    lex["hotdog"] = "hot dog"
    return lex


def noun(w, lex):
    """word -> (category, plural?) or None."""
    if w in lex:
        return lex[w], w in ("sheep",) and False
    if w in PLURAL and PLURAL[w] in lex:
        return lex[PLURAL[w]], True
    if w.endswith("s") and w[:-1] in lex:
        return lex[w[:-1]], True
    return None


def classify(sent, lex):
    t = [w for w in re.sub(r"[^a-z ]", " ", sent.lower()).split() if w not in ("a", "an", "the")]
    t = [{"teddy": "teddy"}.get(w, w) for w in t]
    j = " ".join(t).replace("teddy bear", "teddy").replace("hot dog", "hotdog")
    t = j.split()
    if not t or POSWORDS & set(t):
        return None
    if len(t) == 1 and noun(t[0], lex):
        n, pl = noun(t[0], lex)
        return dict(level="L1", cat=n, colour="", rel="", cat2="", plural=pl, expr=t[0])
    if len(t) == 2 and t[0] in COLOURS and noun(t[1], lex):
        n, pl = noun(t[1], lex)
        return dict(level="L2", cat=n, colour=t[0], rel="", cat2="", plural=pl, expr=" ".join(t))
    for r in REL:
        m = re.fullmatch(rf"(?:(\w+) )?(\w+) {r} (?:(\w+) )?(\w+)", j)
        if not m or (m.group(1) and m.group(1) not in COLOURS) or (m.group(3) and m.group(3) not in COLOURS):
            continue
        a, b = noun(m.group(2), lex), noun(m.group(4), lex)
        if a and b and a[0] != b[0]:
            return dict(level="L3", cat=a[0], colour=m.group(1) or "", rel=r, cat2=b[0], plural=a[1],
                        expr=j.replace("teddy", "teddy bear").replace("hotdog", "hot dog"))
    return None


def candidates():
    G = json.loads((SRC / "grefs(unc).json").read_text())
    I = json.loads((SRC / "instances.json").read_text())
    cats = {c["id"]: c["name"] for c in I["categories"]}
    cid = {v: k for k, v in cats.items()}
    lex = lexicon(cats)
    pres = collections.defaultdict(collections.Counter)
    for a in I["annotations"]:
        pres[a["image_id"]][a["category_id"]] += 1
    img = {i["id"]: i for i in I["images"]}
    rows = []
    for g in G:
        nt = bool(g.get("no_target"))
        for s in g["sentences"]:
            c = classify(s["sent"], lex)
            if not c or c["plural"]:
                continue
            p = pres[g["image_id"]]
            n1, n2 = p[cid[c["cat"]]], (p[cid[c["cat2"]]] if c["cat2"] else 0)
            if nt:
                ok = n1 == 0 if c["level"] == "L1" else n1 > 0
            else:
                ok = cid[c["cat"]] in g["category_id"] and (c["level"] != "L3" or n2 > 0)
            if ok:
                rows.append(dict(image_id=g["image_id"], file=g["file_name"], ref_id=g["ref_id"], sent=s["sent"],
                                 split=g["split"], label="NO" if nt else "YES", n_cat=n1, n_cat2=n2,
                                 W=img[g["image_id"]]["width"], H=img[g["image_id"]]["height"],
                                 **{k: v for k, v in c.items() if k != "plural"}))
    C = pd.DataFrame(rows).drop_duplicates(["image_id", "expr", "label"])
    C["neg_type"] = np.where(C.label == "YES", "", np.where(C.level == "L1", "absent", np.where(
        C.level == "L2", "cat_present", np.where(C.n_cat2 > 0, "a_both_present", "b_cat2_absent"))))
    C = C[~((C.cat == "person") & C.colour.isin(["white", "black", "brown"]))]      # skin colour, not an attribute
    C["source"], C["priority"] = "gref", 0
    return C


def screened(C):
    """L2 / L3 negatives: only those kept by the visual screening (data/obs11/screen.csv), plus the screened
    colour-swap negatives built from L2 positives (swap*_candidates.csv); gRefCOCO no-target ones first."""
    S = pd.read_csv(OUT / "screen.csv")
    keep = S[S.verdict == "keep"]
    g = keep[keep.source == "gref_no_target"]
    hard = (C.label == "NO") & C.level.isin(["L2", "L3"])
    ok = pd.Series(list(zip(C.image_id, C.expr))).isin(set(zip(g.image_id, g.expr))).values
    parts = [C[~hard], C[hard & ok]]
    for i, (f, src) in enumerate((("swap_candidates.csv", "colour_swap_1"), ("swap2_candidates.csv", "colour_swap_2"))):
        P = pd.read_csv(OUT / f)
        P = P[P.rid.isin(keep[keep.source == src].rid)].drop(columns="rid")
        parts.append(P.assign(source="colour_swap", priority=i + 1, neg_type="colour_swap"))
    return pd.concat(parts, ignore_index=True)


def select(C):
    rng = np.random.default_rng(SEED)
    used, out = set(), []
    # scarcest groups first, so they get first pick of images
    groups = sorted(C.groupby(["level", "label"]), key=lambda kv: kv[1].image_id.nunique())
    for (lv, lab), g in groups:
        g = g.iloc[rng.permutation(len(g))]
        g = g.sort_values(["priority", "neg_type"], kind="stable")   # gRefCOCO before swaps; L3 both-present first
        per_cat, n = collections.Counter(), 0
        for r in g.itertuples():
            cap = CAT_CAP_L3_PERSON if (lv == "L3" and r.cat == "person") else CAT_CAP
            if r.image_id in used or per_cat[r.cat] >= cap:
                continue
            used.add(r.image_id)
            per_cat[r.cat] += 1
            out.append(r._asdict())
            n += 1
            if n == N_PER:
                break
        if n < N_PER:
            raise RuntimeError(f"{lv} {lab}: only {n} samples")
    return pd.DataFrame(out).drop(columns="Index")


def fetch(f, i, dst):
    for u in COCO_URLS:
        try:
            urllib.request.urlretrieve(u.format(f=f, i=i), dst)
            return u
        except urllib.error.HTTPError:
            continue
    raise FileNotFoundError(f)


def letterbox(im):
    s = min(IW / im.width, IH / im.height)
    r = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    can = Image.new("RGB", (IW, IH), (128, 128, 128))
    can.paste(r, ((IW - r.width) // 2, (IH - r.height) // 2))
    return can


def prepare():
    hc = OUT / "human_check.csv"
    if hc.exists() and (pd.read_csv(hc, dtype=str, keep_default_na=False).get("human_answer", pd.Series(dtype=str)) != "").any():
        raise SystemExit(f"{hc} already holds human answers; refusing to overwrite it (move it away first).")
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "coco").mkdir(parents=True, exist_ok=True)
    C = candidates()
    print("verified candidates:\n", C.groupby(["level", "label"]).agg(n=("sent", "size"),
                                                                     images=("image_id", "nunique")).to_string())
    C = screened(C)
    S = select(C).sort_values(["level", "label", "image_id"]).reset_index(drop=True)
    S["qid"] = [f"{lv}_{lab}_{i:03d}" for i, (lv, lab) in enumerate(zip(S.level, S.label))]
    S["art"] = ["an" if e[0] in "aeiou" else "a" for e in S.expr]
    S["prompt"] = [PROMPT.format(art=a, expr=e) for a, e in zip(S.art, S.expr)]
    for r in S.itertuples():
        src = OUT / "coco" / r.file
        if not src.exists():
            fetch(r.file, r.image_id, src)
        letterbox(Image.open(src).convert("RGB")).save(OUT / "images" / f"{r.qid}.png")
    S.to_csv(OUT / "samples.csv", index=False)
    pd.DataFrame(dict(render_id=S.qid, image="obs11/images/" + S.qid + ".png", prompt=S.prompt, label=S.label,
                      n_decode=8)).to_csv(OUT / "vlm_manifest.csv", index=False)
    S.assign(image_file="obs11/images/" + S.qid + ".png", human_answer="", human_unclear="", human_notes="")[
        ["qid", "level", "image_file", "prompt", "human_answer", "human_unclear", "human_notes"]] \
        .to_csv(OUT / "human_check.csv", index=False)
    print(f"{len(S)} queries, {S.image_id.nunique()} images")
    print(S.groupby(["level", "label"]).agg(n=("qid", "size"), cats=("cat", "nunique"),
                                            top_cat=("cat", lambda s: s.value_counts().index[0]),
                                            top_n=("cat", lambda s: s.value_counts().iloc[0])).to_string())
    print(S.split.value_counts().to_dict())
    preview(S)


def preview(S):
    from PIL import ImageDraw
    for lv in ("L1", "L2", "L3"):
        g = S[S.level == lv]
        g = pd.concat([g[g.label == "YES"].head(6), g[g.label == "NO"].head(6)])
        can = Image.new("RGB", (4 * 224, 3 * 190), "white")
        d = ImageDraw.Draw(can)
        for i, r in enumerate(g.itertuples()):
            im = Image.open(OUT / "images" / f"{r.qid}.png").resize((224, 168))
            x, y = (i % 4) * 224, (i // 4) * 190
            can.paste(im, (x, y + 20))
            d.text((x + 2, y + 2), f"{r.label}: {r.expr}"[:38], fill="black")
        can.save(OUT / f"preview_{lv}.png")


def parse(t):
    t = str(t).upper()
    hits = [(m.start(), o) for o in ("YES", "NO") for m in [re.search(rf"\b{o}\b", t)] if m]
    return min(hits)[1] if hits else "INVALID"


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def metrics(g):
    pos, neg = g[g.label == "YES"], g[g.label == "NO"]
    tp, fp = int((pos.answer == "YES").sum()), int((neg.answer == "YES").sum())
    tpr, fpr = tp / len(pos), fp / len(neg)
    return dict(n=len(g), TPR=tpr, TPR_lo=wilson(tp, len(pos))[0], TPR_hi=wilson(tp, len(pos))[1],
                FPR=fpr, FPR_lo=wilson(fp, len(neg))[0], FPR_hi=wilson(fp, len(neg))[1],
                balanced_acc=(tpr + 1 - fpr) / 2, accuracy=(g.answer == g.label).mean(),
                invalid_rate=(g.answer == "INVALID").mean(), yes_rate=(g.answer == "YES").mean(),
                no_rate=(g.answer == "NO").mean())


def analyze():
    S = pd.read_csv(OUT / "samples.csv")
    rows = []
    for f in sorted(OUT.glob("raw_obs11_*.csv")):
        R = pd.read_csv(f, keep_default_na=False, na_values=[""])
        rows.append(R[R.status == "ok"][["vlm", "id", "text", "t_ms"]])
    D = pd.concat(rows).rename(columns={"id": "qid"}).merge(S, on="qid")
    D["answer"] = D.text.map(parse)
    D.to_csv(RESULTS / "obs11_raw.csv", index=False)
    out = []
    for v, gv in D.groupby("vlm"):
        for lv, g in list(gv.groupby("level")) + [("all", gv)]:
            out.append(dict(vlm=v, level=lv, **metrics(g)))
    M = pd.DataFrame(out)
    M.to_csv(RESULTS / "obs11_metrics.csv", index=False)
    pd.set_option("display.width", 220)
    print(M.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "analyze"])
    a = ap.parse_args()
    prepare() if a.step == "prepare" else analyze()
