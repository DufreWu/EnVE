r"""Obs. 1.1b - hard negatives for language-conditioned target search (YES / NO), paired on one image.

Each pair = one image, one positive query and one hard-negative query in which the target category IS present and
only the colour / state / spatial relation / held object is changed. Sources (mixed, reported as such):

  colour       gRefCOCO   "<colour> <noun>" -> another colour common for that category, not in the image's
                          expressions                                                   red car -> blue car
  association  gRefCOCO   "<person> holding / with <X>" -> same person word with Z, Z a holdable COCO object
                          annotated in the image (Z present; held by nobody - checked visually)
  attribute    Visual Genome  "<state> <noun>" -> opposite state (open/closed, empty/full, sitting/standing,
                          standing/lying, sliced/whole); object name occurs once in the image (people: one person),
                          opposite state never annotated                                open door -> closed door
  spatial      Visual Genome  "<X> <rel> a <Y>" -> opposite relation (on/under, behind/in front of, above/below);
                          X and Y each occur once                                       lamp on a table -> lamp under a table
  gRefCOCO attribute / spatial candidates were generated but not used: RefCOCO images rarely hold a single instance,
  so the opposite state / relation is usually also true.

Candidates exclude the images of Obs. 1.1 and person + white / black / brown (skin colour). Every candidate pair was
viewed (by Claude, NOT a human) and kept only if the positive is clearly true and the negative clearly false
(data/obs11b/screen.csv); a human check sheet is written for the selected pairs. N_PAIRS kept pairs per category, one
pair per image, seeded. Input and prompt as Obs. 1.1 (letterbox 448 x 336; Is there <a/an> <expr> in the image?
Answer YES or NO.).

  python exps/obs11b_hardneg.py candidates [--batch 2]     -> data/obs11b/candidates[_b2].csv (+ --sheets DIR)
  python exps/obs11b_hardneg.py vg_candidates [--batch 2]  -> data/obs11b/vg_candidates[_b2].csv, images in vgimg/
  (screening verdicts written to data/obs11b/screen.csv: rid, verdict)
  python exps/obs11b_hardneg.py prepare      -> data/obs11b/{images, samples.csv, vlm_manifest.csv, human_check.csv}
  (Jetson) sudo -E python3 exps/phase5_accuracy.py --vlm <vlm> --mode render --manifest data/obs11b/vlm_manifest.csv
               --tag obs11b --levels 448 --resume  -> data/phase5b/raw_obs11b_<vlm>.csv (copy to data/obs11b/)
  python exps/obs11b_hardneg.py analyze      -> results/obs11b_{raw,metrics}.csv
Metrics per (model, category): TPR, hard-negative FPR (reported alone, never pooled with Obs. 1.1's easy negatives),
balanced accuracy, pair accuracy (both queries of a pair right), invalid rate, YES rate.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.paths import DATA, RESULTS  # noqa: E402
import obs11_grefcoco as O  # noqa: E402

OUT = DATA / "obs11b"
N_PAIRS = 25
N_CAND = 48
BATCH = 1                    # 2: a second candidate batch, skipping the images of batch 1
B2_N = {"colour": 12, "association": 36, "attribute": 15, "spatial": 12}
KINDS = ("colour", "attribute", "spatial", "association")
STATE_OPP = {"standing": "sitting", "sitting": "standing", "lying": "standing", "laying": "standing",
             "walking": "sitting", "running": "sitting", "open": "closed", "closed": "open"}
EMPTY_OPP = {"chair": "occupied", "bench": "occupied", "couch": "occupied"}       # empty -> ...; others: full
REL_OPP = {"on top of": "under", "on": "under", "under": "on", "behind": "in front of", "in front of": "behind",
           "above": "below", "below": "above"}
HOLDABLE = {"umbrella": "umbrella", "frisbee": "frisbee", "cell phone": "phone", "cup": "cup", "bottle": "bottle",
            "book": "book", "remote": "remote", "handbag": "bag", "backpack": "backpack", "kite": "kite",
            "tennis racket": "racket", "baseball bat": "bat", "baseball glove": "glove", "skateboard": "skateboard",
            "surfboard": "surfboard", "laptop": "laptop", "donut": "donut", "sandwich": "sandwich", "pizza": "pizza",
            "banana": "banana", "teddy bear": "teddy bear", "knife": "knife", "toothbrush": "toothbrush",
            "wine glass": "glass", "sports ball": "ball", "hot dog": "hot dog", "cake": "cake", "tie": "tie",
            "suitcase": "suitcase", "snowboard": "snowboard", "skis": "skis", "apple": "apple", "orange": "orange",
            "scissors": "scissors", "dog": "dog", "cat": "cat"}
WORD2CAT = {v: k for k, v in HOLDABLE.items()}
SIMILAR = [{"handbag", "backpack", "suitcase"}, {"cup", "wine glass", "bottle"}, {"donut", "cake", "sandwich",
           "hot dog", "pizza"}, {"skis", "snowboard"}, {"baseball bat", "baseball glove", "sports ball"}]
RIDE = {"bicycle", "motorcycle", "horse", "skateboard", "surfboard", "elephant", "umbrella", "skis", "snowboard"}
SURFACE = {"dining table", "chair", "couch", "bench", "bed", "toilet", "sink", "car", "truck", "suitcase"}
MIN_COLOUR_SHARE = 0.08


def load():
    G = json.loads((O.SRC / "grefs(unc).json").read_text())
    I = json.loads((O.SRC / "instances.json").read_text())
    cats = {c["id"]: c["name"] for c in I["categories"]}
    lex = O.lexicon(cats)
    pres = collections.defaultdict(collections.Counter)
    for a in I["annotations"]:
        pres[a["image_id"]][cats[a["category_id"]]] += 1
    words = collections.defaultdict(str)               # all expression text of an image (target and no-target)
    for g in G:
        words[g["image_id"]] += " " + " ".join(s["sent"].lower() for s in g["sentences"])
    return G, cats, lex, pres, words


def tokens(s):
    return [w for w in re.sub(r"[^a-z ]", " ", s.lower()).split() if w not in ("a", "an", "the")]


def candidates():
    G, cats, lex, pres, words = load()
    used = set(pd.read_csv(DATA / "obs11" / "samples.csv").image_id)
    if BATCH == 2:
        used |= set(pd.read_csv(OUT / "candidates.csv").image_id)
    sg = lambda w: (lambda n: n and not n[1])(O.noun(w, lex))          # noqa: E731
    cat_of = lambda w: O.noun(w, lex)[0]                                 # noqa: E731
    colour_freq = collections.defaultdict(collections.Counter)
    rows = []
    for g in G:
        if g.get("no_target"):
            continue
        for s in g["sentences"]:
            t = tokens(s["sent"])
            if len(t) == 2 and t[0] in O.COLOURS and sg(t[1]):
                colour_freq[cat_of(t[1])][t[0]] += 1
    for g in G:
        if g.get("no_target") or g["image_id"] in used:
            continue
        iid, W = g["image_id"], words[g["image_id"]]
        for s in g["sentences"]:
            t = tokens(s["sent"])
            j = " ".join(t)
            if not t or O.POSWORDS & set(t):
                continue
            base = dict(image_id=iid, file=g["file_name"], split=g["split"])
            # colour
            if len(t) == 2 and t[0] in O.COLOURS and sg(t[1]) and cat_of(t[1]) != "person":
                c = cat_of(t[1])
                if c in g_cats(g, cats):
                    tot = sum(colour_freq[c].values())
                    alts = [k for k, n in colour_freq[c].most_common() if k not in W.split() and k != t[0]
                            and n >= MIN_COLOUR_SHARE * tot and not ({k, t[0]} <= {"gray", "grey", "silver"})]
                    if alts:
                        rows.append(dict(base, kind="colour", cat=c, pos=j, neg=f"{alts[0]} {t[1]}"))
            # attribute / state
            if len(t) == 2 and sg(t[1]) and t[0] in STATE_OPP | {"empty": ""} or \
                    len(t) == 2 and sg(t[0]) and t[1] in STATE_OPP:
                st, nw = (t[0], t[1]) if t[0] in STATE_OPP or t[0] == "empty" else (t[1], t[0])
                if cat_of(nw) in g_cats(g, cats):
                    opp = EMPTY_OPP.get(cat_of(nw), "full") if st == "empty" else STATE_OPP[st]
                    if opp not in W.split():
                        rows.append(dict(base, kind="attribute", cat=cat_of(nw), pos=f"{st} {nw}", neg=f"{opp} {nw}"))
            # spatial
            m = re.fullmatch(r"(\w+) (on top of|in front of|on|under|behind|above|below) (\w+)", j)
            if m and sg(m.group(1)) and O.noun(m.group(3), lex) and cat_of(m.group(1)) in g_cats(g, cats) \
                    and pres[iid][cat_of(m.group(3))] > 0 and cat_of(m.group(3)) not in RIDE | {"cell phone"} \
                    and cat_of(m.group(1)) not in RIDE \
                    and (m.group(2) not in ("on", "on top of", "under") or cat_of(m.group(3)) in SURFACE):
                opp = REL_OPP[m.group(2)]
                if f" {opp} " not in f" {W} ":
                    rows.append(dict(base, kind="spatial", cat=cat_of(m.group(1)), pos=j,
                                     neg=f"{m.group(1)} {opp} {m.group(3)}"))
            # association
            m = re.fullmatch(r"(\w+) (holding|with) (\w+(?: bear| dog)?)", j)
            if m and sg(m.group(1)) and cat_of(m.group(1)) == "person":
                held = WORD2CAT.get(m.group(3)) or (O.noun(m.group(3), lex) or [None])[0]
                zs = sorted(k for k in pres[iid] if k in HOLDABLE and k != held and k != "person"
                            and HOLDABLE[k] not in W.split() and not any({k, held} <= g_ for g_ in SIMILAR))
                if held and held != "person" and zs:
                    z = zs[0]
                    rows.append(dict(base, kind="association", cat="person", pos=j,
                                     neg=f"{m.group(1)} {m.group(2)} {HOLDABLE[z]}", neg_obj=z))
    C = pd.DataFrame(rows).drop_duplicates(["image_id", "kind", "pos"])
    C = C[~(C.pos.str.split().str[0].isin(["white", "black", "brown"]) & (C.cat == "person"))]
    rng = np.random.default_rng(0)
    out = []
    for k in KINDS:
        g = C[C.kind == k].drop_duplicates("image_id")
        g = g.iloc[rng.permutation(len(g))]
        cap = 18 if k in ("attribute", "spatial", "association") else 6       # person-heavy kinds: keep variety
        per = collections.Counter()
        for r in g.itertuples():
            key = r.cat if k != "association" else r.pos.split()[-1]
            if per[key] >= cap:
                continue
            per[key] += 1
            out.append(r._asdict())
            if sum(per.values()) >= (N_CAND if BATCH == 1 else B2_N[k]):
                break
    C = pd.DataFrame(out).drop(columns="Index").reset_index(drop=True)
    C = C[~C.image_id.duplicated()].reset_index(drop=True)
    C["rid"] = [f"{k[:2]}{'' if BATCH == 1 else '2'}{i:03d}" for i, k in enumerate(C.kind)]
    OUT.mkdir(parents=True, exist_ok=True)
    C.to_csv(OUT / ("candidates.csv" if BATCH == 1 else "candidates_b2.csv"), index=False)
    print(C.groupby("kind").agg(n=("rid", "size"), cats=("cat", "nunique")).to_string())
    return C


def g_cats(g, cats):
    return {cats[c] for c in g["category_id"] if c in cats}


def sheets(dst):
    C = pd.read_csv(OUT / ("candidates.csv" if BATCH == 1 else "candidates_b2.csv"))
    (OUT / "coco").mkdir(parents=True, exist_ok=True)
    for k in KINDS:
        g = C[C.kind == k].reset_index(drop=True)
        for s in range(0, len(g), 12):
            can = Image.new("RGB", (4 * 336, 3 * 286), "white")
            d = ImageDraw.Draw(can)
            for i, r in enumerate(g.iloc[s:s + 12].itertuples()):
                src = OUT / "coco" / r.file
                if not src.exists():
                    O.fetch(r.file, r.image_id, src)
                im = O.letterbox(Image.open(src).convert("RGB")).resize((336, 252))
                x, y = (i % 4) * 336, (i // 4) * 286
                can.paste(im, (x, y + 32))
                d.text((x + 2, y + 2), f"{r.rid} +{r.pos}", fill="darkgreen")
                d.text((x + 2, y + 16), f"      -{r.neg}", fill="darkred")
            can.save(Path(dst) / f"hn_{k}_{s // 12}.png")


# ---------------- Visual Genome source (attribute / state and spatial relation) ----------------
VG = DATA / "vg"
VG_STATE = {   # attribute -> (opposite, allowed object names)
    "open": ("closed", {"door", "window", "laptop", "umbrella", "box", "book", "suitcase", "drawer", "cabinet", "gate",
                        "refrigerator", "fridge", "oven", "microwave", "blinds", "curtain", "toilet"}),
    "closed": ("open", {"door", "window", "laptop", "umbrella", "box", "book", "suitcase", "drawer", "cabinet", "gate",
                        "refrigerator", "fridge", "oven", "microwave", "blinds", "curtain", "toilet"}),
    "empty": ("full", {"glass", "plate", "bottle", "cup", "bowl", "basket", "jar", "vase", "tray"}),
    "full": ("empty", {"glass", "plate", "bottle", "cup", "bowl", "basket", "jar", "vase", "tray"}),
    "standing": ("lying", {"cat", "dog", "cow", "sheep", "horse", "zebra", "giraffe", "elephant", "bear"}),
    "lying": ("standing", {"cat", "dog", "cow", "sheep", "horse", "zebra", "giraffe", "elephant", "bear"}),
    "sitting": ("standing", {"man", "woman", "boy", "girl", "cat", "dog", "bird", "bear"}),
    "sliced": ("whole", {"apple", "orange", "banana", "tomato", "lemon", "cucumber", "onion", "bread", "cake"}),
    "whole": ("sliced", {"apple", "orange", "banana", "tomato", "lemon", "cucumber", "onion", "bread", "cake"}),
}
HUMAN = {"man", "woman", "boy", "girl", "person", "people", "child", "kid", "guy", "lady", "player", "men", "women"}
VG_REL = {"on": "under", "on top of": "under", "under": "on", "beneath": "on", "underneath": "on",
          "behind": "in front of", "in front of": "behind", "above": "below", "below": "above"}
UNDER_OK = {"table", "desk", "chair", "bench", "bed", "counter", "car", "truck", "umbrella", "shelf", "couch",
            "sofa", "stool", "cart", "bus", "tree"}
VG_NOUNS = {"table", "desk", "chair", "bench", "bed", "counter", "car", "truck", "bus", "umbrella", "shelf", "couch",
            "sofa", "stool", "cart", "tree", "cat", "dog", "bird", "horse", "cow", "sheep", "bag", "box", "ball",
            "book", "bottle", "cup", "mug", "bowl", "plate", "laptop", "keyboard", "mouse", "phone", "remote", "lamp",
            "pillow", "vase", "plant", "basket", "clock", "sign", "bicycle", "bike", "motorcycle", "boat", "train",
            "fence", "building", "pole", "tv", "monitor", "computer", "shoe", "hat", "toy", "teddy bear", "suitcase",
            "backpack", "chair", "pizza", "cake", "banana", "apple", "orange", "sandwich", "glass", "knife", "fork",
            "spoon", "towel", "rug", "blanket", "toilet", "sink", "skateboard", "surfboard", "kite", "frisbee",
            "elephant", "giraffe", "zebra", "bear", "bucket", "trash can", "cone", "hydrant", "fire hydrant", "bin"}


def vg_load():
    A = json.loads((VG / "attributes.json").read_text())
    R = json.loads((VG / "relationships.json").read_text())
    I = {i["image_id"]: i for i in json.loads((VG / "image_data.json").read_text())}
    return A, R, I


def vg_name(o):
    n = (o.get("names") or [o.get("name", "")])[0].strip().lower()
    return re.sub(r"\s+", " ", n)


def vg_candidates():
    A, R, I = vg_load()
    used = set(pd.read_csv(DATA / "obs11" / "samples.csv").image_id) | set(pd.read_csv(OUT / "candidates.csv").image_id)
    seen_vg = set(pd.read_csv(OUT / "vg_candidates.csv").image_id) if BATCH == 2 else set()
    counts, attrs = {}, {}
    for im in A:
        c, at = collections.Counter(), collections.defaultdict(set)
        for o in im["attributes"]:
            n = vg_name(o)
            c[n] += 1
            for a in o.get("attributes") or []:
                at[n].add(a.strip().lower())
        counts[im["image_id"]], attrs[im["image_id"]] = c, at
    ok_img = lambda i: I[i]["coco_id"] not in used and I[i]["width"] >= 400 and i not in seen_vg   # noqa: E731
    rows = []
    for im in A:
        i = im["image_id"]
        if not ok_img(i):
            continue
        c, at = counts[i], attrs[i]
        humans = sum(c[h] for h in HUMAN)
        for o in im["attributes"]:
            n = vg_name(o)
            for a in {x.strip().lower() for x in o.get("attributes") or []}:
                a = "lying" if a in ("laying", "lying down") else a
                if a not in VG_STATE or n not in VG_STATE[a][1] or c[n] != 1:
                    continue
                opp = VG_STATE[a][0]
                if n in HUMAN and humans != 1:
                    continue
                if opp in at[n] or (opp == "lying" and {"laying", "lying down"} & at[n]):
                    continue
                if a == "empty" and n in ("chair", "bench", "seat"):
                    continue
                rows.append(dict(kind="attribute", image_id=i, file=I[i]["url"], cat=n, pos=f"{a} {n}",
                                 neg=f"{opp} {n}", source="vg", split=""))
    for im in R:
        i = im["image_id"]
        if not ok_img(i):
            continue
        c = counts.get(i, collections.Counter())
        for r in im["relationships"]:
            p = r["predicate"].strip().lower()
            sn, on = vg_name(r["subject"]), vg_name(r["object"])
            if p not in VG_REL or sn not in VG_NOUNS or on not in VG_NOUNS or sn == on:
                continue
            if c[sn] != 1 or c[on] != 1 or sum(c[h] for h in HUMAN) > 3:
                continue
            q = "on" if p == "on top of" else ("under" if p in ("beneath", "underneath") else p)
            opp = VG_REL[q]
            if "under" in (q, opp) and on not in UNDER_OK:
                continue
            art = "an" if on[0] in "aeiou" else "a"
            rows.append(dict(kind="spatial", image_id=i, file=I[i]["url"], cat=sn, pos=f"{sn} {q} {art} {on}",
                             neg=f"{sn} {opp} {art} {on}", source="vg", split="", rel=q))
    C = pd.DataFrame(rows).drop_duplicates(["image_id", "kind", "pos"])
    rng = np.random.default_rng(0)
    out = []
    for k, key, cap in (("attribute", "pos", 3), ("spatial", "rel", 18)):
        g = C[C.kind == k].drop_duplicates("image_id")
        g = g.iloc[rng.permutation(len(g))]
        per, per_cat = collections.Counter(), collections.Counter()
        for r in g.itertuples():
            st = r.pos.split()[0] if k == "attribute" else r.rel
            if per[r.pos] >= 1 or per_cat[(st, r.cat)] >= cap or per[st] >= (10 if k == "attribute" else 18):
                continue
            per[r.pos] += 1
            per[st] += 1
            per_cat[(st, r.cat)] += 1
            out.append(r._asdict())
            if sum(1 for x in out if x["kind"] == k) >= (60 if BATCH == 1 else B2_N[k]):
                break
    V = pd.DataFrame(out).drop(columns="Index").reset_index(drop=True)
    V["rid"] = [f"{'v' if BATCH == 1 else 'w'}{k[:2]}{i:03d}" for i, k in enumerate(V.kind)]
    V.to_csv(OUT / ("vg_candidates.csv" if BATCH == 1 else "vg_candidates_b2.csv"), index=False)
    print(V.groupby("kind").agg(n=("rid", "size"), cats=("cat", "nunique")).to_string())
    print(V.pos.str.split().str[0].value_counts().head(12).to_dict() if len(V) else "")
    return V


def vg_sheets(dst):
    import urllib.request
    V = pd.read_csv(OUT / ("vg_candidates.csv" if BATCH == 1 else "vg_candidates_b2.csv"))
    (OUT / "vgimg").mkdir(parents=True, exist_ok=True)
    for k in ("attribute", "spatial"):
        g = V[V.kind == k].reset_index(drop=True)
        for s in range(0, len(g), 12):
            can = Image.new("RGB", (4 * 336, 3 * 286), "white")
            d = ImageDraw.Draw(can)
            for i, r in enumerate(g.iloc[s:s + 12].itertuples()):
                src = OUT / "vgimg" / f"{r.image_id}.jpg"
                if not src.exists():
                    urllib.request.urlretrieve(r.file, src)
                im = O.letterbox(Image.open(src).convert("RGB")).resize((336, 252))
                x, y = (i % 4) * 336, (i // 4) * 286
                can.paste(im, (x, y + 32))
                d.text((x + 2, y + 2), f"{r.rid} +{r.pos}", fill="darkgreen")
                d.text((x + 2, y + 16), f"      -{r.neg}", fill="darkred")
            can.save(Path(dst) / f"vg_{k}_{s // 12}.png")


def prepare():
    hc = OUT / "human_check.csv"
    if hc.exists() and (pd.read_csv(hc, dtype=str, keep_default_na=False).get("human_answer", pd.Series(dtype=str)) != "").any():
        raise SystemExit(f"{hc} already holds human answers; refusing to overwrite it (move it away first).")
    # colour + association from gRefCOCO (COCO images); attribute + spatial from Visual Genome
    G = pd.concat([pd.read_csv(OUT / f) for f in ("candidates.csv", "candidates_b2.csv")])
    G = G[G.kind.isin(["colour", "association"])].assign(source="gref")
    G["path"] = [str(OUT / "coco" / f) for f in G.file]
    VG = pd.concat([pd.read_csv(OUT / f) for f in ("vg_candidates.csv", "vg_candidates_b2.csv")])
    VG = VG[VG.kind.isin(["attribute", "spatial"])].assign(source="vg", split="vg")
    VG["path"] = [str(OUT / "vgimg" / f"{i}.jpg") for i in VG.image_id]
    C = pd.concat([G, VG], ignore_index=True)
    C["uimg"] = C.source + ":" + C.image_id.astype(str)
    V = pd.read_csv(OUT / "screen.csv").drop_duplicates("rid", keep="last")
    C = C.merge(V, on="rid")
    C = C[C.verdict == "keep"]
    rng = np.random.default_rng(1)
    picks = []
    for _, g in C.groupby("kind"):
        g = g.iloc[rng.permutation(len(g))].drop_duplicates("uimg")     # distinct images within a kind
        g = g[~g.uimg.isin(pd.concat(picks).uimg if picks else [])]      # and across kinds
        picks.append(g.head(N_PAIRS))
    S = pd.concat(picks)
    short = S.groupby("kind").size()
    if (short < N_PAIRS).any():
        print("WARNING: fewer than", N_PAIRS, "kept pairs:", short.to_dict())
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in enumerate(S.itertuples()):
        pid = f"{r.kind[:3]}_{i:03d}"
        O.letterbox(Image.open(r.path).convert("RGB")).save(OUT / "images" / f"{pid}.png")
        for lab, e in (("YES", r.pos), ("NO", r.neg)):
            rows.append(dict(qid=f"{pid}_{lab}", pair=pid, kind=r.kind, cat=r.cat, image_id=r.uimg, source=r.source, rid=r.rid, expr=e,
                             label=lab, image="obs11b/images/" + pid + ".png", split=r.split,
                             prompt=O.PROMPT.format(art="an" if e[0] in "aeiou" else "a", expr=e)))
    Q = pd.DataFrame(rows)
    Q.to_csv(OUT / "samples.csv", index=False)
    Q.assign(render_id=Q.qid, n_decode=8)[["render_id", "image", "prompt", "label", "n_decode"]] \
        .to_csv(OUT / "vlm_manifest.csv", index=False)
    Q.assign(image_file=Q.image, human_answer="", human_unclear="", human_notes="")[
        ["qid", "kind", "image_file", "prompt", "human_answer", "human_unclear", "human_notes"]] \
        .sample(frac=1, random_state=0).to_csv(OUT / "human_check.csv", index=False)   # shuffled: label not implied
    print(Q.groupby(["kind", "label"]).size().unstack().to_string(), "\nimages:", Q.image_id.nunique())


def analyze():
    S = pd.read_csv(OUT / "samples.csv")
    rows = []
    for f in sorted(OUT.glob("raw_obs11b_*.csv")):
        R = pd.read_csv(f, keep_default_na=False, na_values=[""])
        rows.append(R[R.status == "ok"][["vlm", "id", "text"]])
    D = pd.concat(rows).rename(columns={"id": "qid"}).merge(S, on="qid")
    D["answer"] = D.text.map(O.parse)
    D["correct"] = (D.answer == D.label).astype(int)
    D.to_csv(RESULTS / "obs11b_raw.csv", index=False)
    out = []
    for v, gv in D.groupby("vlm"):
        for k, g in list(gv.groupby("kind")) + [("all", gv)]:
            m = O.metrics(g)
            pair = g.groupby("pair").correct.min().mean()
            out.append(dict(vlm=v, kind=k, pairs=g.pair.nunique(), TPR=m["TPR"], hardneg_FPR=m["FPR"],
                            FPR_lo=m["FPR_lo"], FPR_hi=m["FPR_hi"], balanced_acc=m["balanced_acc"],
                            pair_acc=pair, invalid_rate=m["invalid_rate"], yes_rate=m["yes_rate"]))
    M = pd.DataFrame(out)
    M.to_csv(RESULTS / "obs11b_metrics.csv", index=False)
    pd.set_option("display.width", 200)
    print(M.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["candidates", "vg_candidates", "prepare", "analyze"])
    ap.add_argument("--sheets", default="")
    ap.add_argument("--batch", type=int, default=1)
    a = ap.parse_args()
    BATCH = a.batch
    if a.step == "candidates":
        candidates()
        if a.sheets:
            sheets(a.sheets)
    elif a.step == "vg_candidates":
        vg_candidates()
        if a.sheets:
            vg_sheets(a.sheets)
    else:
        globals()[a.step]()
