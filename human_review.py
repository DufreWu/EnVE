"""Local human-review tool for the Obs. 1.1 / 1.1b / 1.2 YES-NO query sets.

    streamlit run human_review.py

Reads data/<set>/human_check.csv (default set: obs11b) and the images the VLM received (data/<set>/images/*.png,
448 x 336 letterboxed). One page = one image with all its queries (Obs. 1.1b / 1.2: the positive and the hard negative)
in a fixed per-image random order. The qid, the expected answer and any model output are never shown.

Answers are written back into the same human_check.csv on "Save & Next": only human_answer / human_unclear /
human_notes of that page's rows change; row order, qid and every other column are kept (a one-time copy
human_check.orig.csv is made before the first write). VLM outputs (results/<set>_raw.csv) are only read, on the
Statistics tab, and the statistics are written to a separate file results/<set>_human_metrics.csv.
Nothing in this tool fills in an answer: every human_answer comes from a click.

Set "obs13seq_screen" (Obs. 1.3 asset screening, data/obs13seq/human_check_screen.csv): one page = one rendered
frame; the reviewer types the object category and colour seen and marks whether each is unambiguous. The rendered
identity (rendered_as / traj) is never shown on the review page. Only human_category / human_colour /
category_unambiguous_yes_no / colour_unambiguous_yes_no / notes of that row change (a one-time copy
human_check_screen.orig.csv is made before the first write).
"""
from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("HUMAN_REVIEW_DATA", ROOT / "data"))          # override only for testing on a copy
RESULTS = Path(os.environ.get("HUMAN_REVIEW_RESULTS", ROOT / "results"))
SETS = [s for s in ("obs11b", "obs12", "obs11") if (DATA / s / "human_check.csv").exists()]
PRIORITY = ["colour", "attribute", "state", "association", "spatial", "L1", "L2", "L3"]
CHOICES = ["YES", "NO", "UNCERTAIN"]
HUMAN_COLS = ["human_answer", "human_unclear", "human_notes"]
SCREEN_SET = "obs13seq_screen"
SCREEN_CSV = DATA / "obs13seq" / "human_check_screen.csv"
SCREEN_COLS = ["human_category", "human_colour", "category_unambiguous_yes_no", "colour_unambiguous_yes_no", "notes"]
if SCREEN_CSV.exists():
    SETS.append(SCREEN_SET)


# ---------------- data ----------------
def csv_path(s):
    return DATA / s / "human_check.csv"


def load(s):
    return pd.read_csv(csv_path(s), dtype=str, keep_default_na=False)


def group_col(df):
    return "kind" if "kind" in df.columns else ("level" if "level" in df.columns else None)


def save_rows(s, updates):
    """updates: {qid: {col: value}}. Re-reads the file so nothing else is touched; atomic replace."""
    p = csv_path(s)
    orig = p.with_name("human_check.orig.csv")
    if not orig.exists():
        shutil.copy2(p, orig)
    df = load(s)
    for c in HUMAN_COLS:
        if c not in df.columns:
            df[c] = ""
    idx = {q: i for i, q in enumerate(df.qid)}
    for q, vals in updates.items():
        for c, v in vals.items():
            df.at[idx[q], c] = v
    tmp = p.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, p)


def pages(df, kinds):
    """Image pages in review order: priority kinds first, then the CSV order of each image's first row."""
    gc = group_col(df)
    first = {}
    for i, r in df.iterrows():
        first.setdefault(r.image_file, (r[gc] if gc else "", i))
    out = [(img, k, i) for img, (k, i) in first.items() if not kinds or k in kinds]
    rank = {k: j for j, k in enumerate(PRIORITY)}
    out.sort(key=lambda t: (rank.get(t[1], 99), t[2]))
    return [img for img, _, _ in out]


def page_rows(df, img):
    rows = df[df.image_file == img].copy()
    order = list(rows.index)
    random.Random(img).shuffle(order)            # fixed per image, independent of label
    return rows.loc[order]


def done(df, img):
    return bool((df.loc[df.image_file == img, "human_answer"] != "").all())


@st.cache_data
def native_lookup(s):
    """image_file -> original-resolution image (no box drawn), when it can be found; else absent."""
    m = {}
    sp = DATA / s / "samples.csv"
    if not sp.exists():
        return m
    S = pd.read_csv(sp, dtype=str, keep_default_na=False)
    if s == "obs11b" and "rid" in S.columns:
        files = {}
        for f in ("candidates.csv", "candidates_b2.csv"):
            if (DATA / s / f).exists():
                C = pd.read_csv(DATA / s / f, dtype=str)
                files.update(dict(zip(C.rid, C.file)))
        for r in S.itertuples():
            src, iid = (r.image_id.split(":", 1) + [""])[:2]
            p = DATA / s / "coco" / files.get(r.rid, "") if src == "gref" else DATA / s / "vgimg" / f"{iid}.jpg"
            if p.is_file():
                m[r.image] = str(p)
    elif s == "obs12":
        for r in S.itertuples():
            p = DATA / s / "vgimg" / f"{r.image_id}.jpg"
            if p.is_file():
                m[r.image] = str(p)
    return m


# ---------------- statistics ----------------
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def rates(g, truth):
    pos, neg = g[g[truth] == "YES"], g[g[truth] == "NO"]
    tp, fp = int((pos.answer == "YES").sum()), int((neg.answer == "YES").sum())
    tpr = tp / len(pos) if len(pos) else np.nan
    fpr = fp / len(neg) if len(neg) else np.nan
    out = dict(n_pos=len(pos), n_neg=len(neg), TPR=tpr, TPR_lo=wilson(tp, len(pos))[0], TPR_hi=wilson(tp, len(pos))[1],
               FPR=fpr, FPR_lo=wilson(fp, len(neg))[0], FPR_hi=wilson(fp, len(neg))[1],
               balanced_acc=(tpr + 1 - fpr) / 2)
    if "pair" in g.columns:
        full = g.groupby("pair").filter(lambda x: len(x) == 2)          # both queries of the pair kept
        pc = (full.answer == full[truth]).groupby(full.pair).all()
        lo, hi = wilson(int(pc.sum()), len(pc))
        out.update(pairs=len(pc), pair_acc=pc.mean() if len(pc) else np.nan, pair_lo=lo, pair_hi=hi)
    return out


def statistics(s):
    H = load(s)
    gc = group_col(H)
    S = pd.read_csv(DATA / s / "samples.csv", dtype=str, keep_default_na=False)
    keep = ["qid", "label"] + [c for c in ("pair", "kind", "level", "bin") if c in S.columns]
    A = H[["qid", "human_answer", "human_unclear"]].merge(S[keep], on="qid")
    rev = A[A.human_answer != ""]
    agree_rows = []
    for k, g in list(rev.groupby(gc)) + [("all", rev)] if len(rev) else []:
        sure = g[g.human_answer != "UNCERTAIN"]
        a = int((sure.human_answer == sure.label).sum())
        lo, hi = wilson(a, len(sure))
        agree_rows.append(dict(group=k, reviewed=len(g), uncertain=int((g.human_answer == "UNCERTAIN").sum()),
                               unclear=int((g.human_unclear != "").sum()), agree=a, compared=len(sure),
                               agreement=a / len(sure) if len(sure) else np.nan, agree_lo=lo, agree_hi=hi))
    agree = pd.DataFrame(agree_rows)
    rp = RESULTS / f"{s}_raw.csv"
    model = pd.DataFrame()
    if rp.exists() and len(rev):
        R = pd.read_csv(rp, dtype=str, keep_default_na=False)[["vlm", "qid", "answer"]]
        D = R.merge(A, on="qid")
        D = D[(D.human_answer != "") & (D.human_answer != "UNCERTAIN")]
        rows = []
        for v, gv in D.groupby("vlm"):
            for k, g in list(gv.groupby(gc)) + [("all", gv)]:
                # (a) original label, only queries whose label the reviewer confirmed
                rows.append(dict(vlm=v, group=k, truth="label, human-confirmed only",
                                 **rates(g[g.human_answer == g.label], "label")))
                # (b) the human answer as ground truth
                rows.append(dict(vlm=v, group=k, truth="human answer", **rates(g, "human_answer")))
        model = pd.DataFrame(rows)
    return agree, model


# ---------------- Obs. 1.3 asset screening ----------------
def screen_load():
    return pd.read_csv(SCREEN_CSV, dtype=str, keep_default_na=False)


def screen_save(image, vals):
    """vals: {col: value} for the row of `image`. Re-reads the file; atomic replace; only SCREEN_COLS change."""
    orig = SCREEN_CSV.with_name("human_check_screen.orig.csv")
    if not orig.exists():
        shutil.copy2(SCREEN_CSV, orig)
    df = screen_load()
    i = df.index[df.image == image]
    assert len(i) == 1, image
    for c in SCREEN_COLS:
        df.at[i[0], c] = vals[c]
    tmp = SCREEN_CSV.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, SCREEN_CSV)


def screen_done(r):
    return all(r[c] != "" for c in SCREEN_COLS if c != "notes")


def screen_stats(df):
    """Compare the typed category / colour with the rendered identity (shown only here, after review)."""
    rev = df[df.apply(screen_done, axis=1)].copy()
    if not len(rev):
        return pd.DataFrame(), pd.DataFrame()
    rev["r_colour"] = rev.rendered_as.str.split().str[0].str.lower()
    rev["r_cat"] = rev.rendered_as.str.split().str[-1].str.lower()
    rev["cat_match"] = [rc in h.lower() for rc, h in zip(rev.r_cat, rev.human_category)]
    rev["colour_match"] = [rc in h.lower() for rc, h in zip(rev.r_colour, rev.human_colour)]
    per = rev.groupby("rendered_as").agg(frames=("image", "size"), cat_match=("cat_match", "mean"),
                                         colour_match=("colour_match", "mean"),
                                         cat_unambiguous=("category_unambiguous_yes_no", lambda x: (x == "yes").mean()),
                                         colour_unambiguous=("colour_unambiguous_yes_no", lambda x: (x == "yes").mean()),
                                         typed_category=("human_category", lambda x: " | ".join(sorted(set(x)))),
                                         typed_colour=("human_colour", lambda x: " | ".join(sorted(set(x))))).reset_index()
    flag = rev[~rev.cat_match | ~rev.colour_match | (rev.category_unambiguous_yes_no == "no")
               | (rev.colour_unambiguous_yes_no == "no")][["image", "rendered_as"] + SCREEN_COLS]
    return per, flag


def screen_ui(img_width):
    df = screen_load()
    order = list(df.index)
    random.Random("obs13seq_screen").shuffle(order)            # fixed order, independent of the rendered identity
    n_done = int(df.apply(screen_done, axis=1).sum())
    st.sidebar.progress(n_done / len(df), text=f"{n_done} / {len(df)} frames reviewed")
    tab_r, tab_s = st.tabs(["Review", "Statistics"])
    with tab_r:
        key = "pos_screen"
        if key not in st.session_state:
            st.session_state[key] = next((k for k, i in enumerate(order) if not screen_done(df.loc[i])), 0)
        k = min(st.session_state[key], len(order) - 1)
        r = df.loc[order[k]]
        c1, c2 = st.columns([3, 2])
        with c1:
            st.caption(f"Frame {k + 1} / {len(order)}" + ("  ·  reviewed" if screen_done(r) else ""))
            st.image(str(DATA / r.image), width=img_width)
        with c2:
            st.markdown("Describe the **main object** in the image (the one the image is about).")
            yn = ["yes", "no"]
            cat = st.text_input("Object category you see (e.g. box, chair, cone, barrel)", value=r.human_category,
                                key=f"sc_c_{k}")
            col = st.text_input("Colour you see", value=r.human_colour, key=f"sc_o_{k}")
            cu = st.radio("Is the category unambiguous?", yn, horizontal=True, key=f"sc_cu_{k}",
                          index=yn.index(r.category_unambiguous_yes_no) if r.category_unambiguous_yes_no in yn else None)
            ou = st.radio("Is the colour unambiguous?", yn, horizontal=True, key=f"sc_ou_{k}",
                          index=yn.index(r.colour_unambiguous_yes_no) if r.colour_unambiguous_yes_no in yn else None)
            notes = st.text_input("Notes", value=r.notes, key=f"sc_n_{k}")
            b1, b2, b3 = st.columns(3)
            if b1.button("◀ Previous", disabled=k == 0, use_container_width=True):
                st.session_state[key] = k - 1
                st.rerun()
            if b2.button("Skip ▶", use_container_width=True):
                st.session_state[key] = min(k + 1, len(order) - 1)
                st.rerun()
            if b3.button("Save & Next ✔", type="primary", use_container_width=True):
                if not cat.strip() or not col.strip() or cu is None or ou is None:
                    st.warning("Fill in category, colour and both yes/no questions.")
                else:
                    screen_save(r.image, dict(human_category=cat.strip(), human_colour=col.strip(),
                                              category_unambiguous_yes_no=cu, colour_unambiguous_yes_no=ou,
                                              notes=notes.strip()))
                    st.session_state[key] = min(k + 1, len(order) - 1)
                    st.rerun()
    with tab_s:
        st.markdown("Typed category / colour vs the rendered identity (match = rendered word contained in the typed "
                    "text, case-insensitive; check the flagged rows by eye). Shown only on this tab.")
        if st.button("Compute statistics"):
            per, flag = screen_stats(screen_load())
            if not len(per):
                st.info("No reviewed frames yet.")
            else:
                st.subheader("Per rendered object")
                st.dataframe(per.round(3))
                st.subheader("Flagged frames (mismatch or marked ambiguous)")
                st.dataframe(flag)
                out = RESULTS / "obs13seq_screen_human_summary.csv"
                pd.concat([per.assign(table="per_object"), flag.assign(table="flagged")]).to_csv(out, index=False)
                st.caption(f"Saved to {out}")


# ---------------- UI ----------------
st.set_page_config(page_title="Human review", layout="wide")
if not SETS:
    st.error("No data/<set>/human_check.csv found.")
    st.stop()
s = st.sidebar.selectbox("Query set", SETS, index=0)
if s == SCREEN_SET:
    screen_ui(st.sidebar.slider("Display width (px)", 448, 1344, 896, step=112))
    st.stop()
df = load(s)
gc = group_col(df)
kinds_all = sorted(df[gc].unique(), key=lambda k: PRIORITY.index(k) if k in PRIORITY else 99) if gc else []
kinds = st.sidebar.multiselect("Filter by kind", kinds_all, default=kinds_all)
show_native = st.sidebar.toggle("Show original-resolution image", value=False,
                                help="Default: the 448×336 image the VLM received.")
img_width = st.sidebar.slider("Display width (px)", 448, 1344, 896, step=112)

P = pages(df, kinds)
n_done = sum(done(df, img) for img in P)
st.sidebar.progress(n_done / len(P) if P else 0.0, text=f"{n_done} / {len(P)} images reviewed")
if gc:
    prog = pd.DataFrame([(df.loc[df.image_file == img, gc].iloc[0], done(df, img)) for img in pages(df, [])],
                        columns=["kind", "done"]).groupby("kind", sort=False).done.agg(["sum", "size"])
    st.sidebar.dataframe(prog.rename(columns={"sum": "reviewed", "size": "images"}))

tab_review, tab_stats = st.tabs(["Review", "Statistics"])

with tab_review:
    if not P:
        st.info("No images match the filter.")
        st.stop()
    key = f"pos_{s}_{'|'.join(kinds)}"
    if key not in st.session_state:                      # resume at the first unfinished image
        st.session_state[key] = next((i for i, img in enumerate(P) if not done(df, img)), 0)
    i = min(st.session_state[key], len(P) - 1)
    img = P[i]
    rows = page_rows(df, img)

    c1, c2 = st.columns([3, 2])
    with c1:
        st.caption(f"Image {i + 1} / {len(P)}" + ("  ·  reviewed" if done(df, img) else ""))
        nat = native_lookup(s).get(img) if show_native else None
        st.image(nat or str(DATA / img), width=img_width)
        if show_native and not nat:
            st.caption("Original not available; showing the VLM input.")
    with c2:
        answers = {}
        for j, r in enumerate(rows.itertuples()):
            st.markdown(f"**Q{j + 1}.** {r.prompt}")
            prev = r.human_answer if r.human_answer in CHOICES else None
            answers[r.qid] = dict(
                human_answer=st.radio(f"Answer Q{j + 1}", CHOICES, horizontal=True, label_visibility="collapsed",
                                      index=CHOICES.index(prev) if prev else None, key=f"a_{s}_{img}_{j}"),
                human_unclear="1" if st.checkbox("Unclear (image or question)", value=r.human_unclear != "",
                                                 key=f"u_{s}_{img}_{j}") else "",
                human_notes=st.text_input("Notes", value=r.human_notes, key=f"n_{s}_{img}_{j}"))
            st.divider()
        b1, b2, b3 = st.columns(3)
        if b1.button("◀ Previous", disabled=i == 0, use_container_width=True):
            st.session_state[key] = i - 1
            st.rerun()
        if b2.button("Skip ▶", use_container_width=True):
            st.session_state[key] = min(i + 1, len(P) - 1)
            st.rerun()
        if b3.button("Save & Next ✔", type="primary", use_container_width=True):
            if any(a["human_answer"] is None for a in answers.values()):
                st.warning("Answer every question (UNCERTAIN is allowed).")
            else:
                save_rows(s, answers)
                st.session_state[key] = min(i + 1, len(P) - 1)
                st.rerun()

with tab_stats:
    st.markdown("Agreement of the human answers with the dataset labels, and the VLM metrics re-computed on the "
                "reviewed queries (UNCERTAIN excluded). Wilson 95 % CI. VLM outputs are read from "
                f"`results/{s}_raw.csv` and never modified.")
    if st.button("Compute statistics"):
        agree, model = statistics(s)
        st.subheader("Label agreement")
        st.dataframe(agree.round(3) if len(agree) else pd.DataFrame({"info": ["no reviewed queries yet"]}))
        if len(model):
            st.subheader("VLM metrics on reviewed queries")
            st.dataframe(model.round(3))
            out = RESULTS / f"{s}_human_metrics.csv"
            pd.concat([agree.assign(table="agreement"), model.assign(table="model")]).to_csv(out, index=False)
            st.caption(f"Saved to {out}")
        elif not (RESULTS / f"{s}_raw.csv").exists():
            st.info(f"results/{s}_raw.csv not found (run the analysis step first).")
