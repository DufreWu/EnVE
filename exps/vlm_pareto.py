"""Accuracy-latency-energy Pareto frontier of the frozen Qwen2.5-VL-3B-Instruct for semantic navigation decisions.

Grid (defaults):
    scenes        --n 48 single-junction decision scenes (12 per profile: random, office, warehouse, hospital;
                  env_hil/profiles/*.yaml): a straight 22 m approach to a T / cross junction with a direction
                  sign over it (destination per branch, profile `labels`), wall objects and clutter as in the
                  generator; the correct branch leads to the task's target; answer order shuffled per scene
    resolution    224, 336, 448, 672 px wide (4:3); every frame is rendered at 672 and downsampled (a camera
                  integrates over its pixels), with the ray-cast camera (env_hil.camera) or Isaac Sim (--renderer)
    images        1, 2, 4: the last n frames before the query, spaced --spacing m apart along the approach (oldest
                  first), the newest at the observation distance
    distance      3, 5, 8, 10, 15 m: camera -> sign (horizontal)
    GPU clock     918 MHz (CPU --cpu 1984 MHz); weights frozen, greedy decoding, --n-act 8 new tokens
Sign types: name (random, hospital: the destination is written on the sign) and range (office, warehouse: a
room / rack range that contains the target, one more reasoning step); reported separately.
Answer protocols (--protocol; results of both go to the same raw CSV and the same Pareto analysis):
    direct   "... Answer with one word." -> the first allowed action in the output (env_hil.scenario.parse), n_act 8
    cot      one or two free sentences (which row leads there, where its arrow points), then "Action: X";
             budgets 16 32 48 64 96 tokens; generation stops at the action; latency / energy beyond the measured
             32 tokens extrapolated with the per-token decode cost (16 -> 32)
    reason   the sign row that leads to the destination first, then "Action: X" (grounding before deciding);
             output budgets --budgets 16 32 tokens: one greedy generation, truncated (greedy output is
             prefix-consistent); no "Action:" within the budget = no answer (wrong)
    json     structured output {"row", "arrow", "action"}; budgets 32 48 64. Besides the action, the extraction
             is scored: valid (parseable object with an action), row_ok (the extracted row names the correct
             branch's destination), arrow_ok (its arrow direction matches the correct branch) ->
             results/vlm_extract{tag}.csv
Prompts, parsing and the stop condition are env_hil.scenario.PROTOCOLS / parse_answer / action_done (the same as
the closed loop); n_out = tokens generated until the action is complete (or the budget).
accuracy = share of the correct branch (STOP and no answer count as wrong).
Latency / energy per query:
    --backend local   answers from the local model (transformers, this GPU); latency (time to the n_act-th token)
                      and board energy from the Jetson measurements data/vlm_matrix.csv at (cpu, 918 MHz, res,
                      n_img, n_txt bucket of the real prompt), median over the repetitions. They do not depend on
                      the distance; only the accuracy does. (Jetson runs the Q4_K_M GGUF, here bf16 weights.)
    --backend gguf    answers from the Jetson's weights and runtime (Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf + f16 mmproj,
                      llama.cpp, exps/vlm_bench.VlmRunner, same prompt format) on this GPU; latency / energy as local
    --backend remote  everything from the board (env_hil/vlm_server.py --engine jetson): measured per query
Outputs: results/vlm_pareto_raw.csv (per query, resumable), results/vlm_pareto.csv (per configuration),
paper/figs/vlm_pareto.pdf (+ results/vlm_pareto.png), paper/figs/vlm_acc_distance.pdf, paper/tables/vlm_pareto.tex

  python exps/vlm_pareto.py                                  # full grid, one-word answers (~2900 queries)
  python exps/vlm_pareto.py --protocol reason                # same grid, sign row + action, 16 / 32 tokens
  python exps/vlm_pareto.py --n 8 --dist 5 15 --res 224 672  # quick look
  python exps/vlm_pareto.py --analyze                        # figures / tables from the raw CSV only
  ~/miniconda3/envs/env_isaacsim/bin/python exps/vlm_pareto.py --renderer isaac --tag isaac
  ~/miniconda3/envs/env_llama/bin/python exps/vlm_pareto.py --backend gguf --tag q4 [--protocol cot]
"""
import argparse
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env_hil import config as C  # noqa: E402
from env_hil.gen_routes import ARROW, DIRS, LABELS, SIGN_Z, TURN, _decor, load_profile, r2, rect  # noqa: E402
from env_hil.scenario import Scenario, action_done  # noqa: E402
from utils.paths import DATA, PAPER, RESULTS  # noqa: E402

PROFILES = ["random", "office", "warehouse", "hospital"]
N_TXT = (32, 128, 512)
L_APPROACH = 22.0


def build_scene(profile, k, seed):
    """Single-junction decision scene k of a profile: (scenario config dict, meta)."""
    P = load_profile(profile)
    rng = np.random.default_rng([seed, zlib.crc32(profile.encode()), k])
    w = float(P.get("corridor_width") or 2.4)
    opts = (["LEFT", "RIGHT", "STRAIGHT"] if rng.random() < 0.4 else
            [["LEFT", "RIGHT"], ["LEFT", "STRAIGHT"], ["RIGHT", "STRAIGHT"]][int(rng.integers(3))])
    good = opts[k % len(opts)] if rng.random() < 0.5 else str(rng.choice(opts))   # roughly balanced answers
    labels = LABELS[P["labels"]["style"]](rng, opts, good, P["labels"], P["target"])
    names = list(P["classes"])
    cname = str(rng.choice(names, p=[P["classes"][c]["p"] for c in names]))
    cls = P["classes"][cname]
    hint = str(rng.choice(cls["hints"]))
    q = np.array([L_APPROACH, 0.0])
    free = [rect(np.zeros(2), q, w)]
    actions, order = {}, list(opts)
    rng.shuffle(order)                                    # answer order in the question
    for i, o in enumerate(order):
        e = q + 6.0 * DIRS[TURN[o] % 4]
        free.append(rect(q, e, w))
        actions[o] = {"path": [r2(e)], "goal": P["target"] if o == good else f"{labels[o]}#{i}"}
    text = "\n".join(ARROW[o].format(labels[o]) for o in ("LEFT", "STRAIGHT", "RIGHT") if o in opts)
    c = q + (w / 2 - 0.15) * DIRS[0]
    half, n_perp = 0.48 * w, DIRS[1]
    a0, a1 = c - half * n_perp - 0.04 * DIRS[0], c + half * n_perp + 0.04 * DIRS[0]
    objects = [{"name": "sign_00", "rect": r2([min(a0[0], a1[0]), min(a0[1], a1[1]), max(a0[0], a1[0]),
                                               max(a0[1], a1[1])]),
                "z": list(SIGN_Z), "color": P["sign_color"], "text": text}]
    objects += _decor(P.get("decor"), np.zeros(2), q, 0, w, rng, "a")
    if cls.get("clutter"):
        for sgn in (1, -1):
            bc = q - (w / 2 + 0.6) * DIRS[0] + sgn * (w / 2 - 0.3) * n_perp
            objects.append({"name": f"box_{'l' if sgn > 0 else 'r'}",
                            "rect": r2([bc[0] - 0.22, bc[1] - 0.22, bc[0] + 0.22, bc[1] + 0.22]),
                            "z": [0.0, float(rng.uniform(0.6, 1.3))], "color": "#B45309"})
    cfg = {"name": f"{P['title']} scene {k:02d}", "usd": f"scenes/_pareto/{profile}_{k:02d}.usda",
           "instruction": P["instruction"], "wall_h": float(P.get("wall_h", 2.8)), "target": P["target"],
           "generator": {"profile": profile, "corridor_width": w}, "free": [r2(r) for r in free],
           "objects": objects, "start": [0.0, 0.0],
           "route": {"path": [r2(q)], "boundary": round(w / 2 + 0.5, 3), "hint": hint, "actions": actions},
           "option_order": "node"}
    meta = dict(scene=f"{profile}_{k:02d}", profile=profile, cls=cname, truth=good, n_opts=len(opts),
                sign_type="range" if P["labels"]["style"] in ("room_ranges", "rack_ranges") else "name",
                sign_x=float(c[0]), sign=text.replace("\n", " | "), good_label=str(labels[good]))
    return cfg, meta


MEASURED_NACT = (1, 8, 16, 32)


def trace_table(cpu, gpu, n_act):
    """Median latency [s] / energy [J] to the n_act-th output token per (res, n_img, n_txt) at (cpu, gpu).
    n_act > 32 is not measured: extrapolated linearly with the per-token cost between the 16th and 32nd token
    (decode is steady by then); column `extrap` marks it."""
    d = pd.read_csv(DATA / "vlm_matrix.csv")
    d = d[(d.cpu == cpu) & (d.gpu == gpu)]
    if d.empty:
        raise SystemExit(f"no measurements at cpu={cpu} gpu={gpu}")
    if n_act in MEASURED_NACT:
        d = d.assign(L=d[f"tta_{n_act}"] / 1000, E=d[f"energy_{n_act}"])
    elif n_act > 32:
        k = n_act - 32
        d = d.assign(L=(d.tta_32 + k * (d.tta_32 - d.tta_16) / 16) / 1000,
                     E=d.energy_32 + k * (d.energy_32 - d.energy_16) / 16)
    else:
        raise SystemExit(f"n_act={n_act}: measured {MEASURED_NACT}, or > 32 (extrapolated)")
    t = d.groupby(["res_w", "n_img", "n_txt_target"]).agg(L=("L", "median"), E=("E", "median"))
    t["extrap"] = n_act not in MEASURED_NACT
    return t


def bucket(tok):
    return min(N_TXT, key=lambda b: abs(np.log(b) - np.log(max(tok, 1))))


def pareto(df, cols_min=("L", "E"), col_max="acc"):
    """Rows not dominated in (accuracy up, every cols_min down)."""
    keep = []
    for i, r in df.iterrows():
        dom = ((df[col_max] >= r[col_max]) & np.all([df[c] <= r[c] for c in cols_min], axis=0)
               & ((df[col_max] > r[col_max]) | np.any([df[c] < r[c] for c in cols_min], axis=0)))
        keep.append(not dom.any())
    return df[np.array(keep)]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


ARROW_WORD = {"LEFT": {"left"}, "RIGHT": {"right"}, "STRAIGHT": {"up", "straight", "forward", "ahead"}}


def _norm(x):
    return re.sub(r"[^A-Z0-9]", "", str(x).upper())


def extraction(f, meta):
    """Scores of a structured answer (scenario.parse_answer fields) against the scene: row_ok, arrow_ok."""
    row_ok = bool(f["row"]) and _norm(meta["good_label"]) in _norm(f["row"])
    arrow_ok = bool(f["arrow"]) and f["arrow"].strip(" .").lower() in ARROW_WORD[meta["truth"]]
    return row_ok, arrow_ok


def generate_ids(vlm, images, question, max_new, protocol=None):
    """Greedy generation with the local model: (new token ids, wall time [s]). protocol: stop once its final
    action is complete (scenario.action_done; later tokens cannot change the answer, so truncations stay exact)."""
    import time

    from PIL import Image
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _Stop(StoppingCriteria):
        def __init__(self, n0):
            self.n0 = n0

        def __call__(self, input_ids, scores, **kw):
            return action_done(vlm.processor.decode(input_ids[0, self.n0:], skip_special_tokens=True), protocol)

    pil = [Image.fromarray(im) for im in images]
    msgs = [{"role": "user", "content": [{"type": "image"} for _ in pil] + [{"type": "text", "text": question}]}]
    prompt = vlm.processor.apply_chat_template(msgs, add_generation_prompt=True)
    inp = vlm.processor(text=[prompt], images=pil, return_tensors="pt").to(vlm.device)
    t0 = time.monotonic()
    with vlm.torch.inference_mode():
        n0 = inp["input_ids"].shape[1]
        stop = StoppingCriteriaList([_Stop(n0)]) if protocol and protocol != "direct" else None
        out = vlm.model.generate(**inp, max_new_tokens=max_new, do_sample=False, stopping_criteria=stop)
    return out[0, n0:].tolist(), time.monotonic() - t0


def budgets(a):
    return [a.n_act] if a.protocol == "direct" else sorted(a.budgets)


def fill_protocol(R):
    """Raw rows from before the protocol column: the one-word protocol with n_act 8."""
    if "protocol" not in R:
        R["protocol"] = "direct"
    if "n_act" not in R:
        R["n_act"] = 8
    R["protocol"] = R.protocol.fillna("direct")
    R["n_act"] = R.n_act.fillna(8).astype(int)
    return R


# ------------------------------------------------------------------------------------------------------
def run(a, raw_path):
    cfg = C.load(overrides=[f"camera.res={max(a.res)}"])
    cam = cfg["camera"]
    viewer = None
    if a.renderer == "isaac":                         # SimulationApp before torch
        from env_hil.isaac_view import IsaacViewer
        viewer = IsaacViewer(cfg, headless=True, markers=False)
    if a.backend == "local":
        from env_hil.vlm import LocalVLM
        vlm = LocalVLM(a.cpu, a.gpu, n_act=a.n_act, model=a.model)
        tabs = {b: trace_table(a.cpu, a.gpu, b) for b in budgets(a)}
    elif a.backend == "gguf":                        # the Jetson's weights / runtime (llama.cpp), on this GPU
        from exps.vlm_bench import SYSTEM, TAIL, VlmRunner
        vlm = VlmRunner(a.gguf, a.mmproj, 8192, 2048, None, -1, False, False)
        tabs = {b: trace_table(a.cpu, a.gpu, b) for b in budgets(a)}

        def detok(ids):
            return vlm.llm.detokenize(ids).decode(errors="ignore")
    else:
        from env_hil.vlm import RemoteVLM
        vlm = RemoteVLM(a.url, a.cpu, a.gpu, n_act=a.n_act)
    from PIL import Image

    from env_hil.camera import render

    done = set()
    if raw_path.exists() and not a.restart:
        old = pd.read_csv(raw_path)
        if "protocol" not in old:                       # upgrade the file to the protocol columns
            old = fill_protocol(old)
            old.to_csv(raw_path, index=False)
        old = fill_protocol(old)
        done = set(zip(old.scene, old.dist, old.res, old.n_img, old.protocol, old.n_act))
    per = int(np.ceil(a.n / len(PROFILES)))
    scenes = [build_scene(p, k, a.seed) for k in range(per) for p in PROFILES][:a.n]
    Wmax = max(a.res)
    bs = budgets(a)
    total = len(scenes) * len(a.dist) * len(a.res) * len(a.n_img)
    key = lambda sc, d, r, n: all((sc, d, r, n, a.protocol, b) in done for b in bs)  # noqa: E731
    n_run = 0
    for sc_cfg, meta in scenes:
        todo = [(d, r, n) for d in a.dist for r in a.res for n in a.n_img if not key(meta["scene"], d, r, n)]
        if not todo:
            continue
        scn = Scenario(sc_cfg, None, w=sc_cfg["generator"]["corridor_width"], D=5.0, global_cfg=cfg)
        node = scn.root
        question = scn.question(node, a.protocol)
        if viewer is not None:
            viewer.reset(scn, cfg)
        cache = {}

        def frame(x):
            if x not in cache:
                if viewer is not None:
                    for _ in range(3):                # let the RTX frame settle at the new pose
                        im = viewer.capture(0.0, x, 0.0, 0.0)
                else:
                    im = render(scn, (x, 0.0), 0.0, Wmax, Wmax * 3 // 4, cam["fov_deg"], cam["height"])
                cache[x] = im
            return cache[x]

        rows = []
        for d, res, n in todo:
            xs = [round(meta["sign_x"] - (d + j * a.spacing), 3) for j in reversed(range(n))]   # oldest first
            ims = [np.asarray(Image.fromarray(frame(x)).resize((res, res * 3 // 4), Image.LANCZOS)) for x in xs]
            nt = bucket(len(question) / 4)
            outs = []                                        # (n_act, text, latency, energy, n_out)
            if a.backend == "local":
                ids, wall = generate_ids(vlm, ims, question, max(bs), a.protocol)
                for b in bs:                                 # greedy: the b-token answer is a prefix
                    L, E = tabs[b].loc[(res, n, nt), ["L", "E"]]
                    outs.append((b, vlm.processor.decode(ids[:b], skip_special_tokens=True), L, E, min(len(ids), b)))
            elif a.backend == "gguf":
                import time
                t0 = time.monotonic()
                stop = (lambda toks: action_done(detok(toks), a.protocol)) if a.protocol != "direct" else None
                r = vlm.run([np.ascontiguousarray(im) for im in ims],
                            SYSTEM + vlm.marker * len(ims) + question + TAIL, max(bs), stop=stop)
                wall = time.monotonic() - t0
                for b in bs:
                    L, E = tabs[b].loc[(res, n, nt), ["L", "E"]]
                    outs.append((b, detok(r["tokens"][:b]), L, E, min(len(r["tokens"]), b)))
            else:
                vlm.set_workload((res, res * 3 // 4), n, 0)
                wall = np.nan
                for b in bs:                                 # measured per output budget on the board
                    vlm.n_act = b
                    vlm.set_protocol(a.protocol, b)
                    r = vlm.query(scn, node, ims)
                    outs.append((b, r.text, r.meta["board_s"], r.energy_j, r.meta.get("n_out", b)))
            for b, text, L, E, n_out in outs:
                f = scn.parse_full(text, node, a.protocol)
                ans = f["action"]
                row_ok, arrow_ok = extraction(f, meta) if a.protocol == "json" else (np.nan, np.nan)
                rows.append(dict(**meta, dist=d, res=res, n_img=n, protocol=a.protocol, n_act=b, n_txt=nt,
                                 prompt_chars=len(question), answer=ans, correct=ans == meta["truth"],
                                 text=text.strip().replace("\n", " ")[:160], L=float(L), E=float(E), local_s=wall,
                                 n_out=n_out, valid=f["valid"], row=f["row"], arrow=f["arrow"], row_ok=row_ok,
                                 arrow_ok=arrow_ok))
            n_run += 1
        D = pd.DataFrame(rows)
        if raw_path.exists():                               # same column order as the file
            D = D.reindex(columns=pd.read_csv(raw_path, nrows=0).columns)
        D.to_csv(raw_path, mode="a", header=not raw_path.exists(), index=False)
        done |= {(meta["scene"], d, r, n, a.protocol, b) for d, r, n in todo for b in bs}
        acc = np.mean([x["correct"] for x in rows])
        print(f"{meta['scene']:14s} truth {meta['truth']:8s} {len(rows)} answers, acc {acc:.2f}  "
              f"[{len(done) // len(bs)}/{total}]", flush=True)
    if viewer is not None:
        viewer.close()


# ------------------------------------------------------------------------------------------------------
def analyze(a, raw_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from utils import plot_style

    R = fill_protocol(pd.read_csv(raw_path))
    R = R[R.dist.isin(a.dist) & R.res.isin(a.res) & R.n_img.isin(a.n_img)]
    R["out"] = np.where(R.protocol == "direct", "1 word", R.protocol + " " + R.n_act.astype(str))
    order = {"direct": 0, "reason": 1, "json": 2, "cot": 3}
    outs = sorted(R.out.unique(), key=lambda o: (order[o.split()[0]] if o != "1 word" else 0,
                                                 int(o.split()[-1]) if o != "1 word" else 0))
    n_sc = R.scene.nunique()
    keys = ["dist", "res", "n_img", "protocol", "n_act", "out"]
    S = R.groupby(keys).agg(acc=("correct", "mean"), k=("correct", "sum"), n=("correct", "size"),
                            L=("L", "median"), E=("E", "median"), stop=("answer", lambda x: (x == "STOP").mean()),
                            none=("answer", lambda x: x.isna().mean())).reset_index()
    ci = [wilson(k, n) for k, n in zip(S.k, S.n)]
    S["acc_lo"], S["acc_hi"] = [c[0] for c in ci], [c[1] for c in ci]
    S["config"] = S.res.astype(str) + "x" + S.n_img.astype(str) + " / " + S.out
    S["pareto"] = False
    for d, sub in S.groupby("dist"):
        S.loc[pareto(sub).index, "pareto"] = True
    RESULTS.mkdir(exist_ok=True)
    S.drop(columns="k").to_csv(RESULTS / f"vlm_pareto{a.tag}.csv", index=False)
    pd.set_option("display.width", 200)
    R["chance"] = 1 / R.n_opts
    print(f"{n_sc} scenes, {len(R)} answers; chance level {R.chance.mean():.2f}")
    for o in outs:
        r = R[R.out == o]
        print(f"\n== output {o}: accuracy, distance x resolution (mean over n_img) | x images | x sign type")
        t = pd.concat([r.pivot_table(index="res", columns="dist", values="correct", aggfunc="mean"),
                       r.pivot_table(index="n_img", columns="dist", values="correct", aggfunc="mean")
                       .rename(index=lambda x: f"{x} img"),
                       r.pivot_table(index="sign_type", columns="dist", values="correct", aggfunc="mean")])
        print(t.round(2).to_string())
        print(f"answers {r.answer.value_counts(dropna=False).to_dict()}; accuracy by correct action "
              f"{r.groupby('truth').correct.mean().round(2).to_dict()}")
    print("\nby profile x output (all distances):")
    print(R.pivot_table(index="profile", columns="out", values="correct", aggfunc="mean")[outs].round(2).to_string())
    J = R[R.protocol == "json"]
    if len(J):                                         # structured extraction accuracy
        X = J.groupby(["out", "dist"]).agg(n=("correct", "size"), valid=("valid", "mean"), row_ok=("row_ok", "mean"),
                                           arrow_ok=("arrow_ok", "mean"), action=("correct", "mean"),
                                           n_out=("n_out", "mean")).reset_index()
        both = J[J.row_ok.astype(bool)]
        X = X.merge(both.groupby(["out", "dist"]).correct.mean().rename("action_if_row_ok").reset_index(),
                    how="left", on=["out", "dist"])
        X.to_csv(RESULTS / f"vlm_extract{a.tag}.csv", index=False)
        print("\nstructured extraction (json): valid object, correct row / arrow, correct action, action when the "
              "row is right")
        print(X.round(2).to_string(index=False))
    print("\nPareto set per distance (accuracy up, latency down, energy down):")
    print(S[S.pareto][["dist", "config", "acc", "acc_lo", "acc_hi", "L", "E"]].round(3).to_string(index=False))

    plot_style.apply()
    dists = sorted(S.dist.unique())
    cm = plt.get_cmap("plasma")
    col = {o: cm(0.1 + 0.75 * i / max(len(outs) - 1, 1)) for i, o in enumerate(outs)}
    mk = {1: "o", 2: "s", 4: "^"}
    res_list = sorted(S.res.unique())
    size = {r: 3 + 2.2 * i for i, r in enumerate(res_list)}
    fig, ax = plt.subplots(2, len(dists), figsize=(3.3 * len(dists), 6.6), sharey=True, squeeze=False)
    for j, d in enumerate(dists):
        sub = S[S.dist == d]
        for i, (x, lab) in enumerate((("L", "latency [s]"), ("E", "energy [J]"))):
            a_ = ax[i, j]
            for _, r in sub.iterrows():
                a_.plot(r[x], r.acc, mk.get(r.n_img, "o"), color=col[r.out], ms=size[r.res],
                        mec="k" if r.pareto else "none", mew=1.0, alpha=1 if r.pareto else .5)
            f2 = pareto(sub, cols_min=(x,)).sort_values(x)
            a_.step(f2[x], f2.acc, where="post", color="k", lw=1, ls="--")
            a_.set_xscale("log")
            a_.set_ylim(0, 1)
            a_.grid(alpha=.3, which="both")
            a_.set_xlabel(lab)
            if j == 0:
                a_.set_ylabel("action accuracy")
            if i == 0:
                a_.set_title(f"{d:g} m")
    hs = [plt.Line2D([], [], color=col[o], marker="o", ls="", label=f"output {o}") for o in outs]
    hs += [plt.Line2D([], [], color="gray", marker=mk[n], ls="", label=f"{n} img") for n in sorted(S.n_img.unique())]
    hs += [plt.Line2D([], [], color="gray", marker="o", ms=size[r], ls="", label=f"{r} px") for r in res_list]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=8)
    fig.suptitle(f"Qwen2.5-VL-3B, {n_sc} decision scenes, GPU {a.gpu} MHz (black edge: 3-D Pareto set; dashed: "
                 "2-D front; chance %.2f)" % R.chance.mean(), fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    out = Path(a.paper) / "figs"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"vlm_pareto{a.tag}.pdf")
    fig.savefig(RESULTS / f"vlm_pareto{a.tag}.png", dpi=130)

    types = sorted(R.sign_type.unique())
    fig, ax = plt.subplots(1, len(types) + 1, figsize=(4 * (len(types) + 1), 3.3), sharey=True, squeeze=False)
    for j, (nm, r) in enumerate([("all scenes", R)] + [(f"{t} signs", R[R.sign_type == t]) for t in types]):
        for o in outs:
            g = r[r.out == o].groupby("dist").correct.agg(["sum", "size"])
            acc = g["sum"] / g["size"]
            lo, hi = zip(*[wilson(k, n) for k, n in zip(g["sum"], g["size"])])
            ax[0, j].plot(g.index, acc, marker="o", color=col[o], label=f"output {o}")
            ax[0, j].fill_between(g.index, lo, hi, color=col[o], alpha=.12, lw=0)
        ax[0, j].axhline(r.chance.mean(), color="gray", ls=":", lw=1)
        ax[0, j].set(title=nm, xlabel="observation distance [m]", ylim=(0, 1))
        ax[0, j].grid(alpha=.3)
    ax[0, 0].set_ylabel("action accuracy (mean over res, images)")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"vlm_acc_distance{a.tag}.pdf")
    fig.savefig(RESULTS / f"vlm_acc_distance{a.tag}.png", dpi=130)

    T = [r"\begin{tabular}{rllrrr}", r"\toprule",
         r"$d$ [m] & input & output & accuracy & latency [s] & energy [J] \\", r"\midrule"]
    for d in dists:
        for _, r in S[(S.dist == d) & S.pareto].sort_values("L").iterrows():
            T.append(f"{d:g} & {r.res}$\\times${r.n_img} & {r.out} & {r.acc:.2f} [{r.acc_lo:.2f}, {r.acc_hi:.2f}] & "
                     f"{r.L:.2f} & {r.E:.2f} \\\\")
        T.append(r"\midrule" if d != dists[-1] else r"\bottomrule")
    T.append(r"\end{tabular}")
    (Path(a.paper) / "tables").mkdir(parents=True, exist_ok=True)
    (Path(a.paper) / "tables" / f"vlm_pareto{a.tag}.tex").write_text("\n".join(T) + "\n")
    print("wrote", RESULTS / f"vlm_pareto{a.tag}.csv", out / f"vlm_pareto{a.tag}.pdf",
          out / f"vlm_acc_distance{a.tag}.pdf")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=48, help="decision scenes (spread over the 4 profiles)")
    p.add_argument("--res", type=int, nargs="*", default=[224, 336, 448, 672])
    p.add_argument("--n-img", type=int, nargs="*", default=[1, 2, 4])
    p.add_argument("--dist", type=float, nargs="*", default=[3, 5, 8, 10, 15])
    p.add_argument("--spacing", type=float, default=0.5, help="[m] between consecutive frames of a query")
    p.add_argument("--cpu", type=int, default=1984)
    p.add_argument("--gpu", type=int, default=918)
    p.add_argument("--n-act", type=int, default=8, help="direct protocol: output tokens before the robot acts")
    p.add_argument("--protocol", choices=["direct", "reason", "cot", "json"], default="direct",
                   help="direct: one-word action; reason: sign row, then 'Action: X'; cot: one or two free "
                        "sentences, then 'Action: X'; json: structured row / arrow / action (--budgets output tokens)")
    p.add_argument("--budgets", type=int, nargs="*", default=None, help="reason / cot: output-token budgets "
                   "(Jetson measured 1, 8, 16, 32; larger ones extrapolated); default reason 16 32, cot 16 32 48 64 96")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--backend", choices=["local", "gguf", "remote"], default="local",
                   help="local: transformers bf16; gguf: the Jetson's Q4_K_M with llama.cpp on this GPU (env_llama "
                        "python); remote: on the board")
    p.add_argument("--gguf", default=str(Path(__file__).resolve().parents[1] / "workloads/vlm_models/"
                                         "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"))
    p.add_argument("--mmproj", default=str(Path(__file__).resolve().parents[1] / "workloads/vlm_models/"
                                           "mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf"))
    p.add_argument("--url", default="http://192.168.55.1:8765", help="--backend remote: env_hil/vlm_server.py")
    p.add_argument("--renderer", choices=["raycast", "isaac"], default="raycast")
    p.add_argument("--tag", default="", help="suffix of the output files")
    p.add_argument("--analyze", action="store_true", help="only figures / tables from the raw CSV")
    p.add_argument("--restart", action="store_true", help="ignore queries already in the raw CSV")
    p.add_argument("--paper", default=str(PAPER))
    a = p.parse_args()
    a.tag = f"_{a.tag}" if a.tag else ""
    if a.budgets is None:
        a.budgets = {"cot": [16, 32, 48, 64, 96], "json": [32, 48, 64]}.get(a.protocol, [16, 32])
    raw = RESULTS / f"vlm_pareto_raw{a.tag}.csv"
    if a.restart and raw.exists():
        raw.unlink()
    if not a.analyze:
        run(a, raw)
    analyze(a, raw)


if __name__ == "__main__":
    main()
