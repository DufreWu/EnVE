r"""Phase 5A accuracy measurements on the Jetson (real-world images; manifests from exps/phase5_datasets.py).

Tasks (same protocol as Phase 4: single frame, one user turn, greedy decode, stop at EOS):
    t1   NaviTrace goal localization: LEFT / MIDDLE / RIGHT                         (<= 6 output tokens)
    t2a  MeasureBench direct reading: original question + "Answer with the numerical reading and its unit."
                                                                                    (<= 24 output tokens)
    t2b  MeasureBench threshold detection: YES / NO                                 (<= 6 output tokens)

Image sizes: level W (224 / 336 / 448 / 672) = the Phase 4 input W x 3W/4. NaviTrace (4:3) is resized to
exactly that; other aspect ratios keep their aspect and match its pixel area (same visual-token budget, so
the Phase 4 latency / energy of that level applies); never upscaled (capped at the original size).
Sanity conditions: native (original size), 672, 336, blank (uniform grey, 336-level size), shuffled (the
336-level image of another sample of the same task, fixed seeded derangement).

Clocks: CPU / GPU locked (root, DvfsController) at --cpu / --gpu; EMC is not touched (2133 MHz, the module's
cap): its rate is read at start and end and written to every row. Qwen3-VL-4B is the Instruct model with the
plain chatml template: no thinking mode (no <think> block is requested or produced).

Raw output: data/phase5/raw_<mode>_<vlm>.csv, one row per query with the full response, the input size and
token counts (n_vis visual, n_txt prompt text incl. template, n_out generated); --resume skips done queries;
a failing query is written with status = the error and the run continues. A query whose image needs more
visual tokens than one llama.cpp batch (n_batch 2048, the Phase 4 setting) would abort the process: it is
not run and is written with status "unsupported: ..." (only native-size portrait / wide images reach this).

  sudo -E python3 exps/vlm_accuracy.py --vlm qwen25vl3b --mode sanity
  sudo -E python3 exps/vlm_accuracy.py --vlm qwen25vl3b --mode full
  sudo -E python3 exps/vlm_accuracy.py --vlm qwen25vl3b --mode render --power   # Phase 5B renders
Phase 5B render mode: data/phase5b/render_vlm_manifest.csv (exps/phase5b_observability.py prepare), task t2r =
the reading question at the four levels; --power adds energy_j / mean_w (INA3221 VDD_IN integrated over the
request, as in exps/vlm_bench.py); output data/phase5b/raw_render_<vlm>.csv.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vlm_bench as B  # noqa: E402
from utils.paths import DATA, ROOT  # noqa: E402

P5 = DATA / "phase5"
LEVELS = (224, 336, 448, 672)
N_DECODE = {"t1": 6, "t2a": 24, "t2b": 6, "t2r": 16}
P5B = DATA / "phase5b"
N_BATCH = 2048                      # Phase 4 setting; one image must fit into one llama.cpp batch
# Qwen2.5-VL aborts the process when one image exceeds n_batch (seen: ~3000 tokens); Qwen3-VL ran 2272 tokens
# fine at the same n_batch in the sanity run, so the guard is applied to Qwen2.5 only. tokens ~ round(w/28)*round(h/28)
PATCH = {"qwen25vl3b": 28}
EMC_RATE = Path("/sys/kernel/debug/bpmp/debug/clk/emc/rate")
FIELDS = ["vlm", "mode", "task", "id", "condition", "level", "orig_w", "orig_h", "in_w", "in_h", "scale",
          "image_from", "prompt", "text", "n_vis", "n_txt", "n_out", "ttft_ms", "t_ms", "gpu_mhz", "cpu_mhz",
          "emc_hz", "status"]


def size_for(level: int, w0: int, h0: int):
    """Input size of a level: area of level x round(0.75 level), original aspect, never upscaled."""
    A = level * round(0.75 * level)
    s = min(1.0, math.sqrt(A / (w0 * h0)))
    return max(1, round(w0 * s)), max(1, round(h0 * s)), s


def emc_hz():
    try:
        return int(EMC_RATE.read_text().strip())
    except OSError:
        return -1


def load_tasks(mode="full", manifest=None):
    if mode == "roi":                        # Phase 5B extension ROI pilot (exps/phase5b_roi.py prepare)
        R = pd.read_csv(Path(manifest) if manifest else P5B / "roi_manifest.csv")
        return {(r.task, r.job): dict(image=r.image, prompt=r.prompt, box=(r.x0, r.y0, r.x1, r.y1),
                                      crop=r.condition != "full") for r in R.itertuples()}
    if mode == "render":                     # Phase 5B Isaac Sim renders (simulator-rendered data), T2-C reading
        R = pd.read_csv(Path(manifest) if manifest else P5B / "render_vlm_manifest.csv")
        nd = "n_decode" in R.columns          # optional per-query decode budget (e.g. OCR prompts)
        return {("t2r", r.render_id): dict(image=r.image, prompt=r.prompt, **({"n_decode": int(r.n_decode)} if nd else {}))
                for r in R.itertuples()}
    N = pd.read_csv(P5 / "navitrace_manifest.csv")
    mp = P5 / "measurebench_manifest.csv"
    M = pd.read_csv(mp) if mp.exists() else pd.DataFrame(columns=["question_id", "image", "prompt_a", "prompt_b"])
    T = {}
    for r in N[N.keep == 1].itertuples():
        T[("t1", r.sample_id)] = dict(image=r.image, prompt=r.prompt)
    for r in M.itertuples():
        T[("t2a", r.question_id)] = dict(image=r.image, prompt=r.prompt_a)
        T[("t2b", r.question_id)] = dict(image=r.image, prompt=r.prompt_b)
    return T


def jobs_for(mode, tasks, T, levels):
    """[(task, id, condition, level, image_from_id)]"""
    out = []
    if mode in ("render", "roi"):
        return [(tk, i, f"res{L}", L, i) for (tk, i) in T for L in levels]
    if mode == "full":
        for (tk, i) in T:
            if tk in tasks:
                out += [(tk, i, f"res{L}", L, i) for L in levels]
        return out
    if mode == "ext":
        rng = np.random.default_rng(11)
        for tk in tasks:
            ids = [i for (t, i) in T if t == tk]
            if len(ids) < 2:
                continue
            perm = np.roll(np.arange(len(ids)), 1 + int(rng.integers(len(ids) - 1)))
            out += [(tk, i, c, 336, i if c == "blank" else ids[perm[j]]) for j, i in enumerate(ids)
                    for c in ("blank", "shuffled")]
        return out
    S = pd.read_csv(P5 / "sanity_samples.csv")
    rng = np.random.default_rng(7)
    for t in ("t1", "t2"):
        ids = list(S[S.task == t].id)
        if len(ids) < 2:
            continue
        perm = np.roll(np.arange(len(ids)), 1 + int(rng.integers(len(ids) - 1)))   # derangement (no fixed point)
        donor = {ids[j]: ids[perm[j]] for j in range(len(ids))}
        for tk in (["t1"] if t == "t1" else ["t2a", "t2b"]):
            if tk not in tasks:
                continue
            for i in ids:
                out += [(tk, i, "native", 0, i), (tk, i, "res672", 672, i), (tk, i, "res336", 336, i),
                        (tk, i, "blank", 336, i), (tk, i, "shuffled", 336, donor[i])]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vlm", choices=list(B.MODELS), default="qwen25vl3b")
    ap.add_argument("--manifest", help="render mode: another manifest with render_id, image, prompt "
                    "(e.g. data/phase5b/active_vlm_manifest.csv); roi mode: another ROI manifest with the columns "
                    "of data/phase5b/roi_manifest.csv (e.g. data/phase5b/roirob_manifest.csv)")
    ap.add_argument("--tag", help="render / roi mode: output data/phase5b/raw_<tag>_<vlm>.csv instead of raw_<mode>_<vlm>.csv")
    ap.add_argument("--power", action="store_true", help="integrate INA3221 VDD_IN power per query (energy_j, mean_w)")
    ap.add_argument("--mode", choices=["sanity", "full", "ext", "render", "roi"], default="sanity",
                    help="ext: blank + shuffled at the 336 level for every task id (extended sanity check; the real "
                         "336-level answer is the full run's res336 row)")
    ap.add_argument("--tasks", default="t1,t2a,t2b")
    ap.add_argument("--levels", default=",".join(map(str, LEVELS)))
    ap.add_argument("--cpu", type=int, default=1984, help="locked CPU MHz (root); 0 = do not touch")
    ap.add_argument("--gpu", type=int, default=918, help="locked GPU MHz (root); 0 = do not touch")
    ap.add_argument("--limit", type=int, default=0, help="run only the first N queries (tests)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", help="output CSV instead of data/phase5/raw_<mode>_<vlm>.csv (tests)")
    a = ap.parse_args()
    out = Path(a.out) if a.out else (P5B if a.mode in ("render", "roi") else P5) / f"raw_{a.tag or a.mode}_{a.vlm}.csv"
    T = load_tasks(a.mode, a.manifest)
    tasks = "t2r" if a.mode == "render" else ("t2a,t2r" if a.mode == "roi" else a.tasks)
    jobs = jobs_for(a.mode, tasks.split(","), T, B.ints(a.levels))
    done = set()
    if a.resume and out.exists() and out.stat().st_size > 0:
        d = pd.read_csv(out, usecols=["task", "id", "condition", "status"], keep_default_na=False)
        done = set(zip(d.task, d.id.astype(str), d.condition))
    todo = [j for j in jobs if (j[0], str(j[1]), j[2]) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{a.vlm} {a.mode}: {len(jobs)} queries, {len(todo)} to run -> {out}", flush=True)
    if not todo:
        return

    dvfs = None
    if (a.cpu or a.gpu) and os.geteuid() == 0:
        from power_monitor.controllers.dvfs_controller import DvfsController
        dvfs = DvfsController()
        dvfs.save_original_state()
        if a.cpu:
            dvfs.set_cpu_frequency(min(dvfs.available_cpu_hz, key=lambda f: abs(f - a.cpu * 1000)))
        if a.gpu:
            dvfs.set_gpu_frequency(min(dvfs.available_gpu_hz, key=lambda f: abs(f - a.gpu * 10**6)))
    emc0 = emc_hz()
    print(f"EMC rate at start: {emc0} Hz; GPU {a.gpu} MHz, CPU {a.cpu} MHz locked: {dvfs is not None}", flush=True)

    from PIL import Image
    wf, pf, template, _ = B.MODELS[a.vlm]
    md = ROOT / "workloads/vlm_models"
    runner = B.VlmRunner(str(md / wf), str(md / pf), 8192, 2048, None, -1, False, False, template)
    # end-of-turn markers of the chat templates; only those that are ONE special token in this vocabulary (a marker
    # that splits into ordinary pieces such as "<", "|" must not stop the decode)
    eos = {runner.llm.token_eos()} | {t[0] for t in (runner.llm.tokenize(m, add_bos=False, special=True)
                                                     for m in (b"<|im_end|>", b"<end_of_utterance>", b"<end_of_turn>"))
                                      if len(t) == 1}
    pm = None
    if a.power:
        from power_monitor.monitors.power_monitor import JetsonPowerMonitor
        pm = JetsonPowerMonitor()
        pm.start(0.02)
    fields = FIELDS + (["energy_j", "mean_w"] if a.power else []) + (["prep_ms"] if a.mode == "roi" else [])
    new = not (out.exists() and out.stat().st_size > 0)
    fh = open(out, "a", newline="")
    wr = csv.DictWriter(fh, fieldnames=fields)
    if new:
        wr.writeheader()
    cache: dict = {}

    def img(path):
        if path not in cache:
            cache.clear()
            cache[path] = np.asarray(Image.open(DATA / path).convert("RGB"))
        return cache[path]

    t_start = time.monotonic()
    try:
        for n, (tk, i, cond, L, src) in enumerate(todo):
            job = T[(tk, i)]
            src_path = T[(tk, src)]["image"] if (tk, src) in T else job["image"]
            base = img(src_path)
            h0, w0 = base.shape[:2]
            tp = time.monotonic()
            if job.get("crop"):             # ROI: crop the ORIGINAL image, resize to the level's area (may upscale)
                x0, y0, x1, y1 = job["box"]
                base = np.ascontiguousarray(base[y0:y1, x0:x1])
                h0, w0 = base.shape[:2]
            if job.get("crop"):
                s = math.sqrt(L * round(0.75 * L) / (w0 * h0))
                w, h = max(28, round(w0 * s)), max(28, round(h0 * s))
                x = B.VlmRunner.image(base, w, h)
            elif cond == "native":
                w, h, s = w0, h0, 1.0
                x = base
            else:
                w, h, s = size_for(L, w0, h0)
                x = (np.full((h, w, 3), 128, np.uint8) if cond == "blank" else B.VlmRunner.image(base, w, h))
            prep_ms = round(1000 * (time.monotonic() - tp), 2)
            est = round(w / PATCH[a.vlm]) * round(h / PATCH[a.vlm]) if a.vlm in PATCH else 0
            row = dict(vlm=a.vlm, mode=a.mode, task=tk, id=i, condition=cond, level=L, orig_w=w0, orig_h=h0,
                       in_w=w, in_h=h, scale=round(s, 5), image_from=src if cond == "shuffled" else "",
                       prompt=job["prompt"], gpu_mhz=a.gpu, cpu_mhz=a.cpu, emc_hz=emc0, status="ok")
            if a.mode == "roi":
                row["prep_ms"] = prep_ms
            t0 = time.monotonic()
            if est + 128 > N_BATCH:         # llama.cpp aborts the whole process (n_tokens > n_batch): skip, record
                row.update(text="", status=f"unsupported: ~{est} visual tokens > n_batch {N_BATCH}", t_ms=0)
                wr.writerow(row)
                fh.flush()
                continue
            try:
                r = runner.run([np.ascontiguousarray(x)], runner.chat(job["prompt"], 1), job.get("n_decode", N_DECODE[tk]),
                               stop=lambda toks: toks[-1] in eos)
                toks = [t for t in r["tokens"] if t not in eos]
                row.update(text=runner.llm.detokenize(toks).decode(errors="ignore").strip(), n_vis=r["n_vis"],
                           n_txt=r["n_txt"], n_out=len(r["tokens"]), ttft_ms=round(1000 * r["ttft"], 1),
                           t_ms=round(1000 * (time.monotonic() - t0), 1))
                if pm is not None:
                    pw = pm.integrate_window(r["t_start"], r["t_end"])
                    row.update(energy_j=pw["energy_j"], mean_w=pw["mean_w"])
            except Exception as e:          # keep the failure, go on
                row.update(text="", status=f"error: {type(e).__name__}: {e}"[:200],
                           t_ms=round(1000 * (time.monotonic() - t0), 1))
            wr.writerow(row)
            fh.flush()
            if (n + 1) % 50 == 0 or n + 1 == len(todo):
                el = time.monotonic() - t_start
                print(f"[{n + 1}/{len(todo)}] {el / (n + 1):.2f} s/query  eta {el / (n + 1) * (len(todo) - n - 1) / 60:.0f} min",
                      flush=True)
    finally:
        fh.close()
        if pm is not None:
            pm.stop()
        if dvfs:
            dvfs.restore_original_state()
        print(f"EMC rate at end: {emc_hz()} Hz", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
