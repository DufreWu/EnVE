r"""Phase 3: EnVE vs baselines on the three tasks (methods.tasks) x three VLMs, closed loop (env_hil.task_sim)
on the latency / energy measured on the Jetson Orin NX (exps/vlm_bench.py).

For every VLM with a measured matrix (MODELS), task and policy (methods.task_policies.make_policies), the same
--episodes seeded scenarios are run (T1 / T2: 150 m routes of zones; T3: 300 s runs, target class by seed).
Metrics per episode: energy per progress J [J/m] = J_comp + J_mech, mission time, stops, waiting time, misses
(T2: unknown hazards passed unjudged), losses (T3: target identity lost), queries per 100 m, median request
clock, mean motion. Summary: means, savings vs Gov-B2B / Max-B2B [%] (per episode, then averaged), gap to EnVE-Meas
(EnVE's solver on measured instead of predicted latency / energy).
Also EnVE's predictor accuracy per VLM (leave-one-workload-out).

Per-zone breakdown (--zones): every zone type alone (T1 / T2: 100 m of that zone, T2 items at its spacing and one
hazard per 40 m; T3: 180 s with each target class at k = 0 and 3 distractors), --zone-episodes seeds.

Outputs: results/tasks_episodes.csv, results/tasks_summary.csv, results/tasks_predictor.csv,
results/tasks_zones.csv (--zones), paper/tables/tasks.tex, paper/figs/tasks_energy.pdf, paper/generated/tasks_numbers.tex (macros
\SaveMax<Task><VLM>, \SaveGov.., \Miss.., \MissMax.., \Loss.., \LossMax.., \TimeRatio..: EnVE's savings vs Max-B2B /
Gov-B2B [%], its misses / losses and Max-B2B's, mission time EnVE / Max-B2B; Task: VLN | Insp | Follow,
VLM: QwenTwoFive | QwenThree | Smol)

  python exps/eval_tasks.py                       # all measured VLMs, 20 episodes
  python exps/eval_tasks.py --episodes 5 --vlm qwen25vl3b --task vln
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.paths import DATA, PAPER, RESULTS  # noqa: E402

TEX_VLM = {"qwen25vl3b": "QwenTwoFive", "qwen3vl4b": "QwenThree", "smolvlm2": "Smol"}
TEX_TASK = {"vln": "VLN", "inspection": "Insp", "following": "Follow"}
MODELS = {"qwen25vl3b": ("Qwen2.5-VL-3B", DATA / "vlm_matrix.csv"),
          "qwen3vl4b": ("Qwen3-VL-4B", DATA / "vlm_matrix_qwen3vl4b.csv"),
          "smolvlm2": ("SmolVLM2-2.2B", DATA / "vlm_matrix_smolvlm2.csv")}
TASK_NAMES = {"vln": "T1 VLN", "inspection": "T2 Inspection", "following": "T3 Following"}
REFS = ("Gov-B2B", "Max-B2B")


def _load(vlm, cpu, q):
    from methods.enve import Profile
    from utils.vlm_data import Safety, load
    raw, agg, _ = load(MODELS[vlm][1], Safety(q=q))
    return raw, Profile(agg, cpu)


def run_job(args):
    """All policies x episodes for one (VLM, task)."""
    vlm, tk, episodes, cpu, q = args
    from env_hil.task_sim import WORST, episode, following_run, inspection_route, vln_route
    from methods.task_policies import make_policies
    from methods.tasks import TASKS
    raw, prof = _load(vlm, cpu, q)
    gen = {"vln": vln_route, "inspection": inspection_route, "following": following_run}[tk]
    task = TASKS[tk]()
    rows = []
    for pol in make_policies(task, prof, WORST[tk]):
        for seed in range(episodes):
            r = episode(tk, task, pol, prof, raw, gen(seed), seed)
            rows.append(dict(vlm=vlm, task=tk, policy=pol.name, seed=seed, **r))
    return rows


def zone_scenarios(tk):
    """[(zone name, scenario factory(seed))] with one zone type each."""
    from dataclasses import replace
    from env_hil.task_sim import INSP_ZONES, TARGETS, VLN_ZONES, Scenario
    out = []
    if tk == "vln":
        for n, z in VLN_ZONES.items():
            out.append((n, lambda seed, z=z: Scenario([(0.0, 100.0, z)], 100.0)))
    elif tk == "inspection":
        for n, z in INSP_ZONES.items():
            def make(seed, z=z):
                rng = np.random.default_rng(seed)
                items = []
                if z.k:
                    sp = z.R_vis / z.k
                    items = [(float(x), bool(rng.random() < z.p_anom), True) for x in np.arange(sp / 2, 100, sp)]
                items += [(float(x), False, False) for x in rng.uniform(5, 100, int(rng.poisson(100 / 40)))]
                return Scenario([(0.0, 100.0, z)], 100.0, sorted(items))
            out.append((n, make))
    else:
        for n, z in TARGETS.items():
            for k in (0, 3):
                e = replace(z, name=f"{n}_k{k}", k=k)
                out.append((f"{n}_k{k}", lambda seed, e=e: Scenario([(0.0, 180.0, e)], 180.0)))
    return out


def run_zone_job(args):
    vlm, tk, episodes, cpu, q = args
    from env_hil.task_sim import WORST, episode
    from methods.task_policies import make_policies
    from methods.tasks import TASKS
    raw, prof = _load(vlm, cpu, q)
    task = TASKS[tk]()
    rows = []
    for zn, make in zone_scenarios(tk):
        for pol in make_policies(task, prof, WORST[tk]):
            if pol.name not in ("Gov-B2B", "Max-B2B", "Max-Motion", "EnVE-NoStop", "EnVE-Static", "EnVE"):
                continue
            for seed in range(episodes):
                r = episode(tk, task, pol, prof, raw, make(seed), seed)
                rows.append(dict(vlm=vlm, task=tk, zone=zn, policy=pol.name, seed=seed, **r))
    return rows


def predictor_acc(vlm, cpu, q):
    from methods.enve import Predictor
    _, prof = _load(vlm, cpu, q)
    out = []
    for k, r in prof.inputs.iterrows():
        P = Predictor(prof, exclude=(k,))
        for f in prof.gpus:
            for n in (8, 16, 32):
                L, E = P(f, r.n_vis, r.n_txt, n, guard=False)
                out.append(dict(vlm=vlm, eL=abs(L / prof.L(f, k, n) - 1), eE=abs(E / prof.E(f, k, n) - 1),
                                under=L * (1 + P.guard[f]) < prof.L(f, k, n)))
    d = pd.DataFrame(out)
    return dict(vlm=vlm, lat_mape=100 * d.eL.mean(), lat_p95=100 * d.eL.quantile(.95),
                energy_mape=100 * d.eE.mean(), under_guarded=100 * d.under.mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vlm", nargs="*", default=list(MODELS))
    p.add_argument("--task", nargs="*", default=list(TASK_NAMES))
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--cpu", type=int, default=576, help="fixed CPU clock [MHz]")
    p.add_argument("--q", type=float, default=0.95, help="latency quantile the policies plan with")
    p.add_argument("--jobs", type=int, default=min(9, os.cpu_count() or 1))
    p.add_argument("--zones", action="store_true", help="also the per-zone breakdown -> results/tasks_zones.csv")
    p.add_argument("--zone-episodes", type=int, default=5)
    p.add_argument("--paper", default=str(PAPER))
    a = p.parse_args()

    vlms = [v for v in a.vlm if MODELS[v][1].exists()]
    missing = sorted(set(a.vlm) - set(vlms))
    if missing:
        print("no measured matrix (exps/vlm_bench.py) for:", ", ".join(missing))
    jobs = [(v, t, a.episodes, a.cpu, a.q) for v in vlms for t in a.task]
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(run_job, jobs):
            rows += r
            print(f"done {r[0]['vlm']} / {r[0]['task']}: {len(r)} episodes", flush=True)
    R = pd.DataFrame(rows)
    key = ["vlm", "task", "seed"]
    for ref in REFS + ("EnVE-Meas",):
        base = R[R.policy == ref].set_index(key).J
        rel = R.set_index(key).J / base.reindex(R.set_index(key).index).values
        R[f"vs_{ref}"] = ((rel.values - 1) * 100) if ref == "EnVE-Meas" else ((1 - rel.values) * 100)
    order = list(dict.fromkeys(R.policy))
    S = (R.groupby(["vlm", "task", "policy"], sort=False)
         .agg(J=("J", "mean"), J_comp=("J_comp", "mean"), J_mech=("J_mech", "mean"),
              save_gov=("vs_Gov-B2B", "mean"), save_max=("vs_Max-B2B", "mean"), gap_meas=("vs_EnVE-Meas", "mean"),
              T=("T", "mean"), stops=("stops", "mean"), wait=("wait", "mean"), misses=("misses", "mean"),
              losses=("losses", "mean"), q100=("q_per_100", "mean"), gpu=("gpu", "median"),
              motion=("motion", "mean")).reset_index())
    acc = pd.DataFrame([predictor_acc(v, a.cpu, a.q) for v in vlms])
    Z = None
    if a.zones:
        zrows = []
        with ProcessPoolExecutor(a.jobs) as ex:
            for r in ex.map(run_zone_job, [(v, t, a.zone_episodes, a.cpu, a.q) for v in vlms for t in a.task]):
                zrows += r
        Z = (pd.DataFrame(zrows).groupby(["vlm", "task", "zone", "policy"], sort=False)
             [["J", "T", "stops", "misses", "losses", "q_per_100", "motion"]].mean().reset_index())

    RESULTS.mkdir(exist_ok=True)
    R.to_csv(RESULTS / "tasks_episodes.csv", index=False)
    S.to_csv(RESULTS / "tasks_summary.csv", index=False)
    acc.to_csv(RESULTS / "tasks_predictor.csv", index=False)
    if Z is not None:
        Z.to_csv(RESULTS / "tasks_zones.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["J", "J_comp", "J_mech", "save_gov", "save_max", "gap_meas", "T", "stops", "wait", "misses",
            "losses", "q100", "gpu", "motion"]
    for (v, t), d in S.groupby(["vlm", "task"], sort=False):
        print(f"\n== {MODELS[v][0]} / {TASK_NAMES[t]} ({a.episodes} episodes)")
        print(d.set_index("policy")[cols].round(2).to_string())
    if Z is not None:
        print("\nper zone: J [J/m] (misses / losses)")
        Z["cell"] = Z.J.round(1).astype(str) + np.where(Z.misses + Z.losses > 0,
                                                         " (" + (Z.misses + Z.losses).round(1).astype(str) + ")", "")
        for (v, t), d in Z.groupby(["vlm", "task"], sort=False):
            print(f"-- {MODELS[v][0]} / {TASK_NAMES[t]}")
            print(d.pivot(index="zone", columns="policy", values="cell").to_string())
    print("\nEnVE predictor (unseen workload, LOO):")
    print(acc.round(1).to_string(index=False))

    # ---- paper assets: J and savings of the main policies, per VLM x task -----------------------------------
    paper = Path(a.paper)
    for d_ in ("tables", "figs"):
        (paper / d_).mkdir(parents=True, exist_ok=True)
    main_pol = ["Gov-B2B", "Max-B2B", "Max-Motion", "DVFS-B2B", "Decoupled", "EnVE", "EnVE-Meas"]
    L = [r"\begin{tabular}{ll" + "r" * len(main_pol) + "}", r"\toprule",
         "VLM & Task & " + " & ".join(main_pol) + r" \\", r"\midrule"]
    for v in vlms:
        for t in a.task:
            d = S[(S.vlm == v) & (S.task == t)].set_index("policy")
            cells = [f"{d.loc[pn, 'J']:.1f}" + (f" ({d.loc[pn, 'save_max']:+.0f}\\%)" if pn not in REFS else "")
                     for pn in main_pol]
            L.append(f"{MODELS[v][0]} & {TASK_NAMES[t]} & " + " & ".join(cells) + r" \\")
        L.append(r"\midrule" if v != vlms[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    (paper / "tables/tasks.tex").write_text("\n".join(L) + "\n")
    (paper / "generated").mkdir(parents=True, exist_ok=True)
    M = ["% generated by exps/eval_tasks.py"]
    for v in vlms:
        for t in a.task:
            d = S[(S.vlm == v) & (S.task == t)].set_index("policy")
            e, mx = d.loc["EnVE"], d.loc["Max-B2B"]
            nm = TEX_TASK[t] + TEX_VLM[v]
            for k, val in (("SaveMax", e.save_max), ("SaveGov", e.save_gov), ("Miss", e.misses),
                           ("MissMax", mx.misses), ("Loss", e.losses), ("LossMax", mx.losses),
                           ("TimeRatio", e["T"] / mx["T"])):
                M.append(f"\\newcommand{{\\{k}{nm}}}{{{val:.1f}}}" if k != "TimeRatio"
                         else f"\\newcommand{{\\{k}{nm}}}{{{val:.2f}}}")
    (paper / "generated/tasks_numbers.tex").write_text("\n".join(M) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from utils import plot_style
        plot_style.apply()
        fig, axs = plt.subplots(1, len(a.task), figsize=(4.2 * len(a.task), 3.2), squeeze=False)
        w = 0.8 / max(1, len(vlms))
        for ax, t in zip(axs[0], a.task):
            for i, v in enumerate(vlms):
                d = S[(S.vlm == v) & (S.task == t)].set_index("policy").reindex(main_pol)
                ax.bar(np.arange(len(main_pol)) + (i - (len(vlms) - 1) / 2) * w, d.J, w, label=MODELS[v][0])
            ax.set_xticks(range(len(main_pol)), main_pol, rotation=40, ha="right")
            ax.set_title(TASK_NAMES[t])
            ax.set_ylabel("energy per metre [J/m]")
            ax.grid(axis="y", alpha=.3)
        axs[0][0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(paper / "figs/tasks_energy.pdf")
    except ImportError:
        pass
    print("\nwrote", RESULTS / "tasks_episodes.csv", RESULTS / "tasks_summary.csv", paper / "tables/tasks.tex")


if __name__ == "__main__":
    main()
