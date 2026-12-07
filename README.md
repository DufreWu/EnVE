# EnVE

EnVE: Environment-Aware Computing and Motion Co-Optimization for Energy-Efficient VLM-Enabled Mobile Robots.
On-robot VLMs (Qwen2.5-VL-3B, Qwen3-VL-4B, SmolVLM2-2.2B on a Jetson Orin NX) in three tasks: vision-language
navigation, semantic inspection, dynamic object following. Per inference cycle EnVE picks the GPU clock of the
request and of the idle gap, the motion (speed / following distance) and when to trigger the next request.

```
data/       measured CSVs from exps/vlm_bench.py: vlm_matrix.csv (Qwen2.5-VL-3B), vlm_matrix_qwen3vl4b.csv,
            vlm_matrix_smolvlm2.csv, each with its *_idle.csv
methods/    policies: baselines.py (DVFS only, speed given); problem.py / enve.py / joint_baselines.py
            (EnVE: joint GPU clock + speed, its Oracle and baselines)
            tasks.py           the three tasks: environment -> workload + staleness budget; cycle energy model
            task_policies.py   EnVE for the tasks (clock pair, motion, trigger / stop-and-look), ablations, baselines
            baselines.py  MaxPerf, Governor, MinCPU-MaxGPU, Speed-only, Input-only, Oracle
utils/      shared code
            paths.py      repo paths (ROOT, DATA, RESULTS, PAPER)
            vlm_data.py   load measurements, safety model (latency budget tau(v), max safe speed v*)
            plot_style.py figure style
exps/       experiments (run from any directory)
            vlm_bench.py              measure TTFT/TTA/energy on the Jetson (needs llama_cpp, power_monitor, root for DVFS);
                                      --vlm qwen25vl3b | qwen3vl4b | smolvlm2
            eval_tasks.py             EnVE vs baselines on the three tasks x VLMs, closed loop -> results/tasks_*,
                                      paper/tables/tasks.tex, paper/figs/tasks_energy.pdf
            eval_baselines.py         trace-driven evaluation of methods/baselines.py -> results/, paper/tables, paper/generated
            eval_enve.py              EnVE vs joint baselines (energy per metre, stops) -> results/enve_*, paper/tables/enve.tex
            motivation_figs.py        motivation figures + numbers (run eval_baselines.py first)
            mech_energy.py            joint (v, f_GPU) choice with mechanical power -> paper/figs/obs8_*.pdf
            vlm_speed_requirements.py input -> latency -> speed-aware DVFS exploration
            motivation.ipynb          observation figures obs1-obs4 (paper/figs)
env_hil/    closed-loop simulation of the tasks
            task_sim.py        time-stepped robot / target / board (measured latency and energy), task failures
            scenarios/tasks.yaml  zone types, weights and parameters of the three tasks' scenarios
            config.yaml        robot / camera / rate / policy parameters
            robot.py           differential drive: wheel / turn limits, pure pursuit, safe-stop rule, P_mech
results/    CSV outputs of the experiments
paper/      LaTeX source; `make` regenerates assets via exps/ and builds main.pdf
```

Typical run:

```bash
# on the Jetson (models in workloads/vlm_models/, not in git), one matrix per VLM:
sudo -E python3 exps/vlm_bench.py --vlm qwen3vl4b --cpu 576 --gpu 306,408,510,612,714,816,918 --governor default \
    --res 224x168,336x252,448x336,672x504 --n-img 1,2,4 --n-txt 32,128,512 --n-decode 32 --n-list 1,8,16,32 \
    --reps 3 --warmup 1 --max-vis 100000 --idle-s 20 --out data/vlm_matrix_qwen3vl4b.csv
python exps/eval_tasks.py                    # three tasks x measured VLMs, 20 episodes each
python exps/eval_baselines.py
python exps/eval_enve.py                     # --vmax 1.5 --constraint braking --dsafe 4,6,8 --seg 20
python exps/motivation_figs.py
python exps/mech_energy.py
cd paper && make pdf
```

New method: add a function `(F, scen) -> {scenario: (cpu, gpu)}` under `methods/` and register it in
`POLICIES` (methods/baselines.py); `exps/eval_baselines.py` evaluates every registered policy.
For the joint problem, add a class with `decide(event) -> ((cpu, gpu), v)` to `BASELINES`
(methods/joint_baselines.py); `exps/eval_enve.py` evaluates it.

The sign-reading junction experiments (scenario YAMLs, route generator, discrete LEFT / RIGHT / STRAIGHT
protocols, case studies) were removed; they are kept in git at tag `routes-v1`.
