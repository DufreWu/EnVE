# EnVE

Energy-aware DVFS for an on-robot VLM (Qwen2.5-VL-3B on Jetson Orin NX): input × speed × DVFS.

```
data/       measured CSVs from exps/vlm_bench.py (vlm_matrix.csv, vlm_matrix_idle.csv, vlm_measured.csv)
methods/    policies: baselines.py (DVFS only, speed given); problem.py / enve.py / joint_baselines.py
            (EnVE: joint GPU clock + speed, its Oracle and baselines)
            baselines.py  MaxPerf, Governor, MinCPU-MaxGPU, Speed-only, Input-only, Oracle
utils/      shared code
            paths.py      repo paths (ROOT, DATA, RESULTS, PAPER)
            vlm_data.py   load measurements, safety model (latency budget tau(v), max safe speed v*)
            plot_style.py figure style
exps/       experiments (run from any directory)
            vlm_bench.py              measure TTFT/TTA/energy on the Jetson (needs llama_cpp, power_monitor, root for DVFS)
            eval_baselines.py         trace-driven evaluation of methods/baselines.py -> results/, paper/tables, paper/generated
            eval_routes.py            summary of the closed-loop comparison on the generated routes
            case_study.py             case studies A office / B warehouse / C hospital: statistics + timeline figure
            eval_enve.py              EnVE vs joint baselines (energy per metre, stops) -> results/enve_*, paper/tables/enve.tex
            motivation_figs.py        motivation figures + numbers (run eval_baselines.py first)
            mech_energy.py            joint (v, f_GPU) choice with mechanical power -> paper/figs/obs8_*.pdf
            vlm_speed_requirements.py input -> latency -> speed-aware DVFS exploration
            motivation.ipynb          observation figures obs1-obs4 (paper/figs)
env_hil/    closed-loop (hardware-in-the-loop) scenarios: one program, one YAML per scene
            config.yaml        environment parameters (corridor width, D_safe, speed, camera, LiDAR,
                               diff-drive robot, 60/20/10 Hz rates, RTF, actions, VLM/DVFS); --set / --sweep
            scenarios/*.yaml   t_junction, cross, semantic_corridor, warehouse: map (expressions of the
                               corridor width w and D_safe D), signs, decision tree of LEFT/RIGHT/STRAIGHT
                               (STOP always allowed), target, task instruction
            scenario.py        loads a YAML: geometry, decision nodes, VLM question, answer parsing
            camera.py, lidar.py  front RGB camera (ray casting), 2-D LiDAR + footprint collision
            robot.py           differential drive: wheel / turn limits, pure pursuit, safe-stop rule, P_mech
            vlm.py             TraceVLM (replays data/; answers = ground truth, energy statistics only) | LocalVLM
                               (local Qwen2.5-VL reads the frames + trace timing/energy) | JetsonVLM (llama.cpp +
                               DVFS + power monitor, all on the board) | RemoteVLM (VLM on the board over HTTP)
            vlm_server.py      VLM server on the Jetson for the Isaac Sim (PC) <-> Jetson real-time loop
            profiles/*.yaml    scenario types of the one generator: random (Random Mode), office / warehouse /
                               hospital (Custom Mode, case studies A/B/C), minimal (10 events, first HIL loop)
            gen_routes.py      procedural generator: corridor-grid routes with 10-20 decision events, each with
                               its own D_safe, segment length, resolution, images, prompt and speed limit;
                               fixed seeds, saved to scenarios/routes/ + manifest.csv; --usd exports the scenes
            validate.py        geometry / task checks (footprint clearance, trigger / boundary order, straight
                               approach, boundary across the corridor, sign in view, prompt without the answer)
            policy.py          EnVE / joint baselines in the loop: GPU clock + speed per decision (config policy.name)
            sim.py             multi-rate episode (physics 60 / control 20 / camera 10 Hz); event mode or
                               --realtime (wall-clock paced, VLM in a parallel thread)
            run_case.py        CLI: scenarios, --set, --sweep, --realtime, CSV, figures, camera frame
            build_usd.py       YAML -> scenes/<name>.usda for Isaac Sim (run with the env_isaacsim python)
            isaac_view.py      --show isaac: live Isaac Sim view (robot, front camera rendered by RTX, panel)
results/    CSV outputs of the experiments
paper/      LaTeX source; `make` regenerates assets via exps/ and builds main.pdf
```

Typical run:

```bash
python exps/eval_baselines.py
python exps/eval_enve.py                     # --vmax 1.5 --constraint braking --dsafe 4,6,8 --seg 20
python exps/motivation_figs.py
python exps/mech_energy.py
cd paper && make pdf

python env_hil/run_case.py --all --plot results/hil_scenarios.pdf      # closed loop, all scenarios (trace)
python env_hil/run_case.py --all --sweep D_safe speed=0.5:3:0.5 --out results/hil_sweep.csv
python env_hil/run_case.py --all --sweep policy.name D_safe=4,8,15 --reps 3   # EnVE vs baselines, closed loop
python env_hil/gen_routes.py --mode random --n 20                              # Random Mode: route_000..019
python env_hil/gen_routes.py --mode custom --n 10                              # Custom Mode: office_/warehouse_/hospital_000..009
python env_hil/gen_routes.py --mode minimal                                    # scenarios/minimal_10.yaml
python env_hil/validate.py --routes '*'                                        # checks (also run by the generator)
python exps/case_study.py --n 10                                               # case studies -> paper/figs/case_study.pdf
python env_hil/run_case.py --routes 'hospital_*' --sweep policy.name
python env_hil/run_case.py --routes --sweep policy.name --out results/routes_policies.csv && python exps/eval_routes.py
~/miniconda3/envs/env_isaacsim/bin/python env_hil/build_usd.py --routes '*'   # USD of every route
~/miniconda3/envs/env_isaacsim/bin/python env_hil/run_case.py --routes 'office_*' --show isaac --headless --sweep policy.name   # batch, Isaac camera, no GUI
~/miniconda3/envs/env_isaacsim/bin/python env_hil/run_case.py --all --set vlm.backend=local   # no Jetson: local Qwen2.5-VL (GPU) answers, Jetson-trace latency/energy
sudo -E python env_hil/run_case.py --scenario cross --realtime --set vlm.backend=jetson   # on the Jetson
sudo -E python env_hil/vlm_server.py --engine jetson                          # Jetson: VLM server (port 8765)
~/miniconda3/envs/env_isaacsim/bin/python env_hil/run_case.py --scenario minimal_10 --realtime --show isaac \
    --set vlm.backend=remote vlm.url=http://JETSON_IP:8765 policy.name=EnVE   # PC: Isaac Sim <-> Jetson loop
python env_hil/run_case.py --routes 'office_*' --set vlm.backend=local vlm.protocol=cot vlm.n_act=auto policy.n_out=online
                                   # autonomous run: real answers drive the robot (vlm.follow=vlm), cot protocol,
                                   # retries + dead-end recovery; <out>_queries.csv keeps every full VLM response
python exps/vlm_pareto.py --protocol json                                      # structured extraction accuracy
python env_hil/validate.py --routes '*' --legibility 10 --strict               # legibility / semantic checks as errors
~/miniconda3/envs/env_isaacsim/bin/python env_hil/build_usd.py --all   # USD scenes
~/miniconda3/envs/env_isaacsim/bin/python env_hil/run_case.py --scenario cross --show isaac   # live in Isaac Sim (add --set vlm.backend=local)
```

Answer protocols (config vlm.protocol; env_hil/scenario.py PROTOCOLS): direct (one word), reason (sign row, then
"Action: X"), cot (1-2 sentences, then "Action: X"), json (structured row / arrow / action). Every backend uses the
same question, parser and stop condition (generation ends at the final action or vlm.max_new); the latency is the
time to that token and meta.n_out the tokens generated. The policies plan with vlm.n_act output tokens (auto: per
protocol; policy.n_out=online: a quantile of the lengths actually seen), latency / energy for any length
interpolated from the 1/8/16/32-token measurements (methods/problem.py). Route files saved before the legibility
settings (profiles: sign_z, legibility_px, res_auto) keep their original signs and D_safe; regenerate with
`gen_routes.py --mode custom --n 10 --regenerate` for readable signs (then rerun the baselines).

New method: add a function `(F, scen) -> {scenario: (cpu, gpu)}` under `methods/` and register it in
`POLICIES` (methods/baselines.py); `exps/eval_baselines.py` evaluates every registered policy.
For the joint problem, add a class with `decide(event) -> ((cpu, gpu), v)` to `BASELINES`
(methods/joint_baselines.py); `exps/eval_enve.py` evaluates it.

New scenario type: copy a profile in env_hil/profiles/ (keys documented in office.yaml) and run
`gen_routes.py --profile <name>`; every baseline is then run on the same saved route files. A hand-made
scene: copy a YAML in env_hil/scenarios/ and change the map, the decision boundaries, the signs and the
instruction; run_case.py and build_usd.py pick it up by name (validate.py checks it). The values in env_hil/config.yaml are
initial suggestions, not validated settings: take the speed range and robot limits from the real platform.
