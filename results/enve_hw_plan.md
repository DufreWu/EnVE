# EnVE 硬件实验方案 v2：Trajectory Replay-based Hardware Evaluation（TRHE）

日期 2026-12-07（v2，取代 v1 的执行顺序；v1 的真实机器人部分移到附录 D，状态为 Deferred）。

## 0. 定位与状态

**本阶段定位**：Trajectory Replay-based Hardware Evaluation。具体做法：
- 已有渲染轨迹（RGB 序列 + GT）由软件虚拟机器人按真实单调时钟"行驶"；
- 在真实 Jetson Orin NX 上执行 GPU 调频和 VLM 推理，测量真实时延和计算能耗；
- 机械能耗由现有模型估算。

它**不是**完整的机器人闭环 HIL 实验：
- 图像不随机器人动作改变；
- 没有真实底盘；
- 没有在线仿真。

| 项目 | 状态 |
|---|---|
| Isaac Sim 在线仿真 | **Deferred**（Isaac Sim 当前不可用；不启动，不生成新仿真数据） |
| 真实机器人机械功耗测量 | **Deferred**（附录 D.1–D.3） |
| Runtime Mechanical Calibration | **Deferred**（附录 D.4–D.5） |
| Static 对比 Runtime-adaptive EnVE（机械模型自适应） | **Deferred**（附录 D.7） |
| Jetson GPU 实测（Task 2） | 当前阶段，§4 |
| Virtual Robot Motion 与 EnVE Runtime（Task 3–4） | 当前阶段，§2–§3 |
| 对照实验（Task 5–6） | 当前阶段：先小规模（§8），通过后再扩大（§9） |

## 1. 保持不变的模型和数据（Task 1）

| 项目 | 来源 | 本阶段用法 |
|---|---|---|
| Frozen SQM（B4c 主模型，QoS 主档 0.9/0.1） | `results/obs13seq_SQM_frozen.json` | 计算可行 Δs 集合，只读 |
| Map-based Environment Estimation（Mode B primary） | `exps/obs13_modeb.py`、`results/obs13seq_modeb_*` | 环境先验 W、E，只读 |
| Computing Model | `results/enve_joint_models.json` | 优化器输入；Task 2 只**评估**它的误差，不替换 |
| Existing Mechanical Model（DARO） | `methods/loco.py` | 估算机械能耗，不修改 |
| Joint Optimizer | `exps/enve_joint.py`（`solve`、`J`、`feasible_motion`） | 只 import 调用，不修改；新增策略在新模块中复用其函数 |
| 图像序列、GT、缓存预测 | `data/obs13seq/**`（冻结清单 `results/freeze_obs13_v1/`） | 图像和 GT 只读；**缓存预测不用于本阶段的语义结果**，只用于事后对照 |

新代码一律写成新文件，冻结文件不修改。每次运行前执行 `md5sum -c` 校验冻结清单，校验结果写入运行元数据。

## 2. 代码实现方案

### 2.1 模块

| 文件 | 内容 | 运行位置 |
|---|---|---|
| `exps/trhe_gpu_bench.py` | Task 2 微基准：切换时延、切换能耗、空闲后首次推理、周期推理、固定频率与 Race-to-Idle 对比、计算模型误差 | Jetson（root） |
| `exps/trhe_policies.py` | 7 种策略的配置求解。复用 `enve_joint.solve`；新增 `SM-RtI` 候选集（f_act = 918，f_idle = 306）。SQM 可行集由 `obs13_sqm.sqm_predict` 加 Mode B 输入计算 | Jetson CPU（任务开始前） |
| `exps/trhe_runtime.py` | 运行时：虚拟机器人、调度器、推理工作进程、功率记录进程、任务执行器、日志 | Jetson（root） |
| `exps/trhe_eval.py` | 离线评价：用 GT 和冻结的决策规则（复用 `obs13_seq_qos.apply_rule` 和事件定义）计算语义指标；能耗分解；汇总表 | 桌面 |
| `exps/trhe_selftest.py` | 不需要 GPU 的自检：模拟推理工作进程（按设定时延 sleep）+ `SyntheticPowerMonitor`，验证调度、截止期和漏采逻辑 | 桌面或 Jetson |

依赖：现有 `power_monitor`（INA3221 采样、CPU 锁频）和 `vlm_bench.VlmRunner`（llama.cpp 推理）。GPU 调频使用一个新的轻量设置函数（直接写 devfreq 的 userspace set_freq / min / max，并以 1 ms 轮询读回 cur_freq）。原 `set_gpu_frequency` 有 50 ms 轮询粒度，不适合测切换开销；它只在会话开始时用于初始锁定。

### 2.2 进程结构（推理不阻塞虚拟运动）

```
┌──────────────────────┐  请求 (k, frame, f_act, f_idle)   ┌──────────────────────────┐
│ 调度器进程（主）      │ ─────────────────────────────▶ │ 推理工作进程              │
│ · 虚拟机器人 s(t)     │ ◀───────────────────────────── │ · 常驻 VLM（llama.cpp）   │
│ · 触发判定            │   结果 (k, 时间戳, 文本, 状态)   │ · GPU 调频（act / idle）  │
│ · 截止期 / 漏采记录   │                                  └──────────────────────────┘
└──────────────────────┘
┌──────────────────────┐
│ 功率记录进程          │  INA3221 全部通道，5 ms 采样，原始样本落盘（不在线积分）
└──────────────────────┘
```

- 三者都使用系统级 `CLOCK_MONOTONIC`（Python `time.monotonic_ns()`，跨进程可比）。
- 调度器只做轻量计算和绝对时间睡眠，不等待推理。推理在独立进程中，调度器永远不会被推理阻塞。
- 任务的图像在任务开始前已解码并缩放到 448×336，放在工作进程内存中。推理时延不包含磁盘 I/O；预处理时间单独记录。
- CPU 锁定在 576 MHz（与计算模型剖面一致），EMC 不改动、只记录。

## 3. 运行时调度流程（Task 3–4）

### 3.1 任务执行流程

```
加载：任务配置（轨迹、查询 q、VLM、决策规则、QoS 档）、Mode B 环境先验 W、E、D
1  SQM：feasible = {Δs : recall_lo(Δs) ≥ R_min 且 FAR_hi(Δs) ≤ F_max}      （冻结 B4c，场景历史标定）
2  优化器：cfg = policy.solve(feasible, compute_model, mech_model)           （记录求解时间）
3  若 cfg.status == infeasible：记录 admission = 0 和原因，不执行该任务，结束
4  得到 (Δs, v, f_act, f_idle)；工作进程预加载该任务的帧，GPU 设为 f_idle，待机 2 s 稳定
5  t0 = monotonic()；虚拟机器人从 s = 0 以速度 v 出发：s(t) = ∫ v dt = v·(t − t0)
6  触发点 s_k = φ + k·Δs（φ = 采样相位），计划触发时刻 t_k = t0 + s_k / v
   for k = 0, 1, …, 直到 s_k > D:
       睡到 t_k（绝对时间）；记录实际唤醒时刻和抖动
       frame_k = round(s(t_wake) / 0.1)          ← 取当前位置对应的 RGB 帧（不是计划位置）
       若工作进程仍忙（上一请求未返回）：
           记录 missed（status = missed_busy），该帧不观测，不排队
       否则：发送请求 (k, frame_k, f_act, f_idle)
       收到的结果随时记录（不阻塞）
7  到达终点（s = D）后，等待最后一个在途请求返回（只记录，不延长虚拟时间），GPU 回到 f_idle
8  事后：机械能 E_mech = P_mech(v) · D / v（现有模型）；计算能 = 功率样本积分（实测）
```

工作进程收到请求后依次执行：
1. 如果 f_act ≠ 当前频率，切换到 f_act（记录切换开始和完成时刻）；
2. 推理（记录开始、首 token、结束时刻）；
3. 如果 f_idle ≠ f_act，切换到 f_idle（记录）；
4. 返回结果。

### 3.2 截止期与漏采（不暂停虚拟时间）

- **截止期**：请求 k 的截止期是下一次计划触发时刻 t_{k+1} = t_k + Δs/v。完成时刻是工作进程返回结果的时刻，包含切换到 f_act 的时间；之后切回 f_idle 的时间不计入完成时刻，但如果它延误了下一次请求，会在下一次请求中体现。
- **Deadline violation**：完成时刻晚于 t_{k+1}。
- **Missed sampling opportunity**：触发时刻 t_{k+1} 到达时工作进程仍忙，第 k+1 帧不被观测（丢弃，不排队）。
- 虚拟时间从不暂停或回退：s(t) 只由真实时钟决定。迟到的结果照常记录，并按其**图像所在位置**参与语义评价（反映"拍摄位置"，而不是"结果到达位置"）。
- 迟到结果对响应距离的影响（结果到达时机器人已多走 v·(t_done − t_k)）单独记录为"检测滞后距离"。
- 调度器自身的唤醒抖动（t_wake − t_k）逐次记录。门槛：p99 ≤ 5 ms（见 §8）。

### 3.3 语义评价（事后、离线）

- 每个任务的实际观测序列 = 成功返回的 (s_k, YES/NO)。漏采的帧不在序列中。
- 用冻结的决策规则（R1_any / R2_consec2 / R3_2of3）和冻结的事件及 GT 定义计算：
  - Event recall；
  - 是否出现误报（mission FAR 的单次实现）；
  - Mission success。
- R2 和 R3 的"连续"按实际观测序列计算：漏采会打断连续性，这是真实效果，不做修补。
- 缓存预测只做事后对照：同一帧的实时输出与缓存输出是否一致（检查推理确定性），不替代实时结果。

## 4. Jetson GPU 实测（Task 2）

两个 VLM（Qwen3-VL-4B、Qwen2.5-VL-3B），输入 448×336 单帧，输出 2 token（YES/NO），CPU 576 MHz，所有 GPU 任务串行运行。图像取自现有序列（固定抽样 20 帧，循环使用）。

| 实验 | 设计 | 产出 |
|---|---|---|
| B1 切换时延 | 7 档频率的所有有序对（42 对），每对 30 次，随机顺序；从写 devfreq 到 cur_freq 读回目标值（1 ms 轮询）；两次切换间隔 1 s | t_switch(f_from → f_to)：中位数、p95、最大值 |
| B2 切换能耗 | 每对 306 ↔ 918、306 ↔ 816、816 ↔ 918 各 50 次：切换窗口 ±1 s 的 VDD_IN 能量，减去两侧稳态功率 × 时间；另做同长度、不切换的对照窗口（差分）。先实测 INA3221 的有效更新率，报告分辨率限制 | E_switch 及其分辨率 |
| B3 空闲后首次推理 | 空闲时长 {0.5, 1, 2, 5, 10, 30, 60} s × 空闲频率 {306, 918}，推理频率 918；每格 10 次；对照为背靠背稳态推理 | 首次推理额外时延和能耗与空闲时长的关系；判断此前剖面中第 0 次重复的 0.9–4.1 J 超额是不是周期推理中每次都会出现 |
| B4 周期推理能耗 | 周期 T ∈ {1.0, 1.25, 1.5, 2, 3, 5} s × 时钟 {918/918, 816/816, 918/306, 816/306}；每格 60 个周期（舍弃前 5 个） | 每周期能耗（推理、切换、空闲分段）、时延分布、截止期违约率 |
| B5 固定频率与双频率 Race-to-Idle | 由 B4 得出：同一周期下 918/918 对比 918/306（以及 816/·），包含切换开销后的净节能和时延代价 | 净节能、增加的时延 |
| B6 计算模型误差 | 用冻结的计算模型预测 B4 每格的 L、E_req、P_idle 和周期能耗 E_cycle = E_req(f) + P_idle(f_i)·(T − L)，与实测对比 | MAPE、偏差、最大误差；模型不修改，误差如实报告 |

如果 B1/B2 显示切换开销不可忽略，冻结的优化器不会计入它（C1 只用 L_plan）。这会在 Race-to-Idle 策略中表现为更多截止期违约或更高能耗；这是本阶段要测出来的结果，不在本阶段修改优化器。是否在后续版本中把切换开销加入优化器，由研究者决定。

## 5. 对照策略（Task 5）

所有策略使用相同的任务、语言查询、VLM、决策规则、QoS 阈值、安全约束（C1、C2）和速度界。

| 策略 | Δs | v | f_act / f_idle | 是否检查 SQM 可行性 |
|---|---|---|---|---|
| Fixed configuration | Δs_fix（≥ L_plan(918) 的最小候选） | 1 m/s | 918 / 918 | 否（照常运行，事后报告 QoS） |
| DVFS-only | Δs_fix | 1 m/s | 优化（7 × 7） | 否 |
| Motion-only | Δs_fix | 优化 | 918 / 918 | 否 |
| Sampling-only | SQM 可行集内优化 | 1 m/s | 918 / 918 | 是 |
| Sampling–Motion | SQM 可行集内优化 | 优化 | 918 / 918 | 是 |
| Sampling–Motion + Race-to-Idle | SQM 可行集内优化 | 优化 | 918 / 306（固定双频） | 是 |
| Full EnVE | SQM 可行集内优化 | 优化 | 优化（7 × 7） | 是 |

- Sampling-only 对应 `enve_joint` 中的 Interval-only，Sampling–Motion 对应 Interval+Speed；Sampling–Motion + Race-to-Idle 是新增候选集，在 `trhe_policies.py` 中实现，复用冻结的 `J` 和 `feasible_motion`。
- 模型层面的结果已经显示 Full EnVE 多数情况下选 918/306，因此预计它与 Sampling–Motion + Race-to-Idle 非常接近。如实报告。
- 环境先验：主分析用 Mode B primary（部署可得）。Oracle 输入只作诊断，不作主结果。

## 6. 评价指标（Task 6）

实测与模型估算严格分列。表头标注：〔实测〕或〔模型〕。

| 指标 | 定义 | 类型 |
|---|---|---|
| Actual inference latency | 触发 → 结果返回（含切换到 f_act）；另列纯推理时间 | 〔实测〕 |
| Actual computing energy | 任务时间窗 [t0, max(t_end, 最后完成)] 内 VDD_IN 积分；分解为推理段、切换段、空闲段 | 〔实测〕 |
| GPU switching overhead | 每次切换的时延；切换次数 × E_switch（B2） | 〔实测〕 |
| Inference deadline violations | 违约请求数 / 发出请求数 | 〔实测〕 |
| Missed inference requests | 漏采数 / 计划触发数 | 〔实测〕 |
| Actual inference count | 实际完成的推理次数（及每米次数） | 〔实测〕 |
| Event recall | 任务内被检测到的事件比例（冻结规则） | 〔实测语义输出 + GT〕 |
| Mission FAR | 出现 ≥ 1 次误报的任务比例 | 〔实测语义输出 + GT〕 |
| Mission success rate | 所有事件被检测且无误报的任务比例 | 〔实测语义输出 + GT〕 |
| Admission rate | 策略返回可行配置的任务比例（不检查 SQM 的策略恒为 1） | 规则 |
| Overall compliant completion rate | 被接纳 **且** 实际 recall ≥ R_min **且** 无误报（满足 FAR 档）的任务数 / 全部任务数（含被拒绝的） | 〔实测〕 |
| Estimated mechanical energy | P_mech(v) · D / v（DARO 现有模型；恒速，不含起停） | 〔模型〕 |
| Estimated total energy per distance | (实测计算能 + 模型机械能) / D | 〔实测 + 模型〕 |

附加诊断：
- 调度抖动；
- 检测滞后距离；
- 优化器和 SQM 求解时间；
- 实时输出与缓存输出的一致率；
- 冻结计算模型对每个任务计算能耗的预测误差。

注意：单个任务的 FAR 只有 0/1 一次实现，按任务汇总成比例；与仿真回放中按"全部采样相位平均"的 FAR 不完全同口径，报告时说明。

## 7. 数据记录格式

### 7.1 目录

```
data/trhe/<session_id>/                   session_id = <YYYYMMDD_HHMM>_<vlm>_<kind>
    meta.json          会话元数据
    power.csv          功率原始样本（全部通道）
    clocks.csv         每次 GPU 切换记录
    requests.csv       每个计划触发一行
    missions.csv       每个（任务 × 策略 × 重复）一行
    bench_*.csv        Task 2 各微基准的原始行
    stdout.log         运行日志
```

- 原始文件只写一次，之后不修改。
- 每次会话结束后 rsync 回桌面，文件 md5 记入 `data/trhe/MANIFEST.md5`。

### 7.2 字段

所有 `*_ns` 都是 CLOCK_MONOTONIC 整数纳秒。

| 文件 | 列 |
|---|---|
| meta.json | session_id, kind（bench / smoke / main）, vlm, model_file_md5, cpu_mhz, emc_hz, gpu_levels, ina_update_ms, power_period_ms, code_commit, freeze_check（OK / FAIL）, sqm_md5, m3_md5, compute_model_md5, mech_model, qos, rule, prompt_template, n_decode, image_size, start / end_ns, host, notes |
| power.csv | t_ns, vdd_in_w, vdd_cpu_gpu_cv_w, vdd_soc_w, gpu_cur_hz |
| clocks.csv | t_req_ns, t_ok_ns, f_from_mhz, f_to_mhz, polls, ok, context（act / idle / bench）, mission_id, k |
| requests.csv | mission_id, k, s_plan_m, t_plan_ns, t_wake_ns, s_actual_m, frame, status（done / missed_busy / error）, t_send_ns, t_sw_act_start_ns, t_sw_act_end_ns, t_inf_start_ns, t_ttft_ns, t_inf_end_ns, t_sw_idle_end_ns, t_done_ns, latency_ms, deadline_ns, deadline_violation, lag_dist_m, n_vis, n_txt, n_out, text, answer（YES / NO / INVALID）, cached_answer |
| missions.csv | mission_id, phase, traj, layout, q, window, interference, D_m, policy, rep, phase_offset_m, rule, qos, inputs（modeB_primary / oracle）, W_est, E_est, feasible_set, admission, cause, ds_m, v_mps, f_act, f_idle, J_pred_Jpm, solve_ms, t0_ns, t_end_ns, t_last_done_ns, n_plan, n_sent, n_done, n_missed, n_deadline_viol, n_switch, E_comp_meas_J, E_inf_J, E_switch_J, E_idle_J, E_comp_pred_J, E_mech_model_J, J_total_Jpm, n_events, recall, fa_count, far_flag, success, compliant |

## 8. 小规模测试方案（执行完整实验前的门槛）

| 步骤 | 内容 | 通过标准 |
|---|---|---|
| S0 自检（桌面，无 GPU） | `trhe_selftest.py`：模拟推理时延 {0.5, 0.9, 1.1, 1.6}× 周期，确定性；模拟功率 | 时延 < 周期时无漏采、无违约；1.1× 时每次违约，且漏采模式与理论一致；1.6× 时约每两次漏一次；虚拟时间从不暂停（s(t_end) = v·(t_end − t0)，误差 < 1 mm）；日志字段完整 |
| S1 Jetson 冒烟 | B1 只测 306 ↔ 918 各 10 次；B4 只测 1 格（T = 2 s，918/306，20 个周期）；单个 VLM（Qwen3） | 调频读回成功率 100 %；功率样本间隔 p99 ≤ 10 ms；能量闭合：推理 + 切换 + 空闲分段之和与总积分差 ≤ 1 % |
| S2 单任务 | Office2 一条短窗口 I1 轨迹 × 查询 A × Fixed 和 Full EnVE，Qwen3 | 调度抖动 p99 ≤ 5 ms；所有请求都有完整时间戳；离线语义评价可复现（重复运行同一日志结果相同）；实时与缓存输出一致率 ≥ 95 %（低于此值先排查，不继续） |
| S3 代表性小集 | 4 条轨迹 × 查询 A、B × 7 种策略 × 2 个 VLM × 1 次重复，相位 φ = 0。轨迹：Office2 oa00（I0 与 I1 成对）、Room2 rb00（I1），以及仓库 1 条长窗口 I1 轨迹 | 全流程无人工干预跑完；各指标都能产出；结果与模型层预测方向一致，或差异能被 Task 2 的测量解释 |

预计耗时（Jetson）：
- Task 2 全部微基准：约 2.5–3 h（两个 VLM）；
- S1：约 15 min；S2：约 10 min；
- S3：112 个任务 × 平均约 15 s，加模型加载和稳定等待，约 1 h。

S0–S3 的结果会汇总成报告提交研究者。通过后才进行 §9 的完整实验。

## 9. 完整实验（待 S0–S3 通过并获批准后）

- 轨迹：五个阶段（warehouse、office、room、office2、room2）中每个场景 × 窗口 × 干扰组合各取若干条；主分析用独立验证布局 office2 / room2；查询 A、B。
- 重复：每个任务 × 策略至少 3 次，采样相位 φ ∈ {0, Δs/3, 2Δs/3}；策略顺序随机区组。
- 预计规模和时长在 S3 后根据实测单任务耗时给出。

## 10. 局限（本阶段）

1. **不是闭环 HIL**：图像来自预渲染轨迹，不随策略的速度改变而变化（运动模糊、曝光等速度相关的图像效应没有体现）。只有采样位置和时间是真实的。
2. **机械能是模型估算**（DARO 外部模型，原始数据缺失，拟合误差不可算），恒速、不含起停和转弯。总能耗中只有计算部分是实测。
3. **计算能是整板 VDD_IN**：包含调度器、功率采样等软件开销。这些开销真实存在，但不全部属于推理；会单独测量空载基线作为参考。
4. **单次实现**：每个任务的语义结果是一次采样相位的实现；与仿真中"全部相位平均"的统计口径不同。
5. **冻结优化器不计切换开销**，Race-to-Idle 的真实代价由本阶段测出，但不在本阶段修正。
6. **仿真图像**：语义结论仍然局限于仿真场景（SQM 在仿真中建立和验证）。


---

## 附录 D（Deferred）：v1 真实机器人方案

> **状态：Deferred**（2026-12-07，研究者决定）。Isaac Sim 当前不可用，暂不进行真实机器人机械功耗测量、Runtime Mechanical Calibration、Static 与 Runtime-adaptive 对比及真实机器人端到端实验。以下 v1 内容原样保留，供恢复时使用；其中 D.6（GPU 切换与周期推理）已被本文 §4 取代。

日期 2026-12-07。前提：Obs. 1.3 数据集、SQM、标定方法、QoS 阈值和独立验证结果已冻结（`results/freeze_obs13_v1/`）。本阶段**不修改语义感知模型和 QoS 约束**，只做三件事：
- 用实测替换运动功耗模型；
- 实测计算侧参数；
- 在真实机器人上比较 EnVE 与各基线。

各项任务与章节对应：

| 任务 | 章节 |
|---|---|
| 1 机械功耗测量 | §D.1 |
| 2 速度–功耗模型 | §D.3 |
| 3 Runtime Mechanical Calibration | §D.4 |
| 4 接入优化器 | §D.5 |
| 5 GPU 切换与周期推理实测 | §D.6 |
| 6 Static 对比 Runtime-adaptive | §D.7 |
| 7 端到端与公平 baseline | §D.8 |

需要研究者提供的平台信息列在 §D.0。

---

### D.0 开始前需要确认的平台信息（仓库中没有）

仓库只记录了差速底盘的假设参数（`env_hil/config.yaml`：轮距 0.4 m、a_max 2 m/s²），以及 DARO 多项式"是实验室真实机器人的拟合，原始数据不在仓库"。以下信息决定传感器选型和测试场地，需要研究者确认：

1. 机器人型号、驱动形式（差速 / 麦轮 / 阿克曼）、电机与驱动器型号。
2. 驱动器能否输出母线电流和电压遥测（例如 CAN / UART 的 bus current）；能的话可以省掉外置传感器，但要先标定。
3. 电池电压、驱动系统与 Jetson 是否共用电池、配电拓扑（能否在驱动器输入端串入分流器）。
4. 是否运行 ROS 2；轮式里程计和 IMU 的话题与频率。
5. 安全最高速度、可用直线场地长度和环形路线（决定稳态窗口能做到多长）。
6. 是否有电机或驱动器温度传感器。

电池不建模（不在研究范围）。电池电压和 SOC 只作为协变量记录。

---

### D.1 机械驱动系统功耗测量方案

#### D.1.1 测量对象与边界

```
电池 ─┬─[S_drive]─ 电机驱动器 ── 电机 ×2        ← P_drive：替换 DARO 的对象
      ├─[INA3221 VDD_IN]─ Jetson Orin NX        ← P_compute（已有测量链）
      └─[S_aux]─ 相机、激光雷达等其他负载        ← P_aux（单独记录，不计入两侧）
      [S_pack] 电池总线                          ← 校验：P_pack ≈ P_drive + P_compute + P_aux
```

- P_drive 定义为**驱动器输入端的电功率**，包括驱动器损耗。这与 EnVE 的能耗口径一致：机器人从电池取的能量。
- 电机机械输出功率不单独测，因为它不是优化目标。如果需要分析效率，可另加轮端扭矩估计，不在本方案范围。

#### D.1.2 传感器

| 测点 | 推荐 | 要求 |
|---|---|---|
| S_drive | 分流器 + INA228（20 位，I²C），或驱动器自带遥测（需先对照标定） | 采样 ≥ 200 Hz；电流带符号（制动回馈为负）；量程 ≥ 峰值电流 1.5 倍 |
| S_pack | 同上，或高精度功率计 | 用于能量闭合校验 |
| Jetson | 板载 INA3221（VDD_IN；必要时 VDD_CPU_GPU_CV、VDD_SOC） | 已有链路（`power_monitor`），≥ 50 Hz |
| 里程计 | 轮式编码器（左 / 右轮速）+ IMU | ≥ 50 Hz |
| 温度 | 电机或驱动器温度（如有）+ 环境温度 | 1 Hz |

**传感器验证（门槛 G1）**：
- 用可编程电子负载或台式电源，对照 0.5、1、2、5 A 等电流点；
- 功率误差 ≤ 2 %，零点漂移 ≤ 20 mA；
- 验证记录与数据一起保存。

**时间同步**：
- 所有数据流用同一时钟（Jetson 的 CLOCK_MONOTONIC，或 ROS 2 时间）打时间戳。
- 外置采集器如果用自己的时钟，每次运行开始和结束各打一次同步脉冲（GPIO 翻转，由两侧同时记录），离线做线性对齐，残差 ≤ 5 ms。

#### D.1.3 测量工况

**A. 稳态速度扫描**（建立 P(v)）

| 项 | 设置 |
|---|---|
| 速度 | 0（驱动使能、静止保持）、0.1、0.2、0.3、0.5、0.75、1.0、1.25、1.5、1.75、2.0 m/s，以及安全上限内更高的点。至少覆盖优化器使用的 0.1–2.0 m/s |
| 路线 | 直线，往返两个方向（抵消坡度），或环形路线 |
| 稳态窗口 | 加速结束后 ≥ 5 s，或 ≥ 5 m，取较长者；场地不够时用环形路线并剔除转弯段 |
| 重复 | 每个速度 ≥ 3 次（每个方向），速度顺序随机 |
| 预热 | 正式测量前连续行驶 10 min；另做一组冷启动对照，用于判断温度项是否需要保留 |

**B. 加速与制动**（建立加速项）
- 阶跃 0 → v、v → 0、v1 → v2；
- 加速度取 0.5、1.0、2.0 m/s² 三档（如果底盘允许）；
- 每种组合重复 3 次；
- 记录带符号电流，以量化回馈。

**C. 转弯**（端到端路线需要）
- 原地转向，ω ∈ {0.5, 1.0} rad/s；
- 固定曲率弧线，v ∈ {0.5, 1.0} m/s，半径 ∈ {1, 2} m。

**D. 条件变化**（Runtime Calibration 的动机与测试集）

| 因素 | 水平 |
|---|---|
| 地面 | 实验室硬地面；地毯或橡胶地垫 |
| 载荷 | 标称载荷；+5 kg（具体视底盘额定值而定） |
| 电池 | 高 SOC（> 80 %）；低 SOC（< 40 %），只作协变量 |
| 坡度 | 可选，小坡（≤ 3°）；只有场地允许时才做 |

完整析因不必要：
- A 在"硬地面、标称载荷、高 SOC"下完整做一遍，作为基准模型；
- D 的每个水平只做 A 的子集：速度取 0.3、0.5、1.0、1.5、2.0 m/s，各重复 2 次。

#### D.1.4 质量控制

剔除规则（预先固定）：
- 稳态段速度标准差 > 0.05 m/s 或 > 5 %；
- 轮速与 IMU 积分不一致，即打滑；
- 传感器掉帧 > 1 %；
- 同步残差 > 5 ms。

剔除的段保留在原始数据中，并标记原因。

能量闭合检查：每次运行的 |E_pack − (E_drive + E_compute + E_aux)| / E_pack ≤ 3 %。不满足的运行不进入建模。

---

### D.2 数据记录格式

#### D.2.1 目录结构

```
data/hw/<YYYYMMDD>/<run_id>/
    meta.json            运行元数据（见 2.2）
    power_drive.csv      驱动器输入功率流
    power_pack.csv       电池总线功率流（可选）
    power_jetson.csv     INA3221 各路
    odom.csv             轮速 / 里程计 / IMU
    cmd.csv              速度指令、控制器状态
    events.csv           离散事件：段开始/结束、VLM 推理开始/结束、时钟切换、标定更新、优化器重算
    temp.csv             温度
    sync.csv             同步脉冲时间戳（双时钟）
data/hw/segments.csv     所有运行的稳态段汇总（由离线脚本生成，原始文件不改）
```

- 原始流用 CSV 格式（每次运行一个文件，便于检查），离线处理后可另存为 parquet。
- 原始文件只写一次，之后不修改。

#### D.2.2 meta.json 字段

| 字段 | 示例 / 说明 |
|---|---|
| run_id | `20261215_A_v1.00_r2` |
| protocol | `mech_A`、`mech_B`、`mech_C`、`mech_D`、`gpu_switch`、`periodic`、`e2e` |
| protocol_version | `hwplan-v1` |
| robot | 型号、编号、固件版本 |
| drive | 驱动器型号、固件、控制模式 |
| battery | 电池编号、标称电压、开始和结束时的电压与 SOC |
| surface / payload_kg / slope_deg | 工况 |
| ambient_c | 环境温度 |
| warm | 已预热分钟数 |
| sensors | 每个传感器型号、采样率、标定文件 |
| sync | 同步方式、对齐残差 |
| code_commit / freeze_md5 | 代码版本、`obs13seq_SQM_frozen.json` 的 md5 |
| policy / config | 端到端实验中的策略名和完整参数 |
| operator / notes | 操作者、备注 |

#### D.2.3 数据流列定义

所有时间列 `t_ns` 都是同一单调时钟下的整数纳秒。

| 文件 | 列 |
|---|---|
| power_drive.csv | `t_ns, v_bus_V, i_bus_A`（带符号）`, p_W, sensor_status` |
| power_jetson.csv | `t_ns, vdd_in_W, vdd_cpu_gpu_cv_W, vdd_soc_W, gpu_cur_mhz, cpu_cur_mhz, emc_hz` |
| odom.csv | `t_ns, v_left_mps, v_right_mps, v_mps, omega_rps, a_mps2`（IMU 纵向）`, pitch_deg, x_m, y_m, theta_rad` |
| cmd.csv | `t_ns, v_cmd_mps, omega_cmd_rps, ctrl_state` |
| events.csv | `t_ns, type, key, value`。type 取值：`seg_start`、`seg_end`、`vlm_start`、`vlm_end`、`clk_req`、`clk_ok`、`calib_update`、`opt_solve`、`detect`、`estop` |
| temp.csv | `t_ns, motor_l_C, motor_r_C, driver_C, ambient_C` |

#### D.2.4 稳态段汇总（segments.csv，建模输入）

`run_id, seg_id, protocol, surface, payload_kg, soc_start, v_set, v_mean, v_std, a_mean, omega_mean, dist_m, dur_s, P_drive_mean_W, P_drive_std_W, E_drive_J, e_drive_Jpm, P_compute_mean_W, V_bus_mean, T_motor_mean, direction, valid, reject_reason`

---

### D.3 速度–功耗模型（替换 DARO）

#### D.3.1 候选模型（嵌套，离线选择）

用稳态段（工况 A）拟合，自变量为段平均速度 v：

| 模型 | 形式 |
|---|---|
| M1 | P = c0 + c1·v |
| M2 | P = c0 + c1·v + c2·v² |
| M3c | P = c0 + c1·v + c3·v³（DARO 形式） |
| M4 | P = c0 + c1·v + c2·v² + c3·v³ |

用工况 B 拟合加速项：E_ramp = k_a · |v1² − v0²| / 2（加速；制动时回馈另设 k_b，可为负），用阶跃段的超额能量（扣除对应稳态功率）估计。

用工况 C 拟合转弯项：P_turn = P(v) + k_ω·|ω|。只用于端到端路线的能耗核算，不进入直线巡检的优化目标。

温度项：只有当冷启动和预热的差异 > 3 % 时才保留，形式为 P · (1 + β·(T − T_ref))。否则删除，以保持模型简单。

#### D.3.2 拟合与选择

- 加权最小二乘，权重为段时长；c0 用静止段约束。
- 选择准则是**留一运行交叉验证**（leave-one-run-out）下的段功率 RMSE。若更复杂的模型改善不到 2 %，选更简单的。
- 报告：
  - 参数及按运行 bootstrap 的 90 % 区间（描述性）；
  - MAPE、最大 APE；
  - LORO MAPE，按速度分档；
  - 与 DARO 的偏差曲线；
  - e(v) = P(v)/v 及其最小点 v_mech*。
- **适用范围只限实测速度区间**。优化器的速度上下界相应收紧到实测范围，不做外推。
- 门槛 G2：基准工况下 LORO MAPE ≤ 5 %（低速段 v ≤ 0.3 m/s 允许 ≤ 10 %，因为功率小、相对误差大）。不满足时先排查测量问题，不放宽门槛。

#### D.3.3 产出

- `results/hw_mech_model.json`：模型形式、参数、协方差、适用速度区间、基准工况、拟合数据清单的 md5。
- 它取代 `methods/loco.py` 中的 DARO 系数，作为 Static EnVE 的运动模型。DARO 保留为历史对照，不删除。

---

### D.4 Runtime Mechanical Calibration 算法

#### D.4.1 目标与约束

**目标**：在任务运行中，用驱动功率遥测在线修正 P_mech(v)，跟踪地面、载荷、电池电压、温度和磨损引起的变化，而不需要专门的标定行驶。

**约束**：
- 计算开销可忽略：Jetson CPU 上每次更新 < 0.1 ms，频率 ≤ 2 Hz；
- 不改变 QoS 约束和安全约束；
- 在激励不足时不发散。

#### D.4.2 关键问题：激励不足

EnVE 运行时速度基本恒定（等于优化速度 v*），所以 c1·v 和 c3·v³ 在单一速度下无法分别辨识。对策是分两层：

**层 1（默认）：两参数尺度–偏置模型**

P_rt(v, a) = α · P_off(v, a) + β

- P_off 是 §D.3 的离线模型，形状固定；
- α 对应滚动阻力和载荷的乘性变化，β 对应附加负载或驱动器偏置；
- 先验 α = 1、β = 0。

**层 2（可选）：全参数更新**

- 只在最近的有效数据速度跨度足够大时启用，判据为信息矩阵最小特征值 λ_min(Σ φφᵀ) > τ（例如端到端路线上有加减速或多个速度段）；
- 更新离线模型的全部系数 θ，先验为离线拟合值及其协方差。

两层都用同一个带先验的卡尔曼滤波器（随机游走参数模型），等价于带正则的递推最小二乘。没有激励的方向保持先验，不会漂移。

#### D.4.3 算法

```
状态      θ = [α, β]（层 1），先验 θ0 = [1, 0]，P0 = diag(σα², σβ²)
过程噪声  Q = diag(qα, qβ) · Δt      （允许参数缓慢漂移）
观测      每个窗口 w（0.5–1 s）：y = mean(P_drive)，
          φ = [mean(P_off(v_t, a_t)), 1]，R = var(P_drive in w) / n_eff + σ_sensor²

for 每个窗口 w:
    # 1. 有效性门控（不满足则跳过，只做预测步）
    if  sensor_ok  and  |a| ≤ a_gate  and  |ω| ≤ ω_gate  and  no_slip  and  v ≥ v_gate:
        # 2. 预测
        P ← P + Q
        # 3. 新息与鲁棒门控
        e  = y − φᵀθ ;   S = φᵀ P φ + R
        if  e² / S > χ²(1, 0.997):                  # 约 3σ
            outlier_count += 1 ; skip update         # 单次异常不更新
        else:
            K = P φ / S ;  θ ← θ + K e ;  P ← (I − K φᵀ) P
        # 4. 变化检测（CUSUM，作用于标准化新息 z = e / √S）
        g⁺ = max(0, g⁺ + z − k) ;  g⁻ = max(0, g⁻ − z − k)
        if  g⁺ > h  or  g⁻ > h:                      # 地面或载荷突变
            P ← P + P_reset ;  g⁺ = g⁻ = 0 ;  log event calib_reset
    # 5. 输出（每个窗口）
    P̂_mech(v) = α·P_off(v) + β，方差 = φ(v)ᵀ P φ(v)
    写 events.csv: calib_update (θ, diag P, e, z, gated)
```

初始参数（在离线回放上预先确定，之后冻结）：

| 参数 | 初值 | 说明 |
|---|---|---|
| 窗口长度 | 1 s | |
| a_gate | 0.2 m/s² | 加速度门控 |
| ω_gate | 0.2 rad/s | 转向门控 |
| v_gate | 0.1 m/s | 速度门控 |
| σα | 0.2 | α 的先验标准差 |
| σβ | 0.5 W | β 的先验标准差 |
| qα | 1e-5 /s | α 的过程噪声 |
| qβ | 1e-4 W²/s | β 的过程噪声 |
| CUSUM k | 0.5 | |
| CUSUM h | 5 | |
| P_reset | P0 | 突变后的协方差重置量 |

#### D.4.4 开销

- 层 1 每次更新是 2×2 矩阵运算，约 50 次浮点运算；层 2 是 4×4。
- 数据只需一个窗口的累加量（Σp、Σp²、Σφ、n），内存 O(1)。
- 实测开销（CPU 时间、更新频率）写进 events.csv，作为结果报告。

#### D.4.5 开发与验证顺序（先离线后在线）

1. **离线回放（门槛 G4）**：用 §D.1 工况 D 的日志，按时间顺序回放给标定器，例如先硬地面后地毯、先标称后加载。评价：
   - 段功率预测误差，Static（离线模型）对比 Runtime；
   - 条件突变后的收敛时间：误差回到 ±5 % 以内所需的时间和距离；
   - 无突变时的稳定性：参数漂移，误报重置次数；
   - 速度决策后悔：用标定后模型选出的 v，按真实（事后拟合）功率模型算出的能耗与最优能耗之差。
2. **固定参数**：§D.4.3 的参数只在回放的训练运行上调整，在留出运行上评价，之后冻结（与 SQM 的规则一致）。
3. **在线运行**：标定器在机器人上实时运行，先只记录不接入控制（影子模式），确认与离线回放一致后再接入优化器。

#### D.4.6 可选：主动激励

在不违反 QoS 和安全约束的前提下，偶尔把速度在可行范围内扰动 ±0.1 m/s，以激励层 2。扰动的能耗代价要单独计量。默认关闭，只有当层 1 的后悔明显时才评估。

---

### D.5 接入 EnVE 联合优化器

保持 `exps/enve_joint.py` 的结构和约束不变，只把 `p_mech(v)` 换成可调用的运行时模型：

| 部分 | 内容 |
|---|---|
| 决策 | (Δs, f_act, f_idle, v)；Δs ∈ SQM（B4c，冻结）可行集；速度界 = 实测模型适用区间 ∩ 安全范围 |
| 目标 | J = [E_req(f) + P_idle(f_i)(Δs/v − L) + P̂_mech(v)·Δs/v] / Δs |
| 约束 | C1、C2 不变；QoS 不放宽；无可行解则返回 infeasible |
| 重算触发（防振荡） | ① 运行时模型更新后，在当前配置下预测的 J 变化 > 2 %，或候选最优 v 变化 ≥ 0.05 m/s；② 距上次切换 ≥ 5 s（最小驻留）；③ 新配置的预测节能扣除速度切换的斜坡能耗后仍 > 1 % |
| 开销 | 枚举 10 × 49 × 31 ≈ 1.5 万点，预计 Jetson CPU 上 < 10 ms；实测并报告 |

运动模型改变 v* 后，C1 约束可能随之改变可行的 Δs，所以必须重新做联合求解，不能只改速度。

---

### D.6 GPU 频率切换开销与周期性 VLM 推理实测

#### D.6.1 频率切换开销

| 项 | 方法 |
|---|---|
| 切换路径 | devfreq（写 min_freq / max_freq），同时比较 nvpmodel 或 jetson_clocks 路径（如使用） |
| 频率对 | 306 ↔ 918、306 ↔ 816、816 ↔ 918，以及 7 档中相邻和最远的组合 |
| 测量 | 从写请求（`clk_req`）到读回 cur_freq 等于目标（`clk_ok`）的时延；切换前后 ±200 ms 内 VDD_IN 的能量超额；切换后第一次推理与稳态推理的时延和能耗差 |
| 重复 | 每个方向 ≥ 50 次，随机顺序 |
| 产出 | t_switch(f_from → f_to)、E_switch。若 E_switch 与周期推理的空闲节能相当，优化器目标中要计入每周期 2·E_switch，C1 中计入 t_switch |

#### D.6.2 周期性推理

- 真实周期 T = Δs / v ∈ {1.0, 1.5, 2.0, 3.0, 5.0} s。
- 时钟组合：918/918、918/306、816/306。
- 每种组合运行 ≥ 100 个周期，Qwen3-VL-4B 和 Qwen2.5-VL-3B 都做。所有 GPU 任务串行运行。

测量：
- 每周期的推理时延分布（中位数、p95、最大值）；
- 每周期能耗：推理段、空闲段、切换段分开；
- 空闲时长对下一次推理的影响。

已有剖面显示，每轮测量的第一次推理有 0.9–4.1 J 的预热超额。周期推理中长空闲后是否每次都出现这种超额，直接影响 E_req 模型和最优 Δs，这是本项的重点。

门槛 G3：实测 E_req、P_idle、L 与 `results/enve_joint_models.json` 的偏差 ≤ 10 %。超出时用实测数据更新计算模型（新文件，保留旧模型），并报告偏差。

---

### D.7 Static EnVE 与 Runtime-adaptive EnVE 对比

| | Static EnVE | Runtime-adaptive EnVE |
|---|---|---|
| 运动模型 | §D.3 离线模型，固定 | §D.4 在线标定（层 1，层 2 可选） |
| 计算模型 | §D.6 实测更新后的模型 | 相同 |
| SQM / QoS / 安全约束 | 冻结，相同 | 相同 |

**实验条件**：在基准条件下标定 Static 模型，再在失配条件下运行：
- 基准：硬地面，标称载荷；
- 失配 1：地毯；
- 失配 2：+5 kg；
- 失配 3：低 SOC；
- 条件中途切换：前半程硬地面、后半程地毯（只有场地允许时才做）。

**指标**：
- 实测 J_drive、J_compute、J_total（J/m）；
- 运动模型预测误差；
- 选择的 v 与事后最优 v_post* 的差，以及能耗后悔；
- 收敛时间；
- 标定和优化器的开销；
- 重算次数。

**设计**：
- 每个条件 × 策略重复 ≥ 5 次；同一路线，策略交替（ABAB）排序；
- 记录 SOC，并把 SOC 带纳入配对；
- 主指标为同条件配对的 J_total 差，按运行 bootstrap 给出描述性区间。

**预期与诚实报告**：基准条件下两者应无差别（Runtime 不应更差）；只有在失配条件下 Runtime 才可能占优。如果机械能占总能耗的比例小，或者 e(v) 在 v* 附近很平坦，差异可能很小。结果无论大小都如实报告。

---

### D.8 端到端机器人实验与公平 baseline comparison

#### D.8.1 任务

- 真实走廊或室内直线巡检路线，任务长度 6–16 m，与仿真任务尺度一致。
- 放置真实目标：绿色箱子（查询 A）、蓝色椅子（查询 B）。同色异类干扰物有或无（I0 / I1），可见窗有长短两种。
- 地图已知候选区域，Mode B 的 W 和 E 由地图和先验估计（冻结的 Mode B 方法）。
- 每个真实场景先做少量标定运行，用于场景感知标定（冻结方法：B1 只需无目标运行中的虚警计数；B4c 需要独立真值）。标定运行与测试运行严格分开，按布局划分。
- 地面真值：目标位置和每帧可见性由研究者人工标注（或用测距设备标定），不由 VLM 产生。

#### D.8.2 策略

| 策略 | Δs | 时钟 | 速度 | 运动模型 |
|---|---|---|---|---|
| Fixed | Δs_fix（≥ L_plan 的最小候选） | 918/918 | 1 m/s | – |
| DVFS-only | Δs_fix | 优化 | 1 m/s | – |
| Motion-only | Δs_fix | 918/918 | 优化 | 实测离线模型 |
| Interval-only | SQM 可行集 | 918/918 | 1 m/s | – |
| Interval+Speed | SQM 可行集 | 918/918 | 优化 | 实测离线模型 |
| Static EnVE | SQM 可行集 | 优化 | 优化 | 实测离线模型 |
| Runtime EnVE | SQM 可行集 | 优化 | 优化 | 在线标定 |

#### D.8.3 公平性规则（预先固定）

1. **同一输入**：所有策略使用同一 VLM、提示词、图像分辨率、决策规则（R1 / R2 / R3 预先选定一个作为主规则）和同一 SQM 可行集。
2. **同一安全约束**：C2 响应距离、加速度上限、速度上下界相同；不使用 SQM 的基线也必须满足 C1 和 C2。
3. **同一运动模型信息**：需要运动模型的基线都使用同一份实测离线模型，基线不用 DARO。
4. **基线不被削弱**：Fixed 的 Δs 取在时延约束下能取的最小值（对 QoS 最有利）；Fixed 速度 1 m/s 的选择要说明理由，另报一个"Fixed 以 v_mech* 运行"的变体作为敏感性分析。
5. **QoS 同等核算**：
   - 所有策略都报告实际 recall、FAR 和任务成功率；
   - 节能只在两种策略都满足 QoS 的任务上比较，同时报告全部任务的能耗和违规率；
   - infeasible 计为"拒绝运行"，单独报告，不计入节能。
6. **条件平衡**：同一电池 SOC 带、同一预热状态、同一时段；策略顺序按拉丁方或随机区组；环境温度记录在案。
7. **测量一致**：同一传感器链、同一同步方式、同一剔除规则，剔除规则在看结果之前固定。
8. **开销计入**：优化器、标定器、时钟切换的时间和能耗全部计入 EnVE 的 J。

#### D.8.4 指标与统计

- 主指标：J_total（J/m，实测，驱动 + Jetson VDD_IN）。
- 次指标：
  - J_drive、J_compute；
  - 任务时间；
  - recall、FAR、任务成功率、QoS 违规率；
  - infeasible 率、误拒率；
  - 开销。
- 每个策略 × 场景 × 条件重复 ≥ 5 次。
- 按布局做配对比较，按运行 bootstrap 给出描述性区间，不声称统计保证。
- 主假设、主指标、主规则和剔除规则在实验前写入预注册文件 `results/hw_e2e_prereg.md`。

#### D.8.5 门槛与阶段

| 阶段 | 内容 | 进入下一阶段的门槛 |
|---|---|---|
| P0 | 仪器安装、同步、G1 传感器验证 | G1 通过；能量闭合 ≤ 3 % |
| P1 | 机械功耗测量（工况 A–D） | G2：LORO MAPE ≤ 5 % |
| P2 | GPU 切换与周期推理实测 | G3：计算模型偏差 ≤ 10 %，或已用实测更新 |
| P3 | Runtime Calibration：离线回放，然后影子模式 | G4：留出运行上收敛，无发散，无频繁误报重置 |
| P4 | Static 对比 Runtime-adaptive | 结果按实报告（无门槛） |
| P5 | 端到端 7 种策略对比 | 预注册后执行 |

---

### D.9 不变项与已知局限

- **不变**：SQM 结构与系数、标定方法、QoS 阈值（主档 0.9/0.1；敏感性档 0.9/0.2、0.8/0.2）、决策规则、Δs 候选集、Mode B 方法。全部见 `results/freeze_obs13_v1/`。
- **仿真到真实的差距**：SQM 在仿真中建立。真实场景中的感知差异只通过冻结方法中的场景标定吸收（c，以及有真值时的 r 和 gamma）。真实场景下的违规率需要实测，不能沿用仿真数字。
- **Mode B 的 W 高估**（仿真中 +0.45 ~ +0.87 m）在真实场景中可能不同，需要在标定运行中记录 W 的真值与估计值，作为局限报告，但不据此修改模型。
- **机械能占比**：如果实测机械能在总能耗中占比小，Motion 维度和 Runtime 标定的收益上限也小。P1 结束后会先报告这一比例，再决定 P4 和 P5 的规模。
- **电池不建模**，SOC 只作协变量。