# Obs. 1.3 / SQM freeze v1（2026-12-07）

研究者决定（2026-12-07）：
- 接受资产复核结果，关闭"资产复核未完成"问题；
- 不再扩大 Obs. 1.3 感知实验，不重新运行已有 VLM 推理；
- 冻结数据集、Semantic QoS Model、标定方法、QoS 阈值及独立验证结果；
- 下一阶段为真实硬件实验，语义感知模型和 QoS 约束保持不变。

## 冻结内容

| 项目 | 文件 | 说明 |
|---|---|---|
| 数据集 | `data/obs13seq/**` | 渲染序列、轨迹、对象、事件设计、暴露、全部原始 VLM 预测（pilot、screen、main、office、room、office2、room2） |
| 推理记录 | `data/phase5b/raw_obs13seq_*`、`data/phase5b/**/logs_obs13seq*`、`status_obs13seq*.log` | Jetson 原始输出与日志 |
| M3 | `results/obs13seq_M3_frozen.json` | md5 `48c082f0fb43e14ef8d8907120783fb5` |
| SQM（含标定方法、QoS 阈值、决策规则、Δs 候选集、Mode B 参数） | `results/obs13seq_SQM_frozen.json` | md5 `7050dcca70b106690629ed022252a18b` |
| Mode B 模块 | `exps/obs13_modeb.py` | md5 `e8786685e68082069447d8da0b84c851` |
| 独立验证结果 | `results/obs13seq_heldout_*`、`results/obs13seq_calib_*`、`results/obs13seq_sqm_validation_*`、`results/obs13seq_segments_*` | 包含全部迁移失败结果 |
| 联合优化（仿真 / 模型层） | `results/enve_joint_*` | 运动部分仍是 DARO 外部模型，下一阶段替换 |
| 资产复核 | `data/obs13seq/human_check_screen.csv`（研究者复核）、`human_check_screen.orig.csv`（复核前空白表）、`results/obs13seq_screen_human_summary.csv` | 36/36 类别和颜色一致，全部判为明确 |
| AI 辅助帧复核 | `data/obs13seq/human_review_seqmain/` | 与研究者复核分开记录 |
| 代码 | `exps/obs13_*.py`、`exps/obs11_grefcoco.py`、`exps/enve_joint.py`、`methods/loco.py`、`human_review.py` | 冻结时的版本 |

- 完整文件清单：`files.txt`，共 29,793 个文件。
- 校验：`manifest.md5`。

## 校验

```
cd <repo root>
md5sum -c --quiet results/freeze_obs13_v1/manifest.md5 && echo FREEZE OK
```

## 规则

- 冻结文件不修改。如需新的分析，写到新文件，不覆盖冻结结果。
- 真实机器人实验只替换**运动功耗模型**，并实测计算参数（GPU 切换开销、周期推理时延和能耗）。SQM 结构、标定方法、QoS 阈值和决策规则不变。
- 在新的真实场景中使用 SQM 时，按冻结的标定方法（B1：c；有独立真值时用 B4c：c + r + gamma）用该场景的历史数据标定。这属于冻结方法的正常使用，不是修改模型。
- 冻结时代码未提交到 git（研究者未要求提交）。可复现性以本清单为准。
