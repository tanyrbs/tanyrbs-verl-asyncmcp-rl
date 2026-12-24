# Archive Index (`docs/archive/`)

> 归档日期：2026-12-23（Phase 3 Round 5 文档重构与 Round 7 架构正规化归档）。
> 原则：**完整保留历史原文**，不删除、不截断、不改写既有实验与审计结论。仓库根保留精简、当前、无矛盾的单一真源主文档。另见仓库既有参考归档 [`archive/reference/`](../../archive/reference/)。

| 归档文件 | 原路径 | 方式 | 来源 Commit | 摘要 | 当前替代文档 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [DESIGN_v1.md](DESIGN_v1.md) | `DESIGN_v1.md` | `git mv` | `13bb8b5` | v1 冻结设计快照（早期单卡/方案设计） | [DESIGN_v2.md](../../DESIGN_v2.md) |
| [SFT_RL_DESIGN_v1.md](SFT_RL_DESIGN_v1.md) | `SFT_RL_DESIGN_v1.md` | `git mv` | `13bb8b5` | 早期 SFT/RL 设计快照 | [DESIGN_v2.md](../../DESIGN_v2.md) |
| [EXP_1P7B_REPORT.md](EXP_1P7B_REPORT.md) | `EXP_1P7B_REPORT.md` | `git mv` | `13bb8b5` | Colab 1×L4 / A100-40GB 1.7B 全部机制实验与 AWM sanity 报告（Base `11.20%` vs ArmA `11.10%`） | [HANDOFF.md](../../HANDOFF.md) |
| [EXP_4B_REPORT.md](EXP_4B_REPORT.md) | `EXP_4B_REPORT.md` | `git mv` | `13bb8b5` | Colab A100-40GB 4B `S*` Arm A/B 80-step 与配对 AWM-Unseen 报告（preliminary） | [HANDOFF.md](../../HANDOFF.md) |
| [HANDOFF_4B.md](HANDOFF_4B.md) | `HANDOFF_4B.md` | `git mv` | `13bb8b5` | A100-40GB 4B 阶段历史交接日志 | [HANDOFF.md](../../HANDOFF.md) |
| [HANDOFF_A100_1P7B.md](HANDOFF_A100_1P7B.md) | `HANDOFF_A100_1P7B.md` | `git mv` | `13bb8b5` | A100-40GB 1.7B 阶段历史交接日志 | [HANDOFF.md](../../HANDOFF.md) |
| [PLAN_4X4090_MATRIX_AND_BUDGET.md](PLAN_4X4090_MATRIX_AND_BUDGET.md) | `PLAN_4X4090_MATRIX_AND_BUDGET.md` | `git mv` | `13bb8b5` | 旧版 4×4090 矩阵、B1–B5 放行审查与预算方案（已被 Round 4/5 `arm1_dapo` 无混杂修正及 `autodl_4x32g` 规划取代） | 外部研究区 `phase3_research/round5_4x4090_gpu_plan.md` 与 [HANDOFF.md](../../HANDOFF.md) |
| [HANDOFF_full_20261221.md](HANDOFF_full_20261221.md) | `HANDOFF.md` | 原样快照复制 | `13bb8b5` | 精简前完整 96.8KB `HANDOFF.md` 原文（含 L4 / A100 / Screening / S1 / S2 / Round 2–4 全过程记录） | [HANDOFF.md](../../HANDOFF.md) |
| [DECISIONS_full_20261221.md](DECISIONS_full_20261221.md) | `DECISIONS.md` | 原样快照复制 | `13bb8b5` | 精简前完整 46.5KB `DECISIONS.md` 原文（`DEC-001`–`DEC-038` 全文） | [DECISIONS.md](../../DECISIONS.md) |
| [TUNING_AND_PITFALLS_full_20261221.md](TUNING_AND_PITFALLS_full_20261221.md) | `TUNING_AND_PITFALLS.md` | 原样快照复制 | `13bb8b5` | 精简前完整 65.1KB `TUNING_AND_PITFALLS.md` 原文（含原重复 `## 八、` 与 Round 2“未提交边界”历史原文） | [TUNING_AND_PITFALLS.md](../../TUNING_AND_PITFALLS.md) |
| [DESIGN_v2_pre_r5_20261221.md](DESIGN_v2_pre_r5_20261221.md) | `DESIGN_v2.md` | 原样快照复制 | `13bb8b5` | 精简修正前完整 44.1KB `DESIGN_v2.md` 原文（含旧 5 文件/`git_dirty=true` 描述） | [DESIGN_v2.md](../../DESIGN_v2.md) |
| [DESIGN_v2_pre_r7_20261223.md](DESIGN_v2_pre_r7_20261223.md) | `DESIGN_v2.md` | 原样快照复制 | Round 6 (`DEC-040`) | 6 文件钩子时代 `DESIGN_v2.md` 快照（事后挂载 `mount_support_guarded_kl`、`arm_no_rsc` 无 `actor_metrics.jsonl` 时期） | [DESIGN_v2.md](../../DESIGN_v2.md) |

## 历史参考目录（既有，保持不动）
- [`archive/reference/DS_明日执行与分工建议.md`](../../archive/reference/DS_明日执行与分工建议.md)
- [`archive/reference/reward_v2_and_tests.py`](../../archive/reference/reward_v2_and_tests.py)
