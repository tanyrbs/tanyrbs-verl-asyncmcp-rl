# 核心目标与约束

> 更新日期：2026-12-24（架构与实现见 [DESIGN_v2.md](DESIGN_v2.md)，当前进度见 [HANDOFF.md](HANDOFF.md)，决策见 [DECISIONS.md](DECISIONS.md)）。

## 目标
多轮有状态 MCP 工具智能体 RL：以 `Qwen3-1.7B`（快速验证）与 `Qwen3-4B-Instruct-2507`（主实验）+ 内置 `verl@9cd40aa`（v1 + Ray + TransferQueue）+ `OpenEnv@be4c7143`（AWM-1K）为基础，聚焦两条核心技术主线：**面向有状态 MCP 的因果写历史轮级信用分配（TACA v3 + 手术刀 M5）**与**面向多轮异步高 staleness 的支持集对齐策略优化（`@register_policy_loss`：`async_rsc_{tis,gspo,cispo}`，含 LOO 零漂移 Score Centering 与活跃裁剪守卫）**。

## 实验诚实原则
- **数据边界**：`data/frozen/` 只读；训练池与评测集零重叠；禁止泄露答案或在 Track B 注入拒答模板。
- **对比公平**：横向对比臂共用同一权重起点、数据池、评测脚本与种子策略，基线臂显式归零旧开关；所有生效超参经 config/CLI 覆盖并记录于 `runs/<run_id>/manifest.json`。
- **诚实证据**：所有对外数字须可复算；**禁止用 CPU mock/静态检查冒充 GPU 或真实 OpenEnv 结果**；未实测项标注 `[待实测]`。
- **反膨胀**：不新增静态门禁、Stage A/B 框架、永久 `tests/` 留档、env 超参链或合成假工具数据。

## 当前参考配置（支持 CLI 自由覆盖）
- **起点与 LoRA**：4B 统一起点 `S* = runs/arm0_sft_s2/model/merged`（All-Linear LoRA `r=32/alpha=32, merge=true`）；1.7B 从 `Qwen/Qwen3-1.7B` 起步。
- **长程三分离预算（`DEC-018`）**：`max_turns=20`（上限）、单轮 `512`、`max_prompt_length=8192`、共享轨迹容器 `16384`（`assistant + tool obs`）、总窗口 `24576`、`max_tool_response_length=1200` 字符、`loss_scale_factor=512`；下游 `BFCL v4`（`>=32K`）与 $\tau^2$-bench 沿用官方预算。
- **确定性双轨奖励**：Track A 官方 verifier `+1/-1`；Track B 合规拒答 `+0.5` 否则 `-1.0`；infra/verifier 错误路由 `failure_keys`，零正向过程奖励。
- **5 臂主表口径（均零 override 开箱即用）**：`arm_grpo`（Vanilla GRPO：`vanilla` 对称 `[0.2, 0.2]`, `grpo_std`, `seq-mean-token-mean`, 无 KL）→ `arm_dapo`（Vanilla DAPO：`[0.2, 0.28]`, `group_centered`, `L_norm=512`）→ `arm_gspo`（Native Seq-GSPO：`[0.2, 0.28]`, `group_centered`）→ `arm2c_opt_only`（Turn-GSPO + LOO SC + `beta=0.003`, `group_centered`）→ `arm2c_rsc_gspo`（+ TACA v3 `2.5/0.70` + 手术刀 M5 `0.08/0.20`, `beta=0.003`）。

## 评测口径
- **AWM-Unseen-250**：task-weighted `Avg@4 = sum(r_task)/sum(rows)`（eval 二值 `0/1`），80-env paired cluster ratio bootstrap（`B=10,000`）；报告 `pass^4`、训练前锁定切片 `S*-Valid (n=832/828)` / `S*-Proto (n=166)`、`protocol_error_rate`、均轮/均输出 token 与 `S*` 分群转化。
- **BFCL v4 Path B**：20 类离线 raw accuracy（不冒充官方 weighted Overall），重点关注 `multi_turn` 与 `parallel` / `parallel_multiple`。
- **$\tau^2$-bench**：finalist 完成后测下游 OOD 泛化。
