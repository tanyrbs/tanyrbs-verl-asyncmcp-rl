> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`README.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# AsyncMCP-RL-v2

> **2026-12-14 19:05/19:15 主控更新**：Phase 0 旗舰方向纠偏生效；当前 binding 顺序见 `docs/reviews/REVIEW-strict-audit-2026-12-14.md`（19:15）→ `REVIEW-doc-consistency-2026-12-14.md`（19:20）→ `REVIEW-flagship-direction-2026-12-14.md`（19:05 方向记录）。当前 **未连 MCP、未重启两路 Colab；AutoDL 80 步仍 No-Go**。以下为历史项目说明。

基于异步离策略分数中心化（`SFC+KL (β_t)` / `RSC (β_t)`）与防坍缩确定性奖励的多轮有状态 MCP 工具智能体后训练项目（`Qwen3-4B-Instruct-2507` + `verl@9cd40aa` + `OpenEnv@be4c714` AWM-1K，面向单机 `4×RTX 4090` 与 `≤ 140 GPU-h` 硬预算）。

## 权威文档入口
- **根目录规则与职责边界**：[OWNERS.md](./OWNERS.md) | [AGENTS.md](./AGENTS.md)
- **当前断点与下一步指令**：[HANDOFF.md](./HANDOFF.md)
- **迁移校验清单**：[MIGRATION_MANIFEST.md](./MIGRATION_MANIFEST.md)
- **终版执行方案**：[docs/plan/AsyncMCP-RL_Final_Plan.md](./docs/plan/AsyncMCP-RL_Final_Plan.md)
- **7/7 门禁实测台账与锁文件**：[docs/audit/DS_review_results.md](./docs/audit/DS_review_results.md) | [docs/audit/environment.lock](./docs/audit/environment.lock)
- **独立审查与 GO 条件**：[docs/reviews/DS_gate_review.md](./docs/reviews/DS_gate_review.md) | [docs/reviews/DS审查意见.md](./docs/reviews/DS审查意见.md)

## 当前状态（2026-12-14）
- **基线已锁定**：`verl@9cd40aa`、`OpenEnv@be4c714`、`vllm==0.35.0`、`model.lora.merge=true`、`topk_log_probs=64`、`logprobs_mode=processed_logprobs`。
- **前置门禁 7/7 通过**（含全量 1,000 环境洗库实测：`18.5%` 损坏库、`17.0%` 初始态假阳性，`AWM-Unseen` 80 环境/250 题永久冻结）。
- **19:05 方向纠偏（binding）**：`docs/reviews/REVIEW-flagship-direction-2026-12-14.md`；当前旗舰 `arm2b_rsc_gvpo_v2_cont`（`colab-mcp-3`，Steps 13–21）出现 `k3_adj=0` / `max|W-W0|≈1.6e-5..2.4e-5`，与 bf16 merge 冻结一致；Arm 1 r2 实际 `pool len=35`，不是 320。**先做 C1 movement probe → C2 3-step LR gate → C3 lag → C4 parity → C5 证据冻结**；C1 未过前不写 head-to-head，不租 AutoDL。
- **下一步**：按 binding C1–C6 执行；同时落 `patches/` + `src/` + `configs/` + `tests/ds_audit/`（含 `scripts/merge_movement_probe.py`、`scripts/bf16_merge_ulp_probe.py`）；真 `verl v1+Ray/TQ` 1-step 与 10 步门禁仍待补。
