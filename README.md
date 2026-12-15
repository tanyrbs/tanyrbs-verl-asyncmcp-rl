# AsyncMCP-RL-v2

面向多轮有状态 MCP 工具智能体的异步离策略强化学习项目（`Qwen3-4B-Instruct-2507` + `verl@9cd40aa` + `OpenEnv@be4c714`）。

> 本文件仅为**仓库文档地图**，不维护任何实时实验状态或指标数字。新窗口接手请按下方 **5 份最小读单**进入。

---

## 新窗口 5 份必读

1. [docs/00_THESIS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/00_THESIS.md) — 项目立意、科学问题、算法主线、目标指标、预算与判据
2. [docs/01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) — 锁定 commit、vLLM/LoRA/采样/logprobs/真 `verl` 与评测硬契约
3. [docs/02_GOVERNANCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/02_GOVERNANCE.md) — 三角色、单写者、path+SHA 证据与单一真相文档规则
4. [docs/RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) — 全仓唯一实验总表（一行一 run）
5. 目标实验目录（或全局接力棒 [HANDOFF.md](file:///D:/00_project/AsyncMCP-RL-v2/HANDOFF.md)）

---

## 核心导航

- **跨窗口接力棒（≤1 页）**：[HANDOFF.md](file:///D:/00_project/AsyncMCP-RL-v2/HANDOFF.md)
- **全仓文档地图与旧→新映射**：[docs/DOC_MAP.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DOC_MAP.md)
- **总表与附表**：[RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) | [POOL_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/POOL_REGISTRY.md) | [CLAIM_LEDGER.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/CLAIM_LEDGER.md) | [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md) | [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md)
- **阶段复盘**：[docs/experiments/PHASE0_FINDINGS_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/PHASE0_FINDINGS_2026-12-14.md)
- **Gate 5b 工程收口修复与计划增量审计**：[docs/audit/FIX_AND_PLAN_DELTA_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/FIX_AND_PLAN_DELTA_2026-12-15.md)
- **分实验目录**：
  - [ARM2B_RSC_TIS](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM2B_RSC_TIS/STATUS.md)（旗舰 `RSC+TIS`）
  - [ARM1_DAPO_TIS](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM1_DAPO_TIS/STATUS.md)（基线 `DAPO+TIS`）
  - [ARM2A_SFC_KL](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM2A_SFC_KL/STATUS.md)（对照 `SFC+KL`）
  - [ARM0_SFT](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM0_SFT/STATUS.md)（冷启动 SFT）
  - [BASELINE](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/BASELINE/STATUS.md)（Base 评测与 Gate 1–7）
- **合同 / 现行裁决 / 原始证据与审计报告**：`docs/tasks/` | `docs/audit/` | `docs/DECISIONS.md` + `docs/CLAIM_LEDGER.md`（`docs/reviews/` 为 `DEC-007` 冻结只读历史参考，不再写入）
- **根治理文件**：[OWNERS.md](file:///D:/00_project/AsyncMCP-RL-v2/OWNERS.md) | [AGENTS.md](file:///D:/00_project/AsyncMCP-RL-v2/AGENTS.md)
- **历史归档与只读参考**：`docs/archive/2026-12-14/` | `docs/archive/2026-12-15/` | `docs/plan/` | `docs/reference/`
