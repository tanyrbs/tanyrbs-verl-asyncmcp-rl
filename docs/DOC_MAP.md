# DOC_MAP — 全仓文档导航与归档映射

> Owner: **anti** | Last Updated: 2026-12-15  
> 仅保留现行活跃入口；历史流水统一在 `docs/archive/YYYY-MM-DD/`（只读）。

---

## 1. 新窗口 5 份必读

1. [docs/00_THESIS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/00_THESIS.md) — 项目立意、算法主线、指标、`≤140 GPU-h` 预算与判据
2. [docs/01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) — 锁定 commit、vLLM/LoRA/采样/logprobs/融合算子/真 `verl` 与评测硬契约
3. [docs/02_GOVERNANCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/02_GOVERNANCE.md) — 三角色、单写者、path+SHA 证据与单一真相规则
4. [docs/RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) — 全仓唯一实验总表（一行一 run）
5. 目标实验目录 `docs/experiments/<ARM>/`（配合 [HANDOFF.md](file:///D:/00_project/AsyncMCP-RL-v2/HANDOFF.md)）

## 2. 现行文档总览

### 根目录
- [HANDOFF.md](file:///D:/00_project/AsyncMCP-RL-v2/HANDOFF.md)：≤1 页接力棒
- [README.md](file:///D:/00_project/AsyncMCP-RL-v2/README.md)：纯文档地图
- [OWNERS.md](file:///D:/00_project/AsyncMCP-RL-v2/OWNERS.md) / [AGENTS.md](file:///D:/00_project/AsyncMCP-RL-v2/AGENTS.md)：根治理与运行红线

### 总表（`docs/`，唯一真相源）
- [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) — 实验 run 总表
- [POOL_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/POOL_REGISTRY.md) — 数据池血缘与 SHA
- [CLAIM_LEDGER.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/CLAIM_LEDGER.md) — 结论有效性（`verified/provisional/invalidated`）
- [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md) — 已锁裁决
- [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md) — 本地证据与 SHA 清单

### 审计与任务（`docs/audit/`、`docs/tasks/`、`docs/impl_notes/`）
- **Gate 5b 现行审计**：[gate5b_p0_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate5b_p0_2026-12-15.md)
- **合同**：[TASK-gate5b.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-gate5b.md) | [TASK-matrix.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-matrix.md) | [TASK_TEMPLATE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK_TEMPLATE.md)
- **现行指派状态**：[DISPATCH_LOG.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/DISPATCH_LOG.md)
- **实现者 Lane**：[CHANGESET-gate5b.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/CHANGESET-gate5b.md) | [README.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/README.md)
- **原始证据/历史审计**：`docs/audit/{environment.lock,step1_source_audit.md,DS_review_results.md,gate4..7,gate5b_colab.md,EXP-*,bf16_*}`；`docs/reviews/` 为 `DEC-007` 冻结只读历史参考

### 实验目录（`docs/experiments/`）
- [PHASE0_FINDINGS_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/PHASE0_FINDINGS_2026-12-14.md)
- `ARM2B_RSC_TIS/`、`ARM1_DAPO_TIS/`、`ARM2A_SFC_KL/`、`ARM0_SFT/`、`BASELINE/`（各含 `RUN_CARD.md` / `EVIDENCE.md` / `STATUS.md`）

## 3. 现行归档映射（2026-12-15）

| 旧活跃文档 | 归档位置 | 现行替代 |
| :--- | :--- | :--- |
| `docs/audit/FIX_AND_PLAN_DELTA_2026-12-15.md` | `docs/archive/2026-12-15/FIX_AND_PLAN_DELTA_2026-12-15.md` | [gate5b_p0_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate5b_p0_2026-12-15.md) |
| `docs/impl_notes/CHANGESET-gate5b.md`（历史全量） | `docs/archive/2026-12-15/CHANGESET-gate5b_history_2026-12-15.md` | [CHANGESET-gate5b.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/CHANGESET-gate5b.md) |
| `docs/tasks/DISPATCH_LOG.md`（历史流水） | `docs/archive/2026-12-15/DISPATCH_LOG_history_2026-12-15.md` | [DISPATCH_LOG.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/DISPATCH_LOG.md) |
| `docs/experiments/BASELINE/STATUS.md`（过程流水） | `docs/archive/2026-12-15/BASELINE_STATUS_history_2026-12-15.md` | [BASELINE/STATUS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/BASELINE/STATUS.md) |
| `docs/impl_notes/PLAN-gate5b-verl.md` | `docs/archive/2026-12-15/PLAN-gate5b-verl.md` | 现行代码/测试 + [CHANGESET-gate5b.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/CHANGESET-gate5b.md) |
| 其余 2026-12-14 旧文档 | `docs/archive/2026-12-14/` | 见 `docs/archive/2026-12-14/` 原映射 |

## 4. 只读保护

`docs/plan/`、`docs/reference/`、`data/frozen/`、`archive/reference/`、`docs/archive/**`、`docs/reviews/**`。
