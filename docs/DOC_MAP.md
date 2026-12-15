# DOC_MAP — 全仓文档导航与旧→新路径映射

> Owner: **anti**  
> Last Updated: 2026-12-15  
> Replaces: `docs/impl_notes/INDEX.md`（已归档至 [docs/archive/2026-12-14/INDEX.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/archive/2026-12-14/INDEX.md)）

---

## 1. 新窗口 5 份必读（快速接手）

1. [docs/00_THESIS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/00_THESIS.md) — 项目立意、算法主线、目标指标、`≤140 GPU-h` 预算、成败判据
2. [docs/01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) — 锁定 commit、vLLM/LoRA/采样/logprobs/融合算子/真 `verl` 与评测硬契约
3. [docs/02_GOVERNANCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/02_GOVERNANCE.md) — 三角色、单写者、path+SHA 证据与单一真相文档规则
4. [docs/RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) — 全仓实验总表（一行一 run）
5. 目标实验目录 `docs/experiments/<ARM>/`（配合接力棒 [HANDOFF.md](file:///D:/00_project/AsyncMCP-RL-v2/HANDOFF.md) 与 [PHASE0_FINDINGS_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/PHASE0_FINDINGS_2026-12-14.md)）

---

## 2. 现行活跃文档总览

### 根目录
- [HANDOFF.md](file:///D:/00_project/AsyncMCP-RL-v2/HANDOFF.md)（anti）：≤1 页跨窗口接力棒
- [README.md](file:///D:/00_project/AsyncMCP-RL-v2/README.md)（anti）：纯文档入口地图
- [OWNERS.md](file:///D:/00_project/AsyncMCP-RL-v2/OWNERS.md) / [AGENTS.md](file:///D:/00_project/AsyncMCP-RL-v2/AGENTS.md)（用户/授权 anti 同步）：根治理与运行红线

### 总表与附表（`docs/`，唯一真相源）
- [docs/RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) — 实验 run 总表（21 列）
- [docs/POOL_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/POOL_REGISTRY.md) — 数据池血缘与 SHA 表
- [docs/CLAIM_LEDGER.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/CLAIM_LEDGER.md) — 结论有效性账本（`verified / provisional / invalidated`）
- [docs/DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md) — 已决/待决重大架构与合同裁决
- [docs/EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md) — 本地与 Drive 镜像 SHA 清单

### 分实验目录与阶段分析（`docs/experiments/`）
- [docs/experiments/PHASE0_FINDINGS_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/PHASE0_FINDINGS_2026-12-14.md) — 2026-12-14 Phase 0 完整汇总与 8 项核心分析
- `docs/experiments/ARM2B_RSC_TIS/` — [RUN_CARD.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM2B_RSC_TIS/RUN_CARD.md) | [EVIDENCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM2B_RSC_TIS/EVIDENCE.md) | [STATUS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM2B_RSC_TIS/STATUS.md)
- `docs/experiments/ARM1_DAPO_TIS/` — [RUN_CARD.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM1_DAPO_TIS/RUN_CARD.md) | [EVIDENCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM1_DAPO_TIS/EVIDENCE.md) | [STATUS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM1_DAPO_TIS/STATUS.md)
- `docs/experiments/ARM2A_SFC_KL/` — [RUN_CARD.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM2A_SFC_KL/RUN_CARD.md) | [EVIDENCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM2A_SFC_KL/EVIDENCE.md) | [STATUS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM2A_SFC_KL/STATUS.md)
- `docs/experiments/ARM0_SFT/` — [RUN_CARD.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM0_SFT/RUN_CARD.md) | [EVIDENCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM0_SFT/EVIDENCE.md) | [STATUS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM0_SFT/STATUS.md)
- `docs/experiments/BASELINE/` — [RUN_CARD.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/BASELINE/RUN_CARD.md) | [EVIDENCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/BASELINE/EVIDENCE.md) | [STATUS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/BASELINE/STATUS.md)

### 任务合同、审查裁决、原始证据与实现者 Lane
- **合同与子代理指派总账（`docs/tasks/`，anti）**：[TASK-gate5b.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-gate5b.md)、[TASK-matrix.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-matrix.md)、[TASK_TEMPLATE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK_TEMPLATE.md)、[DISPATCH_LOG.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/DISPATCH_LOG.md)（全仓所有子代理/Worker 对话与命令指派总账，每次交互实时更新，唯一真相源）
- **历史审查归档（`docs/reviews/`，2026-12-14 起冻结只读历史参考；现行裁决见 `DECISIONS.md`/`CLAIM_LEDGER.md` 与 `docs/audit/` 报告，`DEC-007`/`DEC-008`）**：[REVIEW-strict-audit-2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/reviews/REVIEW-strict-audit-2026-12-14.md)、[REVIEW-doc-consistency-2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/reviews/REVIEW-doc-consistency-2026-12-14.md)、[REVIEW-algo-decision.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/reviews/REVIEW-algo-decision.md)、[DS_gate_review.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/reviews/DS_gate_review.md)、[DS审查意见.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/reviews/DS审查意见.md)
- **原始证据与现行审计（`docs/audit/`，anti）**：`environment.lock`、`step1_source_audit.md`、`DS_review_results.md`、`gate4..7`、`gate5b_colab.md`（纯组件 smoke 实测）、`EXP-2026-12-14-async-drift-sweep.md` + JSON、`bf16_merge_ulp_2026-12-14.json`；**Gate 5b 工程收口完整修复 + 计划增量 + 本地 SHA 证据总账**：[FIX_AND_PLAN_DELTA_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/FIX_AND_PLAN_DELTA_2026-12-15.md)（现行审计报告；原始证据仍不可删改）
- **实现者 Lane（`docs/impl_notes/`，DS）**：[README.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/README.md)、[CHANGESET_TEMPLATE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/CHANGESET_TEMPLATE.md)、以及原位保留的 `runs/{arm1,arm2b}/evidence/**`（原始工件，绝不删）
- **只读保护**：`docs/plan/`、`docs/reference/`、`data/frozen/`、`archive/reference/`、`docs/reviews/`（`DEC-007` 冻结只读历史参考）

---

## 3. 旧文档 → 新位置完整映射表（2026-12-14 重构）

| 旧路径 | 去向 | 现行替代文档 |
| :--- | :--- | :--- |
| `README.md`（旧正文） | 快照归档 → `docs/archive/2026-12-14/README_2026-12-14_snapshot.md` | `README.md`（纯地图）+ `docs/DOC_MAP.md` |
| `HANDOFF.md`（旧 §0–§4 快照） | 快照归档 → `docs/archive/2026-12-14/HANDOFF_2026-12-14_snapshot.md` | `HANDOFF.md`（≤1 页）+ `docs/experiments/PHASE0_FINDINGS_2026-12-14.md` |
| `MIGRATION_MANIFEST.md` | 归档 → `docs/archive/2026-12-14/MIGRATION_MANIFEST.md` | `docs/EVIDENCE_MANIFEST.md` |
| `docs/audit/WRAPUP_2026-12-14.md` | 归档 → `docs/archive/2026-12-14/WRAPUP_2026-12-14.md` | `docs/00_THESIS.md` + `docs/01_CONTRACT.md` |
| `docs/audit/TAKEOVER_STATUS_2026-12-14.md` | 归档 → `docs/archive/2026-12-14/TAKEOVER_STATUS_2026-12-14.md` | `docs/RUN_REGISTRY.md` + `docs/experiments/PHASE0_FINDINGS_2026-12-14.md` |
| `docs/audit/gate5b_colab.md`（§1–§4 历史段） | 快照归档 → `docs/archive/2026-12-14/gate5b_colab_history_2026-12-14.md` | `docs/audit/gate5b_colab.md`（纯组件 smoke）+ `docs/experiments/PHASE0_FINDINGS_2026-12-14.md` |
| `docs/reviews/REVIEW-flagship-direction-2026-12-14.md` | 归档 → `docs/archive/2026-12-14/REVIEW-flagship-direction-2026-12-14.md` | `docs/reviews/REVIEW-strict-audit-2026-12-14.md` + `docs/DECISIONS.md` |
| `docs/tasks/TASK-doc-sync-2026-12-14.md` | 归档 → `docs/archive/2026-12-14/TASK-doc-sync-2026-12-14.md` | 本次文档重构 + `docs/tasks/TASK-gate5b.md` |
| `docs/impl_notes/INDEX.md` | 归档 → `docs/archive/2026-12-14/INDEX.md` | `docs/DOC_MAP.md` |
| `docs/impl_notes/DS_ROLE_PROPOSAL.md` | 归档 → `docs/archive/2026-12-14/DS_ROLE_PROPOSAL.md` | `docs/02_GOVERNANCE.md` + `OWNERS.md` |
| `docs/impl_notes/DS_ALGO_DECISION.md` | 归档 → `docs/archive/2026-12-14/DS_ALGO_DECISION.md` | `docs/00_THESIS.md` + `docs/reviews/REVIEW-algo-decision.md` |
| `docs/impl_notes/PLAN-gate5b.md` | 归档 → `docs/archive/2026-12-14/PLAN-gate5b.md` | 待 DS 按 `TASK-gate5b.md`（真 `verl v1`）重写新 PLAN |
| `docs/impl_notes/PLAN-gate5b-verl.md` | 归档 → `docs/archive/2026-12-15/PLAN-gate5b-verl.md` | 已实现并由 `docs/impl_notes/CHANGESET-gate5b.md` §16–§17 与现行代码/测试取代 |
| `docs/impl_notes/CORRECTION-2026-12-14.md` | 归档 → `docs/archive/2026-12-14/CORRECTION-2026-12-14.md` | `docs/reviews/REVIEW-strict-audit-2026-12-14.md` + `docs/CLAIM_LEDGER.md` |
| `docs/impl_notes/TAKEOVER-2026-12-14.md` | 归档 → `docs/archive/2026-12-14/TAKEOVER-2026-12-14.md` | `HANDOFF.md` + `docs/DECISIONS.md` |
| `docs/impl_notes/COLAB_HARNESS_PULL.md` | 归档 → `docs/archive/2026-12-14/COLAB_HARNESS_PULL.md` | `docs/EVIDENCE_MANIFEST.md` |
| `docs/impl_notes/COLAB_DS_ARM1_REPORT.md` | 归档 → `docs/archive/2026-12-14/COLAB_DS_ARM1_REPORT.md` | `docs/experiments/ARM1_DAPO_TIS/` |
| `docs/impl_notes/COLAB_DS_ARM2B_REPORT.md` | 归档 → `docs/archive/2026-12-14/COLAB_DS_ARM2B_REPORT.md` | `docs/experiments/ARM2B_RSC_TIS/` + `PHASE0_FINDINGS_2026-12-14.md` |
| `docs/impl_notes/runs/arm1/{ARM1_RUN_CARD,ARM1_EVIDENCE,ARM1_FINAL_STATUS,ARM1_DOC_PATCH,ARM1_CONTROLLER_REQUESTS}.md` | 归档 → `docs/archive/2026-12-14/` | `docs/experiments/ARM1_DAPO_TIS/{RUN_CARD,EVIDENCE,STATUS}.md` |
| `docs/impl_notes/runs/arm2b/{ARM2B_RUN_CARD,ARM2B_EVIDENCE,ARM2B_DOC_PATCH,DRIVE_DOWNLOAD,EXPERIMENT_MASTER_TABLE_PROPOSAL,SUPERSEDED}.md` | 归档 → `docs/archive/2026-12-14/`（`SUPERSEDED.md` 存为 `ARM2B_SUPERSEDED.md`） | `docs/experiments/ARM2B_RSC_TIS/` + 四张总表 + `docs/EVIDENCE_MANIFEST.md` |
| `docs/impl_notes/runs/arm1/ARM1_CONTROLLER_PROMPT.md` | **硬删除**（prompt 噪声；有效需求已在归档 `ARM1_CONTROLLER_REQUESTS.md`） | 禁止新建 prompt 文档 |
| `docs/impl_notes/runs/arm2b/evidence/drive_download_stdout.log` | **硬删除**（stdout 噪声；保留结构化 `drive_download_log.json`） | `docs/EVIDENCE_MANIFEST.md` |
| `drive_mirror/.../harness/__pycache__/*.pyc`（7 个） | **硬删除**并重生成 `drive_mirror/MANIFEST.sha256`（159 条） | `docs/EVIDENCE_MANIFEST.md` |
