# DS `impl_notes`（实现者 Lane）

> Owner: **DS**（anti 只读；跨目录规则以 [docs/02_GOVERNANCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/02_GOVERNANCE.md) 与 [OWNERS.md](file:///D:/00_project/AsyncMCP-RL-v2/OWNERS.md) 为准）  
> Navigation: 全仓文档导航见 [docs/DOC_MAP.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DOC_MAP.md)（旧 `INDEX.md` 与 `DS_ROLE_PROPOSAL.md` 已归档至 `docs/archive/2026-12-14/`；已完成使命的 `PLAN-gate5b-verl.md` 已归档至 `docs/archive/2026-12-15/`）。

---

## 本目录允许存放的文件

| 文件 / 目录 | 用途 |
| :--- | :--- |
| `PLAN-<id>.md` | 实现计划：文件清单、步骤、测试策略、风险与回滚；anti 批准后开工 |
| `CHANGESET-<id>.md` | 完整改动清单（≤2 页、关键 hunk ≤200 行、单测与证据）；anti 审查接口 |
| `CHANGESET_TEMPLATE.md` | 改动清单模板 |
| `runs/<arm>/evidence/**` | 实验 worker 落盘的原始工件与 Drive 镜像（落盘后只读，绝不删，由 `docs/EVIDENCE_MANIFEST.md` 统一索引） |

## 核心规则

1. **单写者边界**：`docs/impl_notes/` 由 DS 维护；`docs/tasks/`、`docs/reviews/`、`docs/audit/`、`docs/experiments/` 与四张总表归 anti。
2. **禁止重复状态**：不在 `impl_notes` 维护平行实验总表或新建 prompt 文档；所有实验状态与数字只引用 `run_id` / `pool_id` / `evidence_id`。
3. **审查交付**：任务完成后 DS 写 `CHANGESET-<id>.md`，由 anti / Reviewer 在 `docs/reviews/REVIEW-<id>.md` 出具裁决，DS 不自宣布完成。
