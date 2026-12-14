# Directory Ownership & Three-Role Protocol (`OWNERS.md`)

> 状态：**正式生效**（对齐 [docs/02_GOVERNANCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/02_GOVERNANCE.md)）  
> 更新日期：2026-12-14（文档架构重构同步）  
> 适用范围：`D:\00_project\AsyncMCP-RL-v2` 全仓库  
> **最高铁律**：**一个目录同一时间只有一个 writer**；读可以并行，写必须串行；跨 lane 发现问题先写建议，严禁直接覆盖对方目录文件。

---

## 1. 三角色职责矩阵

| 角色 | 担当 | 核心职责 | 明确不做 |
| :--- | :--- | :--- | :--- |
| **Architect / Orchestrator / GPU Owner** | **anti**（总控） | 维护顶层 3 份文档、四张总表、`EVIDENCE_MANIFEST`、`DOC_MAP`、`docs/experiments/`、`docs/tasks/`、`docs/audit/`、`docs/reviews/`、`docs/archive/`；负责 GPU 运行与技术裁决 | 不写生产代码；不扫全仓 `src/`；不读旧聊天/`1_DeepResearch`/整份 plan；不替 DS 修代码 |
| **Builder / Implementer** | **DS** | 写 `docs/impl_notes/{PLAN,CHANGESET}-*.md`；实现 `src/`、`patches/`、`scripts/`、`configs/`；维护并运行 `tests/ds_audit/`；worker 原始工件落 `docs/impl_notes/runs/<arm>/evidence/` | 不碰 GPU/`docs/audit/`；不改总表与 `docs/experiments/`；不写 `docs/reviews/` 最终裁决；不自宣布完成 |
| **Reviewer** | **fresh 只读 subagent** 或 **用户** | 干净上下文只读 `TASK + CHANGESET + 关键 hunk/证据`，独立抽查高风险点，写 `docs/reviews/SUBREVIEW-*.md` 判“过/不过” | 不继承 Builder 会话；不改代码；不扫全代码库 |
| **Product Owner** | **用户** | 批准 `DECISIONS.md` 重大裁决、租卡预算、砍项与简历口径 | 不当传话筒；不逐行审代码 |

---

## 2. 目录归属表（唯一 Writer）

| 路径 | 唯一 Writer | 规则 |
| :--- | :---: | :--- |
| `docs/{00_THESIS,01_CONTRACT,02_GOVERNANCE,DOC_MAP}.md` | **anti**（重大变更需用户批准） | 顶层权威 3 份 + 全仓文档地图 |
| `docs/{RUN_REGISTRY,POOL_REGISTRY,CLAIM_LEDGER,DECISIONS,EVIDENCE_MANIFEST}.md` | **anti** | 全仓唯一事实总表与附表；DS 只读 |
| `docs/experiments/**` | **anti** | 分实验 `RUN_CARD/EVIDENCE/STATUS` 与阶段 findings；DS 只读 |
| `docs/tasks/` | **anti** | 任务合同（`TASK-*.md`、`TASK_TEMPLATE.md`），不写实时数字；DS 只读 |
| `docs/audit/` | **anti** | 原始不可变证据、`environment.lock`、源码行号审计；DS 只读 |
| `docs/reviews/` | **anti** / **Reviewer** | `REVIEW-*.md`、`SUBREVIEW-*.md` 裁决（历史审查原样留存）；DS 只读 |
| `docs/archive/**` | **anti**（归档后只读） | 历史冷存文档，均带 `[ARCHIVED YYYY-MM-DD]` 横幅，不可引用为现行状态 |
| `src/`、`patches/`、`scripts/`、`configs/`、`tests/ds_audit/` | **DS** | 生产代码、补丁、脚本、配置与单测；anti 只读 |
| `docs/impl_notes/{README,CHANGESET_TEMPLATE,PLAN-*,CHANGESET-*}.md` | **DS** | 实现计划与改动清单；anti 只读 |
| `docs/impl_notes/runs/*/evidence/**` | **DS / 实验 worker**（落盘后只读） | 原始 run 证据与 Drive 镜像，绝不删除，由 `docs/EVIDENCE_MANIFEST.md` 统一校验 |
| `HANDOFF.md`、`README.md`、`OWNERS.md`、`AGENTS.md` | **用户**（授权 anti 同步） | 根控制与入口文件（`HANDOFF` ≤1 页、`README` 纯地图） |
| `docs/plan/`、`docs/reference/`、`data/frozen/`、`archive/reference/` | **只读保护** | 历史权威方案、DeepResearch 快照、冻结数据与迁移参考，禁止写入 |
