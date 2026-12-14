> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/DS_ROLE_PROPOSAL.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# DS 角色与 Review 协议（最终确认版）

> 状态：**用户已确认三角色方案**；待 anti 将本文件落到 `OWNERS.md` / `AGENTS.md` 后生效。  
> 适用范围：`D:\00_project\AsyncMCP-RL-v2`  
> 核心变化：**anti 指挥/架构 + GPU owner + 决策；DS 执行/builder，承担更多实现与验证；reviewer 独立；anti 审查默认不做全代码库审查，只读 DS 的完整改动清单 + diff/测试证据。**

---

## 0. 一句话

**anti 做“技术负责人 + GPU 老板 + 裁判”，DS 做“实现者 + 变更清单作者 + 本地验证者”，另设一个 fresh reviewer 做独立抽查；anti 不扫全代码库，只看 `TASK + CHANGESET + diff/证据`。**

---

## 1. 最终三角色

| 角色 | 谁 | 主要职责 | 明确不做 |
|---|---|---|---|
| **Architect / Orchestrator** | **anti（Gemini 4 Neon xhigh）** | 写任务契约 `docs/tasks/TASK-*.md`；定验收标准、优先级、预算；拥有 4×4090/GPU 运行；最终技术裁决；写 `docs/reviews/REVIEW-*.md` | 不写生产代码；不做全代码库审查；不读旧聊天/`1.md`/整份 plan；不替 DS 修代码 |
| **Builder / Implementer** | **DS（DeepSeek V4.1 Flash）** | 起草 `docs/impl_notes/PLAN-*.md`；实现 `src/`、`patches/`、`scripts/`、`configs/`；写 `tests/ds_audit/`；跑本地单测/静态检查/复现；写 `docs/impl_notes/CHANGESET-*.md`；维护 `docs/impl_notes/INDEX.md` | 不碰 GPU/`docs/audit/`；不自己宣布完成；不写 `docs/reviews/` 的最终裁决 |
| **Reviewer** | **anti 的 fresh 只读 subagent**（首选）或 **用户**（最终 checkpoint） | 用 fresh context 读 `TASK + CHANGESET + 关键 diff/证据`；独立抽查 1–2 个关键点；写 `docs/reviews/SUBREVIEW-*.md` 或口头结论；只判“过/不过” | 不继承 Builder 会话；不改代码；不做全代码库审查 |
| **Product Owner** | **用户** | 批准任务契约、预算、砍项、最终合并/简历口径；读 `TASK + CHANGESET 摘要 + REVIEW`，不读全部代码 | 不做两个 agent 的传话筒；不逐行审代码 |

**关键原则**：Builder 不自审，Architect 不在同一上下文里自审；Reviewer 可以只读 diff/清单，不读全库。

---

## 2. 目录归属（最终）

| 路径 | 唯一 Writer | 规则 |
|---|---|---|
| `docs/tasks/` | **anti** | 任务契约、验收标准、优先级、预算 |
| `docs/audit/` | **anti** | GPU 日志、Gate 证据、`environment.lock`、`WRAPUP` |
| `docs/reviews/` | **anti** | `REVIEW-*.md`、`SUBREVIEW-*.md`、最终裁决；旧的 `DS_*.md` 仅作历史 |
| `src/`、`patches/`、`scripts/`、`configs/` | **DS** | 实现、补丁、数据/训练脚本、Hydra 配置 |
| `tests/ds_audit/` | **DS** | 独立复现单测、离线分析、`README.md` |
| `docs/impl_notes/` | **DS** | `PLAN-*.md`、`CHANGESET-*.md`、`INDEX.md`、模板 |
| `docs/plan/` | **用户** | 权威方案与简历参考图；双 agent 只读 |
| `HANDOFF.md`、`OWNERS.md`、`AGENTS.md` | **用户**（anti 可在用户授权下更新） | 根控制文件；变更须双方对齐 |
| `docs/reference/` | **只读** | `1.md` 快照 + README，不进入日常阅读路径 |
| `data/frozen/` | **冻结只读** | `awm_unseen_250.csv`、`awm_train_candidates.csv`、`EXPECTED_SHA256.txt` |
| `archive/reference/` | **只读归档** | 旧脚本仅作对照，禁止生产依赖 |

**铁律**：一个目录同一时间只有一个 writer；读可以并行，写必须串行；跨 lane 先写建议，不直接覆盖。

---

## 3. anti 的 Review 协议（强制，减少 context 污染）

### 3.1 默认只读这四样

1. `docs/tasks/TASK-<id>.md`（anti 自己写的契约）；
2. `docs/impl_notes/CHANGESET-<id>.md`（DS 写的**完整改动清单**）；
3. `git diff --stat` + 1–2 个关键 hunk（只在需要判断风险时看）；
4. 测试/证据：命令、结果、日志路径、sha256、指标。

### 3.2 禁止

- 全仓 `grep`/逐文件读 `src/`；
- 重读 `docs/reference/1_DeepResearch_2026-12.md`、旧聊天、整份 `Final_Plan`；
- 让 DS 把整份代码贴进聊天；
- 用“看起来可以”代替证据。

### 3.3 需要更多信息时

- 向 DS 要**指定文件/指定 hunk**，不自己扫；
- 让 reviewer subagent 做独立抽查；subagent 也只读 `TASK + CHANGESET + 关键 hunk`，不读全库。

### 3.4 Review 输出

写 `docs/reviews/REVIEW-<id>.md`：

```markdown
# REVIEW-<id>
## Verdict
approve / conditional / reject
## Findings
- [blocker] ...
- [major] ...
- [minor] ...
## Evidence checked
- TASK / CHANGESET / diff stat / 关键 hunk / 测试结果 / 日志
## Required changes
1. ...
## Decision rationale
...
## Next action
...
```

**规则**：review 只判“过/不过/条件过”，不直接改代码；需要改时把 findings 发回 DS。

---

## 4. DS 的扩展职责（承担更多）

1. **起草实现计划** `docs/impl_notes/PLAN-<id>.md`：文件清单、步骤、测试策略、风险、回滚；交 anti 批准后开工。
2. **实现全部代码**：`src/`、`patches/`、`scripts/`、`configs/`；包括 `AWMAgentLoop`、逐工具 `db_hash`、`K`-step `Deque`、SFC+KL/RSC 挂载、奖励 v2。
3. **本地验证**：`tests/ds_audit/` 单测、静态检查、reward 4 case、`filter_groups` 2×2、Gate 7 零重叠复核；跑本地 dry-run，记录命令与结果。
4. **写完整改动清单** `CHANGESET-<id>.md`：这是 anti 做决策的唯一代码接口，必须完整、可核验、不夸大。
5. **维护** `docs/impl_notes/INDEX.md`：任务、CHANGESET、测试、review 状态一览。
6. **自查与风险标注**：DS 做 first-pass self-review，标出风险/未覆盖/回滚；但**不宣布完成**，由 anti/reviewer 裁决。
7. **数据与迁移核验**：复核 `MIGRATION_MANIFEST`、`data/frozen/EXPECTED_SHA256.txt`、`environment.lock` 的 hash；把结果写进 `CHANGESET` 或 `docs/impl_notes/`。
8. **不碰 GPU**：GPU 运行、环境安装、`docs/audit/` 由 anti 负责；DS 只提供命令/脚本/预期输出。

---

## 5. `CHANGESET` 模板（DS 写，anti 读）

```markdown
# CHANGESET-<id>

## 0. 一句话
<这个改动做了什么，为什么>

## 1. 任务契约
- TASK: docs/tasks/TASK-<id>.md
- 验收标准: <逐条>

## 2. 改动清单（完整）
| Path | Status | +/- | Purpose | Risk |
|---|---|---|---|---|
| src/... | added/modified/deleted | +N/-M | ... | low/med/high |

## 3. 关键 diff（只放 review 相关 hunk）
```diff
...
```

## 4. 测试与证据
- 命令:
- 结果:
- 覆盖率/边界:
- 日志/文件:
- sha256/指标:

## 5. 未改动 / 越界检查
- 未改动的目录:
- 是否触碰 anti lane: no
- 是否触碰 frozen data: no

## 6. 风险与回滚
- 已知风险:
- 回滚步骤:

## 7. 待决问题
- ...

## 8. 复现步骤
1. ...
```

**要求**：≤2 页；完整文件清单；关键 diff 不超过 200 行；所有结论带证据路径。

---

## 6. `TASK` 模板（anti 写）

```markdown
# TASK-<id>

## Goal
<一句话目标>

## Out of scope
<明确不做什么>

## Files to change (expected)
<路径清单；DS 可调整，但需在 PLAN 里说明>

## Steps (each independently testable)
1. ...

## Acceptance criteria
- [ ] ...
- [ ] ...

## Evidence required
<命令/日志/hash/指标>

## Budget
- GPU-h: ...
- Review loops: ≤2
- Wall-clock: ...

## Roles
- Owner: DS
- Approver: anti
- Reviewer: fresh subagent / user
```

---

## 7. Gate 5b 试点（第一个任务）

1. **anti** 写 `docs/tasks/TASK-gate5b.md`：目标、范围、验收、预算（≤1 GPU-h、≤2 review loops）。
2. **DS** 写 `docs/impl_notes/PLAN-gate5b.md` + `tests/ds_audit/gate5b_smoke.py` + `configs/gate5b.yaml`，跑本地 dry-run。
3. **DS** 写 `docs/impl_notes/CHANGESET-gate5b.md`（完整改动清单 + 测试证据 + 风险）。
4. **anti** 在 4×4090 跑真 Ray + TransferQueue + `verl v1` 2×2 1-step；写 `docs/audit/gate5b.md`；写 `docs/reviews/REVIEW-gate5b.md`（只读 CHANGESET + 关键 diff + 证据）。
5. **reviewer subagent** 独立抽查 `failure_keys` / 5xx 路由；写 `docs/reviews/SUBREVIEW-gate5b.md`。
6. **用户** 批准后，进入 10 步 step-time 门禁。

**验收**：1-step 完成；`agent_loop_tq.py:231` 零报错；5xx 不入 finished partition；`filter_groups` 正确；证据/hash 齐全。

---

## 8. Context hygiene（强制）

### anti

- 新窗口只读：`HANDOFF.md`、`OWNERS.md`、6 份 audit/review 文件、当前 `TASK`。
- 每个任务只读：`TASK` + `CHANGESET` + `git diff --stat` + 关键 hunk + 测试证据。
- 不读：全库、旧聊天、`1.md`、整份 plan。
- 需要更多：向 DS 要指定 hunk；或让 reviewer subagent 抽查。

### DS

- 读自己实现的代码和测试；读 `TASK`、`environment.lock`、`docs/audit/` 的相关日志；不需要读 anti 的聊天。
- 所有交付落在 `docs/impl_notes/` 和 `tests/ds_audit/`；不写 anti 的 `docs/tasks/`、`docs/reviews/`、`docs/audit/`。

### 用户

- 只读：`TASK`、`CHANGESET` 摘要、`REVIEW` 结论、`HANDOFF`。
- 在“计划批准”和“最终合并”两个点做 checkpoint；不逐行审代码。

---

## 9. 生效步骤

1. **anti**：把 `OWNERS.md` / `AGENTS.md` 的 DRAFT 标记去掉，按本文第 1、2 节定稿；建 `docs/tasks/` + `TASK_TEMPLATE.md`；写 `TASK-gate5b.md`。
2. **DS**：建 `docs/impl_notes/` + `CHANGESET_TEMPLATE.md` + `PLAN-gate5b.md`；等 anti 的 `TASK-gate5b.md` 后开始实现。
3. **anti**：确认“审查不做全代码库审查，只读 CHANGESET + diff/证据”；确认新窗口只读 6 份文件。
4. **用户**：批准 `TASK-gate5b.md` 后，DS 开工；anti 只跑 4×4090 Gate 5b。
5. 任何一方违反单写者规则，立即停止并写 `docs/impl_notes/` 或 `docs/reviews/` 的冲突记录，不直接覆盖。

---

## 10. 决策记录

| 日期 | 决策 | 状态 |
|---|---|---|
| 2026-12-14 | 用户确认三角色：anti 指挥/架构 + GPU，DS 执行，reviewer 独立 | 生效 |
| 2026-12-14 | anti 审查默认不做全代码库审查，只读 CHANGESET + diff/证据 | 生效 |
| 2026-12-14 | DS 承担实现、测试、CHANGESET、计划草案、迁移核验 | 生效 |
| 2026-12-14 | 新项目 `AsyncMCP-RL-v2` 为唯一执行目录，旧目录归档 | 生效 |
