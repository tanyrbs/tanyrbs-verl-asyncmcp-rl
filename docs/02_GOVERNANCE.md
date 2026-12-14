# 02_GOVERNANCE — 三角色、单写者、证据与文档治理规范

> Owner: **anti**（与根 [OWNERS.md](file:///D:/00_project/AsyncMCP-RL-v2/OWNERS.md) / [AGENTS.md](file:///D:/00_project/AsyncMCP-RL-v2/AGENTS.md) 保持单一对齐）  
> Last Updated: 2026-12-15  
> Role: **顶层权威③**（规定“谁写哪、什么算证据、文档怎么防漂移、新窗口读哪 5 份”）

---

## 1. 三角色与单写者目录边界（强制）

> **最高铁律**：一个目录同一时间只有一个 writer；读可并行，写须串行；越界冲突立即停止并记录，严禁覆盖对方文件。

| 角色 | 担当 | 唯一可写路径 | 明确不做 |
| :--- | :--- | :--- | :--- |
| **Architect / Orchestrator / GPU Owner** | **anti** | `docs/{00_THESIS,01_CONTRACT,02_GOVERNANCE,DOC_MAP,RUN_REGISTRY,POOL_REGISTRY,CLAIM_LEDGER,DECISIONS,EVIDENCE_MANIFEST}.md`、`docs/experiments/**`、`docs/tasks/**`、`docs/audit/**`、`docs/archive/**`（`docs/reviews/**` 已按 `DEC-007` 冻结只读历史，不再写入）；用户授权时同步 `HANDOFF.md`/`README.md`/`OWNERS.md`/`AGENTS.md` | 不写生产代码（`src/patches/scripts/configs/tests`）；不替 DS 修代码；不做全仓 `src/` 扫读 |
| **Builder / Implementer** | **DS** | `src/**`、`patches/**`、`scripts/**`、`configs/**`、`tests/ds_audit/**`、`docs/impl_notes/{README,CHANGESET_TEMPLATE,PLAN-*,CHANGESET-*}.md`；实验 worker 原始证据落 `docs/impl_notes/runs/<arm>/evidence/**` 后只读 | 不碰 GPU/`docs/audit/`/`docs/reviews/`；不写最终裁决；不改写总表与 `docs/experiments/`；不自宣布完成 |
| **Reviewer** | **fresh 只读 subagent / 用户** | 仅产出会话内只读裁决（由 anti 落盘 `docs/audit/` 现行审计报告 + `DECISIONS.md`/`CLAIM_LEDGER.md`；不写入冻结 `docs/reviews/`，`DEC-007`/`DEC-008`） | 不继承 Builder 上下文；不改代码；不扫全仓 |
| **Product Owner** | **用户** | `docs/plan/**`、根控制文件最终授权、[DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md) 拍板 | 不逐行审代码；不充当人工复制传话筒 |

- **永久只读保护**：`docs/plan/`、`docs/reference/`、`data/frozen/`、`archive/reference/`、`docs/archive/**`（归档后只读）、`docs/reviews/**`（`DEC-007` 冻结只读历史参考）。

---

## 2. 证据规则（Path + SHA256 硬门槛）

1. **无 `path + SHA256` 即 `UNVERIFIED`**：任何训练指标、步数、数据池规模、权重移动量、T0 相关性数字，必须指向本地落盘原始文件（`metrics.jsonl` / `meta.json` / `*.json` / `*.txt` / `*.csv`）并附 SHA256（汇总见 [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md)）；仅出现在 markdown、截图或聊天日志中的数字一律标 `UNVERIFIED` 或 `C-DOC`。
2. **结论必须入账**：凡对外引用、复盘或作为门禁依据的论断，必须在 [CLAIM_LEDGER.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/CLAIM_LEDGER.md) 登记状态（`verified | provisional | invalidated`）；`invalidated` 结论禁止在现行文档中复述。
3. **统计分母透明**：所有训练均值必须区分全行与有效步（`n_used_trajs > 0` 且 `skipped_degenerate=false`），禁止将 skipped 行混入有效均值；退化率与 `bnd_pass` 必须注明 Track A/B 与分母。
4. **绝不删原始证据**：`docs/audit/`、`docs/impl_notes/runs/*/evidence/`、`drive_mirror/` 及 `MANIFEST.sha256` 永不删除；硬删除仅限明确噪声（prompt 文档、原始 stdout 冗余日志、`__pycache__/`、`*.pyc`）。

---

## 3. 文档单一真相规则（防漂移铁律）

1. **一个事实只写一处**：
   - Run 配置/步数/状态 → 只写 [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md)；
   - 数据池血缘/数量/SHA → 只写 [POOL_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/POOL_REGISTRY.md)；
   - 结论有效性 → 只写 [CLAIM_LEDGER.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/CLAIM_LEDGER.md)；
   - 重大架构与合同裁决 → 只写 [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md)；
   - 原始文件 SHA 清单 → 只写 [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md)。
2. **只引用 ID，不复制数字**：`HANDOFF.md`、`README.md`、`docs/tasks/TASK-*.md` 与 `docs/experiments/<ARM>/` 只引用 `run_id`、`pool_id`、`claim_id`、`evidence_id`、`DEC-xxx`，不再到处抄写 `k3_adj`、`pool=35`、`lr=8e-5` 等散落数字。
3. **文档职责正交**：
   - `HANDOFF.md` ≤ 1 页（只写接力棒：今日必知 / 下一步 / 不要做 / 链接）；
   - `README.md` 纯文档地图；
   - `docs/tasks/TASK-*.md` 只写合同与验收；
   - `docs/reviews/*.md` 冻结只读历史参考（不再写入，`DEC-007`）；现行审计/裁决落盘 `docs/audit/` 报告 + `DECISIONS.md` / `CLAIM_LEDGER.md`（Stage B 签收 `docs/audit/gate5b.md`，`DEC-008`）；
   - `docs/audit/*` 存原始证据、锁文件与现行审计报告（原始证据绝不删除）；
   - 阶段性深度分析单独成篇放 `docs/experiments/PHASE*_FINDINGS_*.md`。
4. **旧文归档规范**：被取代文档一律移入 `docs/archive/YYYY-MM-DD/` 并在顶部添加 `[ARCHIVED YYYY-MM-DD]` 横幅与新入口指针；**禁止新建 prompt 文档**（prompt 只留在聊天/会话内）。

---

## 4. 新窗口 5 份最小读取清单（Context Hygiene）

新开 anti / 接管窗口**只读以下 5 份**即可完整掌握目标、契约、现状与下一步动作：
1. [docs/00_THESIS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/00_THESIS.md)
2. [docs/01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md)
3. [docs/02_GOVERNANCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/02_GOVERNANCE.md)
4. [docs/RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md)
5. 目标实验目录 `docs/experiments/<ARM>/`（或从 [HANDOFF.md](file:///D:/00_project/AsyncMCP-RL-v2/HANDOFF.md) 跳至 [PHASE0_FINDINGS_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/PHASE0_FINDINGS_2026-12-14.md)）

- **DS 任务审查只读 4 样**：`TASK-<id>.md` + `CHANGESET-<id>.md` + `git diff --stat`（及 1–2 个关键 hunk）+ 测试/运行证据；Review 循环 `≤ 2` 轮，裁决落盘 `docs/audit/` 审计报告并在 `DECISIONS.md` / `CLAIM_LEDGER.md` 登记（遵循 `DEC-007`/`DEC-008`，不写入只读 `docs/reviews/`）。
- **严禁**：全仓 grep/扫读 `src/`、日常重读 `docs/reference/1_DeepResearch_2026-12.md` 或整份 `docs/plan/AsyncMCP-RL_Final_Plan.md`。
