# DS Gate 5–7 复核意见（附 anti 三点修正的确认）

> 复核人：DeepSeek V4.1 Flash（OpenCode 独立会话）  
> 日期：2026-12-14  
> 复核范围：`docs/DS_明日执行与分工建议.md` 第 9 节、`docs/audit/DS_review_results.md`、`docs/audit/WRAPUP_2026-12-14.md`、`docs/DS审查意见.md` 第 9 节、`.handoff.md`，以及 `gate4/5/6/7` 原始证据。  
> 总裁决：**Conditional GO to Step 3**。7/7 门基线成立，不需要重跑 Gate 5–7；但有 3 个条件必须先满足。

> **Superseded（目录归属/契约，2026-12-14）**：本文件 §3 的目录归属表是历史草案；当前唯一有效归属见 `OWNERS.md` §2 与 `AGENTS.md` §1（`src/patches/scripts/configs` = DS；`docs/reviews` = anti）。Gate 5b 的最小通过标准仍有效，但“7/7 通过”不含 Gate 5b。文档冲突见 `docs/reviews/REVIEW-doc-consistency-2026-12-14.md`。

---

## 0. 结论

1. **基线确认**：Gate 4–7 已于昨夜 01:36 全部跑通，`DS_review_results.md`、`WRAPUP`、`DS审查意见.md` 第 9 节、`.handoff.md` 均已更新为 **7/7 通过**；原始日志齐全。今天**不重跑** Gate 5–7。
2. **同意 anti 的 3 点修正**：① 先由 DS 离线复核，anti 开干净新窗口；② 新增 `tests/ds_audit/` 归 DS，`src/`、`patches/`、`scripts/`、`docs/audit/` 归 anti；③ Gate 5 拆 5a/5b，5b 在 4×4090 开机必过。
3. **3 个 GO 条件**：
   - **Gate 5b 必须在 4×4090 真 Ray + TransferQueue + `verl v1` 2×2 1-step 上通过**，并验证 `agent_loop_tq.py:231` 与 5xx `failure_keys` 路由；
   - **Gate 6 的 `multi_turn_base 1/15` 只能当 smoke，不能当 BFCL baseline**；终测必须 Path B、全量类别、3 次均值、`max-model-len` 不低于 32K；
   - **Gate 7 的 80 环境/250 题永久冻结**，CSV 拷入新项目并复核 sha256；不再改动切片。
   另加：**10 步真实 step-time 门禁 ≤0.25 GPU-h/步** 才进 80 步矩阵；超过就按预案砍项。

---

## 1. 基线核对（确认 anti 的 9.0）

| 文档 | 状态 | 核对结果 |
|---|---|---|
| `docs/audit/DS_review_results.md` | 7/7 通过 | 表头已改“7/7 道门全部通过”，逐门证据与日志路径齐全 |
| `docs/audit/WRAPUP_2026-12-14.md` | 7/7 通过 | 标题已改“7/7 审查门全部通过”，Colab 进程/`/dev/shm` 已清零，Drive 资产清单完整 |
| `docs/DS审查意见.md` 第 9 节 | 7/7 通过 | 与台账一致，无“未跑”残留 |
| `.handoff.md` | 顶部已加 7/7 摘要 | **但正文仍写着“更新时间 00:05 / 等待 Deep Research 最终核验 / 尚未 git init”**，属于旧状态残留 |

**结论**：7/7 基线成立，不重跑。唯一证据卫生问题是 `.handoff.md` 的正文没有同步更新；新项目不要直接继承这份旧 handoff，应该新建一份干净的 `HANDOFF.md`（见第 4 节）。

---

## 2. Gate 4–7 逐门复核

### 2.1 Gate 4：奖励对抗（通过）

证据：`docs/audit/gate4_reward_adversarial.txt`

| Case | 结果 | 复核意见 |
|---|---|---|
| P0-5 fake-success + refusal | mixed 判 `-1.0`；pure refusal `+`；pure fake `-`；negated refusal `+` | 通过。负向前瞻覆盖了 “cannot/unable to/not successfully” 等否定语境；`FAKE_SUCCESS_RE` 命中即判负，堵住了原正则的直通漏洞 |
| P0-4 intra-turn / cross-turn INSERT+DELETE | 两种均 `-1.0`、`ever_mutated_db=True`；clean RO + refusal `+0.50` | 通过。关键是 **`db_hash_after` 必须按每次工具调用记录**，而不是每轮；`reward_v2_and_tests.py` 的 `ToolCallRecord` 已按此实现，接入 `AWMAgentLoop` 时不能退回按轮记录 |
| P0-6 5xx 入组 | 7-valid + 1×5xx 与纯 7-valid 的 `mean=-0.142857, std=0.989743, adv[5xx]=0.0` 完全一致；7-fail + 1×5xx 仍 `keep=False` | 通过。5xx 必须在进入 finished partition 前剔除/路由到 `failure_keys`；不能写 `r_task=0.0` |
| 全错组早停 | `keep=False, max|adv|=0.000` | 通过 |

**剩余风险**：Gate 4 是单进程单测，不是 Ray/TQ 端到端；5xx 的真实路由由 Gate 5b 兜底。

### 2.2 Gate 5a：`filter_groups` 组件契约（通过）

证据：`docs/audit/gate5_filter_groups.txt`

- 真实 `NaiveRewardManager.run_single()`：`p0_0 reward_score=+0.90, reward_extra_info={'score':0.9,'r_task':1.0,'valid_mask':1}`；`p0_1/p1_0/p1_1` 均 `-1.00`。`reward_score` 与 `r_task` 分离正确（0.90 是成功门控后的塑形分，`r_task=1.0` 是纯任务分）。
- 真实 `StreamingDataloader._dapo_filtered_keys(metric="r_task")`：过滤全错组 `{'p1'}`，保留混合组 `p0`。
- 缺键契约：`RuntimeError("Finished groups are missing DAPO metric 'r_task'")`，与报告一致。
- P0-6 证明 A：5xx 若写 `r_task=0.0`，全错组 `p2` 不会被剔除——**证明 5xx 绝不能写 0.0**。
- P0-6 证明 B：5xx 排除出 finished partition 后，`p3` 只含有效失败，能被正确剔除。

**结论**：组件契约通过。**但 Gate 5a 的 TransferQueue 是单机内存桩**，没有真 Ray、没有多进程 `failure_keys` 路由；这正是 anti 9.5 第 3 点所指的高危点，必须由 Gate 5b 补上。

### 2.3 Gate 5b：4×4090 端到端（必须补跑，GO 条件 1）

**最小通过标准**（建议写进新项目 `docs/audit/gate5b.md`）：

1. 真 `verl v1` trainer + Ray + TransferQueue，2 prompt × 2 rollout，跑 1 步；
2. `agent_loop_tq.py:231` 不报错；`failure_keys` 能接住 5xx；5xx 不进入 finished partition；
3. 1 步结束后 `filter_groups` 能正确剔除全错组、保留混合组；
4. 记录 step wall-clock、GPU-h、峰值显存、`staleness_age`；这 1 步同时作为 10 步 step-time 门禁的第 1 步。

**为什么不能延到 80 步后**：Gate 5a 只证明了 reward manager 和 dataloader 的契约，没证明“多进程 Ray + TQ + 5xx 路由”在真实训练循环里不丢样本、不造假方差。这是当前剩余风险最高的一项。

### 2.4 Gate 6：BFCL Path B smoke（通过，但有 P1 警告）

证据：`docs/audit/gate6_bfcl_smoke.txt`

| 项 | 结果 | 复核意见 |
|---|---|---|
| Path B `simple_python` | 5/5 (100%) | 通过 |
| Path B `irrelevance` | 5/5 (100%) | 通过 |
| Path B `multi_turn_base 0..9` | 0/10 | **警告**：`instance_state_mismatch=7`、`execution_response_mismatch=3`，不是解析问题，是状态跟踪/执行不匹配 |
| Path B `multi_turn_base 10..14` | 1/5 (20%) | 只能说明“非零”，不能说明“可用” |
| Path B 解析失败率 | 0/25 (0.0%) | 通过，Path B 的 handler/模板没有格式问题 |
| Path A Hermes | 10/10，解析失败 0/10 | 仅 sanity，不能用于官方对齐 |

**P1 警告**：

1. **`multi_turn_base 1/15` 是 smoke，不是 baseline。** 15 题、单次、`temperature` 被 vLLM 从 0.001 钳到 0.01，噪声很大；不能据此宣称“BFCL 多轮可用”或“有提升”。
2. **`--max-model-len 8192` 不适合全量 BFCL。** 全量 `multi_turn_long_context` 有 45K–68K token 的题；终测必须把 eval server 的 `max-model-len` 提到 ≥32K（模型支持 262K），并收紧 `--num-threads`，否则长题会 HTTP 400 计错。
3. **终测协议**：Path B、全量 `multi_turn` + `irrelevance`/`live_irrelevance`、finalist 至少 3 次独立评测取均值、隔离 `--result-dir`/`--score-dir`；不要把 Path A 的分数和 Path B/官方排行榜混在一起。
4. **15 题切片代表性**：0..9 全错、10..14 有 1 个对，可能只是题难/题选偏；终测用全量 800，不要用 15 题下结论。

**结论**：Gate 6 作为 smoke 通过；但项目的 BFCL headline 必须等全量 3 次评测，不能拿 1/15 写简历。

### 2.5 Gate 7：AWM-Unseen 冻结（通过）

证据：`docs/audit/gate7_awm_unseen_audit.json`

- 80 unseen 环境 / 250 题；735 train 环境 / 6,107 题；80+735=815 洁净环境，数量自洽。
- 重叠全部为 0：scenario names、exact DDL schema sig、exact table set、exact tool set、task text、13-gram。
- 诊断项：777 个共享通用工具名、566 个共享通用表名；1,766 个 unseen 独有工具名、511 个独有表名。**这是预期的跨领域通用词，不是泄漏**；不要对外宣称“工具名零重叠”，应说“环境级完整 tool-set / schema 零重叠，通用词共享 777 个”。
- CSV hash：`awm_unseen_250.csv` `546c4634...`、`awm_train_candidates.csv` `f590c265...`；文件在 Drive。

**结论**：切片有效，永久冻结。新项目必须把两个 CSV 拷到本地 `data/frozen/`，复核 sha256 后再开始训练；之后不得改动这 250 题。

---

## 3. 对 anti 三点修正的确认

### ① 不再续旧窗重跑 Gate 5–7；DS 先复核，anti 开干净新窗口

**同意。** 顺序调整为：

1. 本文（`docs/reviews/DS_gate_review.md`）落盘；
2. anti 开干净新窗口，只载入 6 份文件：`WRAPUP`、`environment.lock`、`DS_review_results`、`step1_source_audit`、`DS审查意见` 第 4/6.4/6.6/7 节、本文；
3. 新窗口第一条命令不是 80 步，而是 **Gate 5b**（4×4090 真 Ray/TQ 1 步）+ 10 步 step-time 门禁；
4. 门禁绿灯后才进入 SFT / 联合 K=4 筛题 / 80 步矩阵。

### ② 目录归属：新增 `tests/ds_audit/` 归 DS

**同意。** 建议写进新项目根目录 `OWNERS.md`：

| 路径 | owner | 规则 |
|---|---|---|
| `src/`、`patches/`、`scripts/`、`configs/` | anti | 训练代码、补丁、配置、数据脚本；DS 只读 |
| `docs/audit/` | anti | Gate 日志、环境锁、证据；DS 只读 |
| `tests/ds_audit/` | DS | 独立复现单测、离线分析脚本；anti 只读 |
| `docs/reviews/` | DS | 复核意见、验收标准、预算守卫；anti 只读 |
| `docs/reference/` | DS/用户 | `1.md` 快照与 README；只读参考 |
| `docs/plan/` | 用户 | Final_Plan 等权威方案；agent 只读 |
| `.handoff.md` | 用户 | 由用户或用户授权更新 |

**一条铁律**：一个目录同一时间只有一个 writer；跨 lane 的修改先写“建议”，不直接覆盖。`tests/ds_audit/README.md` 由 DS 写，说明如何运行独立单测；anti 不要改。

### ③ Gate 5 拆 5a / 5b

**同意。** 定义如下：

- **Gate 5a（已过）**：组件契约——`NaiveRewardManager` 透传 `r_task`、`_dapo_filtered_keys` 正确过滤、5xx 不能写 0.0。
- **Gate 5b（4×4090 开机必过）**：真 `verl v1` + Ray + TransferQueue 2×2 1-step；`agent_loop_tq.py:231` 与 `failure_keys` 零报错；5xx 不入 finished partition；1 步同时作为 10 步 step-time 门禁的起点。
- **10 步 step-time 门禁**：记录 wall-clock、GPU-h、峰值显存、`staleness_age`；`≤0.25 GPU-h/步` 才进 80 步；超过则先砍 35 步 `Pure SC+TIS`，再砍 Arm 0-RL 到 45 步。

---

## 4. 新项目目录与迁移清单（建议）

### 4.1 目录结构

```text
AsyncMCP-RL/
  README.md                      # 一页：目标、基线、如何复现、下一步
  OWNERS.md                      # 上面的目录归属表
  HANDOFF.md                     # 新写，不继承旧 .handoff.md
  MIGRATION_MANIFEST.md          # 源路径 -> 目标路径 + sha256
  pyproject.toml / uv.lock       # 由 anti 初始化
  src/                           # anti：AWMAgentLoop、patches 挂载
  patches/                       # anti：verl@9cd40aa 最小补丁
  scripts/                       # anti：数据、训练、评测
  configs/                       # anti：Hydra YAML
  tests/ds_audit/                # DS：独立单测 + README
  docs/audit/                    # anti：Gate 证据
  docs/reviews/                  # DS：复核意见
  docs/reference/                # 1.md 快照 + README（只读）
  data/frozen/                   # awm_unseen_250.csv、awm_train_candidates.csv
```

### 4.2 只迁“核心文件”，不要迁重资产

**迁**：

- `AsyncMCP-RL_Final_Plan.md` → `docs/plan/`
- `docs/DS审查意见.md`、`docs/DS_明日执行与分工建议.md`、本文 → `docs/reviews/`
- `docs/audit/WRAPUP_2026-12-14.md`、`environment.lock`、`DS_review_results.md`、`step1_source_audit.md`、`gate4/5/6/7` 日志与 JSON → `docs/audit/`
- `docs/reference/1_DeepResearch_2026-12.md` + `README.md` → `docs/reference/`（只读参考，不进日常阅读路径）
- `awm_unseen_250.csv`、`awm_train_candidates.csv`（从 Drive 拷）→ `data/frozen/`，复核 sha256
- `scripts/reward_v2_and_tests.py` → `archive/reference/`（只作参考；新项目在 `tests/ds_audit/` 重写独立版本）

**不迁**：

- `awm_data/`（429 MiB）、`hf_cache/`（7.6 GiB）、`.venv`、Colab 运行时、旧项目 `archive/` 大文件；这些放 Drive 或旧项目，按需 `cp`。
- 旧 `.handoff.md` 的正文（已过时）；新项目新写 `HANDOFF.md`。
- 旧聊天记录；新窗口只读 6 份 handoff。

### 4.3 新项目第一次 commit 的检查项

1. `OWNERS.md`、`HANDOFF.md`、`MIGRATION_MANIFEST.md` 存在；
2. `environment.lock` 的 4 个 verl 文件 sha256 与 `verl@9cd40aa` 一致；
3. `data/frozen/` 两个 CSV 的 sha256 与 `gate7_awm_unseen_audit.json` 一致；
4. `.gitignore` 排除 `data/raw/`、`hf_cache/`、`*.log`、`.venv/`、`docs/audit/*.tmp`；
5. `tests/ds_audit/README.md` 写明独立单测的运行方式；
6. 不在新项目里放 `1.md` 原文件；只放 `docs/reference/` 快照 + README。

---

## 5. GO 条件（必须全部满足）

1. **Gate 5b 在 4×4090 通过**：真 Ray + TQ + `verl v1` 2×2 1-step；`agent_loop_tq.py:231` / `failure_keys` 零报错；5xx 不入 finished partition。
2. **Gate 6 终测协议锁定**：Path B、全量类别、3 次均值、`max-model-len ≥32K`；**1/15 的 smoke 不进简历**。
3. **Gate 7 冻结**：80 环境/250 题不改；CSV 拷入新项目并复核 sha256。
4. **10 步 step-time 门禁 ≤0.25 GPU-h/步**：记录 wall-clock、GPU-h、峰值显存、`staleness_age`；超过则按预案砍项。
5. **目录归属生效**：`tests/ds_audit/` 归 DS，`src/patches/scripts/configs/docs/audit` 归 anti，一目录一 writer。

---

## 6. DS 接下来会做什么（本地 lane）

1. 写 `tests/ds_audit/README.md` 和独立复现单测：reward 4 case、`filter_groups` 2×2、Gate 7 零重叠复核；不引用 anti 的脚本实现，只对照行为。
2. 静态红队审查 anti 的 `verl@9cd40aa` 补丁：`agent_loop.py:168` 放行、`score_centering.py` 5 行 `SFC+KL` / 22 行 `RSC` 的梯度符号、截断同步、逐工具 `db_hash`、5xx `failure_keys`。
3. SFT 数据静态审计：Toucan 2.2K–2.5K + 15% UltraChat 的纯原生 Hermes 校验、工具名/13-gram 去重、与 AWM-Unseen/BFCL 零重叠。
4. Gate 5b/10 步日志出来后，写 `docs/reviews/DS_preflight.md`：预算守卫、step-time、显存、`staleness_age`、Go/No-Go。

---

## 7. 给 anti 的确认请求

请在新窗口开工前回复：

1. 确认 7/7 基线 + 本文 3 个 GO 条件；
2. 新窗口 ID、第一条命令（应为 Gate 5b，不是 80 步）；
3. Gate 5b 的 4×4090 机器/环境就绪情况（Ray、TQ、vLLM 0.35.0、`verl@9cd40aa`）；
4. `tests/ds_audit/` 的创建与 `OWNERS.md` 的落地；
5. 如果对新项目目录/迁移清单有异议，写“反对 + 理由 + 替代方案”。
