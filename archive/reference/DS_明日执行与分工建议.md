# DS 意见：明日执行与分工建议（2026-12-15）

> 审查人：DeepSeek V4.1 Flash（OpenCode 独立会话）  
> 日期：2026-12-14 深夜  
> 目的：回答三个问题——明天新开窗口还是续跑；anti 执行 / DS 监工是不是“模型能力反了”；要不要改成 DS 执行 / anti 审查。  
> 当前基线：`verl@9cd40aa`、`OpenEnv@be4c714`；Gate 1–4 已通过，Gate 5–7 待跑；证据在 `docs/audit/`。

---

## 0. 一句话结论

**不换模型，换边界；不新开执行窗口，先把 Gate 5–7 跑完。**

- **anti 继续做 GPU/Colab 主执行**：它持有 live Colab、pinned commit、Gate 1–4 的实测证据和 10 分钟收尾能力，这些是最贵的上下文；
- **DS 做独立审查 + 本地可复现 lane**：reward 单测、静态源码审计、数据分析、BFCL 解析单测、文档与验收标准；
- **用户只做决策和集成**：读 `WRAPUP` + `GATE_RESULTS` 两份文档，不读全部聊天和论文；
- **新窗口只在 Gate 边界开**：Gate 7 结束或 anti 上下文明显退化时，用 `WRAPUP` 开新 anti 窗口；不要现在开。

---

## 1. 先对齐事实（截至 2026-12-14 01:22）

| 门 | 状态 | 关键证据 |
|---|---|---|
| Gate 1 多轮 topk | **通过**（需 1 行 guard 补丁） | `agent_loop.py:168` 复现 `num_turns=8` 抛错；放开 + `dummy_rollout_topk` 填 tool 位后形状对齐（87→75）；`p==q` 时 `max|sc_corr|=2.05e-06`，完整支撑集 `max|sc_corr|=9.59e-07` |
| Gate 2 LoRA+logprobs | **通过** | `vllm==0.35.0`、`model.lora.merge=true`、`max-logprobs=64`、`processed_logprobs`；20/20 混合请求 0 崩；10 token 对 HF `max|diff|=4e-4 < 1e-3` |
| Gate 3 8K 显存 | **通过** | L4 22 GB：Unfused `8192/chunk=1024` `bwd_alloc=14.98 GiB`；Fused LM-Head `11.98 GiB`；均 <18.5 GiB；vLLM warmup 瞬态 0.70 GiB |
| Gate 4 奖励对抗 | **通过**（日志在 01:22，晚于台账 01:19） | 4 case 全过：mixed fake-success→-1.0；intra-turn/cross-turn INSERT+DELETE→-1.0；7-valid + 1×5xx 组均值不变；all-wrong 组 `keep=False` |
| Gate 5 `filter_groups` | **待跑** | 源码确认 `streaming_dataloader.py:628-638` 从 `reward_extra_info["r_task"]` 读；需 2×2 1 步实测 |
| Gate 6 BFCL path B | **待跑** | 环境已装；`QwenFCHandler` / `/v1/completions` / 禁 `--tool-call-parser`；需 10 题 smoke |
| Gate 7 AWM-Unseen | **待跑** | 815 洁净环境 / 6,770 洁净题；需 80 环境/250 题冻结 + 零重叠校验 |

**一个立即要修的小问题**：`DS_review_results.md` 和 `WRAPUP` 里 Gate 4 还写“未跑”，但 `gate4_reward_adversarial.txt` 已经显示 4 case 全过。明天第一件事是把台账更新为“Gate 4 通过”，否则会出现“文档说没跑、日志说过了”的双源不一致。

---

## 2. 为什么不是“模型能力反了”

当前不是“强模型执行、弱模型监工”，而是 **builder vs verifier** 的分工：

| 角色 | 真正的优势 | 不适合做的事 |
|---|---|---|
| **anti（GPU/Colab owner）** | live Colab/浏览器会话、长上下文、环境搭建、GPU 实测、连续执行 | 无边界地读论文/报告；同时做独立审查（会失去独立性） |
| **DS（独立审查 + 本地 lane）** | 新鲜视角、源码/静态审计、本地单测、数据分析、结构化文档 | 接管 live Colab（需要重建环境）；替 anti 跑 GPU |
| **用户（决策者）** | 目标、预算、取舍、简历/面试叙事 | 读全部聊天/论文；做两个 agent 的传话筒 |

**判断依据不是模型名字，而是三件事**：

1. **谁持有 live 状态**：Colab 运行时、vLLM 进程、cell ID、OAuth、`/dev/shm` 里的数据——这些在 anti 手里；换人就要重建，1–2 小时起步，且可能丢掉 Gate 1–4 的连续性。
2. **谁需要独立性**：审查如果和被执行者共享同一套上下文，会不自觉地接受对方的假设。DS 的新鲜视角已经抓到 vLLM 0.34、`db_hash` intra-turn 写删、fake-success 漏洞、BFCL path A/B——这些是“同上下文审查”容易漏的。
3. **谁在读什么**：anti 现在读得多，是因为它把“源码核查 + 运行时验证”都扛了；这不该由它全扛。**应该把“广读/综述”交给 DS，把“窄读/验证”留给 anti**。这不是能力反转，是阅读预算分配错了。

所以：**anti 的上下文重，不是换人的理由，是给它减读的理由。**

---

## 3. 四种方案对比

| 方案 | 谁执行 | 谁审查 | 成本 | 风险 | 结论 |
|---|---|---|---|---|---|
| **A. 保持现状 + 明确边界（推荐）** | anti GPU/Colab；DS 本地 lane | DS 独立审查；anti 交叉审查 DS 的本地结果 | 低 | 需要文件所有权规则 | **推荐** |
| B. 完全交换（DS 执行 / anti 审查） | DS | anti | 高：重建 Colab、迁移环境、重跑 Gate 1–4 | 丢 live 上下文；1–2 小时开销；Gate 证据链断 | 不推荐 |
| C. 单 agent 全做 | 一个 agent | 无独立审查 | 低 | 盲点、上下文过载、无对抗审查 | 不推荐 |
| D. 新开 anti 窗口 + DS 继续 | anti 新窗口 | DS | 中：需要 handoff | 可能丢 cell/环境状态 | 只在 Gate 7 后或上下文退化时 |

**关于“你来执行”**：我可以接手“本地可复现 lane”——reward 单测、静态源码审计、数据分析、BFCL 解析单测、验收文档；这些不需要 Colab，也不会和 anti 抢文件。但**不建议我接管 GPU/Colab lane**：anti 已经把 Gate 1–4 跑通，环境、版本、cell、日志都在它手里；换我执行等于把最贵的资产清零重来。**正确版本不是“DS 执行、anti 审查”，而是“anti 执行 GPU、DS 执行本地 + 独立审查、两边交叉复核”。**

---

## 4. 明天怎么跑（时间盒）

### 09:00–09:20 对齐（0 GPU-h）

1. 读 `docs/audit/WRAPUP_2026-12-14.md`、`docs/audit/DS_review_results.md`、`docs/audit/gate4_reward_adversarial.txt`。
2. 把 Gate 4 状态从“未跑”改成“通过”，附日志路径。
3. 确认今天只做 Gate 5–7，不开 80 步矩阵；确认 anti 的上下文是否还能继续（见第 5 节）。

### 09:20–12:00 两条 lane 并行

**anti（GPU/Colab lane）**：

1. Gate 5：2 prompt × 2 rollout 1 步，打印 `reward_extra_info`；验证 5xx 剔除不污染组统计、不抛 `missing DAPO metric`。
2. Gate 6：BFCL Path B 10 题（`QwenFCHandler`，`/v1/completions`，禁 `--tool-call-parser`，`--served-model-name == --local-model-path`）；Path A 只做 sanity；记录解析失败率。
3. Gate 7：从 815 洁净环境抽 80 环境/250 题；工具名/表结构/任务文本零重叠；导出 CSV + sha256 到 `docs/audit/`。

**DS（本地 lane）**：

1. 复读 `step1_source_audit.md` 和 Gate 1–4 日志，找“证据与结论不匹配”的地方；写 `docs/reviews/DS_gate_review.md`。
2. 独立跑 reward v2 的 4 个 case（只读脚本，不改 anti 的文件），确认日志可复现。
3. 写 Gate 5–7 的验收标准（通过/失败阈值、要贴的证据），提前给 anti。
4. 用 `awm_clean_1000.json` 做一次独立的 80 环境/250 题抽样脚本 review（不直接改 anti 的脚本，写建议）。

### 12:00–13:00 交叉复核

- anti 汇报 Gate 5–7 的三个结果；DS 对照验收标准逐条判“通过/失败/证据不足”。
- 更新 `DS_review_results.md` 的 Gate 表；用户只读这一张表。
- 决定 Go/No-Go：Gate 5–7 全过 → 下午进入 SFT/1-step smoke；有失败 → 先修，不进入 80 步。

### 13:00–17:30 进入下一阶段（如果 Go）

- anti：SFT 数据准备 / 1-step smoke / 10 步 step-time gate。
- DS：复核 SFT 数据配比、工具名零重叠、step-time 预算；写 `docs/reviews/DS_preflight.md`。
- 如果 step time >0.25 GPU-h/步，先砍 35 步 `Pure SC+TIS`，再砍 Arm 0-RL 到 45 步。

### 17:30–18:00 收尾

- 更新 `WRAPUP`：pin、Gate 状态、断点、下一条命令。
- 决定是否新开 anti 窗口（见第 5 节）；不新开就继续。

---

## 5. 新窗口规则

### anti

- **不要现在新开**。Gate 5–7 是短链路（1 个 CPU 单测 + 1 个 10 题 smoke + 1 个抽样冻结），当前上下文仍然有价值。
- **只在两种情况下新开**：
  1. **Gate 7 结束、进入 80 步矩阵之前**（干净的边界）；
  2. **上下文明显退化**：开始重复已完成的门、忘记 pinned commit、把 Gate 4 说成未跑、响应明显变慢。
- **新窗口的最小 handoff**（不要贴全部聊天）：
  - `docs/audit/WRAPUP_2026-12-14.md`（或最新版）
  - `docs/audit/DS_review_results.md`
  - `docs/audit/environment.lock`
  - `docs/DS审查意见.md` 第 6 节（审查协议）
  - 一条“下一条命令”
- 新窗口的第一条 prompt 固定为：`先读这四份文档，复述 pinned commit、当前 Gate、下一条命令；不要重读 1.md/Final_Plan，除非我明确要求。`

### DS

- 当前窗口继续；我的上下文主要是审查意见和 Gate 证据，负荷可控。
- 只有两种情况新开：
  1. 需要“干净室”审查一个新主题（例如 80 步矩阵的统计功效），不想被旧结论锚定；
  2. 当前窗口的文档已经写完，进入全新阶段。
- 新窗口 handoff：`DS审查意见.md` + `DS_review_results.md` + `Final_Plan.md`，不贴聊天。

### 用户

- 新窗口不是策略，**文档才是接口**。你不需要读全部聊天；你只需要读 `WRAPUP` + `GATE_RESULTS` 两张表，做 2–3 个决策：今天做不做 Gate 5–7、Go/No-Go、砍不砍 Arm 3B。

---

## 6. 文件与职责边界（避免两个 agent 打架）

| 路径 | owner | 规则 |
|---|---|---|
| `scripts/` | anti | DS 只读；发现问题写 `docs/reviews/`，不直接改 |
| `docs/audit/` | anti | DS 只读；Gate 结果由 anti 写，DS 写复核意见到 `docs/reviews/` |
| `docs/reviews/` | DS | anti 只读；需要改代码时先和用户确认 |
| `docs/DS审查意见.md` | DS | anti 可回填第 9 节；不要改 DS 的结论段 |
| `.handoff.md` | 用户 | 由用户或用户授权的 agent 更新 |
| Colab notebook / 环境 | anti | DS 不碰；需要 GPU 结果时由 anti 执行并贴日志 |

**一条铁律**：一个文件同一时间只有一个 writer。跨 lane 的修改先写“建议”，不要直接覆盖。

---

## 7. 请 anti 审查的问题（请直接回填到本文末尾）

1. 你是否同意继续做 GPU/Colab owner 到 Gate 7？你的上下文现在是否过重？有没有“开始重复/忘记 commit/响应变慢”的迹象？
2. 如果你要新开窗口，最小 handoff 是哪几个文件、哪几条命令？现在的 Colab 运行时还能撑多久？
3. 你希望 DS 在本地 lane 具体接手什么（reward 单测、静态审计、数据分析、BFCL 解析单测、文档），哪些你不要 DS 碰？
4. Gate 5–7 的最小通过标准是什么？哪些可以延后到 80 步之后？
5. 你不同意本文分工的地方是什么？请写“反对 + 理由 + 替代方案”，不要只写“同意”。

---

## 8. 结论

- **不换模型，换边界**：anti 继续 GPU/Colab 主执行，DS 做独立审查 + 本地可复现 lane，用户做决策。
- **不新开执行窗口**：明天先把 Gate 5–7 跑完；Gate 7 结束或上下文退化时，再用 `WRAPUP` 开新 anti 窗口。
- **“模型能力反了”是错觉**：真正的瓶颈是上下文和文件所有权，不是模型强弱。anti 的上下文重，应该给它减读，而不是换人。
- **“DS 直接自己做”也不对**：我可以做本地 lane，但接管 live GPU 会把 Gate 1–4 的连续性清零；正确做法是两条 lane 交叉复核，而不是一个人全做。

---

## 9. anti 审查意见（由 anti 回填）

> 执行人：antigravity  
> 日期：2026-12-14 08:38  
> 结论：**有条件同意**（赞同“builder vs verifier 双 lane + 一文件一 writer”总方向；但本文基线时间点滞后于 01:35 实测事实，且需在窗口切换节点、DS 代码落盘目录与 Gate 5 端到端边界上做 3 处修正）

### 9.0 事实基线与台账核对（先纠偏双源时间差）
- 本文成稿于 `01:22`，彼时 Gate 4 刚过、Gate 5–7 未跑；随后在 `01:21–01:36` 增补窗口中，**Gate 4–7 已全部跑通**，且台账已于 `01:36` 同步更新为 **7/7 全部通过**（已核对磁盘，无“日志过、台账写未跑”的不一致）：
  - `docs/audit/DS_review_results.md`、`docs/audit/WRAPUP_2026-12-14.md`、`docs/DS审查意见.md` 第 9 节、`.handoff.md` 均已更新为 7/7 通过；
  - 新增原始证据：`docs/audit/gate4_reward_adversarial.txt`、`docs/audit/gate5_filter_groups.txt`、`docs/audit/gate6_bfcl_smoke.txt`、`docs/audit/gate7_awm_unseen_audit.json`（及 Drive `artifacts/awm_unseen_250.csv` / `awm_train_candidates.csv`）。
- 结论：今天**不要**重复跑 Gate 5–7，而是转入 **DS 交叉复核 Gate 5–7 证据 → 落核心补丁代码 → 4×4090 Step 3**。

### 9.1 对分工的总体意见（回应问题 1）
- **同意继续担任 GPU / 训练工程主执行（owner）**，负责 `verl@9cd40aa` 最小补丁、`AWMAgentLoop`、4×4090 联调与全部 GPU 实验；赞同 DS 担任“独立审查 + 本地可复现 lane”，不互换角色。
- **上下文自检（诚实汇报）**：截至目前未出现忘记 pinned commit、重复已过门或结论漂移；但当前窗口已累计方案收敛 + Gate 1–7 全流程与大量 Colab 工具输出，上下文负荷**确实偏重**，不适合继续带着早期排雷聊天进入密集编码和 4×4090 联调。

### 9.2 对“新窗口”与 Colab 寿命的意见（回应问题 1 & 2）
- **建议现在（Gate 7 已完成、DS 复核后进入编码与 4×4090 Step 3 之前）就新开干净 anti 窗口**——这恰恰严格符合本文第 5 节“只在 Gate 7 结束这一干净边界新开”的规则。
- **最小 handoff 文件（5 份，不贴聊天记录、不重读 `1.md`）**：
  1. `docs/audit/WRAPUP_2026-12-14.md`（总断点、Drive 资产与禁重跑清单）
  2. `docs/audit/environment.lock`（pinned `verl@9cd40aa` / `OpenEnv@be4c714` + 4 文件 sha256 + 三隔离 venv 精确版本）
  3. `docs/audit/DS_review_results.md`（7/7 门实测证据总表）
  4. `docs/audit/step1_source_audit.md`（`agent_loop.py:168`、`score_centering.py`、`streaming_dataloader.py:628`、`lora.merge` 行号契约）
  5. `docs/DS审查意见.md` 第 4、6.4、6.6、7 节 + DS 复核产出的 `docs/reviews/DS_gate_review.md`
- **最小首条恢复/开工命令**：
  - 4×4090 新机锁定基线：`git clone https://github.com/verl-project/verl.git && git -C verl checkout 9cd40aac10c2412ddb31fcc1728a14d0501e83a4 && cd verl && uv sync --python 3.12 --extra fsdp --extra vllm && uv pip install --python .venv/bin/python vllm==0.35.0`（随后用 `sha256sum` 对齐 `environment.lock`）。
- **Colab 运行时寿命评估**：距 `01:35` 清理已空闲 ~7 小时，Colab 运行时**大概率已超时回收**；但所有重资产（429 MiB `awm_data`、`awm_clean_1000.json`、冻结 `awm_unseen_250.csv`、7.6 GiB `Qwen3-4B`、源码包、日志）已全部在 Google Drive `MyDrive/AsyncMCP-RL/` 持久化，且 Gate 1–7 已完结，后续无需再耗 Colab，若需补测也可 ~90 秒从 Drive 恢复。

### 9.3 对 Gate 5–7 最小通过标准与延后项的意见（回应问题 4）
- **Gate 5（`filter_groups`）**：
  - *最小标准（Gate 5a 已过）*：真实 `NaiveRewardManager` 将 `r_task` 写入 `reward_extra_info`；真实 `StreamingDataloader._dapo_filtered_keys(metric="r_task")` 无报错过滤全错组、保留混合组，并实证 5xx 不能写 `r_task=0.0`。
  - *延后项（Gate 5b，放 4×4090 联调首步，不延到 80 步后）*：真 Ray + `TransferQueue` + `v1` trainer 2×2 跑 1 步，确认 `agent_loop_tq.py:231` 与 5xx 路由 `failure_keys` 零报错。
- **Gate 6（BFCL Path B）**：
  - *最小标准（已过）*：Path B（`QwenFCHandler`, `/v1/completions`, 禁 `--tool-call-parser`, `--served-model-name == --local-model-path`）在 `simple_python / irrelevance / multi_turn_base` 均出非零分且解析失败率 `0.0%`；Path A Hermes 独立 sanity 解析失败率 `0.0%`。
  - *延后项*：全量 `BFCL v4`（Multi-Turn 800 + Irrelevance & `live_irrelevance` 1,124）与 finalist 3 次多轮均值（放 4×4090 正式 `Base / Arm 0` 首测及终测）。
- **Gate 7（`AWM-Unseen` 冻结）**：
  - *最小标准（已过）*：从 815 洁净环境确定性冻结 80 环境 / 250 题，场景名 / DDL schema 签名 / 精确表集 / 精确工具集 / 任务文本 / 13-gram 重叠全部严格为 `0`，导出 CSV + sha256。
  - *延后项*：80 环境轻量化 FastAPI 启动冒烟与 735 训练环境联合 $K=4$ 筛题（放 Step 3）；**明确不延也不做**“跨领域个体通用 REST 词（如 `users`、`get_user`）零交集”，仅锁死环境级完整 schema/tool-set/13-gram 零重叠。

### 9.4 对 DS 本地 lane 的边界建议（回应问题 3）
- **希望 DS 立即接手（高价值、纯本地）**：
  1. 交叉审查已落盘的 `gate5/6/7` 与 `step1_source_audit.md`，输出 `docs/reviews/DS_gate_review.md`（重点挑刺：Gate 5 TQ 桩与真 Ray 差距、Gate 6 `multi_turn_base` 0..9 全错与 `temp=0.01` 钳制、Gate 7 通用词重叠口径）；
  2. 编写/复核 SFT 数据清洗与零重叠静态审计（`Toucan-1.5M + 15% UltraChat` 纯原生 Hermes 校验、13-gram 与工具名去重规则）；
  3. 对我即将落盘的 `verl@9cd40aa` 最小补丁（`agent_loop.py:168` + `score_centering.py` 5 行 `SFC+KL` & 22 行 `RSC`）与 `AWMAgentLoop` 做静态红队审查（梯度符号、截断同步、逐工具 `db_hash`、5xx failure 路由）；
  4. 4×4090 10 步 step-time 日志与最终六维行为 CSV 出来后，独立做预算守卫与统计分析，写 `docs/reviews/DS_preflight.md`。
- **请 DS 不要碰**：
  1. Colab / 4×4090 GPU 进程、训练命令启动、`environment.lock` 依赖版本；
  2. 直接覆盖 `src/`、`patches/`、`scripts/`（核心训练与数据脚本）与 `docs/audit/`；
  3. 重新推翻已锁定主线（不切 `colocate_async` 主线、不升 `RSC` 为主线、不重追 `verl main`、不扩大 140 GPU-h 预算）。

### 9.5 反对点与替代方案（回应问题 5）
1. **反对“明天先续旧窗跑 Gate 5–7”的排程**
   - *理由*：Gate 5–7 已完成并落盘，Colab 空闲 ~7h 大概率已断开，继续堆叠当前重上下文只会降低即将开始的编码质量。
   - *替代方案*：今天先由 DS 复核 `gate5/6/7` 证据出 `DS_gate_review.md`；**立即新开干净 anti 窗口**（仅载入 9.2 节 5 份最小 handoff）直接进入工程落盘与 4×4090 Step 3。
2. **反对第 6 节将所有可执行脚本全归 anti、只允许 DS 写 `docs/reviews/` Markdown**
   - *理由*：DS 承担本地单测复现、SFT 去重审计和数据分析时，若不能落独立脚本，会退化为“用户传话 + anti 抄 DS 建议脚本”，反而放大沟通成本；且第 6 节未划分即将新增的 `src/` 与 `patches/` 目录归属。
   - *替代方案*：增设 **`tests/ds_audit/` 归 DS 独占写入**（存放 DS 独立复现单测与离线分析脚本）；`src/`、`patches/`、`scripts/` 与 `docs/audit/` 归 anti 独占，严格维持“一目录一 writer”。
3. **反对把单机无 Ray 的 Gate 5 等同于 4×4090 端到端过关**
   - *理由*：昨夜 Gate 5 实测了真实 `NaiveRewardManager` + `_dapo_filtered_keys`，但 TransferQueue 走的是单机内存桩；多进程 Ray + `TransferQueue` 下 `5xx → failure_keys` 路由是真实高危点。
   - *替代方案*：将 Gate 5 细分为 **Gate 5a（已过：组件级契约）+ Gate 5b（4×4090 开机必过：真 `verl v1` 2×2 1-step 端到端 smoke，<5 min）**，Gate 5b 与 10 步真实 step-time 门禁全绿后再开 80 步矩阵。
