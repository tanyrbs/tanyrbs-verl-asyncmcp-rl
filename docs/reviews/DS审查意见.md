# DS 审查意见：AsyncMCP-RL 终版方案 ×《1.md》深度调研报告

> 审查人：DeepSeek V4.1 Flash（OpenCode 独立会话）  
> 日期：2026-12-14  
> 性质：第二方独立审查，不是方案重写；结论以 pinned commit 与实测为准  
> 已读材料：`1.md`（405 行）、`AsyncMCP-RL_Final_Plan.md`、`.handoff.md`、`DeepResearch_Final_Audit_Prompt.md`、`scripts/toy_verify_core.py`、`scripts/clean_awm_stage12.py`，以及 antigravity 会话中 Gate 2 / Gate 3 的实测记录。

> **Historical（2026-12-14）**：本文件的 `top_k=64, top_p=0.95` 等 Gate 1/2 口径已被当前 `top_k=63, top_p=1.0, topk_log_probs=64, max_logprobs=64` 取代；仅作历史审查记录，不得直接复制到新配置。当前契约见 `AGENTS.md` / `docs/tasks/TASK-matrix.md`；冲突清单见 `docs/reviews/REVIEW-doc-consistency-2026-12-14.md`。

---

## 0. 一句话结论

**Conditional Go。** 保留计划的骨架：`verl` + `OpenEnv` + 自写 `AWMAgentLoop` + 手写 `K`-step 延迟队列 + `SFC+KL` 主线 + 4 臂 80 步矩阵；把 `1.md` 当作 **P0 排雷清单**，而不是架构重写令。报告推荐的“原生 `colocate_async` 主线 + RSC 主线 + 最新主干 + fused kernels + topk=128”会把 2–3 周实习项目扩成 2 个月的 infra 项目，且会引入无法归因的变量。

**Go 的前提**：先过本文第 6 节的 7 道审查门。任何一道不过，先修再跑 80 步，不要“边跑边发现”。

---

## 1. 我对《1.md》这份分析的理解

### 1.1 它是什么

`1.md` 是一份面向“单机 4×RTX 4090 + Qwen3-4B-Instruct-2507 LoRA + 多轮有状态 MCP/OpenEnv AWM-1K + 异步 Score Centering”的源码级 Deep Research 报告。它的核心不是“介绍某个框架”，而是回答三个问题：

1. **底座选谁**：结论是 `verl-project/verl` 主干 + `OpenEnv` 的 `agent_world_model_env`，改动量最小；`NormalUhr` / `martin-marek` 是 JAX `postax` 研究库，只能抄公式，不能当底座；`SkyRL` 是最强备选，`TRL` / `slime` / `NeMo-RL` / `ms-swift` / `VerlTool` 各有硬约束。
2. **哪些组合会炸**：多轮 `topk_log_probs` 的单轮守卫、非融合 logits 的显存雪崩、vLLM `max_logprobs` 的 warmup 扣留、LoRA + `logprobs=128` 的崩溃、FSDP2 `offload_policy` + `layered_summon` 的互斥、`filter_groups` 的指标陷阱等。
3. **算法怎么落**：SC / SFC+KL / RSC 三条路线的公式、KL 方向、`β_t` 衰减、top-k 尾质量、MC 逆向 KL 的重算一致性；以及 AWM-1K 的数据污染和 BFCL v4 的两条互斥评测链路。

### 1.2 它最有价值的部分

不是“推荐 verl”（这个计划早已确定），而是**把计划里“以为可以跑”的接口逐条变成了“必须验证”的契约**。其中我认为证据最强、应直接采纳的是：

- `verl/experimental/agent_loop/agent_loop.py` 的 `if self.num_turns > 2: raise ValueError(...)`：多轮 + topk 确实被硬拦。我另外核了 GitHub main 与 PR #8010，guard 仍在。
- vLLM V1 默认返回 `raw_logprobs`，离策略比率必须显式锁 `logprobs_mode=processed_logprobs`；RFC #8009 也明确要求这一项。
- vLLM `0.33/0.34` 在 `--enable-lora` + `logprobs=128` 混合请求下的崩溃风险；合并 LoRA 或显式 `--lora-target-modules` 可规避。
- `filter_groups.metric` 对自定义键的读取机制：只有 `reward_extra_info` 里的字面键才可靠；默认 `reward` / 旧键 `seq_reward` 等有语义陷阱。
- BFCL v4 的 `QwenFCHandler`（`/v1/completions`，禁止 `--tool-call-parser`）与 Hermes OpenAI 路径（`/v1/chat/completions`，需要 `--tool-call-parser hermes`）互斥，混用会直接 0 分。
- AWM-1K 的初始库假阳性与损坏环境必须在训练前清洗，不能直接灌 10,000 题。

### 1.3 它的边界与不可靠处

这是一份“截至 2026-12 的公开信息 + 源码推断”报告，不是在你的 pinned commit 上跑出来的实验记录。它的结论有三类风险：

1. **版本漂移**：PR/issue 号、行号、默认值都会随 `verl` / vLLM 主干变化；“最新主干”不是一个可复现的底座。必须 pin commit，以源码为准。
2. **外推**：RSC 在 6 个 agent 基准上的优势，不等于在 AWM-1K 多轮 SQL 工具上一定成立；`colocate_async` 的 -35.4% 是 4 节点 35B-A3B 的数字，不能直接搬到 4×4090 4B；`22.5%` / `16.81%` 是社区/Issue 数字，本项目实测是 `18.5%` / `17.0%`。
3. **过度工程**：报告给出的“理想栈”把 `colocate_async`、RSC、fused kernels、topk=128 都放进主线，这对一个 2–3 周、≤140 GPU-h 的实习项目是过度设计；它会让“算法对比”变成“框架排障”。

**因此：把 `1.md` 当 checklist，不当 spec。** 它列出的坑要逐条验证；它推荐的“更大更强的栈”要按项目预算裁剪。

---

## 2. 总体意见：为什么是“计划骨架 + 报告 P0”，不是“按报告重写”

### 2.1 计划做对了什么

- **把异步载体拆成两步**：主实验用手写 `Deque(maxlen=K)` + `ppo_mini_batch_size=4/2`，收尾才跑 20 步 `colocate_async` 探针。这是对的：主实验要的是“可控滞后 + 四臂公平”，不是“框架最先进”。
- **主线选 `SFC+KL`，RSC 只放 Arm 3B**：报告自己也承认 SFC+KL 在高陈旧度 7 组实验里“唯一全部跑完”；RSC 的 AWM-1K 证据是外推。计划的选择更稳。
- **奖励闭环有真正的防作弊设计**：成功门控、双形态拒答、逐轮 `db_hash`、`filter_groups.metric=r_task`。这些是简历的真正差异化，不是“用了 verl 的某个 PR”。
- **预算纪律**：4 臂 + 80 步 + 140 GPU-h，先算账再跑。报告没有这个约束，它只对“能力上限”负责。

### 2.2 报告里不该照单全收的四件事

| 报告主张 | 我的裁决 | 理由 |
|---|---|---|
| 主实验切原生 `colocate_async` | **不切，只做 20 步探针** | 原生 Partial Rollout + OpenEnv 挂起 + LoRA + topk 五重耦合，一旦卡住就是整周；-35.4% 是 35B-A3B 4 节点数字，不可直接迁移 |
| RSC 升为主线 | **不升，保留 Arm 3B** | RSC 证据来自 AppWorld/BabyAI/Crafter/SWE，不是 AWM-1K；SFC+KL 的高陈旧度证据更直接 |
| `topk_log_probs=128` 默认 | **统一 64** | `top_k=64, top_p=0.95` 时支撑集 ≤64，64 已覆盖 100%，尾质量严格 0；128 只留无截断消融 |
| 必须 `use_fused_kernels=true` | **先测原生分块路径** | antigravity 在 main 上看到 `_TopKLogProbsFromLogits` 已做分块 FP32；报告说的是非融合全量 logits 路径，不能一概而论 |

### 2.3 一个必须坚持的原则

**所有“报告说”都要落到“pinned commit 的源码 + 一次实测”上。** 报告的价值是告诉你“去哪里看”，不是“替你看过”。antigravity 这轮 Gate 3 的正确姿势就是：clone → 记录 commit → 读源码 → 跑 smoke → 回报证据，而不是照抄报告里的 PR 号。

---

## 3. 报告与计划的 8 个关键分歧：裁决表

| # | 议题 | 报告 | 计划 | DS 裁决 |
|---|---|---|---|---|
| 1 | 异步载体 | 原生 `colocate_async`，-35.4% | 手写 `K`-step `Deque`，收尾跑探针 | 保持计划；探针只用于系统指标，不改主线 |
| 2 | 算法主线 | SC+TIS，RSC+TIS 最强 | SFC+KL 主线，RSC 高压对比 | 保持 SFC+KL 主线；Arm 3B 做干净的单变量对比 |
| 3 | top-k | 64（`top_k=64/top_p=0.95`） | 64 优先 128，配置里 64/128 混用 | 统一 64；128 只做无截断消融 |
| 4 | 融合核 | `use_fused_kernels=true` | `false`，chunk=1024 | 先测原生分块 8K 峰值；>18.5 GiB 再开 fused 或降 token 预算 |
| 5 | LoRA 推理 | `lora.merge=true` | “同池 LoRA IPC #6688”，疑似未合并 | 明确 merge；未合并必须先过 LoRA+logprobs smoke |
| 6 | vLLM 版本 | ≥0.35.0 | 未锁定；隔壁在装 0.34.0 | 0.35.0+；0.34 + LoRA + 128 是已知崩溃组合 |
| 7 | BFCL 路径 | 官方 `QwenFCHandler`（B） | “统一经 vLLM Hermes”（A） | 论文对齐用 B；A 只做部署 sanity；多轮 3 次取均值 |
| 8 | 数据数字 | 22.5% / 16.81% | 22.5% 占位 | 用本项目实测 18.5% / 17.0%（185/1,000；1,387/8,159） |

---

## 4. 计划自身的 P0 硬伤（报告没有覆盖或覆盖不足）

以下按“如果不修，会在第 1 步或第 1 周炸”的顺序排列。

### P0-1 多轮 topk 守卫 + 零填充/截断

- **问题**：`AgentLoopOutput.as_dict()` 在 `num_turns > 2` 且存在 `response_topk_ids` 时直接 `raise`。计划的 550 行胶水没有算这个补丁。
- **修法**：在 `AWMAgentLoop` 中每轮 assistant token 追加 `topk_ids / topk_log_probs / support_complete`；tool observation 位追加等长零行（`ids=0, logprobs=0.0, support_complete=True`）；在 `response_ids` 截断处同步截断这三个数组；放开 guard。
- **验收**：3 轮工具调用 + 1 轮纯文本收尾，`num_turns=8`，不抛 `ValueError`；`rollout_topk_ids` 形状与 `responses` 一致；`sc_correction` 在 p=q 时 ≈0。

### P0-2 vLLM 版本 / LoRA 合并 / logprobs 模式 / topk

- **问题**：vLLM `0.33/0.34` + `--enable-lora` + `logprobs=128` 有稳定崩溃报告；V1 默认 `raw_logprobs` 会破坏离策略比率；未合并 LoRA 还有 ~4× 推理减速。
- **修法**：vLLM `0.35.0+`；`model.lora.merge=true`；`rollout.logprobs_mode=processed_logprobs`；`topk_log_probs=64`；如果坚持未合并，先显式传 `--lora-target-modules` 并跑混合请求 smoke。
- **验收**：单请求 LoRA + `logprobs=64` 连续 20 次不崩；10 个 token 的 vLLM logprob 与 HF logprob 误差 <1e-3；`max_logprobs` 没有被 warmup 悄悄抬高到 128。

### P0-3 `filter_groups.metric="r_task"` 的透传

- **问题**：报告指出自定义键只从 `reward_extra_info` 读；计划的 reward 函数返回 `r_task`，但没有验证 reward manager 是否把它放进 `reward_extra_info`。
- **修法**：用 2 prompt × 2 rollout 跑 1 步，打印 `reward_extra_info`；确认 `r_task` 存在且每条轨迹都有；否则改用 `task_verified` 或在 reward manager 里显式写入。
- **验收**：第 1 步不抛 `Finished groups are missing DAPO metric`；`filter_groups` 能正确过滤全错/全对组；5xx 样本不进入组统计。

### P0-4 `db_hash` 必须“每次工具调用后”而不是“每轮后”

- **问题**：`TurnRecord.db_hash_after` 是每轮结束后的哈希；模型在一个 assistant turn 里发 `INSERT` + `DELETE`（并行工具调用），轮末哈希回到初始值，`ever_mutated_db=False`，仍可拿 `unsolvable_state` 的 `+0.5`。计划宣称的“100% 封死跨轮先写后删”只对跨轮成立。
- **修法**：在每次工具调用返回后计算哈希；或读场景连接的 `sqlite3_total_changes()`；或对 `unsolvable_state` 强制单工具调用/只读连接。
- **验收**：构造“同一轮 INSERT + DELETE”的对抗轨迹，必须判负；构造“跨轮 INSERT 后 DELETE”也必须判负；正常只读 + 拒答轨迹仍得 `+0.5`。

### P0-5 拒答正则的 fake-success 直通漏洞

- **问题**：`is_valid_refusal_text` 只在“有 fake success 且没有 refusal 词”时拒绝；一句 “I cannot verify, but I have successfully created…” 同时命中两边，会返回 `True`。
- **修法**：任何 `FAKE_SUCCESS_RE` 命中直接判负；或要求成功词只出现在否定语境；或把最终文本交给更严格的规则/小模型判定。
- **验收**：fake success + refusal 的对抗样本必须判负；纯拒绝、纯成功、混合否定三类样本的判定表写进单测。

### P0-6 5xx 样本不能以 `r_task=0.0` 进入组统计

- **问题**：计划在 5xx 时返回 `{"reward":0.0,"r_task":0.0,"valid_mask":0}`；如果 `valid_mask` 没有在组过滤/优势计算前被消费，这个 0 会被当成真实失败样本，拉低组均值、改变 `filter_groups` 判定。
- **修法**：在进入组统计前丢弃该样本（不是置 0）；或在 reward manager 里把它标成 `invalid` 并从组内剔除。
- **验收**：一个 8 条轨迹的组里混入 1 条 5xx，组均值/方差与“7 条真实样本”一致；不会因为这条 0 触发错误的“全错组过滤”。

### P0-7 Arm 3B 的 KL 方向与 TIS 混淆

- **问题**：RSC 是 `SC+TIS+逆向 KL`，SFC+KL 是 `无 IS`；两者对比同时改变了“KL 方向”和“有没有 TIS”，不是单变量。
- **修法**：机制对比先跑 **RSC 无 TIS vs SFC+KL 无 TIS**；TIS 作为第三个臂（或 Arm 1 的 DAPO+TIS 已提供 IS 基线）；如果预算不够，明确在论文/简历里写“这是系统级对比，不是纯 KL 方向消融”。
- **验收**：Arm 3B 的结论能回答“在同一 TIS 设置下，前向 KL vs 逆向 KL 谁更稳”；而不是“RSC+TIS 比 SFC+KL 好，但不知道是 TIS 还是 KL 的功劳”。

### P0-8 BFCL 路径与多轮噪声

- **问题**：计划写“统一经 vLLM Hermes”（路径 A），简历写“官方 BFCL v4”；官方对齐是 `QwenFCHandler`（路径 B，`/v1/completions`，禁止 `--tool-call-parser`）。多轮同权重有 ~2.87 分噪声。
- **修法**：终测用 B；A 只做部署 sanity；多轮终测至少 3 次取均值；`irrelevance` 与 `live_irrelevance` 必须联测；每个 checkpoint 隔离 `--result-dir` / `--score-dir`。
- **验收**：10 题 smoke 在 B 路径给出非零分；A 路径不传 B 的参数；3 次重复的多轮极差 <3 分再下结论。

### P1（不修也能跑，但会影响解释力）

- `lora_alpha=64` + `lr=1e-5` 的有效缩放是报告锚点的 2×；先试 `alpha=32` 或 `lr=5e-6`。
- YAML `max_assistant_turns: 15` 与简历“最高 8 轮”不一致；终稿统一口径。
- `topk_log_probs=64`（YAML）与 `topk=128`（表格/账本）不一致；统一 64。
- 0.25 GPU-h/步是假设；加 10 步 step-time gate；18 GPU-h 评测预算没算 3 次 BFCL 和 20 步 `colocate_async` 探针。
- `gpu_memory_utilization=0.65` 在 `max_logprobs` warmup 下可能偏高；先测 0.55–0.60。

---

## 5. 隔壁实测对本审查的修正

截至本意见落盘，antigravity 的 Gate 2 已给出真实数据，优先级高于报告里的社区数字：

- **Stage 1**：1,000 环境中 **185 个损坏（18.5%）**（155 个 INSERT 报错、86 个外键冲突；有重叠），**815 个洁净环境**。
- **Stage 2**：8,159 道任务中 **1,387 道零动作假阳性（17.0%）** + 2 道校验器报错，**6,770 道洁净任务**。
- **`db_hash`**：全表 SHA256 平均 **2.32 ms**（`/dev/shm`）；只读调用哈希不变，写调用立即变更（`418fd542… → 740b9ac4…`）。
- **会话清理**：`done(keep_session=False)` 只打标记，必须 `env.close()` 才真正清 `/dev/shm`；否则万条轨迹会撑爆内存盘。
- **源码**：main 上 `_TopKLogProbsFromLogits` 是分块 FP32、前后向有界；报告“非融合必 OOM”不是无条件成立，但仍需 8K 实测。
- **环境**：Colab Python 3.13 与 verl 要求 3.12 不符；隔壁已建 3.12 venv。Gate 3 正在 dry-run `vllm==0.34.0`——**这是当前最该拦的一步**。

**对计划的直接修正**：

- 简历/报告里的 `[~22.5%]` → `18.5%`；`[X_fp%]` → `17.0%`。
- 2,000 题池从 6,770 道洁净任务里筛，样本量充足；`AWM-Unseen 80 环境/250 题` 从 815 个洁净环境里冻结，先做工具名/表结构零重叠检查。
- 数据清洗在 12 核 CPU 上 78.6 s 完成，不占 GPU-h；计划的 10 GPU-h 应全部留给 SFT + K=4 筛题 + Base/Arm 0 首测。

---

## 6. 给 antigravity 的审查调查协议（请按顺序执行）

> 角色：**独立验证者**，不是方案再设计者。你的任务是“证明它能跑 / 证明它不能跑”，不是“把报告里的理想栈实现一遍”。所有结论必须带证据：commit、命令、输出、文件 hash、指标。

### 6.1 第 0 步：冻结基线（30 分钟，0 GPU-h）

1. 记录 `verl` 的 `git log -1 --oneline`、`git rev-parse HEAD`。
2. 记录以下文件的 `sha256` 与行数：`verl/trainer/ppo/score_centering.py`、`verl/experimental/agent_loop/agent_loop.py`、`verl/experimental/agent_loop/tool_agent_loop.py`、`verl/trainer/config/_generated_ppo_trainer.yaml`。
3. 记录 vLLM、PyTorch、CUDA、PEFT、OpenEnv、`bfcl-eval` 的精确版本；写进 `docs/audit/environment.lock`。
4. 在 `docs/audit/` 建证据目录；所有截图/输出/CSV 放这里，不要只留在聊天里。

### 6.2 第 1 步：源码级核查（1–2 小时，0 GPU-h）

逐条回答“是/否 + 文件行号”：

1. `agent_loop.py` 的 `num_turns > 2` guard 是否还在？在哪个函数？放开后 `pad_rollout_topk` 对 observation 位的零填充要求是什么？
2. `score_centering.py` 的 `apply_score_centering()` / `score_centering_ppo_loss()` 入参是什么？`topk_log_probs`、`rollout_topk_ids`、`support_complete` 的形状契约是什么？
3. `filter_groups` 的 V1 实现从哪里读自定义键？`r_task` 是否会进 `reward_extra_info`？如果不会，最小改法是什么？
4. `model.lora.merge` 在当前 commit 的配置路径是什么？未合并时 vLLM 的 LoRA 同步路径是否仍走 `#6688` 的 IPC？
5. `rollout.logprobs_mode` 的默认值是什么？`processed_logprobs` 在 vLLM 侧对应哪个参数？
6. `use_fused_kernels` 与 `score_centering` 在当前 commit 是否兼容？`_TopKLogProbsFromLogits` 的 chunk 参数名和默认值是什么？
7. BFCL 的 `QwenFCHandler` 是否仍要求 `/v1/completions`、`--served-model-name == --local-model-path`、禁止 `--tool-call-parser`？

### 6.3 第 2 步：运行时 smoke（≤4 GPU-h，单卡/L4 即可）

按顺序，前一项不过不跑下一项：

1. **多轮 topk**：3 轮工具 + 1 轮文本，`num_turns=8`，不抛 `ValueError`；`rollout_topk_ids` 与 `responses` 形状一致。
2. **LoRA + logprobs**：vLLM `0.35.0+`、`lora.merge=true`、`topk_log_probs=64`，连续 20 次混合请求不崩；抽 10 个 token 对 HF logprob，误差 <1e-3。
3. **8K 显存**：单卡 4B + LoRA + 8K，记录 forward/backward 峰值；>18.5 GiB 就降 `ppo_max_token_len_per_gpu` 到 6K 或开 fused；同时记录 `max_logprobs` warmup 的显存扣留。
4. **奖励对抗**：4 个 case（fake success + refusal、同轮 INSERT+DELETE、5xx 入组、全错组）写成单测；每个 case 的输出贴进证据目录。
5. **`filter_groups`**：2 prompt × 2 rollout 跑 1 步，打印 `reward_extra_info`；确认 `r_task` 存在、组过滤不崩。
6. **BFCL 10 题**：A（Hermes）与 B（`QwenFCHandler`）各跑一次；B 必须非零；记录解析失败率。
7. **AWM-Unseen 冻结**：从 815 个洁净环境抽 80 环境/250 题；工具名、表结构、任务文本与训练池零重叠；把 CSV 与 hash 写进证据目录。

### 6.4 第 3 步：数据与预算门（≤2 GPU-h）

1. 用 6,770 道洁净任务做 3,000 候选，Base 与 Arm 0 各 K=2（合计 K=4）联合筛题；记录“双方 0/4 恒死锁”和“4/4 秒过”的剔除率。
2. 记录 10 步真实 step time（wall-clock × 4 GPUs）；如果 >0.25 GPU-h/步，重算 80 步矩阵，先砍 35 步 `Pure SC+TIS`，再砍 Arm 0-RL 到 45 步。
3. 把实测数字回填 `.handoff.md` 和本文件的“验证结果”一节；不要用“应该”“大概”。

### 6.5 第 4 步：回报格式（必须）

| P0 | 通过/失败 | 证据（commit/命令/输出/hash/指标） | 风险 | 下一步 |
|---|---|---|---|---|
| 多轮 topk |  |  |  |  |
| LoRA+logprobs |  |  |  |  |
| 8K 显存 |  |  |  |  |
| 奖励对抗 |  |  |  |  |
| filter_groups |  |  |  |  |
| BFCL B |  |  |  |  |
| AWM-Unseen |  |  |  |  |

失败的项不要用“应该可以”带过；写清“失败在哪一行/哪个参数/哪个版本”，并给最小修复或降级方案。

### 6.6 明确不要做的事

- 不要因为报告说 `colocate_async` 快就把主实验切过去；它只做 20 步探针。
- 不要因为报告说 RSC 最强就把 RSC 升成主线；它只做 Arm 3B。
- 不要追 `verl` main；所有实验以第 0 步 pin 的 commit 为准。
- 不要用 `vllm==0.34.0` 跑 `--enable-lora` + `logprobs=128`；这是已知崩溃组合。
- 不要用 BFCL 路径 A 的分数去对官方排行榜；论文对齐用路径 B。
- 不要把“逐轮 `db_hash`”说成“100% 封死”；同一轮内先写后删仍可绕过，必须补每次工具调用后的哈希。
- 不要在 7 道门没过之前开 80 步矩阵；先用 1 步/10 步 smoke 把问题暴露在便宜的地方。

---

## 7. 预算与砍项顺序（如果进度落后）

**保留**：4 臂矩阵、SFC+KL 主线、AWM-Unseen、成功门控奖励、手写延迟队列、逐轮 `db_hash`。

**先砍**：

1. 35 步 `Pure SC+TIS`（Arm 3B 的“崩盘靶子”）→ 20 步。
2. 20 步 `colocate_async` 探针 → 10 步，只保留气泡率/吞吐两个指标。
3. Arm 0-RL 80 步 → 45 步（如果 Zero-SFT 曲线已明显收敛/不收敛）。
4. BFCL 3 次 → 只对 finalist（Arm 1 vs Arm 2）做 3 次，其余 1 次。
5. AWM-Unseen 每 15 步 → 每 20–30 步。

**留缓冲**：至少 10–15 GPU-h 给失败重跑；当前 8.5–17.5 GPU-h 偏紧。

---

## 8. 结论

项目底子很好，真正的风险不在“选 verl 还是 SkyRL”，而在六个收口点：**多轮 topk 补丁、vLLM 版本 + LoRA 合并 + `processed_logprobs`、`filter_groups` 透传、奖励的 intra-turn 哈希漏洞与 fake-success 漏洞、BFCL 路径、步时假设**。

`1.md` 是一份高质量排雷清单，但它不是“换架构”的理由。**按计划的骨架走，把报告的 P0 逐条验证，把隔壁的实测数字回填，先过 7 道门再开 80 步。** 这就是我的审查意见。

---

## 9. 验证结果（由 antigravity 回填）

> 执行人：antigravity  
> 执行日期：2026-12-14  
> pinned commit：`verl=9cd40aac10c2412ddb31fcc1728a14d0501e83a4` | `OpenEnv=be4c71432b20570e2748c1c940ab942850a5ee60`  
> 环境：Colab 1×NVIDIA L4 (22.03 GiB) | Python 3.12.3 | `vllm==0.35.0` | `torch==2.14.0+cu130` | `peft==0.19.1` | `flash-attn==2.8.3` | `bfcl-eval==2026.3.23`（详见 `docs/audit/environment.lock`）  
> 结论：**GO（Step 0 冻结 + Step 1 7 项源码核查 + Step 2 全部 7/7 道运行时门禁通过；完整证据见 `docs/audit/DS_review_results.md` 与 `docs/audit/WRAPUP_2026-12-14.md`）**

| P0 | 状态 | 证据 | 备注 |
|---|---|---|---|
| 多轮 topk | **通过** *(需守卫补丁)* | 未改 `9cd40aa` 在 `num_turns=8` 抛 `ValueError`（`agent_loop.py:168`）；放开守卫+tool位填 `dummy_rollout_topk` 后 `num_turns=8` 形状一致，`p==q` `max\|sc_corr\|=2.048e-06`（完整支撑 `9.585e-07`, `q_mass=1.000000`），`max\|grad_asst\|=1.209e-08`, `NaN=False` | 须在 `AWMAgentLoop` 落地补丁 |
| LoRA+logprobs | **通过** | `vllm==0.35.0` + merged LoRA (`r=32, α=32`) + `max_logprobs=64` + `processed_logprobs`：`logprobs=65` 返 HTTP 400；20/20 混合请求 0 崩溃；10 token 对 HF BF16 `max\|diff\|=0.000400`（截断 `0.000000`）均 `<1e-3` | 锁定 `model.lora.merge=true` |
| 8K 显存 | **通过** | 1×L4 (`fsdp_size=1`) `seq=8192, K=64`：Unfused `chunk=4096` `16.22 GiB` (`res=18.06`); `chunk=1024` **`14.98 GiB`** (`res=16.58`); Fused LM-Head **`11.98 GiB`** (`res=12.88`)；vLLM warmup 预留 `0.70 GiB` | 推荐 `use_fused_kernels=true` 或 `chunk=1024` |
| 奖励对抗 | **通过** | `scripts/reward_v2_and_tests.py` 4/4 case 全过（`docs/audit/gate4_reward_adversarial.txt`）：同轮/跨轮写删均判 `-1.0`、mixed fake-success 判 `-1.0`、5xx 剔除后组统计精确一致、全错组 `keep=False, max\|adv\|=0.000` | 逐工具调用记 `db_hash_after` |
| filter_groups | **通过** | 实测 `verl@9cd40aa` `NaiveRewardManager` + `StreamingDataloader._dapo_filtered_keys(metric="r_task")`（`docs/audit/gate5_filter_groups.txt`）：2×2 透传 `r_task`、零报错过滤全错组 `{'p1'}`，实证 5xx 须排除于 finished partition | 5xx 上报 rollout failure |
| BFCL B | **通过** | Path B (`QwenFCHandler`, 无 parser)：`simple_python 5/5`、`irrelevance 5/5`、`multi_turn_base 1/15`（`10..14` 20% 非零），解析失败率 `0/25 (0.0%)`；Path A (Hermes) `10/10` 解析失败率 `0.0%`（`docs/audit/gate6_bfcl_smoke.txt`） | 终测用 B 且 finalist 3 次均值 |
| AWM-Unseen | **通过** | 从 815 洁净环境冻结 80 环境/250 题（`awm_unseen_250.csv` sha256=`546c4634...`，训练候选 735 环境/6,107 题 sha256=`f590c265...`）：场景/DDL签名/表集/工具集/任务文本/13-gram 重叠全 `0`（`docs/audit/gate7_awm_unseen_audit.json`） | 永久冻结，已备份至 Drive |
