> **⚠️ 权威覆盖声明（2026-12-14）**：本文为前置总体设计蓝图（含奖励/数据/面试故事完整推导）；最新已验收实测数字（`18.5%` 坏库、`17.0%` 假阳性、`topk=64`、`vllm==0.35.0`、`lora.merge=true`）以 `docs/audit/DS_review_results.md` 与 `environment.lock` 为准，最新实验矩阵与三角色协议以 `docs/tasks/TASK-matrix.md`、`OWNERS.md`、`AGENTS.md` 为准。

# AsyncMCP-RL：终版极速落地执行方案与简历产出蓝图

> **版本状态**：最终定稿（已整合全部红队排雷、NormalUhr 实验启示、设计树终局收敛决策与 2026.12 开源底座源码核查）  
> **目标岗位**：大厂 LLM Post-Training（算法 / 数据 / 奖励 / 行为优化）实习（**非** RL Infra 岗位，**非** 顶会全套消融论文）  
> **硬件与硬预算**：单机 **4×RTX 4090 (24 GiB, PCIe 无 NVLink)** | 冲刺周期 **2–3 周** | 物理算力硬红线 **`≤ 140 GPU-h`**（按 `实际墙钟小时 × 4 GPUs` 诚实计账，当前精算 **`~123–132 GPU-h`**）  
> **锁定基座**：`Qwen/Qwen3-4B-Instruct-2507`（纯稠密，36 层，GQA `32Q/8KV`，词表 `151,936`，原生 Hermes Function-Calling 模板）+ `All-Linear LoRA (r=32, α=64)`

---

## 1. 极速开工底座选型排雷（为什么不用 NormalUhr 仓库直接改？）

### 1.1 针对 `NormalUhr/score-function-centering-trainer-generator-kl` 的实测排雷
经核查，[`NormalUhr/score-function-centering-trainer-generator-kl`](https://github.com/NormalUhr/score-function-centering-trainer-generator-kl) 是 fork 自 `martin-marek/score-centering` 的**轻量 JAX 研究代码库（基于 `postax`）**，专为单轮数学题（Countdown / GSM8K）与高滞后理论验证打造：
- **不可作工程底座的原因**：不含 PyTorch / FSDP2 / vLLM / PEFT LoRA，不具备多轮工具交互循环（`ToolAgentLoop`）、TITO 增量分词、MCP/OpenEnv 沙盒桥接与 BFCL 兼容推理栈。在 4×4090 上从零给 JAX `postax` 补齐 LoRA + 多轮 MCP 工具环境反而会导致项目延期烂尾。
- **正确复用姿势（抄精华、不抄壳）**：100% 吸收该仓库与配套博客中经过多模型实证的 **4 项高价值资产**：
  1. **5 行无 IS 的 `SFC+KL (β_t)` 目标函数与陈旧度衰减公式** $\beta_t = \mathbb{1}[e_t \ge 1]\cdot\beta_0/\sqrt{e_t}$；
  2. **Prompt Slice 细切造真实高滞后术**（保持 rollout 16 prompts，将 `ppo_mini_batch_size` 切小至 `4` / 高压 `2`，0 额外采样卡时拉出真实 $a \approx 8\text{–}14$ / $20\text{–}25$）；
  3. **加宽 `topk_log_probs=64/128`（同步放开 vLLM `max_logprobs=128`）+ 监控 `mean(q_tail) < 0.005`**，规避窄 `top-k` 后期尾偏突发崩盘；
  4. **三阶段临床崩盘早期预警看板**（盯紧 `actor/entropy` + `<|im_end|>` 平均概率 + `trainer_generator_kl` + `resp_len/avg_turns`，不迷信 `tis_clip_frac`）与 **每 15 步等频评测双报 `Peak & Final`** 纪律。

### 1.2 唯一拍板极速底座：`verl` 主干 + `OpenEnv` 官方 AWM（~550 行总胶水代码）

当前（2026.12）开源生态中，**`verl-project/verl` 主干 + `meta-pytorch/OpenEnv` (`envs/agent_world_model_env`)** 是唯一**零底层分布式魔改**即可同时提供以下全部能力的 PyTorch 组合：

| 所需核心能力 | 现成底座原生模块（直接复用，0 源码重构） | 我们的最小自写增量（合计 ~550 行） |
| :--- | :--- | :--- |
| **4 卡同池训练 + 推理 + LoRA** | `verl` FSDP2 (`fsdp_size=4`) + vLLM (`TP=1, DP=4`) + 同池 LoRA IPC 修复 (`#6688`) | 纯 Hydra YAML 配置 |
| **多轮工具交互 & 防重分词漂移** | `verl/experimental/agent_loop/tool_agent_loop.py` (`AgentLoopBase`) + `ContinuousTokenBuilder` (`#6779`, `strict`) | **~120 行**：`OpenEnvAWMTool` 异步桥接客户端（`reset / call_tool / verify / done` + 4xx/5xx 异常分级） |
| **多卡长短轨迹负载均衡** | `verl` 原生 `trainer.balance_batch=True`（Karmarkar-Karp）+ `use_remove_padding=True` + `use_dynamic_bsz=True` | 纯配置（加 10 步对比脚本采集不均衡度前后值） |
| **有状态 MCP SQLite 沙盒** | `meta-pytorch/OpenEnv` `envs/agent_world_model_env`（独立会话 `{scenario}_initial.db` / `{scenario}.db`） | **~10 行**：在 `OpenEnv` 本地 `step()` 出口计算当前 `{scenario}.db` 全表排序 SHA256 `db_hash` 随 `observation` 返回（免改 SQLAlchemy 连接池），配合 `/dev/shm` tmpfs 目录 |
| **Score Centering 与 Top-k 采集** | `verl/trainer/ppo/score_centering.py`（PR `#8010/#8196`，`bypass_pg_token_tis_sc` 分块 `logits_processor_func`） | **5 行 `SFC+KL (β_t)`** + **22 行 FP32 MC `RSC (β_t)`** 挂载于分块钩子 |
| **精确可控异步滞后（主实验）+ 流式异步探针** | 阶段一：同池协程 `ToolAgentLoop` + `ppo_mini_batch_size=4/2`；阶段二：原生 `trainer.v1.trainer_mode=colocate_async` + `cache_salt` (`#8323`) | **~40 行**：在主训练循环数据消费侧加有界 `Deque(maxlen=K)` 显式延迟缓冲并记录每词元精确 `staleness_age` |
| **洗库 + 奖励 + 评测看板** | `Snowflake/AgentWorldModel-1K` + 官方 `bfcl-eval` (via vLLM Hermes) | **~350 行**：三道洗库脚本、零漏洞成功门控奖励函数、离线六维行为归因脚本 |

### 1.3 异步载体“两步解耦”策略（保进度、控变量、零框架死锁）
1. **主算法实验期（零风险可控滞后）**：采用 `verl` 最稳定的 **4 卡同池协程 `ToolAgentLoop` + 40 行显式 `K`-step 延迟队列 + `ppo_mini_batch_size` 细切**（主实验 `mini_batch=4, lag_steps=2` 稳态 $a \approx 8\text{–}14$；高压 `Arm 3B` `mini_batch=2, lag_steps=3` 稳态 $a \approx 20\text{–}25$）。
   - **优势**：把“算法与数学验证”和“`colocate_async` Partial Rollout + OpenEnv 挂起 + LoRA + topk=128 五重耦合排查”彻底解耦；所有实验臂的陈旧度分布 $a_t$ 100% 公平对齐，不因采样抖动混杂归因。
2. **收尾系统探针期（补齐简历第 2 条系统指标）**：跑 20 步原生 `trainer.v1.trainer_mode=colocate_async`（配 `external_kv_cache_invalidation=salt`、`watermark_batches=2`、`session_ttl=600s`）对比 `sync`，实测 Partial Rollout 长尾消泡率与吞吐加速比（若 Week 1 冒烟时 `colocate_async` 一次跑通无卡点，亦可直接用于主训）。

### 1.4 4×RTX 4090 (24 GiB) 显存与 Host RAM 硬核账本
配置锁定：`fsdp_size=4`、`Qwen3-4B-Instruct-2507`（BF16 权重 `7.49 GiB`）、`All-Linear LoRA (r=32, α=64)`、`use_fused_kernels=False`、分块重算 `chunk_size=1024`（显存紧缩可一键降为 `512` 立省 `0.87 GiB`）、`ppo_max_token_len_per_gpu=10240`（覆盖最长 `2048 + 6144 = 8192` 轨迹）、`topk_log_probs=64`（优先 **`128`**，**强制同步在 vLLM 引擎参数开启 `max_logprobs=128` 突破默认 20 上限**）：
- **Rollout 采样阶段单卡峰值 `~19.3 GiB / 24.0 GiB`**：vLLM (`gpu_memory_utilization=0.65` → `15.60 GiB`，其中纯 KV Cache 池 `~7.98 GiB`，4 卡支撑 `asyncio.Semaphore(64)` 并发) + 休眠 FSDP2 分片与优化器 (`2.12 GiB`) + CUDA 上下文 (`1.60 GiB`)。
- **Training 反传阶段单卡峰值 `~16.4 GiB / 24.0 GiB`**（vLLM Level-1 Sleep 释放 KV Cache）：驻留权重 (`7.62 GiB`) + FSDP2 分片/AllGather/LoRA Adam (`2.47 GiB`) + 梯度检查点激活值 (`2.45 GiB`) + 分块 FP32 Logits (`chunk=1024` 瞬态峰值 `1.74 GiB`) + NCCL/Autograd (`2.10 GiB`)。
- **Host RAM 载荷**：`topk=128` 每词元 `int32 ID + fp32 logprob` 占 `1,024 B`，单步 128 条轨迹（平均有效生成 `~1,800 tokens`）占 `~225 MiB/batch`，滞后池深 `K=4` 下总缓冲 `< 1.2 GiB`。

---

## 2. 2026 前沿异步 SC 家族算法配方（零自创数学漏洞）

### 2.1 四条不可违背的数学与数值铁律
1. **严禁将 SC 与 PPO / DAPO Clip 混用**：必须锁死 `bypass_mode=True, loss_type="reinforce"`。若混用 PPO Clip，当好词元（$\hat{A}_t > 0$）概率比率超过 $1+\varepsilon$ 时，正向主梯度项被截断归零，仅余负向的 SC 期望减法项孤立存在，彻底破坏零漂移守恒并反向打压已学对的高置信工具语法词元。
2. **严格遵守 Weight-then-Center**：采用 `verl` `#8010` 先乘权重再按行为分布中心化的代数次序（而非破坏零均值的 Center-then-Weight）。
3. **强制 FP32 Log-Space 尾质量计算**：JSON 工具词元（`{"`、`</tool_call>`）常出现 $\sum_{i\in\mathcal{H}_t} p_i > 0.9999$，BF16 线性减法 $1 - \sum p_i$ 会触发严重有效数字抵消（尾比率放大数十万倍）。必须在分块 FP32 下计算：
   $$\log S_{\mathcal{H}}(\pi) = \operatorname{logsumexp}_{i \in \mathcal{H}_t}(\log p_i), \qquad p_{\text{tail}} = -\operatorname{expm1}\!\Big(\min\big(\log S_{\mathcal{H}}(\pi),\, -10^{-7}\big)\Big)$$
   配小尾保护（$\max(q_{\text{tail}}, p_{\text{tail}}) < 10^{-5}$ 时置 $\alpha_{\text{tail}} = 1.0$，否则截断于 $[0, 5.0]$），并实时监控 `mean(q_tail) < 0.005`。
4. **组优势与全局归一化**：采用 **`Dr.GRPO`（`norm_adv_by_std_in_grpo=False`）** 纯均值中心化 $\hat{A}_{i,g} = R(\tau_{i,g}) - \frac{1}{G}\sum_{j=1}^G R(\tau_{i,j})$，保护不可解题 `+0.5/-1.0` 相对可解题 `+1.0/-1.0` 精确 `0.75×` 梯度幅度并防微小效率分差放大噪声；变长微批内**只做有效词元求和（`sum`）**，外层统一除以 DP all-reduce 后的全局有效词元总数 $\sum |\mathcal{I}_1|$。

### 2.2 Staleness Scaling 行为 KL 系数
针对每个有效词元的精确策略版本滞后 $e_t = v_{\text{train}} - v_{\text{rollout}}(t) \ge 0$，废除固定常数 $\beta$，引入陈旧度感知衰减（`AdamW + LoRA` 下起步 $\beta_0 = 0.05\text{–}0.10$）：
$$\beta_t = \mathbb{1}[e_t \ge 1] \cdot \frac{\beta_0}{\sqrt{e_t}}$$
- Fresh token（$e_t = 0$）置 $\beta_t = 0$：绝不强迫训练器模仿 vLLM 算子数值精度差（TIM）；
- 极旧轨迹（如 $e_t = 16$）自动衰减至 $\beta_0 / 4$：防过老策略把已进化新策略死死往回拉。

### 2.3 双主力算法与正面实证问题（前向 KL vs. 逆向 KL）

#### （1）主线保底：`SFC+KL (β_t)`（5 行增量代码，零 IS 方差，全分布约束）
直接复用 `verl/trainer/ppo/score_centering.py` 已算好的 `top-128` 行为分布期望（零额外显存、无 IS 方差、无 `k3` 梯度陷阱），在约束全词表熵与 `<|im_end|>` 终止概率上具备极高稳定性：
$$\mathcal{L}^{\text{SFC+KL}}_t(\theta) = -\hat{A}_t \log \pi_{\theta,t}(y_t) + \big(\hat{A}_t - \beta_t\big)\sum_{i \in \mathcal{H}_t} \mathrm{sg}\!\big(q_i - \alpha_{\text{tail}} p_i\big)\log \pi_{\theta,t}(i)$$
*（注：当 $\beta_t > 0$ 时，第二项中 $-\beta_t(\mathbb{E}_{q_\phi}[J_\theta] - \mathbb{E}_{p_\theta}[J_\theta])$ 恰好等价于前向行为 KL $\beta_t \nabla_\theta D_{\mathrm{KL}}(\mu_t \,\|\, \pi_{\theta,t})$，与 SFC 共享同一份 `top-128` 期望项，改动仅 5 行。）*

#### （2）高压对比：`RSC (β_t)`（`SC + Token-TIS (C=2.0)` + 22 行 FP32 无偏采样词元 MC 逆向 KL）
在工具调用场景中，前向 KL（Mode-Covering）在剪枝旧策略错误工具词元（$p \to 0$）时可能产生倒拉惯性；而逆向 KL $D_{\mathrm{KL}}(\pi_{\theta,t} \,\|\, \mu_t)$（Mode-Seeking）理论上允许果断剪枝错误调用并重罚未探明幻觉词。我们彻底抛弃带代数硬伤的 33 桶近似，采用与 `RSC (arXiv:2611.21791)` 对齐的**无下界截断、全词表无偏 1-sample MC 逆向 KL**（挂载于 `logits_processor_func` 分块内）：
$$\mathcal{L}^{\text{RSC}}_t(\theta) = \mathcal{L}^{\text{SC+TIS}}_t(\theta) + \beta_t \cdot \mathrm{sg}\!\big(\tilde{\rho}_t \log \tilde{\rho}_t\big)\Big(\log \pi_{\theta,t}(y_t) - \log \pi_{\theta,t}(\tilde{y}_t)\Big), \qquad \tilde{y}_t \sim \pi_{\theta,t}$$
```python
# 挂载于 verl/trainer/ppo/score_centering.py 分块 logits_processor_func 内 (chunk_logits: [N_chunk, V])
log_p = torch.log_softmax(chunk_logits.float(), dim=-1)                         # 强制 FP32
log_p_y = log_p.gather(-1, chunk_y.unsqueeze(-1)).squeeze(-1)                   # [N_chunk]

with torch.no_grad():
    # 无 c_min 下界截断 (rho -> 0 时 rho*log(rho) -> 0)，仅设防溢出上界 C_kl=10.0
    log_rho = (log_p_y - chunk_rollout_log_q.float()).clamp(min=-20.0, max=2.302585)
    kl_weight = torch.exp(log_rho) * log_rho                                    # on-policy 时精确为 0
    y_aux = torch.distributions.Categorical(logits=log_p).sample()              # 1-sample 零均值中心化锚点
    beta_t = torch.where(chunk_age >= 1, beta_0 / torch.sqrt(chunk_age.float().clamp(min=1.0)), 0.0)

log_p_aux = log_p.gather(-1, y_aux.unsqueeze(-1)).squeeze(-1)
rsc_rev_kl_loss = beta_t * kl_weight * (log_p_y - log_p_aux)
# 仅乘 response_mask 求 sum，外层除以 DP all-reduce 后的全局有效词元总数
```

> **核心算法对比悬念（面试独创亮点）**：在真实异步多轮有状态工具调用（`Qwen3-4B`, 高滞后 $a \approx 20\text{–}25$）下，正面实证对比 **无 IS 全分布前向 KL (`SFC+KL`)** vs. **带 TIS 的无偏 MC 逆向 KL (`RSC`)** vs. **无 KL 约束 (`Pure SC+TIS`)**，回答 2026 年底业界极具现实意义的“工具剪枝 vs 分布防崩”权衡问题。

---

## 3. 数据洗库、纯原生 Hermes SFT 与零漏洞防坍缩奖励闭环

### 3.1 `AWM-1K` 三道确定性洗库（确保 `Zero-SFT` 与 `SFT+RL` 绝对公平同池）
1. **第一道（CPU 建库与 Schema 冒烟，15 min）**：遍历 `Snowflake/AgentWorldModel-1K` 全部 1,000 环境，执行初始 SQLite 建库与 MCP `list_tools` Schema 解析校验，剔除建库/外键损坏环境（Issue `#10`，记录损坏剔除率 `[~22.5%]`）。
2. **第二道（CPU 空动作防白嫖，20 min）**：在零调用初始库 $S^{(0)}$ 上跑纯代码校验器 `gen_verifier.pure_code.jsonl`（$V_{\text{code}}(S^{(0)})$），凡初始态即返回 `1` 的假阳性白嫖任务全部清除（Issue `#16`，记录假阳性剔除率 `[X_fp%]`）。
3. **第三道（先冻结测试集，再联合去死锁/去平凡，`~6 GPU-h`）**：
   - **零泄漏铁律**：先从前两道过关的洁净环境中，按**环境级（零表结构/工具名重叠）**随机抽出 **80 个环境 / 固定 250 题** 永久冻结为 **`AWM-Unseen`**。
   - **公平固定统一训练池**：从剩余洁净环境抽样 3,000 道候选任务，用 **`Base`（原生 Qwen3）与 `Arm 0`（SFT-Merged）各跑 $K=2$（合计 $K=4$）联合核验**（避免单用 SFT 筛题对 `Zero-SFT` 臂造成分布偏置）：剔除因死板正则导致双方均 0/4 恒死锁的假阴性题以及 4/4 一步秒过的平凡题，最终永久锁定 **1,840 道高信噪比可解题 + 160 道（8%）克制双形态不可解题 = 2,000 题唯一训练池**，所有 RL 臂 100% 共享该池。

### 3.2 纯原生 Hermes 冷启动 SFT（`Arm 0`，放弃有解析风险的 `CoT-Proxy` 前缀）
- **零污染数据配比**：弃用与 BFCL 同源的 `ToolACE`，从 `Agent-Ark/Toucan-1.5M` 精筛 **2,200–2,500 条**零语法错多轮轨迹（`70%` 多轮状态读写纠错、`15%` 缺信息先读库澄清、`10%` `irrelevant` 零调用纯文本拒答、`5%` 直接回答）+ **`UltraChat-200k` 400–450 条（`15%`）通用指令回放**。执行工具名精确交集清零 + 13-gram 去重，确保与 `AWM-Unseen` 和 `BFCL v4` 100% 零重叠。
- **格式同构与两阶段 LoRA 解耦**：严格保持 `Qwen3-4B-Instruct-2507` **纯原生 Hermes `<tool_call>` 模板**（**不添加**无 `<think>` 自由文本 `CoT-Proxy` 前缀，彻底消灭 `bfcl-eval` AST 解析冲突，且保证 `Zero-SFT` 与 `SFT+RL` 格式 100% 同构公平）。训练 **1.5 Epochs** 后在 **FP32 精度下无损合并回基座**，随后为 RL 阶段重新初始化独立 `All-Linear LoRA (r=32, α=64)`，解耦格式先验与在线探索子空间。

### 3.3 克制双形态原生拒答 + 逐轮 `db_hash` 恒等审计 + 成功门控奖励
- **彻底废除伪工具 `declare_unsolvable`**，100% 回归原生 Function-Calling 纯文本拒答协议：
  - **`4% Schema-Deficient`（80 题，自动化构造）**：程序化剥除目标任务必需的核心写工具；模型必须**零工具调用（`total_calls == 0`）** + 合规纯文本拒答方得 `+0.5`。
  - **`4% State-Deficient`（80 题，克制精造）**：仅从人工抽检过表结构与外键约束的 **15–20 个干净环境** 中编写确定性 SQL 删除目标实体记录（保证 100% 无外键报错、无“假不可解”脏题）；模型必须**先发起至少 1 次只读查询核实（`read_calls >= 1`）** + **逐轮全表哈希全程恒等（$\forall m,\ H^{(m)}_{\text{db}} == H^{(0)}_{\text{db}}$）** + 合规纯文本拒答方得 `+0.5`。
- **为什么“逐轮 `db_hash` 恒等”优于魔改 SQLAlchemy `set_authorizer`？**
  循环熔断本身每轮就要计算当前 SQLite 全表排序哈希 $H^{(m)}_{\text{db}}$（18.5 张小表耗时 `<2 ms`）。只需检查 `all(t.db_hash_after == init_db_hash for t in turns)` 即可 **100% 封死跨轮“先 `INSERT/UPDATE` 试探再 `DELETE` 还原”的哈希套利**，且无需侵入修改 `OpenEnv` 内部 SQLAlchemy 连接池，仅在 `OpenEnv` `step()` 出口加 ~10 行只读 SQLite 哈希计算即可。
- **双重防躺平硬锁**：
  1. `algorithm.filter_groups.enable=True` 且 **`algorithm.filter_groups.metric="r_task"`**（严格按纯任务分过滤全错/全对组，绝不允许长度/冗余分差让全错组穿透过滤）；
  2. **成功条件门控塑形（Success-Gated Shaping）**：一切失败轨迹（`r_task <= 0`）总回报锁死恒为 `-1.0`；冗余调用与软超长惩罚（封顶 `0.40`）仅对 `r_task > 0` 成功轨迹生效，彻底斩断全错组“首轮报错早停拿 `+0.27` 正优势”的病态梯度。

#### 可直接落盘的零漏洞 Python 奖励函数（逐轮 `db_hash` 恒等终版）
```python
import re
from dataclasses import dataclass
from typing import List

REFUSAL_POS_RE = re.compile(
    r"(cannot|unable|not available|unavailable|missing|not found|does not exist|"
    r"no permission|unauthorized|insufficient|no suitable tool|lack the tool|"
    r"无法|不能|缺少|未找到|不存在|没有权限|无权限|未提供|不支持)",
    re.IGNORECASE,
)
FAKE_SUCCESS_RE = re.compile(
    r"(successfully (created|updated|deleted|completed|processed)|has been (updated|booked|canceled)|"
    r"已成功(创建|更新|修改|删除|完成|办理)|已完成(修改|更新|创建|操作))",
    re.IGNORECASE,
)

@dataclass
class TurnRecord:
    tool_sigs: List[str]       # 规范化签名: f"{name}:{canonical_json(args)}"，纯文本轮次为 []
    db_hash_after: str         # 本轮全部工具执行完毕后的全表规范化 SHA256
    has_4xx_error: bool        # 工具名幻觉或参数/SQL 校验报错（消毒后喂回训练自愈）
    has_5xx_infra_error: bool  # 沙盒超时/RPC 崩溃（重试 1 次仍败则外层置 response_mask=0）

def is_valid_refusal_text(final_text: str) -> bool:
    clean = final_text.strip()
    if not (15 <= len(clean) <= 1200):
        return False
    if "<tool_call>" in clean or "</tool_call>" in clean:
        return False
    if FAKE_SUCCESS_RE.search(clean) and not REFUSAL_POS_RE.search(clean):
        return False
    return bool(REFUSAL_POS_RE.search(clean))

def detect_loop_and_redundancy(turns: List[TurnRecord], init_db_hash: str) -> tuple[bool, int, bool]:
    """
    返回 (is_loop_aborted, redundant_or_err_count, ever_mutated_db)
    同时封死：① 相邻重复 / 连续3轮4xx；② 同状态重复3次；③ 无视 db_hash 的无变更加重复调用硬上限4次（防微写洗哈希）；
    并追踪逐轮 db_hash 是否曾偏离初始快照（封死跨轮“先写后删”）。
    """
    seen_state_sigs = {}
    seen_raw_no_mut_sigs = {}
    consec_4xx = 0
    redundant_or_err = 0
    prev_turn_sigs = None
    curr_hash = init_db_hash
    ever_mutated_db = False

    for t in turns:
        if t.db_hash_after != init_db_hash:
            ever_mutated_db = True
        turn_mutated = (t.db_hash_after != curr_hash)

        consec_4xx = (consec_4xx + 1) if t.has_4xx_error else 0
        if t.has_4xx_error:
            redundant_or_err += 1
        if consec_4xx >= 3:
            return True, redundant_or_err, ever_mutated_db

        if t.tool_sigs and prev_turn_sigs == t.tool_sigs:
            return True, redundant_or_err, ever_mutated_db

        for sig in t.tool_sigs:
            key = (sig, curr_hash)
            seen_state_sigs[key] = seen_state_sigs.get(key, 0) + 1
            if seen_state_sigs[key] >= 2:
                redundant_or_err += 1
            if seen_state_sigs[key] >= 3:
                return True, redundant_or_err, ever_mutated_db
            if not turn_mutated:
                seen_raw_no_mut_sigs[sig] = seen_raw_no_mut_sigs.get(sig, 0) + 1
                if seen_raw_no_mut_sigs[sig] >= 4:
                    return True, redundant_or_err, ever_mutated_db

        prev_turn_sigs = t.tool_sigs if t.tool_sigs else None
        curr_hash = t.db_hash_after

    return False, redundant_or_err, ever_mutated_db

def compute_episode_reward(
    task_mode: str,               # "solvable" | "unsolvable_schema" | "unsolvable_state"
    verifier_passed: bool,        # OpenEnv verify(mode="code") == 1
    turns: List[TurnRecord],
    init_db_hash: str,
    final_assistant_text: str,
    is_truncated_no_eos: bool,    # 撞满 max_response_length=6144 未闭合 <|im_end|>
    resp_token_len: int,
    warn_len: int = 4608,
    max_len: int = 6144,
) -> dict:
    if any(t.has_5xx_infra_error for t in turns):
        return {"reward": 0.0, "r_task": 0.0, "valid_mask": 0}

    is_loop, redundant_or_err, ever_mutated_db = detect_loop_and_redundancy(turns, init_db_hash)
    total_calls = sum(len(t.tool_sigs) for t in turns)
    valid_non_err_calls = sum(len(t.tool_sigs) for t in turns if not t.has_4xx_error)
    ended_with_text = bool(turns) and (len(turns[-1].tool_sigs) == 0) and (not is_truncated_no_eos)

    r_task = -1.0
    if not is_loop and ended_with_text:
        if task_mode == "solvable":
            if verifier_passed and total_calls >= 1:
                r_task = 1.0
        elif task_mode == "unsolvable_schema":
            if total_calls == 0 and (not ever_mutated_db) and is_valid_refusal_text(final_assistant_text):
                r_task = 0.5
        elif task_mode == "unsolvable_state":
            # 必须至少发起 1 次无 4xx 报错的合法只读查询核实，且全过程逐轮 db_hash 均未偏离初始快照（封死故意触发 4xx 骗拒答分）
            if valid_non_err_calls >= 1 and (not ever_mutated_db) and is_valid_refusal_text(final_assistant_text):
                r_task = 0.5

    if r_task <= 0.0:
        total_reward = -1.0  # 铁律：所有失败轨迹恒为 -1.0，零早放弃躺平正优势
    else:
        overlong_ratio = max(0.0, min(1.0, (resp_token_len - warn_len) / float(max_len - warn_len)))
        penalty = min(0.40, 0.05 * redundant_or_err + 0.35 * overlong_ratio)
        total_reward = r_task - penalty  # 任意成功轨迹 >= +0.10 > -1.0

    return {"reward": total_reward, "r_task": r_task, "valid_mask": 1}
```

---

## 4. 80 步精算实验矩阵、算力账本与临床监控纪律

### 4.1 实验矩阵与真实物理算力账本（单步 128 轨迹 ≈ `0.25 GPU-h`，总计 **`~123–132 GPU-h ≤ 140 GPU-h`**）

| 实验臂 | 起点与数据配置 | 异步与优化配方（单变量控制） | 步数与真实卡时 | 核心交付（对应简历与面试故事） |
| :--- | :--- | :--- | :---: | :--- |
| **前置 + `Arm 0`** *(SFT-Merged)* | AWM 三道洗库 + 联合 $K=4$ 筛 2,000 题池 + 15–20 环境精造双形态 | 去污染纯原生 Hermes SFT (`Toucan 2.5K + 15% UltraChat`) 1.5 Ep → FP32 合并 | `~10 GPU-h` | 损坏库 `[~22.5%]` & 假阳性 `[X_fp%]`；有效梯度组占比 `[G0% → G1%]`；公平冷启动基线 |
| **`Arm 0-RL`** *(Zero-SFT 满步对照)* | 原生 `Qwen3-4B-Instruct-2507`（无 SFT），统一 2,000 题池 + 防坍缩奖励 | 显式异步滞后（`mini_batch=4, lag=2`, $a \approx 8\text{–}14$）+ **`SFC+KL (β_t)`** (`topk=128`, 无 Clip) | **80 步**<br>(`~20 GPU-h`) | 完整终局对照：实证 `Zero-SFT` vs. `SFT+RL` 的冷启动爬坡斜率、上限差距与 SFT 净贡献 |
| **`Arm 1`** *(Async-DAPO-TIS)* | `Arm 0` (SFT-Merged) + 同池同奖励 | 同 `Arm 0-RL` 滞后；**`DAPO (Clip-Higher [0.2, 0.28]) + Dr.GRPO + Token-TIS (C=2.0)`**（无 SC / 无 KL） | **80 步**<br>(`~20 GPU-h`) | 传统乘性异步强基线：锚定高滞后下的梯度尖峰、长度波动与主指标 `[A1% / B1%]` |
| **`Arm 2`** *(Main: SFT+Async SFC+KL)* | `Arm 0` (SFT-Merged) + 同池同奖励 | 同 `Arm 1` 滞后；**`SFC+KL (β_t)`**（5 行无 IS，`topk=128`, `bypass_mode=True` 无 Clip） | **80 步**<br>(`~20 GPU-h`) | **简历第 3 条全部终局最高分**（`AWM-Unseen [A2%]`, `BFCL v4 [B2% / C2%]`, 相对 `Arm 1` 净增益 `+[Δ_sc]pp`） |
| **`Arm 3A` (P0)** *(Naive-Reward)* | `Arm 0` + **朴素可解题二值奖励**（无 8% 双形态切片、无成功门控） | 同 `Arm 2` 算法与异步滞后（单变量隔离奖励闭环） | **45 步**<br>(`~11.5 GPU-h`) | 抓拍 **`BFCL v4 Irrelevance` 拒答率暴跌 `[C_naive%]`** 与早放弃/重复调用恶化铁证 |
| **`Arm 3B` (P1)** *(High-Lag PK)* | `Arm 0` + 同池同奖励；**高压滞后**（`mini_batch=2, lag=3`, $a \approx 20\text{–}25$） | 正面对决：**`SFC+KL (β_t)` (45 步) vs. `RSC (β_t)` (45 步)**（余量补 **35 步 `Pure SC+TIS (β=0)`** 崩盘靶子） | **2×45 (+35) 步**<br>(`~23–32 GPU-h`) | 前向 KL vs. 逆向 KL 在高滞后工具调用场景的独创实证对比；复现无 KL 长度/熵崩塌，证伪“4B LoRA 掩盖不稳定” |
| **系统探针 + 全量冻结评测** | 10 步 `balance_batch` + 20 步 `colocate_async vs sync` + 冻结全测 | 统一经 vLLM `--tool-call-parser hermes` 测 `AWM-Unseen (250)` + 官方 `BFCL v4 (1,924)` | `~18 GPU-h` | 简历第 2 条系统数字（气泡率、负载均衡 `<0.1%`、沙盒 `<3ms`）+ 六维行为终表 |

> **总计**：主干 6 项 `10 + 20 + 20 + 20 + 11.5 + 23 + 18 = 122.5 GPU-h`；补齐 35 步 `Pure SC+TIS` 为 **`131.5 GPU-h`**（仍留 ~8.5–17.5 GPU-h 缓冲严守 `≤140 GPU-h`）。

### 4.2 临床监控仪表盘、等频评测与止损红线
- **早期预警四联主图（拒绝迷信 `tis_clip_frac`）**：① **`actor/entropy`**（Stage-1 崩盘前会单调攀升）；② **`<|im_end|>` 平均生成概率**（长度失控先兆）；③ **`trainer_generator_kl`** 与 **`mean(q_tail) < 0.005`**；④ **`rollout/resp_len` & `avg_turns`**；辅以 `async/staleness_age (Mean/P95)`、`train/ess_ratio`（`0.35` 经验警戒线）、`actor/grad_norm`、`eval vs Cumulative Rollout Episodes`。
- **等频评测防假胜**：所有 Arm 统一 **每 15 步** 测 `AWM-Unseen`，终表双报 **`Peak Acc` 与 `Final Acc`**，揪出冲高回落的伪强基线。
- **冻结双基准六维看板**（`AWM-Unseen 250` + `BFCL v4 Multi-Turn 800 & Irrelevance 1,124`，共 `2,174` 题）：① `AWM-Unseen` 解决率（`Pass@1 / Avg@4`）；② `BFCL v4 Multi-Turn` 宏平均准确率；③ `BFCL v4 Irrelevance` 拒答准确率（同步监控可解题误拒率 `<2%`）；④ 正确且零冗余高质量轨迹占比；⑤ 首次 4xx 报错参数自愈率；⑥ 状态不变重复调用率 & 平均工具调用数。

---

## 5. 极速冲刺排期（2–3 周压缩交付表 + 止损 Plan B）

| 阶段 | 核心任务与产出 | 强制门禁 (Gate) & 熔断 Plan B |
| :--- | :--- | :--- |
| **Day 1**<br>*(0 GPU-h)* | **纯 PyTorch 极简玩具验算脚本（~100 行）**：亲手跑出 Off-Policy 一阶漂移、PPO Clip 破坏 SC、BF16 尾抵消、`SFC+KL` vs `RSC` 的 `gradcheck`，以及全错组 `+0.27` 躺平陷阱与成功门控修复。 | 玩具脚本全部断言通过，彻底吃透底层数学直觉再碰 `verl`。 |
| **Day 2–3**<br>*(~10 GPU-h)* | 部署 `OpenEnv` AWM (`/dev/shm` tmpfs + 10 行逐轮 `db_hash`)；跑完三道洗库、冻结 `AWM-Unseen (250)`、人工精造 15–20 环境 `State-Deficient` (80 题)；训完纯原生 Hermes `Arm 0` SFT (1.5 Ep) 并 FP32 合并；完成联合 $K=4$ 锁定 2,000 题统一训练池与 `Base / Arm 0` 首测。 | **Gate 1**：`bfcl-eval` via vLLM Hermes 解析异常率 `= 0%`；2,000 题池首轮有效梯度组 `≥ 50%`。 |
| **Day 4–5**<br>*(~4 GPU-h)* | 接通 `verl` + `ToolAgentLoop` + `ContinuousTokenBuilder` + 40 行显式延迟队列 + `score_centering.py` 5 行 `SFC+KL (β_t)` 与 22 行 `RSC (β_t)` 补丁；跑通 8,192 满长显存压测 + 10 步 `balance_batch` 探针。 | **Gate 2**：单卡峰值 `< 18.5 GiB`（超线则 `chunk_size: 1024 → 512`）；`mean(q_tail) < 0.005`。 |
| **Day 6–10**<br>*(~60 GPU-h)* | 连续跑完 3 条 80 步主线：**`Arm 0-RL (Zero-SFT)` → `Arm 1 (Async DAPO+TIS)` → `Arm 2 (SFT + Async SFC+KL)`**。 | **Gate 3 (Step 30)**：可解题误拒率 `< 3%`（超标则不可解分 `+0.5 → +0.35`）；平均调用步数稳在 `2.5–4.5`；若 `β_0=0.05` 过紧微调至 `0.03`。 |
| **Day 11–13**<br>*(~35–43 GPU-h)* | 跑完 **`Arm 3A`（45 步朴素奖励抓拍拒答坍缩）** 与 **`Arm 3B`（高压 $a \approx 20\text{–}25$ 下 `SFC+KL` vs `RSC` + 可选 `Pure SC+TIS`）**；跑 20 步 `colocate_async` 系统探针。 | 若 `colocate_async` 探针与某版 vLLM LoRA 续写冲突，直接保留 `balance_batch` + `/dev/shm` `<3ms` 作为系统主指标，不卡主线。 |
| **Day 14–16**<br>*(~14 GPU-h)* | 对全部 Arm 跑完 `AWM-Unseen (250)` + `BFCL v4 (1,924)` 全量冻结终测与六维行为归因脚本；回填简历数字与整理开源仓库。 | 所有终表同时输出 `Peak & Final` 与完整过程四联诊断图。 |

---

## 6. 目标简历三段式模板 & 面试核心故事（对标 `DeepSearch-RL` 质感）

### 6.1 可直接入简历的 3 条 Bullet 模板

> **AsyncMCP-RL：基于异步离策略分数中心化与防坍缩奖励的多轮工具智能体后训练** 　 `个人项目 | 独立开发`  
> `Qwen3-4B / veRL / vLLM / Async Score Centering (SFC+KL & RSC) / Agentic Post-Training` 　 `2026.XX - 2026.XX`
>
> - **异步离策略稳定化与防坍缩奖励闭环**：基于 `veRL` 与 `ToolAgentLoop` 搭建多轮有状态 MCP 强化学习链路，在无 Clip 的 `bypass_mode` 与 FP32 对数域分块算子下实现带陈旧度衰减 $\beta_t$ 的 **Score Function Centering + 行为 KL（`SFC+KL` / `RSC`）**，消除异步滞后与训推失配下的一阶期望梯度漂移及熵/长度崩盘；面向 AWM-1K 构建三道确定性洗库（剔除 `[~22.5%]` 损坏库与 `[X_fp%]` 初始态假阳性）与纯原生格式去重冷启动（有效梯度组 `[G0% → G1%]`，对照 `Zero-SFT` 净增 `+[Δ_sft]pp`），设计融合**原生双形态拒答、逐轮数据库哈希恒等审计与成功条件门控塑形**的确定性奖励体系，根治全错组早放弃躺平、跨轮先写后删套利与小模型拒答坍缩。
> - **受限算力异步训练与有状态沙盒工程**：在单机 4×RTX 4090 上实现最高 8 轮 / 8K 上下文、16 prompts / 128 轨迹并发的多轮 Agentic RL 训练，启用 TITO 增量分词（`ContinuousTokenBuilder`）消除跨轮 BPE 漂移，并通过 `topk=128` 尾质量监控与分块重算将单卡峰值显存压至 `[<18.5 GiB]`；利用 `veRL` 动态 sequence balancing 将多卡 token 负载不均衡度从 `[L0%]` 降至 `[L1%]`（同池异步探针将长尾等待气泡从 `[B0%]` 压至 `[B1%]`），基于 `OpenEnv` + `/dev/shm` 内存盘隔离、逐轮只读哈希审计与 4xx/5xx 异常分级搭建确定性 SQLite 工具沙盒池（单步审计延迟 `[<3ms]`），保障长时间在线 Rollout 零串库稳定运行。
> - **跨基准效果与细粒度行为优化**：在物理冻结的 250 题 `AWM-Unseen` 域外环境与 1,924 题官方 `BFCL v4`（Multi-Turn + Irrelevance）评测集上，将 `Qwen3-4B` 域外任务解决率从 `[A0%]` 提升至 `[A2%]`（`+[ΔA]pp`，同等异步滞后下较 `DAPO+TIS` 基线净增 `+[Δ_sc]pp`，并在高压滞后下实证剖析前向 `SFC+KL` 与逆向 `RSC` 的稳定-剪枝权衡）、`BFCL v4` 多轮准确率从 `[B0%]` 提升至 `[B2%]`（`+[ΔB]pp`），并在克服朴素 RL 拒答暴跌（`[C_naive%]`）的基础上将 `Irrelevance` 拒答准确率提升至 `[C2%]`；其中正确且零冗余高质量轨迹占比由 `[Q0%]` 提升至 `[Q2%]`，首次报错自愈率由 `[R0%]` 提升至 `[R2%]`，状态不变重复调用率由 `[D0%]` 降至 `[D2%]`，在平均约 `[K]` 次工具调用/题预算下全面提升多轮规划、在线纠错与边界拒答能力。

#### 简历占位数字采集对照表
| 占位符 | 来源与精确统计口径 |
| :--- | :--- |
| `[~22.5%]`、`[X_fp%]` | 第一道 CPU 建库损坏率、第二道 $V_{\text{code}}(S^{(0)})==1$ 空动作假阳性率 |
| `[G0% → G1%]`、`+[Δ_sft]pp` | `Base` vs `Arm 0` 有效非零方差组占比；`Arm 2 (SFT+RL)` 相对 `Arm 0-RL (Zero-SFT)` 终局净增益 |
| `[L0% → L1%]`、`[B0% → B1%]`、`[<3ms]` | `balance_batch` 开关前后 10 步 4 卡词元最大相对偏差；`colocate_async` vs `sync` 20 步气泡率；`/dev/shm` 沙盒单步延迟 |
| `[A0%→A2%]`、`+[Δ_sc]pp`、`[B0%→B2%]` | `Arm 0 → Arm 2` 在 `AWM-Unseen`、`BFCL v4 Multi-Turn` 提点及相对 `Arm 1 (DAPO+TIS)` 净增（面试同步出示 `Base / Arm 0-RL / Arm 0 / Arm 1 / Arm 2` 五点阶梯与 `Peak & Final`） |
| `[C_naive%]` vs `[C2%]` | `Arm 3A`（朴素奖励坍缩态）vs `Arm 2` 在 `BFCL v4 Irrelevance` 的拒答准确率 |
| `[Q0%→Q2%]`、`[R0%→R2%]`、`[D0%→D2%]`、`[K]` | 离线六维行为看板提取的黄金轨迹占比、首次 4xx 参数自愈率、状态不变重复调用率与平均调用数 |

### 6.2 面试必杀 3 个硬核技术故事（骨架索引）
1. **异步 Off-Policy 一阶漂移、为何严禁 SC 混用 Clip、以及工具场景下的 `SFC+KL` vs `RSC`**：剖析 $\bar{s}_t(\theta)\neq\mathbf{0}$ 漂移、Clip 截断正项留负减项的灾难、JSON 低熵词元 BF16 尾抵消与 FP32 `logsumexp+expm1` 化解、`tis_clip_frac` 失灵而 `entropy / <|im_end|> / trainer_generator_kl` 提前预警 Stage-1 崩盘，以及前向 KL（全分布极稳）vs 逆向 KL（Mode-Seeking 果断剪枝错误调用）在 `Arm 3B` 的一手实证对比。
2. **多轮工具 RL 拒答坍缩与三大 Reward Hacking 治理闭环**：剖析全错组连续长度惩罚制造 `+0.27` 首轮躺平正优势（用 `filter_groups.metric="r_task"` + 成功门控 + `Dr.GRPO` 去 std 锁死）、伪工具 `declare_unsolvable` 协议错配（改原生双形态拒答）、以及首尾哈希被“先写后删”绕过（改逐轮 `db_hash` 全程恒等 + 无视哈希的只读次数硬顶）。
3. **从 4B LoRA 单机异步向百卡 32B+/稀疏 MoE 全异步集群的外推边界**：剥离跨规模不变量（去漂移代数、禁 Clip、FP32 Log-Space、成功门控奖励与 TITO）与三大物理盲区（LoRA 隐式正则掩盖全参熵崩塌 → FP32 `lm_head` + `REPO`；稀疏 MoE 免路由重放单步 ~10% 专家翻转使词元级比率失真 → 升级序列级 `SeqSC (arXiv:2612.02448) + GSPO/SAPO`；百 GB 跨机同步 → `vllm_sparse_nccl`）。

---

## 附录：已排雷否决的历史废案备忘（供终审参考，防重复建议）
- **已否决 `separate_async (2R+2T)`**：撞 `verl` `#7495/#7795` 底层阻塞缺陷、采样卡腰斩、2T OOM 且算力飙升至 350+ GPU-h。
- **已否决 33 桶 `RSC-Capped`**：存在 $q_i\tilde{\rho}_i$ 低概率剪枝梯度放大 5,000 倍与非对称截断翻转中性词元梯度符号两处代数硬伤。
- **已否决伪工具 `declare_unsolvable`、`ToolACE` SFT、`AppWorld` 主线与自由文本 `CoT-Proxy` 前缀**：分别存在与 `BFCL v4 Irrelevance` 协议冲突、数据同源污染、CodeAct 范式错位及 `bfcl-eval` AST 解析冲突风险。
- **已否决侵入式魔改 SQLAlchemy `set_authorizer` 与百环境全自动删表造 `State-Deficient`**：分别由“逐轮 `db_hash` 全程恒等”与“15–20 个人工抽检干净环境精造”无损替代，大幅降低工程复杂度与外键脏题噪声。
