<!--
项目参考快照，非权威规范。
来源：D:\01_kownledge\Obsidian\00_收件箱\1.md
快照日期：2026-12-14
用途：P0 排雷清单、假设来源、面试/综述引用。
边界：
- 所有 PR/issue/版本号以 verl@9cd40aa 与 docs/audit/environment.lock 为准。
- 已过时/需替换：22.5% -> 本项目实测 18.5%；16.81% -> 17.0%；vLLM 0.34 -> 0.35.0；topk=128 主线 -> 64。
- 不要作为 Deep Research 输入再次上传；项目输入只上传 Final_Plan + resume reference。
- 权威审查见 docs/DS审查意见.md；当前状态见 docs/audit/WRAPUP_2026-12-14.md。
-->

# 2026 开源 LLM Agentic RL 工程实战调研报告：单机 4×RTX 4090 + Qwen3-4B LoRA 模板选型、源码接口与避坑指南

面向单机 4×RTX 4090（每卡 24 GB，PCIe Gen4 无 NVLink）与 `Qwen3-4B-Instruct-2507` LoRA 的多轮有状态工具调用（MCP / OpenEnv AWM-1K）加异步 Score Centering 离策略强化学习落地，截至 2026 年 12 月，改动最少、工程成熟度最高的 PyTorch 开源基座是 **`verl-project/verl` 主干（V1 Trainer + `FSDP2` + `LoRA` + `colocate_async` + `model.lora.merge=True`）配合两处轻量级定向补丁**，最强备选则是 **`SkyRL v0.5.0`**。两份最早提出与推广 Score Centering 的原始仓库 `martin-marek/score-centering` 与 `NormalUhr/score-function-centering-trainer-generator-kl` 均为纯 JAX（`postax`）实现，不具备 PyTorch LoRA 与多轮工具调用基础设施，强行改造的成本接近重写；`VerlTool` 最新版本停留在 `verl 0.6.0 / vLLM 0.11.0`，缺少 2026 年下半年合入的 V1 异步训练器与 Score Centering 主线能力；`ms-swift v5.0` 虽已原生支持 OpenEnv 多轮 GRPO（PR `#9628`），但截至 2026 年 12 月其 Score Centering RFC（`#10273`）仍处于 Open 状态；`NVIDIA NeMo-RL` 与 `THUDM/slime`（及 `BiEchi/rsc`）的 Score Centering 均绑定 Megatron 后端，且分别存在 Automodel 拒绝 token capture 与全异步强制训推拆卡、以及 `TP > 1` 下 Megatron-Bridge PEFT 存档丢失分片（`slime#1202`）等硬约束。

在选定 `verl` 主干后，单机 4×4090 实战必须优先跨过四道已在源码与公开 Issue 中确证的阻断级深坑：第一，`verl` 主干的 `rollout.topk_log_probs` 在 `agent_loop.py` 中硬编码限制为仅支持单轮（`num_turns > 2` 直接抛出 `ValueError`），且关闭融合核时 `score_centering=True` 会强制令 `inplace_backward=False`，按 Qwen3 词表 151,936 一阶测算，8K/16K 打包序列仅 FP32 Logits 与梯度就会占据 9.27 GiB / 18.55 GiB 并在 24 GB 4090 上迅速 OOM；第二，vLLM 放开 `max_logprobs=64/128` 时，`warmup.py` 会在初始化阶段默认启用 `prompt_logprobs = max_logprobs` 推高保留显存，而 `0.33.0–0.34.0` 在启用 `--enable-lora` 且未显式传 `--lora-target-modules`、同时混合 LoRA 生成与 `logprobs=128` 评分请求时会稳定触发崩溃（`vllm#68107`）；第三，OpenEnv 托管的 `AgentWorldModel-1K` 原始语料存在 22.5% 环境因 Seed SQL 畸形必然报 `server_error`（`agent-world-model#10`）与 16.81% 任务在未调用任何工具的初始库上即通过 `code` 验证器获 1.0 满分（`openenv/OpenEnv#1475`）的双重污染，必须在训练前完成清洗并升级至 PR `#1477` 之后版本；第四，`BFCL v4` 本地评测 `Qwen/Qwen3-4B-Instruct-2507` 存在“官方 `/v1/completions` 路径（`QwenFCHandler`，禁止传 vLLM `--tool-call-parser`）”与“OpenAI `/v1/chat/completions` 路径（`OpenAICompletionsHandler`，需 `--tool-call-parser hermes`）”两条互斥链路，混用参数或错配 `--served-model-name` 会直接导致 0.00 分，且 `gorilla#1362` 会把解析失败的工具调用误计为 Irrelevance 正确拒答。

## 一、多轮有状态工具调用 + Score Centering 的开源模板横评（截至 2026 年 12 月）

### 1.1 `martin-marek/score-centering` 与 `NormalUhr` 仓库的底层栈与改造成本评估

在启动 PyTorch 工程落地前，必须明确两份最具影响力的 Score Centering 原始仓库均**不是** PyTorch 训练模板，而是基于纯 JAX 的科研实验框架。`martin-marek/score-centering` 是 Together AI 论文《Score Centering Stabilizes Off-policy Reinforcement Learning》（`arXiv:2609.20807`）的官方代码库，底层运行在作者自研的精简版 JAX 框架 **`postax`** 之上，仅在 README 中提供了一段简短的 PyTorch 损失函数参考片段（`score_centering_loss`）。该仓库支持 `train_lm.py`、`train_dpo.py` 与同步/周期刷新采样器模式的 `train_rl.py`，覆盖 Llama 3–3.3、Qwen2/3 与 Qwen3-MoE，内置任务仅限单轮 Countdown 与 INTELLECT-2 数学题（`intellect-math==0.1.7`），并在文档中直接指向已集成 Score Centering 的主流 RL 生产框架（`verl`、`TRL`、`slime`）。

`NormalUhr/score-function-centering-trainer-generator-kl`（Yihua Zhang，2026 年 10 月）直接 Fork 自 `martin-marek/score-centering`，保留 MIT 协议并锁定 `JAX 0.11.1`（CUDA 12）。它在原有同步训练脚本之上扩展了多进程异步流水线 `async_rl.py`（精确记录每个 token 的陈旧度 `e_t`）、`losses.py`（实现 `ISCorrection` 网格、SFC 与 `SamplerKL`）、以及 `models/sampling.py` 和 `models/topk.py`（在 JAX 解码期记录 top-k head 与可选尾采样，支持 8-bit 采样器与 KV-cache 量化）。其 `tasks/` 目录同样只覆盖单轮 Countdown、GSM8K 与锁定 `verifiers==0.3` 的 INTELLECT-2 数学环境。

如果试图以这两个仓库为骨架搭建“4×4090 + Qwen3-4B LoRA + 多轮有状态工具调用（MCP / OpenEnv AWM）”，工程成本属于**完全重写级别**：不仅要从 JAX 迁移到 PyTorch FSDP2 与 PEFT LoRA、重写基于 vLLM/SGLang 的高吞吐连续批处理与 Prefix Caching 服务，还要从零编写多轮 TITO（Token-In-Token-Out）状态机与异步 MCP/WebSocket 工具路由。这两个仓库的正确工程价值在于**算法公式与超参对照**：直接复用 `NormalUhr` 仓库 `losses.py` 的 `SamplerKL` / Staleness 衰减实现与 `results/panel.html` 中的崩溃对照日志，而不是复用其运行时栈。

### 1.2 主流 PyTorch Agentic RL 框架横向评测

将候选范围收束至 PyTorch 生态后，截至 2026 年 12 月，围绕“4×4090（24 GB）+ Qwen3-4B LoRA + 多轮 MCP/OpenEnv 工具调用 + 异步 Score Centering”六项刚性需求，主流仓库呈现出清晰的能力分层。

|**框架 / 仓库（截至 2026-12）**|**核心训练与推理栈**|**4×4090 FSDP2 + LoRA 成熟度**|**多轮工具 / MCP / OpenEnv 支持**|**原生 Score Centering 状态**|**多轮 + SC + LoRA + 异步改造成本与硬约束**|
|---|---|---|---|---|---|
|**`verl-project/verl`（主干 + `verl-recipe` 子模块）**|PyTorch FSDP2 / Megatron / VeOmni + vLLM（≥0.18，默认栈 0.34.0）/ SGLang|**极高**：FSDP2+PEFT+`lora.merge=True`、`layered_summon`、社区 4090 预算约 13.8 GB 峰值|**极高**：核心含 `ToolAgentLoop` + `ContinuousTokenBuilder`（`#6779`）+ MCP（`#1837`/`#2413`）；`verl-recipe` 提供 `langgraph_agent`、`retool`、NeMo Gym 配方|**原生合入**：FSDP（`#8010`）、支持集对齐（`#8196`）、Megatron（`#8199`）、VeOmni（`#8824`）、融合核 `triton`/`tilelang`|**最低（约 1–2 天定向微改）**：解除 `agent_loop.py` `num_turns > 2` 单轮限制、对齐多轮 top-k 零填充，并按需加入 5 行级 RSC 逆向 KL|
|**`SkyRL v0.5.0`** (`skyrl-project/SkyRL`)|PyTorch FSDP / Megatron + vLLM（HTTP 路由）|**高**：v0.5.0 支持 FSDP + LoRA + vLLM；官方发布包含 Qwen3-4B-Instruct-2507 多 LoRA 加速数据|**极高**：OpenEnv 生态采用方与官方集成、`skyrl-agent`、Harbor、`agentenv-framework[skyrl]`|**原生合入且默认开启**：PR `#2484`/`#2608` 基于 Keep Sampling Mask，打包路径不物化全词表 logits，同时支持 Megatron 与 FSDP|**低—中**：Spheron 部署指南标注其依赖要求 CUDA 13.0 / Driver r580+ / Ray 2.57.0，vLLM 侧涉及 `return_sampling_mask_logprobs` 补丁，消费卡显存排障资料较少|
|**`TRL` (`AsyncGRPOTrainer`)**|PyTorch Accelerate / FSDP + vLLM|**高**：原生 PEFT LoRA、tree packing 与 `cache_salt`|**高**：原生 `tools`、`environment_factory`、多轮 rollout 及官方 OpenEnv 集成|**原生默认开启**：`score_centering=True`（默认 `num_sampler_logprobs=8`，配合 MIS）|**中**：以 `token_budget` 驱动步长而非精确组 batch，无内置 SFC+KL/RSC 扩展，对 4×4090 同卡休眠与显存切换的精细控制弱于 `verl colocate_async`|
|**`THUDM/slime` + `BiEchi/rsc`**|Megatron-LM + SGLang（或 `vime` 替换 vLLM）|**受限**：以 Megatron 为核心；`slime#1202` 指出 Megatron-Bridge 在 `TP > 1` 下 PEFT 存档会静默丢失分片（Resolve AI 测得 ~300× loss 偏差，TP=1 可规避）|**中—高**：自定义 `generate` 钩子 + `Dressage` / `MCP-Universe` / `qqr` 生态，支持多轮 `loss_mask`|**最早原生合入**：PR `#2405` + top-p 完整重放（需 `sglang-top_p.patch`）；`BiEchi/rsc` 基于此扩展 RSC|**高（4090 不友好）**：SC 仅限 Megatron + 非流式 SGLang；全异步（`--flush-cache-interval != 1`）强制训推分离独占 GPU，不支持 `colocate_async`|
|**`NVIDIA NeMo-RL`**|Megatron / Automodel(FSDP2) + vLLM + NeMo Gym|**硬阻断（SC 下）**：官方文档明示 Automodel 不支持 SC（拒绝 token capture），且 SingleController Automodel 基线禁用 LoRA|**高**：NeMo Gym 原生集成 OpenEnv 与 Harbor，支持 MCP|**实验性合入**：`loss_fn.score_centering: true` + Sampler Replay（仅限 SingleController + Megatron + NeMo Gym）|**极高**：4×4090 跑 4B LoRA 若强上 Megatron + NeMo Gym（部分 Gym 集成需 Python ≥ 3.13.14），运维与适配成本过高|
|**`ms-swift v5.0`** (`modelscope/ms-swift`)|Transformers(FSDP/DeepSpeed) / Megatron + vLLM / SGLang|**极高**：PEFT LoRA/QLoRA 消费卡体验成熟|**极高**：PR `#9628` 原生提供 `OpenEnvScheduler` / `OpenEnvWrapper`，开箱支持 OpenEnv 多轮 GRPO|**公开未见合入**：RFC `#10273` 在架构重构期延期；当前已内置 TIS/MIS（`#6678`）与 OPSM（`#6978`）|**中—高**：需自行实现 vLLM top-k logprobs 捕获、FSDP 分块 logits 钩子与 SC/RSC 损失；v5.0 于 2026-12-09 刚发布，多项新示例尚未端到端验证|
|**`VerlTool`** (`TIGER-AI-Lab/verl-tool`)|`verl 0.6.0` 静态目录 + `vLLM 0.11.0`|**中（版本滞后）**|**高（历史设计）**：轨迹级异步工具服务器，支持多轮 TITO 与状态保持|**无**：落后 `verl` 主干数个大版本，无 V1 Trainer 与 SC|**极高（不推荐）**：已将 `verl` 转为普通文件夹且长期未跟进主干，核心设计已被上游 `verl` `AgentLoop` 吸收|
|**`NormalUhr` / `martin-marek`**|纯 JAX (`postax`)|**无**（无 PyTorch / PEFT）|**无**（仅单轮数学/Countdown）|**参考实现**：精确包含 SC、SFC+KL 及 `e_t` 追踪|**不可行**：仅作损失公式与超参实验对照，不宜作为 PyTorch 训练模板|

综合权衡，**`verl` 主干（配合 `verl-recipe` 按需参考）是单机 4×4090 + Qwen3-4B LoRA 场景下综合改动最少、显存可控性最高的优先选择**。在 4 张 24 GB PCIe 卡上，若将 2 卡专职训练、2 卡专职推理（`separate_async`）会显著压缩每侧 KV Cache 与分片余量，而 `verl` 的 **`colocate_async`** 允许 4 卡在生成与训练间分时复用，通过 partial rollout 与 watermark refill 在同预算官方 4 节点基准下将训练总耗时缩短 35.4%；同时 Hugging Face `trl-lib/asyncgrpo-benchmark`（`Qwen3.5-2B`，关闭 SC 的统一配置对照）也测得 `verl` 单步均时 48.0 s，略快于 `TRL`（51.0 s）与 `SkyRL`（56.2 s）。此外，`verl` 子模块 `verl-project/verl-recipe` 通过 `REQUIRED_VERL.txt` 与 `install_verl.sh` 托管了 `langgraph_agent`、`retool`、NeMo Gym 与 `fault_recover` 等社区配方，不过 V1 异步训练器与 Score Centering 核心均位于 `verl` 主库而非 `verl-recipe`。如果你的机器驱动与环境已满足 CUDA 13.0 + Driver r580+，且希望**零补丁直接启用基于 Keep Sampling Mask 的多轮 FSDP+LoRA Score Centering 与 OpenEnv 官方集成**，则可将 **`SkyRL v0.5.0`** 作为首选替代方案。

### 1.3 社区现成 `verl + Score Centering` 与 `verl + OpenEnv AWM` 公开资产盘点

对于 **`verl + Score Centering`**，`verl` 主干仓库已经内置了可直接运行与改造的官方脚本和单元测试，其中 `examples/rollout_correction/run_qwen2_5_0_5b_score_centering_fsdp.sh` 提供 FSDP 最小冒烟配置，`examples/rollout_correction/run_qwen3_30b_a3b_score_centering.sh` 覆盖 `fsdp2`、`veomni` 与 `megatron` 三种后端的 32K RLOO Score Centering 完整配方（并附带 `examples/rollout_correction/eos_reward_manager.py`），`examples/rollout_correction/run_qwen3_30b_score_centering_megatron.sh` 覆盖 MoE R3 组合，而 `tests/trainer/ppo/test_score_centering_on_cpu.py` 则覆盖了全部合法性规则与 CPU 数值单测。消费卡调优方面，社区技术笔记 `Jackie2049/perpetual-learning` 中的 `notebook/frameworks/rtx4090-verl-cppo-grpo-training-guide.md` 整理了 RTX 4090（24 GB）运行 `FSDP2 + LoRA + bypass_mode + vLLM` 的显存预算与防 OOM 实践。

相比之下，截至 2026 年 12 月公开检索**尚未发现现成、一键可跑的 `verl + OpenEnv AWM-1K` 官方配置文件**，且存在一处极易误踩的同名陷阱：`verl-project/verl-omni/examples/awm_trainer` 中的 `AWM` 是面向 Stable Diffusion 3.5 OCR 后训练的 **Advantage Weighted Matching** 扩散偏好算法，与 Snowflake 的 **Agent World Model（AWM-1K）** 完全无关。虽然 Snowflake 的 AWM 论文（`arXiv:2602.10090v3`）注明其多轮 RL 基于 `AgentFly` 与 `verl` 实现，且 `MCP-Universe`（`arXiv:2608.22167`）也验证了以 `verl` 和 `slime` 为后端在 `AgentWorldModel-1K` 上训练 MCP 智能体，但 `Snowflake-Labs/agent-world-model` 官方仓库并未开源对应的 `verl` 训练配置（社区 Issue `#15` 仍在追问 GRPO 训练细节）。工程落地目前有两条公开桥接路径：一是复用 `scaleapi/agentenv-framework` 的 `[verl]` 扩展（`agent_env.training.verl`）或 `NVIDIA-NeMo/Gym` 的 OpenEnv + VeRL 集成；二是在 `verl` 中直接继承 `AgentLoopBase`（约百余行异步 Python），通过 `openenv` 客户端 `async with AWMEnv(base_url=...)` 驱动多轮 MCP 调用并通过 `actor_rollout_ref.rollout.agent.agent_loop_config_path` 挂载。在单机 4×4090 实战中，直接编写轻量级 `AWMAgentLoop` 子类依赖最干净，也最便于同步扩展多轮 `response_topk_ids` 与结果过滤指标键。

## 二、`verl` 主干关键特性源码接口、YAML 键名与已知 Bug 汇总

### 2.1 `score_centering` 在 FSDP2 + LoRA + `use_remove_padding` + `use_dynamic_bsz` 下的源码接口与限制

`verl` 的 Score Centering 经历了两个阶段的演进：最初 RFC `#8009` 与 PR `#8010`（2026-10-01 合入，变更 28 个文件、+1645/-18 行）将其定位为 `bypass_mode` 下仅限 REINFORCE、仅限无截断采样（`top_p=1, top_k=-1`）、仅限 FSDP 且不兼容 `use_fused_kernels` 的加性校正项。随后的 **PR `#8196`**（`feat: automatically align score centering with sampler support`）、PR `#8199`（Megatron）与 `#8824`/`#8835`（VeOmni）大幅拓宽了能力：当前主干已同时支持 `loss_type: reinforce` 与 `ppo_clip`、支持自动对齐 `top_p`/`top_k` 采样支撑集（Support Alignment），并在 `verl/workers/engine/fsdp/transformer_impl.py` 中通过 `use_fused_topk` 路径兼容 `use_fused_kernels=true`（需将 `fused_kernel_options.impl_backend` 设为 `triton` 或 `tilelang`）。

|**模块职责**|**精确源码路径**|**关键类 / 函数 / 键名与契约**|
|---|---|---|
|SC 估计器与入口|`verl/trainer/ppo/score_centering.py`、`verl/workers/engine_workers.py`|`apply_score_centering()`、`score_centering_ppo_loss`（挂载于训练 worker）|
|Bypass 策略损失|`verl/trainer/ppo/core_algos.py`|`compute_policy_loss_bypass_mode()`、`compute_policy_loss_reinforce()`；追加 `advantages * sc_correction`，记录 `actor/sc_correction`、`actor/sc_sampler_head_mass`、`actor/sc_train_head_mass`|
|FSDP 前向与融合头|`verl/workers/engine/fsdp/transformer_impl.py`|`FSDPEngineWithLMHead`；`use_fused_topk` 消费 jagged nested tensor `rollout_topk_ids` 并调用 `logits_processor_func(student_topk_log_probs=...)`；非融合分支强制 `inplace_backward = not (calculate_entropy or score_centering)`|
|Rollout Top-K 对齐|`verl/experimental/agent_loop/agent_loop.py`|`AgentLoopOutput.as_dict()` 弹出 `response_topk_ids` / `response_topk_log_probs`，调用 `pad_rollout_topk()` 对齐至 `[B, P+R, k]`（`int32`/`fp32`）并生成 `rollout_support_complete`|
|预设与核心 YAML 键|`verl/trainer/config/algorithm.py`、`docs/algo/rollout_corr.md`|预设：`bypass_pg_sc`、`bypass_pg_token_tis_sc`、`bypass_pg_token_icepop_sc`、`bypass_ppo_clip_sc`；YAML 需同时配齐 `trainer.use_v1=true`、`actor_rollout_ref.actor.use_rollout_log_probs=true`、`actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode`、`algorithm.rollout_correction.{bypass_mode: true, score_centering: true, loss_type: reinforce, rollout_is: token, rollout_is_threshold: 2.0, rollout_is_batch_normalize: false, rollout_rs: null}`（部分文档路径亦映射至 `actor_rollout_ref.actor.policy_loss.rollout_correction`）、`actor_rollout_ref.rollout.{calculate_log_probs: true, topk_log_probs: 64|

在配置合法性上，`score_centering=True` 硬性禁止 `rollout_is="sequence"`、`rollout_rs != None` 以及 `rollout_is_batch_normalize=True`，违反任意一项均会在启动期抛出 `ValueError`；同时该功能与在线蒸馏互斥。

在单机 4×RTX 4090（24 GB）上，显存墙主要并非来自 4B 模型权重本身，而是源自 Score Centering 与 Qwen3 大词表（词表规模 151,936）在未融合 Logits 路径上的叠加膨胀。结合社区 4090 预算指南（`Jackie2049/perpetual-learning` 估算单卡 4B BF16 LoRA 峰值约 13.8 GB、余量约 10.2 GB）以及对 Qwen3-4B 架构（36 层、隐层 2560、KV 头 8、头维 128、绑定词嵌入总参数约 4.022B、BF16 权重 7.49 GiB，`r=32` 全线性层 LoRA 约 66.06M 参数）的一阶张量测算，可见开启融合核或严格控制动态打包长度的必要性。

围绕 `FSDP2 + LoRA + use_remove_padding=True + use_dynamic_bsz=True + score_centering=True` 的组合落地，源码审查暴露出 7 个必须逐项核验的真实兼容性坑点：

1. **硬阻断：单轮 Agent Loop 守卫（`agent_loop.py`）**：`verl/experimental/agent_loop/agent_loop.py` 在 `AgentLoopOutput.as_dict()` 中硬性校验 `if self.num_turns > 2: raise ValueError("rollout.topk_log_probs supports the single-turn agent loop only.")`，官方文档 `docs/algo/rollout_corr.md` 亦写明主干 SC 仅限单轮。工程解法是在自定义 `AWMAgentLoop`（或 `tool_agent_loop.py`）中，每轮 LLM 生成 `assistant` token 时追加返回的 `topk_ids`、`topk_log_probs` 与 `support_complete`，每轮注入 `tool` observation token（`response_mask == 0`）时同步追加等长零填充行（`ids=0, logprobs=0.0, support_complete=True`），在 `response_ids` 截断处同步截断这三个数组（严防复现早期 `tool_agent_loop.py` 漏截断 `routed_experts` 的 Issue `#6027` 缺陷），并在 `agent_loop.py` 放行 `num_turns > 2` 检查（训练损失与 `sc_correction` 均经 `response_mask` 掩码保护，observation 位不会引入梯度）。
    
2. **`use_remove_padding=True` 强制约束与 `use_dynamic_bsz` 交互**：`TrainingWorker.__init__` 与 `FSDPEngine` / `FSDPEngineWithLMHead` 均硬性强制 `use_remove_padding=True`（设为 `False` 直接抛 `ValueError`），且开启 `use_fused_topk` 时 `rollout_topk_ids` 必须为 jagged nested tensor。`transformer_impl.py` 本身对 `use_dynamic_bsz=True` 与 `score_centering` 无禁用拦截（最新 `_generated_ppo_trainer.yaml` 默认即开启 `actor_rollout_ref.actor.use_dynamic_bsz=true`），真正的约束在于配套的 `ppo_max_token_len_per_gpu` 显存预算以及建议关闭 `pad_to_length=false`（静态填充在 top-k 蒸馏分支会直接抛 `RuntimeError`，SC 分支虽透传了 `pad_to_length_bucket`，关闭静态填充可避开打包切片边界风险）。
    
3. **非融合路径显存雪崩（`inplace_backward=False`）**：`transformer_impl.py` 在非融合路径明确写死 `inplace_backward = not (calculate_entropy or score_centering)`。当 `ppo_max_token_len_per_gpu=16384` 时，单卡未融合 FP32 Logits + 梯度理论占用达 18.55 GiB，极易在 24 GB 4090 上 OOM。因此应优先开启 `actor_rollout_ref.model.use_fused_kernels=true` 并将 `fused_kernel_options.impl_backend` 设为 `triton`（已在 `docs/algo/rollout_corr.md` 中确认支持 SC）；若在特定 LoRA 配置下需临时回退至 `use_fused_kernels=false`，则必须将 `ppo_max_token_len_per_gpu` 压低至 4096–6144 并开启 `enable_gradient_checkpointing=true`。
    
4. **FSDP2 `offload_policy=True` 与 `layered_summon=True` 互斥崩溃（Issue `#5390`）**：`layered_summon_lora_params` 对已卸载至 CPU 的 DTensor 调用 `submodule.state_dict()` 会在 step 1 权重同步时触发设备不匹配崩溃。按一阶测算，Qwen3-4B 经 4 卡 FSDP2 分片后每卡基座 BF16 权重仅约 1.87 GiB、LoRA（`r=32`）FP32 Master+Grad+AdamW 每卡仅约 0.25 GiB，4×4090 无需同时启用这两项，应显式关闭 `actor_rollout_ref.actor.fsdp_config.offload_policy=false`。
    
5. **强推 `model.lora.merge=True` 规避推理减速与崩溃三连坑**：Issue `#4033` 报告未合并 LoRA 的 GSPO 生成比全参慢约 4 倍，维护者明确建议将 LoRA 合并回主权重后再推理；Issue `#6454` 曾导致 v0.8.0 下 `lora.merge=False` 与 `free_cache_engine=True` 在 step 2 因 `sleep(level=2)` 释放预分配 LoRA 显存而报 `cudaErrorIllegalAddress`（虽已修复但仍印证未合并路径更脆弱）；此外，社区源码分析指出未合并 LoRA 不支持 `manager.restart_replica` 重启恢复，且会在特定 vLLM 版本上踩中下述 `vllm#68107` 缺陷。按 PCIe Gen4 有效单向带宽约 20 GB/s 一阶估算，Qwen3-4B 合并后的 7.49 GiB 权重同步到每个副本仅约 0.40 秒，远低于未合并推理每步浪费的数秒至数十秒。若启用 PR `#8032` 的 `actor_rollout_ref.model.lora.resync_base=true` 在休眠时释放主机基座权重，须注意 `engine_workers.py` 硬性要求同步模式为 `naive`（仅限 `sync`/`colocate_async`，否则抛 `ValueError`）。
    
6. **LoRA 双命名空间配置陷阱**：`_generated_ppo_trainer.yaml` 同时保留了 FSDP 顶层键（`actor_rollout_ref.model.lora_rank`、`lora_alpha`、`target_modules: all-linear`）与嵌套块 `actor_rollout_ref.model.lora.*`（其默认 `target_modules` 为 Megatron 命名的 `linear_qkv`/`linear_proj`/`linear_fc1`/`linear_fc2`）。在 FSDP2 下务必配置 `lora_rank=32`（`verl` LoRA 文档建议 `r ≥ 32` 以接近全参收敛速度）、`lora_alpha=32`、`target_modules=all-linear` 与 `lora.merge=true`。
    
7. **4090 计算图防泄漏与 SM89 调试开关**：使用 `verl >= v0.8.0` 并开启 `detach_metrics_per_micro_batch=true`，防止 micro-batch 间计算图累积（社区 4090 实践记录每 micro-batch 泄漏约 0.27 GiB，开启后可将峰值从 28 GiB 压至 18 GiB，v0.8.0+ 修复后稳定在 16.2 GiB）；在 RTX 4090（SM89）上若遇到 CUDA Graph 引起的批不变性或 logprob 抖动，可启用 `actor_rollout_ref.rollout.enforce_eager=true` 排障。
    

### 2.2 `ToolAgentLoop` + `ContinuousTokenBuilder`（PR `#6779`）多轮 TITO 配置

多轮工具调用中最隐蔽的离策略来源，是先将生成结果 decode 为字符串、再经 `apply_chat_template` 重新 encode 所引发的 BPE 边界漂移。PR `#6779`（追踪 Issue `#6719`）引入了 `ContinuousTokenBuilder` 抽象，将 assistant 生成 token 原样拼接、tool/user 观测增量走前缀 diff 并在不一致时立即抛错；在早期发布版中该特性默认关闭，但截至 2026 年底主干已演进为 `AgentLoopBase` 唯一的 rollout 分词路径，并由 PR `#8463` 补齐了启动期 chat template 合并一致性校验。核心代码位于 `verl/utils/tokenizer/continuous_token.py`（定义 `ContinuousTokenBuilder`、`MergeResult`、`build_initial_tokens` 及 Qwen、MiniMax、GLM、Gemma、GPT-OSS 边界处理子类）、`verl/experimental/agent_loop/agent_loop.py`（`merges_context_messages = True` 触发启动模板校验）、`verl/experimental/agent_loop/tool_agent_loop.py`（通过 `self.apply_chat_template(..., tools=schemas)` 渲染工具 schema 并驱动 ReAct 循环）与 `verl/experimental/agent_loop/tool_parser.py`。早期 Issue `#3081` 曾因 `ToolAgentLoop` 调用 `apply_chat_template([{}])` 剥离 Qwen 默认 system prompt 而在部分 Qwen3 分词器上报错，采用 PR `#6779` 后的 `ContinuousTokenBuilder` 即可消除。同时建议配合 PR `#8179` 将多轮会话固定至同一 vLLM DP rank，上游 SWE-bench Pro 实测可将 prefix-cache 命中率从 0.81 提高到 0.86 并加速 10%–15%。

|**YAML 键名（_generated_ppo_trainer.yaml）**|**主干默认值**|**AWM-1K + Qwen3-4B 推荐值与避坑说明**|
|---|---|---|
|`actor_rollout_ref.rollout.agent.default_agent_loop`|`single_turn_agent`|设为 `tool_agent` 或自定义 `AWMAgentLoop` 注册名（也可按样本在 `non_tensor_batch["agent_name"]` 指定）|
|`actor_rollout_ref.rollout.multi_turn.enable`|`false`|必须设为 `true`|
|`actor_rollout_ref.rollout.multi_turn.format`|`hermes`|保持 `hermes`，匹配 `Qwen3-4B-Instruct-2507` 原生 `<tool_call>` JSON 协议|
|`actor_rollout_ref.rollout.multi_turn.max_tool_response_length`|`256`|**高频踩坑点**：256 会把 AWM 工具返回的 JSON 列表拦腰截断，必须上调至 `2048–4096` 并保留 `tool_response_truncate_side: middle`|
|`actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode`|`strict`|保持 `strict`，在首个 step 立即暴露模板/BPE 漂移|
|`actor_rollout_ref.rollout.multi_turn.max_parallel_calls`|`1`|单轮需并行多工具调用时上调至 `4–8`|

### 2.3 `colocate_async`、`external_kv_cache_invalidation=salt` 与 `algorithm.filter_groups` 源码踩坑

`verl` 自 v0.9+ 将统一 V1 Trainer（`verl/trainer/ppo/v1/`）设为默认入口（PR `#6710`/`#6823`），`colocate_async` 实现在 `verl/trainer/ppo/v1/trainer_colocate_async.py` 的 `PPOTrainerColocateAsync` 中。其调度通过 `FullyAsyncLLMServerClient` 默认开启 Partial Rollout：`on_sample_end()` 调用 `abort_replicas()` 暂停未完成请求并保留已生成 token 与 logprobs，随即调用 `sleep_replicas()` 释放权重与 KV Cache 供 FSDP2 训练；`on_step_end()` 调用 `update_weights(self.global_steps)` 同步新权重并调用 `resume_generation_replicas()` 唤醒推理，未完成轨迹在最新权重下重算前缀 KV 后继续生成。在官方 4 节点 Qwen3.5-35B-A3B 150 步对比中，`colocate_async` 相比 `sync` 将总耗时从 22.79 h 压缩至 14.72 h（-35.4%），总吞吐从 12,053 提升至 18,852 tokens/s（+56.4%），几乎追平 `separate_async`（14.10 h，-38.1%）且免去了拆卡损耗。配置时需留意水位参数在迭代中存在历史改名：旧版源码为 `trainer.v1.colocate_async.num_warmup_batches`，2026 年 12 月最新文档已定名为 **`trainer.v1.colocate_async.watermark_batches`**（如设为 `1` 或 `2`，支持小数），请以本地检出版本的 `verl/trainer/config/` 为准。陈旧度控制统一位于 `trainer.v1.sampler`：`max_off_policy_threshold`（默认 `8`，按模型版本计，`null` 关闭）、`max_off_policy_strategy`（默认 `drop`，设 `wait` 时阈值需 ≥ 2）与 `poll_interval`（默认 `2.0` 秒），并通过 `training/off_policy/trajectory_spans/*` 与 `trajectory_staleness_worst/*` 监控单条轨迹的跨版本漂移。

`external_kv_cache_invalidation=salt`（PR `#8323`，配置键 `actor_rollout_ref.rollout.external_kv_cache_invalidation`，默认 `reset`）在 `verl/checkpoint_engine/base.py` 与各推理适配器中实现了基于权重版本的逻辑缓存隔离。请求经过服务暂停闸门时会被注入 `<run_id>:<global_steps>` 形式的原生 `cache_salt` 混入前缀块哈希，同时 vLLM 休眠时接收 `reset_connector=False`，使外部 KV 存储无需全局硬清空而交由后端 LRU 自然淘汰旧块。该特性存在三项硬约束：第一，vLLM 必须高于 `0.33.0`（含 PR `vllm#57810`）才能在休眠时保留外部连接器缓存，否则退化为重置并输出告警，且每次权重更新必须传入 `global_steps`；第二，vLLM 端仅支持按块哈希寻址的连接器（`MooncakeStoreConnector`、`OffloadingConnector`、`LMCacheMPConnector`、`HF3FSKVConnector`），按 token ID 寻址的 **`LMCacheConnectorV1` 会在启动时被拒绝**，且暂不支持 PD 分离与跨运行断点复用；第三，**`salt` 模式下 GPU 本地 KV Cache 每次权重更新/休眠仍会被物理清空**。因此在单机 4×4090 上，仅当你开启 CPU 内存 KV 卸载（`OffloadingConnector` + `kv_offloading_size`）且预留了不小于单步全部前缀块的外部容量时，`salt` 才具备工程收益；纯 GPU 本地 KV Cache 保持默认 `reset` 即可。

在 `algorithm.filter_groups` 动态采样组过滤上，V1 入口位于 `verl/trainer/ppo/v1/trainer_base.py`（`_resolve_filter_groups_metric`）与 `verl/trainer/ppo/v1/replay_buffer.py`（`_dapo_filtered_keys`），PR `#7792`（2026-09-08）已将 `algorithm.filter_groups.metric` 默认值改为 `"reward"`（直接读取 `rm_scores` 中未经 KL 修正的规范奖励）。社区源码审计（`Jackie2049/perpetual-learning`）暴露了 `verl` 文档与 V1 实现之间严重的不自洽：

|**algorithm.filter_groups.metric 取值**|**V1 源码实际行为（replay_buffer.py:_dapo_filtered_keys）**|**失败时机与实战影响**|
|---|---|---|
|`reward`（默认）|直接读取 `rm_scores` 规范奖励，不查询 `reward_extra_info`|正常执行；但在“结果 + 格式/长度塑形”复合奖励下存在严重语义失配（见下文 `arXiv:2609.13866`）|
|`seq_reward` / `seq_final_reward` / `response_filter`|在 V1 代码中**零写入点**（旧 `verl-recipe` 遗留，文档 `docs/algo/dapo.md` 与 `algorithm.py` 注释未清理）|配置校验不拦截，但在**第 1 个训练步直接抛 `RuntimeError: Finished groups are missing DAPO metric`**|
|`score`|仅 `math_dapo` scorer 返回字典写入 `score`；其余默认 scorer 返回 `float`，静态分支只写 `acc`|更换数据集或使用返回 `float` 的 scorer 时第 1 步崩溃|
|自定义键（如 `task_verified`）|从 `extra_fields["reward_extra_info"]` 查字面键；组内**只要 1 条轨迹缺失该键**即整组抛错|**完全支持**，前提是 `custom_reward_function` 对每条样本稳定返回含该键的字典（如 `{"score": ..., "task_verified": 0.0|

同时，`trainer_base.py` 在启用 `algorithm.filter_groups.enable=true` 时还有两条硬检查：奖励必须在采样期流式可用（规则奖励或 `reward.reward_model.enable_resource_pool=True`，同卡 RM 会触发 `AssertionError`），且旧键 `algorithm.filter_groups.max_num_gen_batches` 在 V1 内置 dataloader 中**已被忽略并告警**，应改用 `max_inflight_gen_batches` 控制并发上限。更重要的是算法层面的实证警示：`arXiv:2609.13866` 在 `verl` 原生训练器上测得，当复合奖励叠加了连续塑形项时，若直接拿塑形后的总分做组过滤，由于塑形扰动让“全错组”不再同分，40 步内的动态重采样触发次数从 29/40 骤降至 0/40，精确匹配率（EM）从 **0.763 暴跌至 0.160**（受控测量为 0.754 → 0.040）。因此在 AWM-1K 多轮工具训练中，务必在自定义奖励字典中单独写入纯净的二元验证键（如 `"task_verified"`）并绑定 `algorithm.filter_groups.metric=task_verified`。

### 2.4 vLLM 放开 `max_logprobs=64/128` 的开销实测与已知硬限制

需要说明，截至 2026 年 12 月公开社区**尚无针对 RTX 4090 + Qwen3-4B 放开 `max_logprobs=64/128` 的系统性独立吞吐微基准**；以下工程判断综合自 `verl`、`NeMo-RL`、`vLLM` 官方文档与 Issue 追踪数据以及张量传输一阶测算。vLLM 默认 `max_logprobs=20`（设为 `-1` 允许全词表输出，每 token 约 1.2 MB 极易 OOM）。每 token 记录 top-k 需存储 `int32` ID（4 B）与 `fp32` logprob（4 B），即 `8k` 字节，因此 `k = 32 / 64 / 128` 分别对应 `256 / 512 / 1024 B/tok`。`NeMo-RL` 文档给出 32K 位置在 `K = 128` 时占用 32 MiB，`verl` 文档估算 GPU 侧新增显存开销约占模型显存的 ~1%，并通过 PR `#8689` 的扁平列表采样 logprob 读取将 rollout 墙钟时间削减了约 10%。按 512 条轨迹（64 prompt × 8 rollout）一阶测算，4K 有效生成长度的 jagged 载荷在 `k = 32 / 64 / 128` 下分别占用主机内存 0.50 / 1.00 / 2.00 GiB，展开为 `[B, P+R, k]`（8K 总长）时则占 1.00 / 2.00 / 4.00 GiB。

在工程部署时，必须重点防范 vLLM 放开 `max_logprobs` 引发的 4 个已知限制：

1. **Warmup 阶段 KV 显存扣留（`vllm#68184`、`vllm#73317`）**：`vllm/v1/worker/gpu/warmup.py` 只要检测到 `max_logprobs != 0`，就会在 KV 容量评估步骤将 `prompt_logprobs` 设为 `max_logprobs` 并分配临时全词表 FP32 缓冲，在 `vllm#68184` 的 ROCm/GPU 剖析追踪中推高了 1.73 GiB 的 `torch_reserve_growth`（整体扣留 2.7 GiB 显存），在低内存 CPU 环境还会因编译 Triton `compute_topk_scores()` 触发全局 OOM。升级至 **vLLM ≥ 0.35.0** 可获得 PR `#64841`、`#64914`（降低分块 prompt logprobs 峰值显存并限制 `torch.topk` 行数）与 `#62560` 的缓解，但 `vllm#73317` 查证 v0.35.0 的 `warmup.py` 仍按 `max_logprobs` 推导 `prompt_logprobs`，因此 24 GB 卡仍需保守设置 `gpu_memory_utilization`（如 `0.55`）且避免无意义抬高 `max_logprobs`。
    
2. **LoRA 服务混合 `logprobs=128` 评分触发 100% 崩溃（`vllm#68107`）**：在 vLLM `0.33.0`（4/4 失败）与 `0.34.0`（6/6 失败）中，若开启 `--enable-lora` 且未显式传 `--lora-target-modules`，即便适配器不含 `lm_head`，模型管理器也会用 `LogitsProcessorWithLoRA` 包裹 logits 层；当同一服务混合 LoRA 生成与 `prompt_logprobs`（`logprobs=128`）请求时，分块 prompt logits 行数与 sampler `prompt_mapping_meta` 失配导致崩溃。显式传 `--lora-target-modules` 或彻底采用合并权重推理（即 `verl` `model.lora.merge=true`，0/2 失败）可彻底避开。
    
3. **`logprobs_mode=processed_logprobs` 强制语义对齐**：ServiceNow 2026 年 5 月的 vLLM V0→V1 迁移排查报告与 `vllm#42259` 均证实，vLLM V1 默认返回过滤与温度缩放之前的 `raw_logprobs`，直接破坏离策略比率语义。启用 Score Centering 必须显式锁定 `actor_rollout_ref.rollout.logprobs_mode=processed_logprobs`。
    
4. **词表越界校验缺口（`vllm#64291`）**：正值 `max_logprobs > vocab_size` 会绕过校验并在 `torch.topk` 触发运行时崩溃，对 Qwen3（词表 151,936）保持 `topk_log_probs` 为 `64` 或 `128` 即可安全规避。
    

### 2.5 4×RTX 4090 + Qwen3-4B LoRA 推荐最小可用配置骨架

综合上述接口契约与避坑项，在完成多轮 `topk_log_probs` 定向补丁后，单机 4×RTX 4090 运行 `verl` V1 异步训练的核心 Hydra 配置骨架如下：

YAML

```yaml
trainer:
  use_v1: true
  n_gpus_per_node: 4
  nnodes: 1
  v1:
    trainer_mode: colocate_async
    colocate_async:
      watermark_batches: 1                # 旧版分支核对 num_warmup_batches
    sampler:
      max_off_policy_threshold: 8
      max_off_policy_strategy: drop
      poll_interval: 2.0

algorithm:
  adv_estimator: grpo
  norm_adv_by_std_in_grpo: false          # 规避标准差/长度归一化引起的在策略偏置
  use_kl_in_reward: false
  filter_groups:
    enable: true
    metric: task_verified                 # 由自定义奖励函数返回纯净二元验证键
  rollout_correction:
    bypass_mode: true
    loss_type: reinforce
    score_centering: true
    rollout_is: token                     # 推荐 SC+TIS，再叠加 RSC 逆向 KL
    rollout_is_threshold: 2.0
    rollout_is_batch_normalize: false
    rollout_rs: null

actor_rollout_ref:
  model:
    path: Qwen/Qwen3-4B-Instruct-2507
    use_remove_padding: true
    enable_gradient_checkpointing: true
    use_fused_kernels: true               # 避免 unfused inplace_backward=False OOM
    fused_kernel_options:
      impl_backend: triton
    lora_rank: 32
    lora_alpha: 32
    target_modules: all-linear
    lora:
      merge: true                         # 规避 #4033 慢4倍、#6454 与 vllm#68107
      dropout: 0.0                        # 确保激活重算前反向一致
  actor:
    strategy: fsdp2
    use_rollout_log_probs: true
    use_dynamic_bsz: true
    ppo_max_token_len_per_gpu: 8192
    optim:
      lr: 1.0e-5
    policy_loss:
      loss_mode: bypass_mode
    fsdp_config:
      param_offload: false                # 4B 4卡分片每卡约 1.87 GiB，优先保吞吐
      optimizer_offload: false            # LoRA r=32 每卡优化器状态约 0.25 GiB
      offload_policy: false               # 严禁与 layered_summon 同开 (#5390)
      pad_to_length: false
  rollout:
    name: vllm
    tensor_model_parallel_size: 1         # 4卡 = 4个独立 TP=1 副本，避开 PCIe TP 通信开销
    gpu_memory_utilization: 0.55
    calculate_log_probs: true
    logprobs_mode: processed_logprobs
    temperature: 1.0
    top_k: 64                             # 配合 #8196 支持集对齐，实现零尾误差精确居中
    top_p: 0.95
    topk_log_probs: 64
    free_cache_engine: true
    external_kv_cache_invalidation: reset # 纯 GPU 本地 KV 无需 salt
    agent:
      num_workers: 8
      agent_loop_config_path: ./configs/awm_agent_loop.yaml
    multi_turn:
      enable: true
      format: hermes
      max_assistant_turns: 15
      max_tool_response_length: 2048
      tool_response_truncate_side: middle
      tokenization_sanity_check_mode: strict
```

## 三、2026 Score Centering 家族（`SC` / `SFC+KL` / `RSC`）PyTorch 实现细节与超参汇总

### 3.1 三大路线机理与实测收益横评

2026 年 9 月至 11 月间，Score Centering 演进出三条定位清晰的算法路线：**原版 SC**（`arXiv:2609.20807`，Together AI）、**SFC+KL**（NormalUhr，2026 年 10 月）与 **RSC**（`arXiv:2611.21791`，`BiEchi/rsc`）。三者的共同理论起点是：当训练策略 $p_\theta$ 与采样策略 $q_\phi$ 存在偏差（量化 TIM 或异步陈旧度）时，策略梯度 $\mathbb{E}_{q_\phi}[A \nabla_\theta \log p_\theta]$ 会混入基线漂移项 $\bar{A}_q (\mathbb{E}_{q_\phi}[J_\theta] - \mathbb{E}_{p_\theta}[J_\theta])$，而将分数函数在采样分布下居中为 $\tilde{s}_{q,\theta}(a) = J_\theta(a) - \mathbb{E}_{v \sim q_\phi}[J_\theta(v)]$ 可精确消去该漂移。然而，Fei Tian 的误差分解博客与后续研究共同指出：纯 SC 只消除了基线漂移（Gap A），仍留下两项随策略距离放大的偏差——当前步的词元权重偏差（Gap B，按 $q_\phi$ 而非 $p_\theta$ 加权）与多轮轨迹的前缀/延续分布偏差（Gap C）。三条路线的分歧正源于对 Gap B 与 Gap C 的不同治理策略：

|**维 度**|**原版 SC / SC+TIS (arXiv:2609.20807)**|**SFC+KL (NormalUhr, 2026-10)**|**RSC / RSC+TIS (arXiv:2611.21791, BiEchi/rsc)**|
|---|---|---|---|
|**核心损失 / 梯度形式**|先加权再居中：$-A\big(\operatorname{sg}[w_y]\log p_y - \sum_{v \in H}\operatorname{sg}[q_v w_v - \alpha p_v]\log p_v\big)$|弃用 IS 比率，叠加**前向 KL** $D_{\mathrm{KL}}(q_\phi \| p_\theta)$：$g = \operatorname{Cov}_{q_\phi}(A, J_\theta) + \beta_t(\mathbb{E}_{q_\phi}[J_\theta] - \mathbb{E}_{p_\theta}[J_\theta])$|在 SC 或 SC+TIS 上加**词元级逆向 KL** $\beta \operatorname{KL}(\pi_\theta \| \mu)$，引入独立截断 $\rho_{\mathrm{KL}} = \min(\rho, c_b)$；无截断 MC 项为 $\beta \cdot \operatorname{sg}(\rho \log \rho)\log p$|
|**KL 方向与理论角色**|无显式 KL（依赖 TIS/MIS 截断）|**Forward KL**（mode-covering），梯度方向恰好等于 SFC 剥离的漂移方向，解耦奖励学习与策略锚定|**Reverse KL**（mode-seeking），在行为历史附近锚定目标，给出**与序列长度 H 无关**的前缀比率界（无 KL 时需 $O(1/H)$ 词元半径）|
|**重要度采样（IS）态度**|量化失配可单用 SC；高陈旧度建议组合 SC+TIS/MIS|反对与 TIS 混用（高异步陈旧度下 SFC+TIS 因截断偏置与方差出现**响应长度膨胀并崩溃**）|同时支持 RSC（无 IS）与 **RSC+TIS**；6 项 Agent 基准中 **RSC+TIS 综合最强**|
|**代表性实测结果**|Qwen3-30B-A3B INT8+INT4 KV 数学达 30%（TIS 12%，其余 < 5%）|7 组高陈旧度（均龄 50–370 步）异步实验**唯一全部跑完**，5/7 最高分|6 项 Agent 任务全榜第一：AppWorld 较 SC/SC+TIS 提升 **14.3%**、BabyAI 达最强基线（IS-PPOClip）**9.9×**；论文摘要及第三方解析报告 Crafter +52%、全异步 SWE Config B +127%（无 IS）/+51%（TIS）|
|**4×4090 多轮工具推荐度**|基础底座（`verl` 已内置），但多轮分支易受延续漂移影响|适合极高陈旧度异步流（`e_t > 50`）或希望彻底弃用 IS 的场景|**AWM-1K 多轮工具最优目标**：专克多轮分支延续偏差，且可在 `verl` `bypass_pg_token_tis_sc` 上轻量叠加|

### 3.2 AdamW + LoRA 场景下的 $\beta_0$ 与 Staleness Scaling 超参经验

需要明确交代证据边界：截至 2026 年 12 月，原版 SC（`arXiv:2609.20807`）、NormalUhr `SFC+KL` 与 RSC（`arXiv:2611.21791`）三份一手文献**均未发布针对“AdamW + LoRA”组合的独立 $\beta_0$ 消融扫描数据**。现有公开的一手实验锚点包括：Marek & Ryabinin 核心扫描采用全参 SGD（`lr = 1e-2`）；NormalUhr 在 Qwen3-0.6B Countdown（4-prompt slices）上验证了全参 AdamW（`lr = 1e-6`），并提出按 token 年龄 $e_t$（采样器与训练器权重相差的优化步数）平方根反比衰减的日程：

$$\beta_t = \begin{cases} 0, & e_t = 0, \\ \beta_0 / \sqrt{e_t}, & e_t \ge 1, \end{cases}$$

其中高陈旧度异步实验（均龄 50–370 步）统一采用 $\beta_0 = 0.3$，同步量化采样器实验（`staleness = 64`）采用 $\beta_0 = 0.03$；RSC 则按任务族设定固定 $\beta$（未做刷榜式细调），并在刷新行为策略时同步更新逆向 KL 参考分布 $\mu$。而在 LoRA 与 Qwen3-4B RL 学习率标定方面，SkyRL Beam 配方对 LoRA（`r = 64, alpha = 64`）取 `1e-5`、全参取 `1e-6`（约 10 倍），`verl` Issue `#5094` 建议 LoRA 学习率在 `5e-6`–`2e-5` 区间，`arXiv:2606.03892` 对 Qwen3-4B 全参多轮工具 RL 选定 `lr = 1e-6` 与固定 KL 系数 `0.01`。

将上述锚点折算至 **4×4090 + Qwen3-4B LoRA（`r = 32, alpha = 32`，AdamW，`colocate_async`）** 时，必须考虑两个关键工程差异：其一，`colocate_async` 在 `max_off_policy_threshold = 8` 下的实际陈旧度通常落在 `e_t = 1–4`，远小于 NormalUhr 的 50–370 步，若在 `e_t = 1` 时直接套用 $\beta_0 = 0.3$ 会把 LoRA 适配器的有效策略更新过度拉回；其二，AWM-1K 多轮分支任务的延续偏差显著高于单轮数学题。据此给出以下起步超参建议（属基于上述实证锚点的工程外推，上线后需按 `actor/ppo_kl` 与回复长度曲线微调）：

|**路线模式**|**推荐起步超参（Qwen3-4B LoRA r=32, AdamW）**|**调参观测判据与升降策略**|
|---|---|---|
|**首选：RSC + Token-TIS**（叠加于 `verl` `bypass_pg_token_tis_sc`）|`lr = 1e-5`（`wd = 0.01`, `grad_clip = 1.0`）；`rollout_is_threshold = 2.0`；逆向 KL $\beta$ 从 `0.01–0.03` 起步，截断上限 `c_b = 2.0–5.0`；跨多步缓冲时可乘 $1/\sqrt{\max(e_t, 1)}$|若 `actor/ppo_kl > 0.05` 或工具调用格式恶化，将 $\beta$ 上调至 `0.05–0.1` 或把 `lr` 降至 `5e-6`；同时设 `norm_adv_by_std_in_grpo=false`|
|**备选：纯无 IS 的 SFC+KL**（当高陈旧度下 TIS 引发长度膨胀时切换）|关闭 TIS（`rollout_is = null`）；前向 KL 系数按 $\beta_t = \beta_0/\sqrt{e_t}$（`e_t = 0` 时为 `0`），在 `e_t ≤ 8` 区间 $\beta_0$ 从 `0.03–0.10` 起步|仅当异步陈旧度拉大至 `e_t > 30` 时再逐步向 NormalUhr 默认值 `0.3` 靠拢|

### 3.3 `topk = 32/64/128` 尾概率偏差表现：Modeled Tail vs MC 采样 vs Support Replay

原版 SC（`arXiv:2609.20807` §4.1、附录 A.4）通过训练器分布按比例拟合未记录的尾概率质量（$\rho = q_{\mathrm{tail}} / \max(p_{\mathrm{tail}}, \epsilon)$），并报告在 Countdown 与 INTELLECT-2 数学任务上 `k = 128` 甚至 `k = 32` 均可匹配全词表精确居中。但后续三项分析揭示了拟合尾部在多轮工具调用中的潜在短板：第一，社区技术解析（`pufanyi`、`Fei Tian`）指出，当尾部词元的 score 范数很大时，即便尾质量很小也会残留不可忽视的漂移；而在工具调用 JSON 语法（花括号、键名、引号）等低熵位置，$p_{\mathrm{tail}}$ 逼近 0 会放大 $\rho = q_{\mathrm{tail}}/\max(p_{\mathrm{tail}}, \epsilon)$ 在 FP32 下的精度抖动与 clamp 截断偏置；第二，RSC（`arXiv:2611.21791` §5.2）在复杂任务上的消融显示，使用 32 或 64 个独立辅助样本的无偏蒙特卡洛居中（Monte Carlo Centering）在每一组对照中均取得了高于 Top-128 拟合尾部基线的最终评测分；第三，NormalUhr 载荷实测表明，将 `top-128` 压至 `top-32` 可把单批载荷从 2,074 MB 骤降 74% 至 538 MB，但在高熵探索期风险更高，而补加随机尾样本（`top-64 + 64 tail` 或 `top-32 + 96 tail`）又会使采样耗时上升 13%–18%（4.28 s → 4.82–5.03 s）。

针对 4×4090 与 `verl`（含 PR `#8196`），**最优解不是纠结 `k = 32/64/128` 的拟合尾近似误差，而是用 Sampler Support Replay 直接消灭尾概率**。具体做法是在 rollout 阶段设定有界截断采样 `top_k = 64, top_p = 0.95` 且令 `topk_log_probs = 64`（满足 `topk_log_probs >= top_k`）：此时经过滤的真实采样支撑集 $S_q$ 不超过 64 个词元，head 覆盖 100% 的概率质量，尾质量严格等于 0（$\rho = 0$），训练器只需在 $S_q$ 上重归一化即可实现**零尾近似偏差的精确 Score Centering**，同时主机内存与通信开销仅为 `k = 128` 的一半。仅当实验协议强制要求无截断采样（`top_k = -1, top_p = 1.0`）时，再退回 `topk_log_probs = 64` 或 `128` 配合拟合尾。

### 3.4 分块重算（Activation Checkpointing）下实现采样词元 MC 逆向 KL 的工程注意事项

在 `verl` `bypass_pg_token_tis_sc` 之上叠加 RSC 逆向 KL $\beta \operatorname{KL}(p_\theta \| q_\phi)$ 时，相比全词表解析计算需要物化 `[T, 151936]` 分布，采用 `BiEchi/rsc` 的**采样词元蒙特卡洛（MC）逆向 KL 估计器**只需复用已有单 token 的 `log_p` 与 `rollout_log_p`，在分块 LM Head 与激活重算下显存近乎零增量，但实现上必须严守 5 条工程铁律：

1. **去掉无截断情形下的冗余 `+1` 常数项，并妥善处理截断帽与掩码安全**：逆向 KL 对 logits $z_\theta$ 的精确梯度为 $\sum_v p_\theta(v)(\log \rho_v - \operatorname{KL}) \nabla_\theta z_\theta(v)$。在 $a \sim q_\phi$ 采样下，因为 $\mathbb{E}_{v \sim p_\theta}[\nabla_\theta \log p_\theta(v)] = 0$，`BiEchi/rsc` 给出的无截断代理损失 `beta * stop_gradient(rho * log(rho)) * logp` 与直接求导得到的 `beta * stop_gradient(rho * (log(rho) + 1)) * logp` 期望严格相等；在 1,000 词表合成分布上的数值验证中，前者与解析梯度最大绝对误差仅为 `1.04e-17`，且单样本梯度 L2 迹方差从 `1.5290` 骤降至 `0.1266`（降低 12.1 倍）。需注意：当对 $\rho_{\mathrm{KL}} = \min(\rho, c_b)$ 施加有限截断帽 $c_b$ 时，$\mathbb{E}_q[\rho_{\mathrm{KL}} \nabla \log p]$ 不再严格为零，但截断能防止低概率长尾词元的 $\rho \log \rho$ 引发梯度爆炸。实战中务必全程使用 FP32、先按 `response_mask` 清零后再 `exp` 防止 padding/tool 位溢出 NaN：
    
    Python
    
    ```python
    log_rho = (log_p.float() - rollout_log_p.float()).clamp(-20.0, 20.0)
    log_rho = torch.where(response_mask.bool(), log_rho, torch.zeros_like(log_rho))
    rho = torch.exp(log_rho)
    rho_kl = torch.clamp(rho, max=c_b)          # 建议 c_b = 2.0~5.0
    mc_rev_kl_loss = beta * (rho_kl * log_rho).detach() * log_p.float()
    ```
    
2. **用分块融合输出头将峰值锚定在 `[tile × V]`**：切勿把完整的 `[T, V]` logits 暴露在 PyTorch 主计算图中。开启 `verl` 的 `use_fused_kernels=true`（`triton`），让融合输出头按 tile 分块仅返回带梯度的单 token `log_prob` 与 `topk_log_probs`，再在外层组合 `sc_correction` 与 `mc_rev_kl_loss`。
    
3. **消除激活重算（Activation Checkpointing）中的前反向随机性漂移**：开启 `enable_gradient_checkpointing=true` 后，若模型内部存在未锁定或受重算影响的随机操作（如 `lora.dropout > 0`），前向进入 `.detach()` 权重计算的 `log_p` 与反向重算时的 `log_p` 将出现数值分歧，破坏零均值居中性质。务必锁定 `lora.dropout=0.0`。
    
4. **FSDP2 严禁 Reentrant Checkpointing，且勿对 `lm_head` 挂载 LoRA**：FSDP2（`fully_shard`）要求非重入式激活检查点（`use_reentrant=False`，与 DeepSpeed ZeRO-3 相反）；同时融合 LM Head 普遍拒绝挂载 LoRA 的 `lm_head`，保持输出头冻结即可。
    
5. **Micro-Batch 级日志即时 `.detach().item()`**：`actor/mc_rev_kl` 与 `actor/sc_correction` 等监控标量必须随每个 micro-batch 立即脱离计算图，否则会把重算子图滞留在 4090 显存中直至 OOM。
    

## 四、`OpenEnv` AWM-1K 高并发部署与 `BFCL v4` (`Qwen3-4B-Instruct-2507`) 评测实操避坑

### 4.1 `OpenEnv` AWM-1K 隐藏数据质量陷阱与训练前清洗清单

Snowflake 与 UNC 开源的 `AgentWorldModel-1K`（`Snowflake/AgentWorldModel-1K`，ICML 2026，2026 年 5 月并入 `openenv/OpenEnv` 的 `envs/agent_world_model_env`）涵盖 1,000 个合成 MCP 环境、35,062 个工具与 10,000 个 SQLite 状态验证任务（平均每环境 18.5 张表、129 条初始数据、约 1,985 行 FastAPI+SQLAlchemy+MCP 代码与 35.1 个工具）。然而，结合 GitHub Issues、独立安全/环境审计与 OpenReview 审稿记录，**未经清洗直接把原始 10,000 任务灌入 RL 训练会导致严重噪声与奖励黑客（Reward Hacking）**。

首先，`Snowflake-Labs/agent-world-model#10` 复现发现公开 1,000 个环境中有 **225 个（约 22.5%）** 每次验证均 100% 稳定抛出 `server_error`，根因是 `gen_sample.jsonl` 中存在非法转义或畸形 `INSERT` 语句导致建库失败；作者回复确认合成管线为压缩成本容忍了最高 10% 的生成错误（论文训练期观测到约 4% `server_error`）。其次，`Snowflake-Labs/agent-world-model#16` 指出部分环境的初始数据库已经满足目标状态，而 2026 年 10 月 22 日的独立全量审计（`openenv/OpenEnv#1475`）进一步量化证实：**10,000 个任务中有高达 1,681 个（16.81%）的 `code` 验证器在未做任何工具调用的原始初始库上直接返回 1.0 满分**（社区修复 PR `#1477` 已合入 `openenv/OpenEnv`）。此外，ICML 2026 OpenReview 审稿记录还披露抽样环境中有约 74% 存在至少 1 处逻辑/边缘缺陷（均值超过 4 处/环境）。另需说明，仓库中的 Issue `#13`（_Question about evaluation parameters and unusual results on Qwen3-4B-Base_）与 `#15`（_Missing data details for GRPO experiments_）均处于 Open 状态（受公开归档范围所限，本文未能读取 `#13` 的完整评论正文），反映社区在复现 Qwen3-4B 基座评估配置与论文 GRPO 子集筛选时存在信息缺口，且需留意论文训练起点为 Qwen3 **Thinking** 系列模型，而非本方案的非思考版 `Qwen3-4B-Instruct-2507`。

正式启动训练前，务必执行 3 步离线准入清洗：

1. **升级并执行全库建库健康扫描**：拉取包含 PR `#1477` 的 `openenv/OpenEnv`，对全部 1,000 个场景执行一次 `reset()` 探针，直接剔除所有建库或子进程启动报 `server_error` 的环境（过滤 `#10` 的约 225 个损坏环境）。
    
2. **执行零动作防作弊过滤（Zero-Action Probe）**：对每个幸存任务在 `reset()` 后不调用任何业务工具直接执行 `verify(verifier_mode="code")`，丢弃全部返回 `reward > 0` 的任务（等价于 `openenv validate` 的 `semantic.floor_gap` 语义校验，彻底阻断 `#1475`/`#16` 假正例）。
    
3. **选择与硬件匹配的验证模式**：在 4×4090 单机实战中优先使用零外部 API 成本的确定性 **`verifier_mode="code"`**（由带 `rlimits` 沙箱的 `server/_verifier_runner.py` 对比 `{scenario}_initial.db` 与 `{scenario}.db`）；若需采用论文推荐的 `verifier_mode="sql"`（SQL 提取状态差异 + LLM-as-a-Judge），请通过 `OPENENV_AWM_LLM_BASE_URL/API_KEY/MODEL` 指向独立推理 API，切勿在满载的 4×4090 上同卡抢占显存。
    

### 4.2 单机高并发部署最佳实践：`/dev/shm`、多 Worker 与 SQLite WAL 状态哈希

OpenEnv 的 `envs/agent_world_model_env` 采用“单主控 WebSocket 服务 + 每会话独立场景子进程”架构：通过 `PYTHONPATH=src:envs uv run uvicorn envs.agent_world_model_env.server.app:app --host 0.0.0.0 --port 8899` 拉起服务后，每个 `AWMEnv.reset()` 会在会话目录生成 `{scenario}_initial.db`、`{scenario}.db`、`server.py` 与 `server.log`，并派生独立的场景 FastAPI+MCP 子进程；官方 `examples/agent_world_model/example_stress_test.py` 使用 `--scale 1024 --concurrency 64` 压测，默认 `server/config.py` 允许 `MAX_CONCURRENT_ENVS = 10000`。需要说明，OpenEnv 官方文档并未内置 `/dev/shm` 挂载脚本或逐轮数据库状态哈希接口；结合该服务的每会话子进程落盘特征与 SQLite WAL 底层机制，单机高并发落地应遵循以下三项系统工程实践：

1. **全量会话目录落盘 `/dev/shm` 并收紧空闲清理守护进程**：64–256 路并发反复复制初始化 SQLite `.db` 并写入 `server.log`，落在宿主机磁盘或容器 OverlayFS 上极易因 `fsync` 抖动触发 `READY_TIMEOUT` 超时。启动容器时应配置 `--shm-size=32g` 并在拉起 OpenEnv 前导出 `TMPDIR=/dev/shm/awm_sessions`；每个回合结束严格调用 `done(keep_session=False)` 清理目录；同时必须通过环境变量收紧默认过宽的清理阈值（默认 `ALLOWED_IDLE_SESSIONS = 3000`、`MAX_IDLE_TIME = 600s`，在 `verl` Partial Rollout abort 异常断连时极易撑爆内存盘），并定时轮询 `curl http://localhost:8899/stats` 监控 `total_sessions` 与 `max_idle_s`：
    
    Bash
    
    ```shell
    mkdir -p /dev/shm/awm_sessions
    export TMPDIR=/dev/shm/awm_sessions
    export OPENENV_AWM_ALLOWED_IDLE_SESSIONS=128
    export OPENENV_AWM_MAX_IDLE_TIME=180
    export OPENENV_AWM_CLEANUP_INTERVAL=5
    export OPENENV_AWM_READY_TIMEOUT=60
    export OPENENV_AWM_MAX_PORT_RETRIES=10
    ```
    
2. **严禁单实例 `uvicorn --workers N`，改用多端口独立单 Worker 分片**：主控进程在内存中维护 WebSocket 会话表、活跃子进程句柄与 `/stats` 统计，直接给 `uvicorn` 传 `--workers 8` 会导致重连路由错乱、统计分裂与本地子进程端口冲突。由于业务代码与 SQLite 查询均在独立子进程中执行，主控本身仅做异步 I/O 转发，64–128 并发用单进程 `uvicorn` 即可胜任；超过 256 并发时应启动 4 个独立的单 worker 进程监听 `8891–8894` 端口，由 `AWMAgentLoop` 按 `trajectory_id % 4` 静态粘性路由，同时调高 `ulimit -n 65535` 与内核临时端口范围（`net.ipv4.ip_local_port_range="20000 65000"`）。
    
3. **SQLite WAL 模式下的一致性每轮数据库状态哈希读取**：若需计算每轮工具执行后的数据库状态哈希（用于检测无效空操作、状态去重或过程奖励），严禁直接对 `{scenario}.db` 原始字节求 `sha256sum`——在 WAL 模式下，已提交事务暂存在 `{scenario}.db-wal`（共享内存索引位于 `-shm`），未 checkpoint 前读主 `.db` 字节会漏掉最新写入，且 SQLite 页头变更计数器与 freelist 会让逻辑等价的库产生不同文件哈希。正确做法是在场景连接侧开启 `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000;`（并在长回合间隙按需执行 `PRAGMA wal_checkpoint(TRUNCATE)` 防止 `-wal` 持续膨胀）；每轮工具返回后，通过 SQLite 原生只读 URI 连接（`sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)` 配 `PRAGMA busy_timeout=5000`）借助引擎 MVCC 视图自动合并 `-wal`，按表名排序查询 `sqlite_master` 并将每张表按主键或全部列 `ORDER BY` 导出做规范化 JSON SHA-256 哈希。对于平均 18.5 张表、129 条记录的轻量库，在 `/dev/shm` 上只读扫描兼具绝对逻辑一致性与低开销。
    

### 4.3 `BFCL v4` (`Qwen3-4B-Instruct-2507`) 评测实操命令与解析避坑

`ShishirPatil/gorilla`（`bfcl-eval`，建议 `pip install bfcl-eval>=2026.3.23` 以囊括 PR `#1126` 对 Qwen3 多轮工具历史的模板修复）已原生收录 `Qwen/Qwen3-4B-Instruct-2507`。该模型仅支持非思考模式（non-thinking），并遵循 **Hermes 风格 `<tool_call>` JSON 格式**（切勿误配为 Qwen3-Coder / Qwen3.5 / Qwen3.8 所用的 `qwen3_xml` 或 `qwen3_coder`）。评测 RL 训练产出的 LoRA 权重前，务必先通过 PEFT `merge_and_unload()` 合并为标准 BF16 HF 目录，因为社区排查记录显示 vLLM 挂载 LoRA 服务存在零报错静默退化回基座权重的风险（部署前应用 `temperature=0, logprobs=5` 做 5 秒基座差分核验）。

合并权重后，使用 vLLM 本地评测存在**两条互斥路径，绝对不可混用参数**：

**路径 A：vLLM OpenAI Chat Server 路径（`--enable-auto-tool-choice --tool-call-parser hermes`）**。该路径走 `/v1/chat/completions`，由 vLLM 的 `hermes` 解析器把模型输出转为结构化 `message.tool_calls`，适合端到端验证线上 OpenAI Function Calling 服务表现。因为 `gorilla#1396` 显示 `bfcl-eval` 尚未提供自定义 OpenAI 模型的 CLI 注册参数，需在 `bfcl_eval/constants/model_config.py` 的 `MODEL_CONFIG_MAPPING` 中新增一条指向 `OpenAICompletionsHandler` 且同时设 `is_fc_model=True`、`underscore_to_dot=True` 的配置（注意不要传 `--reasoning-parser deepseek_r1`，因 2507 Instruct 无思考块）：

Python

```python
# bfcl_eval/constants/model_config.py -> MODEL_CONFIG_MAPPING
"qwen3-4b-instruct-2507-hermes": ModelConfig(
    model_name="qwen3-4b-instruct-2507-hermes",
    display_name="Qwen3-4B-Instruct-2507 (vLLM Hermes FC)",
    url="https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507",
    org="Qwen",
    license="apache-2.0",
    model_handler=OpenAICompletionsHandler,
    input_price=None,
    output_price=None,
    is_fc_model=True,
    underscore_to_dot=True,
),
```

Bash

```shell
# 终端 1：启动带 Hermes 解析器的 vLLM OpenAI Server（单卡 TP=1）
vllm serve /path/to/qwen3_4b_instruct_2507_merged \
  --served-model-name qwen3-4b-instruct-2507-hermes \
  --host 0.0.0.0 --port 8000 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 --trust-remote-code \
  --enable-auto-tool-choice \
  --tool-call-parser hermes

# 终端 2：运行 BFCL v4 Multi-Turn + Irrelevance 评测
OPENAI_BASE_URL="http://localhost:8000/v1" \
OPENAI_API_KEY="fake" \
bfcl generate \
  --model qwen3-4b-instruct-2507-hermes \
  --test-category multi_turn,irrelevance,live_irrelevance \
  --num-threads 16

bfcl evaluate \
  --model qwen3-4b-instruct-2507-hermes \
  --test-category multi_turn,irrelevance,live_irrelevance
```

**路径 B：对齐 BFCL 官方排行榜的 `QwenFCHandler` 本地路径（推荐用于论文基准对齐）**。社区实践文档 `ToolCanary` 指出，官方注册名 **`Qwen/Qwen3-4B-Instruct-2507-FC`** 选用的是 `bfcl_eval/model_handler/local_inference/qwen_fc.py`（`QwenFCHandler`），它调用 `/v1/completions` 由 BFCL 客户端自行拼接模板并解析 `<tool_call>`。该路径有四条强禁忌：第一，**不可向 vLLM 传 `--tool-call-parser hermes`**；第二，**不可让 `bfcl` 自动拉起 vLLM**（BFCL 以 `stdout=PIPE` 启动却不消费管道，写满后服务永久挂死）；第三，**`--served-model-name` 必须等于 `--local-model-path`**（而非注册名 `Qwen/Qwen3-4B-Instruct-2507-FC`，否则全量 HTTP 404 并在 4 分钟内静默输出全 `0.00`）；第四，精确注册名严禁误写为 `qwen3-4b-FC`（会路由至云端 API）或 `Qwen/Qwen3-4B-FC`（不存在）。

Bash

```shell
# 终端 1：手动启动纯 vLLM（单卡 TP=1，不传 --tool-call-parser，不压低 --max-model-len）
vllm serve /path/to/qwen3_4b_instruct_2507_merged \
  --served-model-name /path/to/qwen3_4b_instruct_2507_merged \
  --host 0.0.0.0 --port 8000 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 --trust-remote-code

# 终端 2：执行生成与打分
bfcl generate \
  --model Qwen/Qwen3-4B-Instruct-2507-FC \
  --local-model-path /path/to/qwen3_4b_instruct_2507_merged \
  --skip-server-setup \
  --test-category multi_turn,irrelevance,live_irrelevance \
  --num-threads 12

bfcl evaluate \
  --model Qwen/Qwen3-4B-Instruct-2507-FC \
  --test-category multi_turn,irrelevance,live_irrelevance
```

无论选用路径 A 还是路径 B，解读 BFCL v4 得分时都必须防范 5 个高频解析与评测深坑：

1. **Irrelevance 解析失败假阳性（`gorilla#1362`）**：BFCL 的 Irrelevance 判分逻辑会把任何解析失败的工具调用（如畸形 JSON 或断裂的 `<tool_call>` 标签）等同于“未发起调用”，从而误判为**正确拒答**。若 RL 中某步发生格式退化，`irrelevance` 分数反而可能虚高，必须将原始输出解析成功率与 `simple`/`multiple`/`multi_turn` 准确率联合审视。
    
2. **Multi-Turn 同权重 2.87 分噪声底线（`gorilla#1109`/`#1145`/`#1147`/`#1265`）**：尽管 `bfcl generate` 默认 `temperature = 0.001`，由于多轮环境交互存在链式分支放大，ToolCanary 实测同一 Qwen3-4B 权重重复跑 3 次时 Live 恒定为 `80.68`（方差 `0.00`）、Non-Live 仅差 `0.28`，而 Multi-Turn 却波动于 `29.38`、`31.38`、`32.25`（极差 2.87 分）。评估 RL 提升时，Multi-Turn 必须至少跑 **3 次独立评测取均值**，单次低于 3 分的涨跌不具显著性。
    
3. **24 GB 单卡上的 `multi_turn_long_context` 上下文管理**：`multi_turn_long_context` 有 24–26 道题输入达 45,000–68,000 tokens（在仅开放 40,960 上下文的旧 Qwen3-4B 上会直接 HTTP 400 计错）。`Qwen3-4B-Instruct-2507` 原生支持 262,144 上下文，但在 24 GB 4090 上扣除 BF16 权重（7.49 GiB）与运行开销后仅余约 13–14 GiB KV Cache，按 Qwen3-4B BF16 每 token 144 KiB 一阶测算，全卡同时可容纳约 95,000–102,000 tokens。因此切勿人为压低 `--max-model-len`，而应将 `--num-threads` 收紧至 `4–8` 以避免长样本并发挤爆 KV Cache。
    
4. **必须将 Multi-Turn 与 Irrelevance 绑定联测**：`CHANGELOG.md` 表明 BFCL 已从多轮类别移除了拒答检测。由于工具调用强化微调极易诱导“过度调用”（例如社区模型 Hydra Nano 微调后 `live_irrelevance` 由 `75.90` 跌至 `27.49`），每次回归测试都应同步监控 `irrelevance` 与 `live_irrelevance` 防止过度触发回退。
    
5. **已知评分器缺陷与目录污染崩溃**：需知晓上游尚存少量已知缺陷——部分 `multi_turn_base` 题目参考答案无法由环境产生（`#1367`）、JSON 返回解码器对含对象列表的参数返回空列表（`#1391`）、跳过类别会在汇总 CSV 中填 `0.00%` 稀释总分（`#1353`），以及 `score/` 目录下若混入未注册模型子目录会导致 `bfcl evaluate` 在 `generate_leaderboard_csv` 阶段直接抛 `KeyError` 崩溃（`#1404`）。评测多个 RL checkpoint 时务必隔离各自的 `--result-dir` 与 `--score-dir`。
    

## 五、单机 4×RTX 4090 端到端落地执行清单

1. **Day 1（数据清洗与基线锁定）**：拉取含 PR `#1477` 的 `openenv/OpenEnv`，在 `/dev/shm/awm_sessions` 启动单 worker `uvicorn` AWM Server 并跑完 10,000 任务的 `reset()` 建库与 Zero-Action 探针，剔除 `#10` Seed SQL 报错环境与 `#1475`/`#16` 零动作满分任务；同步在单卡 4090 上以 `bfcl-eval >= 2026.3.23` 对 `Qwen/Qwen3-4B-Instruct-2507` 完成 `multi_turn,irrelevance,live_irrelevance` 的 **3 次独立基线评测**，标定初始均值与 Multi-Turn 噪声带。
    
2. **Day 2（`verl` 单轮 SC + LoRA 冒烟）**：检出 `verl` 最新主干与 vLLM ≥ 0.35.0，基于 `examples/rollout_correction/run_qwen2_5_0_5b_score_centering_fsdp.sh` 改造为 `Qwen3-4B-Instruct-2507 + FSDP2 + LoRA(r=32, merge=True) + use_fused_kernels=true(triton) + top_k=64/top_p=0.95/topk_log_probs=64 + colocate_async`，完成 10 步冒烟，核验单卡峰值显存 ≤ 18 GiB、`actor/sc_sampler_head_mass ≈ 1.0` 且无 OOM 或权重同步卡顿。
    
3. **Day 3（多轮 TITO + SC + RSC 补丁联调）**：实现继承 `AgentLoopBase` 的 `AWMAgentLoop` 对接 OpenEnv WebSocket 与 `ContinuousTokenBuilder`（`format: hermes`, `max_tool_response_length: 2048`），放开 `agent_loop.py` 中 `num_turns > 2` 的 `topk_log_probs` 校验并对 observation 位补零对齐及同步截断；在自定义奖励函数中返回 `{"score": ..., "task_verified": 0.0|1.0}` 并绑定 `algorithm.filter_groups.metric=task_verified`；在 `core_algos.py` 中接入 5 行去 `+1` 的截断 MC 逆向 KL 项（起步 `beta = 0.02, c_b = 2.0`），通过 CPU 单元测试验证分布匹配时 `sc_correction == 0`。
    
4. **Day 4–5（正式异步训练与周期回归）**：启动正式训练，全程监控四项核心告警线——`training/off_policy/trajectory_staleness_worst`（控制在 ≤ 8）、`actor/ppo_kl`（维持在 `0.01–0.05`，超限则上调 `beta` 或降 `lr` 至 `5e-6`）、平均响应长度（防 TIS 长度膨胀）与 `/stats` 活跃会话数（防僵尸子进程占满 `/dev/shm`）；每 50–100 步合并 LoRA 权重做一次 3-seed BFCL v4 联合回归，并核查 `irrelevance` 原始解析失败率排除 `#1362` 假阳性。