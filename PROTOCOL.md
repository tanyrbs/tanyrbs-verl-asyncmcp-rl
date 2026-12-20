# 核心目标与约束

> 更新日期：2026-12-20（Phase 3 Round 3：Wave 1B 完成并终审，Carbon 红队 `CONDITIONAL GO`，`Arm-P1-Fixed` 5 文件实现 + L1 9/9 + 真实 4B 离线重放已提交；尚无 P1 GPU 结果，4×4090 仍待实机）。本文件明确区分**硬底线（不可违反）**与**默认路线（可按实测灵活调整）**；不再对实验顺序、单卡/多卡策略或可选工程项设死锁。当前进度与执行步骤见 [HANDOFF.md](HANDOFF.md)，配置细节见 [DESIGN_v2.md](DESIGN_v2.md)。

## 目标
多轮有状态 MCP 工具智能体 RL：以 `Qwen3-4B-Instruct-2507` + 内置 `verl@9cd40aac10c2412ddb31fcc1728a14d0501e83a4`（v1 + Ray + TransferQueue）+ `OpenEnv@be4c71432b20570e2748c1c940ab942850a5ee60`（AWM-1K）为当前基线。参考主实验预算为 `4×RTX 4090`、`≤140 GPU-h`；Colab（如 `1×L4` / `A100`）用于 Step 0 探针、1-step 闭环与早期小规模验证。核心技术亮点为**轮级信用分配（GVPO-TACA 主控）**与**真异步多轮训练及支持集对齐的 TIS/RSC**。

## 硬底线（不可违反）
- **数据边界**：`data/frozen/` 只读；评测只用冻结 `POOL-AWM-UNSEEN-250`（80 env / 250 题 / SHA256 可复算）；训练用冻结 train CSV 并过滤坏题/短题，训练与评测零重叠，禁止泄露答案或在 Track B 题面注入拒答模板。
- **对比公平**：需要横向比较的实验臂须共用同一评测脚本、测试集、协议、精度与种子策略，仅改变算法变量；所有超参通过 config/CLI 传入并记录在 `runs/<run_id>/manifest.json`，不靠静态 YAML 断言锁死超参。
- **诚实证据**：对外结论与数字必须可由 `path + SHA256` 复算；**禁止用 CPU mock、静态检查或 config compose 冒充 GPU / 真实 OpenEnv 结果**。
- **不做的事**：不要静态门禁/gate/Stage A/B、不要永久 `tests/` 留档、不要过期合同与多份总表、不要 env 超参链、不要平行 loss/PG 实现、不要合成假工具或伪造 verified/success 训练数据。

## 默认方案（可按 Step 0 / Pilot 实测灵活调整）
- **模型起点与 LoRA**：默认 `Qwen3-4B-Instruct-2507`，All-Linear LoRA `r=32 / alpha=32 / merge=true`（合并导出并校验 `lora_alpha==32`）。在 `1×A100-SXM4-40GB` 上**已实证** `strategy=fsdp2 + model_dtype=bf16 + offload_policy=false + lora.merge=true` 在 `16384/24576` 下峰值 VRAM 仅 `16.73/40 GiB`、稳态 `51.2s/step`；`1×L4 (23 GiB)` 等显存受限环境开启 `offload_policy=true`（见 `DEC-015`）；所有调整通过 config/CLI 记录在 manifest。
- **长程多轮预算与口径分离（`DEC-018`，A100 40GB 实证锁定）**：严格区分三条边界，并在训练与评测的 `manifest.json` 显式写明 `response_budget_includes_obs: true` 与 `response_budget_scope: shared_assistant_plus_observation`：
  1. **`max_turns = 20` 是上限不是均值**：短任务自然收敛即停，不强迫跑满；
  2. **`max_response_length`（训练）与 `max_response_tokens`（评测）统一为共享轨迹容器（`assistant + tool observation`）**：已实证锁定 **`16384`**（搭配单轮 `max_tokens_per_turn = 512`、`max_prompt_length = 8192`、总窗口 `max_model_len = max_context = ppo_max_token_len_per_gpu = 24576`、`arm0_sft.yaml` `max_seq_len = 24576`；实测真实 Qwen3 tokenizer 下 eval 计数较训练 `ContinuousTokenBuilder` 偏严 `+1 token/turn`，不夸大为 bit-exact）。每次评测/训练均按原因拆分统计 `assistant_budget_exhausted`、`observation_over_budget`、`max_turns_reached` 及成功轨迹分位，**不缩减 `max_tool_response_length`（保持 `1200` 字符）**，`loss_scale_factor` 保持 `512`；
  3. **下游评测各自使用官方预算，不与 AWM 容器混用**：`BFCL v4` 使用其官方 `MAXIMUM_STEP_LIMIT = 20` 与 `max_model_len >= 32K`，$\tau^2$-bench 使用其官方多轮双控步数/上下文预算。
- **实验推进与 Arm 矩阵**（不强制固定顺序或一次性跑满，按实测信息量与预算取舍）：
  - **Arm 0（SFT 起点）**：RFT/STaR 风格（base rollout 训练子集 → 官方 verifier 筛选 `r_task>0` 且 verified 元数据齐全 → 去重/拒绝幻觉工具 → Hermes/Qwen3 SFT JSONL）；**Arm 0-RL** 为从 Base W0 起步的 Zero-SFT 路径，可直接用于早期 1-step、pilot 或对比。
  - **Arm 2b（旗舰，RSC+TIS）**：verl 原生 `reinforce` + token rollout IS（threshold 2.0，不归一）+ `score_centering=true`；KL hook 注入 support-aligned reverse KL `D_KL(p^S||q) + 0.5*(-log p_theta(S))`，默认 `beta=0.01`，`fp32 logsumexp`。
  - **Arm 1（DAPO Clip-Higher）**：verl 原生 `bypass_mode` + `rollout_correction.loss_type=ppo_clip` + `score_centering=true`（`clip [0.2, 0.28]`，`rollout_is=null`、`rollout_is_threshold=null`），插件注入零额外 KL。
  - **Arm 2a（SFC+KL）**：verl 原生 `reinforce` + `score_centering`，`rollout_is=null`；KL hook 注入常数 `sfc_beta_0=0.08` 的 forward KL `D_KL(q||p^S) + (-log p_theta(S))`。
  - **推荐优先级**：先跑通 1-step/2-step async 与 20–30 step pilot；随后优先做核心对比（如 `Arm 2b TACA` vs `group_centered`、`b_max=0.0` vs `0.20`），再按剩余预算补齐 `Arm 0 SFT` / `Arm 1` / `Arm 2a`。
- **奖励与边界**：确定性双轨奖励——Track A 官方 verifier `+1/-1`；Track B 合规拒答 `+0.5` 否则 `-1.0`（跳过 Track A verifier，改走轻量 `state_check`）；infra/verifier 错误路由 `infra_5xx`/`failure_keys`（无 `r_task`），零正向过程奖励。
- **优势估计（当前默认 GVPO-TACA）**：
  - 默认 `gate5b.advantage_mode=gvpo_taca`、`b_exec_enabled=true`、`b_max=0.0`、`c_hard=0.25`、`b_exec=0.20`、`a_clip=2.5`、`include_first_404=false`、`gamma=1.0`、不除以 std。
  - `b_x_z` 仅基于 `good_tool` 计算，Track B 强制 `0.0`，不加到坏 token 或 `A_term<=0` 轨迹上；默认 `b_max=0.0` 关闭 `b_x_z` 投影；由于投影仅加在 `A_term>0` 轨迹的 `good_tool` token 上，`score_centering` 下常数偏移并不严格抵消，`b_max=0.20` 为显式投影消融，可通过 `--override gate5b.b_max=0.20` 做消融；可通过 `--override gate5b.advantage_mode=group_centered` 做纯 Dr.GRPO 对照。
  - `filter_groups.metric` 默认 `r_task`；`gvpo_taca` 内部保留零方差组（仅 `hard` 轮产生 `-c_hard`），pilot 统计 `0/8` 组占比后可按需切 `turn_metric`。
  - **Phase 3 Round 2（`DEC-032`，本地实现、默认向后兼容）**：A1 状态一致连续 `good_tool` 前缀减负（`"prefix"` + 单参考轨 `p*` + `match_protect_alpha=0.50` + `match_protect_min_k=2`，仅 `normal mixed` 非协议/非 `exec` 前缀，永不翻正且 Track B 强制不触发）；A3c Track B 终局降权（`boundary_adv_weight=0.50` 仅缩 `a_term`，保留 `-c_hard` 100%）；`configs/base.yaml` 默认 `match_protect_alpha=0.0`、`boundary_adv_weight=1.0`、`skip_strict_zero_actor_update=true`，TACA-v2 实验臂通过 config/CLI override 并记录到 `manifest.json`。P0-6 命中全零优势 batch 时仅跳过 `_update_actor`，绝不跳过 `on_step_end()`。下一轮须按 `phase3_research/round2_xhigh_blueprint.md` 的 Layer 1 完成 GPU 单变量验证与门控后，才能进入 4×4090 主表。
  - `turn_scores`/`tool_rewards` 保持 `[]`，结构化轮级标签保存在 `TurnSpan` 与 `reward_extra_info["turn_labels"]`。

## 评测口径
- **AWM-Unseen**：task-weighted `Avg@4 = sum(r_task)/sum(rows)`（注意当前 eval `r_task` 为 `0/1` 二值，与训练 `±1/+0.5` 刻度不同，勿混用），80-env cluster ratio bootstrap（`B=10,000`）；配对比较用 paired cluster ratio bootstrap；筛选可 1 次固定种子，finalist 3 次均值确认。
- **BFCL v4 Path B**：离线 20 类（`QwenFCHandler`，`/v1/completions`，无 `--tool-call-parser`，`max-model-len>=32K`）：报告每类 raw accuracy，不冒充官方 weighted Overall（Agentic 40% + Multi-Turn 30% + Live 10% + Non-Live 10% + Hallucination 10%；不含 Web Search / format sensitivity）；重点盯防 `multi_turn_800` 正迁移及 `parallel` / `parallel_multiple` 防退化（因训练端 `max_parallel_calls=1`）。
- **$\tau^2$-bench（下游 OOD 泛化评测）**：在完成核心 AWM-Unseen 与 BFCL 对比后，对 finalist 增测 $\tau^2$-bench（retail / airline / telecom 多轮有状态对话），检验跨环境长程工具调用与边界澄清迁移能力。
