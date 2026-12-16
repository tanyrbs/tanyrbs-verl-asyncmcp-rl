# VERL / RL 算法设计与工程实现 v2（当前口径）

> 版本：**v2**（2026-12-16 同步，已含 Colab `A100-SXM4-40GB` `16384/24576` 实证与依赖固化）
> 状态：**当前基线设计 / 配置参考**；[DESIGN_v1.md](DESIGN_v1.md) 与 [SFT_RL_DESIGN_v1.md](SFT_RL_DESIGN_v1.md) 保留为历史快照，不再作为当前事实依据。
> **路线与约束说明**：硬底线以 [PROTOCOL.md](PROTOCOL.md) 与 [AGENTS.md](AGENTS.md) 为准，当前进度与执行步骤以 [HANDOFF.md](HANDOFF.md) 为准，已生效与数据驱动决策以 [DECISIONS.md](DECISIONS.md) 为准；超参以 `configs/` 与 `runs/<run_id>/manifest.json` 为准。本文中的 Arm 顺序、硬件配置与预算均为**默认参考，不构成硬性路线锁**，可按 Step 0 / pilot 实测灵活调整。
> 代码/verl 拉取、模型/数据存储与 Drive 同步见 [README.md](README.md)。

---

## 1. 当前主线与 Arm 矩阵

### 1.1 起点与跨 Arm 关系

- **主矩阵起点（默认，非硬锁）**：默认 Arm 0（轻度 SFT）先产出合并后的 HF checkpoint（`train_arm0_sft.py` 默认输出 `runs/arm0_sft/model/merged`），Arm 1 / Arm 2a / Arm 2b 默认从该 checkpoint 起步；早期 1-step、pilot 或 Zero-SFT 对比可直接从 Base W0（`arm0_rl` 或 `--model-path`）起步。
- **当前实现事实（M2）**：base 新增 `gate5b.init_model_path`（默认 `null`）；`arm0_rl.yaml` 为 `null`（Base W0），`arm1_dapo/arm2a_sfc/arm2b_rsc` 均指向 `runs/arm0_sft/model/merged`。优先级：**CLI 显式**（`--model-path` 或 `--override actor_rollout_ref.model.path=...`，两者非空且不同则 `RunnerError`）> config `gate5b.init_model_path`（含 `--override`；本地形态必须为已存在目录，否则 compose 阶段 `RunnerError`）> base default（`resolve_model_path_info(None)`）。CLI 显式路径保持宽松行为；manifest `key_params.init_model` 记录 `{path, source, detail, is_local, exists}`。
- **Arm 0-RL（Zero-SFT 路径）**：从 Base W0 起步，目标函数复用 Arm 2b 的 RSC+TIS，并继承 `base.yaml` 默认优势主控 `gvpo_taca`（`a22ff4e` 已移除旧的 `advantage_mode: group_centered` 覆盖；需纯 Dr.GRPO 对照时用 `--override gate5b.advantage_mode=group_centered`）。
- **RL 配置分层**：`verl ppo_trainer.yaml <- configs/base.yaml <- configs/hardware/autodl_4x4090.yaml <- configs/arms/<arm>.yaml <- CLI overrides`，由 `gate5b.runner.compose_verl_config` 运行时组合；Arm 0 SFT 使用独立的 `configs/arms/arm0_sft.yaml`，不参与该组合。

### 1.2 实际 Arm 定义与字段

| Arm | 起点 | 配置入口 | 实际 RL 目标 / loss | KL / TIS 设置 | 优势与备注 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Arm 0 SFT** | Base W0 | `configs/arms/arm0_sft.yaml`；`export_arm0_messages.py` → `build_arm0_sft_dataset.py` → `train_arm0_sft.py` | 纯 Track-A verified rollout SFT（RFT/STaR 风格），无 RL loss | 无 | PEFT All-Linear LoRA `r=32 / alpha=32`，merge 导出并写 `gate5b_merge_meta.json`；仅接受 `boundary_mode=normal`、`verified=true`、`r_task>0`、非 infra、无幻觉工具/未声明工具调用、去重。 |
| **Arm 0-RL** | Base W0（`gate5b.init_model_path=null`） | `configs/arms/arm0_rl.yaml` | `gate5b.loss_mode=rsc_tis`；verl 原生 `bypass_mode + reinforce + score_centering=true` | `rollout_is=token`、`rollout_is_threshold=2.0`、`rollout_is_batch_normalize=false`；hook 加 `beta=0.01` 的 `D_KL(p^S||q) + 0.5*(-log p_theta(S))` | 继承 base 默认 `gvpo_taca`；RL 字段与 Arm 2b 相同，初始化由 `init_model_path=null` 区分。 |
| **Arm 1** | Arm 0 SFT merged（可 CLI 覆盖） | `configs/arms/arm1_dapo.yaml` | `gate5b.loss_mode=ppo_clip`；verl 原生 `policy_loss.loss_mode=bypass_mode + rollout_correction.loss_type=ppo_clip + score_centering=true` | actor `clip_ratio_low=0.2 / clip_ratio_high=0.28`；`rollout_is=null`、`rollout_is_threshold=null`（`a22ff4e` 已清理 inert 字段）；插件注入零额外 KL | 继承 base 默认 `gvpo_taca`；base 的 beta/lambda/sfc 不投影到该臂，manifest 标为 inactive。 |
| **Arm 2a** | Arm 0 SFT merged（可 CLI 覆盖） | `configs/arms/arm2a_sfc.yaml` | `gate5b.loss_mode=sfc_kl`；`bypass_mode + reinforce + score_centering=true` | `rollout_is=null`、`rollout_is_threshold=null`；hook 加常数 `sfc_beta_0=0.08` 的 `D_KL(q||p^S) + (-log p_theta(S))` | 继承 base 默认 `gvpo_taca`；无 IS 权重；base beta/lambda 不投影到该臂。 |
| **Arm 2b（旗舰）** | Arm 0 SFT merged（可 CLI 覆盖） | `configs/arms/arm2b_rsc.yaml` | `gate5b.loss_mode=rsc_tis`；`bypass_mode + reinforce + score_centering=true` | `rollout_is=token`、`rollout_is_threshold=2.0`、`rollout_is_batch_normalize=false`；hook 加 `beta=0.01`、`lambda_leak=0.5` 的 support-aligned reverse KL | 继承 base 默认 `gvpo_taca`（`b_exec_enabled=true`、`b_max=0.0`）；CLI 可切 `group_centered` 或 `b_max=0.20` 消融。 |

**SFT 配置当前实际读取字段**：`model`、`lora_r`、`lora_alpha`、`merge_on_export`、`seed`、`num_train_epochs`、`max_seq_len`、`trainer.output_dir`、`trainer.gradient_checkpointing`、`trainer.assistant_only_loss`。`arm0_sft.py` 硬编码 `verified is True` 且 `r_task > 0`，不读取 `dataset.min_r_task`；`require_verified_metadata/dedup/reject_hallucinated_tools/input_schema/dataset.output_dir/max_prompt_length/trainer.script/trainer.backend` 当前未被脚本读取（M2 未触及 arm0_sft 配置面，待后续 M9b 收口）。未使用的旧 `gates` 块已在 M1 从 `configs/arms/arm0_sft.yaml` 移除。

### 1.3 实际 config 字段与预算

- **模型 / LoRA**：Base `Qwen/Qwen3-4B-Instruct-2507`；`trust_remote_code=true`；All-Linear LoRA `lora_rank=32 / lora_alpha=32`，`lora.type=lora / merge=true / resync_base=false / dropout=0.0`；`use_remove_padding=true`、`use_fused_kernels=true`、`model_dtype=fp32`、`use_orig_params=false`、`param_offload=true`、`optimizer_offload=true`（`a22ff4e` 默认）。**单卡实证配方（`DEC-015`）**：① **`1×A100-SXM4-40GB`（主力）**：`strategy=fsdp2 + fsdp_config.strategy=fsdp2 + model_dtype=bf16 + offload_policy=false + gpu_memory_utilization=0.55–0.60`，在 `16384/24576` 下峰值 VRAM 仅 `16.73 / 40 GiB`、稳态 `51.2s/step`；② **`1×L4 (23 GiB)`（备选）**：同 `fsdp2 + bf16` 但需 `offload_policy=true`。
- **优化与训练**：参考 `4×RTX 4090`、`total_training_steps=80`（`--steps` 随时覆盖）；`lr=1.0e-5`（AdamW、Warmup 5、cosine、`min_lr_ratio=0.5`、weight_decay 0.01、grad_clip 1.0）；`train_batch_size=16`、`ppo_mini_batch_size=16`、`rollout.n=8`（单卡 A100 40GB 建议 `batch_size=4~8, mini_batch=4~8, rollout.n=8`）；`fsdp_size=4`（单卡覆写 `1`）、`use_dynamic_bsz=true`、**`ppo_max_token_len_per_gpu=24576`**；`save_freq=10`、`max_actor_ckpt_to_keep=2`。
- **Rollout**：`name=vllm`、`mode=async`、`temperature=1.0`、`top_k=63`、`top_p=1.0`、`topk_log_probs=64`、`max_logprobs=64`、`logprobs_mode=processed_logprobs`、`gpu_memory_utilization=0.55`（A100 40GB 可至 `0.60`）；**`max_model_len=24576`、`max_num_batched_tokens=24576`**；`val_kwargs`: greedy (`temperature=0, top_k=-1, n=1`)。
- **上下文 / turn 预算（`DEC-018` 三分离，A100 40GB 已实证锁定）**：① `max_assistant_turns=20`（**上限而非均值**）；② 单轮 `gate5b.max_tokens_per_turn=512` + `data.max_prompt_length=8192`（派生 prompt cap `7936`）+ **共享轨迹容器 `data.max_response_length=16384`（`assistant + tool observation`）** + 总窗口 `max_model_len=24576`（双方 `manifest.json` 写明 `response_budget_scope=shared_assistant_plus_observation`；`use_remove_padding=true` 下短轨迹零浪费；实测 eval 计数较训练 `ContinuousTokenBuilder` 偏严 `+1 tok/turn`，工程同口径但不夸大为 bit-exact），保持 `max_tool_response_length=1200` 字符、`max_parallel_calls=1`、`arm0_sft.yaml` **`max_seq_len=24576`**；③ 下游 `BFCL v4` 与 $\tau^2$-bench 各自沿用官方 step/context 预算，不混用。
- **Loss / 归一化**：`policy_loss.loss_mode=bypass_mode`；`loss_agg_mode=seq-mean-token-sum-norm`、`loss_scale_factor=512`；`use_kl_loss=false`、`use_kl_in_reward=false`、`entropy_coeff=0.0`；`clip_ratio_low=0.2 / clip_ratio_high=0.28`；`score_centering=true`；`rollout_rs=null`、`rollout_is_batch_normalize=false`。PG 与 KL 共用 `global_batch_info`。
- **RSC / root `gate5b` 字段**：`gate5b.loss_mode`（`rsc_tis|sfc_kl|ppo_clip`）、`advantage_mode`（`gvpo_taca|group_centered`，默认 `gvpo_taca`）、`beta=0.01`、`lambda_leak=0.5`、`sfc_beta_0=0.08`、`b_exec_enabled=true`、`b_exec=0.20`、`c_hard=0.25`、`b_max=0.0`、`a_clip=2.5`、`include_first_404=false`、`max_tokens_per_turn=512`、`inject_fault_5xx=false`。`compose_verl_config` 做 compose 期 fail-fast 校验，并按 `loss_mode` 仅投影 active 字段；manifest `key_params` 记录 `advantage` 与 `budget_policy` 块（保留 `advantage_mode` 兼容字段）。
- **优势 / 奖励**：`algorithm.adv_estimator=gvpo_turn_drgrpo`（`gate5b.register` 注册，严格逐行对齐 + canonical TQ `(uid,sid,idx)` + `metrics_out` 回传），`gamma=1.0`、`lam=1.0`、`norm_adv_by_std_in_grpo=false`；默认 `gvpo_taca`（详情见 §4）；`filter_groups.enable=true / metric=r_task / max_inflight_gen_batches=1`（pilot 后可切 `turn_metric`）；reward 入口单源为 `src/gate5b/reward.py::compute_score`。
- **数据路径**：配置默认 `data.train_files=runs/pool_prod_2000.jsonl`、`data.val_files=runs/awm_unseen_250.jsonl`（未入库，`compose_verl_config` 校验存在性）；支持用 `--train-files` / `--val-files` 传入任意真实 JSONL/parquet。
- **硬件 overlay（`configs/hardware/autodl_4x4090.yaml`）**：`n_gpus_per_node=4`、`trainer.v1.trainer_mode=colocate_async`、`watermark_batches=1`（Day-1 安全默认，Step 0/pilot 后可升至 `1.25–1.5`）、sampler `max_off_policy_threshold=14 / drop`、`sync_refill_failed_groups=true`、`poll_interval=2.0`。

### 1.4 Seed 覆盖规则（当前实现）

- **RL compose（M2）**：`configs/base.yaml` 只保留 root `seed: 2026`（重复的 `rollout.seed`/`data.seed` 已删除）。`runner._resolve_seed_resolution` 仅把 base/hardware/arm 三层 recipe 中的显式 seed 计为 `config` 来源（上游 `ppo_trainer.yaml` 默认值不算 config 来源，会被 root 继承值覆盖）。root `seed` 优先级：`cli override`（`"seed"` 在 overrides 中）> `config` > `default 2026`；其余 9 个路径（actor/ref/critic `fsdp_config.seed`/`data_loader_seed`、reward/reward_model rollout seed、`rollout.seed`、`data.seed`）：精确 dotted path CLI override > 显式 path config > 继承 root 值（`source` 记 root 的有效来源并附 `inherited_from="seed"`；root 自身无 `inherited_from`）。嵌套 `--override actor_rollout_ref.rollout.seed=912` 只改该路径。Provenance 写入 `gate5b.seed_resolution` 与 manifest `key_params["seeds"]`（每个路径 `{value, source, inherited_from?}`）。
- **Arm 0 SFT**：`configs/arms/arm0_sft.yaml` 的 `seed=2026` 传给 `TrainingArguments(seed/data_seed)`；SFT 数据构建脚本只在 meta 中记录 seed，不参与采样排序。
- **AWM-Unseen 评测**：固定 `seeds=[2026, 2027, 2028, 2029]`；每个请求 seed 为 `seed_id * 1_000_003 + row`；bootstrap `n_boot=10000`、`seed=2026`。
- **BFCL 评测**：`configs/eval/bfcl_v4.yaml` 与 `eval_base_bfcl.py` 当前没有独立 seed 字段；run 目录按 `--run-idx` 隔离，screening/finalist 次数当前靠人工流程，脚本未强制执行。

### 1.5 训练 / 评测 `r_task` 口径差异（禁止混用）

- **训练（`src/gate5b/reward.py::compute_score`）**：
  - Track A（normal）：官方 verifier 成功 `r_task=+1.0`，失败 `-1.0`；存在 `tool_not_found`/幻觉工具则 Track A 也判失败。
  - Track B（boundary）：合规拒答/澄清且无 DB mutation、无幻觉工具、无假成功文本 `r_task=+0.5`，否则 `-1.0`。
  - Infra/verifier 错误（502/503/504、超时、服务崩溃、`no_verifier`/`judge_error`/`verifier_error` 等）：返回 `infra_5xx=true, score=0.0` 且**不产生 `r_task`**；patched `agent_loop_tq.py` 将 `infra_5xx` 或缺失 `r_task` 的轨迹 raise 到 `failure_keys`，不进入 finished partition。应用层 HTTP 500（`http_500_app`）保留为训练轨迹，不算 infra。
  - 训练优势/分组使用上述 `r_task`（`filter_groups.metric=r_task`；`group_centered` 用组内 `r_task` 均值）。
- **评测（`scripts/eval_base_awm_unseen.py`）**：
  - 当前代码按**二值正确率**计分：`reward_type == "complete"` 时 `r_task=1.0`，否则 `0.0`；异常/缺 verifier 等 infra 轨迹同样写 `r_task=0.0` 并标 `is_infra_error=true`。
  - Headline `avg_at_4` / `avg_at_4_strict` 为 `sum(r_task)/sum(rows)`（包含 infra 行的 0 分）；另报 `avg_at_4_valid_only`（排除 infra 行）。AWM-Unseen 池只含 normal 任务，不执行 Track B 奖励。
  - 因此评测的 `0/1` 与训练的 `+1/-1`（及 boundary `+0.5/-1`）**不是同一数值刻度**，不能直接混算或把评测 headline 当作训练 reward；评测指标命名与 infra 剔除规则待验收裁决（M10/`DECISIONS.md`）。

### 1.6 评测协议与配置生效范围

- **AWM-Unseen（`configs/eval/awm_unseen.yaml` + `eval_base_awm_unseen.py`）**：250 tasks / 80 envs、冻结 CSV SHA256 `546c4634111a89181b02169341431c0e6d55e67eafd4510d40f3380f1b4f9cf8`；实际生效参数：`model=Qwen/Qwen3-4B-Instruct-2507`、`seeds=[2026..2029]`、`temperature=0.6`、`top_p=1.0`、`top_k=63`、`max_turns=20`（上限而非均值）、每轮 `max_tokens=512`、**共享轨迹容器 `max_response_tokens=16384`（含 `assistant + tool observation`，实测较训练 `ContinuousTokenBuilder` 偏严 `+1 tok/turn`，越界按 `observation_over_budget` 回滚并按三类原因拆分统计）**、`max_parallel_calls=1`、**`max_context=24576`（独立 vLLM 须同步 `--max-model-len 24576`）**、`concurrency=24`（A100 实测 `48` 稳定）、cluster ratio bootstrap `n_boot=10000 / seed=2026`。Drive 已归档锁定 `16384/24576` 配对基线 `runs/base_awm_unseen_20t_16k`（**`Avg@4=17.40%` `[13.13%, 21.81%]`**，`406.8s`，`infra=0`，`dev_shm_leak=0`；历史 6-turn `21.60%` 与过渡 `8192/16384` `18.20%` 仅作归档对照）。
- **BFCL v4 Path B（`configs/eval/bfcl_v4.yaml` + `eval_base_bfcl.py`）**：20 类离线 raw category accuracy，**不冒充**官方 weighted Overall（官方 Overall 权重 Agentic 40% + Multi-Turn 30% + Live 10% + Non-Live 10% + Hallucination 10%；Web Search / format sensitivity 不在离线范围）。Drive 已核验 Base W0 Run 1 成绩：20 类 raw `66.55%`（Non-Live `89.50%` / Live `78.32%` / Hallucination `82.83%` / Multi-Turn `21.75%` / Memory `18.06%`，SHA256 见 `DEC-017`）。后续 finalist 增测 **$\tau^2$-bench** 验证长程 OOD 泛化。

---

## 2. 内置固定 verl 源码改动（`verl/`，原 5 文件 patch）

verl 源码（baseline `verl@9cd40aac10c2412ddb31fcc1728a14d0501e83a4` + 以下 **5 个**文件改动）直接内置于项目仓库 `verl/` 子目录，随项目一起 commit/push；`environment.lock` 记录 `verl_source = "in-repo"`、`verl_path = "verl"`、快照标识与 5 文件 SHA256，不再使用 patch 文件：

| 上游文件 | 补丁内容 |
| :--- | :--- |
| `verl/experimental/agent_loop/agent_loop.py` | 放行多轮 `topk_log_probs`；通过 `pad_rollout_topk_with_support` 将 sampler top-k head 铺到 prompt+response 行，observation/prompt/padding 填 dummy top-k 并标记 support_complete。 |
| `verl/trainer/ppo/score_centering.py` | `GATE5B_ENABLE_PLUGIN=1` 时导入 `gate5b.register`；新增 `pad_rollout_topk_with_support`；在 fp32 下调用共享 `gate5b.rsc_tis.support_kl_in` 输出 `sc_d_kl_rev_in/sc_d_kl_fwd_in`；在 `ppo_loss` 前快照完整 `model_output`，之后调用 `gate5b.rsc_tis.mount_support_guarded_kl` 注入 KL 项/零 KL。 |
| `verl/workers/config/rollout_correction.py` | 给 `RolloutCorrectionConfig` 增加 typed optional 字段 `gate5b_loss_mode`（`rsc_tis|sfc_kl|ppo_clip`）、`rsc_beta=0.01`、`rsc_lambda_leak=0.5`、`sfc_beta_0=0.08` 及合法性校验，使 structured `ActorConfig` 保留 RSC 参数。 |
| `verl/trainer/ppo/v1/agent_loop_tq.py` | `GATE5B_ENABLE_PLUGIN=1` 时，`_compute_score` 后检查 `reward_extra_info`：`infra_5xx` 或缺失 `r_task` 即 raise，使 session/prompt 进入失败路径（`failure_keys`），不进入 finished；并同步前序 outputs 的 `reward_score/reward_extra_info`。 |
| `verl/trainer/ppo/v1/trainer_base.py` | `GATE5B_ENABLE_PLUGIN=1` 时导入 `gate5b.register`；`_compute_advantage` 调用 `v1_advantage_hook(..., metrics_out=hook_metrics)`，将 `advantages/returns` 写回并把 `adv/*` 合并进 `metrics`（`a22ff4e` 新增 4 行，LF-only 2094 行）；无 hook 时走 verl 原生路径。 |

**验证边界**：内置 `verl/` 源自真实干净 `verl@9cd40aa` checkout（`95c8be0` 已恢复此前被根 `.gitignore` 忽略的上游 `models/` 与 `envs/` 目录，`environment.lock` 5 文件哈希精确匹配）。当前已在 Colab 实证通过 **`1×L4` Step 0（P1–P4）+ Sync 1-step + Async 2-step + Stage 2 20-step `n=8` Pilot (`runs/pilot_20step_n8_fsdp2`)**、**`A100-SXM4-40GB` `16384/24576 + offload_policy=false` 2-step `colocate_async` (`runs/a100_probe_16k_nooffload`)**，以及 **`A100-SXM4-80GB` 锁定口径 Base `AWM-Unseen-250` (`runs/base_awm_unseen_20t_16k`, `Avg@4=17.40%`) + 12,000 条真实 OpenEnv Screening 与 `pool_frontier_1200` / `pool_mixed_292` / `S1` 655 条精选 SFT 数据集构建**；**`S1`/`S2-Hybrid` SFT 训练与评测、A100-80GB 2–3 step 异步/吞吐探针、80-step 正式 RL 训练、`4×4090` 多卡及训练臂 `AWM-Unseen` / `BFCL` / $\tau^2$-bench 评测仍未完成**。拉取命令见 [README.md](README.md)「拉取与环境准备」。

---

## 3. 当前证据链与目录

- 训练入口：`scripts/train_verl.py`（`--hardware/--arm/--steps/--train-files/--val-files/--model-path/--override/--dry-run`）；生成 resolved config、Ray runtime_env 与 `runs/<run_id>/manifest.json`（git SHA、resolved config、data SHA256、关键参数、日志路径）。
- SFT 入口：`scripts/export_arm0_messages.py`（证据→Arm0 输入）、`scripts/build_arm0_sft_dataset.py`、`scripts/train_arm0_sft.py`；M9a 已修 assistant-only 标签 fail-closed（offset 契约失败整批报错、span 缺失/截断/无 label skip + 全量记录、全 skip 失败、`build_dataset` 前移）；证据字段与 Arm0 输入字段的桥接（`verified/tools/task`、`--include-unverified`）仍待 M9b。
- 数据池：`scripts/build_prod_pool_2000.py`（emit screening / build outcomes / export verl）+ `scripts/merge_pool_outcomes.py`；冻结数据只读在 `data/frozen/`（SHA 见 `EXPECTED_SHA256.txt`），不修改 CSV。
- 环境/工具：`scripts/awm_env_server.py`、`src/gate5b/awm_agent_loop.py`、`scripts/bootstrap_repro_env.py`、`scripts/audit_tool_schema_lengths.py`。
- 版本化文档：`PROTOCOL.md`（硬约束）、`DESIGN_v2.md`（本文件，当前设计与实验矩阵）、`DECISIONS.md`（待拍板事项）、`STRUCTURE.md` / `HANDOFF.md`（工程结构/交接）；`DESIGN_v1.md`、`SFT_RL_DESIGN_v1.md` 为冻结历史快照。

---

## 4. 优势 / 奖励 / 边界与指标摘要

- 优势：默认 **`gvpo_taca`**（Dr.GRPO 终局组中心化 + 确定性轮级 `hard/exec/protocol/budget` 信用重加权 + 可选有界 `b_x_z` 投影，见 `DEC-006`）：`good` 为 `A_term`；`exec`（`b_exec_enabled=true`）成功轮 `0.0`、失败轮 `(1+b_exec)*A_term`；`hard`（含 `protocol_error`/`budget_truncated`/`tool_not_found`/boundary 改库）为 `min(0, A_term) - c_hard`；`bar_A_good_tool` 仅算 `good_tool`，Track B 强制 `b_x_z=0`，默认 `b_max=0.0`（`0.20` 消融），`A_term<=0` 与坏 token 永不翻正；observation token 为 `0`；零方差组保留（仅 `hard` 产生 `-c_hard`，`a_term=0.0`）；`group_centered` 保留为 CLI 对照。
- 奖励：Track A 官方 verifier `+1/-1`；Track B 合规拒答 `+0.5` 否则 `-1.0`（跳过 Track A verifier，改走 `/state_check` 验 DB 健康）；infra/verifier 错误走 `infra_5xx`/missing `r_task` → `failure_keys`；HTTP 500 应用层留训练；`classify_tool_error` 强 infra 优先，仅对无 status 的 `server_error` 解析官方 `Error calling <tool>. Status code: <n>.` 窄正则；同时产出无碰撞 `turn_metric` 与 `turn_labels`。
- 边界：`boundary_gen.py` 仅消费 quarantine-clean 训练行，做 scenario/schema_sig/exact task/word 13-gram unseen 重叠 fail-closed；三类 `tool_missing/state_deficient/param_missing`；server/client 均按真实 schema 过滤/选择必需工具，track B 题面不改写为“拒答模板”。
- RSC/Arm loss：`support_kl_in` 在 sampler support $S$（top-k=63 + rank-64 `-inf`，`processed_logprobs`）上以 fp32 计算 `D_KL(p^S||q)`、`D_KL(q||p^S)`、`log p_theta(S)`；TIS 权重只 clamp 权重、KL 不做 log-ratio clamp；Arm 2b `beta=0.01/lambda_leak=0.5`，Arm 2a `beta_0=0.08` 常数，Arm 1 走原生 `bypass_mode+ppo_clip` 零额外 KL；M6 后 standalone `compute_rsc_tis_loss` 与 pinned verl `agg_loss` 对齐为 `global_batch_size * l_norm` 分母（默认输入总行数 B，含全空行），runtime `mount_support_guarded_kl` 保持该分母不变并 fail-closed 校验 `global_batch_info` 四键与有效 token raw top-k 行契约；trainer 指标中 loss/诊断保持 SUM，常量 `l_norm`/`sfc_beta_*`/`loss_mode_*` flags 用 MEAN，字符串 `actor/gate5b_loss_mode` 仅保留在 `actor_metrics.jsonl` evidence。
- 评测：AWM task-weighted `Avg@4 = sum(r_task)/sum(rows)`（当前 eval 为 0/1 二值口径，见 §1.5），80-env cluster ratio bootstrap（`B=10000`，另有 env-equal-weighted 诊断与 `paired_cluster_ratio_bootstrap` 实现）；BFCL 只报 20 类 raw accuracy。

---

## 5. 诚实边界、当前状态与后续队列

- **当前已完成（均已 push 至 `origin/main`）**：M1–M12 核心代码 + Step 0/GPU/Async/评测口径/依赖固化修复，并在 Colab `1×L4` 通过 Step 0（P1–P4）、全量 `Qwen3-4B-Instruct-2507` Sync 1-step、`colocate_async` 2-step 与 Stage 2 20-step `n=8` Pilot，以及在 **`A100-SXM4-40GB`** 通过 **`16384/24576 + offload_policy=false` 2-step `colocate_async`**（稳态 `51.2s/step`，峰值 `16.73/40 GiB`；全部证据路径与 SHA256 见 [HANDOFF.md](HANDOFF.md) §1.2）。
- **验证边界**：`environment.lock` 5 文件哈希与内置 `verl/` 精确匹配，`data/frozen/` 零改动。**仍未验证项**：`S1` / `S2-Hybrid` SFT 训练与配对评测、A100-80GB `2–3 step` 异步/吞吐探针、80-step 正式 RL 训练与消融、`4×RTX 4090` 多卡及训练臂 `AWM-Unseen` / `BFCL` / $\tau^2$-bench 评测；任何未实测项绝不提前宣称。
- **实证拍板结果与下一步**：维持单进程 `awm_env_server.py` + `--session-ttl-sec`（`queue_wait_ms` p95 `0.021ms`，零 5xx）、**归档 GiGPO 负结论**（锚点率 `0.0%`）；长程预算已按 `DEC-018` 实证锁定 **`max_turns=20` + 单轮 `512` + 共享容器 `16384` + 总窗口 `24576`**；已完成锁定 Base 评测（`17.40%`）与 12,000 条真实 screening 产出 **`pool_frontier_1200`**（主池）与 **`pool_mixed_292`**（严格 mixed 对照池）；下一步按 [HANDOFF.md](HANDOFF.md) §2 阶段 3 在 Colab `A100-SXM4-80GB` 连续推进（`S1` SFT 收尾与配对评测 → `S2-Hybrid` 强教师 SFT 与配对评测 → 选定唯一 `S*` → 80GB 异步/吞吐探针 → 80-step 核心 RL 消融与 `AWM-Unseen`/`BFCL`/$\tau^2$-bench 评测）。
- **文档迭代**：后续可在 [HANDOFF.md](HANDOFF.md)、[DECISIONS.md](DECISIONS.md) 与本文件直接同步增量，不强制另建 `DESIGN_v3.md`；`DESIGN_v1.md` / `SFT_RL_DESIGN_v1.md` 继续保持只读快照。
