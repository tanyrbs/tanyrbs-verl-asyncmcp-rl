# VERL / RL 算法设计与工程实现 v2（当前口径）

> 版本：**v2**（2026-12-15）
> 状态：**当前唯一设计 / 实验矩阵口径**；[DESIGN_v1.md](DESIGN_v1.md) 与 [SFT_RL_DESIGN_v1.md](SFT_RL_DESIGN_v1.md) 保留为历史快照，不再作为当前事实依据。
> 硬约束与目标以 [PROTOCOL.md](PROTOCOL.md)、待拍板事项以 [DECISIONS.md](DECISIONS.md) 为准；超参以 `configs/` 与 `runs/<run_id>/manifest.json` 为准。
> 本文件持续同步已完成模块（M1 文档/实验矩阵统一、M2 config 单源化、M7a agent loop 预算、M9a Arm0 SFT label、M4/M5 结构拆分）；未完成模块与未验证边界见 §5。代码/verl 拉取、模型/数据存储与 Drive 同步见 [README.md](README.md)「拉取与环境准备」「模型与数据存储」「Google Drive 上传 / 下载」。

---

## 1. 当前主线与 Arm 矩阵

### 1.1 起点与跨 Arm 关系

- **主矩阵起点**：Arm 0（轻度 SFT）先产出合并后的 HF checkpoint（`train_arm0_sft.py` 默认输出 `runs/arm0_sft/model/merged`），**Arm 1 / Arm 2a / Arm 2b 从该 checkpoint 起步**。
- **当前实现事实（M2）**：base 新增 `gate5b.init_model_path`（默认 `null`）；`arm0_rl.yaml` 为 `null`（Base W0），`arm1_dapo/arm2a_sfc/arm2b_rsc` 均指向 `runs/arm0_sft/model/merged`。优先级：**CLI 显式**（`--model-path` 或 `--override actor_rollout_ref.model.path=...`，两者非空且不同则 `RunnerError`）> config `gate5b.init_model_path`（含 `--override`；本地形态必须为已存在目录，否则 compose 阶段 `RunnerError` 并提示先跑 Arm0 SFT 或显式 `--model-path`）> base default（`resolve_model_path_info(None)`）。CLI 显式路径保持既有宽松行为；manifest `key_params.init_model` 记录 `{path, source, detail, is_local, exists}`，resolved config 写入 `gate5b.init_model_resolution`。
- **Arm 0-RL（Zero-SFT 消融）**：从 Base W0 起步，不经过 Arm 0 SFT；目标函数复用 Arm 2b 的 RSC+TIS + group-centered advantage。`configs/arms/arm0_rl.yaml` 与 `configs/arms/arm2b_rsc.yaml` 的 RL 目标/投影字段相同，初始化路径由 `gate5b.init_model_path` 区分（Arm0-RL 为 `null`，Arm2b 指向 Arm0 SFT merged）。
- **RL 配置分层**：`verl ppo_trainer.yaml <- configs/base.yaml <- configs/hardware/autodl_4x4090.yaml <- configs/arms/<arm>.yaml <- CLI overrides`，由 `gate5b.runner.compose_verl_config` 运行时组合；Arm 0 SFT 使用独立的 `configs/arms/arm0_sft.yaml`，不参与该组合。

### 1.2 实际 Arm 定义与字段

| Arm | 起点 | 配置入口 | 实际 RL 目标 / loss | KL / TIS 设置 | 优势与备注 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Arm 0 SFT** | Base W0 | `configs/arms/arm0_sft.yaml`；`export_arm0_messages.py` → `build_arm0_sft_dataset.py` → `train_arm0_sft.py` | 纯 Track-A verified rollout SFT（RFT/STaR 风格），无 RL loss | 无 | PEFT All-Linear LoRA `r=32 / alpha=32`，merge 导出并写 `gate5b_merge_meta.json`；仅接受 `boundary_mode=normal`、`verified=true`、`r_task>0`、非 infra、无幻觉工具/未声明工具调用、去重。 |
| **Arm 0-RL** | Base W0（`gate5b.init_model_path=null`） | `configs/arms/arm0_rl.yaml` | `gate5b.loss_mode=rsc_tis`；verl 原生 `bypass_mode + reinforce + score_centering=true` | `rollout_is=token`、`rollout_is_threshold=2.0`、`rollout_is_batch_normalize=false`；hook 加 `beta=0.01` 的 `D_KL(p^S||q) + 0.5*(-log p_theta(S))` | `advantage_mode=group_centered`；RL 字段与 Arm 2b 相同，初始化由 `init_model_path=null` 区分。 |
| **Arm 1** | Arm 0 SFT merged（`gate5b.init_model_path=runs/arm0_sft/model/merged`） | `configs/arms/arm1_dapo.yaml` | `gate5b.loss_mode=ppo_clip`；verl 原生 `policy_loss.loss_mode=bypass_mode + rollout_correction.loss_type=ppo_clip + score_centering=true` | actor `clip_ratio_low=0.2 / clip_ratio_high=0.28`；插件只做 native 校验并注入零额外 KL（`kl_loss=0`） | `advantage_mode=group_centered`；配置中保留 `rollout_is=token/threshold=2.0`，但 pinned `score_centering` 的 `ppo_clip` 分支按 PPO clip 权重计算、不读取 `rollout_is`，该字段语义仍待 `DECISIONS.md` OPEN 裁决；base 的 beta/lambda/sfc 不再投影到该臂，manifest 标为 inactive。 |
| **Arm 2a** | Arm 0 SFT merged（`gate5b.init_model_path=runs/arm0_sft/model/merged`） | `configs/arms/arm2a_sfc.yaml` | `gate5b.loss_mode=sfc_kl`；`bypass_mode + reinforce + score_centering=true` | `rollout_is=null`、`rollout_is_threshold=null`；hook 加常数 `sfc_beta_0=0.08` 的 `D_KL(q||p^S) + (-log p_theta(S))` | `advantage_mode=group_centered`；无 IS 权重；base beta/lambda 不再投影到该臂。 |
| **Arm 2b（旗舰）** | Arm 0 SFT merged（`gate5b.init_model_path=runs/arm0_sft/model/merged`） | `configs/arms/arm2b_rsc.yaml` | `gate5b.loss_mode=rsc_tis`；`bypass_mode + reinforce + score_centering=true` | `rollout_is=token`、`rollout_is_threshold=2.0`、`rollout_is_batch_normalize=false`；hook 加 `beta=0.01`、`lambda_leak=0.5` 的 support-aligned reverse KL | `advantage_mode=group_centered`；主矩阵从此臂对比 Arm 1 / 2a；与 Arm0-RL RL 目标字段相同，仅初始化路径不同。 |

**SFT 配置当前实际读取字段**：`model`、`lora_r`、`lora_alpha`、`merge_on_export`、`seed`、`num_train_epochs`、`max_seq_len`、`trainer.output_dir`、`trainer.gradient_checkpointing`、`trainer.assistant_only_loss`。`arm0_sft.py` 硬编码 `verified is True` 且 `r_task > 0`，不读取 `dataset.min_r_task`；`require_verified_metadata/dedup/reject_hallucinated_tools/input_schema/dataset.output_dir/max_prompt_length/trainer.script/trainer.backend` 当前未被脚本读取（M2 未触及 arm0_sft 配置面，待后续 M9b 收口）。未使用的旧 `gates` 块已在 M1 从 `configs/arms/arm0_sft.yaml` 移除。

### 1.3 实际 config 字段与预算

- **模型 / LoRA**：Base `Qwen/Qwen3-4B-Instruct-2507`（`actor_rollout_ref.model.path` 最终由 §1.1 的 `gate5b.init_model_path` / CLI 显式解析）；`trust_remote_code=true`；All-Linear LoRA `lora_rank=32 / lora_alpha=32`，`lora.type=lora / merge=true / resync_base=false / dropout=0.0`；`use_remove_padding=true`、`use_fused_kernels=true`、`model_dtype=fp32`、`use_orig_params=false`。
- **优化与训练**：4×RTX 4090、1 node；`total_training_steps=80`；`lr=1.0e-5`（AdamW、Warmup 5、cosine、`min_lr_ratio=0.5`、weight_decay 0.01、grad_clip 1.0）；`train_batch_size=16`、`ppo_mini_batch_size=16`、`rollout.n=8`（actor 更新 `global_batch_size=16*8=128`）；`fsdp_size=4`、`use_dynamic_bsz=true`、`ppo_max_token_len_per_gpu=16384`。
- **Rollout**：`name=vllm`、`mode=async`、`temperature=1.0`、`top_k=63`、`top_p=1.0`、`topk_log_probs=64`、`max_logprobs=64`、`logprobs_mode=processed_logprobs`、`gpu_memory_utilization=0.55`；`max_model_len=16384`、`max_num_batched_tokens=16384`；`val_kwargs`: greedy (`temperature=0, top_k=-1, n=1`)。
- **上下文 / turn 预算**：`data.max_prompt_length=8192`（派生 prompt cap `8192-256=7936`，超限先做 eval-aligned schema 压缩；仍超限时 fail-closed）、`data.max_response_length=2048`（上游 `rollout.response_length` 通过 interpolation 跟随）、`max_assistant_turns=8`、`max_parallel_calls=1`、`max_tool_response_length=1200`；未使用的 `multi_turn.max_user_turns` 已在 M2 删除。当前 `AWMMCPAgentLoop` 的构造函数默认值与 `configs/gate5b_agent_loop.yaml` 的 `max_assistant_turns=8 / max_parallel_calls=1` 会覆盖 `rollout.multi_turn` 同名值（`max_assistant_turns/max_parallel_calls` 双源见 §5 待后续模块）。
- **Loss / 归一化**：`policy_loss.loss_mode=bypass_mode`；`loss_agg_mode=seq-mean-token-sum-norm`、`loss_scale_factor=512`；`use_kl_loss=false`、`use_kl_in_reward=false`、`entropy_coeff=0.0`；`clip_ratio_low=0.2 / clip_ratio_high=0.28`；`score_centering=true`；`rollout_rs=null`、`rollout_is_batch_normalize=false`。按 pinned verl `agg_loss`，`seq-mean-token-sum-norm` 的分母为 `global_batch_size * loss_scale_factor`；PG 与 KL 共用 `global_batch_info`。
- **RSC / root `gate5b` 字段**：`gate5b.loss_mode`（`rsc_tis|sfc_kl|ppo_clip`）、`advantage_mode`（`group_centered|gvpo_taca`）、`beta=0.01`、`lambda_leak=0.5`、`sfc_beta_0=0.08`（base 共享默认值保留）、`b_exec_enabled=false`、`b_exec=0.20`、`c_hard=0.25`、`b_max=0.20`、`a_clip=2.5`、`inject_fault_5xx=false`。`compose_verl_config` 按 `loss_mode` 只将 active 字段投影到 actor `policy_loss.rollout_correction` 的 typed 字段（`rsc_tis`：`gate5b_loss_mode,rsc_beta,rsc_lambda_leak`；`sfc_kl`：`gate5b_loss_mode,sfc_beta_0`；`ppo_clip`：`gate5b_loss_mode`），inactive 字段不投影；随后镜像该 block 到 `algorithm.rollout_correction`。`rollout_is_threshold` 是 TIS cap 单源。manifest `key_params.rollout_correction` 记录 `loss_mode / active_fields / inactive_fields` 及公共字段（`rollout_is, rollout_is_threshold, rollout_is_batch_normalize, loss_type, score_centering`）。`gate5b.shm_dir/plugin_module/reward_metric` 与 `multi_turn.max_user_turns` 已在 M2 删除（`GATE5B_SHM_DIR` 仍为唯一 shm 来源，`GATE5B_PLUGIN_MODULE` dead env 已删）；`gate5b.seed_resolution` / `gate5b.init_model_resolution` 写入 resolved config 供 manifest 读取。
- **优势 / 奖励**：`algorithm.adv_estimator=gvpo_turn_drgrpo`（`gate5b.register` 注册），`gamma=1.0`、`lam=1.0`、`norm_adv_by_std_in_grpo=false`；默认 `advantage_mode=group_centered`（终局 `r_task` 组中心化，零方差组丢弃，infra 剔除），`gvpo_taca` 为可选研究开关且 `b_exec_enabled=false`；`filter_groups.enable=true / metric=r_task / max_inflight_gen_batches=1`；reward 入口单源为 `reward.custom_reward_function`（`src/gate5b/reward.py::compute_score`，base 已删除 legacy root `custom_reward_function`；`reward.reward_manager.source=register / name=naive`）。
- **数据路径**：配置默认 `data.train_files=runs/pool_prod_2000.jsonl`、`data.val_files=runs/awm_unseen_250.jsonl`；仓库不提交 `runs/`，`compose_verl_config` 要求输入文件真实存在且为 JSONL/parquet（禁止直接喂 frozen CSV）。首次运行前需通过 `build_prod_pool_2000.py` / `merge_pool_outcomes.py` 生成并传入真实数据文件；`--dry-run` 也会执行存在性校验。
- **硬件 overlay（`configs/hardware/autodl_4x4090.yaml`）**：`n_gpus_per_node=4`、`trainer.v1.trainer_mode=colocate_async`（`watermark_batches=2`）、sampler `max_off_policy_threshold=14 / drop`、`sync_refill_failed_groups=true`、`poll_interval=2.0`；`experiment_name`/`default_local_dir` 仍保留历史 `gate5b_autodl` 名称（M3 命名映射处理）。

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

- **AWM-Unseen（`configs/eval/awm_unseen.yaml` + `eval_base_awm_unseen.py`）**：250 tasks / 80 envs、冻结 CSV SHA256 `546c4634111a89181b02169341431c0e6d55e67eafd4510d40f3380f1b4f9cf8`；实际生效参数：`model=Qwen/Qwen3-4B-Instruct-2507`、`seeds=[2026..2029]`、`temperature=0.6`、`top_p=1.0`、`top_k=63`、`max_turns=8`、每轮 `max_tokens=512`（同时受总 `max_response_tokens=2048` 剩余预算限制）、`max_parallel_calls=1`、`max_context=16384`、`concurrency=24`、cluster ratio bootstrap `n_boot=10000 / seed=2026`；共享 `gate5b.awm_prompt` 的 schema/message 规范化。配置中的 `pool/csv/csv_sha256/avg_at_n/bootstrap.estimator` 当前脚本不读取（SHA 在脚本内硬编码，`--expected-sha256` 默认不读 YAML），`paired_cluster_ratio_bootstrap` 已实现但 CLI 未接线。训练侧 M7a 已修复每轮按剩余 `response_length` 收紧 `max_tokens` 且越界 fail-closed；评测/训练在 parse error、多 tool call 与 final_text 细节上的完全对齐仍待 M7b，不得声称完全一致。
- **BFCL v4 Path B（`configs/eval/bfcl_v4.yaml` + `eval_base_bfcl.py`）**：20 类离线 raw category accuracy，**不冒充**官方 weighted Overall（官方 Overall 权重 Agentic 40% + Multi-Turn 30% + Live 10% + Non-Live 10% + Hallucination 10%；Web Search / format sensitivity 不在离线范围）。配置声明 `handler=QwenFCHandler / endpoint=/v1/completions / tool_call_parser=null / max_model_len=32768 / temperature=0.001 / repeats screening=1 finalist=3 / excluded=[web_search, format_sensitivity]`；当前脚本实际只向外部 `bfcl` CLI 传模型与 20 类，`max_model_len` 未传入，`handler/endpoint/tool_call_parser/temperature/repeats/excluded` 未生效（M10 待收口）。

---

## 2. 固定 verl 仓库改动（原 5 文件 patch）

固定 verl 仓库：`https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git`（pin commit `b253dad75584b59d22dac788a5a4295778d63259`，tag `asyncmcp-rl-v1`），是 baseline `verl@9cd40aac10c2412ddb31fcc1728a14d0501e83a4` 的源码快照 + 以下 **5 个**文件改动；`environment.lock` 记录 URL / commit / 5 文件 SHA256，不再使用 patch 文件：

| 上游文件 | 补丁内容 |
| :--- | :--- |
| `verl/experimental/agent_loop/agent_loop.py` | 放行多轮 `topk_log_probs`；通过 `pad_rollout_topk_with_support` 将 sampler top-k head 铺到 prompt+response 行，observation/prompt/padding 填 dummy top-k 并标记 support_complete。 |
| `verl/trainer/ppo/score_centering.py` | `GATE5B_ENABLE_PLUGIN=1` 时导入 `gate5b.register`；新增 `pad_rollout_topk_with_support`；在 fp32 下调用共享 `gate5b.rsc_tis.support_kl_in` 输出 `sc_d_kl_rev_in/sc_d_kl_fwd_in`；在 `ppo_loss` 前快照完整 `model_output`，之后调用 `gate5b.rsc_tis.mount_support_guarded_kl` 注入 KL 项/零 KL。 |
| `verl/workers/config/rollout_correction.py` | 给 `RolloutCorrectionConfig` 增加 typed optional 字段 `gate5b_loss_mode`（`rsc_tis|sfc_kl|ppo_clip`）、`rsc_beta=0.01`、`rsc_lambda_leak=0.5`、`sfc_beta_0=0.08` 及合法性校验，使 structured `ActorConfig` 保留 RSC 参数。 |
| `verl/trainer/ppo/v1/agent_loop_tq.py` | `GATE5B_ENABLE_PLUGIN=1` 时，`_compute_score` 后检查 `reward_extra_info`：`infra_5xx` 或缺失 `r_task` 即 raise，使 session/prompt 进入失败路径（`failure_keys`），不进入 finished；并同步前序 outputs 的 `reward_score/reward_extra_info`。 |
| `verl/trainer/ppo/v1/trainer_base.py` | `GATE5B_ENABLE_PLUGIN=1` 时导入 `gate5b.register`；`_compute_advantage` 调用 `v1_advantage_hook` 并把返回写回 `advantages/returns`；无 hook 时走 verl 原生路径。 |

**验证边界**：在真实干净 `verl@9cd40aa` checkout 上已执行 patch 结构 + 5 文件 preimage SHA256 + `git apply --check`（PASS）并应用 patch，改动已固化为上述 pinned 仓库 commit；`environment.lock` 的 `verl_file_hashes` 记录 patched 5 文件 hash。当前**仍未跑真实 GPU 1-step/80-step，未跑真实 OpenEnv/vLLM 评测**；`GATE5B_ENABLE_PLUGIN` 仍由 runner runtime_env 注入。拉取命令见 [README.md](README.md)「拉取与环境准备」。

---

## 3. 当前证据链与目录

- 训练入口：`scripts/train_verl.py`（`--hardware/--arm/--steps/--train-files/--val-files/--model-path/--override/--dry-run`）；生成 resolved config、Ray runtime_env 与 `runs/<run_id>/manifest.json`（git SHA、resolved config、data SHA256、关键参数、日志路径）。
- SFT 入口：`scripts/export_arm0_messages.py`（证据→Arm0 输入）、`scripts/build_arm0_sft_dataset.py`、`scripts/train_arm0_sft.py`；M9a 已修 assistant-only 标签 fail-closed（offset 契约失败整批报错、span 缺失/截断/无 label skip + 全量记录、全 skip 失败、`build_dataset` 前移）；证据字段与 Arm0 输入字段的桥接（`verified/tools/task`、`--include-unverified`）仍待 M9b。
- 数据池：`scripts/build_prod_pool_2000.py`（emit screening / build outcomes / export verl）+ `scripts/merge_pool_outcomes.py`；冻结数据只读在 `data/frozen/`（SHA 见 `EXPECTED_SHA256.txt`），不修改 CSV。
- 环境/工具：`scripts/awm_env_server.py`、`src/gate5b/awm_agent_loop.py`、`scripts/bootstrap_repro_env.py`、`scripts/audit_tool_schema_lengths.py`。
- 版本化文档：`PROTOCOL.md`（硬约束）、`DESIGN_v2.md`（本文件，当前设计与实验矩阵）、`DECISIONS.md`（待拍板事项）、`STRUCTURE.md` / `HANDOFF.md`（工程结构/交接）；`DESIGN_v1.md`、`SFT_RL_DESIGN_v1.md` 为冻结历史快照。

---

## 4. 优势 / 奖励 / 边界与指标摘要

- 优势：默认终局组中心化 `A_i = r_task_i - mean_group(r_task)` 广播到 `response_mask=1` token，observation token 为 0，零方差组丢弃，infra 轨迹剔除；`gvpo_taca` 可选（hard/exec/TACA 投影，`b_exec_enabled=false`，见 `DEC-006`）。
- 奖励：Track A 官方 verifier `+1/-1`；Track B 合规拒答 `+0.5` 否则 `-1.0`；infra/verifier 错误走 `infra_5xx`/missing `r_task` → failure_keys；HTTP 500 应用层留训练；不按错误正文子串分类。
- 边界：`boundary_gen.py` 仅消费 quarantine-clean 训练行，做 scenario/schema_sig/exact task/word 13-gram unseen 重叠 fail-closed；三类 `tool_missing/state_deficient/param_missing`；server/client 均按真实 schema 过滤/选择必需工具，track B 题面不改写为“拒答模板”。
- RSC/Arm loss：`support_kl_in` 在 sampler support $S$（top-k=63 + rank-64 `-inf`，`processed_logprobs`）上以 fp32 计算 `D_KL(p^S||q)`、`D_KL(q||p^S)`、`log p_theta(S)`；TIS 权重只 clamp 权重、KL 不做 log-ratio clamp；Arm 2b `beta=0.01/lambda_leak=0.5`，Arm 2a `beta_0=0.08` 常数，Arm 1 走原生 `bypass_mode+ppo_clip` 零额外 KL；M6 后 standalone `compute_rsc_tis_loss` 与 pinned verl `agg_loss` 对齐为 `global_batch_size * l_norm` 分母（默认输入总行数 B，含全空行），runtime `mount_support_guarded_kl` 保持该分母不变并 fail-closed 校验 `global_batch_info` 四键与有效 token raw top-k 行契约；trainer 指标中 loss/诊断保持 SUM，常量 `l_norm`/`sfc_beta_*`/`loss_mode_*` flags 用 MEAN，字符串 `actor/gate5b_loss_mode` 仅保留在 `actor_metrics.jsonl` evidence。
- 评测：AWM task-weighted `Avg@4 = sum(r_task)/sum(rows)`（当前 eval 为 0/1 二值口径，见 §1.5），80-env cluster ratio bootstrap（`B=10000`，另有 env-equal-weighted 诊断与 `paired_cluster_ratio_bootstrap` 实现）；BFCL 只报 20 类 raw accuracy。

---

## 5. 诚实边界、当前未验证项与后续模块

- **验证事实**：历史 v1 记录声称临时 CPU smoke（配置组合、import、prompt/schema、support KL、guard、bootstrap 等）通过；M1 做文档/静态与 YAML 解析校验；M2 做静态与临时 CPU compose/字段校验；M4/M5 做拆分前后 CPU baseline 等价/import 校验；M7a/M9a 做临时 CPU mock 校验；固定 verl 仓库已基于真实 `verl@9cd40aa` checkout 校验 patch（preimage + `git apply --check`）并生成 pinned commit。**仍未跑真实 GPU 1-step/80-step，未跑真实 OpenEnv/vLLM 评测**；任何静态检查、CPU mock 或配置解析都不能当作 GPU/真实训练结论。
- **已知待修/待裁决（M2 已修项与现存待办）**：
  1. 已修（M2）：`gate5b.init_model_path` 已加入 base/arms（arm0_rl=null/Base W0；arm1/2a/2b=`runs/arm0_sft/model/merged`）；优先级 CLI 显式（`--model-path` / `--override actor_rollout_ref.model.path`，冲突报错）> config `gate5b.init_model_path` > base default；本地形态缺失 compose fail-closed（提示先跑 Arm0 SFT 或显式 `--model-path`），CLI 显式保持宽松；manifest `key_params.init_model` 记录 `{path, source, detail, is_local, exists}`；
  2. 已修（M2）：seed 单源（root seed 唯一根 + 未显式路径继承；`gate5b.seed_resolution` / manifest `key_params.seeds` 记录 `{value, source, inherited_from?}`；`--override seed` 与嵌套 override 生效）；
  3. 已修（M7a）：`AWMMCPAgentLoop` 每轮按剩余 response budget 注入/收敛 `max_tokens`，assistant merge 后预算耗尽不执行工具，generator 越界 fail-closed，`_truncate_response` 拒绝裁 mask1；真实 verl/GPU 未验证；
  4. 已修（M9a 代码）：Arm0 SFT assistant-only offset 契约整批 fail-closed、span 缺失/截断/无 label skip+计数+记录，不再回退全序列；真实 Qwen3 tokenizer、证据→Arm0 输入桥字段与模板对齐仍待 M9b/后续；
  5. 已修（M6）：RSC standalone `compute_rsc_tis_loss` 统一为 `global_batch_size * l_norm` 语义并补齐全零 stats，runtime `mount_support_guarded_kl` 保持 pinned verl `agg_loss` 分母不变、补 `global_batch_info` 四键与有效 token raw top-k 行契约 fail-closed；typed config/`global_batch_info`/TQ 布局基于真实 verl 运行未验证（固定 verl 仓库 `D:\00_project\verl-asyncmcp-rl-pinned`，真实 structured config 接受性、vLLM rank-64 `-inf` 输出与 GPU 训练仍待 1-step 验证）；
  6. Arm 1 TIS 语义、评测 `r_task` 0/1 与训练 ±1/±0.5 的口径统一、BFCL staging/配置字段生效范围、prompt/token 预算最终值，待验收裁决及后续模块；`max_assistant_turns/max_parallel_calls` 的 base ↔ `configs/gate5b_agent_loop.yaml`/构造默认双源保留，待后续 config/loop 模块。
- **版本规则**：后续主题性改动新建 `DESIGN_v3.md` 并保留 `DESIGN_v2.md`；历史文件不改写旧结论，只在头部保留指向当前版本的快照说明。
