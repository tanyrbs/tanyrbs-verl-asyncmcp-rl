# VERL / RL 算法设计与工程实现 v2

> 更新日期：2026-12-24（详细数学推导见 `phase3_research/v3_math_design_neon_xhigh.md`；实验原则见 [PROTOCOL.md](PROTOCOL.md)；当前进度见 [HANDOFF.md](HANDOFF.md)；踩坑实录见 [TUNING_AND_PITFALLS.md](TUNING_AND_PITFALLS.md)）。

## 1. 配置分层与无混杂 Arm 矩阵

配置合并链：`verl ppo_trainer.yaml <- configs/base.yaml <- configs/hardware/<hw>.yaml <- configs/arms/<arm>.yaml <- CLI overrides`，由 `src/gate5b/runner_config.py::compose_verl_config` 校验并写入 `runs/<run_id>/manifest.json`。4B 主实验统一起点为 `S* = runs/arm0_sft_s2/model/merged`（All-Linear LoRA `r=32/alpha=32, merge=true`）；长程三分离预算为 `max_turns=20`、单轮 `512`、`max_prompt_length=8192`、共享轨迹容器 `16384`（`assistant + obs`）、总窗口 `24576`、`max_tool_response_length=1200` 字符。

| Arm | 配置文件 | `policy_loss` / `SC` | 优势模式（effective） | 核心机制 |
| :--- | :--- | :--- | :--- | :--- |
| **Vanilla GRPO** | `configs/arms/arm_grpo.yaml` | `vanilla` / `false` | `grpo_std`（除组 std，零方差严格 `0.0`） | 对称 `clip [0.2, 0.2]`, `seq-mean-token-mean`, 无 KL |
| **Vanilla DAPO** | `configs/arms/arm_dapo.yaml`（及 `arm_no_rsc.yaml`） | `bypass_mode` (`no_rsc`) / `false` | `group_centered`（全旧开关归零） | 非对称 `clip [0.2, 0.28]`, `loss_scale_factor=512`, `rollout_is=null`（开箱即用零 override） |
| **Native Seq-GSPO** | `configs/arms/arm_gspo.yaml` | `gspo` / `false` | `group_centered`（全旧开关归零） | 全序列几何平均比率 `clip [0.2, 0.28]`（2-policy 对齐） |
| **Ours-Opt-Only** | `configs/arms/arm2c_opt_only.yaml` | `async_rsc_gspo` / `true` | `group_centered`（零 TACA v3 / M5） | Turn-GSPO + LOO 零漂移 SC + 支持集逆 KL (`beta=0.003`) |
| **Ours-Full** | `configs/arms/arm2c_rsc_gspo.yaml` | `async_rsc_gspo` / `true` | `gvpo_taca` + TACA v3 (`2.5/0.70`) + 手术刀 M5 (`0.08/0.20`) | 旗舰臂（`beta=0.003` 与 `arm2c_opt_only` 对齐，开箱即用零 override） |
| **Ours-CISPO** | `configs/arms/arm2d_rsc_cispo.yaml` | `async_rsc_cispo` / `true` | `gvpo_taca` + TACA v3 (`2.5/0.70`) | 轮级 Detached 裁剪比率（无死区梯度保留消融） |
| **Token RSC+TIS / SFC+KL / DAPO+SC** | `arm2b_rsc` / `arm2a_sfc` / `arm1_dapo` | `bypass_mode` / `true` | 按实验显式声明 | Token 级 TIS / 支持集前向 KL / Clip-Higher+SC 对照 |

**多卡异步硬件 Overlay（`configs/hardware/modal_2x_a100_40g_sep.yaml`）**：物理隔离 `separate_async`——GPU 0 独立 vLLM Rollout（`rollout.n_gpus_per_node=1, standalone_gpu_memory_utilization=0.82`）+ GPU 1 独立 FSDP2 Learner（`trainer.n_gpus_per_node=1, fsdp_size=1, offload_policy=false, hybrid_rollout.enable_switch=false`），使用 `checkpoint_engine.backend=vllm_nccl`、`train_batch_size=16, ppo_mini_batch_size=8, parameter_sync_step=2`、`total_training_steps=25`（`runner_config` 自动按 `steps × parameter_sync_step` 同步 `optim.total_training_steps=50`, `lr_warmup_steps=10`）、`watermark_batches=1.5, max_outstanding_batches=3`。其余单/多卡 overlay 位于 `configs/hardware/`。

## 2. 内置 `verl/` 插件集成清单

基于内置 `verl@9cd40aa`，当前集成 9 个文件（参考哈希见 `environment.lock`）：

| 文件 | 核心职责 |
| :--- | :--- |
| `verl/workers/utils/losses.py` | 签名感知透传 `sc_extras` 与强校验 `turn_ids` 给 `@register_policy_loss`；`*_max` 走 `MAX` 聚合；全臂统一调用 `emit_unified_actor_telemetry` |
| `verl/workers/engine_workers.py` | Actor worker 启动即注册 `gate5b.register.register_plugin()` |
| `verl/trainer/utils/config.py` | `_validate_score_centering_config` 放行 `bypass_mode` + 5 个 `async_*`（与 `runner_config.py` 镜像） |
| `verl/trainer/ppo/score_centering.py` | 按 `policy_loss.loss_mode` 精确分派 `weight_fn`（Turn-GSPO/CISPO 用单位权重 $c_t^{(1)}$）并保留 `sc_log_support_mass_raw` |
| `verl/workers/config/rollout_correction.py` | Typed 字段（`gate5b_loss_mode`/`rsc_beta`/`rsc_lambda_leak`/`sfc_beta_0`/`turn_ratio_mode`/`cispo_granularity`）与 fail-closed 组合校验 |
| `verl/trainer/ppo/v1/trainer_base.py` | 接入 `v1_advantage_hook`；P0-6 `strict_zero` 仅跳 `_update_actor`；写 `version_span`/`traj_staleness`/`turn_ids` 入 TQ；`_update_actor` 透传 `global_step` 与 `local_trigger_step` |
| `verl/experimental/agent_loop/agent_loop.py` | 放行多轮 `topk_log_probs` 并填充对齐 `support_complete` 标记 |
| `verl/trainer/ppo/v1/agent_loop_tq.py` | `infra_5xx` 或缺 `r_task` 路由 `failure_keys`，不进入训练批次 |
| `verl/trainer/ppo/v1/streaming_dataloader.py` | 单调 `dispatch_seq` 持久化/恢复与确定性主序展开 |

## 3. 核心算法模块

### 3.1 一等公民 `@register_policy_loss`（`src/gate5b/losses/{support_kl,policy_losses}.py`）
显式注册 `async_rsc_tis`、`async_rsc_gspo`、`async_rsc_cispo`、`async_sfc_kl`、`async_ppo_clip`：
1. **跨轮异步 Staleness 隔离**：按 `turn_ids` 计算每轮支持集归一化几何平均比率 $\log s_{i,m}^S = \frac{1}{|T_{i,m}|}\sum_{t \in T_{i,m}}(\log p_\theta^S(y_{i,t}) - \log q(y_{i,t}))$。
2. **零额外前向精确零漂移 SC（`turn_ratio_mode="loo"`）**：留一轮级比率使轮权重严格独立于当前 token $y_{i,t}$，乘以单次前向单位中心化项 $c_t^{(1)}$ 实现 `~1e-9` 级零期望漂移。
3. **活跃裁剪守卫与支持集逆 KL**：`sc_correction` 乘以精确活跃掩码 $\mathbb{I}[\text{pg\_losses2} \le \text{pg\_losses1}] \wedge \mathbb{I}[\log s \le 10.0]$ 使被裁剪轮梯度严格为 `0.0`；可选支持集逆 KL + 泄漏壁垒 $\beta (D_{\mathrm{KL}}(p_\theta^S \| q) + \lambda_{\mathrm{leak}}(-\log p_\theta(S)))$。

### 3.2 因果写历史轮级信用分配（`src/gate5b/algorithms/taca_v3.py`）
- **规范化写历史锚点 `H(m)`（M6）**：仅由成功 HTTP 2xx DB 改写构建，配合层次贝叶斯收缩（$\kappa=2.0$）、M1 可达性早停锁、M2 胜轨写后读剥离、D-01/D-13 胜轨错误与冗余循环上界锁（`hi_m=1.0`）、M3 fp64 箱式水填充 + fp32 `±1 ULP` 精确守恒涂色（零翻号、零长度膨胀）。注：不含完整论文 TACA 的 Decision Contrast / Supervised Replay。
- **手术刀级 M5 正交零方差故障预算**：仅作用于 normal all-fail `0/8` 组的 `protocol_error / tool_not_found / is_dup_noop` 轮，总质量受控于 `zv_fault_budget_ratio * step_normal_mixed_abs`（`ratio ∈ [0.0, 0.20]`, `zv_fault_c_zv ∈ [0.0, 0.50]`，且 `ratio > 0 => c_zv > 0` fail-closed）。只要前 `max_parallel_calls` 个闭合 `<tool_call>` 块合法且其后存在越界并发或 512-token 截断后缀，`awm_agent_loop.py` 均二分定位第 `max_parallel_calls` 个 `</tool_call>` 结束偏移 `proto_fault_start_tok`，**仅惩罚越界并发后缀 `[proto_fault_start_tok, end_tok)`，保护前 `max_parallel_calls` 个合法工具调用为 `0.0`**。
- **三层互斥 fail-closed**：`runner_config` / `register` / `gvpo_taca` 同步校验 `advantage_mode ∈ {gvpo_taca, group_centered, grpo_std}`，禁止 TACA v3/`zv` 与旧开关或非 `gvpo_taca` 混用。

## 4. 全臂统一遥测与 Modal 执行器

- **统一遥测**：全臂均向 `actor_metrics.jsonl` 写入 `dp_size`、`global_step`、`local_trigger_step`、`resp_tokens`、损失/KL 标量与 `by_version_span` / `by_staleness` 分桶；`scripts/summarize_run.py` 按 `(global_step, local_trigger_step)` 分组求和除 `dp_size`（防多卡与 `parameter_sync_step>1` 虚报），分桶按原始和做 Kish ESS 池化。
- **Modal 执行器（`scripts/modal_train.py`）**：`prepare` 自动构建去重、确定性洗牌且零 unseen 重叠的 `pool_combined`（绑源池 SHA256）；`train` 支持单卡与 `2×A100-40GB`（`sep` 硬件默认 `A100-40GB:2`、`timeout=9000s`、防呆 `save_freq=13` 保留半程与末步 ckpt、自动传 `--max-gpus`）；`eval` 跑 `AWM-Unseen-250`；`eval_bfcl` 基于叠加在缓存 `base_image` 之上的独立 `bfcl_image` 默认在 `A10G`（`--max-num-seqs 32`）跑 32K `BFCL v4 Path B`。
