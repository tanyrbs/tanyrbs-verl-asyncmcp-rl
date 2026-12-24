# VERL / RL 算法设计与工程实现 v2（当前单一真源）

> 更新日期：2026-12-21（Phase 3 Round 6：完成 D-01..D-12 修复与离线复算；**本轮无新 GPU 结果，所有 4×4090 / 4×32GB / TACA v3 在线结果均 `[待实测]`**）。
> 完整历史快照见 [docs/archive/DESIGN_v2_pre_r5_20261221.md](docs/archive/DESIGN_v2_pre_r5_20261221.md)、[DESIGN_v1.md](docs/archive/DESIGN_v1.md) 与 [SFT_RL_DESIGN_v1.md](docs/archive/SFT_RL_DESIGN_v1.md)。
> 硬约束见 [PROTOCOL.md](PROTOCOL.md) / [AGENTS.md](AGENTS.md)；当前进度见 [HANDOFF.md](HANDOFF.md)；活跃决策见 [DECISIONS.md](DECISIONS.md)。

---

## 1. 当前主线与无混杂 Arm 矩阵

### 1.1 配置分层与起点
- 分层组合：`verl ppo_trainer.yaml <- configs/base.yaml <- configs/hardware/<hw>.yaml <- configs/arms/<arm>.yaml <- CLI overrides`，由 `src/gate5b/runner_config.py::compose_verl_config` 运行时 OmegaConf 合并并落盘 `runs/<run_id>/manifest.json`。
- 唯一锁定 RL 起点：**`S* = runs/arm0_sft_s2/model/merged`**（`S2-Hybrid`：`727` 条，`AWM-Unseen-250` `Avg@4=20.70%` / Wave 1A 干净重评 `19.90%`）；`S1` 永久保留；`Thinking-2507` 已淘汰（`DEC-025`）。
- 优先级：CLI `--model-path` / `--override actor_rollout_ref.model.path` > `gate5b.init_model_path` > base default；Seed 单源 `seed: 2026` 传播至 9 个依赖路径并记录 `key_params.seeds`。

### 1.2 Arm 定义（Round 5 无混杂口径）

| Arm | 配置入口 | `loss_mode` / `score_centering` | 优势默认（effective） | KL / TIS | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Arm 0 SFT (`S*`)** | `configs/arms/arm0_sft.yaml` | SFT（无 RL loss） | — | — | All-Linear LoRA `r=32/alpha=32`, merge=true, `max_seq_len=24576` |
| **Arm 0-RL** | `configs/arms/arm0_rl.yaml` | `rsc_tis` / `true` | 继承 base（须按实验显式覆盖） | `token TIS cap=2.0`, `beta=0.01`, `lambda_leak=0.5` | `init_model_path=null`（Base W0 起步） |
| **Arm 1 (`DAPO+SC`)** | `configs/arms/arm1_dapo.yaml` | `ppo_clip` / `true` | **`group_centered`**（Round 5 已显式关闭 `c_hard`/`b_exec`/`b_max`/`alpha`/`cap`/`v3`/`zv`） | `clip [0.2, 0.28]`, `rollout_is=null`, 零额外 KL | 无旧 TACA 惩罚混杂；仅测 Clip-Higher + SC |
| **Arm 2a (`SFC+KL`)** | `configs/arms/arm2a_sfc.yaml` | `sfc_kl` / `true` | 继承 base（对比时显式覆盖） | `rollout_is=null`, 常数 `sfc_beta_0=0.08` forward KL | 若设 `sfc_beta_0=0.0` 则为 shared-RSC 下的 No-TIS/No-KL |
| **Arm 2b (`RSC+TIS`)** | `configs/arms/arm2b_rsc.yaml` | `rsc_tis` / `true` | 继承 base（TACA v3 须显式关闭旧开关） | `token TIS cap=2.0`, `beta=0.01`, `lambda_leak=0.5` | 旗舰路径；搭配 `taca_v3_strength=2.5, text_weight=0.70` |
| **Arm `no_rsc`** | `configs/arms/arm_no_rsc.yaml` | **`no_rsc` / `false`** | **`group_centered`**（Round 6 已显式关闭 `c_hard`/`b_exec`/`b_max`/`alpha`/`cap`/`v3`/`zv`） | `loss_type=reinforce|ppo_clip`, `rollout_is=token|null` | 显式 opt-in 真 No-RSC；搭配 `ppo_clip + rollout_is=null` 即真 Vanilla DAPO；**绕过 `mount_support_guarded_kl`，无 `actor_metrics.jsonl`，须读 `verl_run.log` + `trajectories.jsonl`** |

> **历史口径提示**：Round 1–4 期间 `arm1_dapo.yaml` 未覆盖 `gate5b.advantage_mode`，因此隐式继承了 `base.yaml` 的 `gvpo_taca, c_hard=0.25, b_exec_enabled=true`。Round 5 已修复 `arm1_dapo.yaml`；后续 4×4090 / 4×32GB 对比务必通过 `manifest.json` 核验实际生效字段。

### 1.3 锁定超参预算与硬件 Overlay
- **长程三分离预算（`DEC-018`）**：`max_assistant_turns=20`（上限）、`max_tokens_per_turn=512`、`max_prompt_length=8192`、共享轨迹容器 `max_response_length=max_response_tokens=16384`（`assistant + tool observation`）、`max_model_len=max_context=ppo_max_token_len_per_gpu=24576`、`max_tool_response_length=1200` 字符、`loss_scale_factor=512`、`loss_agg_mode=seq-mean-token-sum-norm`。
- **硬件 overlay**（均显式 `strategy=fsdp2, fsdp_config.strategy=fsdp2, model_dtype=bf16`）：
  - `configs/hardware/autodl_4x4090.yaml`：`fsdp_size=4, offload_policy=false, util=0.55, watermark_batches=1, batch=16`（B3 配置已修，**实机 2-step probe 待跑**；24GB 下须实测 `offload_policy=false/true` 与 `util`）。
  - `configs/hardware/autodl_4x32g.yaml`：`fsdp_size=4, offload_policy=false, util=0.60, watermark_batches=2.5, batch=16`（**拒绝 V100-32GB `sm_70`**；RTX 5090 `sm_120` 须实机 probe 核验 `torch 2.14.0+cu130 / vllm 0.35.0 / flash_attn 2.8.3`）。
  - `configs/hardware/colab_1x_a100_80g.yaml` / `colab_1x_l4.yaml`：单卡探针与机制档。

---

## 2. 内置固定 `verl/` 源码改动（6 文件锁）

`verl/`（baseline `verl@9cd40aac10c2412ddb31fcc1728a14d0501e83a4`）随仓库内置管理，无独立 patch 文件；**`environment.lock` 精确锁定以下 6 个文件**（Round 5 `bootstrap_repro_env.py --ensure-verl-readonly` 校验 `ok=true`，6/6 匹配）：

| 文件 | 行数 | 核心改动 |
| :--- | ---: | :--- |
| `verl/experimental/agent_loop/agent_loop.py` | 1411 | 放行多轮 `topk_log_probs`；`pad_rollout_topk_with_support` 填充 dummy support 并标记 `support_complete` |
| `verl/trainer/ppo/score_centering.py` | 703 | 插件导入 `gate5b.register`；fp32 `support_kl_in` 输出 `sc_d_kl_rev_in/fwd_in`；`ppo_loss` 后调用 `mount_support_guarded_kl` |
| `verl/workers/config/rollout_correction.py` | 708 | typed 字段 `gate5b_loss_mode`（含 `no_rsc` 显式 opt-in 锁 `score_centering=False`）、`rsc_beta`、`rsc_lambda_leak`、`sfc_beta_0` |
| `verl/trainer/ppo/v1/agent_loop_tq.py` | 330 | `infra_5xx` 或缺失 `r_task` 路由 `failure_keys`，不进入 finished partition |
| `verl/trainer/ppo/v1/trainer_base.py` | 2174 | 接入 `v1_advantage_hook`；P0-6 `strict_zero` 仅跳 `_update_actor`（保留 `on_step_end()`）；padding 行 tag `-1`；写 `version_span`/`traj_staleness` 入 TQ；`_update_actor` 透传 `global_step` |
| `verl/trainer/ppo/v1/streaming_dataloader.py` | 1461 | P0-1 单调 `dispatch_seq` 持久化与恢复、`_select_prompt_uids` 确定性排序、`_materialize_batch` 主序/组内序展开 |

---

## 3. TACA v3（M1–M6）与三层 Fail-Closed 规范

- **新增 3 个配置键**（全进 `runner_config` / `manifest.json` / `adv_hook.params`）：
  - `gate5b.taca_v3_strength`（默认 `0.0`，范围 `[0.0, 3.0]`）：预注册主配置 **`2.5`**，稳健对照 `2.0`。
  - `gate5b.taca_v3_text_weight`（默认 `1.0`，范围 `[0.1, 1.0]`）：预注册主配置 **`0.70`**，稳健对照 `0.75`。
  - `gate5b.zv_fault_budget_ratio`（默认 `0.0`，范围 `[0.0, 0.05]`）：仅 `normal & is_zero_var & mean_r<0` 的 `protocol_error/tool_not_found/is_dup_noop` 轮；步级预算 `<= ratio * step_normal_mixed_abs`，全零步预算 `=0` 保护 P0-6。
- **三层互斥 fail-closed（Round 5–6 修复闭合）**：`runner_config._validate_advantage_config`（及 `compose_verl_config` 调用 `rsc_tis.resolve_loss_mode` / `_assert_arm_matches_rollout_correction`）、`register.v1_advantage_hook` 与 `gvpo_taca.{compute_gvpo_taca_advantages,gate5b_adv_est}`（Round 6 取消提前 `float()` 强转并在 `group_centered` 拒 `bool`）全入口同步：
  - `(taca_v3_strength>0 or zv_fault_budget_ratio>0)` 必须 `advantage_mode='gvpo_taca'` 且拒绝 `match_protect_redistrib_cap>0`；
  - `taca_v3_strength>0` 拒绝 `match_protect_alpha>0`、`c_hard>0`、`b_exec_enabled=True`、`b_max>0`；
  - `zv_fault_budget_ratio>0` 拒绝 `c_hard>0`、`b_exec_enabled=True` 及（config/register 层）`algorithm.filter_groups.enable=true & metric='r_task'`。
- **算法核心（`src/gate5b/gvpo_taca.py`）**：
  - `H(m)` 因果有序有效写历史 + M6 `valid_mutated` 写成功锁（`tool_call_ok` + HTTP 2xx，拒 `http_500_app`）；**Round 5 修复**：`is_readonly_grp` 改为基于 M6 过滤后的 `grp_feats[*]["mutated"]`，不再使用原始 `tr.ever_mutated_db`。
  - K=8 状态-动作图去重/循环掩码；层次贝叶斯 $\kappa=2.0$；M1 非工具轮可达性早停锁；M2 胜轨写后非改库读剥离 $\Delta_{glob}$；**Round 6 D-01 修复**：胜轨（`s_i > 0`）非循环工具轮 `cls in ("hard","exec")` 改为 `phi = min(phi, 0.0) - 0.5 * fault_bonus`、`role = "pass_recovered_err"`、`hi_m = 1.0`（绝不判 `pass_decisive_tool` 或放大至 `w>1.0`）；M3 无越界 `paint_fp32_conserved_exact`（`adv[s:e]` 切片 + 同轮 ±1 ULP 残差兜底至 `<=1e-6`，运行时断言 sum/L1 `<=1e-4`、无翻号、不穿透 `a_clip`；早返路径亦 clamp 至 `[-a_clip, a_clip]`）+ 独立闭合返回。
  - **Round 5 指标修复**：TACA v3 分支 `good_tool_tok_count` 与 `good_tool_raw_sum_all` 改用 `good_tool_m`，不再混入非 good tool token。
- **`s=0` 逐 bit 等价 `S0` 前提**：仅当显式 `c_hard=0, b_exec_enabled=false, b_max=0, match_protect_alpha=0, match_protect_redistrib_cap=0, zv_fault_budget_ratio=0, taca_v3_strength=0` 时成立。

---

## 4. D-Minimal 分桶诊断与汇总（Round 5 修复闭合）

- **`src/gate5b/rsc_tis.py`**：
  - 支持集归一化公式保持 `(log_probs - log_support) - old_log_probs`、`response_mask` 掩蔽、`-1` padding tag 排除。
  - **Round 5–6 修复**：`_unwrap_non_tensor_scalar` 正确解包 `NonTensorData` / 0-D Tensor / numpy 标量（拒 `bool`）并检查 `data.non_tensor_batch`；异常记录 `logger.warning(...)` + `bucket_metrics_error`；仅 `mode=="rsc_tis"` 计算真实 TIS 统计量（非 TIS 输出 `None` + `tis_active=False`）；**Round 6**：全 3 模式在 `actor_metrics.jsonl` 写入 `dp_size`，缺失 `dkl_padded`/`thm` 时分桶输出 `None`（而非 `0.0`）。
  - 分桶新增原始可加和统计：`d_kl_sum/d_kl_tokens`、`sc_train_head_mass_sum/sc_train_head_mass_tokens`、`weight_sum/weight_sq_sum/is_clip_count`。
- **`scripts/summarize_run.py`**：
  - `_read_evidence_stream` 对 `actor_metrics.jsonl` 按 `global_step` 保留最新 segment（注：`adv_hook.jsonl` 尚无 `global_step` 段去重）。
  - **Round 6 修复**：`global_step_sum` 与 `legacy_total_div_steps` 均除以有效 `dp_size`（旧单卡行缺字段默认 `1`），消除 4-GPU 4× 虚报；分桶池化保持跨 rank 原始 token/weight 和直接累加（绝不除 `dp_size`）；`_pool_bucket_rows` 仅在缺 `d_kl_sum`/`sc_train_head_mass_sum` 键时才回退旧行；`_summarize_trajectories` 新增 `version_span_mean/max`（保留 `trajectory_staleness_mean/max` 兼容别名并注明实为 `version_span`）；`STEP_KEYS`/`_summarize_adv_hook`/`_config_summary` 补齐 13 个 TACA v3 字段。
  - **观测边界**：`arm_no_rsc`（`score_centering=false`）在 `engine_workers.py` 直派原生 `ppo_loss`，不生成 `actor_metrics.jsonl`；其训练稳定性与 span/staleness 须从 `verl_run.log` + `trajectories.jsonl` 读取。
  - 输出 `actor_by_version_span` / `actor_by_staleness`（顶层与 `actor_stats` 内）及 `actor_stats.bucket_metrics_error_count/errors`：用 Kish ESS `(Σw)^2/(nΣw²)` 跨行池化 `ess`、token 加权聚合 `is_clip_frac`/`d_kl`/`sc_train_head_mass`（含 `by_global_step` 细分），旧行缺原始和时报 `ess=None` + `ess_agg_mode="unavailable_missing_raw_sums"`，禁止简单平均 `ess` 标量。

---

## 5. 诚实边界与验证状态

- **已验证（GPU，Colab 单卡 preliminary）**：`1×L4` 探针/pilot/1.7B、`1×A100-40GB/80GB` Base `17.40%`、`S1` `19.20%`、`S*` `20.70%`（干净重评 `19.90%`）、旧 Arm A/B（干净重评 `25.10%/26.60%`）、Wave 1B `S0/S1/S2` 50 步 `sync`（`24.40%/25.30%/24.70%`，`S*-Valid` 口径 `S0 vs S* +2.30pp p=0.0066, n=827`；`S1/S2` `n=828`）。详见 [docs/archive/EXP_4B_REPORT.md](docs/archive/EXP_4B_REPORT.md)、[docs/archive/EXP_1P7B_REPORT.md](docs/archive/EXP_1P7B_REPORT.md)。
- **已验证（CPU 离线，非 GPU）**：Round 6 更新后单测 `p3_r4_stage2_unit_tests.py` **150/150 PASS**；`bootstrap_repro_env.py --ensure-verl-readonly` **6/6 ok**；`train_verl.py --verl-dir ./verl --dry-run` 核验 `arm1_dapo`、`arm2b_rsc+v3`、裸 `arm_no_rsc` 全过且非法 `no_rsc+score_centering=true` 返回 `rc=2`；真实 4B Wave 1B S0/S1/S2 离线复算 `p3_r4_stage2_final_verify.py` **全部硬门槛 `ALL_OK`**（胜轨 `hard/exec` 错误轮 `w>1.0` 归零 `0/0/0`；PRIMARY moved **`16.33%/17.12%/16.56%`**、tL1 **`79.31%/80.22%/80.97%`**、tAmp **`94.33%/93.70%/94.90%`**，详见 [HANDOFF.md](HANDOFF.md)）。
- **未验证（`[待实测]`）**：`4×RTX 4090` / `4×RTX 5090 (32GB)` 实机 probe 与多卡主矩阵、TACA v3 GPU 在线训练与评测、`no_rsc` GPU 实跑、`b_max=0.20` 投影触发（1.7B G 为 0 触发）、训练臂 BFCL v4 / $\tau^2$-bench、`vllm:num_preemptions` 实机监控。
