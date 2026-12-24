# VERL / RL 算法设计与工程实现 v2（Round 7 正规化架构单一真源）

> 更新日期：2026-12-23（Phase 3 Round 7：升级为 **9 文件 SHA256 锁定 `verl` 一等公民插件注册架构**并通过 Carbon High 红队审计闭环——`@register_policy_loss` 注册 `async_rsc_{tis,gspo,cispo}/async_sfc_kl/async_ppo_clip`、Turn-Level Support-Aligned GSPO/CISPO + LOO 精确零漂移单次前向 Score Centering + 活跃裁剪守卫、`verl/trainer/utils/config.py` 启动白名单、`turn_ids` 透传、全臂统一 `actor_metrics.jsonl` 遥测根治 D-04、独立 `src/gate5b/algorithms/taca_v3.py` 与 D-13 修复；**本轮无新 GPU 结果，所有 4×4090 / 4×32GB / Turn-GSPO / Turn-CISPO / TACA v3 在线结果均 `[待实测]`**）。
> 完整数学推导见外部研究区 `phase3_research/v3_math_design_neon_xhigh.md`；6 文件钩子时期旧快照见 [docs/archive/DESIGN_v2_pre_r7_20261223.md](docs/archive/DESIGN_v2_pre_r7_20261223.md) 与 [docs/archive/INDEX.md](docs/archive/INDEX.md)。
> 硬约束见 [PROTOCOL.md](PROTOCOL.md) / [AGENTS.md](AGENTS.md)；当前进度见 [HANDOFF.md](HANDOFF.md)；活跃决策见 [DECISIONS.md](DECISIONS.md)。

---

## 1. 正规化架构与无混杂 Arm 矩阵

### 1.1 配置分层与起点
- 分层组合：`verl ppo_trainer.yaml <- configs/base.yaml <- configs/hardware/<hw>.yaml <- configs/arms/<arm>.yaml <- CLI overrides`，由 `src/gate5b/runner_config.py::compose_verl_config` 运行时 OmegaConf 合并并落盘 `runs/<run_id>/manifest.json`（含 `policy_loss_mode`、`turn_ratio_mode`、`cispo_granularity` 与硬件摘要）。
- 唯一锁定 RL 起点：**`S* = runs/arm0_sft_s2/model/merged`**（`S2-Hybrid`：`727` 条，`AWM-Unseen-250` `Avg@4=20.70%` / Wave 1A 干净重评 `19.90%`）；`S1` 永久保留；`Thinking-2507` 已淘汰（`DEC-025`）。
- 优先级：CLI `--model-path` / `--override actor_rollout_ref.model.path` > `gate5b.init_model_path` > base default；Seed 单源 `seed: 2026` 传播至 9 个依赖路径并记录 `key_params.seeds`。

### 1.2 Arm 定义（Round 7 正规无混杂矩阵）

| Arm | 配置入口 | `policy_loss.loss_mode` / `score_centering` | 优势默认（effective） | KL / 比率机制 | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Arm 0 SFT (`S*`)** | `configs/arms/arm0_sft.yaml` | SFT（无 RL loss） | — | — | All-Linear LoRA `r=32/alpha=32`, merge=true, `max_seq_len=24576` |
| **Arm 0-RL** | `configs/arms/arm0_rl.yaml` | `bypass_mode` (`rsc_tis`) / `true` | 继承 base（按实验显式覆盖） | Token TIS `cap=2.0`, `beta=0.01`, `lambda_leak=0.5` | `init_model_path=null`（Base W0 起步） |
| **Arm 1 (`DAPO+SC`)** | `configs/arms/arm1_dapo.yaml` | `bypass_mode` (`ppo_clip`) / `true` | **`group_centered`**（全旧开关显式归零） | `clip [0.2, 0.28]`, `rollout_is=null`, 零额外 KL | 无旧 TACA 混杂；测 Clip-Higher + SC |
| **Arm `no_rsc`** | `configs/arms/arm_no_rsc.yaml` | `bypass_mode` (`no_rsc`) / **`false`** | **`group_centered`**（全旧开关显式归零） | `loss_type=reinforce|ppo_clip`, `rollout_is=token|null` | 真 No-RSC / Vanilla DAPO；**已接入统一 `actor_metrics.jsonl` 遥测（D-04 已根治）** |
| **Arm `gspo`** | `configs/arms/arm_gspo.yaml` | **`gspo`**（原生 verl） / **`false`** | **`group_centered`**（全旧开关显式归零） | 全序列几何平均比率裁剪 `clip [0.2, 0.28]`（2-policy `bypass_mode=true` 与 `arm2c_rsc_gspo` 对齐防 TIM 过裁剪；上游 3-policy `[3e-4, 4e-4]` 可 CLI 覆盖） | 原生序列级 GSPO（Qwen3, arXiv:2507.18071）对照基线；含统一遥测 |
| **Arm 2a (`SFC+KL`)** | `configs/arms/arm2a_sfc.yaml` | `bypass_mode` (`sfc_kl`) / `true` | 继承 base（对比时显式覆盖） | `rollout_is=null`, 常数 `sfc_beta_0=0.08` forward KL | 支持集前向 KL 对照 |
| **Arm 2b (`RSC+TIS`)** | `configs/arms/arm2b_rsc.yaml` | `bypass_mode` / `async_rsc_tis` / `true` | 继承 base（TACA v3 显式清零旧开关） | Token TIS `cap=2.0`, `beta=0.01`, `lambda_leak=0.5` | Token-level 支持集对齐旗舰基线 |
| **Arm 2c (`Turn-GSPO+SC+V3`)** | `configs/arms/arm2c_rsc_gspo.yaml` | **`async_rsc_gspo`** / **`true`** | **`gvpo_taca` + TACA v3 (`2.5/0.70`)**（旧开关全归零） | 轮级支持集几何平均比率（`turn_ratio_mode=loo`）+ 活跃掩码单位 SC + 逆 KL (`beta=0.01, lambda_leak=0.5`) | **Round 7 一等公民注册旗舰**：跨轮 staleness 隔离 + 精确零漂移 SC + 防反裁剪发散 |
| **Arm 2d (`Turn-CISPO+SC+V3`)** | `configs/arms/arm2d_rsc_cispo.yaml` | **`async_rsc_cispo`** / **`true`** | **`gvpo_taca` + TACA v3 (`2.5/0.70`)**（旧开关全归零） | Detached 裁剪轮级比率（`cispo_granularity=turn, turn_ratio_mode=loo`）+ 精确零漂移 SC + 逆 KL | **Round 7 一等公民注册消融**：无死区梯度保留 |

### 1.3 锁定超参预算与硬件 Overlay
- **长程三分离预算（`DEC-018`）**：`max_assistant_turns=20`（上限）、`max_tokens_per_turn=512`、`max_prompt_length=8192`、共享轨迹容器 `max_response_length=max_response_tokens=16384`（`assistant + tool observation`）、`max_model_len=max_context=ppo_max_token_len_per_gpu=24576`、`max_tool_response_length=1200` 字符、`loss_scale_factor=512`、`loss_agg_mode=seq-mean-token-sum-norm`。
- **硬件 overlay**（均显式 `strategy=fsdp2, fsdp_config.strategy=fsdp2, model_dtype=bf16`）：
  - `configs/hardware/autodl_4x4090.yaml`：`fsdp_size=4, offload_policy=false, util=0.55, watermark_batches=1, batch=16`（实机 2-step probe `[待实测]`）。
  - `configs/hardware/autodl_4x32g.yaml`：`fsdp_size=4, offload_policy=false, util=0.60, watermark_batches=2.5, batch=16`（优先测试高 staleness 异步；拒绝 V100 `sm_70`，RTX 5090 `sm_120` 须先 2-step probe `[待实测]`）。

---

## 2. 内置固定 `verl/` 正规插件集成（9 文件 SHA256 锁）

`verl/`（baseline `verl@9cd40aac10c2412ddb31fcc1728a14d0501e83a4`）随仓库内置管理，无独立 patch 文件；**`environment.lock` 精确锁定以下 9 个文件**（`bootstrap_repro_env.py --ensure-verl-readonly` 校验 `ok=true`，9/9 匹配）：

| 文件 | 行数 | 核心职责 |
| :--- | ---: | :--- |
| `verl/workers/utils/losses.py` | 341 | 签名感知透传 `sc_extras`（含 masked `sc_sampler_head_mass`）与 shape/dtype 校验后的 `turn_ids` 给 `@register_policy_loss`（零破坏原生 `gspo`/`cispo`/`vanilla`）；`*_max` 走 `MAX` 聚合且保留纯 `actor/gate5b_pg_loss`；对全部臂（含 `no_rsc`/`gspo`/`cispo`）统一调用 `emit_unified_actor_telemetry`（**根治 D-04**） |
| `verl/workers/engine_workers.py` | 998 | Actor worker 启动即注册 `gate5b.register.register_plugin()`（确保 `score_centering=false` 时全部 5 个 `async_*` loss 亦已注册） |
| `verl/trainer/utils/config.py` | 236 | `_validate_score_centering_config` 放行全部 6 个支持集对齐 `policy_loss.loss_mode`（`bypass_mode` + 5 个 `async_*`），并与 `runner_config.py` 镜像校验保持同构 |
| `verl/trainer/ppo/score_centering.py` | 734 | 按 `policy_loss.loss_mode` 精确分派 `weight_fn`（`async_rsc_gspo` / `async_sfc_kl` / turn-`async_rsc_cispo` 用单位权重 $c_t^{(1)}$，token-`async_rsc_cispo` 用 CISPO 权重，`async_rsc_tis` 用 TIS 权重，`async_ppo_clip` 用 PPO 权重）；保留 `sc_log_support_mass_raw` 透传 `sc_extras`；仅在 legacy `bypass_mode` 走旧 `mount_support_guarded_kl` |
| `verl/workers/config/rollout_correction.py` | 773 | Typed 字段 `gate5b_loss_mode`（8 种模式）、`rsc_beta`、`rsc_lambda_leak`、`sfc_beta_0`、`turn_ratio_mode`（`inclusive|loo`）、`cispo_granularity`（`auto|turn|token`）及 fail-closed 组合校验（含 `{gspo,cispo,rsc_gspo,rsc_cispo}` 禁 `rollout_is` 与 `score_centering=false` 禁 `rsc_beta>0`） |
| `verl/trainer/ppo/v1/trainer_base.py` | 2176 | 接入 `v1_advantage_hook`；P0-6 `strict_zero` 仅跳 `_update_actor`（保留 `on_step_end()`）；写 `version_span`、`traj_staleness` 与 **`turn_ids`** 入 TQ；`_update_actor` 透传 `global_step` |
| `verl/experimental/agent_loop/agent_loop.py` | 1411 | 放行多轮 `topk_log_probs`；`pad_rollout_topk_with_support` 填充 dummy support 并标记 `support_complete` |
| `verl/trainer/ppo/v1/agent_loop_tq.py` | 330 | `infra_5xx` 或缺失 `r_task` 路由 `failure_keys`，不进入 finished partition |
| `verl/trainer/ppo/v1/streaming_dataloader.py` | 1461 | P0-1 单调 `dispatch_seq` 持久化与恢复、确定性排序与主序/组内序展开 |

---

## 3. 核心算法子包（核心数学推导见 `v3_math_design_neon_xhigh.md`）

### 3.1 一等公民 `@register_policy_loss`（`src/gate5b/losses/{support_kl,policy_losses}.py`）
- 显式注册 5 个 Policy Loss（`register_asyncmcp_policy_losses()`，零 import 副作用）：`async_rsc_tis`、`async_rsc_gspo`、`async_rsc_cispo`、`async_sfc_kl`、`async_ppo_clip`。
- **相比原生序列级 GSPO（Qwen3, arXiv:2507.18071）的三大数学升级**：
  1. **跨轮异步 Staleness 隔离**：按 `turn_ids` 计算每轮支持集归一化几何平均比率 $\log s_{i,m}^S = \frac{1}{|T_{i,m}|}\sum_{t \in T_{i,m}}(\log p_\theta^S(y_{i,t}) - \log q(y_{i,t}))$，消除 `version_span >= 1` 下的过裁剪塌缩与稀释漏裁。
  2. **零额外前向精确零漂移 Score Centering（`turn_ratio_mode="loo"`）**：留一轮级比率使轮权重 $\bar{w}_{i,m,-t}$ 严格独立于当前 token $y_{i,t}$，直接乘以单次前向的单位中心化项 $c_t^{(1)}$ 即可达全枚举期望梯度 `2.79e-9 ~ 6.83e-9`（相比无 SC 降漂移 $5.3\times 10^6\times$）；默认 `"inclusive"` 时精确消除 $O(1)$ 主导 TIM 漂移且在 `turn_ids=None, sc=False, beta=0` 下与原生 `verl` `gspo`/`cispo` 逐 bit 等价（`diff=0.0`）。
  3. **GSPO 活跃裁剪守卫（防反裁剪发散）**：`sc_correction` 严格乘以精确活跃掩码 $\mathbb{I}[\text{pg\_losses2} \le \text{pg\_losses1}] \wedge \mathbb{I}[\log s \le 10.0]$，使被裁剪/截断轮总梯度严格为 `0.0`，根除遗漏掩码时导致的 $D_{\text{KL}}(q \| p_\theta^S)$ 正反馈发散。

### 3.2 独立 TACA v3 算法子包（`src/gate5b/algorithms/taca_v3.py`）与 GiGPO 定位
- **与 GiGPO（`verl-agent`, arXiv:2505.10978）的理论关系**：在 SQL-MCP 高自由度 JSON 观测下原始字符串锚点碰撞率极低；TACA v3 的 M6 写成功锁因果有序写历史 `H(m)` 构造了读不变、失败写不变商空间下的**规范化语义锚点状态**，并以层次贝叶斯收缩（$\kappa=2.0$）+ 盒约束 fp64 水填充 + fp32 `±1 ULP` 守恒涂色保证零翻号、精确代数/L1 守恒与有界 L2 方差（仍明确声明**非完整论文 TACA**，无 Decision Contrast / Supervised Replay）。
- **已闭环边界守卫**：M1 可达性早停锁、M2 胜轨写后非改库读剥离、M3 守恒涂色与早返 clamp、M5 正交 ZV 故障预算、M6 有效写锁、**D-01** 胜轨错误自愈守卫（`pass_recovered_err`, `hi_m=1.0`）、**D-13** 胜轨冗余循环上界锁（`pass_redundant_loop`, `hi_m=1.0`）。
- **三层互斥 fail-closed**：`runner_config` / `register` / `gvpo_taca` 同步拦截 TACA v3 / `zv` 与旧版 v1/v2 开关冲突。

---

## 4. 全臂统一分桶遥测与汇总（`src/gate5b/rsc_tis.py` + `scripts/summarize_run.py`）

- **统一遥测**：`verl/workers/utils/losses.py` 在全部非 legacy 路径调用 `emit_unified_actor_telemetry`，向 `actor_metrics.jsonl` 统一写入 `dp_size`、`global_step`、`resp_tokens`、`policy_loss_mode`、`pg_loss`/`kl_loss`/`d_kl_rev_in`/`leak_barrier`/`turn_ratio_mean/max`/`effective_sc_active_frac` 与 `by_version_span` / `by_staleness` 分桶（`arm_no_rsc`、`arm_gspo`、`arm2c_rsc_gspo`、`arm2d_rsc_cispo` 均全覆盖）。
- **多卡聚合与池化**：`summarize_run.py` 按 `global_step` 去重并除以 `dp_size` 消除多卡 `agg_loss` 4× 虚报；分桶指标保持跨 rank 原始 token/weight 和直接累加并用 Kish ESS $(\Sigma w)^2 / (n\Sigma w^2)$ 池化；缺失 `d_kl`/`head_mass` 输出 `None` 不再腰斩均值；补齐 13 个 TACA v3 指标与 `version_span_mean/max`。

---

## 5. 诚实边界与验证状态

- **已验证（GPU，Colab 单卡 preliminary）**：`1×L4` 探针/1.7B、`1×A100-40GB/80GB` Base `17.40%`、`S1` `19.20%`、`S*` `20.70%`（干净重评 `19.90%`）、旧 Arm A/B（干净重评 `25.10%/26.60%`）、Wave 1B `S0/S1/S2` 50 步 `sync`（`24.40%/25.30%/24.70%`，`S*-Valid` `S0 vs S* +2.30pp p=0.0066, n=827`）。
- **已验证（CPU 离线，非 GPU）**：Round 7 数学梯度验证（LOO SC 期望梯度 `2.79e-9 ~ 6.83e-9`、GSPO 裁剪轮梯度 `0.0`、原生 `gspo`/`cispo`/`vanilla` 退化误差 `0.0`、跨轮异质 staleness 100% 隔离、Wave 1B `47,940` 条轨迹 `taca_v3.py` 逐 bit 等价 `max_abs_diff=0.0`）；`ensure-verl-readonly` **9/9 ok**；6 臂 `--verl-dir ./verl --dry-run` 全过且非法组合 `rc=2`；单元测试与 Wave 1B 离线复算 `ALL_OK`（见 [HANDOFF.md](HANDOFF.md)）。
- **未验证（`[待实测]`）**：`4×RTX 4090` / `4×RTX 5090 (32GB)` 实机 probe 与多卡主矩阵、`async_rsc_gspo` / `async_rsc_cispo` / TACA v3 / `arm_gspo` / `arm_no_rsc` GPU 在线对照、训练臂 BFCL v4 / $\tau^2$-bench、`vllm:num_preemptions` 实机监控。
