# VERL / RL 算法设计与工程实现 v1

> **历史快照（冻结）**：本文件保留 v1 原始结论，不再作为当前设计 / 实验矩阵依据；当前口径见 [DESIGN_v2.md](DESIGN_v2.md)。
> 版本：**v1**（2026-12-15）  
> 当前主题：**verl@9cd40aa v1 主线 + RSC/Arm 2b RL 算法与工程实现（清理门禁/Stage/测试/旧文档后的第一版）**  
> 迭代规则：每次主题性改动新建 `DESIGN_v2.md` / `v3...`，保留旧版本文件；本文件不改写旧版本结论。  
> 范围：只保留核心思想、verl 主线与工程实现；所有 gate、Stage A/B、测试文件、旧合同/总表/审计文档已移除。

---

## 1. 目标与核心思想

- 模型：`Qwen3-4B-Instruct-2507`，All-Linear LoRA `r=32 / alpha=32 / merge=true`。
- 框架：`verl@9cd40aac10c2412ddb31fcc1728a14d0501e83a4`（v1 + Ray + TransferQueue）+ `OpenEnv@be4c71432b20570e2748c1c940ab942850a5ee60`（AWM-1K）。
- 预算：`4×RTX 4090`，`≤140 GPU-h`；主评测 `AWM-Unseen Avg@4` 与 `BFCL v4 Path B` 离线 20 类。
- 硬约束只有：冻结数据边界与零重叠、LoRA merge 导出、统一评测协议与公平对比、诚实证据（`path + SHA256`）、确定性双轨奖励/边界、无 infra 假分。

### Arm 定义
- **Arm 0**：轻度 SFT 起点（RFT/STaR 风格：base rollout 训练子集 → 官方 verifier `r_task>0` 且 verified 元数据齐全 → 去重/拒绝幻觉工具 → Hermes/Qwen3 SFT JSONL）；**Arm 0-RL**：从 Base W0 起步的 Zero-SFT 消融。
- **Arm 1**：DAPO Clip-Higher `[0.2, 0.28]` + token IS 语义；完全走 verl 原生 `policy_loss.loss_mode=bypass_mode` + `rollout_correction.loss_type=ppo_clip` + `score_centering=true`；插件只校验 native 配置并注入零额外 KL。
- **Arm 2a**：SFC+KL；verl 原生 `reinforce` + `score_centering`，`rollout_is=null`；KL hook 注入常数 `beta_0=0.08` 的 `D_KL(q||p^S) + (-log p_theta(S))`。
- **Arm 2b（旗舰）**：RSC+TIS；verl 原生 `reinforce` + `rollout_is=token` + `rollout_is_threshold=2.0` + `rollout_is_batch_normalize=false` + `score_centering=true`；KL hook 注入 support-aligned reverse KL `D_KL(p^S||q) + 0.5*(-log p_theta(S))`，`beta=0.01`，`fp32 logsumexp`。

---

## 2. verl 框架修改（`patches/verl_9cd40aa_gate5b.patch`，5 文件）

### 2.1 `verl/experimental/agent_loop/agent_loop.py`
- 放行多轮 `topk_log_probs`（去掉 `num_turns > 2` 限制）。
- 用 `pad_rollout_topk_with_support(...)` 将 sampler top-k head 铺到 prompt+response 行：assistant 行保留真实 id/logprob/support_complete；observation/prompt/padding 行填 `dummy_rollout_topk`（ids 0..k-1，`-log(k)`，complete=True），不进 loss。

### 2.2 `verl/trainer/ppo/score_centering.py`
- `GATE5B_ENABLE_PLUGIN=1` 时导入 `gate5b.register`。
- 新增 `pad_rollout_topk_with_support`。
- `score_centering_logits_processor` 在 fp32 下调用共享 `gate5b.rsc_tis.support_kl_in(train_head_log_probs, topk_log_probs.squeeze(0))`（不内联重复 KL，无 log-ratio clamp），输出 `sc_d_kl_rev_in`、`sc_d_kl_fwd_in`。
- `score_centering_ppo_loss` 在 `ppo_loss` 前快照 `model_output`（防止 `sc_log_support_mass` 被 pop），`ppo_loss` 后调用 `gate5b.rsc_tis.mount_support_guarded_kl(config, model_output, data, loss, metrics)` 注入 KL 项/零 KL。
- 不再通过环境变量传 RSC 超参。

### 2.3 `verl/workers/config/rollout_correction.py`
- 给 structured `RolloutCorrectionConfig` 增加 typed optional 字段：
  - `gate5b_loss_mode: Optional[str] = None`（`rsc_tis | sfc_kl | ppo_clip`）
  - `rsc_beta: float = 0.01`
  - `rsc_lambda_leak: float = 0.5`
  - `sfc_beta_0: float = 0.08`
- `__post_init__` 校验 mode 合法、数值有限非负。
- 这样 actor worker 经 `omega_conf_to_dataclass(ActorConfig)` 后仍能保留并读取 typed 字段；不再向 `policy_loss` 塞未声明 `gate5b` key（会被 structured config 拒绝/丢弃）。

### 2.4 `verl/trainer/ppo/v1/agent_loop_tq.py`
- agent loop 结束后检查 `reward_extra_info`：`infra_5xx` 或缺失 `r_task` 时抛错，轨迹进入 `failure_keys`，绝不落入 finished partition 的 `r_task=0/None`。
- `final_output.reward_score / reward_extra_info` 同步到前序 outputs。

### 2.5 `verl/trainer/ppo/v1/trainer_base.py`
- `GATE5B_ENABLE_PLUGIN=1` 时导入 `gate5b.register`。
- `_compute_advantage` 调用 `gate5b.register.v1_advantage_hook(...)`，返回结果写回 `data.batch["advantages"/"returns"]`；无 hook 时走 verl 原生 `compute_advantage_for_multi_trajectories`。
- 已删除旧补丁里的静态采样断言和 batch-tag effective_lag 注入。

### 2.6 已删除的门禁/玩具机制
- 删除 `configs/gate5b_{colab,autodl,async_prod,colocate_async}.yaml`、`configs/hardware/{colab_1xl4,separate_async_example}.yaml`、`configs/c1_prompts.jsonl`、`configs/arm0_sft.yaml`。
- 删除 `scripts/{eval_arm0_gates,verl_gate5b_1step,verl_movement_gate_3step,gate5b_autodl_run,merge_movement_probe,bf16_merge_ulp_probe,audit_gate7_reproducible,colab_bootstrap_verl.sh,drive_upload_bundle,toy_verify_core,verify_openenv_e2e_1task,clean_awm_stage12.py}`。
- 删除 `tests/` 全部测试文件、`pytest.ini`。
- 删除所有旧 docs/审计/experiments/archive/plan/reference/tasks 文档与 baseline 证据；`environment.lock` 移到仓库根。
- 删除 `runner.apply_arm_preset`、`gate5b_runtime_env`、`GATE5B_*` 超参 env 链、`gate5b.arm_presets`、伪动态 `effective_lag`、`dapo_tis` 平行分支、巨型静态 YAML `validate_gate5b_locked_config` 断言、`policy_loss.gate5b` 镜像。

### 2.7 未验证风险
- 5 文件 patch 只做了结构检查；未在真实 `verl@9cd40aa` checkout 上运行 `git apply --check`（新增 `rollout_correction.py` preimage hash 来自 pinned commit raw blob，需要在真实环境确认）。
- `actor.policy_loss.rollout_correction` typed 字段在 verl structured `ActorConfig`/`PolicyLossConfig` 转换中的保留需真实 verl 环境确认（设计上已对齐 `RolloutCorrectionConfig` 声明）。
- 真实 GPU 前向的 `agg_loss`/`global_batch_info`/`loss_scale_factor=512` 生效需在带 verl 的 1-step 运行中确认；当前 `mount_support_guarded_kl` 对缺失或错误配置 fail-closed。

---

## 3. RL 算法设计

### 3.1 Support-aligned RSC 数学
对每个有效 assistant token \(t\)：
\[
S_t=\{j: q_t(j)>0 \text{ 且 head 有限}\},\quad
p_\theta^S(j)=\frac{p_\theta(j)}{p_\theta(S_t)},\quad
\log p_\theta^S(j)=\log p_\theta(j)-\log p_\theta(S_t)
\]
- **Weight-then-Center**（权重与中心化系数 stop-gradient，先乘权重再中心化）：
\[
u_t(y)=\operatorname{sg}\big[\min(p_\theta^S(y)/q_t(y), c)\big],\quad c=2.0\ (\text{from }rollout\_is\_threshold)
\]
\[
C_t=\sum_{j\in S_t}\Big[q_t(j)w_t(j)-\big(\sum_k q_t(k)w_t(k)\big)p_\theta^S(j)\Big]\log p_\theta^S(j)
\]
其中 \(w_t(j)=\operatorname{sg}[\min(p_\theta^S(j)/q_t(j), c)]\)，仅末尾 \(\log p_\theta^S(j)\) 反传；数值夹紧只用于 TIS 权重，KL 的 log-ratio 不做 clamp。
- **Arm 2b**：\(L_t=-\hat A_t u_t(y)\log p_\theta^S(y)+\hat A_t C_t+\beta[D_{\mathrm{KL}}(p_\theta^S\|q_t)+\lambda_{\text{leak}}(-\log p_\theta(S_t))]\)，`beta=0.01`，`lambda_leak=0.5`。
- **Arm 2a**：\(\beta_0[D_{\mathrm{KL}}(q\|p^S)+(-\log p_\theta(S))]\)，`beta_0=0.08` 常数。
- **Arm 1**：新 PG 由 verl 原生 `bypass_mode + ppo_clip` 完成，hook 原样返回 `pg_loss` 且 `kl_loss=0`；不额外乘 TIS/不做第二个 shift。
- **归一化**：`loss_agg_mode=seq-mean-token-sum-norm`，PG 与 KL 共用 `loss_scale_factor=512` 与同一 `global_batch_info`；`mount_support_guarded_kl` 校验 `global_batch_info.loss_scale_factor == actor.loss_scale_factor == 512`。
- **fail-closed guard**：有效 token 的 `sc_support_aligned>=1-1e-6`、`sc_support_unknown<=1e-6`、`sc_sampler_head_mass` 在 `1±1e-3`；缺失精确 `sc_d_kl_*`/`sc_log_support_mass` 报错；缺 typed 配置/臂不匹配报错，不静默默认 rsc_tis。
- **standalone 参考实现**：`compute_rsc_tis_loss` 复用 `support_kl_in`，`seq-mean-token-sum-norm` 除以 `n_valid_sequences * l_norm`，并检查 `support_complete`、q mass、sampled-in-support；输出 `ratio_p95`/`tis_ess` 等指标。
- **与论文差异**：本实现是 support-aligned 变体（完整 top-k support，`top_k=63` + 64 槽 rank-64 `-inf` + `processed_logprobs`），不等同于论文 full-vocab + trainer-tail proxy 公式；不混用 tail proxy。

### 3.2 优势、奖励与边界
- 默认优势：简单终局组中心化优势（`A_i = R_i - mean_group(R)` 广播到 `response_mask=1` token；观测 token 0；零方差组丢弃；infra 轨迹剔除）。
- 可选 GVPO-TACA：`advantage_mode=gvpo_taca` 启用 hard/exec 轮与受限工具 token 投影（`b_exec_enabled=false` provisional hold；boundary 任意改库即 hard；坏轮不抬正）。
- 确定性双轨奖励：Track A 官方 verifier `+1/-1`；Track B 合规拒答 `+0.5` 否则 `-1.0`；infra/verifier 错误走 `infra_5xx`/`failure_keys`。
- Boundary：自然任务 prompt（无模板泄露）；`tool_missing` 基于真实任务+schema 选择必需工具（优先官方 env required metadata），client 采用服务端权威过滤。
- `filter_groups.metric=r_task`，`norm_adv_by_std_in_grpo=false`，`gamma=1.0`。

---

## 4. 工程实现

### 4.1 配置与启动
- 分层配置：`configs/base.yaml` + `configs/hardware/autodl_4x4090.yaml` + `configs/arms/{arm0_sft,arm0_rl,arm1_dapo,arm2a_sfc,arm2b_rsc}.yaml` + `configs/eval/{awm_unseen,bfcl_v4}.yaml`。
- `gate5b.runner.compose_verl_config`：Hydra 读 verl `ppo_trainer.yaml`（保留 interpolation）→ 合并 base/hardware/arm/overrides → seed=2026 路径 → `_mirror_rollout_correction` 把 root gate5b 的 `loss_mode/beta/lambda_leak/sfc_beta_0` 投影到 `actor.policy_loss.rollout_correction` 的 typed 字段（`gate5b_loss_mode/rsc_beta/rsc_lambda_leak/sfc_beta_0`），并把该 rc 镜像到 `algorithm.rollout_correction`；TIS cap 单源 `rollout_is_threshold`（若 root `gate5b.tis_cap` 出现则强制一致）→ resolve 一次 → topology preflight（`autodl_4x4090` 默认 `colocate_async`；`separate_async` 需独立 rollout 池且 checkpoint backend 非 `naive/vllm_ipc`）→ JSONL/parquet 数据路径 fail-closed → 写 resolved YAML 与 Ray runtime_env（只有 `GATE5B_ENABLE_PLUGIN`/路径/evidence dir，无超参 env）。
- 主训练入口 `scripts/train_verl.py`：`--hardware/--arm/--steps/--train-files/--val-files/--override k=v`，写 `runs/<run_id>/config` + `manifest.json`（resolved config、git SHA、data SHA256、关键参数、日志路径），`--dry-run` 只组合配置与 manifest。
- `scripts/validate_verl_patch.py` 支持 5-file patch 结构/preimage 校验；锁文件在根 `environment.lock`。

### 4.2 Agent loop / prompt / TITO
- `src/gate5b/awm_prompt.py`：共享 tool schema 规范化/两级压缩（eval 对齐 profile → 超 cap aggressive）、Hermes/Qwen3 message 规范化、tool call 解析、prompt 预算、任务必需工具选择。
- 预算统一：`data.max_prompt_length=8192`（derived cap 7936）、`max_response_length=2048`、8 assistant turns，训练与 `configs/eval/awm_unseen.yaml` 对齐。
- `src/gate5b/awm_agent_loop.py`：严格 TITO/CT（assistant merge → append assistant message → snapshot previous_messages → 执行工具并追加 `role="tool"` 观测 → `ct_merge_context_msg` 只增量编码工具消息）；统一 assistant `content` 清理 + 结构化 `tool_calls`；CT merge/assistant merge 后同步裁剪/对齐 `removed_prefix_token_count`/插入边界与 mask/logprobs/top-k/support rows；删除裸 `_encode_text(tm["content"])` 观测 fallback（fail-closed）；无 CT helper fail-closed；`_summarize_topk_check` 长度不一致不报 aligned=1.0。

### 4.3 奖励 / 边界 / Arm0 SFT
- `src/gate5b/reward.py`：双轨奖励与 infra 分类（502/503/504、超时、服务崩溃、显式 `infra_5xx` → failure_keys；应用层 HTTP 500 留训练；不按正文子串误判）。
- `src/gate5b/boundary_gen.py` + `scripts/awm_env_server.py`：自然 prompt（state_deficient 真实题面替换 ID、param_missing 剥离必填值）、真实 schema/环境 required metadata 选择 tool_missing 工具、`/dev/shm` SQLite 会话绑定/清理、server 权威过滤与 `/verify_and_close`。
- `src/gate5b/arm0_sft.py` + `scripts/{build_arm0_sft_dataset,train_arm0_sft,export_arm0_messages}.py`：只接收 `verified is True` + `r_task>0`、verifier 元数据齐全、非 infra、无幻觉/未声明工具调用、真实 AWM tools schema 的轨迹；去重、拒绝 unseen 重叠/quarantine；输出 Hermes/Qwen3 SFT JSONL；PEFT LoRA SFT 训练入口 + merge 导出记录 `lora_alpha=32`。

### 4.4 评测与统计
- `scripts/eval_base_awm_unseen.py`：共享 gate5b prompt/schema/tool 解析；task-weighted `Avg@4 = sum(r_task)/sum(rows)`；80-env cluster ratio bootstrap；`gate5b.stats.paired_cluster_ratio_bootstrap`；修复最后一轮不执行工具的边缘逻辑；预算与训练对齐（8 turns / 2048 response tokens / 512 per turn）。
- `scripts/eval_base_bfcl.py`：20 类离线 Path B，输出每类 raw accuracy，明确不冒充官方 weighted Overall（Agentic 40% + Multi-Turn 30% + Live 10% + Non-Live 10% + Hallucination 10%；不含 Web Search/format sensitivity）。
- `scripts/audit_tool_schema_lengths.py`：真实 tokenizer (`--tokenizer-path`) + AWM data (`--awm-data-dir`) 长度审计，输出到 `runs/tool_schema_audit`，移除旧 3840 cap / Stage A 专用 policy。

### 4.5 当前验证状态
- 已运行临时 CPU smoke 校验（未保留测试文件）：
  - 所有核心模块可导入；
  - 四个 arm 的配置组合输出正确 typed `gate5b_loss_mode`/`rsc_beta`/`rsc_lambda_leak`/`sfc_beta_0`、无 `policy_loss.gate5b`、`algorithm.rollout_correction` 镜像、`loss_scale_factor=512`、8 turns/2048 budget、seed=2026、runtime_env 无超参 env；
  - patch 结构 5 targets 校验通过；
  - `support_kl_in` / standalone `compute_rsc_tis_loss`（含 support_complete/q-mass/sampled-in-support fail-closed、n_valid_sequences 归一化、ratio_p95/tis_ess）通过；
  - `mount_support_guarded_kl`：Arm2b 加 reverse KL+leak barrier、Arm2a 加 forward KL 常数 beta、Arm1 原样返回 pg_loss + zero KL，缺 support guard fail-closed；
  - prompt/schema/budget、paired cluster ratio bootstrap、boundary 生成、eval/train 脚本导入、所有 YAML 加载通过。
- 尚未执行真实 GPU / 真实 verl@9cd40aa 环境测试（无本地 verl checkout/GPU）；测试文件已按要求删除。
- 待用户/anti 确认项见 `DECISIONS.md`。

---

## 5. 版本变更记录

| 版本 | 主题 | 变更摘要 | 状态 |
| :--- | :--- | :--- | :--- |
| **v1** | verl 主线 + RSC RL 算法与工程实现（清理门禁/Stage/测试/旧文档后第一版） | 5 文件 verl 最小补丁（RolloutCorrectionConfig typed 字段 + 共享 support_kl_in + multi-turn topk + 5xx failure routing + advantage hook）；分层配置与 typed 投影；rsc_tis 配置化/fail-closed/无 clamp/standalone 对齐；agent loop TITO/CT 边界对齐与 top-k 同步；自然 boundary + Arm0 RFT 管线；AWM ratio bootstrap / BFCL raw accuracy；新增 `scripts/train_verl.py`；删除所有 gate/Stage/测试/过期文档/旧合同 | 工作树完成；临时 CPU smoke 通过；真实 verl/GPU 未验证 |
| v2+ | 下一次主题迭代 | 新建 `DESIGN_v2.md`，沿用本文三节结构 | 待续 |
