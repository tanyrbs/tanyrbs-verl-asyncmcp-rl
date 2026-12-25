# 工程提速、调优经验与踩坑实录

> 更新日期：2026-12-24（Phase 3 Round 8：保留全部历史一至八节排雷记录，追加第九节 Modal 4B 实测诊断与 Carbon High 红队 `separate_async` 多卡排雷实录；更早原文见 [docs/archive/TUNING_AND_PITFALLS_full_20261221.md](docs/archive/TUNING_AND_PITFALLS_full_20261221.md)）。

## 一、环境与运行时底线
- **三隔离 venv 唯一来源**：新环境统一使用 `python scripts/bootstrap_repro_env.py --print-install-commands`，避免 `--no-deps` 遗漏 `torchdata`/`einops`/`pyzmq`/`openai`/`transformers`/`flash_attn` 等运行时依赖。
- **内置 `verl/` 集成记录**：`verl/` 改动按实验与算法演进自由扩展，不设固定文件数限制；`environment.lock` 仅记录当前基线参考哈希，按需同步。
- **GPU 架构兼容性**：**拒绝 V100-32GB（`sm_70`）**（无原生 `bf16` / `flash-attn 2`）；RTX 5090/5090D-32GB（`sm_120`）必须在实机先核验 `torch.cuda.is_bf16_supported()` 与 `torch 2.14.0+cu130 / vllm 0.35.0 / flash_attn 2.8.3` 2-step probe。

## 二、显存、吞吐与预算测算坑
- **长程容器锁定（`DEC-018`）**：`max_turns=20`（上限）+ 单轮 `512` + 共享容器 `16384`（含 `assistant + obs`）+ 总窗口 `24576`、`max_tool_response_length=1200` 字符、`loss_scale_factor=512`。eval 计数较训练 `ContinuousTokenBuilder` 偏严 `+1 tok/turn`。
- **禁止用 2-step probe 线性外推 80 步总时长**：4B A100-40GB 2-step probe 稳态 `103.6s/step`，但 80 步真实长跑均值 `169.7s/step`（+56%~64%）。4×4090 / 4×32GB 预算必须在实机 probe 基础上乘 `1.3–1.5×` 长尾系数。
- **4×4090 24GB 显存墙**：FSDP2 虽分片 actor，但 vLLM rollout（`TP=1`）每卡仍加载完整 4B bf16 权重（~7.6 GiB）+ KV cache；必须实机 2-step probe 锁 `offload_policy=false/true` 与 `util=0.50–0.60`，并持续监控 `vllm:num_preemptions`。
- **AWM Server 内存与 `/dev/shm`**：`batch=16 × n=8 = 128` 条/步（叠加异步预取可达 160–200 会话），按 `~810 MiB + 93 MiB × active_sessions` 估算需主机 RAM ≥128 GiB、`/dev/shm` ≥32 GiB；常驻服务务必带 `--session-ttl-sec 600` 并配合 `watch_run.py` 清理。

## 三、异步训练、评测与端口坑（Round 2 P0-1..P0-6）
- **P0-1 异步确定性**：`streaming_dataloader.py` 需持久化并从 TQ 恢复单调 `dispatch_seq`，`_materialize_batch` 须按 `selected_prompt_uids` 主序 + 组内序展开，不能依赖 dict 插入序。
- **P0-2/P0-3 指标低报与支持集伪均值**：加性 partial-sum 指标（`d_kl_rev_in`/`kl_loss`/`leak_barrier`）须按 `global_step` 步内求和再跨步平均（旧 4B 行均值低报 `16.84×/16.89×`）；`sc_train_head_mass` 须 response-mask 后求均值（旧伪均值 `0.14` 实为 `0.9999`）。
- **P0-5 OpenEnv 端口 TOCTOU**：`_PORT_LOCK` 只保护内存集合登记/释放，绝不能包 `Popen/start/_wait_for_ready`；`reset + ListToolsAction` 后须校验 `num_tools`/`obs.task`/工具名集合，失配重试最多 2 次后 fail-closed。
- **P0-6 严格零优势步跳过**：`adv.abs().sum()==0` 时仅跳过 `_update_actor`（补 `timing_raw.setdefault("update_actor", 0.0)`），**绝不能跳过 `on_step_end()`**（否则 vLLM 副本永久休眠死锁）。

## 四、轮级信用塑形踩坑（Round 3）
- **Pre-clip 守恒是假守恒**：Track A `r_task ∈ {-1, +1}` 下失败轨 `A_term` 可达 `-1.75`，`1.5×(-1.75)=-2.625` 会被 `a_clip=2.5` 截断；重分配必须基于 `headroom=clamp(raw_adv+a_clip, min=0)` 反向定标并只按实际转移计账。
- **事后共同子集是 Collider**：`n=827/891/944` 随协议率变化，不可作主判分母；主判必须用训练前由 `S*` 唯一划定的 **`S*-Valid (n=828)` / `S*-Proto (n=166)`** 并同时报全量 Headline。
- **效应量先量后判**：`Arm-P1-Fixed` 离线仅搬动 mixed 组 `2.6%–2.8%` 梯度质量，1.7B 十几步只能验机制不能测精度；`n=828`（`S0` `S*-Valid` 精确 `n=827`）单 seed `SE≈0.74pp`。

## 五、TACA v3 与 D-Minimal 落地踩坑（Round 4，CPU 离线验证）
- **M6 写成功锁**：`H(m)` 只接收 `valid_mutated`（`tool_call_ok` + HTTP 2xx + 有效 DB hash 变化），拒绝 `http_500_app` 等脏写；不使用墙钟 `db_hash_before` 作状态键。
- **M1/M2 因果约束**：`k(u)==0` 死胡同错写后的末文保留 `fail_postfault_prose`；胜轨写后非改库读剥离 $\Delta_{glob}$ 只留 $\Delta_{loc}$。
- **M3 箱式水填充与残差兜底**：禁用 `use_global_box` 越界回退；切片赋值 `adv[s:e]`；残差 `>5e-5` 时仅在同轮/解锁轮前 $r$ 个有效 token 做 `±1 ULP` 微调至 `<=1e-6`。
- **`s=0` 等价前提**：`base.yaml` 默认带 `c_hard=0.25, b_exec_enabled=true`，必须显式关闭全部旧开关才与 `S0` 逐 bit 等价。

## 六、Round 5 缺陷修复踩坑（2026-12-21）
1. **ESS 标量不可跨 microbatch 简单平均**：`actor_metrics.jsonl` 分桶必须输出原始充分统计量 `weight_sum`/`weight_sq_sum`/`resp_tokens`，`summarize_run.py` 跨 microbatch（及按 `global_step` 段去重后）用 Kish ESS $(\sum w)^2 / (n \sum w^2)$ 池化；旧行缺原始和时报 `ess=None` 而不是强行平均。
2. **TransferQueue 的 `NonTensorData` 容器会吞 `global_step`**：`assign_non_tensor_data` 包装标量后直接 `int(_raw_gs)` 抛 `TypeError`；必须先解包 `.data`（及 0-D Tensor/numpy 标量，拒 `bool`）并检查 `non_tensor_batch`。
3. **诊断代码禁止宽泛静默 `except: {}`**：`mount_support_guarded_kl` 捕获 `_version_span_bucket_metrics` 异常后至少 `logger.warning` 并写 `bucket_metrics_error` 供 `summarize_run.py` 聚合可见。
4. **非 TIS 模式不得假装 `cap=2.0`**：`sfc_kl` / `ppo_clip` 不走 token TIS，分桶 `ess`/`is_clip_frac`/`weight_sum`/`weight_sq_sum` 必须为 `None` 并标记 `tis_active=False`；`rsc_tis` 缺合法 threshold 直接 fail-closed。
5. **Fail-closed 校验必须覆盖全部入口**：只在 `runner_config` 拦截 legacy 冲突不够；`register.py` 与直接调用的 `compute_gvpo_taca_advantages` 必须同步拦截，防止单元测试或脚本绕过 compose 叠加惩罚。
6. **过滤一致性与指标分母**：`is_readonly_grp` 不可绕过 M6 读原始 `tr.ever_mutated_db`，须读 `grp_feats[*]["mutated"]`；TACA v3 的 `bar_A_good_tool` 不可混入全部 `tool_m`，须严格用 `good_tool_m`。
7. **YAML 隐藏继承是对比实验头号混杂源**：`arm1_dapo.yaml`（Round 5 修复）与 `arm_no_rsc.yaml`（Round 6 修复）均曾静默继承 `base.yaml` 的 `gvpo_taca + c_hard=0.25 + b_exec_enabled=true`；任何基线臂必须显式声明 `advantage_mode` 并归零旧惩罚，并在启动前检查 `manifest.json` 实际生效字段。

## 七、Round 6 缺陷修复踩坑（2026-12-21）
1. **胜轨错误轮不能只靠组内边缘统计识别**：TACA v3 胜轨若未检查 `cls in ("hard","exec")`，偶发并自愈的 `invalid_args`/`http_500_app`/`tool_not_found` 会因 `ke=ne` 被判 `pass_decisive_tool` 并放大至 `2.243×`（Wave 1B 共 110 轮）；已修为 `pass_recovered_err` + `hi_m=1.0`，归零 `0/0/0`。
2. **多卡 `agg_loss` 含 `* dp_size` 缩放**：`verl` 在 `ReduceOp.AVG` 下抵消该因子，但 `actor_metrics.jsonl` 若不记 `dp_size` 而直接按 `global_step` 求和，4 卡会将 `kl_loss`/`d_kl_rev_in`/`leak_barrier` 精确虚报 4×；分桶池化累加原始和则绝不能除 `dp_size`。
3. **Hydra `initialize_config_dir` 要求绝对路径**：相对 `--verl-dir ./verl` 必须先 `.resolve()`，否则启动立即报 `HydraException`。
4. **`score_centering=false`（`arm_no_rsc`）曾绕过 `actor_metrics.jsonl`**：Round 7 已通过在 `verl/workers/utils/losses.py` 接入统一 `emit_unified_actor_telemetry` 从架构层面根治（`arm_no_rsc`、`arm_gspo`、`arm2c_rsc_gspo`、`arm2d_rsc_cispo` 均统一输出 `dp_size`/`version_span`/`staleness` 分桶）。
5. **缺失指标与提前类型转换会静默洗白故障**：分桶缺失 `d_kl`/`head_mass` 若填 `0.0` 会腰斩聚合均值（须输出 `None` 且仅缺 `*_sum` 键回退旧行）；`gate5b_adv_est` 提前 `float()` 会让 `bool` 绕过 fail-closed；`compose_verl_config` 须在 `--dry-run` 阶段即调用 `_assert_arm_matches_rollout_correction`。

## 八、Round 7 正规注册与 Turn-GSPO/CISPO 数学踩坑（2026-12-23）
1. **GSPO + Score Centering 遗漏活跃掩码会导致反裁剪正反馈发散**：在触发上界裁剪的正优势轮（$A>0, s>1+\epsilon_{\text{high}}$）上，`pg_losses` 梯度归零，但未掩码的 $+A\hat{s}c_t^{(1)}$ 会把 $D_{\text{KL}}(q \| p_\theta^S)$ 推向发散；必须对 `sc_correction` 乘以精确活跃掩码 $\mathbb{I}[\text{pg\_losses2} \le \text{pg\_losses1}] \wedge \mathbb{I}[\log s \le 10.0]$，使被裁剪轮总梯度严格为 `0.0`。
2. **包含式轮级比率（`inclusive`）与 `loo` 留一比率的漂移差异**：`inclusive` 比率因含 $y_{i,t}$ 自身，单次前向乘单位 $c_t^{(1)}$ 会留下 $O(1/|T_{i,m}|)$ 自耦合协方差残差；改用 `turn_ratio_mode="loo"` 留一轮比率可无需第二次 logits forward 达成严格零期望漂移（`~1e-9`）。
3. **Turn 模式 vs Token 模式 `weight_fn` 严禁混用**：Turn-GSPO / Turn-CISPO 必须在 `score_centering_logits_processor` 用单位权重 `weight_fn=1` 产 $c_t^{(1)}$，再于 `policy_loss_fn` 乘轮级权重；若误用 token-level 权重会造成双重加权失真。
4. **D-13 冗余循环轮上界守卫**：TACA v3 胜轨 `pass_redundant_loop` 须与 `pass_recovered_err` 一并锁定 `hi_m=1.0`，否则高通过率组与低 $\phi$ 错误轮共存时水填充可把冗余循环误放大至 `>1.0`。
5. **Carbon High 独立红队审计踩坑闭环**：① `verl/trainer/utils/config.py` 的 `_validate_score_centering_config` 原先硬编码只放行 `loss_mode == "bypass_mode"`，导致全部 5 个 `@register_policy_loss("async_*")` 在 `main_ppo` 启动即崩（已放行全部 6 模式并在 `runner_config.py` 镜像校验使 `--dry-run` 同构）；② `emit_unified_actor_telemetry` 的 `d_kl_rev_in`/`d_kl_ps_q`/`leak_barrier` 必须按全局有效 token 局部和 `(masked_sum / global_tokens) * dp_size` 写入，防止 `M` 个 micro-batch 在 `summarize_run` 求和后虚报 $M\times$；③ `score_centering=false` 臂（`arm_no_rsc`/`arm_gspo`）不得用假 `1.0` 填充 `sc_support_aligned`/`q_mass_mean`，必须输出 `None` 且 `sc_sampler_head_mass` 须经 `response_mask` 掩码防 jagged 污染；④ 2-policy `bypass_mode=true` 下的 `arm_gspo` 若用 3-policy 的 `[3e-4, 4e-4]` 会因 TIM 漂移严重过裁剪并与 `arm2c_rsc_gspo` 产生 700× clip 混杂，已默认对齐 `[0.2, 0.28]`（上游 3-policy `[3e-4, 4e-4]` 保留为显式 CLI 覆盖）。

## 九、Round 8 Modal 4B 诊断与 `separate_async` 多卡红队排雷（2026-12-24）
1. **【P0 启动必崩】`separate_async` 禁配 `checkpoint_engine.backend=nccl`（缺 `cupy` 必炸）**：`verl/checkpoint_engine/nccl_checkpoint_engine.py` 在未装 `cupy` 时静默置 `cp=None`，执行 `prepare()` 时调用 `cp.zeros(...)` 直接抛出 `AttributeError`。Modal `verl` venv 未装 `cupy-cuda13x`，**零成本解法是改用 `checkpoint_engine.backend=vllm_nccl`**（走 `vllm==0.35.0` 内置纯 PyTorch + `pynccl`，零 `cupy` 依赖，原生支持 `lora.merge=true` 并满足拓扑校验）。
2. **【P0 遥测 2× 虚报】`parameter_sync_step > 1` 会让 `summarize_run.py` 翻倍**：`trainer_base.py` 在 `parameter_sync_step=2` 下于同一 `global_step` 内连续执行 `local_trigger_step=0, 1` 两次 `_update_actor`，每次内部各自归一为 `1.0×` 均值并写入相同 `global_step`；若 `summarize_run.py` 仅按 `global_step` 求和，会把 `d_kl_rev_in` / `d_kl_ps_q` / `kl_loss` / `leak_barrier` 精确虚报 `2.0×`。**解法**：`_update_actor` 透传 `local_trigger_step` 至 `actor_metrics.jsonl`，`summarize_run.py` 按 `(global_step, local_trigger_step)` 分组求和再除 `dp_size`（旧日志缺该字段回退 `0` 保持兼容）。
3. **【P0 静默拦截】本仓直传 `algorithm.adv_estimator=grpo` 不会生效**：`GATE5B_ENABLE_PLUGIN=1` 时 `trainer_base._compute_advantage` 固定优先走 `v1_advantage_hook`，而 hook 只看 `gate5b.advantage_mode`；且 `verl` 原生 `compute_grpo_outcome_advantage` 对 `r=+0.5` 全过组在 fp32 舍入残差 `~3e-8` 处除以 `1e-6` 会产生 `~0.03` 伪非零梯度。**解法**：在 `compute_group_centered_advantages` / `runner_config` / `register` 三层干净新增 `gate5b.advantage_mode="grpo_std"`（`var > 1e-12` 除总体标准差、`var <= 1e-12` 严格置 `0.0`），配合 `policy_loss.loss_mode=vanilla`、对称 `clip=[0.2, 0.2]` 与 `loss_agg_mode=seq-mean-token-mean` 组成标准 Vanilla GRPO 臂。
4. **【P1 算力账本误判】`separate_async` (`enable_switch=false`) 下 Rollout 仅占 1 卡**：双卡配置中 `trainer.n_gpus_per_node=1` + `rollout.n_gpus_per_node=1` 时只有 GPU 0 生成轨迹，且 `train_batch_size=16, ppo_mini_batch_size=8, parameter_sync_step=2` 每 `global_step` 含 `128` 轨 + `2` 次更新；按 40 步算需生成 `5,120` 轨（单臂 `~$11–12.6`），5 臂会直接烧穿 `$30`。正确对齐 Wave 1B（实为 `50 × batch=8 = 400` prompts / `3,200` 轨，非 `batch=16`）的步数是 **`26–28 global_steps`（= `416–448` prompts / `52–56` 次更新）**，同时把独占 Rollout 卡的 `standalone_gpu_memory_utilization` 提到 **`0.82`**、锁 `watermark_batches=1.5, max_outstanding_batches=3` 控制单进程 `awm_env_server.py` 并发洪峰（`<= 192` 会话）。
5. **【P1 镜像缓存与 Manifest/防呆偏差】**：① `modal_train.py` 新增 `BFCL v4` 评测须拆出 `base_image` 并在其上叠加独立 `bfcl_image`（严禁改 Layer 1/2 触发重编）；② `modal_train.py` 的 `trainer_mode` 原先默认 `"colocate_async"` 会覆盖 `modal_2x_a100_40g_sep.yaml` 中的 `separate_async`，已改默认 `""`（尊重硬件 overlay）；③ `runner_manifest.py` 原先硬编码从 `colocate_async.watermark_batches` 读取，在 `separate_async` 下会错记 `2` 而非 `1.5`，已改为按 `trainer_mode` 读取对应块并补记 `parameter_sync_step` 与 `checkpoint_backend`。
6. **【算法坑点】整轮涂黑并发工具调用会误伤首轮工具意愿与 BFCL `parallel`**：`>90%` 的协议错是 `too_many_tool_calls > 1`，前半段第 1 个 `<tool_call>` 本身往往正确；若对整轮 `[start_tok, end_tok)` 施加高额单边负优势，既会重演 Wave 1B `S1/S2` 掉 `S*-Valid` 的副作用，又可能破坏 `BFCL v4` 占 20% 权重的 4 个 `parallel` 子类。Round 8 在 `awm_agent_loop.py` 中二分定位首个 `</tool_call>` 结束 token 偏移 `proto_fault_start_tok`，M5 仅惩罚 `[proto_fault_start_tok, end_tok)` 的越界并发后缀（其他解析错自动回退整轮 `start_tok`），并将建议在线参数收敛至 `zv_fault_budget_ratio=0.08, zv_fault_c_zv=0.20`（校验上限放宽至 `0.20 / 0.50`）。
7. **【算法直觉纠正】高 staleness 下 `Seq-GSPO` 不会靠“被 clip 锁死”输给 `Turn-GSPO`**：均长 `405` tokens 下整序列几何平均要冲破 `[0.80, 1.28]` 需整轨联合概率偏移 $10^{39}\times$，因此 `Seq-GSPO` 的 `pg_clipfrac` 仍近 `0`；它输在旧版本异常轮被后续新轮稀释**漏裁**引发梯度尖峰 + 无 LOO SC 的 TIM/off-policy 漂移。同时高 staleness 下 `async_rsc_gspo` 的支持集逆 KL $D_{\text{KL}}(p_\theta^S \| q)$ 锚定滞后 2–4 步的行为策略 $q$，`beta` 须从 `0.01` 下调至 `0.003` 防止“橡皮筋回拽”压制 `S* 0/4` 破零。
8. **【P0/P1 Round 8 红队二次排雷闭环】**：
   - **`eval_bfcl_v4` 双 P0 必崩**：① `eval_base_bfcl.py` 参数名为 `--run-root`（传 `--out-dir` 会直接 `rc=2`）；② vLLM 单一 `--served-model-name ...-FC` 在 `bfcl generate --local-model-path` 下会 HTTP 404，必须传多别名 `(served_model_name, removesuffix("-FC"), str(resolved_model))`。
   - **Cosine LR 漏乘 `parameter_sync_step`（P1 反向反弹坑）**：`separate_async` 下每 `global_step` 调 `parameter_sync_step` 次 `lr_scheduler_step()`；原先 `train_verl.py --steps K` 硬写 `optim.total_training_steps=K` 会导致半程触底、后半程 LR 反向爬升回峰值。已改为在 `runner_config.compose_verl_config` 自动同步 `optim.total_training_steps = steps * parameter_sync_step`（`modal_2x_a100_40g_sep.yaml` 默认 `25 steps -> optim=50, warmup=10`）。
   - **单卡误配 Ray 挂死与 `separate_async` batch 预检**：`modal_train.py` 已在 `train_arm` 自动传 `--max-gpus`（实测容器卡数）秒级 fail-closed、`modal_2x_a100_40g_sep` 默认 `gpu="A100-40GB:2"`、支持逗号多 GPU 候选；`topology_contracts.py` 镜像校验 `train_batch_size == parameter_sync_step * ppo_mini_batch_size`。
   - **截断并发轮与 `zv_fault_c_zv=0` 边界**：`awm_agent_loop.py` 放宽为只要前 `max_parallel_calls` 个闭合 `<tool_call>` 块合法且其后仍有越界/512-token 截断后缀，即精确保护前 `max_parallel_calls` 个调用；四处校验同步拦截 `zv_fault_budget_ratio > 0 & zv_fault_c_zv == 0` 静默失效；`pool_combined` 绑定源池 SHA256、校验 `prompt_id` 唯一性并做固定种子 `Random(2026)` 确定性洗牌防 boundary 扎堆。
9. **【Round 8 全面终审防呆闭环（`Conditional GO → Unconditional GO`）】**：
   - **消除 YAML/CLI 静默混杂**：`arm2c_rsc_gspo.yaml` 默认直接对齐 `beta=0.003, zv_fault_budget_ratio=0.08, zv_fault_c_zv=0.20`（与 `arm2c_opt_only.yaml` 同 `beta`），并新增独立开箱即用的 `configs/arms/arm_dapo.yaml`（保留 `arm_no_rsc.yaml` 兼容），全部主表臂零 `--extra-override` 开跑。
   - **消除 55 分钟超时断头杀与中期存档被删**：`modal_train.py` 将多卡默认 `timeout_sec` 提到 `9000s`（单卡 `7200s`）、`steps=25` 自动设 `save_freq=13`（精确保留 `step 13` 与 `step 25`，避免 `save_freq=12` 触发 `max_actor_ckpt_to_keep=2` 删掉半程存档）；`eval_bfcl` 默认用 `A10G` + `--max-num-seqs 32` 省近一半费用；`runner_config.py` 对任意模式均无条件按 `trainer.total_training_steps * sync_mult` 同步 `optim.total_training_steps`（除非显式 override）。
   - **唯一 `$30` 预算防超支机制**：① 跑臂顺序锁为 `1. Ours-Full → 2. Native Seq-GSPO → 3. Ours-Opt-Only → 4. Vanilla DAPO`（前 3 臂即锁死全部核心因果归因链）；② Arm 1 在 `global_step=3` 执行秒表熔断（`step_sec <= 170s` 冲 25 步，`> 185s` 止损全表统改 20 步）；③ 异步 `stale_mean ~ 2–4` 下 Arm 1 合理放行门槛为 `Avg@4 >= 22.8%, proto_err <= 12.0%, S* 4/4 >= 34/38, out_tok <= 460`。
10. **【P0 双卡实机排雷】`separate_async` + `vllm_nccl` 跨卡建群因 `NCCL_CUMEM_ENABLE` 双侧失配必崩（2026-12-24 实机验证）**：
   - **现象**：Modal `2×A100-SXM4-40GB`（driver `620.70.10`）上 Actor（GPU 0）与独立 vLLM Rollout（GPU 1，余 `5.27 GiB` 显存）均初始化成功后，在 `on_init_end()` 首次调用 `standalone_checkpoint_manager.update_weights(0)` 走 `vllm_nccl` → `ncclCommInitRank` 时崩溃（耗时 5m42s）：Rollout 侧报 `RuntimeError: NCCL error: unhandled cuda error ... Cuda failure 'invalid argument'`，Actor 侧报 `ncclProxyClientGetFd call to tpRank 1 handle ... failed : 6`。
   - **根因**：`verl/verl/plugin/platform/platform_cuda.py:rollout_env_vars()` 仅对 vLLM Rollout 进程注入 `NCCL_CUMEM_ENABLE=os.environ.get("NCCL_CUMEM_ENABLE", "0")`（默认 `0`），而 FSDP2 Actor Worker 未走该函数、`NCCL_CUMEM_ENABLE` 保持未设置（NCCL 2.27+ 默认为 `1`）；建群时 Actor 侧按 cuMem VMM 走 `ncclProxyClientGetFd` 传递 FD 句柄，Rollout 侧关闭 cuMem 无法导入而触发 CUDA `invalid argument`。
   - **解法**：在 `configs/hardware/modal_2x_a100_40g_sep.yaml` 的 `ray_kwargs.ray_init.runtime_env.env_vars` 与 `scripts/modal_train.py` 的 `train_arm` 环境变量中全局显式对齐 `NCCL_CUMEM_ENABLE=0` 与 `NCCL_CUMEM_HOST_ENABLE=0`，确保 Ray Driver、Actor 与 vLLM Rollout 三侧完全同构（commit `627a608`）。
   - **附记（`prepare` 踩坑）**：`scripts/modal_train.py` 中 `pool_combined` 内联 `python -c` 字符串不得在复合语句 `for ...:` 前用 `;` 拼接（Python 语法禁止，须以 `\n` 分行，commit `ea23bc8`）。
11. **【核弹级 P0 评测排雷】`verl.model_merger` 会把 LoRA 剥离到子目录而非合并进底座权重（2026-12-24 实机抓获）**：
   - **现象**：Arm 1（`sep_4b_25s_arm2c_full`）训练期 `adv/protocol_turn_count` 从 `16.5` 骤降至 `0–1`，但首次 `AWM-Unseen-250` 评测却仍报 `Avg@4=21.0%`、`protocol_error_rate=16.9%`（几乎与 `S*` 底座 `19.9% / 16.6%` 相同）。
   - **根因**：`verl/verl/model_merger/base_model_merger.py:save_lora_adapter()` 对含 `lora_` 键的 FSDP/FSDP2 checkpoint 执行 `state_dict.pop(name)`，把完整训练出的 LoRA（`r=32, lora_alpha=32`）剥离并单独写入 `target_dir/lora_adapter/adapter_model.safetensors`，而 `target_dir/` 主目录保存的仅是**未合并的原始冻结底座 `S*`**！旧版 `scripts/modal_train.py:_prepare_eval_model_dir()` 跑完 `verl.model_merger` 后直接把 `target_dir/` 传给 vLLM，导致 vLLM 实际评测的始终是未合并 LoRA 的 `S*` 底座（**同时揭示了 Round 7 4B Modal 评测三臂为何 `proto_err` 全部锁定在 `16.4%–16.6%` 与 `out_tok ~404` 纹丝不动！**）。
   - **解法（fail-closed 永久封死）**：重写 `scripts/modal_train.py:_prepare_eval_model_dir()` 与 `_merge_peft_and_verify()`：① `verl.model_merger` 先输出至临时目录 `._verl_raw`，若检测到 `._verl_raw/lora_adapter/adapter_config.json`，强制执行 `PeftModel.from_pretrained(...).merge_and_unload()` 将 LoRA 真正并入底座权重；② 合并前后对首个 target module（如 `q_proj.weight`）逐元素比对，**强断言 `max_abs_diff > 1e-6`**（否则直接 fail-closed 报错拒绝启动 vLLM）；③ 原子落盘并写入 `.lora_merged_verified.json` 校验哨兵，同时清除临时目录与残留 `lora_adapter/`，且 `eval_awm_unseen` 与 `eval_bfcl_v4` 双评测共用该强校验路径。修复后 Arm 1 实测立即由假 `21.0% / proto_err=16.9%` 跃升至真实 **`27.30% (+7.40pp) / proto_err=3.00%`**。
12. **【Colab 评测排雷】`bfcl-eval` 缺 `soundfile` + Drive FUSE 路径与线程数调优（2026-12-25 实机验证）**：
   - **现象 1**：`bfcl-eval==2026.3.23` 启动即因 `qwen_agent/utils/utils.py` 导入 `soundfile` 缺失报 `ModuleNotFoundError`；同时在 `L4` 上 `--num-threads 8` 跑完整 20 类耗时过长（120 分钟跑至 `77% = 3,857/5,017` 题，幸而 `bfcl generate` 支持断点续跑）。**解法**：在 `bfcl` venv 与 `scripts/modal_train.py:bfcl_image` 补充安装 `soundfile`，并将 `L4` 评测线程提至 `--num-threads 24`。
   - **现象 2**：Colab 切换运行时或账号后 Google Drive 目录结构可能未同步全套资产，且直接从 Drive FUSE 读 7.6 GB 模型 / SQLite 数据容易触发 `HFValidationError` 或 IO 抖动。**解法**：Colab 评测全部源资产（`S*` 底座、`awm_data`、`p3r2_wave1a_eval_sstar_clean_s2026`、各臂 `model_world_size_1_rank_0.pt`）统一通过 `modal volume get` 直拉至本地 NVMe `/content/`，调用 `from_pretrained(..., local_files_only=True)`，仅将结果与轻量 `lora_adapter` 落盘备份至 Drive。
