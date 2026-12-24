# 工程提速、调优经验与排雷实录

> 更新日期：2026-12-24（按主题只保留当前仍需遵守的硬约束与已验证排雷；历史归档见 [docs/archive/TUNING_AND_PITFALLS_full_20261221.md](docs/archive/TUNING_AND_PITFALLS_full_20261221.md)）。

## 一、环境、镜像与显存硬边界
1. **三隔离 venv 唯一来源**：新环境统一用 `python scripts/bootstrap_repro_env.py --print-install-commands`，避免 `--no-deps` 漏装运行时依赖；相对 `--verl-dir ./verl` 须 `.resolve()` 防 Hydra 报错。
2. **Modal 镜像缓存保护**：`scripts/modal_train.py` 的 `BFCL v4` 评测通过 `bfcl_image` 叠在缓存 `base_image` 之上，严禁改动 Layer 1/2 触发 `torch + vllm + flash_attn` 全量重编；本机调用 `modal` CLI 前须清空 `HTTP_PROXY`/`HTTPS_PROXY`/`http_proxy`/`https_proxy`。
3. **GPU 与内存底线**：拒绝 V100（`sm_70` 无原生 bf16/FA2）；长跑总时长禁止用 2-step probe 线性外推（实测长尾系数 `1.3–1.6×`）；单进程 `awm_env_server.py` 并发会话按 `~810 MiB + 93 MiB × active_sessions` 控内存并带 `--session-ttl-sec 600`。

## 二、`separate_async` 多卡与异步运行时排雷
1. **【P0 启动必崩】禁配 `checkpoint_engine.backend=nccl`**：`verl` 的 `nccl` backend 在未装 `cupy` 时于 `prepare()` 报 `AttributeError: 'NoneType' object has no attribute 'zeros'`。Modal 镜像无 `cupy`，须使用 **`checkpoint_engine.backend=vllm_nccl`**（纯 PyTorch + `pynccl`，原生支持 `lora.merge=true`）。
2. **【P0 算力账本】`separate_async` (`enable_switch=false`) 下 Rollout 仅占 GPU 0 单卡**：`train_batch_size=16, ppo_mini_batch_size=8, parameter_sync_step=2` 每 `global_step` 含 `128` 轨 + `2` 次更新；对标 Wave 1B（实为 `50 × batch=8 = 400` prompts）应跑 **`26–28 global_steps`**（`416–448` prompts / `52–56` 次更新），而非 40 步。独占 Rollout 卡配 `standalone_gpu_memory_utilization=0.82`，并锁 `watermark_batches=1.5, max_outstanding_batches=3` 将并发会话控制在 `<=192`。
3. **【P0 静默拦截】`v1_advantage_hook` 拦截 `adv_estimator=grpo`**：`GATE5B_ENABLE_PLUGIN=1` 时所有优势统一走 `v1_advantage_hook` 读 `gate5b.advantage_mode`；且 `verl` 原生 GRPO 在 `r=+0.5` 全过组会因 fp32 舍入残差除以 `1e-6` 产生伪梯度。标准 Vanilla GRPO 须用 `gate5b.advantage_mode=grpo_std`（零方差严格 `0.0`）+ `policy_loss=vanilla` + 对称 `clip=[0.2, 0.2]` + `loss_agg_mode=seq-mean-token-mean`。
4. **异步确定性与防死锁**：`streaming_dataloader.py` 维护单调 `dispatch_seq`；OpenEnv `_PORT_LOCK` 仅锁端口集合不包 `Popen`；严格零优势步（P0-6）只跳 `_update_actor`，绝不跳过 `on_step_end()`。

## 三、全臂遥测与多卡汇总排雷
1. **【P0 `parameter_sync_step>1` 2× 虚报】必须按 `(global_step, local_trigger_step)` 分组求和**：同一 `global_step` 内多次 `_update_actor` 各自归一为 `1.0×` 均值，若仅按 `global_step` 求和会精确虚报 `K×`；`trainer_base.py` 已透传 `local_trigger_step` 至 `actor_metrics.jsonl`，`summarize_run.py` 按 `(global_step, local_trigger_step)` 求和后再除 `dp_size`。
2. **多 micro-batch 与分桶池化口径**：`d_kl_rev_in`/`d_kl_ps_q`/`leak_barrier` 按全局有效 token 局部和 `(masked_sum / global_tokens) * dp_size` 写入；分桶 ESS 必须用原始 `weight_sum`/`weight_sq_sum` 做 Kish ESS 池化（不可平均标量，不可除 `dp_size`）；`score_centering=false` 臂缺失支持集指标必须写 `None` 不可填 `0.0`/`1.0`；`NonTensorData` 标量先解包 `.data`；`sc_sampler_head_mass` 须经 `response_mask` 掩码。
3. **YAML 继承与 Manifest 核验**：所有基线臂必须显式声明 `advantage_mode` 并归零旧开关；`runner_manifest.py` 按 `trainer_mode` 读取对应 `watermark_batches`、`parameter_sync_step` 与 `checkpoint_backend`，启动前先过 `--dry-run`。

## 四、策略优化与信用分配调参排雷
1. **GSPO + SC 必须带活跃裁剪掩码与 LOO 比率**：未掩码的 $+A\hat{s}c_t^{(1)}$ 会在上界裁剪轮引发反裁剪正反馈发散，须乘精确活跃掩码使被裁剪轮梯度严格为 `0.0`；`turn_ratio_mode=loo` 配合单位权重 $c_t^{(1)}$ 可单次前向达成 `~1e-9` 零期望漂移；Turn 模式严禁混用 token-level `weight_fn`。
2. **高 staleness 下 `Seq-GSPO` 输点与 `beta` 校准**：均长 `405` tokens 下整序列比率极难触及 `[0.80, 1.28]` 裁剪线，`Seq-GSPO` 输在旧版本异常轮被稀释漏裁（梯度尖峰）+ 无 LOO SC 漂移；`async_rsc_gspo` 的支持集逆 KL 锚定滞后行为策略 $q$，高 staleness 下 `beta` 须由 `0.01` 降至 `0.003` 防止橡皮筋回拽压制 `S* 0/4` 破零。2-policy `arm_gspo` 须对齐 `[0.2, 0.28]`（防 `3e-4` 产生 700× clip 混杂）。
3. **TACA v3 守恒与手术刀级 M5**：`H(m)` 仅收 M6 有效 2xx 写；胜轨错误轮（D-01）与冗余循环（D-13）锁定 `hi_m=1.0`；重分配须基于 post-clip headroom 做 fp64 水填充 + `±1 ULP` 涂色。对 `too_many_tool_calls > 1`，**严禁大力度整轮涂黑**（伤 `S*-Valid` 与 `BFCL parallel`），使用 `proto_fault_start_tok` 仅罚首个 `</tool_call>` 之后越界后缀，在线参数建议 `zv_fault_budget_ratio=0.08, zv_fault_c_zv=0.20`。评测主判坚持训练前锁定的 `S*-Valid` / `S*-Proto`（避免事后共同子集 Collider）。
