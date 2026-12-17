# HANDOFF — A100 1.7B 打磨独立记录（待与主文档合并）

> **⚠️ 并行 4B 期间独立记录**：主会话正在本地仓库并行推进 4B S* 实验（见 `HANDOFF_4B.md`）。为避免冲突，本阶段记录暂存在本文件（显眼独立文件），**不修改** `HANDOFF.md` / `DECISIONS.md` / `TUNING_AND_PITFALLS.md` / `HANDOFF_4B.md`。全部完成后按文末合并清单统一并入主文档并新增 `DEC-031`。
>
> 更新时间：2026-12-17 03:20 UTC｜硬件：**NVIDIA A100-SXM4-40GB（40960 MiB，driver 580.82.07）**｜分支：`master @ bedef42` + 本文件/40GB overlay 更新提交｜Colab 实例 `hostname=908cbdc89001`，uptime ~1h，6 CPU cores（日志自适配 `target_num_threads 8 -> 6`）、83 GiB RAM、`/dev/shm 41G`、`/` 可用 236G。

## 0. 当前一句话状态

- **已完成**：A100-40GB 运行时/Drive 恢复；9 个 Qwen3-1.7B Base `colocate_async` 2-step probe（4 组 batch×watermark 矩阵 + 2 个 actor token 预算 + 3 个显存/批 token 利用率测试）；全部 `rc=0`、`watchdog=success`、0 OOM、0 preempt、`topk_check` 全通过；阶段总表已同步 Drive。
- **RL 配置已锁定**：`batch/mini=8 / n=8 / watermark=1 / util=0.65 / ppo_max_token_len_per_gpu=24576 / rollout.max_num_batched_tokens=24576`，其余锁定项不变（见 §2）。
- **下一阶段待执行**：① 用 1.7B Base 真实 **K=8** screening 标定并构建 `pool_1p7b_mixed`（独立 vLLM 采用高 util≈0.88–0.90 + 高并发，把 A100 吃满）；② frontier + `pool_1p7b_mixed` 上跑 A/B/C/D（A/B ≥2 seeds）、G/E/F；③ 1.7B Base + 关键 checkpoint AWM-Unseen-250 评测预演；④ 冻结 1.7B 配置卡。

## 1. 已完成资产与环境（Colab A100-40GB）

- Drive 已挂载 `/content/drive/MyDrive/AsyncMCP-RL`；`Qwen3-1.7B`（3.8G）、`runs/pool_frontier_1200`、`runs/pool_mixed_pure`、`awm_data`、`OpenEnv.tar.gz`、`artifacts/awm_*.csv` 已恢复到 `/content`；OpenEnv 解压 commit 校验为 `be4c71432b20570e2748c1c940ab942850a5ee60`。
- venv：`/content/.venvs/gate5b-verl`、`/content/.venvs/gate5b-openenv`（uv 建，官方 `bootstrap_repro_env.py --check-env` 通过；`torch 2.14.0+cu130`、CUDA available True、`vllm 0.35.0`、`flash_attn 2.8.3`、`import verl/gate5b/transfer_queue` 通过；OpenEnv AWMEnvironment import 通过）。
- AWM 常驻服务：PID `3143`，`127.0.0.1:18900`，`--session-ttl-sec 600`，`/health ok=true`，`owned_shm_root=/dev/shm/gate5b_awm_srv_3143_6a9f9a84`，训练结束后 0 active sessions、无 shm 泄漏。
- 校验：`rollout_correction.py` SHA `75efb6e2...` 匹配 lock；`/content/frozen_csv/awm_unseen_250.csv` SHA `546c4634...` 匹配冻结 unseen（`data/frozen/` 未改）；`summarize_run.py` 已在 Colab 可用并补齐 `ppo_max_token_len_per_gpu` / `use_dynamic_bsz` / `rollout_max_num_batched_tokens` 字段。
- 新文件：`configs/hardware/colab_1x_a100_40g.yaml`（A100-40GB overlay，默认 util 已更新为 0.65）；`scripts/summarize_run.py`（通用运行汇总，缺失指标写 `null`，非零步用 `advantages_abs_sum`/`kept_records` 交叉核验）。

## 2. 已锁定 A100-40GB 1.7B RL 配置（probe 证据驱动）

- 模型：Base `/content/hf_models/Qwen3-1.7B`（无 SFT）
- 训练器：`arm0_rl`、`colocate_async`、`watermark_batches=1`、`batch/mini_batch=8`、`rollout.n=8`
- 显存：`fsdp2 + model_dtype=bf16 + offload_policy=false + param_offload=false + optimizer_offload=false + lora.merge=true`；`rollout.gpu_memory_utilization=0.65`（**从 0.55 提升**，见 §4）
- 预算：`enable_thinking=false`、`max_assistant_turns=20`、`max_tokens_per_turn=512`、`max_prompt_length=8192`、`max_response_length=16384`、`max_model_len=24576`、`loss_scale_factor=512`
- Actor/rollout token：`ppo_max_token_len_per_gpu=24576`（默认，保留）、`rollout.max_num_batched_tokens=24576`（默认，保留）
- 优势/过滤：`gvpo_taca`、`b_max=0.0`、`c_hard=0.25`、`b_exec_enabled=true`、`loss_mode=rsc_tis`、`algorithm.filter_groups.enable=false`、`metric=r_task`
- 每臂方向：独立 `run_id/out_dir/default_local_dir`、`save_freq=10`、`watch_run.py --sync-every-steps 10`、`resume_mode=auto`；训练前仅做 `py_compile`/`train_verl.py --dry-run` 配置自检，**CPU/静态检查不冒充 GPU 结果**。

## 3. 九次真实 A100-40GB 2-step probe 汇总

> 公共条件：Base `Qwen3-1.7B`、`arm0_rl`、`colocate_async`、`steps=2`、`n=8`、`offload=false`、`fsdp2+bf16+lora.merge=true`、`thinking=false`、`16384/24576`、`tree frontier_1200` 训练 / `pool_mixed_292` val；每次 `watch_run.py` 守护 + Drive 同步；均 `returncode=0`、`watchdog=success`、无 OOM/preempt。`summary_sha` 为各 run `validation_summary.json` SHA256 前 16 位（完整值见阶段总表）。

| # | run_id | batch | wm | util | ppo_max | mbt | wall s | Step1 s (gen/actor/w) | Step2 s (gen/actor/w) | actor peak GB | GPU mem max MiB | traj / topk / infra | evicted | summary_sha |
|:-:|:--|:-:|:-:|:-:|:-:|:-:|--:|:--|:--|--:|--:|:--|:-:|:--|
| 1 | `a100_qwen17_probe_b8_w1` | 8 | 1 | 0.55 | 24576 | 24576 | 515.8 | 170.7 (58.9/106.7/3.8) | 101.1 (45.5/43.9/2.7) | 9.28 | 27991 | 169 / 169/169 / 0 | 0 | `efef4428d534d73d` |
| 2 | `a100_qwen17_probe_b8_w125` | 8 | 1.25 | 0.55 | 24576 | 24576 | 401.1 | 106.5 (45.2/56.9/—) | 99.6 (46.9/41.3/—) | 9.57 | 27925 | 175 / 175/175 / 0 | 0 | `a786f72efc4f66f7` |
| 3 | `a100_qwen17_probe_b16_w1` | 16 | 1 | 0.55 | 24576 | 24576 | 605.0 | 192.9 (102.5/86.0/3.7) | 245.0 (133.5/98.8/2.7) | 9.67 | 27951 | 348 / 348/348 / 1* | 0 | `47c6bbb54b234e7a` |
| 4 | `a100_qwen17_probe_b16_w125` | 16 | 1.25 | 0.55 | 24576 | 24576 | 674.1 | 217.1 (127.1/85.6/3.8) | 284.0 (175.9/95.2/2.7) | 9.64 | 28297 | 386 / 386/386 / 0 | 1 | `f8889c0ecdd956c9` |
| 5 | `a100_qwen17_probe_b8_w1_tok49152` | 8 | 1 | 0.55 | 49152 | 24576 | 405.7 | 122.9 (48.4/70.2/3.8) | 112.2 (51.7/46.0/3.5) | 14.36 | 28051 | 171 / 171/171 / 0 | 0 | `b3f06913d16d26f1` |
| 6 | `a100_qwen17_probe_b8_w1_tok65536` | 8 | 1 | 0.55 | 65536 | 24576 | 364.7 | 103.3 (50.5/48.4/3.8) | 91.7 (34.7/43.9/2.8) | 18.82 | 27951 | 151 / 151/151 / 0 | 0 | `94ef20c94107e5fc` |
| 7 | `a100_qwen17_probe_b8_w1_u65` | 8 | 1 | **0.65** | 24576 | 24576 | 379.5 | 100.2 (47.7/48.3/3.7) | 110.8 (56.3/43.6/2.7) | 9.31 | **32161** | 147 / 147/147 / 0 | 0 | `fa50c53585770611` |
| 8 | `a100_qwen17_probe_b16_w1_u65` | 16 | 1 | **0.65** | 24576 | 24576 | 602.4 | 190.7 (98.2/84.7/3.8) | 241.9 (127.1/101.0/2.7) | 9.37 | **32027** | 351 / 351/351 / 0 | 0 | `64fc23bce4873491` |
| 9 | `a100_qwen17_probe_b8_w1_u65_mbt32768` | 8 | 1 | **0.65** | 24576 | **32768** | 439.6 | 108.5 (56.5/47.7/3.9) | 116.5 (51.0/53.3/2.9) | 9.49 | **32037** | 167 / 167/167 / 0 | 0 | `b5ccd9d68715aa0f` |

- \* Probe 3 轨迹文件中 `infra_5xx=true` 1 条为异步预取在途轨迹；训练批 `adv/dropped_5xx=0`、`zero_var_groups=31/32`。Probe 4 的 1 次 `Error in _run_prompt` 为修复版 watchdog 豁免的可恢复单 prompt 错误（`evicted_samples=1.0`，训练完成、`log_error_line_count=2`），非 OOM/infra 阻塞。
- Probes 1/2 actor peak 来自 log `max_memory_allocated_gb` 与 actor evidence；其余同口径；所有 probes `topk_passed == rows`、`fallback_any=false`、`sc_support_aligned_min >= 0.99999994`、`sc_support_unknown_max=0`、`q_mass_mean≈1.0`、`l_norm=512`、`loss_mode=rsc_tis`、`taca_b_x_z_max=0`。
- 证据路径（本地 `/content/runs/<run_id>/` 与 Drive `MyDrive/AsyncMCP-RL/runs/<run_id>/`）：`manifest.json`、`composed_config.yaml`、`verl_run.log`、`_runtime_evidence/{adv_hook,actor_metrics,trajectories}.jsonl`、`watchdog_summary.json`、`validation_summary.json`、`checkpoints/global_step_2/`；Probe 3/4/5/6/7/8/9 另有 1s `gpu_samples.csv`。
- **阶段总表**：`/content/runs/a100_qwen17_probe_stage_summary.json`（Drive 同名文件），SHA256 `ce80e5154a1e5a51ff0f8dea76b49abf25d4e2523112b4d85caf8a3e0bd54f26`（含九次 probe 的 summary SHA、config、timings、adv_hook、trajectory、actor_stats、watchdog 与 sampler 统计）。

## 4. 显存利用率与效率诊断（Orca 建议落实）

- **GPU 1s 采样（`gpu_samples.csv`，活跃阶段）**：
  - `b16_w1`：显存峰值 27951 MiB；rollout 阶段（mem≥24G）util 均值 **65.5%**（≥80% 占 59%），actor 阶段（9G≤mem<22G）均值 **81.4%**（≥80% 占 79%）；整体因包含启动/收尾/TTL 等待较低。
  - `b8_w1_tok65536` / `u65` / `mbt32768`：rollout 阶段 util 均值约 **43–52%**（GPU 在大段 tool 等待/长尾中空闲），actor 阶段约 **63–72%**；`b16_u65` rollout 约 **63%**、actor **83%**。
  - 结论：**显存不是瓶颈**。40.96GB 卡在 util=0.55 时峰值只用到 ~28GB；升到 util=0.65 后峰值 **32.16GB**（约 78%），无 OOM/preempt、无 step 退化。GPU 空闲主要来自 6 CPU 核 + 单进程 AWM 工具服务下的多轮 tool 等待与长轨迹长尾。
- **`ppo_max_token_len_per_gpu`（Orca 效率建议）**：在 b8_w1/util=0.55 下加测：
  - `49152`：Step2 `update_actor=46.0s` vs 默认 `43.9s`，actor peak `14.36GB` → 无收益；
  - `65536`：Step2 `update_actor=43.9s`（与默认持平），actor peak `18.82GB`（接近 18–20GB 上限）→ 无收益、显存代价大；
  - **决策：保持 `ppo_max_token_len_per_gpu=24576`**。`update_actor` 在 24576/49152/65536 下稳态均约 43.6–43.9s，说明 1.7B actor FSDP 更新不是 token-budget 瓶颈。
- **`rollout.max_num_batched_tokens=32768`**：b8/u65 下 Step2 `116.5s`（gen 51.0 / actor 53.3），劣于 u65 默认 24576（110.8s）→ **保留 24576**。
- **batch/watermark**：b8 稳态约 100–111s/step；b16 在 util=0.55/0.65 下均约 242–245s/step（per-group 更差），`b16_w1.25` 284s 最差；**锁 b8/w1**。`b16_w1` 虽将 rollout GPU util 提到 ~65%，但总步时翻倍、6 CPU 核下无吞吐收益。
- **后续高利用率做法**：
  1. RL 40GB overlay 默认已改 `gpu_memory_utilization: 0.65`（见改动文件）；训练期间采样显示 actor/rollout 活跃时已能打满到 100%，无需再堆显存。
  2. 即将进行的 **K=8 pool 标定使用独立 vLLM**：在 40GB 上使用 `--gpu-memory-utilization 0.88–0.90 --max-model-len 24576 --dtype bfloat16 --enable-prefix-caching`，并提高并发（参考 80GB 4B screening 的 explicit_concurrent 策略），让 screening/eval 阶段 GPU 钉在 100% 以提高吞吐；结果单独记录硬件/并发/时长，不冒充 80GB/4B 结果。
- **操作注意**：watchdog `watchdog.lock` 已验证能阻止同一 run_dir 重复启动（误触发第二次 `b8_w125` 时第二个 watchdog 立即以 `another watchdog is alive for this run_dir` 退出，首个运行不受影响）；每次只允许一个 probe 占用 GPU。

## 5. 下一步（按交接顺序）

1. **K=8 标定 `pool_1p7b_mixed`**：
   - 用 1.7B Base 真实 K=8 rollout（`run_screening_k4.py --k-rollouts 8 --disable-thinking --temperature 1.0 --top-k 63` + `merge_pool_outcomes.py --k-rollouts 8` + 修复版 `build_prod_pool_2000.py --k-rollouts 8`），候选来源为既有 `pool_screening_cand`/`pool_mixed_pure`/`pool_frontier_1200` 等真实训练候选，**严格零 unseen 重叠、不改 `data/frozen/`、不碰 AWM-Unseen 题、不合成数据**；
   - 目标 300–600 题：高 mixed 60–70% + 20–30% 含 hard 信号前沿 0/8 组 + ~15% Track B boundary，尽量多独立 env；记录脚本/命令/manifest/SHA 并同步 Drive。
   - 独立 vLLM 启动使用高显存利用率（util≈0.88–0.90）+ 高并发；先小样本 smoke 观察 GPU util/KV/吞吐再全量。
2. **A100 1.7B 消融**（使用 §2 锁定配置）：frontier + `pool_1p7b_mixed` 上 A 默认 `gvpo_taca`、B `group_centered`、C `c_hard=0`、D `b_exec_enabled=false`（A/B ≥2 seeds 如 2026/2027）；G `b_max=0.20`（mixed 池）；E `filter_groups.enable=true` 对照 `metric=turn_metric` vs `r_task`（10–15 步，修复版 H2）；F `sync` vs async；每臂独立 run 目录、`save_freq=10`、`watch_run.py --sync-every-steps 10`、`resume_mode=auto`；每臂完成汇总/Drive 同步/更新本文件。
3. **1.7B 评测预演**：`eval_base_awm_unseen.py`（显式 `apply_chat_template_kwargs={"enable_thinking": false}`、`16384/24576`、`T=0.6`、4 seeds；记录 concurrency）先跑 1.7B Base 配对基线，再跑关键 checkpoint（FSDP2 分片先 `verl.model_merger` 导出并核验 `lora_alpha==32`）；仅作同模型内部 sanity check，不冒充 4B 最终主证。
4. **冻结 1.7B 配置卡**并向用户汇报 A100 结果与 4B S* 80GB/40GB 路线（跨硬件不混比）。

## 6. 最终合并清单（待并行 4B 结束后执行）

- [ ] 把本文 §2–§4 合并入 `HANDOFF.md` / `TUNING_AND_PITFALLS.md`，在 `DECISIONS.md` 新增 **`DEC-031`**（A100-40GB 1.7B probe 矩阵、锁 `b8/w1/util0.65/ppo_max24576/mbt24576`、拒绝 b16/w1.25/tok49152/65536/mbt32768 的原因、独立 screening 高 util 并发策略）。
- [ ] 在 `HANDOFF.md` 顶部“当前热交接”加一句指向本文件/A100 结果；保留并行 4B 的 `HANDOFF_4B.md` 内容不被覆盖。
- [ ] 核验 Drive 上 `runs/a100_qwen17_probe_*`、`runs/a100_qwen17_probe_stage_summary.json`（SHA `ce80e515...`）与九份 `validation_summary.json` 全部可访问。
- [ ] 完成 `pool_1p7b_mixed`、消融、评测后再更新本文件并最终归档/清理。
