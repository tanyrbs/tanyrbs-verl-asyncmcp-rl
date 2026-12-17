# HANDOFF — A100 1.7B 打磨独立记录（待与主文档合并）

> **⚠️ 并行 4B 期间独立记录**：主会话正在本地仓库并行推进 4B S* 实验（见 `HANDOFF_4B.md`）。为避免冲突，本阶段记录暂存在本文件（显眼独立文件），**不修改** `HANDOFF.md` / `DECISIONS.md` / `TUNING_AND_PITFALLS.md` / `HANDOFF_4B.md`。全部完成后按文末合并清单统一并入主文档并新增 `DEC-031`。
>
> 更新时间：2026-12-17 09:38 UTC（Stage 1 + E2 完成；G/D/resume/eval 全自动流水线已启动）｜硬件：**NVIDIA A100-SXM4-40GB（40960 MiB，driver 580.82.07）**｜分支：`master @ 4dd19a2`（本地含并行 4B 文档提交；1.7B 基线 `f74cf30`/`343ba8e`；已 push `origin/main`，最新 1.7B 文档提交 `6b525a4`）｜当前 1.7B Colab 运行时 `hostname=33bdd610d693`（自 Drive 恢复的新 A100-40GB 实例；旧实例 `908cbdc89001` 已回收；未触碰 4B 运行时 `aaa5182cde08`）｜12 CPU cores、83 GiB RAM、`/dev/shm 41G`。

## 0. 当前一句话状态

- **已完成**：新 A100-40GB 运行时（host `33bdd610d693`）已从 Drive 恢复全部资产/venv/AWM（原 PID 5094；E2 重启为 PID 7503，当前 `/health ok=true`）；9 个 Qwen3-1.7B Base `colocate_async` 2-step probe（阶段总表已同步 Drive `a100_qwen17_probe_stage_summary.json` SHA `ce80e515...`）；**Stage 1 已用最新 `scripts/summarize_run.py` 重算 A/B/C/Arm1/Arm2a/E1 六个 run 的 `validation_summary.json` 并同步 Drive**（E1 首次生成 summary；新 SHA 见 §7）；**E2 `filter_groups.enable=true, metric=r_task` 10 步已完成并汇总/同步 Drive**（summary SHA `097e8d97...`，wall 5580.7s，10 步日志共过滤 940 个零方差组，只保留 80 个 mixed 组；H2 对照成立）。
- **RL 配置已锁定**：`batch/mini=8 / n=8 / watermark=1 / util=0.65 / ppo_max_token_len_per_gpu=24576 / rollout.max_num_batched_tokens=24576`，其余锁定项不变（见 §2）。
- **K=8 标定 screening 已按用户优先级调整暂停**：`pool_1p7b_mixed_screening` 已落盘 **7184 条有效 rollout（898 个满 K=8 候选）** 并同步 Drive；已用该 898 题直接 merge/build 出 **`pool_1p7b_mixed`（300 题：normal 255/boundary 45，mixed 146、frontier(all_fail)154、all_pass=0、zero_unseen verified）** 并同步 Drive `runs/pool_1p7b_mixed`（`pool_jsonl_sha256=4c6a080b...`，`pool_meta_sha256=7747b1d5...`）；未补完剩余 368 候选（未改动 `data/frozen/`）。当前专注 **1.7B RL 机制验证与排坑**（见 §7）。
- **下一阶段待执行（按优先级）**：① ✅ Stage 1 六份 summary 重算与 Drive 同步、E1/E2 H2 对照已完成；② **G 已在混合池运行中（09:26 UTC 启动，`adv_hook=3` at 09:35 UTC），D、resume 2+2、AWM-Unseen sanity 已由全自动脚本接管**（见 §7.3；状态 JSON 自动写 Drive）。
- **恢复状态（2026-12-17 07:35–09:38 UTC）**：旧 1.7B 运行时 `908cbdc89001` 已不在；当前 `colab-mcp-2` 指向全新 A100-40GB `33bdd610d693`，已按 §1/§4 从 Drive 恢复并完成 Stage 1 + E2；G 正在运行（watch PID `164070`）；后台自动化 PID `174709` 负责 G 完成后依次跑 D→resume 2+2→PEFT merge + Base/Arm A AWM-Unseen-250 sanity，所有阶段自动 rsync 到 Drive 并记录状态。完整文档已落盘 `EXP_1P7B_REPORT.md`（待最终合并）。

## 1. 已完成资产与环境（Colab A100-40GB）

- Drive 已挂载 `/content/drive/MyDrive/AsyncMCP-RL`；`Qwen3-1.7B`（3.8G）、`runs/pool_frontier_1200`、`runs/pool_mixed_pure`、`awm_data`、`OpenEnv.tar.gz`、`artifacts/awm_*.csv` 已恢复到 `/content`；OpenEnv 解压 commit 校验为 `be4c71432b20570e2748c1c940ab942850a5ee60`。
- venv：`/content/.venvs/gate5b-verl`、`/content/.venvs/gate5b-openenv`（uv 建，官方 `bootstrap_repro_env.py --check-env` 通过；`torch 2.14.0+cu130`、CUDA available True、`vllm 0.35.0`、`flash_attn 2.8.3`、`import verl/gate5b/transfer_queue` 通过；OpenEnv AWMEnvironment import 通过）。
- **新运行时恢复（2026-12-17 07:35 UTC，host `33bdd610d693`，A100-SXM4-40GB 40960 MiB，12 CPU，83 GiB RAM，`/dev/shm 41G`）**：Drive 挂载成功；clone repo `4dd19a2`；按 `environment.lock` 用 `uv` 建 `/content/.venvs/{gate5b-verl,gate5b-openenv}`（Python 3.12.3，lock check 全 ok，`VERL_IMPORTS_OK`/`OPENENV_IMPORTS_OK`）；从 Drive 恢复 `Qwen3-1.7B`、`pool_frontier_1200`/`pool_mixed_pure`/`pool_1p7b_mixed`/`pool_1p7b_mixed_screening`、`awm_data`、`OpenEnv@be4c714`、冻结 CSV（unseen SHA `546c4634...`）与六个 run 的证据（Arm A checkpoint 已复制；Drive 无 `merged_global_step_10` 需时重导）；AWM 常驻服务当前 PID `5094`，`/health ok=true`，`owned_shm_root=/dev/shm/gate5b_awm_srv_5094_4a8649da`。
- 原运行时 AWM 常驻服务记录：PID `3143`，`127.0.0.1:18900`，`--session-ttl-sec 600`，`/health ok=true`，`owned_shm_root=/dev/shm/gate5b_awm_srv_3143_6a9f9a84`，训练结束后 0 active sessions、无 shm 泄漏。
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

> **优先级更新（2026-12-17 04:xx UTC）**：用户指示暂停 1.7B K=8 全量 screening（已保留 7184 条有效 rollout 于 Drive `runs/pool_1p7b_mixed_screening`），当前专注 **1.7B RL 算法机制验证与排坑**（验证后如需再补建 `pool_1p7b_mixed`）。以下保留原计划供后续恢复。

## 7. 1.7B RL 机制验证与排坑实验（A100-40GB，锁定配置）

公共配置：Base Qwen3-1.7B、`arm0_rl`、`colocate_async`、batch/mini=8、n=8、watermark=1、util=0.65、offload 全 false、`fsdp2+bf16+lora.merge=true`、`enable_thinking=false`、`16384/24576`、`ppo_max_token_len_per_gpu=24576`、`rollout.max_num_batched_tokens=24576`、`save_freq=10`、`resume_mode=auto`、`watch_run.py --sync-every-steps 10` + Drive 同步。

| 臂 | run_id | 池/seed | steps | 状态 | wall s | 关键机制结果 | summary_sha |
|:--|:--|:--|--:|:--|--:|:--|:--|
| A 默认 `gvpo_taca` | `a100_qwen17_rl_A_default_s2026` | frontier_1200 / 2026 | 10 | **completed rc0** | 1230.2（~105.8s/step；median 107.6s） | `topk 697/697`、0 OOM/preempt、`adv_hook 10/10` aligned、`total/kept=80/80`、`zero_var=75/80 (93.75%)`、`with_signal=56/75 (74.7%)`、`rows_adv_nonzero=10/10`、交叉核验 consistent/exact=true、`adv_nonzero_frac=0.3103`、`net_mass_mean=-280.4`、`net_mass_total_sum=-22432.3`、hard 788 轮 100% 非零 (mean −0.256)、exec 2744 轮 nonzero 4.66%/positive 0、good 1124 轮 positive 7.1%、`taca_b_x_z=0`、`support_aligned_min≥0.99999994`、`fallback=false`、`l_norm=512`、`evicted_samples=1`（step10 可恢复 `_run_prompt` 错误）、跨版本 span max 4、staleness mean 0.482/max 3；重算后 `evidence_segments` 单段（actor 176 / adv 10 / traj 697） | `ea1ad8a558e8626f...`（重算） |
| B `group_centered` | `a100_qwen17_rl_B_group_centered_s2026` | frontier_1200 / 2026 | 10 | **completed rc0** | 1220.2（~104.7s/step；median 105.8s） | `topk 689/689`、0 OOM/infra、`adv_hook 10/10` aligned；`total_groups=80`、**`kept_groups=6`（仅 mixed 组）**、`kept_records=48`、`zero_var=74/80` 全部 `dropped_zero_var=74`、`with_signal=0`、`rows_adv_nonzero=6/10`（indices `[2,3,4,5,6,7]`）、严格零优势 4/10、`advantages_abs_sum_total=19094.0`、`adv_nonzero_frac=0.6`、`net_group_adv_mass_mean=-1217.9`、`total_sum=-12179.25`；交叉核验 consistent/exact=true；turn_diag：hard 807 轮 nonzero 2.7%（mean −0.0056，A 为 100%）、exec 2385 轮 positive 1.26%、good 1314 轮 positive 8.5%；TACA 缺失字段为 `null`（`taca_b_x_z_max/b_x_applied_groups=None`，不补 0）；`support_aligned_min≥0.99999994`、`fallback=false`、`l_norm=512`；跨版本 span max 4、staleness mean 0.507/max3；`evicted=0`、0 日志错误；重算后 `evidence_segments` 单段（actor 175 / adv 10 / traj 689） | `bf90051e21441613...`（重算） |
| C `c_hard=0` | `a100_qwen17_rl_C_chard0_s2026` | frontier_1200 / 2026 | 10 | **completed rc0** | 1227.0（~105.3s/step；median 110.2s） | `topk 695/695`、0 OOM、`adv_hook 10/10` aligned；`zero_var=76/80`、**`with_signal=0`**、`rows_adv_nonzero=3/10`（indices `[3,5,9]`）、严格零优势 7/10、`advantages_abs_sum_total=3508.35`、`adv_nonzero_frac=0.0273`、`net_mass_total_sum=-1311.97`（A 为 -22432.3）；交叉核验 `consistent=true / exact_match=false`（TACA 保留无信号零方差组时 kept_records>0 而 abs_sum=0）；turn_diag：hard 786 轮 nonzero 0.64%（A 为 100%）、exec 2495 轮 positive 0、good 1277 轮 positive 1.4%；`evicted_max=2`（可恢复 `_run_prompt` 错误）、`log_error_lines=6`；`support_aligned_min≥0.99999994`、`fallback=false`、`l_norm=512`；跨版本 span max 4、staleness mean 0.505/max3；重算后 `evidence_segments` 单段（actor 173 / adv 10 / traj 695） | `37960039d91a6921...`（重算） |
| Arm 1 `ppo_clip` | `a100_qwen17_rl_arm1_ppo_clip_s2026` | `arm1_dapo` / frontier_1200 / 2026 | 3 | **completed rc0** | 505.9（~110.7s/step） | M1/M5 GPU 实测通过：`loss_modes=['ppo_clip']`、actor evidence 有 `native_ppo_clip_loss`/`reverse_kl_zero`、`tis_cap=None`、`rsc_beta=None`、`fallback=false`、`l_norm=512`；`topk 238/238`、`infra=0`、`support_aligned_min≥0.99999994`；adv 3/3 非零（kept24/24, zero_var24, with_signal16, adv_nonzero_frac 0.2875，交叉核验 consistent/exact=true）；1 次可恢复 `list_tools/reset returned zero real AWM tool schemas`（`evicted=1`，watchdog success，未中断）；重算后 `evidence_segments` 单段（actor 43 / adv 3 / traj 238） | `7963db9eadb75e41...`（重算） |
| Arm 2a `sfc_kl` | `a100_qwen17_rl_arm2a_sfc_kl_s2026` | `arm2a_sfc` / frontier_1200 / 2026 | 3 | **completed rc0** | 500.9（~108.6s/step） | M1/M5 GPU 实测通过：`loss_modes=['sfc_kl']`、`sfc_beta_0=0.08`/`sfc_beta_t=0.08`、`tis_cap=None`、`rsc_beta=None`、`fallback=false`、`l_norm=512`；`topk 223/223`、`infra=0`、`support_aligned_min≥0.99999994`；adv 3/3 非零（kept24/24, zero_var24, with_signal17, adv_nonzero_frac 0.3238，交叉核验 consistent/exact=true）；`evicted=0`、0 日志错误；重算后 `evidence_segments` 单段（actor 45 / adv 3 / traj 223） | `bfd9f55f5841eb36...`（重算） |
| E1 `filter_groups.enable=true, metric=turn_metric` | `a100_qwen17_rl_E1_filter_turnmetric_s2026` | frontier_1200 / 2026 | 10 | **completed rc0（summary 已生成）** | 1345.1（median 117.8s/step） | `topk 885/885`、0 OOM、`adv_hook 10/10` aligned；`total/kept=80/80`、`zero_var=73/80`、`with_signal=73/73`、`dropped_zero_var=0`、`rows_adv_nonzero=10/10`、`adv_nonzero_frac=0.5310`、`net_mass_mean=-442.11`、`net_mass_total_sum=-35368.76`、`advantages_abs_sum_total=46300.14`；turn_diag：hard 1109 轮 100% 非零 (mean −0.259)、exec 1687 轮 nonzero 4.5%/positive 0、good 1247 轮 positive 13.3%；交叉核验 consistent/exact=true；日志 `training/filter_groups/evicted_samples` 非零步 1/2/3/4/5/7/8/10 = 2/4/1/1/5/2/4/4、每步 `kept_groups=8/8`（H2 保留含 hard 信号零方差组）；`infra_5xx_true=2`（含可恢复 zero-schema 单 prompt 错误；`evicted_samples=1`，`log_error_lines=6`）；`support_aligned_min≥0.99999994`、`fallback=false`、`l_norm=512`；跨版本 span max 5、staleness mean 0.371/max 4；`evidence_segments` 单段（actor 173 / adv 10 / traj 885） | `08630802a98aa6fc...`（首次生成） |
| E2 `filter_groups.enable=true, metric=r_task` | `a100_qwen17_rl_E2_filter_rtask_s2026` | frontier_1200 / 2026 | 10 | **completed rc0（summary 已生成）** | 5580.7（mean 534.1s/step；median 556.1s；gen mean 462.9s） | H2 对照（metric 仅从 turn_metric→r_task，其余锁定配置与 E1 一致、dry-run 比对仅此差异）：`topk 8221/8221`、0 OOM、`adv_hook 10/10` aligned、`total/kept=80/80`、`zero_var=0/80`、`with_signal=0`、`rows_adv_nonzero=10/10`、`adv_nonzero_frac=0.9365`、`advantages_abs_sum_total=234611.4`、`net_mass_mean=-1653.68`、`net_mass_total_sum=-132294.0`；**日志 `training/filter_groups/evicted_samples` 每步 88/57/108/116/181/62/109/53/107/59（合计 940 个零方差组被丢弃），每步 kept_groups=8/8（仅保留 mixed 组）**；turn_diag：hard 238 轮 100% 非零 (mean −0.737)、exec 3242 轮 nonzero 85.1%/positive 0、good 2306 轮 positive 45.6%；`infra_5xx_true=4`、`log_error_lines=10`（可恢复 per-prompt 错误）、`support_aligned_min≥0.99999994`、`fallback=false`、`l_norm=512`；`evidence_segments` 单段（actor 184 / adv 10 / traj 8221）；`trajectories=8221` 远高于 E1 的 885（r_task 过滤重采样开销，wall 4.15× E1）；`evidence` 与 `checkpoints/global_step_10` 已同步 Drive | `097e8d97d2dcddcb...`（首次生成） |
| G `b_max=0.20` | `a100_qwen17_rl_G_bmax020_mixed_s2026` | **pool_1p7b_mixed** / 2026 | 10 | **completed rc0（summary 已生成并同步 Drive）** | 1334.0（~114.2s/step；median 111.9s） | `topk 689/689`、0 OOM/infra、`adv_hook 10/10` aligned、`total/kept=80/80`、`zero_var=66/80`、`with_signal=48/66`、`rows_adv_nonzero=10/10`、`adv_nonzero_frac=0.3054`、`net_mass_mean=-313.0`、`net_mass_total_sum=-25039.5`、`advantages_abs_sum_total=47816.4`、hard 629 轮 100% 非零 (mean −0.308)、exec 3397 轮 nonzero 9.86%/positive 0、good 1860 轮 positive 19.6%；`b_max=0.2` 在 config/params 生效但 `bar_A_good_tool=+0.0448>0` → 每步 `b_x_z=clamp(-bar_A_good_tool,0,0.2)=0`、`taca_b_x_z_mean/max=0`、`b_x_applied_groups=0`（机制未触发，诚实记录）；cross-check consistent/exact=true；`evidence_segments` 单段（actor 195 / adv 10 / traj 689）；`checkpoints/global_step_10` 与 summary 已同步 Drive | `cc093c996e838218...`（首次生成） |
| D `b_exec_enabled=false` | `a100_qwen17_rl_D_bexec_off_mixed_s2026` | **pool_1p7b_mixed** / 2026 | 10 | 运行中（自动化附着等待，watch PID 192322） | — | 待完成后汇总 | — |
| F `sync` | 不跑（审查裁剪） | frontier_1200 / 2026 | — | deferred | — | L4 已有 20-step sync 对照 | — |

### 7.2 工程闭环：model_merger 与 resume（截至暂停）

- **model_merger（已实测通过）**：对 `a100_qwen17_rl_A_default_s2026/checkpoints/global_step_10/actor` 执行 `/content/.venvs/gate5b-verl/bin/python -m verl.model_merger merge --backend fsdp --local_dir .../actor --target_dir /content/runs/a100_qwen17_rl_A_default_s2026/merged_global_step_10` 成功（3.3G）。核验：`lora_adapter/adapter_config.json` `{r:32, lora_alpha:32, peft_type:LORA, target_modules:[q/k/v/o/gate/up/down_proj]}`；adapter 392 个 `lora_A/B` 键；`model.safetensors` 311 个基础模型键（has_lora=0）。**坑点**：`verl.model_merger` FSDP 导出为 **base model + 独立 lora_adapter**，不是自动把 adapter 合并进 `model.safetensors` 的单目录；供 vLLM 评测前需用 PEFT `merge_and_unload` 或显式加载 adapter（不能误把 `merged_global_step_10/model.safetensors` 当作已合并 RL 权重）。
- **`summarize_run.py` 修复（已提交 a23e54c / 3883e08，本地单测 `SUMMARIZER_PATCH_UNIT_OK`）**：① 自动合并 `_runtime_evidence_superseded/*` 与当前 `_runtime_evidence` 三流、按行内容/轨迹 `(uid,traj_id)` 去重，并在 summary 记录 `evidence_segments`；② `idx_kept` 独立按 `kept_records>0` 判定，与 `advantages_abs_sum>0` 交叉核验 `adv_nonzero ⊆ kept_records_positive`（`nonzero_cross_check_consistent`），另报 `nonzero_cross_check_exact_match`（TACA 保留无信号零方差组时 kept>0 而 abs_sum=0 属正常）；③ 发现并记录：`run_logged_command` 在 resume 时以 `"wb"` 覆盖 `verl_run.log`，resume 前需备份旧 log（否则 summary steps 只统计新段）。
- **resume_mode=auto（未跑，paused）**：计划 2+2 步独立 run_id 测试，续跑前备份旧 log 到 superseded 目录，验证 `_runtime_evidence_superseded` 合并去重与 4 步完整汇总。

### 7.1 `pool_1p7b_mixed` 构建（2026-12-17 06:00 UTC）

- 来源：`/content/runs/pool_1p7b_mixed_screening` 已落盘 898 个满 K=8 候选（7184 条 rollout；normal 745: all_fail536/all_pass100/mixed109；boundary 153: all_fail110/all_pass2/mixed41；dropped_5xx 7）；目标候选列表 `k8_pool_1p7b/targeted_candidates.jsonl` SHA `0440fb42...`（1266 候选；剩余 368 未筛，主要是 boundary342+normal26）。
- 构建：`merge_pool_outcomes.py --k-rollouts 8` → `build_prod_pool_2000.py --build-from-outcomes --k-rollouts 8 --target-pool-size 300 --boundary-share 0.15 --selection-policy mixed_plus_frontier --pool-name pool_1p7b_mixed`，`--train-csv /content/frozen_csv/awm_train_candidates.csv --unseen-csv /content/frozen_csv/awm_unseen_250.csv`（未改 `data/frozen/`）。
- 结果：`pool_size=300`（normal255 + boundary45，boundary 15%/15/15 三类均衡）、选中 `mixed=146 (48.7%)`、`frontier all_fail=154 (51.3%)`、`all_pass=0`、`dropped_5xx=0`、`zero_unseen_overlap_verified=true`、`MANIFEST.sha256` 4/4 校验通过；`pool_1p7b_mixed.jsonl` SHA `4c6a080b7e1a10e2...`，`pool_meta.json` SHA `7747b1d59a8c50a8...`，已同步 `/content/drive/MyDrive/AsyncMCP-RL/runs/pool_1p7b_mixed/`。
- 诚实边界：1.7B Base 较弱导致 mixed 比例低于原 60–70% 目标（48.7%），但 146 个 mixed 组足以在 10 步 G/D 中提供 A_term>0 group 验证 `b_x_z` 与 `b_exec`；frontier 154 用于 0/8 hard 组对照；若后续需要 60–70% mixed 需补筛更多干净候选。

**Arm A 排坑确认**：step10 出现的 `Error in _run_prompt` + `evicted_samples=1.0` 被 watchdog 正确豁免（`status=success`、训练完成、无孤儿/死锁）；`adv_hook` 缺失指标未补 0、`taca_b_x_z_mean/max=0` 与 `b_max=0.0` 一致；跨版本 span/staleness 真实出现（async 生效）；Drive final sync OK、`/dev/shm` 无泄漏（baseline/after 均只有 AWM owned dir）。

## 5. 下一步（原交接顺序保留）

1. **K=8 标定 `pool_1p7b_mixed`**：
   - 用 1.7B Base 真实 K=8 rollout（`run_screening_k4.py --k-rollouts 8 --disable-thinking --temperature 1.0 --top-k 63` + `merge_pool_outcomes.py --k-rollouts 8` + 修复版 `build_prod_pool_2000.py --k-rollouts 8`），候选来源为既有 `pool_screening_cand`/`pool_mixed_pure`/`pool_frontier_1200` 等真实训练候选，**严格零 unseen 重叠、不改 `data/frozen/`、不碰 AWM-Unseen 题、不合成数据**；
   - 目标 300–600 题：高 mixed 60–70% + 20–30% 含 hard 信号前沿 0/8 组 + ~15% Track B boundary，尽量多独立 env；记录脚本/命令/manifest/SHA 并同步 Drive。
   - 独立 vLLM 启动使用高显存利用率（util≈0.88–0.90）+ 高并发；先小样本 smoke 观察 GPU util/KV/吞吐再全量。
2. **A100 1.7B 消融**（使用 §2 锁定配置）：frontier + `pool_1p7b_mixed` 上 A 默认 `gvpo_taca`、B `group_centered`、C `c_hard=0`、D `b_exec_enabled=false`（A/B ≥2 seeds 如 2026/2027）；G `b_max=0.20`（mixed 池）；E `filter_groups.enable=true` 对照 `metric=turn_metric` vs `r_task`（10–15 步，修复版 H2）；F `sync` vs async；每臂独立 run 目录、`save_freq=10`、`watch_run.py --sync-every-steps 10`、`resume_mode=auto`；每臂完成汇总/Drive 同步/更新本文件。
3. **1.7B 评测预演**：`eval_base_awm_unseen.py`（显式 `apply_chat_template_kwargs={"enable_thinking": false}`、`16384/24576`、`T=0.6`、4 seeds；记录 concurrency）先跑 1.7B Base 配对基线，再跑关键 checkpoint（FSDP2 分片先 `verl.model_merger` 导出并核验 `lora_alpha==32`）；仅作同模型内部 sanity check，不冒充 4B 最终主证。
4. **冻结 1.7B 配置卡**并向用户汇报 A100 结果与 4B S* 80GB/40GB 路线（跨硬件不混比）。

## 8. 下一窗口恢复命令骨架（先确认 runtime 已接回 1.7B）

> 所有命令在 Colab 1.7B runtime `/content/AsyncMCP-RL-v2` 执行；先 `git pull --ff-only`（至少应含 `f74cf30` / `3883e08`）。每次动作前先用中文说明。

1. **确认运行时/资产**：`hostname` 应为 `908cbdc89001`（或新 A100-40GB runtime），`/content/runs` 下有 `a100_qwen17_rl_*`、`pool_1p7b_mixed`、`pool_1p7b_mixed_screening`；Drive `/content/drive/MyDrive/AsyncMCP-RL/runs` 下全部在；`curl -s http://127.0.0.1:18900/health` 为 `ok:true`；若新 runtime 则按本文件 §1 恢复 assets/venv/AWM。
2. **刷新已完成 run 的 summary（修复版脚本）**：
   ```bash
   PY=/content/.venvs/gate5b-verl/bin/python; REPO=/content/AsyncMCP-RL-v2
   for r in a100_qwen17_rl_A_default_s2026 a100_qwen17_rl_B_group_centered_s2026 \
            a100_qwen17_rl_C_chard0_s2026 a100_qwen17_rl_arm1_ppo_clip_s2026 \
            a100_qwen17_rl_arm2a_sfc_kl_s2026 a100_qwen17_rl_E1_filter_turnmetric_s2026; do
     $PY $REPO/scripts/summarize_run.py --run-dir /content/runs/$r --hardware colab_1x_a100_40g
     cp /content/runs/$r/validation_summary.json /content/drive/MyDrive/AsyncMCP-RL/runs/$r/validation_summary.json
   done
   ```
   E1 若 `/content/runs/a100_qwen17_rl_E1_filter_turnmetric_s2026` 在本机缺失，从 Drive 同路径拉回（含 `manifest.json`、`verl_run.log`、`_runtime_evidence/`、`checkpoints/`）再跑 summarizer；注意 E1 的 `validation_summary.json`/`watchdog_summary.json` 可能缺失，但 manifest 已 completed、日志 10 步、adv_hook 10 行。
3. **E2（r_task 对照，10 步）**：复用 `/content/rl_arm_helper2.py` 或等价 CLI；`run_id=a100_qwen17_rl_E2_filter_rtask_s2026`，`arm=arm0_rl`，`steps=10`，`train_files=/content/runs/pool_frontier_1200/pool_frontier_1200.jsonl`，`extra_overrides=["algorithm.filter_groups.enable=true","algorithm.filter_groups.metric=r_task"]`，重启干净 AWM 后 `start_gpu_sampler` + `launch_arm`；完成后 `rl_finish.finish_arm(run_id)`（若 helper 不在，按每次 probe 的 `watch_run.py --sync-every-steps 10 -- <train_cmd>` 启动并同步）。
4. **G / D（在 `pool_1p7b_mixed` 上各 10 步）**：`train_files=/content/runs/pool_1p7b_mixed/pool_1p7b_mixed.jsonl`；G `run_id=a100_qwen17_rl_G_bmax020_mixed_s2026` extra `gate5b.b_max=0.20`；D `run_id=a100_qwen17_rl_D_bexec_off_mixed_s2026` extra `gate5b.b_exec_enabled=false`；其余锁配置不变（b8/mini8/n8/wm1/util0.65/ppo_max24576/mbt24576/offload false/filter_groups false）。
5. **resume 2+2 测试**：独立 `run_id=a100_qwen17_rl_resume_test`，先 `steps=2` 完成并保存 `checkpoints/global_step_2`，把 `verl_run.log` 复制到 `<out_dir>/_runtime_evidence_superseded/<ts>/verl_run.log`（因 `run_logged_command` 覆盖日志），再同 `out_dir` `resume_mode=auto` 跑 `steps=4`；完成后用新 summarizer 检查 `evidence_segments` 三段合并去重、`steps_completed=4`、adv_hook 不重计、`nonzero_cross_check_consistent=true`。
6. **同步与 push**：每臂完成立即 `validation_summary.json` 复制 Drive、更新 `EXP_1P7B_REPORT.md` / `HANDOFF_A100_1P7B.md`、`git pull --rebase https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git main` 后 `git push https://... HEAD:main`；**不要触碰 `EXP_4B_REPORT.md` / `PLAN_4X4090_MATRIX_AND_BUDGET.md` / `HANDOFF_4B.md` 或主 HANDOFF/DECISIONS/TUNING（最终合并时再加 DEC-031）**。

## 6. 最终合并清单（待并行 4B 结束后执行）

- [ ] 把本文 §2–§4 合并入 `HANDOFF.md` / `TUNING_AND_PITFALLS.md`，在 `DECISIONS.md` 新增 **`DEC-031`**（A100-40GB 1.7B probe 矩阵、锁 `b8/w1/util0.65/ppo_max24576/mbt24576`、拒绝 b16/w1.25/tok49152/65536/mbt32768 的原因、独立 screening 高 util 并发策略）。
- [ ] 在 `HANDOFF.md` 顶部“当前热交接”加一句指向本文件/A100 结果；保留并行 4B 的 `HANDOFF_4B.md` 内容不被覆盖。
- [ ] 核验 Drive 上 `runs/a100_qwen17_probe_*`、`runs/a100_qwen17_probe_stage_summary.json`（SHA `ce80e515...`）与九份 `validation_summary.json` 全部可访问。
- [ ] 完成 `pool_1p7b_mixed`、消融、评测后再更新本文件并最终归档/清理。

## 7.3 剩余实验全自动流水线（2026-12-17 09:34 UTC 已启动，后台运行）

- **脚本与备份**：`/content/automation_remaining.py`（总控，PID `174709`，日志 `/content/automation_remaining.log`）、`/content/peft_merge_adapter.py`（PEFT `merge_and_unload`）、`/content/rl_arm_helper2.py`（AWM 重启、GPU 1s 采样、`watch_run.py --sync-every-steps 10` 启动/汇总/同步）；脚本与 PEFT 脚本已自动备份到 Drive `scripts/automation_remaining.py`、`scripts/peft_merge_adapter.py`。
- **自动状态与结果（实时写 Drive）**：
  - 状态：`/content/drive/MyDrive/AsyncMCP-RL/runs/a100_qwen17_automation_status.json`（本地 `/content/automation_status.json`）；
  - 最终汇总：`/content/drive/MyDrive/AsyncMCP-RL/runs/a100_qwen17_stage3_4_automation_summary.json`（本地 `/content/stage3_4_automation_summary.json`）；
  - 每阶段完成后自动 `summarize_run.py --hardware colab_1x_a100_40g` + `rsync -a <run_dir>/ Drive/runs/<run_id>/`，并校验 `validation_summary.json` SHA 一致；eval 阶段每轮 vLLM 输出与 `summary.json` 也自动 rsync 到 Drive。
- **顺序与配置**（全部复用锁定配置，仅显式列出的差异）：
  1. **G 附着等待**：`a100_qwen17_rl_G_bmax020_mixed_s2026`（`train_files=pool_1p7b_mixed`、`gate5b.b_max=0.20`，10 步，09:26 UTC 已手动启动，watch PID `164070`）→ 完成后 summarize+rsync；验收 `taca_b_x_z_mean/max>0`、`b_x_applied_groups>0` 写入结果 JSON。
  2. **D**：`a100_qwen17_rl_D_bexec_off_mixed_s2026`（`train_files=pool_1p7b_mixed`、`gate5b.b_exec_enabled=false`，10 步）；重启 AWM 清零→GPU 空闲→启动→summarize+rsync；记录 exec turn 分布变化。
  3. **resume 2+2**：`a100_qwen17_rl_resume_test`（frontier_1200，seed 2026）；先 `steps=2` 完成并保存 `checkpoints/global_step_2`，把 `verl_run.log` 复制到 `<out_dir>/_runtime_evidence_superseded/<ts>/verl_run.log`，重启 AWM 后同目录 `steps=4` `resume_mode=auto`；完成后先备份 phase2 原日志，再把 phase1+phase2 日志拼接回 `verl_run.log`（因 `run_logged_command` 重启会 `"wb"` 覆盖；`_runtime_evidence` 由 `train_verl.py` 自动归档到 superseded 并由 summarizer 合并去重），检查 `steps_completed=4`、timeseries `[1,2,3,4]`、`adv_hook.rows=4`、`evidence_segments` 多段且去重、`nonzero_cross_check_consistent=true`。
  4. **AWM-Unseen-250 sanity（Base + Arm A global_step_10）**：生成 `/content/eval_awm_unseen_qwen17_nothink.yaml`（来自 `configs/eval/awm_unseen.yaml`，仅 `apply_chat_template_kwargs: {enable_thinking: false}`，备份到 Drive `scripts/`）；先独立 vLLM Base（served name `qwen17-base`，`--max-model-len 24576 --gpu-memory-utilization 0.85 --dtype bfloat16 --enable-prefix-caching`，`concurrency=48`，T=0.6，4 seeds，16384/24576）评测 `a100_qwen17_eval_awm_unseen_base_s2026`；再对 Arm A `checkpoints/global_step_10/actor` 跑 `verl.model_merger --backend fsdp` 导出 base+lora_adapter（校验 `lora_alpha=32,r=32`），用 `peft_merge_adapter.py` 做 `merge_and_unload` 到 `/content/runs/a100_qwen17_rl_A_default_s2026/merged_global_step_10_peft_merged/`，评测 `a100_qwen17_eval_awm_unseen_A_step10_s2026`（`--paired-baseline-dir` 指向上一步 Base eval，因是 1.7B 同模型 sanity，不与 4B 基线混算）；merged model 与 eval 结果均同步 Drive。
- **容错**：四个阶段各自 try/except；某阶段失败写入状态 JSON（`state=failed,error=...`）后继续后续阶段；最终 JSON 必写。已实测 `automation` 初始状态与脚本备份已写入 Drive；G 在 09:35 UTC 为 `adv_hook=3` 正常推进。

## 9. 下一窗口接手 Prompt（可直接复制）

```text
你是接手 AsyncMCP-RL-v2 1.7B A100 打磨窗口的下一任 agent。先按顺序读：AGENTS.md → HANDOFF.md → PROTOCOL.md → DECISIONS.md（重点 DEC-023/028/029/030）→ DESIGN_v2.md → .handoff.md → HANDOFF_A100_1P7B.md → EXP_1P7B_REPORT.md。只用 colab-mcp-2（禁止 colab-mcp-3），先确认 hostname 仍为 33bdd610d693（不是 4B 运行时 aaa5182cde08；连接断开先重连并核对 hostname、/content/runs 与 Drive 挂载）。不要修改/暂存/丢弃 EXP_4B_REPORT.md、HANDOFF_4B.md、PLAN_4X4090_MATRIX_AND_BUDGET.md 或主 HANDOFF.md/DECISIONS.md/TUNING_AND_PITFALLS.md；只维护 EXP_1P7B_REPORT.md、HANDOFF_A100_1P7B.md（以及 gitignored .handoff.md）。锁定配置不变（Base Qwen3-1.7B、arm0_rl、colocate_async、batch/mini=8、n=8、watermark=1、util=0.65、fsdp2+bf16+offload 全 false+lora.merge=true、thinking=false、20 turns/512/16384/24576、lsf=512、gvpo_taca b_max=0 c_hard=0.25 b_exec=true、rsc_tis、filter_groups=false、save_freq=10、resume_mode=auto），data/frozen/ 只读。
当前进度：Stage 1 重算（A/B/C/Arm1/Arm2a/E1）与 E2 已完成并 push（最新 1.7B 文档提交 6b525a4，先 git pull）。G 已启动；剩余 D、resume 2+2、Arm A PEFT merge 与 Base/ArmA AWM-Unseen-250 sanity 已由 Colab 后台自动化脚本 /content/automation_remaining.py 接管（备份在 Drive scripts/automation_remaining.py 与 scripts/peft_merge_adapter.py）。检查：进程 /content/automation_remaining.pid、日志 /content/automation_remaining.log、状态 JSON /content/drive/MyDrive/AsyncMCP-RL/runs/a100_qwen17_automation_status.json、最终结果 JSON /content/drive/MyDrive/AsyncMCP-RL/runs/a100_qwen17_stage3_4_automation_summary.json。
接手步骤：① 检查自动化进程是否存活与状态 JSON 各阶段 state（G/D/resume/eval）；若仍在运行，等待/短轮询，不要重启或干扰正在运行的训练，不要抢占 GPU 启动新实验。② 若已完成，核验：G/D 的 validation_summary.json（SHA 与 Drive 一致；G 检查 taca_b_x_z_mean/max>0、b_x_applied_groups>0；D 检查 exec 轮优势分布变化）；resume 的 steps_completed=4、timeseries=[1,2,3,4]、adv_hook.rows=4、evidence_segments 多段去重、nonzero_cross_check_consistent=true；eval 的 Base/ArmA summary.json 与 paired baseline 结果、concurrency=48、enable_thinking=false、PEFT merge_meta lora_alpha=32/r=32。把真实结果与 SHA 回填 EXP_1P7B_REPORT.md 与 HANDOFF_A100_1P7B.md（不夸大为 4B 主证），确认 remote main 无新提交后只 git add 这两个文件并 push HTTPS HEAD:main。③ 若某阶段 state=failed：读 /content/automation_remaining.log 与对应 run 日志，只补跑失败阶段并同步 Drive（可复用 /content/rl_arm_helper2.py、/content/automation_remaining.py 的函数）。④ 若 Colab runtime 已被回收：按 HANDOFF_A100_1P7B.md §1/§4 从 Drive 恢复模型/池/awm_data/OpenEnv/venv/AWM 与 Drive 上已同步的 run 目录，再检查状态 JSON 决定续跑或补汇总。⑤ 所有结果收齐后更新 1.7B 配置卡与 4B S* 下一阶段路线建议；不要触碰 4B 运行时或 4B 文件。
```
