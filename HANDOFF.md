# Handoff（当前状态与实验推进手册）

> 更新日期：2026-12-16 21:55｜基准分支：`master`（远端 `origin/main`）｜核心配置锁定：**`max_turns=20 / max_tokens_per_turn=512 / max_response_length=16384 / max_model_len=24576`**
> 仓库：`https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git`（单仓库：根目录为项目代码，`verl/` 为内置固定源码，无 patch 文件）。
> 必读：`PROTOCOL.md`（硬底线与默认方案）、`DECISIONS.md`（已生效与数据驱动决策，含最新 `DEC-024`/`DEC-025`）、`DESIGN_v2.md`（配置字段与架构详情）、[`TUNING_AND_PITFALLS.md`](TUNING_AND_PITFALLS.md)（独立工程提速、调优经验与踩坑实录）。`DESIGN_v1.md` 与 `SFT_RL_DESIGN_v1.md` 为冻结历史快照。

---

## ⚡ 0. 切窗无缝交接速览（下一任总控必读）

### 当前已完成且不可覆盖的资产（全部已 `rsync` 至 Drive `/content/drive/MyDrive/AsyncMCP-RL/runs/`）
1. **锁定 Base `AWM-Unseen-250`（唯一配对基线）**：`runs/base_awm_unseen_20t_16k/` — **`Avg@4 = 17.40%` `[13.13%, 21.81%]`**（`summary.json` SHA `d72e5571...`，`protocol_error=17.9%` 中 `93.85%` 为 `too_many_tool_calls`、`0` 预算截断、`infra=0`）。
2. **12,000 条真实 OpenEnv Screening 与双池**：
   - 正式 80-step 主池：`runs/pool_frontier_1200/pool_frontier_1200.jsonl`（SHA `b4a7bf62...`；`1,200` 题 = `1,002` normal + `198` boundary 精确 `66/66/66`，`0% all_pass`/`0% dropped_5xx`，`721` env，`202` heavy）；
   - 严格 mixed 对照池：`runs/pool_mixed_pure/pool_mixed_292.jsonl`（SHA `b6ad357d...`；`292` 题，不替代主池）。
3. **`S1` Self-RFT Arm 0 SFT（永久保留，严禁覆盖 `runs/arm0_sft/`）**：
   - 数据集：`runs/arm0_sft/arm0_sft_train.jsonl`（`655` 条 = `354 mixed + 301 all_pass == 655`，SHA `aff8df6e...`，`outcomes_sha256` `fef38e52...`）；
   - 权重：`runs/arm0_sft/model/merged/`（`lora_alpha==32`, `gate5b_merge_meta.json` SHA `59df3a6a...`）；
   - 配对 `AWM-Unseen-250`：`runs/s1_sft_awm_unseen_20t_16k/`（`summary.json` SHA `33b350a9...`）— **`Avg@4 = 19.20%`（相对 Base `+1.80 pp`, 95% paired CI `[+0.40 pp, +3.31 pp]` 统计显著）**，`protocol_error 17.9%→15.2%`，`dev_shm_leak=0`。
4. **`S2-Hybrid` 强教师 SFT（已完结验收并锁定为唯一 RL 起点 `S*`，严禁覆盖 `runs/arm0_sft_s2/`）**：
   - 教师选型定案（`DEC-025`）：同 40 题 `K=2` 对照实测 `Instruct-2507` `4/40 (10.0%) / 6/80 (7.5%)`（部分扩量 Drive `runs/s2_teacher_frontier_instruct_partial/` `122/986=12.4%`）；`Thinking-2507` `2048` 仅 `2/40`（`63.75%` 截断）、`4096` 仅 `4/40 (10.0%) / 4/80 (5.0%)` 且耗时 7×（`802.3s`），淘汰且不再切换新教师；
   - 数据集：`runs/arm0_sft_s2/arm0_sft_train.jsonl`（SHA `a5fce011...`，`outcomes_sha256` `fef38e52...`）— **`727` 条 = `655` S1 + `72` `Instruct-2507` Track A `all_fail` 前沿**（`415` env `+54`、`607` task `+72`、`113` heavy `+15`、`102` 错误恢复 `+13`、零 `dropped_5xx`、零 unseen 重叠、`seq_tokens max=10,024`）；
   - 训练与合并：同 `S1` 超参（`bs=1×accum=16, bf16, LoRA r=32/alpha=32, lr=1e-5, 1.2 epochs=56 steps, seed=2026, max_seq_len=24576`；`1,477.9s`，`727/727` 零跳过，`train_loss=0.1921`，`lora_alpha==32`；`gate5b_merge_meta.json` SHA `c042eaea...`，Drive `7.6G`）；
   - 配对 `AWM-Unseen-250`：`runs/s2_sft_awm_unseen_20t_16k/`（`summary.json` SHA `e003e590...`, `manifest.json` `3c88edbc...`, `trajectories.jsonl` `a28b63a8...`, `per_env.json` `90cdf3e5...`；`463.0s`, `n_infra=2`, `dev_shm_leak=0`, Drive `4.5M`）— **`Avg@4 = 20.70%` `[16.10%, 25.50%]`**（4 种子 `20.4% / 19.6% / 21.6% / 21.2%`），相对锁定 Base（`17.40%`）**`+3.30 pp`，95% paired CI `[+1.77 pp, +5.00 pp]`（强统计显著）**，相对 `S1`（`19.20%`）再增 **`+1.50 pp`**（诚实注记：`1.2 epochs` 下 S2 为 `56` 步 vs S1 `50` 步，多 12% 优化步数）。**正式锁定 `S* = runs/arm0_sft_s2/model/merged`** 供全部 RL 臂统一起步。

### 当前 Colab `A100-SXM4-80GB` 实时现场（节点 B 完结态，接手节点 C 直接开跑）
- **硬件与实例指纹**：`host=b819e267a4ca`、`NVIDIA A100-SXM4-80GB (GPU-b5c0d307-7eb1-c5c9-1f76-ffdb4d8524f1, 81,920 MiB)`（**GPU 空闲 `0 MiB`**）、`/` 空余 **`~180 GiB`**、`/dev/shm 0 / 83 GiB`；三隔离 venv 就绪在 `/root/.venvs/{gate5b-verl,gate5b-openenv,gate5b-bfcl}`；Drive 已挂载 `/content/drive/MyDrive/AsyncMCP-RL`；
- **本地核心权重与常驻服务**：
  - `Qwen3-4B-Instruct-2507`（`/content/hf_models/Qwen3-4B-Instruct-2507`，7.6 GiB）
  - 锁定 `S*` 权重：`/content/AsyncMCP-RL-v2/runs/arm0_sft_s2/model/merged`（7.6 GiB，已同步 Drive）
  - 常驻 `awm_env_server.py`（PID `159629`，`127.0.0.1:18900`，`--session-ttl-sec 600`，零泄漏）
- **通用 Watchdog 已就绪**：`scripts/watch_run.py`（已验证用于 `S2-Hybrid` SFT 与配对评测，封装 AWM `/health` + `nvidia-smi` + `/dev/shm` + 每 N 步自动 Drive `rsync` + 异常即退，接手窗口直接套壳使用，无需多轮肉眼轮询）。

### 接手后立即执行清单（节点 C：A100-80GB RL 探针 + 首批 1–2 个 80-step RL 臂，完结即停并更新 HANDOFF）
1. **第一步（节点 C-1）：A100-80GB 前置核验（80-step 前不可省略）**
   - 先用 `scripts/watch_run.py` 跑专门 `2–3 step` `arm0_rl` `colocate_async` + `sync` 对照（模型起点传锁定 `S* = runs/arm0_sft_s2/model/merged`，单卡硬件用 `--hardware colab_1x_a100_80g`（`fsdp2/bf16/offload_policy=false/util=0.55/n_gpus_per_node=1`），核验 `version_span`/`trajectory_spans`/`staleness`、跨版本 `topk_check`/`sc_support_aligned`/`fallback=false`、`d_kl`/`kl_loss`/`rollout_is_eff_sample_size`、`adv_hook` 对齐、零泄漏/死锁）；
   - 跑 80GB 2-step 吞吐探针（`batch_size=4/8/16, mini_batch=4/8/16, rollout.n=8, offload_policy=false, watermark_batches=1.25–1.5, gpu_memory_utilization=0.55–0.65`），选最稳最快配置全臂统一锁入。
2. **第二步（节点 C-2）：80-step 核心 RL 优先级 1（方案 A；`configs/base.yaml` 已默认 `algorithm.filter_groups.enable=false`；注意 `data.val_files` 默认 `runs/awm_unseen_250.jsonl` 若本地不存在会 fail-closed，启动须显式传 `--val-files`，如 `runs/pool_mixed_pure/pool_mixed_292.jsonl` 或先物化 `runs/awm_unseen_250.jsonl`）**
   - 统一从 `S* = runs/arm0_sft_s2/model/merged` 起步，主池 `runs/pool_frontier_1200/pool_frontier_1200.jsonl`，用 `scripts/watch_run.py --sync-every-steps 10` 自动每 10 步 `rsync` checkpoint 至 Drive：
     - `Arm 2b (gvpo_taca, b_max=0.0)` + 完结即跑锁定 `16384/24576` 配对 `AWM-Unseen-250`（`--paired-baseline-dir runs/base_awm_unseen_20t_16k`）；
     - `Arm 2b (group_centered)` + 完结即跑锁定配对 `AWM-Unseen-250`；
   - 跑完这 2 个核心臂与配对评测即停下更新 `HANDOFF.md` 交接下一窗口（节点 D：方案 B DAPO 消融须显式传 `--override algorithm.filter_groups.enable=true --override algorithm.filter_groups.metric=turn_metric` vs `r_task`，及 `b_max=0.20` / `c_hard=0` / `b_exec_enabled=false`；节点 E：`Arm 1` / `Arm 2a` / `Arm 0-RL` + `BFCL v4 Path B` & Finalist $\tau^2$-bench）。

### Qwen3-1.7B × L4 验证阶段记录（2026-12-16，实时）

- **硬件/环境**：NVIDIA L4 `22.03 GiB`（23034 MiB）、52 GiB RAM、`/dev/shm 26G`；`/content/AsyncMCP-RL-v2`（`origin/main`，当前 `141f415`）；三隔离 venv 已建在 `/content/.venvs/{gate5b-verl,gate5b-openenv}`；Drive 已挂载；模型 `/content/hf_models/Qwen3-1.7B`；OpenEnv `/content/OpenEnv`（`be4c714`）；`/content/awm_data`；主池/对照池已复制 `/content/runs/...`；实时 AWM server `awm_env_server.py`（`127.0.0.1:18900`，`--session-ttl-sec 600`）。
- **Qwen3-1.7B 模板**：`apply_chat_template` 需传 `enable_thinking=false` 走非思考模式；通过 `data.apply_chat_template_kwargs={"enable_thinking": false}`（YAML/CLI）传入，`awm_agent_loop._render_once` 与 `eval_base_awm_unseen.py` 已透传；`eval` 配置新增 `apply_chat_template_kwargs: {}`。
- **阶段 S-1（sync 2-step，Base Qwen3-1.7B）已完成**：`runs/qwen17_rl_sync_2step_v2/`（本地 `/content/runs/` 与 Drive 同步），`git_head=141f415`，`rc=0`，wall `399.9s`；Step 1 `149.04s`（含首次 TileLang JIT），Step 2 `63.60s`（gen `12.32s`, update_actor `37.78s`, update_weights `4.41s`），actor peak allocated `6.10 GiB`（总 GPU 观测峰值约 `8.3 GiB / 22 GiB`）。
  - 32 条真实 OpenEnv 轨迹（24 normal + 8 boundary `state_deficient`），`infra_5xx=0`、AWM `explicit_concurrent=32, serialized_fallback=0, reaped_sessions=0`；24 normal 轨迹为 `too_many_tool_calls` 协议失败（未微调 1.7B 的预期基线行为）；`r_task` 经 reward 后 adv_hook 确认全为 `-1.0`（boundary 也由 `compute_score` 正确判 `-1.0`）。
  - `adv_hook`: `gvpo_taca` invoked，`alignment_checked=true`；两步均 `total_groups=2, kept_groups=2, zero_var_groups=2`；`zero_var_groups_with_signal=1`（step1）/`2`（step2），`hard_turn_count=8/16`，`adv_nonzero_frac=0.3757/1.0`，确认零方差组 hard 轮产生 `-c_hard` 梯度（`net_group_adv_mass=-123.75/-321.125`）。
  - `actor_metrics`: `loss_mode=rsc_tis, fallback=false, sc_support_aligned=1.0, sc_support_unknown=0.0, q_mass_mean=1.0, l_norm=512`；32/32 轨迹 `topk_check`：`rank64_neginf_frac=1.0, dup_slot_rows=0, q_mass≈0.9999996~1.0000006, sc_support_aligned=1.0, unaligned_token_count=0`；`rollout_is_eff_sample_size≈0.999`。
  - 归档：Drive `runs/qwen17_rl_sync_2step_v2/`（含 `validation_summary.json`、`_runtime_evidence/`、`manifest.json`、`verl_run.log`）。
- **排错记录（已修复）**：首次 sync 2-step 启动（`runs/qwen17_rl_sync_2step/`，已归档 Drive `runs/qwen17_rl_sync_2step_failed_template/`）在 rollout worker 报 `gate5b fail-closed: data.apply_chat_template_kwargs must be a mapping, got DictConfig`——CLI override 经 OmegaConf 变为 `DictConfig`，`_render_once` 的 `isinstance(dict)` 检查误拒；修复 `141f415` 接受任意 `.items()` mapping 并转普通 dict 后重跑通过。
- **阶段 A-1（`colocate_async` 2-step，Base Qwen3-1.7B）已完成**：`runs/qwen17_rl_async_2step_v1/`（Drive 同步），`git_head=b2bba96`，`rc=0`，wall `318.4s`；Step1 `78.58s`（gen `18.44s`, update_actor `54.84s`, update_weights `4.16s`），Step2 `63.48s`（gen `8.36s`, update_actor `38.10s`, update_weights `5.09s`, save `11.76s`），actor peak `6.10 GiB`。
  - 32 条轨迹（24 normal + 8 boundary `state_deficient`），`infra=0`、AWM `explicit_concurrent=80, serialized_fallback=0`；`adv_hook` 2 个：`gvpo_taca` invoked、`zero_var_groups=2`、`zero_var_groups_with_signal=1→2`、`hard_turn_count=8→16`、`hard_turn_tok_ratio=0.3705→1.0`、`net_group_adv_mass=-123.75→-321.75`；actor `sc_support_aligned≈1.0`、`sc_support_unknown=0`、`fallback=false`、`q_mass=1.0`；32/32 轨迹 `topk_check` 通过。
  - 异步指标诚实记录：`version_span=0`、`trajectory_spans=1`、`trajectory_staleness=0`（2-step 很短，未观察到跨版本 stale 轨迹；需 80-step 验证跨版本 span/staleness）；进程退出后 AWM `active_sessions=16`（async 预取在途会话，依赖 `--session-ttl-sec 600` 或服务端 SIGTERM 清理）。checkpoint 默认保存到仓库 `runs/gate5b_colab_l4/checkpoints/global_step_2`（80-step 将用 `--override trainer.default_local_dir=...` 隔离）。
- **下一步：80-step 主验证（Base Qwen3-1.7B，`arm0_rl` 默认 `gvpo_taca, b_max=0.0, filter_groups.enable=false`）**：使用 `watch_run.py --sync-every-steps 10`，`save_freq=10` 每 10 步 checkpoint 同步 Drive；完成后再更新本记录与最终汇报。

---

## 1. 当前已完成状态（含 Colab 1×L4 真实 GPU / OpenEnv 实证）

### 1.1 代码里程碑（全部已推 `origin/main`）

| 提交 | 模块 | 核心内容 |
| :--- | :--- | :--- |
| `b12a1b6` | M9b | 严格 verified-only Arm0 SFT 桥接与 pool/merge/export 校验 |
| `f19d751` | M7b | Option A 协议错误 fail-closed、严格 tokenizer/logprob/top-k/evidence 对齐、Arm0 生产字段 |
| `abec697` | M10 | 评测配置接线、BFCL 分数解析、配对 bootstrap、eval Option A 对齐 |
| `4feac69` | M8 + 最小 M12 | `boundary_gen.py`、`reward.py`、`awm_env_server.py`（无锁并发 reset、`owned_shm_root`、原子 `/verify_and_close`、`/state_check`）、`env_adapter.py`、纯 stdlib `src/gate5b/tool_env.py` |
| `a22ff4e` | 最小 M11 | `gvpo_taca.py` 默认主控（`b_exec_enabled=true`、`b_max=0.0`、零方差组保留）、`register.py` 严格逐行对齐与 `metrics_out`、`verl/.../trainer_base.py` 4 行 `metrics_out` 透传（已同步 `environment.lock`） |
| `c16020d` | 最小 M12 Loop | `awm_agent_loop.py` 接入 `ensure_async_tool_env`、Track B 走 `astate_check()`、`max_tokens_per_turn=512`、真实计时/`version_span`/`env_metrics` |
| `539f23d` | **Step 0 修复** | `gvpo_taca.py` 惰性导入 `torch`（避免 `gate5b-openenv` venv 启动报缺 `torch`）；`awm_env_server.py` 将 `openenv_dir/envs` 加入 `sys.path` |
| `95c8be0` | **GPU 1-step 修复** | 根 `.gitignore` 锚定 `/models/` `/envs/` `/outputs/` `/checkpoints/`，补全之前被误忽略的内置上游 `verl/verl/workers/engine/{fsdp,megatron}/models/` 与 `verl/tests/{models,special_e2e/envs}/` |
| `ddb1d12` | **Async 2-step 修复** | `scripts/awm_env_server.py` 新增 `--session-ttl-sec`（默认 `600s`）空闲孤儿会话非阻塞回收线程（`GET /health` 报 `reaped_sessions`）与 `SIGTERM` 优雅清理（退出时自动清空空 `owned_shm_root`），并在 Colab 真实 `OpenEnv@be4c714` 验证通过 |
| `d93cd33` | **评测口径与诊断** | `scripts/eval_base_awm_unseen.py` 改为共享 `assistant+obs` 轨迹容器（越界 `observation_over_budget` 回滚），按 `assistant_budget_exhausted` / `observation_over_budget` / `max_turns_reached` / `protocol_error` 拆分统计；`awm_agent_loop.py` 补 `max_turns_reached`、`runner_manifest.py` 写入 `response_budget_scope` |
| **本批次** | **A100 16k 锁定 + 依赖修复** | 经 Colab `A100-SXM4-40GB` 实证 `16384/24576 + offload_policy=false` 稳定零 OOM（峰值仅 `16.73/40 GiB`，稳态 `51.2s/step`），同步升级 `configs/base.yaml`、`configs/eval/awm_unseen.yaml`、`scripts/eval_base_awm_unseen.py`、`configs/arms/arm0_sft.yaml` 至 **`16384/24576`**；修复 `scripts/bootstrap_repro_env.py` 缺失的运行时依赖（`torchdata`/`jinja2`/`openai`/`transformers`/预编译 `v0.10.0` `flash_attn` wheel + live import 校验），并清理全部文档过期口径 |

### 1.2 Colab `1×L4` & `1×A100-SXM4-40GB` 真实 GPU / OpenEnv 已验证证据（全部已 `rsync` 备份至 Drive `/content/drive/MyDrive/AsyncMCP-RL/runs/`）

- **真实硬件与三隔离环境**：`NVIDIA L4 (23034 MiB)`、`12 CPU Xeon 2.20GHz`、`52 GiB RAM`、`/dev/shm 26 GiB`、`ulimit -n 1048576`；`gate5b-verl`（`torch 2.14.0+cu130`, `vllm 0.35.0`, `peft 0.19.1`, `transformers 5.18.0`, `ray 2.55.1`, `flash-attn 2.8.3`, `verl 0.11.0.dev0`, `TransferQueue 0.2.0` (`import transfer_queue`), `httpx 0.29.0`, `aiohttp 3.14.5`）、`gate5b-openenv`（`OpenEnv@be4c714`, `fastapi-mcp 0.4.0`）、`gate5b-bfcl`（`bfcl-eval 2026.3.23`）全部通过 `bootstrap_repro_env.py --check-env`。
- **Step 0 探针 P1–P4 全通**（`runs/step0_probe/summary.json`，SHA256 `2e59147fc5be0b7bc9bbcb443b0e795983bbe06fe8f312912d63eb065998a9d5`）：
  - **P1**：`AWMObservation` 无 `http_status`，但真实 `fastapi-mcp==0.4.0` 对 400/404/500/503 输出精确 `Error calling <tool>. Status code: <n>. Response: ...`，对 422 输出 `Input validation error: ...`；现有窄正则 + `classify_tool_error` 准确区分 `http_4xx/http_404/invalid_args/http_500_app/infra_5xx`，**确认无需在 `awm_env_server.py` 加实例级 HTTP hook**。
  - **P2**：`gate5b-verl` 已有 `httpx==0.29.0` 与 `aiohttp==3.14.5`，`ulimit -n=1048576`，`/dev/shm=26 GiB`。
  - **P3**：1/4/8/16 并发 `/reset` **29/29（100%）** 通过，`explicit_concurrent=29, serialized_fallback=0`，无串目录；耗时：1-conc 冷 `4.70s`、4-conc 热 wall `2.30s`（均 `2.28s`）、8-conc wall `3.30s`（均 `2.61s`）、16-conc wall `4.71s`（均 `4.34s`）；RAM 基座 `~810 MiB` + 每活跃子进程 `~90–93 MiB`（16 并发共 `2326.64 MiB`）；`compute_db_hash` 正常 `2.26ms` / WAL `2.51ms`；全生命周期零目录残留。
  - **P4**：真实 `/content/hf_models/Qwen3-4B-Instruct-2507` tokenizer 通过 `verify_continuous_token_builder(mode="strict")`（12/12 `match`）、通过 `awm_agent_loop.py` 全部 4 种消息形态（`exact_match=true, removed_prefix_token_count=0`）、通过 `train_arm0_sft._encode_row(assistant_only_loss=True)`（201 tokens / 28 labels）。
- **GPU Sync 1-step 全通**（`runs/gpu_sync_1step_fsdp2`；`manifest.json` SHA256 `79872bef14c2a999b47a068d5c945278b5302a9748fd269f6c9f708cb5f0b887`、`verl_run.log` `15522e6872e9efee432c7c980ca370018024cf008c7f85d1e4575135a9cb19d1`、`adv_hook.jsonl` `87c36b0e0421b4760bbf838df6affa60086f50a61a1c8c52bf366e51e89c5170`、`actor_metrics.jsonl` `d6a3643b1a0567595fae4667313f9bad5c1f40b4df8c318bca75257d0941f52d`、`trajectories.jsonl` `2a0656bd6df0ab00f1e71d740ba0284041f6b40232f56e3586db1304fbdbb68c`）：
  - **全量 `Qwen3-4B-Instruct-2507` on `1×L4`**（`arm0_rl`, `strategy=fsdp2 + offload_policy=true + model_dtype=bf16 + lora.merge=true + gpu_memory_utilization=0.65`, `batch_size=4, mini_batch=4, n=4, filter_groups.enable=false`）：`rc=0`，`timing_s/step=235.2s`（含首次 TileLang JIT），峰值 VRAM FSDP2 `6.36/7.01 GB`、vLLM `13.44 GB`，零 OOM；16/16 `topk_check` `rank64_neginf_frac=1.0, q_mass=1.000000, unaligned=0`；`rsc_tis` `sc_support_aligned=1.0, sc_support_unknown=0.0, fallback=false, l_norm=512.0, grad_norm=0.03442`；原生 TIS `rollout_is_mean=1.00096, rollout_is_eff_sample_size=0.99755`；`adv_hook` `alignment_checked=True, hard_turn_tok_ratio=0.2843, zero_var_groups=3/4`（2 组含 `hard` 信号）；`budget_truncation=0/16`、`infra_leak_count=0`、`/dev/shm` 零残留。
- **GPU Async 2-step 全通**（`runs/gpu_async_2step_fsdp2`；`manifest.json` SHA256 `b66057daa041a3e682e2e2f978c185f6d5dbf1873d208b26bd53e61a3b8790ff`、`verl_run.log` `d8afbd943b68c94ff473787bf197a96699ddffc362b5619d46b76b0026f3738f`、`adv_hook.jsonl` `e20672da881a2c8f3c233c7eff3ae264c3fb91545e4c36f9ff0700b300f4db62`、`actor_metrics.jsonl` `cb967a892726d623f288510a01dea704ebbd15dca53349e0e243689e5397aca4`、`trajectories.jsonl` `e8404fc16ac4534cf5fe1e2db294558c940607e1f73f7a61a6b41cf97eb50a5c`）：
  - `trainer_mode=colocate_async, watermark_batches=1, steps=2`（同 FSDP2 配方）：`rc=0`，Step 1 `162.5s`（`gen=29.0s, update_actor=120.1s, update_weights=13.1s`）、Step 2 `169.3s`（`gen=46.7s, update_actor=109.5s, update_weights=13.0s`），峰值 VRAM FSDP2 `6.48/7.18 GB`、vLLM `15.80 GB`，零 OOM/零死锁；34/34 `topk_check` `rank64_neginf=1.0, q_mass=1.000000, max_unaligned=0, infra_leak_count=0, budget_truncation=0/34`、`env_metrics` 34/34 完整（`max_queue_wait_ms=0.633ms`）；实测跨版本轨迹：Step 2 共 6 条 `version_span=1`、`trajectory_spans/mean=1.25, max=2`、`trajectory_staleness_worst/max=1`、`critic/score/max=1.0`（Track A 真实 verifier 通过）、`rollout_is_eff_sample_size=0.99799`、`sc_support_aligned=1.0`。
  - **关键发现（已修 `ddb1d12`）**：`colocate_async` 退出时 Ray 强杀在途 `AgentLoopWorkerTQ` 遗留 14 个孤儿会话，现已通过 `--session-ttl-sec` + `SIGTERM` 清理闭环。
  - **Linux 冻结 CSV 换行注记**：Git 检出 `data/frozen/*.csv` 为 LF，而 `EXPECTED_SHA256.txt` 对应原始 CRLF 字节（Drive `artifacts/awm_*.csv` 保留原字节）；Linux/Colab 侧请拷贝 Drive `artifacts/awm_*.csv` 至 `/content/frozen_csv/` 并显式传 `--train-csv`/`--unseen-csv`，不触碰 `data/frozen/`。
- **Stage 2 20-step Pilot 全通（`runs/pilot_20step_n8_fsdp2`，已备份至 Drive）**：
  - 证据 SHA256：`pilot_summary.json` `20954d1cbf7a50052d5bdd800138ab2954683dd4f49ab1c5eac7a5c32960bba8`、`manifest.json` `0ed28e20f1b9a1c55f8b47c8362843c7143eb6f8c0bb31b6ec793a23243d0ce7`、`verl_run.log` `b4dc912b4088e5af3310f52c85964eafa2d7df2ca54813aabcc2bf4ffceaf12e`、`adv_hook.jsonl` `a16df353db3c7bd3151058d0b8d3625ea8cf471e14e080e6ed3906a38c8136c6`、`actor_metrics.jsonl` `df62188c155024d81181eeb235cbb84e362d60a18523bb892605a2fb2e0e4f1c`、`trajectories.jsonl` `18dc7c51cc111dfe5cf57af78c9d7689a0186dae8d26e0553cba2aaedaac2dfb`。
  - 配置：全量 `Qwen3-4B-Instruct-2507` on `1×L4`（`arm0_rl`, `colocate_async`, `watermark_batches=1`, `fsdp2 + bf16 + offload_policy=true + util=0.65`, `batch_size=2, mini_batch=2, rollout.n=8`, `filter_groups.enable=false`, `steps=20`, 128 题真实未筛选混合池 `sha256=a80acdf5...`）；`rc=0`，总耗时 `52m28s`（均 `156.9s/step`，`gen=31.5s, update_actor=111.8s, update_weights=12.1s`），326/326 `topk_check` `rank64_neginf=1.0, q_mass=1.000000, max_unaligned=0`，`sc_support_aligned>=0.99999994, sc_support_unknown=0.0, fallback=false`，`rollout_is_eff_sample_size` 均 `0.9972`，`kl` 均 `0.00197`，`grad_norm` 均 `0.0242`（最大 `0.1270`），`infra_5xx=0/326 (0.0%)`，跨版本异步轨迹 `version_span=0/1/2` 分别为 `219/95/12`（`trajectory_spans/mean=1.3719`）。
  - **4 项拍板指标实测结论**：
    1. **`budget_truncation` 率（历史 `1×L4` `max_turns=8 / max_response_length=2048` 口径）**：总计 `5.52%`（18/326；Track A `5.63%` 16/284，Track B `4.76%` 2/42），`response_len` 均 `778.5` / p50 `529` / p90 `1786` / max `2048`，`tool_calls/traj` 均 `2.50`。随后面向长程多轮任务（AWM 20 轮 / BFCL v4 / $\tau^2$-bench）升级至 `DEC-018`（`max_turns=20` + `16384/24576` 容器，已在下方 A100 40GB 实证通过），保持 `max_tool_response_length=1200` 字符与 `loss_scale_factor=512` 不缩减。
    2. **Server 并发**：`explicit_concurrent=336, serialized_fallback=0, infra_5xx=0%`，`env_metrics.queue_wait_ms_max` p50 `0.008ms` / p95 `0.021ms` / max `7.236ms`，`tool_calls` 均 `0.565s/traj` 对比 `generate_sequences` `123.54s/traj` → 单进程 + TTL reaper 远未饱和，**不做多进程 N 端口分片或异步 httpx 改写**。
    3. **`0/8` 零方差组与 GVPO-TACA 恢复率**（40 个 `n=8` 训练组，Track A 35 / Track B 5）：`0/8` 全失败 **`75.0%`（30/40）**（Track A `29/35`, Track B `1/5`），`8/8` 全通过 `15.0%`（6/40），混合 `var>0` 仅 `10.0%`（4/40）；Track A 通过率 `15.36%`（43/280），Track B 合规拒答率 `47.50%`（19/40）。**在 30 个 `0/8` 全失败组中，`14/30（46.67%）` 含 `hard` 轮并由 GVPO-TACA 恢复出非零梯度**（有效学习组从纯 Dr.GRPO 的 `4/40` 增至 `18/40` = **`4.5×`**；`8/8` 全通过组 `0/6` 含 `hard` 轮）；`adv/hard_turn_tok_ratio` 均 `0.1065`、`adv/exec_recovered_turn_ratio` 均 `0.0762`、`adv/mean_group_A_token` 均 `+0.0073`、`adv/net_group_adv_mass` 均 `-81.33`。→ **证实正式训练应启用真实筛选池（实际产出为 `pool_frontier_1200` 主池 / `pool_mixed_292` 对照池，`DEC-021`）并优先做 `gvpo_taca` vs `group_centered` 及 `filter_groups.metric=turn_metric` 对照；诚实口径：默认 `gvpo_taca + b_max=0.0` 检验确定性 `hard`/`exec` 轮级重加权 + 零方差组恢复，`b_max=0.20`/`c_hard=0`/`b_exec_enabled=false` 为消融**。
    4. **离线 GiGPO 状态锚点率**：在 326 轨迹（162 条改库轨迹、165 次非初始工具调用、134 个独立 `(prompt_id, db_hash_before)` 锚点，排除 `init_db_hash`、不含 `turn_idx`）上，被 `>=2` 轨迹重访的锚点数为 **`0/134`（`nontrivial_anchor_rate = 0.0% << 15%`）** → **正式归档为负结论，不实现 GiGPO 主线**。

- **Colab `A100-SXM4-40GB` 实证（`40960 MiB` VRAM, `12 CPU`, `83 GiB RAM`, `/dev/shm 41 GiB`，均已备份 Drive `/content/drive/MyDrive/AsyncMCP-RL/runs/`）**：
  - **A100 `16384/24576 + offload_policy=false` 2-step `colocate_async` 摸底全通（`runs/a100_probe_16k_nooffload`）**：
    - 证据 SHA256：`manifest.json` `c52a4dcc55ae1063c873028cdab6fbb4488c2b135eeb5ceaa45e27146a6251d9`、`verl_run.log` `1e729bb4583a04f58c04ae80b0a18ff6c245c225d45f259180f0d519457783db`、`adv_hook.jsonl` `1e08275944871eac5627922f1f7d758b80125c9fd75f5f65f1b4959efd759736`、`actor_metrics.jsonl` `916d48e594fccab14e582748345b22240d895619a7c11162c9dfa26d787df266`、`trajectories.jsonl` `bda9bf826ea5a42a1471948b879260a717ae447744755c9a7d676583371f360f`。
    - 配置：全量 `Qwen3-4B-Instruct-2507` + `lora.merge=true`，`colocate_async`, `watermark_batches=1`, `strategy=fsdp2 + fsdp_config.strategy=fsdp2 + model_dtype=bf16 + offload_policy=false + gpu_memory_utilization=0.55`, **`max_prompt_length=8192, max_response_length=16384, max_model_len=24576, ppo_max_token_len_per_gpu=24576, max_assistant_turns=20`**, `batch_size=4, mini_batch=4, rollout.n=4, steps=2`。
    - 实测结果：`rc=0`、**零 OOM**；Step 1（含首次 TileLang JIT）`139.23s`（`gen=22.39s, update_actor=102.43s, update_weights=13.90s`），峰值 VRAM `15.52 GB alloc / 16.63 GB reserved`；**Step 2（稳态）`51.22s/step`**（较 L4 的 `156.9s` 提速 **3.1×**，`gen=10.45s, update_actor=27.61s` 提速 **4.1×**, `update_weights=12.96s`），峰值 VRAM 仅 **`15.87 GB alloc / 16.73 GB reserved`**（`<42%` of 40 GB，留有 ~23 GiB 富余）、CPU RAM `28.75 / 83 GiB`、`sc_support_aligned=1.0`、`rollout_is_eff_sample_size=0.99847`。→ **正式锁定 `16384/24576` 为默认训练与评测预算，A100 40GB 永久关闭 `offload_policy`**。
  - **锁定口径 Base `AWM-Unseen-250`（`runs/base_awm_unseen_20t_16k`，`16384/24576` 最终配对基线，A100-SXM4-80GB 实证，已备份 Drive）**：
    - 证据 SHA256：`summary.json` `d72e55713a6f471d4b471f31703e117ded82e1018a8e6b3e332a8da42ec75613`、`manifest.json` `127fc9d860f8474e0dbc95fb852a303ed2fbb4791773da85cd37dcfdbb50c7bc`、`per_env.json` `b7a82a396f7ea2b2302ee123dffca7202b413082a7f79dab1214c20d507f8dc4`、`per_task.json` `ea1d8cd1ea0a5ecf66bbff46c2135ef5ea842134f8e0f6c319f0ff20f8444e3e`、`per_seed.jsonl` `95b67e63f9fb1b749afe25977c287fd29d15b7c30f963b21b1d6651b7cc0bfab`、`trajectories.jsonl` `19f343168959d553da0027688f28dd42867526dbf202db58b26376fa6cb6f486`。
    - 独立 vLLM（`--max-model-len 24576 --gpu-memory-utilization 0.90 --dtype bfloat16 --enable-prefix-caching`，`concurrency=48`）1,000 轨迹总耗时仅 **`406.8s`（6.78 分钟，prefix cache 命中 `94.9%`，KV cache 峰值仅 `16.4%`）**，`n_infra_errors=0`，`dev_shm_leak=0`。
    - 得分：**`Avg@4 = 17.40%`**（`strict == valid_only == 0.174`，env-equal `17.34%`，95% 80-env cluster ratio bootstrap CI **`[13.13%, 21.81%]`**；per-seed `16.4% / 17.6% / 16.8% / 18.8%`）；`K=4` 任务分布：`0/4: 193 (77.2%)`、`1..3/4 (mixed): 25 (10.0%)`、`4/4: 32 (12.8%)`。
    - 截断拆分（`shared_assistant_plus_observation`）：`assistant_budget_exhausted=0`、`observation_over_budget=0`、`max_turns_reached=1/1000 (0.1%)`、`protocol_error=179/1000 (17.9%)`；174 条成功轨迹 `response_tokens` p90 `2186` / p95 `2897` / max `4245`，turns p90 `8` / p95 `10` / max `19`。后续所有训练臂统一以此目录作为 `--paired-baseline-dir`。
  - **Arm 0 SFT `S1`（Self-RFT，655 条精选，A100-80GB 实证，已备份 Drive）**：
    - 数据集：`runs/arm0_sft/arm0_sft_train.jsonl`（SHA256 `aff8df6e0e832030bd353e8372cfb693f56eedd4b2512ebb8a15d97fc7fd3eec`，关联 `outcomes_sha256` `fef38e52...`），`655` 条（`354 mixed [54.0%] + 301 all_pass [46.0%] == 655`，零 `dropped_5xx`，`535` 任务、`361` 环境、`98` heavy、`89` 条结构化错误恢复、`seq_tokens` max `10,024`）。
    - 训练与合并：`bs=1×grad_accum=16 (eff_bs=16)`、`bf16`、`max_seq_len=24576`、`LoRA r=32/alpha=32`、`50/50` steps（`1.22` epochs、`1,251s`、峰值 VRAM `32.0/81.9 GiB`、`655/655` 零跳过 `assistant_only_loss=true`），`loss: 0.1824 → 0.1523`、`train_loss=0.1719`；merged 权重核验 `lora_alpha==32, r==32, merged_export==true`（`gate5b_merge_meta.json` SHA256 `59df3a6a997077b489a35d764ee2d4f38cf0a707d982723238ab4ef7a8baf9e4`，`arm0_sft_train.log` SHA256 `456c1d4b...`）。
    - **锁定 `16384/24576` 配对 `AWM-Unseen-250`（`runs/s1_sft_awm_unseen_20t_16k`，已备份 Drive）**：`summary.json` SHA256 `33b350a99b6bba29b3ed840cb231d17763fd1dfcd65690c45336873c5f031c62`、`manifest.json` `1c9be6e02175a49798a7abc930eaccbbd8cd71141a9ebbc311f8ebc3226e8ee4`、`trajectories.jsonl` `b3fe77eb1852e5f26ab3d0f2f447b699c6d6960cf4a69de501eb19faa2ec937e`；`452.4s`，`dev_shm_leak=0`，`n_infra_errors=3/1000`（`b2b_saas_4:1` 与 `practice_management_4:5` ×2，strict 均计 0）。
    - **配对得分**：**`Avg@4 = 19.20%`**（`strict=19.20%`, `valid_only=19.26%`, env-equal `19.17%`, 95% CI `[14.68%, 23.83%]`；4 种子 `20.0% / 19.6% / 17.6% / 19.6%` 全部高于 Base）；相对锁定 Base `17.40%` 的 **80-env paired cluster ratio bootstrap = `+1.80 pp`，95% CI `[+0.40 pp, +3.31 pp]`（统计显著）**；任务分布 `0/4: 189, mixed: 23, 4/4: 38`（`4/4` 较 Base `32→38`）；`assistant/obs_trunc=0`、`max_turns_reached=2/1000`；`protocol_error` 从 `17.9% → 15.2%`（`too_many_tool_calls 168→147`、`parse_error 5→2`、`unmatched_tags 6→3`、`finish_reason=length 8→3`）。永久保留 `runs/arm0_sft/` 作为固定 `S1` 基线。
  - **过渡口径 Base `AWM-Unseen-250`（`runs/base_awm_unseen_20t`，`d93cd33` `8192/16384` 历史归档）**：
    - 证据 SHA256：`summary.json` `de9a9d10aaa1dfae0c2693eb5a455988a8c153da06491af066d017d8d06c0158`、`manifest.json` `463824e706ff616ba664fff6ff64a58e24adb8ff09945b86d344c06e3cf70527`。
    - 独立 vLLM（`max_model_len=16384, gpu_memory_utilization=0.88, concurrency=32`）`435.0s`，`Avg@4 = 18.20%` `[13.91%, 22.61%]`（`n_infra_errors=1/1000`, `protocol_error=17.6%`, `assistant/obs_trunc=0`）；已被上方锁定 `16384/24576` 基线取代。
  - **真实 Qwen3 tokenizer 评测/训练计数偏差实测（诚实口径）**：对比 `verl.utils.tokenizer.continuous_token.ContinuousTokenBuilder` 与 `eval_base_awm_unseen.py`（rendered prompt delta + `completion_tokens`）：`INIT` 精确一致（`261 == 261`），此后每工具轮 eval 计数比训练多 **`+1 token/turn`**（2–20 轮累计偏严 +2～+20 tokens，源于重渲染 `<tool_call>` JSON `sort_keys=True` 边界分词差异），因此评测容器与训练容器**工程同口径但非 bit-exact**（评测略偏严，文档不夸大为 strict aligned）。
- **Colab 启动依赖踩坑记录（已全部固化进 `scripts/bootstrap_repro_env.py`，避免新环境再犯）**：
  1. `gate5b-openenv` 缺 `openai` / `websockets`（`OpenEnv@be4c714` `--no-deps` 安装漏拉 `llm_client` 依赖）→ 已固化至 `render_install_commands()`；
  2. `gate5b-openenv` 缺 `transformers==5.18.0` 与 `jinja2`（导致 `eval_base_awm_unseen.py` 的 `apply_chat_template` 报 `requires jinja2` 且 1000 条全成 infra 错）→ 已固化并加 live import 校验；
  3. `gate5b-verl` 缺 `torchdata` / `einops` / `pyzmq` / `codetiming` / `wandb` / `tensorboard` / `tilelang`（`verl` `--no-deps` 安装漏拉 `TaskRunnerV1` 运行时依赖）→ 已全部补齐至 `render_install_commands()`；
  4. `gate5b-verl` `flash_attn` 预编译轮子 tag 变更（旧脚本 `v0.7.12` 404 且无 `set -e` 静默跳过）→ 已锁定实测可用的 `v0.10.0` URL（`flash_attn-2.8.3+cu130torch2.14-cp312-cp312-linux_x86_64.whl`）并加 `import flash_attn` 强校验。

- **Drive 已有真实 Base W0 基线评测（已通过 `orca drive` 核验 `MANIFEST.sha256` 精确匹配）**：
  - 归档目录：`MyDrive/AsyncMCP-RL/baseline_eval_base_w0/2026-12-15_0050/`（`awm_unseen_250.csv` SHA256 `546c4634...` 精确匹配冻结集）。
  - **BFCL v4 Path B（Run 1，20 类离线，共 4,906 题）**：`bfcl_runs/run1/summary_scores.json`（SHA256 `a16515ac48421f986044d9c046b1ab395e9e07bb21fea6c13aa7636bc1d9ea9c`）、`false_refusal.json`（SHA256 `4b272ec83a695cd30ba030b9ad01febe845d0d339b28ff19621b9af586c89576`）。Raw accuracy（非官方 weighted Overall）：20 类总计 `66.55% (3265/4906)`；Non-Live `89.50%`、Live `78.32%`、Hallucination `82.83%`、Multi-Turn `21.75% (174/800)`、Memory `18.06% (84/465)`；可直接复用作为 Base W0 BFCL 基线。
  - **AWM-Unseen-250（Base W0，`Avg@4`，1,000 轨迹，`n_infra_errors=0`, `dev_shm_leak=0`）**：`awm_runs/base_avg4/summary.json`（SHA256 `e8edda215d878f36b2ec89a3de05462b97f7a59a696c18155ad28871ab4a0e8b`）、`manifest.json`（SHA256 `f71ccbb9278fd30dde874d83a7b60f3fb6f89b2fda1361fe12f9953652d53226`）。Task-weighted `Avg@4 = 21.60%`（95% cluster-ratio bootstrap CI `[16.21%, 27.35%]`，每种子 `21.6% / 20.0% / 21.6% / 23.2%`）。**口径注记**：该历史基线使用 `max_turns=6` 与旧版 `eval_base_awm_unseen.py`（SHA `a6d69a4d...`）；按 `PROTOCOL.md` 公平对比硬底线与 `DEC-018`，正式横向对比 `max_turns=20` 新脚本时需在 A100 上用当前脚本补跑一次 `max_turns=20` Base（约 10–15 分钟）以做严格配对 bootstrap。

### 1.3 尚未验证（禁止提前宣称）
- A100-80GB 专门 `2–3 step` `arm0_rl` `colocate_async` + `sync` 机制核验与 `batch=4/8/16` 吞吐探针；
- 80-step 正式 RL 训练（从锁定 `S* = runs/arm0_sft_s2/model/merged` 起步）与核心消融（`gvpo_taca` vs `group_centered`、`turn_metric` vs `r_task`、`b_max=0.20`、`Arm 1/2a/2b/0-RL`）及配对 `AWM-Unseen-250` / `BFCL` / $\tau^2$-bench 对比；
- `4×RTX 4090` 多卡吞吐实测。

---

## 2. 接下来推进路线（已按 Step 0 / 1-step / 2-step / 20-step Pilot + `DEC-018` 更新）

> 所有实验目录写到 `runs/<run_id>/` 并定期 `rsync` 回 Google Drive `/content/drive/MyDrive/AsyncMCP-RL/runs/`（完整 Drive 资产登记与挂载命令见 [README.md](README.md)）。

### 阶段 0、阶段 1 & 阶段 2（已完成 ✅）
- Step 0 探针（P1–P4）、Colab `1×L4` 全量 4B Sync 1-step / Async 2-step 与 Stage 2 20-step `n=8` Pilot 已全部通过并归档至 Drive；Drive 已有 Base W0 BFCL/AWM 基线已核验登记（`DEC-017`）。
- **已拍板的实证工程/超参结论**：
  - **硬件分层与证据边界（`DEC-015`）**：`1×A100-SXM4-40GB` 已实证 `16384/24576 + fsdp2 bf16 offload_policy=false` 2-step 零 OOM（峰值 `16.73/40 GiB`，稳态 `51.2s/step`）；当前主力 **`1×A100-SXM4-80GB`** 已实证独立 vLLM `util=0.90` 锁定 Base 评测（`concurrency=48`, `406.8s`, KV 峰值 `16.4%`）与高并发 Screening（`concurrency=96, in_flight=48`, GPU 100%, `2.3–2.4 traj/s`, KV `40–54%`）；80GB 正式 RL 吞吐须经实际 2-step 探针（`batch_size=4/8/16, rollout.n=8, watermark_batches=1.25–1.5, offload_policy=false` + 跨版本异步 `version_span`/staleness 与 RSC/TIS 支持集对齐核验）实测锁入，不以 40GB 数字冒充 80GB，也不以单卡冒充 `4×RTX 4090` 多卡扩展性；`1×L4 (23 GiB)` 仅作备选（需 `offload_policy=true`）。
  - **Screening 产量、SFT 精选与 `filter_groups` 匹配方案（`DEC-020` / `DEC-021` / `DEC-022` / `DEC-023`）**：① 已完成 `base_awm_unseen_20t_16k` `protocol_error` 全量分解（`93.85%` 为 `too_many_tool_calls > 1`，512 截断仅 `0.80%`，保持锁定基线 `17.40%` 不变）；② 完整 `3,000` 候选（`12,000` 轨迹，`screening_run_manifest.json` SHA256 `89c744ad...`）实测 Track A `mixed=9.74% (244/2505)`，已产出并备份 Drive 两份诚实命名核验池：**正式 80-step 主池 `runs/pool_frontier_1200/pool_frontier_1200.jsonl`**（SHA256 `b4a7bf62...`；`1,200` 题 = `1,002` normal + `198` boundary 精确 `66/66/66`，`0% all_pass`/`0% dropped_5xx`，`721` 环境，`202` heavy `16.83%`）与**严格 mixed-only 对照/辅助池 `runs/pool_mixed_pure/pool_mixed_292.jsonl`**（SHA256 `b6ad357d...`；`292` 题，不替代主池）；③ Arm 0 SFT 启用 `outcomes.jsonl` 关联（写 `outcomes_sha256`、`--exclude-dropped-5xx`、`all_pass≤1, mixed≤2`）+ 确定性结构质量排序（结构化 JSON 错误恢复、过滤 `dup_tool_calls>2`、显式 `≤24576` token 预滤）；④ 第一优先级主对比采用方案 A（在 `pool_frontier_1200` 上设 `filter_groups.enable=false` 保护 GVPO-TACA `0/8` 零方差组恢复机制），第二优先级做方案 B DAPO 消融（`turn_metric` vs `r_task`）与 `b_max=0.20`。
  - **长程多轮预算与三分离原则（`DEC-018`，已实证锁定）**：① `max_assistant_turns=20` 是上限不是均值；② 训练 `data.max_response_length=16384`（`max_model_len=24576`）与评测 `max_response_tokens=16384`（`max_context=24576`）采用统一共享轨迹容器（`assistant + tool observation`，`manifest.json` 写明 `response_budget_scope=shared_assistant_plus_observation`，单轮 `max_tokens_per_turn=512`，实测 eval 计数比训练偏严 `+1 tok/turn`），按 `assistant_budget_exhausted`、`observation_over_budget`、`max_turns_reached` 与成功轨迹分位拆分统计，保持 `max_tool_response_length=1200` 字符与 `loss_scale_factor=512`；③ 下游 `BFCL v4` 与 $\tau^2$-bench 各自使用官方 step/context 预算，不混用。`arm0_sft.yaml` 同步 `max_seq_len=24576`。
  - 环境服务：维持单进程 `awm_env_server.py` + `--session-ttl-sec 600` + `SIGTERM`（`queue_wait_ms` p95 `0.021ms`，零 5xx），不做多进程分片。
  - 信用分配：**否决 GiGPO**（`nontrivial_anchor_rate=0.0%`），坚持 **GVPO-TACA** 主线（`0/8` 组恢复 `46.7%`，有效组 `4.5×`）。
  - 数据池与组过滤：未筛选 Track A `0/8` 高达 `82.9%`，正式 80-step 使用经真实 screening 构建的高多样性主池 `runs/pool_frontier_1200/pool_frontier_1200.jsonl`（SHA `b4a7bf62...`；另留存严格 mixed-only 对照池 `runs/pool_mixed_pure/pool_mixed_292.jsonl` SHA `b6ad357d...`），主对比采用方案 A（`filter_groups.enable=false`），消融采用方案 B（`turn_metric` vs `r_task`）。

### 阶段 3：Colab `A100-SXM4-40GB` 高效执行清单（按顺序连续推进）
> **运行纪律**：启动任意训练或评测后，**严禁提前长休眠**——必须实时盯到 vLLM / FSDP2 完整拉起且观测到真实数据流动（`AWM_HEALTH` reset 增长、轨迹产出、GPU 利用率上升）后，才允许进入低频巡检；每步产物完成后立即 `rsync` 回 Drive。

1. **同步代码 + 锁定口径 Base `AWM-Unseen-250` 复测（已完成 ✅，406.8s）**：
   - 已在 Colab `A100-SXM4-80GB` 同步 `11d7147` 并以独立 vLLM（`--max-model-len 24576 --gpu-memory-utilization 0.90 --dtype bfloat16 --enable-prefix-caching`）+ `--concurrency 48` 完成 `runs/base_awm_unseen_20t_16k`（`Avg@4=17.40%` `[13.13%, 21.81%]`，`infra=0`，`dev_shm_leak=0`，已备份 Drive；BFCL Base 直接复用 Drive Run 1 `66.55%`）。
2. **高并发 Screening 构建 `pool_frontier_1200` + `pool_mixed_292` + 提取精选 `S1` SFT 数据集（已完成 ✅，5351.5s）**：
   - 在 A100-80GB 上复用独立 vLLM（`util=0.90`）以 `concurrency=96, in_flight=48` 完成 3,000 候选（`12,000` 条 `OpenEnv@be4c714` 轨迹，`screening_run_manifest.json` SHA `89c744ad...`，`explicit_concurrent=11,716 / serialized_fallback=0 / reaped=0`）；
   - 已产出并备份 Drive：**主池 `runs/pool_frontier_1200/pool_frontier_1200.jsonl`**（SHA `b4a7bf62...`；`1,200` 题 / `721` env / `0% all_pass` / `16.5%` `66/66/66` boundary / `202` heavy）、**严格 mixed 对照池 `runs/pool_mixed_pure/pool_mixed_292.jsonl`**（SHA `b6ad357d...`；`292` 题，不替代主池），以及零 `dropped_5xx` 精选 `S1` SFT 数据集 **`runs/arm0_sft/arm0_sft_train.jsonl`**（`655` 条 = `354 mixed + 301 all_pass`，SHA `aff8df6e...`，`89` 条结构化错误恢复，`seq_tokens` max `10,024`）。
3. **Arm 0 SFT 双轨：`S1`（已完成 ✅）与 `S2-Hybrid`（已完成并锁定 `S*`，`DEC-024`/`DEC-025`）**：
   - **`S1`（已完成 ✅）**：A100-80GB `train_arm0_sft.py`（`50/50`, `1,251s`, `32.0 GiB`, `loss 0.1824→0.1523`, `lora_alpha==32`）+ 锁定 `16384/24576` 配对 `AWM-Unseen-250`（`runs/s1_sft_awm_unseen_20t_16k`, SHA `33b350a9...`）实测 **`Avg@4=19.20%`（相对 Base `17.40%` 净增 `+1.80 pp`, 95% paired CI `[+0.40 pp, +3.31 pp]` 统计显著，`protocol_error 17.9%→15.2%`）**；全部产物已备份 Drive 并永久保留；
   - **`S2-Hybrid`（已完成 ✅，锁定唯一 `S* = runs/arm0_sft_s2/model/merged`）**：教师 `Instruct-2507` 40 题 pilot `4/40=10.0%`（扩量 `122/986=12.4%`）；`Thinking-2507` 同 40 题 `2048` 仅 `2/40`（`63.75%` 截断）、`4096` 仅 `4/40=10.0%` / `4/80=5.0%` 且 `802.3s`（7×），已淘汰不再切换；`727` 条（655 S1 + 72 纯 Instruct 前沿）同超参 `56` 步 `1,477.9s`、`727/727` 零跳过、`train_loss=0.1921`、`lora_alpha==32`，锁定配对 `AWM-Unseen-250`（`runs/s2_sft_awm_unseen_20t_16k`, summary SHA `e003e590...`）**`Avg@4=20.70%` `[16.10%, 25.50%]`（相对 Base `+3.30 pp [+1.77, +5.00]` 强统计显著，相对 S1 `+1.50 pp`）**，全部产物已备份 Drive。
   - **审计修复（节点 C 前已落地）**：`configs/base.yaml` 默认 `filter_groups.enable=false` + `data.train_files=runs/pool_frontier_1200/pool_frontier_1200.jsonl` + `loss_scale_factor=512` 固定；新增 `configs/hardware/colab_1x_a100_80g.yaml`；Arm1/2a/2b 默认 `init_model_path=runs/arm0_sft_s2/model/merged`；manifest 显式记录关键字段与 `zero_var_groups_filtered_by_r_task` WARNING 标记；`turn_metric` 编码 `hard`+`exec`；统一 `truncate_obs_text` 1200 字符；`eval_base_awm_unseen.py` 新增 `n_non_protocol_error_rows`/`non_protocol_error_pass_rate`；SFT `<|im_end|>` 标签修复与 `bs=1×accum=16, bf16` 默认（仅对后续新 SFT 生效）；screening/teacher resume infra 重试；`watch_run.py` 默认 `--gpu-idle-timeout 600s`。
4. **80-step 核心 RL 消融与主矩阵（最大化 A100-80GB 吞吐，`DEC-023`）**：
   - 先在 A100-80GB 上跑专门 `2–3 step` `arm0_rl` `colocate_async` + `sync` 对照（核验 `version_span` / `trajectory_spans` / `staleness` / `topk_check` / `sc_support_aligned` / `fallback=false` / `d_kl` / `rollout_is_eff_sample_size` / `adv_hook` 对齐 / 零泄漏）与 `batch_size=4/8/16, rollout.n=8, offload_policy=false, watermark_batches=1.25–1.5` 2-step 吞吐探针，选最稳最快配置全臂统一锁入；每 10 步存 checkpoint（`save_freq=10`）并同步 Drive；
   - **第一优先级（方案 A 核心算法证明，在 `runs/pool_frontier_1200/pool_frontier_1200.jsonl` 上设 `filter_groups.enable=false`）**：`Arm 2b (gvpo_taca, b_max=0.0)` vs `Arm 2b (group_centered)`，同步监控 `66.5% all_fail` 带来的 `zero_var_groups` / `zero_var_groups_with_signal` / `adv/net_group_adv_mass` / `hard_turn` 比例；
   - **第二优先级（方案 B DAPO 消融 + 关键超参）**：同池同硬件显式覆盖 `filter_groups.enable=true`，对照 `metric=turn_metric` vs `metric=r_task`，以及消融 `b_max=0.20`（TACA `b_x_z` 投影）、`c_hard=0`、`b_exec_enabled=false`；默认 `gvpo_taca + b_max=0.0` 的诚实口径是确定性 `hard`/`exec` 轮级重加权 + 零方差组恢复；每步监控 `all_pass` / `0-pass` 组占比侦测池老化；
   - **第三优先级（主矩阵对比）**：`Arm 1 (ppo_clip)`、`Arm 2a (sfc_kl)`、`Arm 0-RL`；
   - **Finalist 收口评测**：每臂完结即跑 `AWM-Unseen-250`（`16384/24576`，80-env paired cluster ratio bootstrap）+ `BFCL v4 Path B`（重点盯 `multi_turn_800` 正迁移与 `parallel`/`parallel_multiple` 防退化，finalist 3 次均值）+ **$\tau^2$-bench** OOD 泛化评测。

---

## 3. 有意延后的周边项（按 Pilot 数据决定是否落地）
- `scripts/eval_fault_boundary.py` 精简正式版（8–10 场景、含 `real_openenv`、写 `manifest.json`）
- `scripts/eval_base_awm_unseen.py` 接入 `ToolEnv`（obs 文本 1200 字符截断已通过 `gate5b.tool_env.truncate_obs_text` 与训练/服务端统一）
- server 直方图版 `GET /metrics`、`/cancel`、`request_id`（轻量 TTL reaper + `SIGTERM` 已因 2-step 实证提前落地于 `ddb1d12`）
- `verl/verl/trainer/ppo/score_centering.py` 改动与重复 `tis_ess`（已实证复用原生 `actor/rollout_is_eff_sample_size` 正常）
- 多进程 N 端口 server 启动器、M3 `gate5b -> asyncmcp_rl` 重命名、`DESIGN_v3.md`
