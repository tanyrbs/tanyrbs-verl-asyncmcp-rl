# Handoff（当前状态与实验推进手册）

> 更新日期：2026-12-16｜基准分支：`master`（远端 `origin/main`）｜最近代码提交：**`c16020d`**（已 push）
> 仓库：`https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git`（单仓库：根目录为项目代码，`verl/` 为内置固定源码，无 patch 文件）。
> 必读：`PROTOCOL.md`（硬底线与默认方案）、`DECISIONS.md`（已生效与数据驱动决策）、`DESIGN_v2.md`（配置字段与架构详情）。`DESIGN_v1.md` 与 `SFT_RL_DESIGN_v1.md` 为冻结历史快照。

---

## 1. 当前已完成状态（全部仅 CPU / Mock 验证）

**“最小 3 提交”已落地并推送至 `origin/main`**（叠加此前已合并的 M1–M6、M7a、M9a）：

| 提交 | 模块 | 核心内容 |
| :--- | :--- | :--- |
| `b12a1b6` | M9b | 严格 verified-only Arm0 SFT 桥接与 pool/merge/export 校验 |
| `f19d751` | M7b | Option A 协议错误 fail-closed、严格 tokenizer/logprob/top-k/evidence 对齐、Arm0 生产字段 |
| `abec697` | M10 | 评测配置接线、BFCL 分数解析、配对 bootstrap、eval Option A 对齐 |
| `4feac69` | **M8 + 最小 M12** | `boundary_gen.py`（fail-closed unseen 重叠）；`reward.py` & `eval_base_awm_unseen.py`（统一 mode-aware `classify_verify_dump`、Track B 提前、Option A 拦截、无碰撞 `turn_metric` + `turn_labels`、`env.step` 异常标 infra）；`awm_env_server.py`（`owned_shm_root`、去 `_RESET_LOCK` 显式并发 + `serialized_fallback`、复用 `last_db_hash`、原子 `/verify_and_close`、`/state_check`、`keep_session`、未捕获异常 `503 + is_infra_5xx`、`had_hallucinated_tool` 修复、`_ThreadedHTTPServer(request_queue_size=256, daemon_threads=True)`）；`env_adapter.py`（删 `_before` 扫描、惰性 `sqlite_dir`、默认端口 `18900`、`keep_session` 保护与 `before_dirs=None` 禁盲扫、503 verify JSON 保留、`server_error` 官方正则 + app `tool_not_found -> http_404`）；新建纯 stdlib `src/gate5b/tool_env.py`（`ToolEnv`/`AsyncToolEnv`、`ThreadedAsyncToolEnv(64)` 状态机 + 去重带外 `POST /close` + `aclose` 后 `aassert_clean`） |
| `a22ff4e` | **最小 M11** | `gvpo_taca.py` 切默认主控（`b_exec_enabled=true`、`b_max=0.0`、`include_first_404=false`、Track B `b_x_z=0`、`A_term<=0` 与坏 token 永不翻正、零方差组保留、`TurnSpan` 新字段）；`register.py`（严格逐行对齐、TQ canonical `(uid,sid,idx)`、padding/partial、`_fail` 保留 `detail`、`metrics_out`）；`verl/verl/trainer/ppo/v1/trainer_base.py` 最小 4 行 `metrics_out` 透传（LF-only，`lines=2094`，`sha256` 已同步 `environment.lock`）；Day-1 安全默认配置（`param_offload/optimizer_offload=true`、`save_freq=10`、`max_actor_ckpt_to_keep=2`、`gate5b.max_tokens_per_turn=512`、`watermark_batches=1`、`arm0_rl` 去覆盖、`arm1_dapo` `rollout_is=null`）；`runner_config.py` compose 校验与 `runner_manifest.py` `advantage`/`budget_policy` |
| `c16020d` | **最小 M12 Loop** | `awm_agent_loop.py` 接入 `ensure_async_tool_env` 全异步 `await` 与 `finally` `aclose`/`aassert_clean`；Track B 跳过 `verify()` 改走 `astate_check()`；Track A 写完整 `verify_dump`/`verifier_mode`；`turn_scores/tool_rewards=[]`；全部 7 处 `TurnSpan` 补齐字段并保留 `0`；修 `session_id=0`；`max_tokens_per_turn` 截断；真实计时、`num_preempted`（缺失 `-1`）、`version_span`/`trajectory_spans`/`env_metrics`；4 处同步阻塞卸载至 `run_in_executor` |

- **本地 CPU 验证已通过**（`c16020d`）：W1–W5 分模块检查、跨模块真实本地 HTTP 联调（`awm_env_server` ↔ `AWMEnvClient` ↔ `ThreadedAsyncToolEnv` ↔ `reward` ↔ `register`）、17 文件全 LF + 12 个 `.py` 编译 + `environment.lock` 哈希匹配、`data/frozen/` 零改动。

### 尚未验证（禁止提前宣称）
- 真实 GPU 1-step / 2-step async / pilot / 80-step 训练；
- 真实 `OpenEnv@be4c714` 行为（`AWMEnvironment._classify_tool_error` 是否剥离非 422 `http_status`、并行 reset 稳定性、WAL `compute_db_hash` 耗时、单会话 RAM）；
- 真实 `Qwen3-4B-Instruct-2507` tokenizer（`verify_continuous_token_builder` 与 JSON 字符串 `arguments`、`role="tool"` 无 `name`）；
- 真实 vLLM `top_k=63, topk_log_probs=64, logprobs_mode=processed_logprobs` 下的 `rank64_neginf_frac == 1.0` 与 `|q_mass - 1.0| <= 1e-3`；
- 真实 `colocated` 显存与权重同步（`lora.merge=true` vs `false`、`model_dtype=fp32` vs `bf16`）；
- 真实 `global_batch_info` 四键填充、Ray/TransferQueue 分布式调度、以及 `BFCL 2026.3.23` 真实评测。

---

## 2. 接下来推进路线（数据驱动，无强路线锁）

> 所有实验目录写到 `runs/<run_id>/` 并定期 `rsync` 回 Google Drive `/content/drive/MyDrive/AsyncMCP-RL/runs/`（`README.md` 有完整挂载/拷贝命令）。

### 阶段 0：Colab Step 0 实测探针（最优先，先拿事实再改代码）
1. 拉取最新代码 `git clone/pull origin main`，校验 `python scripts/bootstrap_repro_env.py --ensure-verl-readonly`。
2. 挂载 Drive，按 `README.md` 将模型权重（`Qwen3-4B-Instruct-2507`）与 `awm_data` 拷到 `/content/` 本地盘；确认三隔离 venv（或用 `bootstrap_repro_env.py --print-install-commands` 安装）与 `OpenEnv@be4c714`。
3. **4 项必测探针**（用 `/tmp/` 一次性脚本，不入库，结果记录到 `runs/step0_probe/summary.json`）：
   - **P1（OpenEnv F3 状态码）**：打印 `AWMEnvironment._classify_tool_error` 与底层 MCP/HTTP 调用，实测触发 404/400/500/422 时是否剥离 `http_status`（及 `error` 是否匹配 `Error calling <tool>. Status code: <n>.`）。若确实剥离且不匹配窄正则，仅在 `scripts/awm_env_server.py` 进程内加 ~20 行实例级钩子记录 `last_http_status`（校验 `OpenEnv@be4c714` 属性，不改磁盘 `OpenEnv`，不做自由文本正则）。
   - **P2（venv 异步 HTTP 与系统限制）**：检查 `gate5b-verl` venv 是否已有 `httpx`/`aiohttp`；记录 `ulimit -n`、`/dev/shm` 可用空间、GPU 型号/显存、CPU 核数、RAM。
   - **P3（OpenEnv 并发与性能）**：启动真实 `awm_env_server.py --port 18900`，实测 1 / 4 / 8 / 16 并发 `/reset`（确认 `GET /health` 中 `reset_modes.explicit_concurrent` 增加且无串目录/无残留）、单次 reset 耗时、单会话常驻 RAM、`compute_db_hash` 耗时（含 WAL 模式）、`/state_check`、`/call_tool`、`/verify`、`/done(keep_session=False)`、`/close`。
   - **P4（真实 Qwen3 tokenizer）**：加载 `/content/hf_models/Qwen3-4B-Instruct-2507` tokenizer，实测 `verify_continuous_token_builder`（`awm_agent_loop.py` 当前传 JSON 字符串 `arguments` 且 `role="tool"` 省略 `name`），确认通过或立即定位最小修法；顺手测 1 条 `train_arm0_sft` 样本的 offset 契约（如准备跑 Arm 0）。

### 阶段 1：最小数据准备 + GPU 1-step & 2-step 异步闭环
1. **数据准备**：默认 `runs/pool_prod_2000.jsonl`、`runs/awm_unseen_250.jsonl` 与 `runs/arm0_sft/model/merged` 未入库。可先用 `build_prod_pool_2000.py` 生成最小真实 JSONL（如 16–32 条正常 + boundary 混合）供 1-step 闭环；模型起点先用 Base W0（`--arm arm0_rl` 或 `--model-path /content/hf_models/Qwen3-4B-Instruct-2507`），不阻塞在 Arm 0 SFT 上。
2. **显式导出环境**：`export GATE5B_AWM_SERVER_URL=http://127.0.0.1:18900`（端口已统一为 `18900`，仍建议显式导出）。
3. **Sync 1-step 闭环**：`trainer.v1.trainer_mode=sync`、`trainer.n_gpus_per_node=1`（Colab `1×L4`）、`actor_rollout_ref.actor.fsdp_config.fsdp_size=1`、`data.train_batch_size=4`、`actor_rollout_ref.actor.ppo_mini_batch_size=4`、`actor_rollout_ref.rollout.n=4`、`actor_rollout_ref.rollout.gpu_memory_utilization=0.40`（或 `0.45`）、`--steps 1`。
   - 若 `1×L4` 在 `fp32` + `lora.merge=true` 权重同步 OOM，依次测试 `model_dtype=bf16`、`lora.merge=false`（记录结果与显存峰值）。
   - **必须验证**：① 零 OOM；② `rsc_tis` `rank64_neginf_frac == 1.0` 且 `|q_mass - 1.0| <= 1e-3`；③ `adv/*` 指标进入 trainer 日志与 `adv_hook.jsonl`（`alignment_checked=true`、`turn_diag` 完整、`obs==0`）；④ `actor/rollout_is_eff_sample_size` 等原生 TIS 指标正常；⑤ `infra_leak_count == 0`、`shm` 退出后零残留；⑥ 若初期 `filter_groups.enable=true` 因全失败组无限空转（V1 忽略 `max_num_gen_batches`），可在 1-step 临时关掉或换成混合难度的真实子集，并记录。
4. **Async 2-step 闭环**：切 `trainer.v1.trainer_mode=colocate_async`、`trainer.v1.colocate_async.watermark_batches=1`、`--steps 2`。
   - **必须验证**：`num_preempted`（`>=0` 或 `-1` sentinel）、`version_span` / `trajectory_spans`、真实 `generate_sequences` / `tool_calls` 耗时、`env_metrics` 正常落盘，无死锁/惊群活锁。
5. 若 Step 0 / 1-step 暴露真实代码问题，做**最小精准提交**（改 `verl/` 须同步 `environment.lock` SHA256），push 回 `origin/main`。

### 阶段 2：20–30 step Pilot（用真实数据决定后续工程）
在 `1×L4`（小 batch）或 `4×4090` 跑 20–30 step，**强制收集以下 4 组指标再拍板**：
1. **`budget_truncation` 率**（注意训练 `max_response_length=2048` 含 obs，eval `2048` 仅计 assistant）：若截断率偏高（如 `> 10%`），直接升 `max_response_length=4096`（`8192+4096=12288 <= 16384`），保持 `loss_scale_factor=512`，监控 `actor/grad_norm`；**不要**盲缩 `max_tool_response_length` 低于 1200 字符。
2. **Server 并发瓶颈**：监控 `GET /health`、reset 耗时、CPU/GIL 占用、`env_metrics.queue_wait_ms`。若单进程在目标并发下打满，再补 ~30 行多进程 `N=4..8` 独立端口分片（各自独占 `shm_root/w_<i>`，`/reset` 轮询，同 `session_id` 粘性）+ 极简 TTL reaper；若 `httpx` 已在 venv 且线程池成为瓶颈再评估异步 HTTP 客户端。
3. **`0/8` 零方差全失败组占比（及其中含 `hard` 轮比例）**：若 `0/8` 占比高且含 `hard` 差异，开启 `--override algorithm.filter_groups.metric=turn_metric` 做对照。
4. **GiGPO 状态锚点率（20 行离线脚本）**：基于 pilot 日志的 `(prompt_id, db_hash_before)`（排除 `init_db_hash`、不含 `turn_idx`）统计 `nontrivial_anchor_rate`（同锚点 `>=2` 轨迹且 `var(R|s)>0`）。若 `< 15%`，归档为负结论，不实现 GiGPO 主线。
- 同时监控：`r_task`（Track A/B 分开）、`tool_calls/traj`、`response_len`、拒答率、`adv/hard_turn_tok_ratio`、`adv/exec_recovered_turn_ratio`、`adv/mean_group_A_token`、`adv/net_group_adv_mass`、`actor/rollout_is_eff_sample_size`、`actor/kl*`、`infra_5xx` 率。

### 阶段 3：正式实验与评测收口（按预算与 Pilot 结果自由排优先级）
- **推荐优先消融**（信息量最高）：`Arm 2b (gvpo_taca, b_max=0.0)` vs `Arm 2b (group_centered)`，以及 `b_max=0.20` 单变量消融（及必要时的 `filter_groups.metric=turn_metric`）。
- **随后按剩余预算补齐**：完整 `pool_prod_2000` 构建、Base AWM-Unseen & BFCL 基线、Arm 0 SFT（验证 merged `lora_alpha==32`）、Arm 1 (`ppo_clip`)、Arm 2a (`sfc_kl`)、Arm 0-RL（Zero-SFT）。
- **收口**：将所有真实 `runs/<run_id>/manifest.json` 路径、SHA256、指标与结论同步到 `DECISIONS.md` 与 `HANDOFF.md`。

---

## 3. 有意延后的周边项（1-step 通过前不写）
- `scripts/eval_fault_boundary.py` 精简正式版（8–10 场景、含 `real_openenv`、写 `manifest.json`）
- `scripts/eval_base_awm_unseen.py` 接入 `ToolEnv` 与训练/评测 obs 预算统一
- server 直方图版 `GET /metrics`、`/cancel`、`request_id`、后台 TTL reaper
- `verl/verl/trainer/ppo/score_centering.py` 改动与重复 `tis_ess`（先复用原生 `actor/rollout_is_eff_sample_size` / `ratio_fraction_high/low`）
- 多进程 N 端口 server 启动器、M3 `gate5b -> asyncmcp_rl` 重命名、`DESIGN_v3.md`
