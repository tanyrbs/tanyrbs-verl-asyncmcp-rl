# HANDOFF_4B — 4B S* A100 独立窗口任务书（4B 主实验）

> 更新：2026-12-17（最新状态同步 16:21 UTC：Arm B 80/80、Arm A/B merge+配对 AWM-Unseen-250 评测已完成；基线 `master` / `origin/main`，已 push）
> Phase 1.5 客观事实目录补充（2026-12-18，只读审计）：`D:\00_project\AsyncMCP-RL-v2_audit_review\phase1_facts\catalog\MASTER_EXPERIMENT_CATALOG.md`（`04_4b_a100_training/`、`05_4b_eval_micro/`、`06_system_efficiency_ledger/`；142/142 校验通过）；补充 4B A/B adv_hook/trajectories 对账、task/env 消费重叠、7 evals 四表 ID 一致性与效率/watchdog 客观数字，未改变本任务书目标与算法设计记载。
> 负责人：新 OpenCode 窗口（模型 `opencode-go/deepseek-v4.1-flash`，effort `max`）  
> 硬件分工：**两台独立 A100（两台独立 Colab runtime / 两个独立窗口）**。1.7B 窗口 `f93b50e4` 使用 `colab-mcp-2`；**本 4B 窗口只使用 `colab-mcp-3` 对应的第二张 A100 卡**。  
> 执行纪律：**每次执行动作前，先用简明中文说明“接下来要做什么”**；每完成一个阶段立即保存证据、同步 Drive、更新文档并 push。不得调用 `colab-mcp-2`、不得碰 1.7B 窗口的运行目录/Colab/卡片，不得把 CPU mock/L4/1.7B 结果冒充 4B GPU 结果。

---

## 1. 目标与边界

- 本窗口目标是完成 **4B `S*` 在 A100 上的旗舰主对照两实验 + 配对评测 + 汇总**：
  - 实验 A：`Arm 2b (gvpo_taca)` 默认主方法（`b_max=0.0, c_hard=0.25, b_exec_enabled=true, algorithm.filter_groups.enable=false`）。
  - 实验 B：同 `Arm 2b` 但 `--override gate5b.advantage_mode=group_centered`（纯 Dr.GRPO 对照）。
- 训练起点必须是锁定 **`S* = runs/arm0_sft_s2/model/merged`**（Qwen3-4B-Instruct-2507 S2-Hybrid SFT 合并权重），**不是 Base W0，不是 1.7B**。
- 本阶段不要在 A100-40GB 上扩跑 4B 的 C/D/G/E/F 等消融（1.7B 探索线负责这些；4B 时间优先保住 A/B 主对照与评测）。
- A100 两实验 + 评测完成后汇总结果；4×4090 的最终实验按第 7 节执行（需用户提供 4×4090 runtime，且先做 2-step probe）。
- 仓库规则（必读）：`AGENTS.md`、`HANDOFF.md`、`PROTOCOL.md`、`DECISIONS.md`（重点 `DEC-023/028/029/030`）、`DESIGN_v2.md`、`TUNING_AND_PITFALLS.md`。坚持 verl 主线 + 核心工程实现，不新增 gates/静态 YAML 契约/平行 loss/合成数据；`data/frozen/` 只读；所有超参通过 config/CLI override 记录到 `runs/<run_id>/manifest.json`。

## 2. 两个独立窗口/卡片的隔离规则（重要）

- 现有 1.7B 窗口：Orca session `f93b50e4-a2c4-4e15-b9a6-56c381942eea`，标题含“Colab A100探针 / 1.7B”，使用 **`colab-mcp-2`**（A100-40GB），正在跑 1.7B probes/打磨，run 前缀 `qwen17_...`，Drive `runs/qwen17_...`。
- **本 4B 窗口**：只用 **`colab-mcp-3`**，是第二张独立 A100；所有 run 前缀统一 `qwen4b_...`，独立 `/content/runs/<run_id>` 与 Drive `/content/drive/MyDrive/AsyncMCP-RL/runs/<run_id>`。
- 第一动作先检查你的 `colab-mcp-3` 对应 runtime：`nvidia-smi -L` / `nvidia-smi --query-gpu=name,memory.total`、uptime、`/content`、Drive 是否挂载；确认是 A100（40GB 或 80GB）并记录实际值。若 `colab-mcp-3` 未连接/GPU 不是 A100，先向用户报告，绝不改用 `colab-mcp-2` 的卡。
- 两个窗口共用本地 Windows 仓库 `D:\00_project\AsyncMCP-RL-v2`：不要在未同步时修改/覆盖 1.7B 窗口正在写的文件或 `HANDOFF.md`/`DECISIONS.md` 主体；4B 结果先写自己的 `HANDOFF_4B.md`/run summary JSON，最终汇总时先 `git pull --rebase` 再追加，push 用 HTTPS：`git push https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git HEAD:main`（SSH 偶发连接关闭）。

## 3. 当前环境/资产恢复（新 A100 runtime 首步）

基线 `master @ 46c3987` 已包含：评审修复 `b8c66c1`（H1/H2/H3/M1/M2/M4/M5/L1/L2）、`configs/hardware/colab_1x_a100_40g.yaml`（`d9e8d87`，默认 batch/mini=16 是 1.7B 用，**4B 不能直接用默认值**）、通用 `scripts/summarize_run.py`（`46c3987`）。

1. 挂载 Drive：`from google.colab import drive; drive.mount('/content/drive')`；确认 `/content/drive/MyDrive/AsyncMCP-RL`。
2. 获取仓库：`git clone https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git /content/AsyncMCP-RL-v2`（确保 HEAD 至少包含 `46c3987`）。
3. 恢复环境：按 `TUNING_AND_PITFALLS.md` / `scripts/bootstrap_repro_env.py` 建 `gate5b-verl` 与 `gate5b-openenv` venv（官方校验 `torch 2.14.0+cu130`、`verl`、`transfer_queue`、`OpenEnv` imports）。
4. 恢复资产（Drive → `/content`）：
   - S* 权重：`/content/drive/MyDrive/AsyncMCP-RL/runs/arm0_sft_s2/model/merged` → `/content/AsyncMCP-RL-v2/runs/arm0_sft_s2/model/merged`（`arm2b_rsc` 默认 `gate5b.init_model_path: runs/arm0_sft_s2/model/merged`；**必须核验该路径存在且 manifest `init_model` 指向 S*，防止静默落到 Base**；如需 base tokenizer，可从 Drive `hf_cache/Qwen3-4B-Instruct-2507` 恢复）。
   - 训练池：Drive `runs/pool_frontier_1200/pool_frontier_1200.jsonl` → `/content/runs/pool_frontier_1200/pool_frontier_1200.jsonl`。
   - 验证池：Drive `runs/pool_mixed_pure/pool_mixed_292.jsonl` → `/content/runs/pool_mixed_pure/pool_mixed_292.jsonl`。
   - AWM 数据：Drive `awm_data` → `/content/awm_data`；OpenEnv：Drive `repos/OpenEnv.tar.gz` 解压或用 pinned `be4c71432b20570e2748c1c940ab942850a5ee60` 到 `/content/OpenEnv`。
   - AWM-Unseen 配对基线：Drive `runs/base_awm_unseen_20t_16k`（eval 用）；冻结 CSV 用 Drive `artifacts/awm_*.csv`/已有校验，不改 `data/frozen`。
5. 启动 AWM server（`gate5b-openenv` venv）：
   `scripts/awm_env_server.py --openenv-dir /content/OpenEnv --awm-data-dir /content/awm_data --host 127.0.0.1 --port 18900 --shm-root /dev/shm --session-ttl-sec 600`，等待 `/health ok`，检查 `/dev/shm` 干净。
6. 跑前自检：`py_compile` 关键文件、`scripts/train_verl.py --dry-run`（4B S* + 40GB overlay + batch/mini override）确认 `manifest` 中 `init_model` 是 S*、`trainer.v1.trainer_mode=colocate_async`、`offload=false`、`data.apply_chat_template_kwargs`/模板口径沿用已验证 4B 流程；查看 `scripts/summarize_run.py --help` 以复用统一汇总。

## 4. 4B 配置与 2-step probe（先做，锁配置）

### 4.1 硬件/配置口径

- A100-40GB 已验证过的旧 4B 探针（`runs/a100_probe_16k_nooffload`）：`fsdp2 + bf16 + offload_policy=false + util=0.55`、`batch=4, mini=4, n=4` 时 Step2 稳态 `51.22s/step`（gen `10.45s` / update_actor `27.61s` / weights `12.96s`），峰值显存 `15.87/16.73 GB`（<42% of 40GB）。本次主实验需要 `n=8`，必须重新 probe。
- 当前 `configs/hardware/colab_1x_a100_40g.yaml` 默认 `ppo_mini_batch_size:16`、`data.train_batch_size:16`（为 1.7B 探针设的）；**4B 必须显式覆盖**：
  - `--override data.train_batch_size=4`
  - `--override actor_rollout_ref.actor.ppo_mini_batch_size=4`
- 锁定预算：`max_turns=20 / max_response_length=16384 / max_model_len=24576 / max_tokens_per_turn=512 / max_tool_response_length=1200 / loss_scale_factor=512`；`n=8`（rollout.n base 默认 8）；`offload_policy=false / param_offload=false / optimizer_offload=false`；`rollout.gpu_memory_utilization=0.55`；`watermark_batches=1` 起步；`seed=2026`。
- 若 `nvidia-smi` 显示你的第二张卡是 80GB，请如实记录并在 manifest 记录；不要与 40GB 结果混合对照；以本任务书的 40GB 锁参为准，除非 probe 明确证明需要不同 batch。
- 不要套用 1.7B 窗口的 `batch=8/16`、`ppo_max_token_len_per_gpu=49152` 等实验调参；4B 40GB 默认 `ppo_max_token_len_per_gpu=24576`，先按此锁定可比配置。

### 4.2 Probe 命令骨架

长任务用 `subprocess.Popen(..., start_new_session=True)` + PID/日志，勿在单个 cell 长阻塞；用 `scripts/watch_run.py` 包装（确保使用含 `c7b6968` 修复的版本：可恢复 per-prompt 错误豁免 + 进程组终止）：

```text
# 在 /content/AsyncMCP-RL-v2 下，out=/content/runs/qwen4b_a100_probe_n8，drive=/content/drive/MyDrive/AsyncMCP-RL/runs/qwen4b_a100_probe_n8
python scripts/train_verl.py \
  --hardware colab_1x_a100_40g --arm arm2b_rsc --steps 2 \
  --verl-dir /content/AsyncMCP-RL-v2/verl \
  --train-files /content/runs/pool_frontier_1200/pool_frontier_1200.jsonl \
  --val-files /content/runs/pool_mixed_pure/pool_mixed_292.jsonl \
  --out-dir /content/runs/qwen4b_a100_probe_n8 \
  --override data.train_batch_size=4 \
  --override actor_rollout_ref.actor.ppo_mini_batch_size=4 \
  --override trainer.default_local_dir=/content/runs/qwen4b_a100_probe_n8/checkpoints
```
用 `scripts/watch_run.py --run-id qwen4b_a100_probe_n8 --run-dir <out> --drive-dir <drive> --awm-url http://127.0.0.1:18900 --sync-every-steps 10 --startup-timeout 600 --stall-timeout 900 --gpu-idle-timeout 600 --health-interval 20 --poll-interval 2 -- <train_cmd>` 包裹；环境变量 `GATE5B_AWM_SERVER_URL=http://127.0.0.1:18900`、`GATE5B_SHM_DIR=/dev/shm`、`PYTHONUNBUFFERED=1`、`CUDA_VISIBLE_DEVICES=0`。
- 核验 manifest：`init_model.path == .../runs/arm0_sft_s2/model/merged`，`key_params.hardware.trainer_mode=colocate_async`、`offload=false`、`batch=4`、`rollout.n=8`。
- 记录并验收：`rc=0`、Step2 稳态 `timing_s/step`（gen/update_actor/weights 拆分）、actor/vLLM 峰值显存、0 OOM、`topk_check`/support/fallback、staleness/span、`/dev/shm` 零新增泄漏；用 `scripts/summarize_run.py` 生成 `validation_summary.json` 并同步 Drive。
- 若 `batch=4,n=8` OOM 或 KV 抢占明显：回退 `batch/mini=2`（**保持 n=8**）或先小步测试 `gpu_memory_utilization=0.60`（仅在 40GB 上验证无 OOM/峰值余量后锁定）；记录真实锁参。不要改变 `n=8`、模型、池子、预算。

## 5. A100 4B 两个旗舰主实验（各 80 steps）

A、B 两臂必须在同一台 A100-40GB runtime、顺序执行、使用同一 probe 锁定配置与相同 seed/数据顺序；各自独立 `run_id/run_dir/default_local_dir`、Drive 同步、`save_freq=10`；所有阶段记录到各自 `manifest.json` 与 `validation_summary.json`。

1. **Arm A（主方法 `gvpo_taca`）**
   - `run_id=qwen4b_arm2b_gvpo_80step`；`--arm arm2b_rsc --steps 80`；`--hardware colab_1x_a100_40g`；`--out-dir /content/runs/qwen4b_arm2b_gvpo_80step`；`--override trainer.default_local_dir=/content/runs/qwen4b_arm2b_gvpo_80step/checkpoints`。
   - 显式/确认默认：`gate5b.advantage_mode=gvpo_taca`、`b_max=0.0`、`c_hard=0.25`、`b_exec_enabled=true`、`algorithm.filter_groups.enable=false`、`loss_mode=rsc_tis`、`beta=0.01`、`lambda_leak=0.5`。
   - 训练 `pool_frontier_1200`，val `pool_mixed_pure/pool_mixed_292`，`seed=2026`，`n=8`，`batch/mini=4`（以 probe 锁定为准），`thinking/模板` 沿用已验证 4B 口径。
2. **Arm B（`group_centered` 对照）**
   - `run_id=qwen4b_arm2b_group_centered_80step`；同 A 全部参数，仅加 `--override gate5b.advantage_mode=group_centered`。
   - 其余不变（同一 `S*`、池、seed、n=8、batch/mini、optim、loss/规范、eval 流程）。
- 两臂使用 `watch_run.py --sync-every-steps 10` 自动 checkpoint/日志同步 Drive；每 10 步 checkpoint；中断时按 `trainer.resume_mode=auto` 续跑（`train_verl.py` 已支持证据目录归档/清理，resume summary 注意按 step/uid 去重），失败则保留失败目录并如实记录后重跑。
- 不建议在 A100-40GB 增加 C/D/G/E/F 等 4B 消融臂；如后续用户另有指示，再按 DEC-023/029 的修复版代码执行。

## 6. 配对评测与汇总（两实验结束后）

1. **导出/合并 checkpoint**：对 A、B 最终 checkpoint 按仓库已验证流程使用 `verl.model_merger` 导出 HF 权重，核验 `lora_alpha==32`（`gate5b_merge_meta.json`/等效产物），保存路径与 SHA。
2. **配对 AWM-Unseen-250 评测**：使用 `scripts/eval_base_awm_unseen.py` + 锁定 `configs/eval/awm_unseen.yaml`（16384/24576、T=0.6、4 seeds、记录 concurrency），`--paired-baseline-dir` 指向 `runs/base_awm_unseen_20t_16k`；由于 4B-Instruct 为已验证 4B 口径，按已验证配置传参（如脚本要求 `apply_chat_template_kwargs` 则显式写入记录）。每个 checkpoint 都记录 `Avg@4`、paired bootstrap CI、`protocol_error`、`non_protocol_error_pass_rate`、`n_infra_errors`、`dev_shm_leak`、耗时与并发。
3. **汇总（写入 `validation_summary.json`/`HANDOFF_4B.md`，最终追加到 `HANDOFF.md`/`DECISIONS.md` 并 push）**：
   - 训练机制/稳定性：`adv_hook` alignment、`zero_var_groups`/`zero_var_groups_with_signal`、`adv_nonzero_frac`、`net_group_adv_mass`（per-group mean）+ `net_group_adv_mass_total`（总质量）、各 turn label（hard/exec/good）mean_adv/positive_frac、topk/support aligned/unknown、fallback、ESS、ppo_kl、grad_norm、staleness/span、OOM/`/dev/shm`；
   - 吞吐/显存：Step2 稳态 `timing_s/step`（gen/update_actor/update_weights）、actor/vLLM peak VRAM；
   - 汇总校验：非零优势步必须用 `advantages_abs_sum`/`kept_records` 交叉核验，缺失指标写 `null/NA`，禁止默认补 0；记录 `git_head`、config SHA、数据 SHA、各 run summary SHA；
   - 结论：A vs B 的主对比 + 评测结果 + 是否满足进入 4×4090 最终实验的门槛（机制无假零、稳定性通过、S* 路径正确、配对评测完成）；A100-40GB 结果仅本硬件有效，不与 L4/1.7B/4×4090 跨硬件混合比较。

## 7. 后续 4×4090 最终实验（二阶段，等用户提供 4×4090 runtime）

- A100 两实验 + 配对评测完成后先向用户汇报汇总与建议，不要自行假设 4×4090 可用/直接启动。
- 4×4090 配置（`configs/hardware/autodl_4x4090.yaml`：4×24GB 单节点 `colocate_async`，`fsdp_size=4`，base 默认 batch16/mini16）此前**从未实测**；到机后先做 **2-step probe** 验证显存/offload/bf16/util/吞吐/topk/support/fallback/`/dev/shm`，再开正式跑；不要拿 A100-40GB 的显存/步时直接推 4×4090。
- 推荐“最后实验”：
  1. 在 4×4090 上用相同 S*、`pool_frontier_1200`、锁定 16384/24576、seed 2026、n=8、80 steps 跑汇总后选定的旗舰 Arm 2b `gvpo_taca`（同配置）+ 配对 AWM-Unseen-250，用于 4 卡最终确认与吞吐/扩展性报告；若 GPU-h 预算允许再跑 `group_centered` 复核排序。
  2. 若用户指定“最后两个实验”为剩余 loss 对照（Arm 1 `ppo_clip` / Arm 2a `sfc_kl`），则把它们放在 4×4090 用同一协议跑（先 probe，再 80 steps，再做配对评测），不要与 A100 单卡结果跨硬件混算。
- 4×4090 同样独立 `run_id/run_dir`、`save_freq=10`、Drive 同步、watch_run、manifest 记录，完成后同步更新 `HANDOFF.md`/`HANDOFF_4B.md`/`DECISIONS.md` 并 push。

## 8. 本窗口立即动作清单（历史任务清单；已按 §11 完成）

1. 读取本文件 + `AGENTS.md`/`HANDOFF.md`/`PROTOCOL.md`/`DECISIONS.md`/`TUNING_AND_PITFALLS.md`；用 `colab-mcp-3` 检查第二张 A100（型号/显存/GPU 数/uptime/Drive）并先向用户报告。
2. 恢复 repo/venvs/S*/pools/awm_data/OpenEnv/AWM server（§3）；验证 `/health`、`/dev/shm`、`py_compile`、`--dry-run` 与 manifest `init_model=S*`。
3. 跑 2-step probe（§4），锁定并记录配置；更新 `HANDOFF_4B.md`/run summary 并 push。
4. 顺序跑 Arm A 与 Arm B 各 80 steps（§5），每 10 步检查 checkpoint/Drive 同步与错误；完成即汇总。
5. 导出 checkpoint、跑两臂配对 AWM-Unseen-250 评测（§6），汇总后向用户报告，并等待/按指示进入 4×4090 最终实验（§7）。
6. 全程：动作前中文说明；独立窗口/独立卡隔离；每阶段保存证据并同步；绝不伪造/跨硬件混算结果。

---

## 9. 4B 窗口执行记录（实时，2026-12-17 UTC）

### 9.1 colab-mcp-3 现场与 §3 环境/资产恢复（已完成）
- **硬件现场（colab-mcp-3 第二张独立卡）**：host `aaa5182cde08`，`NVIDIA A100-SXM4-40GB`（`40960 MiB`, 初始占用 `0 MiB`），12 CPU / 83 GiB RAM / `/dev/shm 41G` / 根盘可用 ~236G；全新重置 runtime（启动 uptime 3 min，仅 `sample_data`），未触碰 colab-mcp-2 / 1.7B 窗口。
- **Drive 挂载**：`/content/drive/MyDrive/AsyncMCP-RL` 已挂载并核验资产存在。
- **仓库**：`git clone https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git /content/AsyncMCP-RL-v2`，HEAD `ded6332939bac18b37ad4490ed5c30dab49ff707`（含 `46c39876dadfd332b2ffd587c0a18d7f4e46ac5c`）；`/content/OpenEnv` 解压自 Drive `repos/OpenEnv.tar.gz`，`git rev-parse HEAD = be4c71432b20570e2748c1c940ab942850a5ee60`。
- **环境（uv 快速路径，官方校验全过）**：
  - `gate5b-verl`：`bootstrap_repro_env.py --check-env --profile verl` → `ok=true`（torch `2.14.0+cu130`, vllm `0.35.0`, peft `0.19.1`, transformers `5.18.0`, ray `2.55.1`, flash-attn `2.8.3+cu130torch2.14`, verl `0.11.0.dev0`）；live import `VERL_IMPORTS_OK 2.14.0+cu130 True`。
  - `gate5b-openenv`：`--check-env --profile openenv` → `ok=true`（mcp `1.26.0`, fastmcp `2.12.2`, fastapi-mcp `0.4.0`, sqlalchemy `2.1.10`, transformers `5.18.0`）；live import `OPENENV_IMPORTS_OK`。
  - 日志/校验：`/content/bootstrap_env.log`, `/content/check_verl.json`, `/content/check_openenv.json`（已同步 Drive `runs/qwen4b_preflight_dryrun/`）。
- **资产恢复 SHA256（与锁定值一致）**：
  - `pool_frontier_1200.jsonl` = `b4a7bf62adf1a511230aa3859b4b7fb2437a28f35096df1d6b4fee620d22a1f6`
  - `pool_mixed_292.jsonl` = `b6ad357db28229c82722e097eed85cc2c14084f9c4fce03fa0169e8a10f06a0b`
  - `awm_unseen_250.csv` = `546c4634111a89181b02169341431c0e6d55e67eafd4510d40f3380f1b4f9cf8`
  - `awm_train_candidates.csv` = `f590c2650e5dfb534837b29d9e0a07a4a8397e08df3bb74745700d51af158e89`
  - S* 合并权重 `/content/AsyncMCP-RL-v2/runs/arm0_sft_s2/model/merged`（7.6G，`gate5b_merge_meta.json` 记录 `lora_alpha=32, merged_export=true, base_model=/content/hf_models/Qwen3-4B-Instruct-2507`）；4B base 缓存 `/content/hf_models/Qwen3-4B-Instruct-2507`（7.6G）；`awm_data` 430M；`base_awm_unseen_20t_16k` 4.1M。
- **AWM server**：`gate5b-openenv` 启动 `scripts/awm_env_server.py --openenv-dir /content/OpenEnv --awm-data-dir /content/awm_data --host 127.0.0.1 --port 18900 --shm-root /dev/shm --session-ttl-sec 600`（PID `5618`），`/health ok=true`、`session_ttl_sec=600`、`owned_shm_root=/dev/shm/gate5b_awm_srv_5618_425d6713`、`active_sessions=0`、`serialized_fallback=0`。
- **Preflight 自检**：`py_compile` 关键脚本/模块通过；`train_verl.py --dry-run`（`arm2b_rsc`, `colab_1x_a100_40g`, `steps=2`, `train_files=pool_frontier_1200`, `val_files=pool_mixed_292`, overrides `data.train_batch_size=4`, `actor_rollout_ref.actor.ppo_mini_batch_size=4`）通过；manifest `key_params.init_model.path=/content/AsyncMCP-RL-v2/runs/arm0_sft_s2/model/merged`（`source=config`, `exists=true`）、`trainer_mode=colocate_async`、`watermark_batches=1`、`offload_policy/param_offload/optimizer_offload=false`、`fsdp2+bf16`、`util=0.55`、`batch/mini=4/4`、`rollout_n=8`、`max_prompt_length=8192/max_response_length=16384/max_model_len=24576/max_tokens_per_turn=512/max_tool_response_length=1200/loss_scale_factor=512`、`apply_chat_template_kwargs={}`、`gvpo_taca, b_max=0.0, c_hard=0.25, b_exec_enabled=true, filter_groups.enable=false, seed=2026, save_freq=10`。
- **Preflight 证据**：`/content/runs/qwen4b_preflight_dryrun/preflight_summary.json` SHA256 `7f53b1173f2f62f32d93f853bbd6960c2fbc2f5924eb27aef2579a655ffe5d83`，已同步 Drive `runs/qwen4b_preflight_dryrun/`。

### 9.2 2-step probe（`qwen4b_a100_probe_n8`，已完成并通过）
- 启动：2026-12-17 02:07:24 UTC，`watch_run.py --run-id qwen4b_a100_probe_n8 --sync-every-steps 10 --startup-timeout 600 --stall-timeout 900 --gpu-idle-timeout 600` 包裹 `train_verl.py --hardware colab_1x_a100_40g --arm arm2b_rsc --steps 2` + `batch/mini=4` override；watchdog PID `5832`，日志 `/content/watch_qwen4b_a100_probe_n8.log`。
- **结果**：`rc=0`，wall `537.25s`，2/2 steps；watchdog `status=success`、`ready_after_s=306.7`、`process_returncode=0`、`shm.leak=false`、`sync.final_ok=true`；`/dev/shm` 仅保留 AWM server 自有根（无 gate5b/openenv 残留）；0 OOM / 0 ERROR / 0 CUDA/NCCL 错误。
- **稳态吞吐与显存（A100-40GB，batch/mini=4、n=8、offload=false、util=0.55）**：
  - Step 1（含首次 TileLang JIT）：`timing_s/step=169.27s`（gen `44.44s`, update_actor `116.47s`, update_weights `8.04s`）。
  - Step 2（含 `save_checkpoint=26.64s`）：`timing_s/step=82.88s`；**非保存稳态 ≈ `56.24s/step`**（gen `12.34s`, update_actor `35.62s`, update_weights `8.10s`, old_log_prob `0.018s`, adv `0.129s`）。
  - actor peak VRAM：Step1 `16.45 GB alloc / 17.53 GB reserved`，Step2 `17.54 GB alloc / 18.43 GB reserved`；总 GPU 观测峰值约 `30.4 GB / 40.96 GB`（watchdog `mem_used_mb=30389` at ready）。
- **机制/稳定性**：`adv_hook` 2 行均为 `gvpo_taca`、`alignment_checked=true`、`gvpo_taca_invoked=true`；`total_groups=8/kept_groups=8`、`kept_records=64`、`advantages_abs_sum_total=12256.1`；`rows_adv_nonzero_abs_sum=2/2`、`strict_zero_rows_abs_sum=0`、`nonzero_cross_check_consistent=true`；`zero_var_groups=4`（Step1 `1/1 with_signal`，Step2 `3/2 with_signal`），`adv_nonzero_frac` Step1 `1.0` / Step2 `0.3822`（mean `0.6911`）；`net_group_adv_mass_mean=+319.05`（Step1 per-group mean `+724.075`→total `+2896.30`；Step2 `-85.975`→total `-343.90`；`net_group_adv_mass_total_sum=+2552.40`）；hard 轮 `22`（nonzero 100%、mean `-0.318`、min `-1.0`、max `-0.25`），exec 轮 `36`（mean `-0.408`、positive 0%），good 轮 `150`（mean `+0.2`）；`taca_b_x_z_mean/max=0`（`b_max=0.0`）。
  - `actor_metrics` 14 行：`loss_mode=rsc_tis`、`sc_support_aligned_min=0.99999994`、`sc_support_unknown=0`、`fallback_count=0`、`q_mass≈1.0`、`l_norm=512`、`rsc_beta=0.01`、`rsc_lambda_leak=0.5`、`tis_cap=2.0`。
  - 轨迹 `72` 条（含异步预取在途）：`infra_5xx=0`、`topk 72/72` 通过（`rank64_neginf_frac_min=1.0`, `topk_q_mass≈1.0`, `unaligned_token_count_sum=0`）、`version_span=0:64/1:8`、`trajectory_spans=1:64/2:8`、`trajectory_staleness_mean=0.111/max=1.0`、`boundary_modes normal 56 / state_deficient 15 / param_missing 1`、`max_turns_reached=0`、`had_hallucinated_tool=0`。
  - 训练步日志：`ESS=0.99744/0.99727`、`ppo_kl=0.001997/0.001726`、`grad_norm=0.101/0.058`、`kl_loss=0.00083/0.00100`。
- **证据 SHA256**：`validation_summary.json` `f3210e20561674d1861c164c736bd6b8f312f9c8358ce21c01aea803695326aa`；`manifest.json` `79c433960e07e140dfd4d5e24365b4c9ffcafa37892291202ad07ebe48cc612b`；`composed_config.yaml` `cf9d45dbc16a4a970cfdd3aabc7965a7e646476cce57d6a640b9c31538f0ae15`；`trajectories.jsonl` `33ed1544dd6af7f72f862d729eb4e61a534af5039efe626c40c470e0bbfe62af`；`adv_hook.jsonl` `501c2a76cd15f5714c1e007e8e77e5f2f8dbf6ee8d27a42e791c3285354af05d`；`actor_metrics.jsonl` `d884143eb9db08ce4c48cd281e899b72d12c28b8cd4f47459f3c1522ab4a1aff`；`verl_run.log` `aa204040388dc5e77d43ec4d5a0c98f57067067ade8a27fcb769ba01ac418ca0`；`watchdog_summary.json` `cc4ee4add588188cb1242c2c7cd3a8e3bba5a367fc90fb0e8365cf7faf8d9154`；已同步 Drive `runs/qwen4b_a100_probe_n8/`。
- **锁定配置（4B A100-40GB 主实验）**：`batch=4, mini_batch=4, n=8, fsdp2+bf16, offload_policy/param/optimizer_offload=false, util=0.55, watermark_batches=1, max_prompt_length=8192, max_response_length=16384, max_model_len=24576, max_tokens_per_turn=512, max_tool_response_length=1200, loss_scale_factor=512, apply_chat_template_kwargs={}, gvpo_taca/b_max=0.0/c_hard=0.25/b_exec_enabled=true/filter_groups.enable=false/loss_mode=rsc_tis/beta=0.01/lambda_leak=0.5, seed=2026, save_freq=10`。未出现 OOM/明显 KV 抢占，无需回退 batch=2 或提升 util。

### 9.3 Arm A 低显存首启被中止（用户要求拉满 A100 显存配置）
- 2026-12-17 02:18:28 UTC 曾按默认锁参（batch/mini=4、util=0.55）启动 Arm A（watchdog PID `14566`），至 02:22:47 已进入首个 actor update（GPU 99% / 19.8GB，AWM 32 活跃会话），**未完成任何训练步**；按用户 02:22 左右“注意效率，拉满 A100 显存配置”指示，在 02:22:47 主动终止并完整清理 `main_ppo`/Ray/vLLM（GPU 归零、0 残留进程、AWM 优雅重启）。
- 该次启动证据归档：本地 `/content/runs/qwen4b_arm2b_gvpo_80step_aborted_lowmem_start/` 与 Drive `runs/qwen4b_arm2b_gvpo_80step_aborted_lowmem_start/`（仅启动日志/配置/空证据，不计入任何实验结果）。

### 9.4 高显存配置 2-step probe（`qwen4b_a100_probe_n8_b8_util70`，已完成并通过）
- 2026-12-17 02:23:49 UTC 启动（AWM PID `20400`，`active_sessions=0`）；配置：`batch/mini=8/8`、`n=8`、`gpu_memory_utilization=0.70`、`fsdp2+bf16`、`offload=false`、`watermark_batches=1`、`max_model_len=24576`、其余锁定预算与 `arm2b_rsc` + S* 不变；watchdog PID `20539`，日志 `/content/watch_qwen4b_a100_probe_n8_b8_util70.log`。
- **结果**：`rc=0`，wall `487.09s`，2/2 steps；watchdog `status=success`、`ready_after_s=209.35`（比 batch4/util0.55 更快）、`shm.leak=false`、`sync.final_ok=true`；**GPU 峰值 `38,167 / 40,960 MiB`（93.2% VRAM；ready 采样 `37,991 MiB`）**；0 OOM / 0 ERROR / 0 `preempt`/CUDA/NCCL 错误。
- **吞吐与显存**：
  - Step 1：`timing_s/step=178.35s`（gen `63.16s`, update_actor `106.50s`, update_weights `8.29s`）。
  - Step 2：`timing_s/step=126.84s`，其中 `save_checkpoint=23.26s` → **非保存稳态 ≈ `103.58s / 8 组`**（gen `19.88s`, update_actor `75.34s`, update_weights `7.85s`）；per-group ≈ `12.95s`（对比 batch4/util0.55 的 `14.06s`，约 **+8.6% 组吞吐**）；actor peak VRAM `16.95 GB alloc / 18.23 GB reserved`。
- **机制/稳定性**：`adv_hook` 2 行全 `gvpo_taca` aligned；`total_groups=16/kept_groups=16`、`kept_records=128`、`advantages_abs_sum_total=11149.71`、`rows_adv_nonzero=2/2` 交叉核验一致；`zero_var_groups=9`、`zero_var_groups_with_signal=3`、`adv_nonzero_frac` mean `0.6336`、`net_group_adv_mass_mean=+65.63`（`net_group_adv_mass_total_sum=+1050.04`）、hard 轮 `39` / exec `56` / good `230`、`b_max=0.0`、`c_hard=0.25`、`b_exec_enabled=true`；`actor_metrics` 27 行全 `rsc_tis`、`sc_support_aligned_min=0.99999994`、`unknown=0`、`fallback_count=0`、`l_norm=512`；轨迹 `175` 条（含异步预取在途）：`infra_5xx=0`、`topk 175/175` 通过、`version_span=0:160/1:15`、`trajectory_spans=1:160/2:15`、`staleness mean=0.0857/max=1.0`、`max_turns_reached=0`。
- **证据 SHA256**：`validation_summary.json` `71246b06e1c148346d0c51faf7a57eb87c07fbb976f0f950a52d061e32e3da11`；已同步 Drive `runs/qwen4b_a100_probe_n8_b8_util70/`。
- **4B A100-40GB 最终锁定配置（两臂统一，覆盖任务书默认 batch=4/util=0.55，因用户要求拉满 A100 显存配置并由 probe2 实证无 OOM/抢占）**：`batch=8, mini_batch=8, n=8, fsdp2+bf16, offload_policy/param/optimizer_offload=false, util=0.70, watermark_batches=1, max_prompt_length=8192, max_response_length=16384, max_model_len=24576, max_tokens_per_turn=512, max_tool_response_length=1200, loss_scale_factor=512, apply_chat_template_kwargs={}, seed=2026, save_freq=10, resume_mode=auto`；A/B 两臂唯一区别为 `gate5b.advantage_mode=gvpo_taca`（Arm A）vs `group_centered`（Arm B）。

### 9.5 Arm A 正式运行（`qwen4b_arm2b_gvpo_80step`，锁定配置；历史记录，后于 06:28 UTC 完成，见 §9.7/§11）
- 2026-12-17 02:35:57 UTC 启动（AWM PID `29344`，`active_sessions=0`，`owned_shm_root=/dev/shm/gate5b_awm_srv_29344_b5103dac`）；`watch_run.py` watchdog PID `29722`，日志 `/content/watch_qwen4b_arm2b_gvpo_80step.log`；配置为 §9.4 锁定配置 + `trainer.resume_mode=auto` + `trainer.save_freq=10`；预估 80 步约 ~2.4h（非保存稳态 ~103.6s/step，每 10 步 save ~23s，启动 ~3min）。
- **实时提醒（06:00 UTC，71/80）**：后半段步时升至均值 ~162.3s/step（长尾多轮），实际 80 步约 3.4–3.6h；心跳峰值显存 **`38,961 / 40,960 MiB`（95.1%，余量 ~2.0 GiB）**，0 OOM、0 fallback；step ~31 出现 1 次可恢复 per-prompt 错误（`evicted_samples=1.0`，watchdog `recoverable_log_error_ignored` 豁免，训练继续）；`global_step_10..70` 已本地+Drive 同步（独立同步守护每 45s）。
- **奖励/机制观察（55 步→71 步）**：训练批 reward 10 步块 `1–10 -0.623 / 11–20 -0.687 / 21–30 -0.726 / 31–40 -0.405 / 41–50 -0.531 / 51–55 -0.553`，非单调、受 frontier 高难池与 8 组/步噪声影响；`zero_var_groups` 与 `adv_nonzero_frac` 同步波动；机制链路（`gvpo_taca` aligned、kept 8/8、support/ESS/KL 稳定）保持正常。

### 9.6 文档落盘与持续维护（独立审查窗口指示，06:00 UTC）
- 已将独立审查窗口底稿落盘到仓库根目录（不触碰 1.7B 文件 `EXP_1P7B_REPORT.md` / `HANDOFF_A100_1P7B.md`）：
  - `EXP_4B_REPORT.md`（SHA256 `b2590dcb907d9039ab6ea88e226e34450b76ce17ed2d0036154c3d9bfb5981df`）
  - `PLAN_4X4090_MATRIX_AND_BUDGET.md`（SHA256 `b826e3630ee691c8c6c243b7e74eb951a1d889b070af43c01bc47e13545b8681`）
- **后续必做（按审查 P0 门槛）**：① 让 Arm A 80/80 跑完并 `summarize_run.py` + Drive 同步；② 同机同锁参（仅改 `gate5b.advantage_mode=group_centered`）跑 Arm B `qwen4b_arm2b_group_centered_80step` 80 步（注意 resume 跨段 `_runtime_evidence_superseded/` 去重）；③ Arm A/B `global_step_80` 经 `verl.model_merger` 导出合并 + 核验 `lora_alpha==32`，在独立 vLLM（`--max-model-len 24576 --dtype bfloat16 --enable-prefix-caching`）上跑锁定 `16384/24576` `eval_base_awm_unseen.py`，`--paired-baseline-dir runs/base_awm_unseen_20t_16k` 并对照 `S*` 20.70%，记录 `Avg@4`/paired CI/`protocol_error`/`non_protocol_error_pass_rate`/`n_infra_errors`/`dev_shm_leak`；④ 持续更新 `EXP_4B_REPORT.md` 与 `HANDOFF_4B.md`、同步 Drive 并 push（先 `git pull --rebase`）；⑤ 不在 A100-40GB 扩跑 C/D/E/F/G；4×4090 前勿直接沿用 `autodl_4x4090.yaml`（需先改 `fsdp2+bf16` 并做 2-step probe）。

### 9.7 Arm A 80/80 完结汇总（06:28 UTC）与 Arm B 启动（06:29:57 UTC；Arm B 后完成见 §11）
- **Arm A 最终结果**（`qwen4b_arm2b_gvpo_80step`，`rc=0`，manifest wall `13772.72s ≈ 3h49m33s`，watchdog wall `13832.2s`）：
  - `watchdog_summary`: `status=success`, `reason=process_exit`, `process_returncode=0`, `ready_after_s=213.5`, `shm.leak=false`, `sync={count:8, failures:0, final_ok:true, final_step:80}`；`/dev/shm` 仅 AWM server 自有根。
  - `validation_summary.json` SHA256 **`6b2f4331359d7fb37a7af473808287072faf118bce44045be93c80e579bc0527`**；已同步 Drive（`ARM_A_FINAL_SYNC_OK`）。
  - **timing**：`timing_s/step` mean `169.71s` / median `164.96` / min `111.72` / max `258.92`（gen mean `53.33`, update_actor `104.39`, weights `8.50`）；actor peak `17.65 GB alloc / 18.70 GB reserved`；心跳 GPU 峰值 `38,961 / 40,960 MiB`（95.1%）。
  - **机制**：`adv_hook` 80/80 行 `gvpo_taca`、all aligned + invoked；`total/kept_groups=640/640`、`kept_records=5120`、`advantages_abs_sum_total=763,990.34`、`rows_adv_nonzero=80/80`、`strict_zero=0`、`nonzero_cross_check_consistent=true`；`zero_var_groups=395`（61.7%）、`zero_var_groups_with_signal=107`（零方差组中 27.1%）；`adv_nonzero_frac` mean `0.4106`；`net_group_adv_mass_mean=-75.61`（total sum `-48,390.09`）；`hard_turn_count=919` / `exec=3072` / `good=21013`；`hard_turn_tok_ratio` mean `0.0520`（10 步块 `0.1074→0.0748→0.0596→0.0795→0.0443→0.0126→0.0169→0.0209`，末 10 步 2.09%）；`taca_b_x_z_mean/max=0`；`dropped_5xx=0`、`deduped_trajs=0`、`small_groups=0`。
  - **Turn 标签（80 步聚合）**：`hard` 919 轮 mean `-0.5236`（nonzero 100%、positive 0%）；`exec` 3072 轮 mean `-0.1663`（nonzero 22.1%、positive 0%）；`good` 21013 轮 mean `+0.0243`（nonzero 40.9%、positive 19.8%）。
  - **Actor/优化**：`actor_metrics` 1347 行全 `rsc_tis`、`fallback_count=0`、`sc_support_aligned_min=0.99999994`、`sc_support_unknown_max=0`、`q_mass≈1.0`、`l_norm=512`、`rsc_beta=0.01`、`rsc_lambda_leak=0.5`、`tis_cap=2.0`、`peak_vram_gib_max=17.65`；step 日志 `ppo_kl` mean `0.001921`、`grad_norm` mean `0.04566`、`ESS` mean `0.99671`（min `0.99576`）、`kl_loss` mean `0.002157`。
  - **轨迹证据**：`5163` 行（含异步预取/退出在途）；`boundary_modes normal 4285 / state_deficient 323 / param_missing 250 / tool_missing 305`；`topk_check 5163/5163` 通过、`infra_5xx_true=2`（`scr_2026_02400_operations_management_3_0_normal` step37、`scr_2026_01441_billing_and_invoicing_2_3_normal` step75，均 `r_task=null`/未进入 advantage，`adv/dropped_5xx=0`）、`max_turns_reached=50`、`verified_true=770`、`had_hallucinated_tool=99`；`version_span 0:1995/1:2457/2:587/3:111/4:11/5:1/6:1`，`trajectory_spans 1:1995/2:2457/3:587/4:111/5:11/6:1/7:1`，`staleness mean=0.7784/max=6.0`；`log_error_line_count=4`（2 次可恢复 per-prompt 错误：04:17:54 uid `79bc1c1c…`、06:16:27 uid `5ccb9081…`，对应 step 39/79 `evicted_samples=1.0`；watchdog `recoverable_log_error_ignored` 各 2 条，未中断训练）。
  - **训练批 reward 10 步块**：`-0.623 / -0.687 / -0.726 / -0.405 / -0.531 / -0.578 / -0.491 / -0.527`（前 30 步 mean -0.679，31-80 步 mean -0.511；非单调，仅作训练侧曲线，不等于 AWM-Unseen 提升）。
- **Arm B 已启动**：`qwen4b_arm2b_group_centered_80step`（2026-12-17 06:29:57 UTC，AWM 新 PID `179356`、health ok/`active_sessions=0`；watchdog PID `179500`，sync daemon PID `179501`）；与 Arm A 的 composed config 除输出/默认目录外**唯一差异为 `gate5b.advantage_mode: gvpo_taca → group_centered`**；`manifest` 已核验：`resume_mode=auto`、`steps=80`、`batch/mini=8/8`、`n=8`、`util=0.70`、`init_model=S*`、`gate5b.loss_mode=rsc_tis`、`b_max=0.0`、`c_hard=0.25`、`b_exec_enabled=true`、`filter_groups.enable=false`、`seed=2026`、`lora_alpha=32`。

---

## 10. 历史暂停交接（2026-12-17 06:35 UTC；已被 §11 最终完成记录取代）

### 10.1 历史状态与已完成资产（2026-12-17 06:35 UTC 快照）
- **用户指示暂停**；不再启动任何训练/评测/同步任务。当前 **无任何运行中的训练、AWM server、同步守护进程**。
- **关键事件**：Arm B 于 06:29:57 UTC 启动后约 1–3 分钟，原 A100-40GB runtime（host `aaa5182cde08`）被 Colab 回收/替换为 **CPU-only runtime**（新 host `6975a6d08621`，`COLAB_IMAGE_TYPE=cpu`、`COLAB_GPU=''`、无 `/dev/nvidia*`、无 `nvidia-smi`、Python 3.13、`/content` 为空盘、`/root/.venvs` 与 `/content/AsyncMCP-RL-v2` 消失）。**Arm B 未完成任何训练步，无有效 Arm B 结果**；旧 runtime 上的本地文件（含 Arm B 启动证据）不可访问，不得将其计入实验。
- **Arm A 已完整完成并安全落盘 Drive**（唯一有效 4B RL 结果）：
  - `runs/qwen4b_arm2b_gvpo_80step/`（Drive）：`validation_summary.json` SHA256 `6b2f4331359d7fb37a7af473808287072faf118bce44045be93c80e579bc0527`、`manifest.json`、`composed_config.yaml`、`verl_run.log`、`watchdog_summary.json`、`_runtime_evidence/`、`checkpoints/global_step_10..80`、`latest_checkpointed_iteration.txt`；80/80、`rc=0`、wall `13772.72s`、0 OOM/0 fatal、2 次可恢复 per-prompt 错误（step 39/79 `evicted_samples=1.0`）。
  - 其他已完成证据：`runs/qwen4b_preflight_dryrun/`、`runs/qwen4b_a100_probe_n8/`、`runs/qwen4b_a100_probe_n8_b8_util70/`；aborted 归档 `runs/qwen4b_arm2b_gvpo_80step_aborted_lowmem_start/`。
  - Drive 恢复资产：`runs/arm0_sft_s2/model/merged`（`S*`）、`hf_cache/Qwen3-4B-Instruct-2507`、`runs/pool_frontier_1200/pool_frontier_1200.jsonl`、`runs/pool_mixed_pure/pool_mixed_292.jsonl`、`awm_data/`、`repos/OpenEnv.tar.gz`、`runs/base_awm_unseen_20t_16k/`、`artifacts/awm_unseen_250.csv` + `awm_train_candidates.csv`。
- **文档已 push**：`EXP_4B_REPORT.md`、`PLAN_4X4090_MATRIX_AND_BUDGET.md`、`HANDOFF_4B.md`（commit `bc511a7`，1.7B 窗口后续 commit `f74cf30` 已在远端 `main`）；未触碰 `EXP_1P7B_REPORT.md` / `HANDOFF_A100_1P7B.md`。
- **历史未完成项（后已全部完成，见 §11）**：当时待恢复 Arm B 80 步、Arm A/B `global_step_80` 的 `verl.model_merger` 导出 + `lora_alpha==32` 核验、两臂配对 `AWM-Unseen-250` 评测（Base 17.40% / S* 20.70% 对照）与 A vs B 最终汇总；当时 B1 未清零，后续已随 4B A/B merge+eval 清零（B3/B5 仍未清零，见 §11 与 `PLAN_4X4090_MATRIX_AND_BUDGET.md`）。

### 10.2 历史环境恢复步骤（已于 2026-12-17 11:48–16:18 UTC 执行并完成，恢复见 §11；仅作归档）
1. **重新获取 A100**：请用户/总控给 `colab-mcp-3` 重新分配独立 A100 runtime（40GB 或 80GB；若 80GB 如实记录，不与 40GB 混算）。先核验 `nvidia-smi --query-gpu=name,memory.total`、hostname、uptime、`/content`、Drive 挂载；若仍 CPU-only 立即报告，不开跑。
2. **挂载/环境/资产恢复**：
   - `from google.colab import drive; drive.mount('/content/drive', force_remount=True)`；`git clone https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git /content/AsyncMCP-RL-v2`（HEAD 至少含 `f74cf30`/`bc511a7`）。
   - 用 `uv` 建 `/root/.venvs/gate5b-verl` 与 `gate5b-openenv`（参考 §9.1 与 `scripts/bootstrap_repro_env.py --print-install-commands` + `TUNING_AND_PITFALLS.md` §1；装 vllm 等非 `--no-deps` 步骤必须带 `--extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match` 并锁 `torch==2.14.0+cu130`；flash_attn 用 `v0.10.0` 预编译 wheel）；跑 `bootstrap_repro_env.py --check-env --profile verl/openenv` 与 live import。
   - 恢复资产到 `/content`：S* → `/content/AsyncMCP-RL-v2/runs/arm0_sft_s2/model/merged`；4B base → `/content/hf_models/Qwen3-4B-Instruct-2507`；`pool_frontier_1200.jsonl` → `/content/runs/pool_frontier_1200/`；`pool_mixed_292.jsonl` → `/content/runs/pool_mixed_pure/`；`awm_data` → `/content/awm_data`；`OpenEnv.tar.gz` 解压到 `/content`（得 `/content/OpenEnv`，验证 `git rev-parse HEAD = be4c71432b20570e2748c1c940ab942850a5ee60`）；`base_awm_unseen_20t_16k` → `/content/runs/base_awm_unseen_20t_16k`；冻结 CSV → `/content/frozen_csv/`（`awm_unseen_250.csv` SHA `546c4634…`、`awm_train_candidates.csv` SHA `f590c265…`）。
   - 为后续 merge/eval，把 Drive `runs/qwen4b_arm2b_gvpo_80step/`（至少 `checkpoints/global_step_80/`、`manifest.json`、`composed_config.yaml`、`validation_summary.json`、`_runtime_evidence/`）拷回 `/content/runs/qwen4b_arm2b_gvpo_80step/`。
3. **启动干净 AWM server**（`gate5b-openenv`）：`scripts/awm_env_server.py --openenv-dir /content/OpenEnv --awm-data-dir /content/awm_data --host 127.0.0.1 --port 18900 --shm-root /dev/shm --session-ttl-sec 600`，等 `/health` `ok=true`、`active_sessions=0`。
4. **重跑 Arm B（同锁参，仅 `group_centered`）**：先检查 Drive `runs/qwen4b_arm2b_group_centered_80step` 是否残留 06:29 启动的配置文件；若只有 manifest/config/watchdog 且无任何步数/checkpoint（预计），归档为 `qwen4b_arm2b_group_centered_80step_aborted_runtime_reset`（本地/Drive），避免与新一轮混淆。
   - 命令（`cwd=/content/AsyncMCP-RL-v2`，环境变量 `GATE5B_AWM_SERVER_URL=http://127.0.0.1:18900 GATE5B_SHM_DIR=/dev/shm PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0`）：
     ```text
     /root/.venvs/gate5b-verl/bin/python scripts/watch_run.py \
       --run-id qwen4b_arm2b_group_centered_80step \
       --run-dir /content/runs/qwen4b_arm2b_group_centered_80step \
       --drive-dir /content/drive/MyDrive/AsyncMCP-RL/runs/qwen4b_arm2b_group_centered_80step \
       --awm-url http://127.0.0.1:18900 --gpu-index 0 --sync-every-steps 10 \
       --startup-timeout 600 --stall-timeout 900 --gpu-idle-timeout 600 \
       --health-interval 20 --poll-interval 2 -- \
       /root/.venvs/gate5b-verl/bin/python scripts/train_verl.py \
         --hardware colab_1x_a100_40g --arm arm2b_rsc --steps 80 \
         --verl-dir /content/AsyncMCP-RL-v2/verl \
         --train-files /content/runs/pool_frontier_1200/pool_frontier_1200.jsonl \
         --val-files /content/runs/pool_mixed_pure/pool_mixed_292.jsonl \
         --out-dir /content/runs/qwen4b_arm2b_group_centered_80step \
         --override data.train_batch_size=8 \
         --override actor_rollout_ref.actor.ppo_mini_batch_size=8 \
         --override actor_rollout_ref.rollout.gpu_memory_utilization=0.70 \
         --override trainer.default_local_dir=/content/runs/qwen4b_arm2b_group_centered_80step/checkpoints \
         --override trainer.resume_mode=auto --override trainer.save_freq=10 \
         --override gate5b.advantage_mode=group_centered --override gate5b.b_max=0.0 \
         --override gate5b.c_hard=0.25 --override gate5b.b_exec_enabled=true \
         --override algorithm.filter_groups.enable=false \
         --override gate5b.loss_mode=rsc_tis --override gate5b.beta=0.01 --override gate5b.lambda_leak=0.5
     ```
   - **必须另起独立 rsync 守护**（45s 一次 `rsync -a --timeout=300 <run_dir>/ <drive_dir>/`）：`watch_run.py` 的 progress 以 `max_step_marker` 优先，首段行数进度会提前占用 bucket 1，导致 `global_step_10` 等 checkpoint 可能延迟到 step 20 才自动 sync；另请持续监控显存峰值（Arm A 实测 38,961/40,960 MiB = 95.1%）。
   - 启动后立即核验 manifest：`init_model.path` 为 S*、`trainer_mode=colocate_async`、`batch/mini=8/8`、`rollout_n=8`、`util=0.70`、`offload=false`、`gate5b.advantage_mode=group_centered`、其余与 Arm A 一致（composed config 全字段 diff 仅 `gate5b.advantage_mode` 与输出目录）；预估 ~3.5–4h。
5. **Arm B 完成后汇总**：`summarize_run.py --run-dir /content/runs/qwen4b_arm2b_group_centered_80step --hardware colab_1x_a100_40g`，同步 Drive。若中途触发 `resume_mode=auto`：当前 `scripts/summarize_run.py` 未合并 `_runtime_evidence_superseded/`（见 `PLAN_4X4090_MATRIX_AND_BUDGET.md` B4），须先修复或在汇总时跨段按 `step/uid` 去重合并后核验（否则会丢前半段证据）。
6. **导出合并 + lora_alpha 核验（Arm A & B 各自 `global_step_80`）**：
   - 先 `python -m verl.model_merger merge --help` 确认参数；预期：`/root/.venvs/gate5b-verl/bin/python -m verl.model_merger merge --backend fsdp --local_dir /content/runs/<run>/checkpoints/global_step_80/actor --target_dir /content/runs/<run>/merged_global_step_80`（Arm A 需先从 Drive 拷回 `global_step_80`）。
   - 清点输出权重/tokenizer/config，核验 `lora_alpha==32`/meta（`lora_train_meta.json`、合并后 config、如有 `gate5b_merge_meta.json`）并记录每个输出文件 SHA256、同步 Drive。
7. **配对 AWM-Unseen-250 评测（Arm A & B，锁定 16384/24576、T=0.6、4 seeds）**：
   - 在独立 vLLM（`gate5b-verl`：`vllm serve <merged_dir> --served-model-name <eval_model_name> --host 127.0.0.1 --port 8000 --max-model-len 24576 --dtype bfloat16 --enable-prefix-caching --gpu-memory-utilization 0.80`，40GB 可用；记录实际 util/concurrency；base 实测曾用 util0.90/concurrency48 on 80GB，40GB 建议先 concurrency 24–48 并观察显存）。
   - 用 `gate5b-openenv` python 跑：`scripts/eval_base_awm_unseen.py --config /content/AsyncMCP-RL-v2/configs/eval/awm_unseen.yaml --csv /content/frozen_csv/awm_unseen_250.csv --out-dir /content/runs/<eval_run_id> --model <eval_model_name> --local-model-path <merged_dir> --server http://127.0.0.1:8000 --openenv-dir /content/OpenEnv --awm-data-dir /content/awm_data --paired-baseline-dir /content/AsyncMCP-RL-v2/runs/base_awm_unseen_20t_16k`（Seed/TopK/预算走 config 默认；如需要显式 `--concurrency`）。记录 `avg_at_4`（`Avg@4`）、`paired_cluster_ratio_bootstrap` CI、`protocol_error_count`、`non_protocol_error_pass_rate`、`n_infra_errors`、`dev_shm_leak`、`wall_sec`，以及相对 S* `20.70%`（`runs/s2_sft_awm_unseen_20t_16k/summary.json`）对照；同步 Drive。
8. **收尾**：更新 `EXP_4B_REPORT.md`/`HANDOFF_4B.md`（A vs B 机制 + 配对评测分，作为 4×4090 前是否调参决策依据），同步证据 Drive；`git fetch https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git main` → 只暂存本窗口三份文档（**绝不提交/修改 1.7B 窗口的 `EXP_1P7B_REPORT.md`、`HANDOFF_A100_1P7B.md`**）→ HTTPS push `HEAD:main`（SSH 偶发 connection closed，勿用 SSH）。
- **禁止项提醒**：不在 A100-40GB 扩跑 C/D/E/F/G；不把 A100-40GB 结果混入 4×4090 论文主表；上 4×4090 前必须修复 `configs/hardware/autodl_4x4090.yaml` 的 `fsdp+fp32+offload=true` 默认并重做 2-step probe；继续只用 `colab-mcp-3`。

---

## 11. 最终完成记录（2026-12-17 16:18:55 UTC）

> 本节只同步客观实验状态；算法机制设计/实现记载未改动。

- **环境恢复与 Arm B 干净重跑**：A100-40GB host `3dfb81fe639e` 按 §10.2 恢复 `/root/.venvs`、S*、4B base、pools、awm_data、OpenEnv、frozen CSV、base_awm_unseen_20t_16k 与 Arm A `global_step_80`；旧 Arm B 残留归档 `runs/qwen4b_arm2b_group_centered_80step_aborted_runtime_reset`（仅 1 adv_hook/13 actor/116 traj、无 checkpoint）。Arm B `qwen4b_arm2b_group_centered_80step` 于 11:48:35 UTC 启动（同锁参，manifest `init_model=S*`、`advantage_mode=group_centered`、batch/mini=8、util=0.70、resume=auto、save_freq=10；与 Arm A composed_config 差异仅 advantage_mode 与输出目录）。
- **Arm B 完结（15:41:11 UTC）**：80/80 `rc=0`，wall `13901.9s`，watchdog `success/process_exit`，`shm.leak=false`；`validation_summary.json` SHA `11033d77a322e028cd988754e3bc63f111046b066f7aa137e36d63130e7e1be9`，Drive 同步一致；`global_step_10..80` 与 `_runtime_evidence` 已同步 Drive。机制终态：`adv_hook` 80/80 aligned，`total/kept_groups=640/233`（仅 mixed；`zero_var_groups=407` 全 drop；`zero_var_groups_with_signal=0`）、`kept_records=1864`、`rows_adv_nonzero=79/80`、`strict_zero=1`、`adv_nonzero_frac=0.9875`、`net_group_adv_mass_total_sum=+27885.06`；`topk 5144/5144`、`infra_5xx_true=0`；timing mean `169.56s/step`。
- **merge/PEFT**：Arm A/B `global_step_80` 均完成 `verl.model_merger` + PEFT `merge_and_unload`（`lora_alpha=32, r=32, merged_export=true, n_state_tensors=399`），merged 权重与 meta 已同步 Drive。
- **配对 AWM-Unseen-250 评测（4B，A100-40GB，concurrency=24，T=0.6，16384/24576，4 seeds，paired baseline `runs/base_awm_unseen_20t_16k`）**：
  - Arm A `qwen4b_eval_awm_unseen_A_step80_s2026`：**`Avg@4=26.20%`**（strict 26.20%，valid_only 26.31%）；vs Base `17.40%` **`+8.80 pp`** 95% CI `[5.60,12.04]` pp（显著）；vs `S*` `20.70%` **`+5.50 pp`** 95% CI `[2.51,8.50]` pp（复核显著）；per-seed `27.2/26.8/25.6/25.2%`；`infra=4/1000`、`protocol_error=44/1000 (4.4%)`、`non_protocol_error_pass_rate=27.52%`、`budget_truncation=0`、`dev_shm_leak=0`、wall `749.8s`；summary SHA `95d3c5fb...`。
  - Arm B `qwen4b_eval_awm_unseen_B_step80_s2026`：**`Avg@4=25.40%`**（strict 25.40%，valid_only 25.50%）；vs Base **`+8.00 pp`** 95% CI `[4.71,11.39]` pp（显著）；vs `S*` **`+4.70 pp`** 95% CI `[1.52,7.86]` pp（复核显著）；per-seed `26.4/25.2/25.2/24.8%`；`infra=4/1000`、`protocol_error=49/1000 (4.9%)`、`non_protocol_error_pass_rate=26.82%`、`budget_truncation=0`、`dev_shm_leak=0`、wall `719.6s`；summary SHA `1f426388...`。
  - **A vs B**：`+0.80 pp`，95% CI `[-0.70,+2.40] pp`（不显著；A 数值更高）。
- **最终汇总与边界**：Drive `runs/qwen4b_stage3_4_automation_summary.json`（finished 2026-12-17T16:18:55Z，SHA `49908a33...`）。4B Arm A/B 均较 Base 与 `S*` 显著正收益；A vs B 不显著。B1（4B A/B merge+eval）、B2（1.7B 四路径 GPU 冒烟）、B4（summarize 修复+resume 2+2）均已清零；**B3（autodl_4x4090.yaml 显式 fsdp2/bf16 + 实机 probe）与 B5（environment.lock 补 streaming_dataloader.py）仍未清零，且当前无 4×4090 实机 → 4×4090 正式主矩阵暂缓/NO-GO 依旧**。旧暂停状态（§10）仅作历史保留。
