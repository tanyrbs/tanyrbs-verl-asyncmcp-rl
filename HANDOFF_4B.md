# HANDOFF_4B — 4B S* A100 独立窗口任务书（4B 主实验）

> 更新：2026-12-17（本地工作区 `D:\00_project\AsyncMCP-RL-v2`，基线 `master @ 46c3987`，已 push）  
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

## 8. 本窗口当前立即动作清单

1. 读取本文件 + `AGENTS.md`/`HANDOFF.md`/`PROTOCOL.md`/`DECISIONS.md`/`TUNING_AND_PITFALLS.md`；用 `colab-mcp-3` 检查第二张 A100（型号/显存/GPU 数/uptime/Drive）并先向用户报告。
2. 恢复 repo/venvs/S*/pools/awm_data/OpenEnv/AWM server（§3）；验证 `/health`、`/dev/shm`、`py_compile`、`--dry-run` 与 manifest `init_model=S*`。
3. 跑 2-step probe（§4），锁定并记录配置；更新 `HANDOFF_4B.md`/run summary 并 push。
4. 顺序跑 Arm A 与 Arm B 各 80 steps（§5），每 10 步检查 checkpoint/Drive 同步与错误；完成即汇总。
5. 导出 checkpoint、跑两臂配对 AWM-Unseen-250 评测（§6），汇总后向用户报告，并等待/按指示进入 4×4090 最终实验（§7）。
6. 全程：动作前中文说明；独立窗口/独立卡隔离；每阶段保存证据并同步；绝不伪造/跨硬件混算结果。
