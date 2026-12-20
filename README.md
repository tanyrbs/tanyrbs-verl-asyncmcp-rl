# AsyncMCP-RL-v2

> **当前状态（2026-12-18 同步；实验状态基线 2026-12-17 16:21 UTC）**：已完成 Colab `1×L4` 真实环境 **Step 0 探针（P1–P4）**、**Sync 1-step / `colocate_async` 2-step / Stage 2 20-step `n=8` Pilot**、`A100-SXM4-40GB` **`16384/24576 + offload_policy=false` 2-step 探针**（`runs/a100_probe_16k_nooffload`）、**`A100-SXM4-80GB` 锁定口径 Base `AWM-Unseen-250`**（`runs/base_awm_unseen_20t_16k`，`Avg@4=17.40% [13.13%, 21.81%]`）、**12,000 条真实 OpenEnv Screening**（产出主池 `runs/pool_frontier_1200/pool_frontier_1200.jsonl` SHA `b4a7bf62...` 与严格 mixed 对照池 `pool_mixed_292` SHA `b6ad357d...`）、**`S1` Arm 0 SFT 全闭环与配对评测**（`runs/s1_sft_awm_unseen_20t_16k`，**`Avg@4=19.20%`**, 相对 Base **`+1.80 pp [+0.40, +3.31]`** 统计显著）、**`S2-Hybrid` 强教师 SFT 全闭环与配对评测**（`runs/s2_sft_awm_unseen_20t_16k`，**`Avg@4=20.70% [16.10%, 25.50%]`**, 相对 Base **`+3.30 pp [+1.77, +5.00]`** 强统计显著，相对 `S1` `+1.50 pp`；全部备份 Drive）。`Thinking-2507` 教师已在 2048/4096 两档同 40 题实测淘汰（`DEC-025`），不再切换新教师；**正式锁定唯一 RL 起点 `S* = runs/arm0_sft_s2/model/merged`**。**A100-40GB 单卡阶段已完成（2026-12-17，`DEC-031`）**：1.7B 9 次 2-step probe、A/B/C/E1/E2/G/D 10 步消融、Arm1/Arm2a 3 步冒烟、resume 2+2、PEFT merge 与 AWM-Unseen-250 sanity（Base `11.20%` vs ArmA `11.10%`，paired `-0.10pp`，仅机制/工程证据，无质量增益）；**4B `S*` Arm A/B 80/80 步、merge 与配对 AWM-Unseen-250 完成**：Arm A（`gvpo_taca`）`Avg@4=26.20%`（vs Base `+8.80pp [5.60,12.04]`；vs `S*` `+5.50pp [2.51,8.50]`），Arm B（`group_centered`）`25.40%`（vs Base `+8.00pp [4.71,11.39]`；vs `S*` `+4.70pp [1.52,7.86]`），A vs B `+0.80pp` CI `[-0.70,+2.40]`（不显著）；均为 A100-40GB `preliminary`，不混入 4×4090 论文主表。**当前无 4×4090 实机**：B3（`autodl_4x4090.yaml` 显式 `fsdp2+bf16` + 实机 P0-0 probe）与 B5（`environment.lock` 补 `streaming_dataloader.py`）未清零，4×4090 主矩阵 NO-GO；训练臂 BFCL v4 / τ²-bench finalist 评测与 1.7B G 的 `b_x_z` 投影（`b_max=0.20` 未触发，未验证）仍未完成。详见 [HANDOFF.md](HANDOFF.md)、[DECISIONS.md](DECISIONS.md) `DEC-031`、[EXP_4B_REPORT.md](EXP_4B_REPORT.md)、[EXP_1P7B_REPORT.md](EXP_1P7B_REPORT.md)、[PLAN_4X4090_MATRIX_AND_BUDGET.md](PLAN_4X4090_MATRIX_AND_BUDGET.md) 与 [TUNING_AND_PITFALLS.md](TUNING_AND_PITFALLS.md)。

> **Phase 3 Round 2 状态（2026-12-19，commit `5ed4df5` 已推送，Wave 1A 完成、Wave 1B 运行中）**：TACA-v2 A1 + A3c + P0-1..P0-6 已提交（`5ed4df5`，`git_dirty=false`，L1 8/8 绿）；**Wave 1A 干净重评**：`S* 19.90%`、旧 Arm A `25.10%`、旧 Arm B `26.60%`（干净重评 B>A：headline B−A `+1.50pp [+0.10,+3.05]`；固定非协议 n=944 B−A `+1.27pp`，McNemar p=0.096）；**2-step sync/async smoke 通过**（rc=0，`sc_train_head_mass≈0.9998–1.0`，`d_kl≈1.4–1.8e-3`，A1 命中且零偏差、失败轨不翻正）；**Wave 1B 进行中**：`wave1b_driver_v2.py` 同步串行跑 `Arm-S0`→`S1`→`S2`（每臂 50 步 sync、`beta=0.01`；S0 于 `03:26:45Z` 启动、`03:56Z` 9/50 步、`03:58:59Z` 完成 `global_step_10` 本地/Drive 11/11 文件同步、`04:03Z` 12/50 步）；冻结 Track B 边界集 v1（60 题×4 seeds=240）、静态子集 v1（`read_only_proxy_strict` 仅 5 题/20 条作辅助观察）、gate policy v1 与工具均同步 Drive `artifacts/`。详见 [HANDOFF.md](HANDOFF.md) 顶部实盘进度、[DECISIONS.md](DECISIONS.md) `DEC-032`/`DEC-033`。

> **Phase 3 Round 3 状态（2026-12-20，`Arm-P1-Fixed` 已提交；尚无 P1 GPU 结果）**：Wave 1B 三臂 50 步 `sync` 完成并终审：`S0 24.40% / S1 25.30% / S2 24.70%`，`protocol_error 9.9% / 6.1% / 5.2%`；`S*-Valid` 无偏口径 `S0 vs S* +2.30pp (n=827, p=0.0066)`、`S1 +1.33pp`、`S2 +0.72pp`，`S1/S2` Headline 领先来自协议修复加速而非真解题，且因单侧 A1 无守恒回填 + A3c 抬升 `norm_mixed` 权重导致 Eval 均长相对 `S*` `+38%`、`S* 4/4` 跌至 `92.11%`（详见 `phase3_research/round3_wave1b_review.md` 与 `round3_carbon_review.md`）。Carbon 红队裁决 `CONDITIONAL GO`（4 项必改）；`Arm-P1-Fixed`（TACA-v2.1：`gate5b.match_protect_redistrib_cap` 默认 `0.0`/Arm-P1 `1.5`，因果故障掩码 `fault_m` + Post-Clip `headroom` 反向定标精确零和，5 文件 `+99/−16`）已实现并通过 L1 9/9（含 `train_verl.py --dry-run` manifest）与真实 4B Wave 1B 批次 CPU 离线重放（`α=0` 与 S0 逐 bit max diff `0.0`、`redistributed/saved=1.000`、误差 ≤`2.4e-4`；仅搬动 mixed 组约 `2.6%–2.8%` 梯度质量，L4+1.7B 只可作机制验证）。下一阶段计划见 `HANDOFF.md` 顶部与 `DECISIONS.md` `DEC-035`..`DEC-037`（Colab L4 1.7B 机制档 / AutoDL 4×32GB 4B 矩阵；4×4090 仍无实机 NO-GO）。

多轮有状态 MCP 工具智能体 RL（`Qwen3-4B-Instruct-2507` + `verl@9cd40aa` v1 + Ray + TransferQueue + `OpenEnv@be4c714` AWM-1K）。

> **算法口径（诚实表述）**：默认 `gate5b.advantage_mode=gvpo_taca`、`b_max=0.0`、`loss_scale_factor=512`（全臂固定）、`algorithm.filter_groups.enable=false`（Scheme A，保留 `0/8` 零方差组）。默认 `b_max=0.0` 检验的是确定性 `hard`/`exec` 轮级重加权 + 零方差组恢复；`b_max=0.20` 为可选 TACA `b_x_z` 投影消融，`c_hard=0` / `b_exec_enabled=false` 分别消融 `hard` / `exec` 重加权，`group_centered` 为纯 Dr.GRPO 对照；Scheme B 消融显式 `filter_groups.enable=true` 并对照 `turn_metric`（仅编码 `r_task` 类别 + `hard` 轮掩码；`exec` 位已移除）与 `r_task`。

- 目标、核心思想与硬约束：[PROTOCOL.md](PROTOCOL.md)
- 当前设计 / 实验矩阵 / 真实配置与验证边界：[DESIGN_v2.md](DESIGN_v2.md)
- 待拍板事项：[DECISIONS.md](DECISIONS.md)
- 结构说明 / 交接：[STRUCTURE.md](STRUCTURE.md)、[HANDOFF.md](HANDOFF.md)
- 工程提速、调优经验与踩坑实录（独立文档）：[TUNING_AND_PITFALLS.md](TUNING_AND_PITFALLS.md)
- 历史快照（冻结，不改写旧结论）：[DESIGN_v1.md](DESIGN_v1.md)、[SFT_RL_DESIGN_v1.md](SFT_RL_DESIGN_v1.md)

## 目录
- `configs/`：`base.yaml` + `hardware/{autodl_4x4090,colab_1x_a100_80g}.yaml` + `arms/{arm0_sft,arm0_rl,arm1_dapo,arm2a_sfc,arm2b_rsc}.yaml` + `eval/{awm_unseen,bfcl_v4}.yaml`；运行时按 `base <- hardware <- arm <- overrides` 用 OmegaConf 组合。
- `src/gate5b/`：agent loop、共享 prompt/schema、`tool_env.py`（纯 stdlib 异步 `ToolEnv` 协议、线程池状态机与统一 `truncate_obs_text`）、`env_adapter.py`、reward、advantage（默认 `gvpo_taca`）、RSC loss 钩子、boundary/pool 构建、Arm0 SFT 构建、统计、telemetry、runner（`runner.py` 为兼容 façade + `runner_*.py` 子模块）。
- `scripts/`：`train_verl.py`（训练主入口）、`eval_base_awm_unseen.py`、`eval_base_bfcl.py`、`build_arm0_sft_dataset.py`、`train_arm0_sft.py`、`export_arm0_messages.py`、`build_prod_pool_2000.py`、`merge_pool_outcomes.py`、`run_screening_k4.py`、`run_teacher_thinking_rollouts.py`、`awm_env_server.py`、`bootstrap_repro_env.py`、`audit_tool_schema_lengths.py`、`watch_run.py`（统一 GPU/AWM/shm/Drive 看门狗）。
- `verl/`：项目内置的固定 verl 源码（baseline `verl@9cd40aa` + 5 文件插件 hooks；不再单独 clone、不再打 patch；随项目一起 commit/push）。
- `runs/<run_id>/manifest.json`：统一记录 resolved config、git SHA、数据 SHA256、关键参数与日志路径。

## 拉取与环境准备

### 1) 本仓库（项目 + verl 一体化）
项目代码和带改动的 verl 源码在**同一个仓库**：仓库根是项目（`configs/`、`src/gate5b/`、`scripts/`、文档），`verl/` 子目录是固定 verl 源码。clone 一次即可（每次训练的 `manifest.json` 记录 `git_head`；`runs/`、`hf_cache/`、`models/`、`OpenEnv/` 不入库）：

```bash
git clone https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git AsyncMCP-RL-v2
cd AsyncMCP-RL-v2
git checkout <commit-or-tag>
```

### 2) verl（项目内置 `verl/`，无需第二次 clone / 无 patch）
`verl/` 是 baseline `verl@9cd40aa` 的源码 + 5 文件插件改动，随项目 git 管理；`environment.lock` 记录 baseline/快照标识与 5 文件 SHA256。

```bash
python scripts/bootstrap_repro_env.py --ensure-verl-readonly   # 校验内置 verl/ 文件 hash
# 训练时传 --verl-dir ./verl（或 export VERL_DIR="$PWD/verl" / GATE5B_VERL_DIR）
```
- 以后每次改 verl：直接修改 `verl/...` → 与项目一起 `git commit` / `git push`（不再有独立 verl repo / patch 文件）。
- `bootstrap_repro_env.py` 从 `environment.lock` 读取 `verl_source = "in-repo"` / `verl_path = "verl"`；`--print-install-commands` 生成的脚本会直接 `pip install -e "$PWD/verl"`，不再 clone verl。

### 3) OpenEnv（固定 `be4c714`）
```bash
python scripts/bootstrap_repro_env.py --ensure-openenv-readonly "$HOME/OpenEnv-pinned"
# 等价于 git clone https://github.com/meta-pytorch/OpenEnv.git && checkout be4c71432b20570e2748c1c940ab942850a5ee60
```

### 4) 三隔离 venv
`environment.lock` 是唯一版本来源（`verl` / `openenv` / `bfcl` 三个 profile）：

```bash
python scripts/bootstrap_repro_env.py --print-install-commands > /tmp/install_env.sh
bash /tmp/install_env.sh       # $WORK_ROOT 默认 $HOME/.venvs；生成 gate5b-verl / gate5b-openenv / gate5b-bfcl，
                               # 已内置全部 --no-deps 缺失运行时依赖（torchdata/jinja2/openai/transformers/v0.10.0 flash_attn 等）与 live import 强校验
# 如需单独复检各 venv：
"$HOME/.venvs/gate5b-verl/bin/python" scripts/bootstrap_repro_env.py --check-env --profile verl
```
Windows 本地只做 CPU/静态检查；训练与真实评测在 Linux（Colab / AutoDL）执行。

## 快速使用
```bash
# RL 训练 dry-run / 启动（arm/hardware 一行切换；--dry-run 只组合配置与 manifest）
# 数据：configs 默认 runs/pool_frontier_1200/pool_frontier_1200.jsonl / runs/awm_unseen_250.jsonl 未随仓库提交，
# compose 与 --dry-run 都要求数据文件真实存在；先用 build_prod_pool_2000.py / merge_pool_outcomes.py 生成，
# 或用 --train-files / --val-files 传入真实 JSONL/parquet。
# 模型起点：Arm1/2a/2b 的 config 默认 gate5b.init_model_path=runs/arm0_sft_s2/model/merged（锁定 S*）
# （目录不存在会在 compose 阶段 fail-closed；可显式 --model-path 覆盖）；Arm0-RL 为 null，默认 Base。
# 单卡 A100-80GB 用 --hardware colab_1x_a100_80g（fsdp2/bf16/offload_policy=false/util=0.55）。
python scripts/train_verl.py --hardware colab_1x_a100_80g --arm arm2b_rsc \
  --verl-dir "$PWD/verl" --train-files runs/pool_frontier_1200/pool_frontier_1200.jsonl \
  --val-files runs/awm_unseen_250.jsonl --out-dir runs/arm2b_80step --dry-run

# 长跑看门狗（启动/附着进程 + AWM/GPU/shm 健康 + 每 N 步自动 Drive rsync）
python scripts/watch_run.py --run-id arm2b_80step --run-dir runs/arm2b_80step \
  --drive-dir /content/drive/MyDrive/AsyncMCP-RL/runs/arm2b_80step --sync-every-steps 10 -- \
  python scripts/train_verl.py --hardware colab_1x_a100_80g --arm arm2b_rsc --steps 80 \
  --verl-dir "$PWD/verl" --out-dir runs/arm2b_80step

# Arm 0 SFT 数据与训练（默认输出 runs/arm0_sft/model/merged + gate5b_merge_meta.json）
# 已验证默认：per-device batch=1, grad_accum=16, bf16（--no-bf16 可关）；
# 注：当前锁定的 S* 权重复用 runs/arm0_sft_s2/model/merged；<|im_end|> 标签修复仅对新 SFT 训练生效。
python scripts/build_arm0_sft_dataset.py --trajectories <rollouts.jsonl> --out-dir runs/arm0_sft
python scripts/train_arm0_sft.py --config configs/arms/arm0_sft.yaml --dataset runs/arm0_sft/arm0_sft_train.jsonl

# 评测（默认跑 /content 目录约定，可用 --model / --out-dir 等覆盖）
python scripts/eval_base_awm_unseen.py --config configs/eval/awm_unseen.yaml \
  --csv data/frozen/awm_unseen_250.csv --out-dir runs/base_awm
python scripts/eval_base_bfcl.py --config configs/eval/bfcl_v4.yaml --run-idx 1
```

## 模型与数据存储

| 资产 | 默认位置 / 解析顺序 | 说明 |
| :--- | :--- | :--- |
| Base 模型 `Qwen/Qwen3-4B-Instruct-2507` | `--model-path` > `GATE5B_MODEL_PATH` > `<repo>/hf_cache/Qwen3-4B-Instruct-2507` > `<cwd>/hf_cache/Qwen3-4B-Instruct-2507` > `/content/drive/MyDrive/AsyncMCP-RL/hf_cache/Qwen3-4B-Instruct-2507` > `/content/hf_models/Qwen3-4B-Instruct-2507` > HF id | `runner_runtime.resolve_model_path_info`；`hf_cache/` 已在 `.gitignore`；大权重不入库 |
| Arm 0 SFT merged（锁定 `S*`） | `runs/arm0_sft_s2/model/merged/`（S2-Hybrid，附 `gate5b_merge_meta.json`）；历史 `S1` 保留于 `runs/arm0_sft/model/merged/` | Arm1/2a/2b 的 `gate5b.init_model_path` 默认指向锁定 `S*`；Arm0-RL 为 `null` 走 Base；`S1`/`S2-Hybrid` 实测 `Avg@4` 分别为 `19.20%` / `20.70%`（相对 Base `17.40%`） |
| RL 运行目录 | `runs/<run_id>/`：resolved config、`manifest.json`、日志、checkpoint、`_runtime_evidence` | checkpoint 目录由 `--out-dir`/`trainer.default_local_dir` 决定；checkpoint 不入库 |
| 冻结数据（只读） | `data/frozen/awm_train_candidates.csv`、`data/frozen/awm_unseen_250.csv`（SHA 见 `EXPECTED_SHA256.txt`） | 禁止修改/重写；禁止直接喂 CSV 给 verl |
| 训练/验证 JSONL | 配置默认 `runs/pool_frontier_1200/pool_frontier_1200.jsonl`、`runs/awm_unseen_250.jsonl` | 主池由真实 screening 产出（`runs/pool_frontier_1200/`），或经 `--train-files` / `--val-files` 显式传入真实路径 |
| 原始 AWM 数据 | Drive `/content/drive/MyDrive/AsyncMCP-RL/awm_data/`；评测脚本默认 `--awm-data-dir /content/awm_data` | 429 MiB 原始 AWM-1K |
| 评测输出 | AWM：`--out-dir`（示例 `/content/awm_runs/...`）；BFCL：`/content/bfcl_runs/`、`/content/logs/` | 建议把需要保留的结果同步回 Drive |

常用环境变量：`VERL_DIR` / `GATE5B_VERL_DIR`、`GATE5B_MODEL_PATH`、`GATE5B_SHM_DIR`（默认 `/dev/shm`）、`GATE5B_AWM_SERVER_URL`（服务端与客户端默认端口均已统一为 `18900`，仍建议显式导出 `http://127.0.0.1:18900`）、`GATE5B_EVIDENCE_DIR`、`OPENENV_DIR`、`AWM_DATA_DIR`、`WORK_ROOT`。

## Google Drive 资产登记与上传 / 下载

约定根目录：**`/content/drive/MyDrive/AsyncMCP-RL/`**（Colab 挂载路径；Windows 本地可用 `orca drive` 直接检索与读取）。当前已核验持久化资产：

```text
MyDrive/AsyncMCP-RL/
├── hf_cache/Qwen3-4B-Instruct-2507/   # Base 模型权重 (~7.6 GiB)
├── awm_data/                          # 原始 AWM-1K *.jsonl (~429 MiB)
├── artifacts/                         # awm_clean_100.json、awm_clean_1000.json、awm_train_candidates.csv、awm_unseen_250.csv、awm_unseen_audit.json
├── baseline_eval_base_w0/2026-12-15_0050/   # 真实 Base W0 基线归档（均通过 MANIFEST.sha256 精确核验）
│   ├── MANIFEST.sha256                      # 全量文件 SHA256 清单
│   ├── awm_runs/base_avg4/                  # AWM-Unseen-250 Base Avg@4=21.60% [16.21%, 27.35%]（历史 max_turns=6 口径；summary.json SHA e8edda21...）
│   ├── bfcl_runs/run1/                      # BFCL v4 Path B Run 1 20类 raw=66.55%（summary_scores.json SHA a16515ac...；false_refusal.json SHA 4b272ec8...）
│   ├── local_evidence_extra/                # multi_turn long_context / miss_func / miss_param 压缩结果与得分
│   └── artifacts/ & logs/                   # awm_unseen_250.csv (546c4634...)、bfcl_run1.sh、历史 eval 脚本与日志
├── runs/                              # Colab 1×L4 / A100 实证实验归档（v2 主线）
│   ├── step0_probe/                         # Step 0 探针 P1–P4（summary.json SHA 2e59147f...）
│   ├── gpu_sync_1step_fsdp2/                # 1×L4 全量 4B Sync 1-step（manifest.json SHA 79872bef...）
│   ├── gpu_async_2step_fsdp2/               # 1×L4 全量 4B colocate_async 2-step（manifest.json SHA b66057da...）
│   ├── pilot_20step_n8_fsdp2/               # 1×L4 Stage 2 20-step n=8 Pilot（pilot_summary.json SHA 20954d1c...）
│   ├── base_awm_unseen_20t/                 # A100 Base AWM-Unseen-250 过渡 8192/16384 口径（Avg@4=18.20%，summary.json SHA de9a9d10...）
│   ├── base_awm_unseen_20t_16k/             # A100-80GB Base AWM-Unseen-250 锁定 16384/24576 配对基线（Avg@4=17.40%，summary.json SHA d72e5571...）
│   ├── pool_screening_rollouts/             # A100-80GB 3,000 候选 12,000 轨迹真实 OpenEnv screening（manifest SHA 89c744ad...）
│   ├── pool_frontier_1200/                  # 正式 80-step 高多样性主池（1,200 题 / 721 环境 / 16.5% 66/66/66 boundary，SHA b4a7bf62...）
│   ├── pool_mixed_pure/                     # 严格 mixed-only 对照/辅助池（292 题，SHA b6ad357d...）
│   ├── arm0_sft/                            # S1 Self-RFT 655 条精选集（SHA aff8df6e...）+ merged 权重（lora_alpha==32, meta SHA 59df3a6a...）
│   ├── s1_sft_awm_unseen_20t_16k/           # S1 锁定 16384/24576 配对 AWM-Unseen-250（Avg@4=19.20%, +1.80pp [+0.40,+3.31], SHA 33b350a9...）
│   ├── s2_teacher_pilot/                    # S2 非思考 Instruct-2507 40 题 pilot（4/40=10.0%, 6/80=7.5%, candidates SHA 839c1f4c...）
│   ├── s2_teacher_pilot_think/              # S2 Thinking-2507 2048 pilot（2/40, 63.75% 截断, SHA 2265003d...；淘汰）
│   ├── s2_teacher_pilot_think_4k/           # S2 Thinking-2507 4096 pilot（4/40=10.0%, 802.3s 7x 耗时, SHA 302bf826...；淘汰）
│   ├── s2_teacher_frontier_instruct_partial/# S2 非思考 Instruct-2507 部分扩量归档（122/986=12.4%, 备选保留不混池）
│   ├── arm0_sft_s2/                         # S2-Hybrid 727 条数据集（SHA a5fce011...）+ merged 权重（锁定 S*，lora_alpha==32, meta SHA c042eaea...）
│   ├── s2_sft_awm_unseen_20t_16k/           # S2-Hybrid 锁定 16384/24576 配对 AWM-Unseen-250（Avg@4=20.70%, +3.30pp vs Base, SHA e003e590...）
│   └── a100_probe_16k_nooffload/            # A100 40GB 16384/24576 + offload_policy=false 2-step 实证（manifest.json SHA c52a4dcc...）
├── audit_logs/                        # 历史 BFCL / vLLM 审计日志
├── repos/                             # OpenEnv.tar.gz、verl_src.tar.gz（历史快照；新流程优先 GitHub）
└── colab_validation/ envs/ local_to_colab/ scripts/ wheelhouse/   # 历史 Colab 辅助目录
```

| Drive 资产 | 关键文件与 SHA256 | 核验状态 / 备注 |
| :--- | :--- | :--- |
| **Base W0 BFCL v4 Path B (Run 1)** | `baseline_eval_base_w0/2026-12-15_0050/bfcl_runs/run1/summary_scores.json` (`a16515ac48421f986044d9c046b1ab395e9e07bb21fea6c13aa7636bc1d9ea9c`)；`false_refusal.json` (`4b272ec83a695cd30ba030b9ad01febe845d0d339b28ff19621b9af586c89576`) | 20 类 4,906 题 raw `66.55%`（Non-Live `89.50%` / Live `78.32%` / Hallucination `82.83%` / Multi-Turn `21.75%` / Memory `18.06%`）；可直接复用 |
| **Base W0 AWM-Unseen-250 (历史 6-turn)** | `baseline_eval_base_w0/2026-12-15_0050/awm_runs/base_avg4/summary.json` (`e8edda215d878f36b2ec89a3de05462b97f7a59a696c18155ad28871ab4a0e8b`)；`manifest.json` (`f71ccbb9278fd30dde874d83a7b60f3fb6f89b2fda1361fe12f9953652d53226`) | `Avg@4=21.60%` `[16.21%, 27.35%]`、`infra=0`；历史 `max_turns=6` 口径，横向对比新 `max_turns=20` 臂前在 A100 补跑新版 Base |
| **Step 0 探针 (P1–P4)** | `runs/step0_probe/summary.json` (`2e59147fc5be0b7bc9bbcb443b0e795983bbe06fe8f312912d63eb065998a9d5`) | 真实 `OpenEnv@be4c714` + `Qwen3-4B-Instruct-2507` tokenizer 全通 |
| **GPU Sync 1-step & Async 2-step** | `runs/gpu_sync_1step_fsdp2/manifest.json` (`79872bef...`)；`runs/gpu_async_2step_fsdp2/manifest.json` (`b66057da...`) | `1×L4` 全量 4B FSDP2 `bf16 + offload_policy=true` 闭环零 OOM |
| **Stage 2 20-step `n=8` Pilot** | `runs/pilot_20step_n8_fsdp2/pilot_summary.json` (`20954d1cbf7a50052d5bdd800138ab2954683dd4f49ab1c5eac7a5c32960bba8`) | `1×L4` 40 组 / 326 轨迹，GVPO-TACA 机制梯度恢复有效组 `4.5×`（机制信号，非最终指标提升；GiGPO 锚点率 `0.0%` 归档） |
| **A100-80GB Base AWM-Unseen (锁定 16384/24576)** | `runs/base_awm_unseen_20t_16k/summary.json` (`d72e55713a6f471d4b471f31703e117ded82e1018a8e6b3e332a8da42ec75613`)；`manifest.json` (`127fc9d860f8474e0dbc95fb852a303ed2fbb4791773da85cd37dcfdbb50c7bc`) | **`Avg@4=17.40%` `[13.13%, 21.81%]`**（`406.8s`，`concurrency=48`，`infra=0`，`dev_shm_leak=0`，`assistant/obs_trunc=0`）；正式配对基线 |
| **A100-80GB S1 Self-RFT AWM-Unseen (锁定 16384/24576)** | `runs/s1_sft_awm_unseen_20t_16k/summary.json` (`33b350a99b6bba29b3ed840cb231d17763fd1dfcd65690c45336873c5f031c62`)；`arm0_sft/model/merged/gate5b_merge_meta.json` (`59df3a6a...`) | **`Avg@4=19.20%`（相对 Base `+1.80 pp`, 95% paired CI `[+0.40, +3.31]` 统计显著）**，`protocol_error 17.9%→15.2%`，`dev_shm_leak=0`，永久保留 |
| **A100-80GB S2-Hybrid AWM-Unseen (锁定 16384/24576，`S*`)** | `runs/s2_sft_awm_unseen_20t_16k/summary.json` (`e003e590...`)；`arm0_sft_s2/model/merged/gate5b_merge_meta.json` (`c042eaea...`) | **`Avg@4=20.70%` `[16.10%, 25.50%]`（相对 Base `+3.30 pp [+1.77, +5.00]` 强统计显著，相对 S1 `+1.50 pp`）**，`463.0s`，`n_infra=2`，`dev_shm_leak=0`；正式锁定 `S* = runs/arm0_sft_s2/model/merged` |
| **A100 Base AWM-Unseen (过渡 8192)** | `runs/base_awm_unseen_20t/summary.json` (`de9a9d10aaa1dfae0c2693eb5a455988a8c153da06491af066d017d8d06c0158`)；`manifest.json` (`463824e706ff616ba664fff6ff64a58e24adb8ff09945b86d344c06e3cf70527`) | `Avg@4=18.20%` `[13.91%, 22.61%]`（`435s`，Option A `protocol_error=17.6%`，`max_turns=20`）；历史过渡归档 |
| **A100 40GB `16384/24576` 2-step 实证** | `runs/a100_probe_16k_nooffload/manifest.json` (`c52a4dcc55ae1063c873028cdab6fbb4488c2b135eeb5ceaa45e27146a6251d9`)；`verl_run.log` (`1e729bb4583a04f58c04ae80b0a18ff6c245c225d45f259180f0d519457783db`) | `fsdp2 bf16 offload_policy=false` 零 OOM，稳态 `51.2s/step`，峰值 VRAM `15.87/16.73 GB`（`<42%`），`sc_support_aligned=1.0` |

### Colab：挂载、下载、上传
```python
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/AsyncMCP-RL'
```
```bash
# Drive -> Colab 本地盘（推荐：先从 Drive 拷到 /content 本地盘再加载，避免直接从 Drive 读大权重）
mkdir -p /content/hf_models
cp -r "$DRIVE/hf_cache/Qwen3-4B-Instruct-2507" /content/hf_models/
cp -r "$DRIVE/awm_data" /content/awm_data
cp "$DRIVE/artifacts/awm_unseen_250.csv" /content/awm_unseen_250.csv

# 训练/评测产物 -> Drive 备份
mkdir -p "$DRIVE/runs"
rsync -ah --info=progress2 runs/<run_id>/ "$DRIVE/runs/<run_id>/"
rsync -ah --info=progress2 /content/awm_runs/ "$DRIVE/runs/awm_runs/"
```
说明：`runner_runtime.resolve_model_path_info` 的候选路径已包含 Drive 的 `hf_cache` 和 `/content/hf_models`；但推荐上面先 `cp` 到本地盘，再用 `--model-path` / `GATE5B_MODEL_PATH` 指向本地路径（如 `/content/hf_models/Qwen3-4B-Instruct-2507`）。下载/同步也可用 `gdown` / `rclone` 操作同一 Drive 目录。

### AutoDL：无法直接挂载 Google Drive
AutoDL 机器不能直接 mount Drive，用本机中转或网盘/SCP 同步：
```bash
# 1) 本机从 Drive 下载（Drive 网页 / gdown / rclone）后上传到 AutoDL（JupyterLab 上传或 scp/rsync）
scp -r ./hf_cache/Qwen3-4B-Instruct-2507 root@<autodl-host>:/root/autodl-tmp/hf_cache/
scp -r ./awm_data root@<autodl-host>:/root/autodl-tmp/awm_data/
# 2) AutoDL 上把路径显式传给脚本
export GATE5B_MODEL_PATH=/root/autodl-tmp/hf_cache/Qwen3-4B-Instruct-2507
python scripts/train_verl.py --hardware autodl_4x4090 --arm arm2b_rsc --verl-dir ./verl \
  --train-files runs/pool_frontier_1200/pool_frontier_1200.jsonl --val-files runs/awm_unseen_250.jsonl
# 3) 结果回传本地再归档到 Drive（或直接从 AutoDL 上传到 Drive 可访问的机器）
```
把大权重/数据放在持久数据盘（如 `/root/autodl-tmp/`）；`verl/` 随项目一起 clone，不需要单独上传。

> 当前口径说明：Arm 起点矩阵、实际 config 字段与预算、RL seed 覆盖规则（root seed 单源，`--override seed` 生效）、训练/评测 `r_task` 口径差异（训练 ±1/±0.5 vs AWM eval 0/1）、内置 `verl/` 的 5 文件改动与当前已验证/未验证边界统一见 [DESIGN_v2.md](DESIGN_v2.md) 与 [HANDOFF.md](HANDOFF.md)。
