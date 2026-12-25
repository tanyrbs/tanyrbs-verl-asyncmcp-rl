# Handoff（当前状态与下一入口）

> 更新日期：2026-12-25（历史归档见 [docs/archive/INDEX.md](docs/archive/INDEX.md)；核心阅读顺序：[PROTOCOL.md](PROTOCOL.md) → 本文件 → [DECISIONS.md](DECISIONS.md) → [DESIGN_v2.md](DESIGN_v2.md) → [TUNING_AND_PITFALLS.md](TUNING_AND_PITFALLS.md)）。

## 1. 当前实证状态

### A. GPU 已实测资产
| 阶段 / 资产 | 硬件 | 关键实测数字 | 备注 |
| :--- | :--- | :--- | :--- |
| Base W0 `AWM-Unseen-250` | `1×A100-80GB` | **`Avg@4=17.40% [13.13%, 21.81%]`**, `proto_err=17.9%` | 锁定配对基线 |
| Base W0 `BFCL v4 Path B` | `1×A100-80GB` | 20 类 raw **`66.55%`** (`Multi-Turn 21.75%`) | 下游对照基线 |
| Screening 双池 & `pool_combined` | `1×A100-80GB` / Modal CPU | `pool_combined` = **`1,200`** 题（`198` boundary + `1,002` normal，零 unseen 重叠，`Random(2026)` 洗牌） | Modal Volume `/vol/drive_assets/verl_ready/pool_combined/gate5b_prompts.jsonl` |
| **`S2-Hybrid` (`S*`, 727 条)** | `1×A100-80GB` | **`Avg@4=19.90%`**, `pass^4=15.20%`, `proto_err=16.60%` | 4B RL 统一起点 & 配对基线 `/vol/drive_assets/runs/p3r2_wave1a_eval_sstar_clean_s2026` |
| Wave 1B `S0 / S1 / S2` (50×8 `sync`) | `1×A100-40GB` | `24.40% / 25.30% / 24.70%`；`S0` `proto_err=9.9%`, `S*-Valid +2.30pp (p=0.0066)` | `S1/S2` 均长 `+38%` 驱动 TACA v3 |
| **Round 8 真双卡 `separate_async` Arm 1 (`Ours-Full` s25)** | **`2×A100-40GB`** 训 + `1×A10G` 评 | **`Avg@4=27.30%` (`+7.40pp vs S*`, 95% CI `[+4.00, +10.90]`, 相对 `+37.2%`)**, **`pass^4=20.40%` (`+5.20pp`)**, `pass@4=33.60%`, **`proto_err=3.00%` (-82%)**, `S*-Proto=39.16%`, **`S*-Valid=25.00% (+1.08pp)`** | 4 seeds: `27.2/25.6/28.4/28.0%`；`staleness` 中位数 **`3.0`**，`timing_s/gen` 中位数 **`0.123s`**（隐藏 99.86%），`vllm_nccl` 同步 `3.5s`；W&B `9w6onzzu` |
| **Round 8 真双卡 `separate_async` Arm 2 (`Native Seq-GSPO` s25)** | **`2×A100-40GB`**（已训完，待评） | 训练期 `508/3601 (14.11%)`, s25 `score=-0.520`, `resp_len=2234 / 8.29 轮`, `grad_norm` 峰 `0.101`, `staleness=3.0` | `global_step_13/25` 完好落盘；W&B `eiij8pes` |
| **Round 8 真双卡 `separate_async` Arm 3 (`Ours-Opt-Only` s25)** | **`2×A100-40GB`**（已训完，待评） | 训练期 `543/3600 (15.08%)`, s25 `score=-0.387`, `resp_len=2035 / 7.48 轮`, **`grad_norm` 峰 `0.061` (-40% vs GSPO)**, `staleness=3.0` | `global_step_13/25` 完好落盘；W&B `9qw3ie16` |

> **历史备注（Round 7 4B Modal 诊断无效口径提醒）**：2026-12-24 晚抓获 `verl.model_merger` 会将 LoRA 剥离至 `lora_adapter/` 而把未合并的原始底座写入主目录（见 [TUNING_AND_PITFALLS.md](TUNING_AND_PITFALLS.md) 第九节第 11 条）；已用 `_merge_peft_and_verify()` 强断言 `max_abs_diff > 1e-6` 永久封死。上述 Arm 1 `27.30%` 为真合并 LoRA 后的首次洁净实测。

### B. 资产与账号现状（零活跃容器、零费用流失）
- **Modal 账号 `tanhaotao758`**：`$30` 额度已基本耗尽（预计余 `~$2`，全部活跃容器为 `0`），**本月底前不再在 Modal 跑训练**，等 1 月 1 日新额度到账后可直接从 `global_step_25` 无损续训冲 40 步。
- **Modal Volume `asyncmcp-rl-vol`（全部完好，可免费 `modal volume get` 拉取）**：
  - `/runs/sep_4b_25s_arm2c_full/checkpoints/global_step_{13,25}`
  - `/runs/sep_4b_25s_gspo/checkpoints/global_step_{13,25}`
  - `/runs/sep_4b_25s_arm2c_opt/checkpoints/global_step_{13,25}`
  - `/evals/_merged_eval_sep_4b_25s_arm2c_full`（已合并校验的 Arm 1 7.6 GB HF 权重）
  - `/evals/eval_sep_4b_25s_arm2c_full`（Arm 1 `27.30%` 完整评测产物）
  - `/drive_assets/runs/arm0_sft_s2/model/merged`（`S*` 底座）、`/drive_assets/awm_data`、`/drive_assets/runs/p3r2_wave1a_eval_sstar_clean_s2026`（`S*` 配对评测基线）
- **Google Drive 备份 `/content/drive/MyDrive/AsyncMCP-RL/modal_runs_20261225_sep/`**：
  - 三臂完整训练日志、`manifest.json`、`composed_config.yaml`、`validation_summary.json`、`_runtime_evidence` **已全部备份**；
  - `evals/eval_sep_4b_25s_arm2c_full/`（Arm 1 `27.30%`）已备份；
  - `evals/bfcl_sep_4b_25s_arm2c_full/run1/results/` 已落盘 **77%（`3,857 / 5,017` 题）**：全部 13 个 `non_live / live / parallel / irrelevance` 子类 + 3 个 `memory` prereq 已写盘，支持断点续跑或直接对已完成子类打分。

## 2. 下一入口（接手窗口立即执行清单 — Colab 评测与最终主表收官）

1. **清理 Colab Notebook（用户明确要求）**：
   - 先连 Colab CPU 运行时（`open_colab_browser_connection`），**删除现有全部 55 个旧 cell**（保持 Notebook 彻底干净），准备好 2 个清爽的评测 cell 后再让用户切换 **`L4` GPU**。
2. **Colab `L4` 统一批量评测（零依赖 Drive 路径踩坑！）**：
   - **关键避坑**：全部输入资产（`S*` 底座、`awm_data`、`p3r2_wave1a_eval_sstar_clean_s2026`、Arm 2/3 `model_world_size_1_rank_0.pt` + `lora_train_meta.json`）**直接通过 `modal volume get` 拉到 Colab 本地 NVMe `/content/`**，仅将最终评测结果与轻量 `lora_adapter`（~250 MB）写回 Google Drive（若已挂载）或同步备份。
   - **合并强制校验**：从 `model_world_size_1_rank_0.pt` 提取 LoRA 后用 `PeftModel.from_pretrained(..., local_files_only=True).merge_and_unload()` 合并进本地 `/content/models/s_star_base`，**必须断言 `max_abs_diff > 1e-6`**（参考 [scripts/modal_train.py](scripts/modal_train.py) `_merge_peft_and_verify`）。
   - **执行优先级**：
     1. **Arm 2 (`sep_4b_25s_gspo`) `AWM-Unseen-250`**（1,000 轨，`concurrency=16`，配对 `S*` 基线，约 35 分钟）；
     2. **Arm 3 (`sep_4b_25s_arm2c_opt`) `AWM-Unseen-250`**（1,000 轨，`concurrency=16`，配对 `S*` 基线，约 35 分钟）；
     3. **Arm 1 `BFCL v4 Path B` 断点续跑最后 23%**（`--num-threads 24`，注意 `bfcl` venv 须装 `soundfile`，约 15 分钟；若算力不足则至少用免费 CPU 对已落盘的 13 个 `non_live / live / parallel / irrelevance` 子类跑 `bfcl evaluate` 出分）。
3. **最终统计分析、文档与简历收官**：
   - 计算三臂两两配对 80-env Cluster Ratio Bootstrap 显著性（`Ours-Full` vs `Native Seq-GSPO`、`Ours-Full` vs `Ours-Opt-Only`、`Ours-Opt-Only` vs `Native Seq-GSPO`）及 `S*-Valid / S*-Proto` 分层、`pass^4`、长度/轮数对比与异步吞吐/staleness 遥测表；
   - 撰写最终主表报告 `docs/sep_async_4b_main_table_20261225.md`，更新 `HANDOFF.md` / `DECISIONS.md` 并推送 `origin/master`；
   - 基于 100% 实机真数据，协助用户改写简历项目描述终稿（替换旧草稿中的占位数字）。
4. **后续（1 月 1 日 Modal 新额度到账后）**：
   - 复用 Modal Volume 上三臂完好的 `global_step_25`（含 FSDP2 优化器状态）无损续训至 **40 步**冲收敛，并按需补齐 `arm_dapo` / `arm_grpo`。
