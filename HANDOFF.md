# Handoff（当前状态与下一入口）

> 更新日期：2026-12-24（历史归档见 [docs/archive/INDEX.md](docs/archive/INDEX.md)；核心阅读顺序：[PROTOCOL.md](PROTOCOL.md) → 本文件 → [DECISIONS.md](DECISIONS.md) → [DESIGN_v2.md](DESIGN_v2.md) → [TUNING_AND_PITFALLS.md](TUNING_AND_PITFALLS.md)）。

## 1. 当前实证状态

### A. GPU 已实测资产
| 阶段 / 资产 | 硬件 | 关键实测数字 | 备注 |
| :--- | :--- | :--- | :--- |
| Base W0 `AWM-Unseen-250` | `1×A100-80GB` | **`Avg@4=17.40% [13.13%, 21.81%]`**, `proto_err=17.9%` | 锁定配对基线 |
| Base W0 `BFCL v4 Path B` | `1×A100-80GB` | 20 类 raw **`66.55%`** (`Multi-Turn 21.75%`) | 下游对照基线 |
| Screening 双池 | `1×A100-80GB` | `pool_frontier_1200` / `pool_mixed_292` | 3,000 候选 12,000 轨，零 unseen 重叠 |
| **`S2-Hybrid` (`S*`, 727 条)** | `1×A100-80GB` | **`Avg@4=20.70%`**（Wave 1A 干净重评 **`19.90%`**, `pass^4=15.20%`） | **4B RL 统一权重起点** `runs/arm0_sft_s2/model/merged` |
| Wave 1B `S0 / S1 / S2` (50×8 `sync`) | `1×A100-40GB` | `24.40% / 25.30% / 24.70%`；`S0` `proto_err=9.9%`, `S*-Valid +2.30pp (p=0.0066)` | `S1/S2` 均长 `+38%` 驱动 TACA v3 |
| Modal 1.7B 20-step 头对头 | `1×A10G` | `Base 11.20%` vs `DAPO 11.00%` vs `Seq-GSPO 11.40%` vs **`arm2c 11.40%`** (`pass^4 8.40%`) | 0 OOM（`6.24 GiB`），机制闭环 |
| **Modal 4B `S*` 40-step 头对头** | `3×1×A100-80GB` 训 + `4×1×A10G` 评 | `S* 19.90%` vs `DAPO 20.20%` vs `Seq-GSPO 21.40%` vs **`arm2c 21.40%`**（**胜 DAPO `+1.20pp p=0.0496`**, **`pass^4 16.00%`** 最高, **`S*-mixed 59.4% (+10.4pp)`** 为 GSPO `2.5×`, peak `grad_norm -32.4%`, 零长度膨胀 `404.1`） | 详析见 [docs/modal_4b_diagnosis_20261224.md](docs/modal_4b_diagnosis_20261224.md)；全量产物备份于 Drive `/content/drive/MyDrive/AsyncMCP-RL/modal_runs_20261224/` |

### B. 当前代码与 CPU 验证现状（非 GPU 结果）
- **核心能力已就绪**：5 个 `@register_policy_loss("async_*")` 支持集对齐损失、`taca_v3.py`（含 M1–M6 / D-01 / D-13 与**手术刀级 M5 并发后缀掩码 `proto_fault_start_tok`**、可配置 `zv_fault_budget_ratio <= 0.20` 与 `zv_fault_c_zv <= 0.50`）、`grpo_std` 与 5 臂解耦配置（`arm_grpo` / `arm_no_rsc` / `arm_gspo` / `arm2c_opt_only` / `arm2c_rsc_gspo`）、`modal_2x_a100_40g_sep.yaml`（`separate_async` + `vllm_nccl` + `standalone_gpu_memory_utilization=0.82` + `parameter_sync_step=2`）、`local_trigger_step` 遥测防 2× 虚报、`modal_train.py` 合并池与独立 `bfcl_image`。
- **CPU 回归全绿**：`bootstrap_repro_env.py --ensure-verl-readonly` **`ok=true`**；手术刀 M5 / `grpo_std` / `local_trigger_step` 单测全过；`modal_2x_a100_40g_sep` 6 臂 `--dry-run` 全 `rc=0` 且非法组合 fail-closed `rc=2`。

### C. 待上机实测（`[待实测]`）
- Modal 2 号账号 `tanhaotao758`（唯一 `$30` 预算，旧号已无额度）`2×A100-40GB separate_async` 4 臂必留主表（`25` global_steps = `400` prompts / `50` 次更新，视余额补第 5 臂 `arm_grpo`）与最优 checkpoint `BFCL v4 Path B`（20 类）评测。

## 2. 下一入口（唯一 `$30` 零废片作战表 — `tanhaotao758`）

1. **先同步资产再 `prepare`（`~$0.4`）**：在 `tanhaotao758` 建 `wandb-secret`，先从 Google Drive 同步 `runs/arm0_sft_s2/model/merged`、`pool_frontier_1200.jsonl`、`pool_mixed_292.jsonl` 与已有 `S*` 配对评测目录 `p3r2_wave1a_eval_sstar_clean_s2026`（`19.90%`，绝不重跑）至 `/vol/drive_assets/`，**再**跑 `modal run scripts/modal_train.py --action prepare` 固化 `base_image` 并构建确定性洗牌+SHA256 校验的 `pool_combined`。
2. **4 臂开箱即跑（全部零 `--extra-override`、`--save-freq 13`、`--timeout-sec 9000` 自动默认）**：
   - **Arm 1：`Ours-Full` (`arm2c_rsc_gspo`)**（默认 `beta=0.003, zv=0.08/0.20`）——前 3 步实时盯盘兼职多卡冒烟（确认 `vllm_nccl`、零 OOM、`stale_mean >= 1.5`、`infra_5xx == 0`），并执行 **Step-3 秒表熔断**：稳态 `step_sec <= 170s` 则直冲 **25 步**（50 更新），若 `> 185s` 当场止损改全表统一 **20 步**（40 更新，省 `$5.2` 保全表）。跑完立刻 `$0.8` 评 `AWM-Unseen-250`（放行门槛：`Avg@4 >= 22.8%`、`proto_err <= 12.0%`、`S* 4/4 >= 34/38`、`out_tok <= 460`）。
   - **Arm 2：`Native Seq-GSPO` (`arm_gspo`)**
   - **Arm 3：`Ours-Opt-Only` (`arm2c_opt_only`)**（提前至第 3 臂：前 3 臂完结即 100% 焊死“优化层 vs 信用层”因果归因链！）
   - **Arm 4：`Vanilla DAPO` (`arm_dapo`)**（独立开箱即用配置，零 CLI override 混杂风险）
3. **评测与防退化（`~$4.2`）**：4 臂 `1×A10G` 完整 `AWM-Unseen-250`（挂 `--paired-baseline-dir` 配对 Bootstrap）+ 最优 ckpt `--action eval_bfcl`（默认 **`A10G`** 跑 32K `BFCL v4 Path B` 20 类省 `~$0.7`，对照已有 Base `66.55%`）。
4. **视余额补第 5 臂**：若前 4 臂+全评后余额 `>= $6.0`，顺手补跑 **`Vanilla GRPO` (`arm_grpo`)** 凑齐 5 臂。
