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
- Modal 1 号账号 V1（`1×A100` 25-step 手术刀 M5 + `pool_combined` 快验）与 V2（`2×A100-40GB separate_async` 4-step 多卡冒烟）。
- Modal 2 号账号 `2×A100-40GB separate_async` 5 臂主表（`26–28` global_steps）与最优 checkpoint `BFCL v4 Path B`（20 类）评测。

## 2. 下一入口

1. **Modal 1 号账号（`haotaotan5`，余 `~$10`）**：
   - 运行 `--action prepare` 构建去重零 unseen 重叠的 `pool_combined`；
   - **V1（`~$3.3`）**：`arm2c_rsc_gspo` 25 步（`pool_combined`, `lr=2e-5`, `beta=0.003`, `zv_fault_budget_ratio=0.08`, `zv_fault_c_zv=0.20`）+ `1×A10G` 完整 `AWM-Unseen-250`（门槛：`proto_err <= 10%`、`Avg@4 >= 24.5%`、`S* 4/4 >= 35/38`、零长度膨胀）；
   - **V2（`~$0.8`）**：`2×A100-40GB` + `--hardware modal_2x_a100_40g_sep` 4 步冒烟测步时、`vllm_nccl` 与 `stale_mean`；
   - 余款 `~$5.5` 预留给主表 5 臂的 `1×A10G` 完整 `AWM-Unseen-250` 评测。
2. **Modal 2 号账号（`tanhaotao758`，全新 `$30`，profile 已配好）**：
   - 补建 `wandb-secret` 与初始化 Volume 后，全额投入 `2×A100-40GB separate_async` 5 臂主表（`arm_grpo` / `arm_no_rsc` / `arm_gspo` / `arm2c_opt_only` / `arm2c_rsc_gspo`）+ `--action eval_bfcl`（`BFCL v4 Path B`）。
