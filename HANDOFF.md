# Handoff（当前状态与下一入口）

> 更新日期：2026-12-25（完整主表报告见 [docs/sep_async_4b_main_table_20261225.md](docs/sep_async_4b_main_table_20261225.md)；历史归档见 [docs/archive/INDEX.md](docs/archive/INDEX.md)；核心阅读顺序：[PROTOCOL.md](PROTOCOL.md) → 本文件 → [DECISIONS.md](DECISIONS.md) → [DESIGN_v2.md](DESIGN_v2.md) → [TUNING_AND_PITFALLS.md](TUNING_AND_PITFALLS.md)）。

## 1. 当前实证状态（全 L4 同构 3 臂主表已完成！）

### A. GPU 已实测资产
| 阶段 / 资产 | 硬件 | 关键实测数字 | 备注 |
| :--- | :--- | :--- | :--- |
| Base W0 `AWM-Unseen-250` | `1×A100-80GB` | **`Avg@4=17.40% [13.13%, 21.81%]`**, `proto_err=17.9%` | 锁定基线 |
| Base W0 `BFCL v4 Path B` | `1×A100-80GB` | 20 类 raw **`66.55%`** (`Non-Live 89.50% / Live 78.32% / Multi-Turn 21.75% / Memory 18.06% / Halluc 82.83%`) | 下游对照基线 |
| Screening 双池 & `pool_combined` | `1×A100-80GB` / Modal CPU | `pool_combined` = **`1,200`** 题（`198` boundary + `1,002` normal，零 unseen 重叠，`Random(2026)` 洗牌） | Modal Volume `/vol/drive_assets/verl_ready/pool_combined/gate5b_prompts.jsonl` |
| **`S2-Hybrid` (`S*`, 727 条)** | `1×A100-80GB` | **`Avg@4=19.90% [15.36%, 24.60%]`**, `pass^4=15.20%`, `proto_err=16.60%`, `S*-Valid=23.92%` | 4B RL 统一起点 & 配对基线 |
| Wave 1B `S0 / S1 / S2` (50×8 `sync`) | `1×A100-40GB` | `24.40% / 25.30% / 24.70%`；`S0` `proto_err=9.9%`, `S*-Valid +2.30pp (p=0.0066)` | `S1/S2` 均长 `+38%` 驱动 TACA v3 |
| **Round 8 Arm 1 (`Ours-Full` s25)** | `2×A100-40GB` 训 + **`1×L4`** 评 (`c=16`) | **`Avg@4=27.80% (+7.90pp vs S*, CI [+4.57, +11.17])`**, `pass^4=21.60%`, **`proto_err=2.70%` (-83.7% 全场最低)**, `S*-Valid=25.60% (+1.68pp)`, **`S*-Proto=39.16%`** | A10G 复现 `27.30%`（跨卡差 `+0.50pp [-1.00, +2.10]` ns）；`grad_norm` 峰 `0.1508`；W&B `9w6onzzu` |
| **Round 8 Arm 2 (`Native Seq-GSPO` s25)** | `2×A100-40GB` 训 + **`1×L4`** 评 (`c=16`) | **`Avg@4=28.30% (+8.40pp vs S*, CI [+5.10, +11.80])`**, **`pass^4=22.80%`**, `pass@4=34.00%`, `proto_err=3.10%`, `S*-Valid=26.68% (+2.76pp)`, `S*-Proto=36.75%` | `grad_norm` 峰 `0.1008`, `staleness=3.0`, `timing_s/gen=0.117s`；W&B `eiij8pes` |
| **Round 8 Arm 3 (`Ours-Opt-Only` s25)** 🏆 | `2×A100-40GB` 训 + **`1×L4`** 评 (`c=16`) | **`Avg@4=29.20% (+9.30pp vs S*, CI [+6.00, +12.70], 相对 +46.7% 全场最高)`**, **`pass@4=36.00%`**, `pass^4=21.60%`, `proto_err=2.90%`, **`S*-Valid=27.28% (+3.37pp)`**, **`S*-Proto=39.16%`** | 4 种子全胜 GSPO (`29.2/28.0/30.4/29.2%`)；**`grad_norm` 峰 `0.0613` (-39.2% vs GSPO)**；`Arm 3 vs Arm 1 = +1.40pp [+0.10, +2.72]` 显著；W&B `9qw3ie16` |
| **BFCL v4 OOD (`Arm 3` vs `Arm 2`)** | Colab `1×L4` (`32K, t=24`) | **Arm 3 17 核心子类 `71.61%` (`3180/4441`, vs W0 `71.63%` 仅 `-0.02pp` 零遗忘)**：`Non-Live 89.57% / Live 78.19% / Halluc 83.90% (+1.07pp) / Multi-Turn 21.88% (+0.13pp) / parallel 93.00%` | 同口径 14 类（`3,841` 题）头对头：**Arm 3 `79.74%` > Arm 2 `79.64%` (`+0.10pp`)**，`Non-Live +0.15pp`、`multiple +1.00pp`、`parallel +0.50pp`、**`multi_turn_base 29.00% vs 27.50% (+1.50pp)`** |

> **关键因果结论**：高 `staleness=3.0` 真双卡异步下，**核心胜出贡献来自我们的异步优化器（`Arm 3`: Support-Aligned Turn-Level GSPO + 零漂移 LOO Score Centering + 支持集逆 KL `beta=0.003`）**，在 `Avg@4`、`pass@4`、`S*-Valid`、`S*-Proto`、`proto_err` 和梯度峰值（`-39.2%`）上全面领先原生 `Seq-GSPO`；同时单变量消融实证了 25 步强 `S*` 底座下重度 `TACA v3 (s=2.5)` 会过度压低前期查询轮并误伤 `S*-Valid (-1.68pp)`。

### B. 归档与资产现状（全套评测已锁盘同步 Drive）
- **Colab `1×L4` `BFCL v4` OOD 评测已锁盘**：Arm 3 完整 17 核心子类（4,441 题）与 Arm 2 同口径 14 核心子类（3,841 题，含 `multi_turn_long_context` `141/200` 断点）均已正式 CPU 评分并完整同步 Drive，详表见 [docs/sep_async_4b_main_table_20261225.md](docs/sep_async_4b_main_table_20261225.md) §5。
- **Modal `tanhaotao758`**：全部活跃容器 `0`，Volume `asyncmcp-rl-vol` 上三臂 `global_step_13/25` 完好保留，供 1 月 1 日新 `$30` 免费额度直接无损续训至 **50 步**（三臂约 `$24`）。
- **Google Drive 备份 `/content/drive/MyDrive/AsyncMCP-RL/modal_runs_20261225_sep/`**：
  - `runs/`：三臂训练日志与摘要；
  - `evals/`：全部 4 份 1,000 轨 `AWM-Unseen-250` 评测产物 + `pairwise_bootstrap_all_l4_20261225.json` + `bfcl_sep_4b_25s_arm2c_opt`（17 类全分）+ `bfcl_sep_4b_25s_gspo`（14 类全分与断点）；
  - `lora_adapters/`：Arm 2 / Arm 3 `s25` 轻量 LoRA 适配器。

## 2. 下一入口（可选续训）
1. （可选，1 月 1 日新额度到账后）从 `global_step_25` 无损续训三臂至 **50 步**（需重启小学习率调度），检验高 staleness 长程收敛差距。
2. （可选）从 Drive 断点续跑 Arm 2 剩余 3 个 BFCL Multi-Turn 子类（约 30 分钟 L4）。
