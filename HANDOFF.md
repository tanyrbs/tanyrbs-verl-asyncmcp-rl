# Handoff（当前状态与下一入口）

> 更新日期：2026-12-21（Phase 3 Round 5：完成 6 项代码/脚本/配置缺陷修复、单测 **130/130 PASS**、`ensure-verl-readonly` **6/6 ok**、`train_verl.py --dry-run` 三臂核验通过、`docs/archive/` 归档与根文档精简；**本轮无新 GPU 结果，4×4090 / 4×32GB 均待上机 `[待实测]`**）。
> 完整历史日志与阶段报告见 [docs/archive/INDEX.md](docs/archive/INDEX.md)（含原 96.8KB [HANDOFF_full_20261221.md](docs/archive/HANDOFF_full_20261221.md)）。
> 必读顺序：[PROTOCOL.md](PROTOCOL.md) → 本文件 → [DECISIONS.md](DECISIONS.md) → [DESIGN_v2.md](DESIGN_v2.md) → [TUNING_AND_PITFALLS.md](TUNING_AND_PITFALLS.md)。

---

## 1. 真实状态一本账（严格区分证据层级）

### A. GPU 已验证（Colab 单卡 preliminary，严禁混入 4×4090 论文主表）
| 阶段 / 资产 | 硬件 | 关键实测数字 | 状态 / 备注 |
| :--- | :--- | :--- | :--- |
| Base W0 `AWM-Unseen-250` (`16384/24576`) | `1×A100-80GB` | **`Avg@4=17.40% [13.13%, 21.81%]`**, `protocol_error=17.9%` | 唯一锁定配对基线（SHA `d72e5571...`） |
| Base W0 `BFCL v4 Path B` Run 1 | `1×A100-80GB` | 20 类 raw **`66.55%`** (`Multi-Turn 21.75%`) | SHA `a16515ac...`，可直接复用 |
| OpenEnv Screening 双池 | `1×A100-80GB` | `pool_frontier_1200` (SHA `b4a7bf62...`) / `pool_mixed_292` (SHA `b6ad357d...`) | 3,000 候选 12,000 轨迹，零 unseen 重叠 |
| `S1` Self-RFT (655 条) | `1×A100-80GB` | **`Avg@4=19.20%`** (vs Base `+1.80pp [+0.40,+3.31]`) | 永久保留 |
| **`S2-Hybrid` (`S*`, 727 条)** | `1×A100-80GB` | **`Avg@4=20.70%`** (vs Base `+3.30pp [+1.77,+5.00]`)；Wave 1A 干净重评 **`19.90%`** | **唯一锁定 RL 起点 `S* = runs/arm0_sft_s2/model/merged`** |
| 1.7B 机制闭环 / AWM sanity | `1×L4` / `1×A100-40GB` | Base `11.20%` vs ArmA `11.10%` (`-0.10pp`, 不显著)；`b_max=0.20` 0 触发 | 仅机制/工程闭环 |
| 旧 4B `S*` Arm A / B (80-step) | `1×A100-40GB` | 初评 `26.20% / 25.40%`；Wave 1A 干净重评 **`25.10% / 26.60%`** (B−A `+1.50pp [+0.10,+3.05]`) | preliminary，单卡 |
| Wave 1B `S0 / S1 / S2` (50-step `sync`) | `1×A100-40GB` | Headline `24.40% / 25.30% / 24.70%`；`protocol_error 9.9%/6.1%/5.2%`；`S*-Valid` `S0 vs S* +2.30pp (p=0.0066)`、`S1 +1.33pp`、`S2 +0.72pp`；Track B `R_B/M_B = 52.50/30.00, 52.50/30.42, 53.75/30.00` | `S1/S2` 领先源于协议修复加速且均长 `+38%`，触发 TACA v3 改造 |

### B. CPU 离线验证（非 GPU，不得写成 GPU 结论）
- **Round 5 缺陷修复（`DEC-039`）**：已修复 `summarize_run.py`（Kish ESS 池化 + `global_step` 段去重汇总）、`rsc_tis.py`（`NonTensorData` 解包、告警可见、非 TIS 不冒充 `cap=2.0`）、`gvpo_taca.py` + `register.py`（三层 legacy 互斥 fail-closed、M6 `is_readonly_grp` 过滤、`bar_A_good_tool` 去污染）、`arm1_dapo.yaml`（显式无混杂 `group_centered`）。
- **验证命令与状态**：
  - `phase3_research/checks/p3_r4_stage2_unit_tests.py`：**130/130 PASS**（Round 5 新增 24 项回归测试）。
  - `scripts/bootstrap_repro_env.py --ensure-verl-readonly`：**`ok=true`（6/6 verl 文件与 `environment.lock` 匹配）**。
  - `scripts/train_verl.py --dry-run`（temp JSONL）：`arm1_dapo_clean`、`arm2b_v3_primary`、`vanilla_dapo_no_rsc` manifest 生效字段全正确。
  - `phase3_research/checks/p3_r4_stage2_final_verify.py`（真实 4B Wave 1B S0/S1/S2 离线复算，183.9s，**全部硬门槛 `ALL_OK`**）：`is_readonly_grp` M6 修复使 S1/S2 小幅收敛并抬升工具轮 L1 占比——PRIMARY `(2.5,0.70)` moved **`S0 15.77% [14.23,17.18]` / `S1 16.42% [15.08,17.63]` / `S2 15.88% [14.47,17.07]`**（原 Round 4 `15.77%/16.44%/16.00%`）；tL1 **`78.55% / 79.34% / 80.11%`**（原 `78.55%/79.21%/79.76%`）；tAmp **`94.13% / 93.43% / 94.68%`**；cov `85/91, 98/105, 88/96`；Fct `3.05/3.00/3.27×`（med `2.61/2.38/2.44×`）；Pct `2.18/2.37/2.42×`（med `1.78/1.91/1.90×`）；max_alg_err `9.06e-6/1.62e-5/1.62e-5`；flips=0；tb_diff=0.0；`s=0` bit-exact diff `0.0`；strict-zero 保留 `S0=1 / S1=2 / S2=2`；`zv=0.03/0.05` share 峰严格 `3.0%/5.0%`；P1 同总体 `2.72%/2.57%/2.27%` 不变。

### C. 待上机验证（`[待实测]` — 本机无 GPU，无 4×4090 / 4×32GB 授权实机）
- **4×RTX 4090 (24GB) 或 4×RTX 5090/32GB**：2-step probe 锁参（`fsdp2+bf16+offload`, `util`, `vllm:num_preemptions`, 步时与显存墙）。
- **核心对比实验**：公平无混杂 **Vanilla DAPO（`arm_no_rsc + ppo_clip + rollout_is=null + group_centered`） / DAPO+SC（`arm1_dapo`） vs `S0`（`arm2b_rsc + group_centered`） vs `TACA v3`（`arm2b_rsc + v3 2.5/0.70`）**，以及高 staleness 下 **`RSC+TIS` vs `No-TIS/No-KL` vs `No-RSC`** 消融。
- **下游评测**：训练臂 `BFCL v4 Path B` 与 $\tau^2$-bench finalist；`b_max=0.20` 的 `b_x_z` 投影触发验证。

---

## 2. 下一入口

1. 阅读外部研究区 `D:\00_project\AsyncMCP-RL-v2_audit_review\phase3_research\round5_4x4090_gpu_plan.md`（可执行矩阵、命令、预算与 Go/Conditional/Stop 判据）。
2. 如需先做 1.7B 机制探针（Colab L4 17 CU，约 10–11 CU），先跑 `S0 12 步 + TACA v3 12 步 + W=3.0 5 步 + no_rsc 2 步`；仅作机制验证，不进论文主表。
3. 拿到 4×4090 / 4×32GB 授权实机后，按 runbook 先执行 `bootstrap_repro_env.py --ensure-verl-readonly` 与 2-step probe，核验 `manifest.json` 生效字段与 `git_dirty=false` 后再启动 80-step 主臂。
4. 简历写作边界参见 `phase3_research/round5_resume_readiness.md`；项目总体审视参见 `phase3_research/round5_xhigh_project_review.md`。
