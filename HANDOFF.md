# Handoff（当前状态与下一入口）

> 更新日期：2026-12-21（Phase 3 Round 6：完成 D-01..D-12 代码/配置/观测/测试修复、单测 **150/150 PASS**、`ensure-verl-readonly` **6/6 ok**、`train_verl.py --verl-dir ./verl --dry-run` 核验通过、`p3_r4_stage2_final_verify.py` **ALL_OK** 且胜轨错误轮 `w>1.0` 归零 `0/0/0`；**本轮无新 GPU 结果，4×4090 / 4×32GB 均待上机 `[待实测]`**）。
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
| Wave 1B `S0 / S1 / S2` (50-step `sync`) | `1×A100-40GB` | Headline `24.40% / 25.30% / 24.70%`；`protocol_error 9.9%/6.1%/5.2%`；`S*-Valid` `S0 vs S* +2.30pp (p=0.0066, n=827)`、`S1 +1.33pp (n=828)`、`S2 +0.72pp (n=828)`；Track B `R_B/M_B = 52.50/30.00, 52.50/30.42, 53.75/30.00` | `S1/S2` 领先源于协议修复加速且均长 `+38%`，触发 TACA v3 改造 |

### B. CPU 离线验证（非 GPU，不得写成 GPU 结论）
- **Round 5–6 缺陷修复（`DEC-039`、`DEC-040`）**：Round 5 修复 Kish ESS 分桶池化、`NonTensorData` 解包、非 TIS 不冒充 `cap=2.0`、三层互斥 fail-closed、M6 `is_readonly_grp` 与 `arm1_dapo.yaml`；Round 6 修复胜轨 `hard/exec` 错误轮降权（`pass_recovered_err`, `hi_m=1.0`）、4-GPU `dp_size` 写入与 `summarize_run.py` 步级/旧模式除 `dp_size`、`--verl-dir ./verl` 相对路径 `.resolve()`、`arm_no_rsc.yaml` 无混杂默认 + `compose_verl_config` `rollout_correction` fail-closed、缺失 `d_kl`/`head_mass` 写 `None` 不再腰斩均值、`version_span_mean/max` 别名澄清与 TACA v3 字段补齐、`gate5b_adv_est` 拒 `bool`、早返 clamp 与 manifest hardware 摘要（注：`arm_no_rsc` 无 `actor_metrics.jsonl`，须读 `verl_run.log` + `trajectories.jsonl`）。
- **验证命令与状态**：
  - `phase3_research/checks/p3_r4_stage2_unit_tests.py`：**150/150 PASS**（Round 6 新增/修正 2D jagged nested 与 D-01/D-02/D-03/D-05/D-06/D-07/D-08/D-09/D-11/D-12 回归测试）。
  - `scripts/bootstrap_repro_env.py --ensure-verl-readonly`：**`ok=true`（6/6 verl 文件与 `environment.lock` 匹配）**。
  - `scripts/train_verl.py --verl-dir ./verl --dry-run`（相对路径 + temp JSONL）：`arm1_dapo`、`arm2b_rsc+v3`、裸 `arm_no_rsc` 均 `rc=0` 且生效字段无混杂；非法 `arm_no_rsc + score_centering=true` fail-closed 返回 `rc=2`。
  - `phase3_research/checks/p3_r4_stage2_final_verify.py`（真实 4B Wave 1B S0/S1/S2 离线复算，197.9s，**全部硬门槛 `ALL_OK`**）：D-01 修复使胜轨 `hard/exec` 工具轮 `w>1.0` 由 `21/45/44`（共 `110`）归零为 **`0/0/0`**（`pass_decisive_tool` 为 `0/0/0`），PRIMARY `(2.5,0.70)` moved **`S0 16.33% [14.72,17.88]` / `S1 17.12% [15.75,18.38]` / `S2 16.56% [15.04,17.88]`**（`p<15%=0.0525/0.001/0.022`，原 Round 5 `15.77%/16.42%/15.88%`）；tL1 **`79.31% / 80.22% / 80.97%`**（原 `78.55%/79.34%/80.11%`）；tAmp **`94.33% / 93.70% / 94.90%`**；cov `85/91, 98/105, 88/96`；Fct `3.05/3.00/3.27×`（med `2.61/2.38/2.44×`）；Pct **`2.08/2.23/2.20×`**（med `1.76/1.87/1.87×`）；robust `(2.0,0.75)` moved `13.98%/14.73%/14.25%`；max_alg_err `9.06e-6/1.62e-5/1.62e-5`；flips=0；tb_diff=0.0；`s=0` bit-exact diff `0.0`；strict-zero 保留 `S0=1 / S1=2 / S2=2`；`zv=0.03/0.05` share 峰严格 `3.0%/5.0%`；P1 同总体 `2.72%/2.57%/2.27%` 不变。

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
