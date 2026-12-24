# Handoff（当前状态与下一入口）

> 更新日期：2026-12-24（Phase 3 Round 7+：完成 `DEC-041` 正规 `verl` 一等公民插件注册架构升级并通过 Carbon High 独立红队审计修复全部实证问题——`@register_policy_loss` 注册 `async_rsc_{tis,gspo,cispo}/async_sfc_kl/async_ppo_clip`、Turn-GSPO/CISPO + LOO 精确零漂移 SC、全臂统一遥测根治 D-04、独立 `taca_v3.py` 与 D-13 修复；`environment.lock` 校验 ok、166/166 单测全绿、6 臂 `--dry-run` 全过、Wave 1B 离线复算 **ALL_OK**；当前转入 Modal `1×L4` + `Qwen3-1.7B` 真实 GPU 验证基线与算法准确性）。
> 完整历史日志与阶段报告见 [docs/archive/INDEX.md](docs/archive/INDEX.md)（含原 96.8KB [HANDOFF_full_20261221.md](docs/archive/HANDOFF_full_20261221.md)）。
> 必读顺序：[PROTOCOL.md](PROTOCOL.md) → 本文件 → [DECISIONS.md](DECISIONS.md) → [DESIGN_v2.md](DESIGN_v2.md) → [TUNING_AND_PITFALLS.md](TUNING_AND_PITFALLS.md)。

---

## 1. 真实状态一本账（严格区分证据层级）

### A. GPU 已验证（Colab 单卡 preliminary，严禁混入 4×4090 论文主表）
| 阶段 / 资产 | 硬件 | 关键实测数字 | 状态 / 备注 |
| :--- | :--- | :--- | :--- |
| Base W0 `AWM-Unseen-250` (`16384/24576`) | `1×A100-80GB` | **`Avg@4=17.40% [13.13%, 21.81%]`**, `protocol_error=17.9%` | 参考配对基线（SHA `d72e5571...`） |
| Base W0 `BFCL v4 Path B` Run 1 | `1×A100-80GB` | 20 类 raw **`66.55%`** (`Multi-Turn 21.75%`) | SHA `a16515ac...`，可直接复用 |
| OpenEnv Screening 双池 | `1×A100-80GB` | `pool_frontier_1200` (SHA `b4a7bf62...`) / `pool_mixed_292` (SHA `b6ad357d...`) | 3,000 候选 12,000 轨迹，零 unseen 重叠 |
| `S1` Self-RFT (655 条) | `1×A100-80GB` | **`Avg@4=19.20%`** (vs Base `+1.80pp [+0.40,+3.31]`) | 永久保留 |
| **`S2-Hybrid` (`S*`, 727 条)** | `1×A100-80GB` | **`Avg@4=20.70%`** (vs Base `+3.30pp [+1.77,+5.00]`)；Wave 1A 干净重评 **`19.90%`** | **4B 常用 RL 起点 `S* = runs/arm0_sft_s2/model/merged`** |
| 1.7B 机制闭环 / AWM sanity | `1×L4` / `1×A100-40GB` | Base `11.20%` vs ArmA `11.10%` (`-0.10pp`, 不显著)；`b_max=0.20` 0 触发 | 仅机制/工程闭环 |
| 旧 4B `S*` Arm A / B (80-step) | `1×A100-40GB` | 初评 `26.20% / 25.40%`；Wave 1A 干净重评 **`25.10% / 26.60%`** (B−A `+1.50pp [+0.10,+3.05]`) | preliminary，单卡 |
| Wave 1B `S0 / S1 / S2` (50-step `sync`) | `1×A100-40GB` | Headline `24.40% / 25.30% / 24.70%`；`protocol_error 9.9%/6.1%/5.2%`；`S*-Valid` `S0 vs S* +2.30pp (p=0.0066, n=827)`、`S1 +1.33pp (n=828)`、`S2 +0.72pp (n=828)`；Track B `R_B/M_B = 52.50/30.00, 52.50/30.42, 53.75/30.00` | `S1/S2` 领先源于协议修复加速且均长 `+38%`，触发 TACA v3 改造 |
| **Modal 1.7B 20-step 头对头（Round 7 实机首跑）** | `1×A10G (23GiB)` | `Base 11.20%` (`pass^4 7.60%`) vs `arm_no_rsc 11.00%` (`-0.20pp`, `pass^4 8.00%`) vs `arm_gspo 11.40%` (`+0.20pp`, `pass^4 8.00%`, peak `grad_norm 0.142`) vs **`arm2c_rsc_gspo 11.40%`** (`+0.20pp [-0.30,+0.80]`, non-proto `20.36%`, **`pass^4 8.40%`**, peak `grad_norm 0.098`, `hard_tok 11.86%`) | 0 OOM（峰值 `6.24 GiB`）、0 fallback、0 `/dev/shm` 泄漏；`kl_loss` 14 位一致；20 步 `lr=1e-5` 步长尚小（`pg_clipfrac=0`, `turn_ratio_max=1.085`），1.7B 协议错误墙 `43.6%–44.0%`，须升 4B `S*` 50–80 步检验显著增益 |

### B. CPU 离线验证（非 GPU，不得写成 GPU 结论）
- **Round 5–6 缺陷修复（`DEC-039`、`DEC-040`）**：Round 5 修复 Kish ESS 分桶池化、`NonTensorData` 解包、非 TIS 不冒充 `cap=2.0`、三层互斥 fail-closed、M6 `is_readonly_grp` 与 `arm1_dapo.yaml`；Round 6 修复胜轨 `hard/exec` 错误轮降权（`pass_recovered_err`, `hi_m=1.0`）、4-GPU `dp_size` 写入与 `summarize_run.py` 步级/旧模式除 `dp_size`、`--verl-dir ./verl` 相对路径 `.resolve()`、`arm_no_rsc.yaml` 无混杂默认 + `compose_verl_config` `rollout_correction` fail-closed、缺失 `d_kl`/`head_mass` 写 `None` 不再腰斩均值、`version_span_mean/max` 别名澄清与 TACA v3 字段补齐、`gate5b_adv_est` 拒 `bool`、早返 clamp 与 manifest hardware 摘要（注：`arm_no_rsc` 遥测缺口 D-04 已在 Round 7 统一 `actor_metrics.jsonl` 架构中根治）。
- **Round 7 正规化架构升级与 Carbon High 红队闭环（`DEC-041`）**：新建独立核心数学子包 `src/gate5b/losses/{support_kl,policy_losses}.py` 与 `src/gate5b/algorithms/taca_v3.py`；通过 `@register_policy_loss` 注册 5 个一等公民支持集对齐 Policy Loss（`async_rsc_tis`、`async_rsc_gspo`、`async_rsc_cispo`、`async_sfc_kl`、`async_ppo_clip`）；`verl/` 集成涵盖 `verl/trainer/utils/config.py` 启动期白名单放行与 `runner_config` 镜像校验、透传 `turn_ids`/`sc_extras`、全臂统一 `actor_metrics.jsonl` 局部和归一化与 off-SC `None` 支持集标量、`turn_ratio_max` MAX 聚合、`turn_ids` shape/dtype 强校验；修复 D-13（`pass_redundant_loop` 增设 `hi_m=1.0`）；新增 `arm_gspo`（2-policy 对齐 `[0.2, 0.28]`）、`arm2c_rsc_gspo`、`arm2d_rsc_cispo` 无混杂配置；归档旧设计快照至 `docs/archive/DESIGN_v2_pre_r7_20261223.md`。
- **验证命令与状态**：
  - 数学梯度与等价验证（Neon XHigh）：LOO SC 全枚举期望梯度 `2.79e-9 ~ 6.83e-9`（降漂移 $5.3\times 10^6\times$）、GSPO 裁剪轮梯度严格 `0.0`、原生 `gspo`/`cispo`/`vanilla` 退化误差 `0.0`、跨轮异质 staleness 100% 隔离、`taca_v3.py` 在 Wave 1B `47,940` 真实轨迹上逐 bit 等价 `max_abs_diff=0.0`。
  - `phase3_research/checks/p3_r4_stage2_unit_tests.py`：**166/166 PASS**（含 Round 7 与 Carbon High 红队修复回归测试）。
  - `scripts/bootstrap_repro_env.py --ensure-verl-readonly`：**`ok=true`（与 `environment.lock` 基线快照一致）**。
  - `scripts/train_verl.py --verl-dir ./verl --dry-run`：`arm1_dapo`、`arm2b_rsc`、`arm_no_rsc`、`arm_gspo`、`arm2c_rsc_gspo`、`arm2d_rsc_cispo` 均 `rc=0`；非法 `arm_gspo+score_centering=true` 与 `arm2c_rsc_gspo+beta>0+score_centering=false` 均 fail-closed 返回 `rc=2`。
  - `phase3_research/checks/p3_r4_stage2_final_verify.py`（真实 4B Wave 1B S0/S1/S2 离线复算，**全部硬门槛 `ALL_OK`**）：D-01/D-13 后胜轨 `hard/exec` 工具轮 `w>1.0` 归零为 **`0/0/0`**，PRIMARY `(2.5,0.70)` moved **`S0 16.33% [14.72,17.88]` / `S1 17.12% [15.75,18.38]` / `S2 16.56% [15.04,17.88]`**，tL1 **`79.31% / 80.22% / 80.97%`**，tAmp **`94.33% / 93.70% / 94.90%`**，max_alg_err `<=1.62e-5`，flips=0，tb_diff=0.0，`s=0` bit-exact diff `0.0`，strict-zero 保留 `1/2/2`。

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
