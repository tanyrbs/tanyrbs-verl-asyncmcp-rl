> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/CORRECTION-2026-12-14.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# CORRECTION-2026-12-14 — Phase 0 方向纠正与接管契约

> Author: 新接管会话（用户授权：**DS 代码位 + operator 执行位**；anti 方向以 binding review 为准）
> Status: **ACTIVE** — 取代此前“Gate 5b-Colab 已过 / 9 步可当头对头”的读法
> Scope: 仅 Phase 0 Colab 与仓库修复；**不授权 80 步 AutoDL 矩阵**
> Review rule: **no self-approval** — 本文件不是 `docs/reviews/` 裁决，最终由用户或 fresh 只读 reviewer 签字
>
> **19:18/19:20 补充审计对齐**：`REVIEW-strict-audit-2026-12-14.md` 与 `REVIEW-doc-consistency-2026-12-14.md` 加严了 C1 证据标准。本文件相应改为：**bf16 merge 冻结是“主假设”，不是“已证实”**；C1 必须含 double-rounding `bf16(bf16(W0)+bf16(Δ))`、理想 `bf16(fp32(W0)+fp32(Δ))`、`fp32(W0+Δ)` 参考、`KL(logp_bf16||logp_fp32)`、`frac lost`、以及 **10×/100× 阳性对照**；`lr` 不是第一杠杆，先修精度路径（vLLM 原生 LoRA / fp32 master + bf16 rollout / fp16 诊断），最后才改 lr。
>
> **19:05 binding review 对齐**：`docs/reviews/REVIEW-flagship-direction-2026-12-14.md` 为 binding；与本文件冲突时以它为准。它修正了本文件的三处事实：① 旗舰是 `arm2b_rsc_gvpo_v2_cont` continuation（`colab-mcp-3`，Steps 13–21，21 行），不是 Base-W0 新跑；② Arm 1 r2 实际 `pool len=35`（SHA256 `37834fd5...`），**320 池没有同步成功**；③ 两张卡都是 L4 23034 MiB，T4 15360 是过期/错误信息。执行顺序改为 **C1 movement probe → C2 3-step LR gate → C3 lag_waves=3/4 → C4 parity → C5 证据冻结 → C6 当前 v2_cont 作为 frozen-policy diagnostic**；本文件此前的 “15–18 步 lr=8e-5 / lag 4–5 / 320 池” 表述均被 binding review 取代。

---

## 0. TL;DR

1. **Gate 5b-Colab 只完成了组件级 smoke**（数学、vLLM 64 槽、merge 导出、2-step MCP），**没有真正的 `verl v1 + Ray + TransferQueue` 1-step 证据**；自定义 `orchestrator_l4.py` 是原型，不是生产训练器。
2. **两路 9 步数据都在 lag 3–5**（训练前 3–5，训练后 4–6），不是任务契约要求的 `a≈8–14`；不能拿它证明异步鲁棒性。
3. **DAPO/TIS 在 1e-5、lag 3–5 下基本没触发**：`dapo_clip_frac 0.0016–0.0057`、`ratio_p95 1.000–1.035`、`tis_clip ≤0.0003`；9 步的 “DAPO+TIS” 实际接近 vanilla PG。
4. **Arm 1 vs Arm 2b v2 不是头对头**：Arm 1 是 `l_norm=2048, lr=1e-5, 未筛题`；v2 是 `l_norm=512, lr=2e-5, K=4 筛题`。r2 的 `lr=8e-5` 只改 Arm 1，仍然不是零混淆。
5. **bf16 merge ULP 冻结是“主假设”，尚未 model-level 证实**：`max|W-W0|≈1.6e-5..2.4e-5`、`k3_adj=0.0000`（Arm 2b v2_cont Steps 13–21，21 行），低于 bf16 有效 ULP；本机合成 probe 支持（2.4e-5 下 bf16 changed 仅 1–5%），但 C1 仍需 double-rounding / fp32 merge / 阳性对照。**`lr=8e-5` 不是第一杠杆**：先修精度路径（vLLM 原生 LoRA / fp32 master + bf16 rollout / fp16 诊断），最后才改 lr；若改 lr，必须写 TASK addendum 并全臂同步。
6. **T0 的 192 条样本不足以稳健过 `rho≥0.15`**：`hard_4xx` rho=0.225（95% CI ≈ [0.086, 0.355]），`dup_noop` rho=0.156（95% CI ≈ [0.015, 0.292]）；点估计过关，置信下界不过关。
7. **边界拒答套件与 `filter_groups` 有结构冲突**：全合规（全 +0.5）和全违规（全 -1）的组方差为 0，都会被丢弃；实际只训练混合组，`+0.5` 在通过率高时几乎不进入梯度，**全违规组（最该学的负样本）也被丢掉**。
8. **仓库没有代码、原始数据、冻结 CSV、git commit**：`src/`、`configs/`、`patches/` 为空，`tests/ds_audit/` 只有 README，`data/frozen/` 没有两个 CSV；所有 `metrics.jsonl`/checkpoint/harness 只在 Drive/Colab，无法独立复核。
9. **Gate 6 的 8K smoke 不是 BFCL 终测**：全量 `multi_turn_long_context` 有 45K–68K token 题，终测必须 `max-model-len ≥ 32K`、Path B、finalist 3 次均值；Base/SFT 基线还没跑。
10. **文档状态落后于实验**：`TASK-matrix`/`TASK-gate5b` 仍写“locked_awaiting_user_go / 暂停开工”，`INDEX` 仍写“未开始”，但旗舰 `arm2b_rsc_gvpo_v2_cont` 已到 Steps 13–21（21 行），Arm 1 r2 已启动但 `pool len=35`。

---

## 1. 当前实际状态（以本地文档 + Orca 记录为准）

| 项 | 可核实事实 | 证据/时间 |
|---|---|---|
| 旧主控 / DS-2 | 均撞额度墙，当前无人监控 | 用户 2026-12-14 18:xx |
| `ds_arm1_dapo_tuned_r2_l4` | **warmup Deque wave 1/2，policy_version=0**；`pool len=35`，SHA256 `37834fd5...`；PID 94652；GPU 9.0/22.5 GB | `REVIEW-flagship-direction-2026-12-14.md` §1 |
| `Arm 2b v2_cont` | **Steps 13–21（21 行）**；`k3_adj=0.0000`，`max|W-W0|≈1.6e-5..2.4e-5`；`staleness_age=0–5`；GPU 12.9/22.5 GB | 同上 |
| `Arm 1` baseline | 9/20；`kept=12/72`、`used=96`；`p(S)min=0.999925` | `COLAB_DS_ARM1_REPORT.md`（15:07 快照） |
| `Arm 2b` v1 | 9/40；`kept=16/72`、`used=128`；`k3_adj≤0.0077` | `gate5b_colab.md` §3 |
| Gate 5b-Colab | 5 项组件 smoke 通过；**无真 `verl v1+Ray/TQ` 1-step** | `gate5b_colab.md` §2.2 |
| 7/7 Gate | Gate 1–4 / 5a / 6 / 7 已过；Gate 6 是 8K smoke | `DS_review_results.md` |
| 仓库 | `src/`、`configs/`、`patches/` 空；`tests/ds_audit/` 只有 README；`git log` 空；`data/frozen/` 缺 CSV | 本地只读检查 |
| AutoDL | 未租用；0 / 140 GPU-h | `HANDOFF.md` |

**重要判断**：当前两条 run 都只能当 diagnostic：旗舰 `v2_cont` 是 continuation、`staleness_age=0–5`、可能 bf16 冻结；Arm 1 r2 是 Base-W0 但 `pool=35`。两者都不是 paired 对照，不能当算法胜负或简历数字。

---

## 2. 十条纠正

### C1 — Gate 5b-Colab 不等于真 `verl v1` 集成

- **证据**：`gate5b_colab.md` §2.2 的 4 项是 GVPO-TACA 单测、RSC+TIS 零漂移、vLLM 64 槽、1-step LoRA 反传 + merge；第 4 项使用 `train_wave_worker.py` / `rsc_tis_loss.py` 自定义 trainer。`COLAB_DS_ARM1_REPORT.md` 明确使用 `orchestrator_l4.py` + `rollout_wave_worker.py`。`step1_source_audit.md` §2 指出 `score_centering_ppo_loss` 需要 `v1/trainer_base.py` 写入的 `sc_correction`。
- **纠正**：Gate 5b-Colab 只能算**组件级 smoke 通过**；真 `verl v1 + Ray + TQ` 2×2 1-step、`agent_loop_tq.py:231`、`failure_keys` 路由、`score_centering` 生产路径仍未被证据化。**不能写“Gate 5b 已过”**。
- **动作**：补一条真 1-step，记录命令、退出码、Ray/TQ 日志、`agent_loop_tq.py:231` trace、受控 5xx 的 `failure_keys` 路径、`top_k=63`、64 槽唯一、`sc_support_aligned=1.000`、`lora_alpha=32`。

### C2 — 9 步数据在 lag 3–5，不是 8–14

- **证据**：`steps_per_wave=3, lag_waves=2`；Arm 1 表 `b_ver` Step 1–6 = 0、Step 7–9 = 3，`lag` 列 0–5。稳态公式：`(lag_waves-1)*steps_per_wave .. + (steps_per_wave-1) = 3..5`（训练前），训练后 4–6。
- **纠正**：`gate5b_colab.md` §4.2 的 “lag=3..5 下极其稳定” 是低滞后结论；`COLAB_DS_ARM1_REPORT.md` §6 的 “Steps 10–20 才进入真 off-policy” 是误读——每波 reset 回 3–5，不会自然涨到 8–14。
- **动作**：binding review C3 要求 `lag_waves=3`（a≈9）或 4（a≈12），或把当前 run 标 `quant_calib` 并另开 a≈8–14 对照；不要把 `a=6` 写成 true off-policy。

### C3 — DAPO/TIS 机制未触发

- **证据**：Arm 1 `dapo_clip_frac 0.0016–0.0057`（<0.6% token）、`ratio_p95 1.000–1.035`、`tis_clip ≤0.0003`；DAPO Clip-Higher 门槛 >1.2/1.28、TIS cap=2.0 门槛 >2.0，观测 ratio 几乎全 1.0。
- **纠正**：9 步的 “DAPO+TIS” 接近 vanilla PG + 小 KL；不能声称测过 DAPO clip 或 TIS 截断。
- **动作**：`lr=8e-5` 或更高 lag 的 active-regime probe；明确记录 `dapo_clip_hi/lo`、`tis_clip`、`ratio_p95`。

### C4 — 不是零混淆头对头

- **证据**：Arm 1 baseline `l_norm=2048, lr=1e-5, 未筛题`；Arm 2b v2 `l_norm=512, lr=2e-5, K=4 筛题`；r2 的 `lr=8e-5` 只改 Arm 1。steering 自称 “identical to Arm 2b tuned except Policy Loss”，但 Arm 2b v2 在 2e-5 冻结，不是 8e-5。
- **纠正**：r2 是 **Arm 1 LR-active 探针**，不是 RSC vs DAPO 的头对头；要头对头，必须 Arm 2b 也 8e-5 + 同 320 池 + 同 lag + 同 Patch A。
- **动作**：binding C4 暂停 headline；先修 parity（同 Base W0、同 pool SHA256、同 G/prompts/waves/seed/l_norm/lr、逐步 prompt UID hash、50-prompt 固定 eval）；当前 r2 `pool=35` 只能标 non-parity。

### C5 — bf16 merge ULP 冻结（**主假设，未证实**）

- **证据**：Arm 2b v2_cont Steps 13–21 `max|W-W0|≈1.6e-5..2.4e-5`、`k3_adj=0.0000`；binding review 报 Qwen3 权重 bf16 ULP≈`6e-5–2.4e-4`；`gate5b_colab.md` Check 4 的 1-step merge `max|delta|=3.815e-06`。
- **纠正（19:18/19:20 审计加严）**：**不能写“bf16 merge 冻结是真的”**。`3.815e-06 > 0` 只证明 fp32 里有更新，不证明部署权重移动；`max|W-W0|` 也必须在文档里定义是 fp32 pre-merge、fp32 post-merge 还是 bf16 post-merge，`W0` 是原始 Base 还是父 checkpoint。当前只能写“bf16 merge ULP 冻结是主假设”，由 C1 判定。
- **动作（C1 修正版）**：
  1. 用当前 adapter Δ，比较：`bf16(bf16(W0)+bf16(Δ))`（双舍入，最差）、`bf16(fp32(W0)+fp32(Δ))`（理想 merge）、`fp32(W0+Δ)`（参考）；
  2. 报告 `max/p99/mean |ΔW|`、`frac changed`、`frac |ΔW|>0.5 ULP`、`frac lost`、`KL(logp_bf16 || logp_fp32)`；
  3. **加阳性对照**：把 Δ 放大 10× / 100×，确认 probe 能检测到 >1 ULP 的变化；否则负结果不可解释；
  4. 写死 merge 算术精度（bf16 累加 vs fp32 累加后 round）与 `W0` 定义。
- **精度路径优先于 lr（19:18 F6）**：
  1. 先验证 **vLLM 原生 LoRA（`merge=false`）**：对比加载/不加载 adapter 的 logp；若 `verl#6380` 不复现，这是最干净的路径；
  2. **fp32 master + 单独 bf16 rollout 副本**：训练更新不被 merge 舍入，rollout 仍用 bf16；
  3. **fp16 rollout**（仅 L4 诊断；ULP 减半，但违反 bf16 合同，不能进主表）；
  4. **最后才是 lr / lora_alpha**；若改 lr，必须写 `TASK-matrix` v2.2 addendum、全臂同步、记入 parity 表。
- **日志**：`post-merge max|W-W0|`、`p99`、`frac_gt_ulp`、`frac_lost`、`lora_l2_delta`；只记 max 会高估。

### C6 — T0 192 条统计上不够

- **证据**：`hard_4xx` 70/192、rho=0.2252；`dup_noop` 15/192、rho=0.1564；Fisher-z 95% CI 分别约 [0.086, 0.355] 与 [0.015, 0.292]；门槛 `rho≥0.15` 的置信下界不满足。
- **纠正**：`B_exec` 的 “过” 是点估计过，不是置信下界过；`dup_noop` 只有 15 条触发，尤其脆。
- **动作**：扩到 ≥2,000 条（至少 640+），按环境/题 cluster bootstrap，报 rho 的 95% CI；在未扩样前把 `B_exec` 标 `provisional`。

### C7 — 边界套件被 `filter_groups` 吃掉

- **证据**：`filter_groups` 只保留 `r_task` 方差 >0 的组。边界题 8 条全合规（各 +0.5）→ 方差 0 → 丢弃；8 条全违规（各 -1）→ 方差 0 → 丢弃；只有混合组训练。Arm 1 Step 2 `bnd_pass=1.00, kept=0/8` 是直接例子。
- **19:18 F7 复算**：`bnd_pass` 全是 `1/16` 的倍数 → 每步 **2 个 boundary prompt × G=8 = 16 条轨迹，占 25%**，不是文档写的 16%；Arm 1/2b 的九步 `bnd_pass` 均值都约 0.576、逐点只差 1 条轨迹，说明结果几乎由 prompt 本身决定，对策略变化不敏感；`kept_grp` 理论上限是 `6/8=75%`，实测 22.2% 是“全部组”的 22.2%，换成 Track A 是 `16/(9×6)=29.6%`，**真实退化率约 70.4%，不是 77.8%**。
- **纠正**：`+0.5` 在通过率高时几乎不进入梯度；**全违规组（最该学的负样本）也被丢掉**；`boundary_pass_rate` 是 rollout 指标，不是训练信号；`77.8%` 退化率混入了边界 all-pass/all-fail，夸大了 Track A 难度。
- **动作**：
  1. 统计必须分 **Track A / Track B**，各报 `all-pass / mixed / all-fail`；
  2. 边界题也做 `K=4` 难度筛，优先留 `0<pass<4` 的混合题；
  3. 若全违规组仍被丢弃，再决定是否为 Track B 单独放开 `filter_groups` 或改分级拒答奖励（需 TASK addendum，不能私改）。

### C8 — 仓库不可复核

- **证据**：`src/`、`configs/`、`patches/` 空；`tests/ds_audit/` 只有 README；`git log` 无 commit；`data/frozen/` 只有 `EXPECTED_SHA256.txt` + README；原始 `metrics.jsonl`、`t0_audit_wave0.json`、`meta.json`、`adapter_config.json` 只在 Drive/Colab。
- **纠正**：当前所有表都不可从仓库独立复算；`AGENTS.md` 的 `git diff` 审查流程不可用；“代码与配置单一真相源”红线被违反。
- **动作**：拉 harness/证据包 → 记 SHA256 → 首个 `wip/colab-harness` commit；至少把 `metrics.jsonl`、`t0_audit_*.json`、`meta.json`、`adapter_config.json`、`screened_k4_pool_v2.json` 的 hash 清单落盘。

### C9 — Gate 6 8K 不是 BFCL 基线

- **证据**：`gate6_bfcl_smoke.txt` 用 `max_model_len=8192`；`DS_gate_review.md` 已警告全量 long-context 有 45K–68K token 题。
- **纠正**：`multi_turn_base 1/15` 只是 smoke；不能当 BFCL baseline；Base/SFT 的 AWM `Avg@4` 与 BFCL 全量还没跑。
- **动作**：终测 Path B、`max-model-len ≥32K`、finalist 3 次均值；先补 Base/SFT 基线。

### C10 — 文档状态落后

- **证据**：`TASK-matrix.md` / `TASK-gate5b.md` 写 `locked_awaiting_user_go / 暂停开工`；`INDEX.md` 写 Gate 5b “等契约”、10 步/SFT/K=4/80 步 “未开始”；`README.md` 写 “下一步 Gate 5b”；但 live 旗舰已到 Steps 13–21，Arm 1 r2 已启动且 `pool=35`。
- **纠正**：新窗口会读到互相矛盾的状态；接管后必须把所有状态改成“Phase 0 / takeover / correction in progress”。
- **动作**：本文件 + `TAKEOVER-2026-12-14.md` + `TAKEOVER_STATUS_2026-12-14.md`；在 `TASK-matrix`/`TASK-gate5b` 加 v2.2 addendum；更新 `HANDOFF`/`README`/`INDEX`。

---

## 3. 纠正后的实验契约（v2.2）

### 3.1 Phase 0A — 证据冻结（0 GPU-h）

- 拉取并 SHA256：`metrics.jsonl`、`meta.json`、`t0_audit_*.json`、`step_*_lora/adapter_config.json`、`screened_k4_pool_v2.json`、`shared_harness*/*.py`。
- 落盘 `docs/audit/COLAB_EVIDENCE_MANIFEST_2026-12-14.md` + `MANIFEST.sha256`。
- **不重启、不覆盖**任何运行中的 Colab。

### 3.2 Phase 0B — bf16 merge 探针（本机 CPU 可做 + Colab 1 次验证）

- 本机：`scripts/bf16_merge_ulp_probe.py`，比较 bf16 merge vs fp32 merge；输出 `max/p99/mean |Δ|`、`frac changed`、`frac |Δ|>ULP`、`frac lost`。
- 决策：
  - 若 fp32 merge 的 changed fraction 显著高于 bf16 → 先修 merge，lr 可保持 2e-5；
  - 若两者都低 → 必须提高 LR 或改用 fp32 导出评测；`lr=8e-5` 用 constant，不用 cosine 到 2e-5。

### 3.3 Phase 0C — 真 `verl v1 + Ray/TQ` 1-step（1×GPU）

- 2×2 1-step；记录 `agent_loop_tq.py:231`、`failure_keys`、`top_k=63`、64 槽唯一、`sc_support_aligned`、`dup_slots`、`lora_alpha=32`。
- **这是 Gate 5b-Colab 缺的那一块**；组件 smoke 不重跑。

### 3.4 Phase 0D — 异步 lag 探针（1×GPU）

- `lag_waves=3`（a≈9）或 4（a≈12），10–15 步；`G=8`、8 prompts、`l_norm=512`、同 pool。
- 目标：看 `k3_kl`、`tis_clip`、`p(S)`、`entropy`、`dapo_clip` 是否真的进入 active regime。
- 若预算不够，至少做一个 10 步 `lag_waves=4` 的 Arm 1/2b 对照，不要再用 lag 3–5 冒充 8–14。

### 3.5 Phase 0E — 同底盘对照

- 头对头必须：同 Base W0、同 pool（当前 r2 实际 `pool=35`；320 池未同步；2,000 池仍待建）、同 `l_norm`、同 `lr`、同 `lag_waves`、同 `max_turns`、同 Patch A、逐步 prompt UID hash。
- 若只跑 `lr=8e-5` 的 Arm 1，标 **Arm 1 LR-active probe**，不与 2e-5 的 Arm 2b v2 比胜负。
- 若要 LR 消融：2×2（Arm 1/2b × 2e-5/8e-5），或至少同 LR 的双臂。

### 3.6 Phase 0F — T0 与 Track A/B

- T0 扩到 ≥2,000；按环境/题 cluster bootstrap；报 rho CI。
- 统计分 Track A / Track B；各报 all-pass/mixed/all-fail；边界题做 K=4 筛。
- `B_exec` 在扩样前标 `provisional`。

### 3.7 Phase 0G — Arm 0 / 2a / Base 评测

- `Arm 0` SFT 1.5 Ep + FP32 合并权重 + 2,000 题池 + 三子类拒答集。
- `Arm 2a` `β₀` 梯度比标定 + 15–20 步。
- Base / Arm 0 的 AWM `Avg@4` + BFCL Path B 全量（≥32K，3 次均值）。

### 3.8 Gate 5b-AutoDL + 10 步 + 80 步

- 以上全绿后，才租 AutoDL：`Gate 5b-AutoDL`（4×4090 FSDP/NCCL/KV blocks）→ 10 步真实步时 → 80 步矩阵。
- **80 步矩阵继续 hold**；Colab 诊断不得混入终表。

---

## 4. 接下来 24 小时的动作顺序

1. **冻结**：让 `ds_arm1_dapo_tuned_l4` 自然到 18/18；保存 `metrics.jsonl`/`meta.json`/`t0_archive`；不重启。
2. **证据包**：拉 `Arm 1` baseline + tuned、`Arm 2b v1/v2` 的 raw metrics/checkpoint 配置；记 SHA256。
3. **C1 movement probe**：先做 binding review C1 的 8–16 prompt / bf16 vs fp32 merge logp/KL 探针；本机 `scripts/bf16_merge_ulp_probe.py` 作为权重级预检，结果写进 §5。
4. **真 1-step**：在 Colab 上补 `verl v1 + Ray/TQ` 2×2 1-step，落 `docs/audit/gate5b_integration.md`。
5. **文档**：更新 `HANDOFF`/`README`/`INDEX`/`TASK-matrix`/`TASK-gate5b`/`gate5b_colab`/`COLAB_DS_ARM1_REPORT` 的状态与 addendum。
6. **不租 AutoDL**，不启动 80 步。

---

## 5. 初始 bf16 merge 探针结果（本机合成，2026-12-14）

> 运行：`python scripts/bf16_merge_ulp_probe.py --table --out docs/audit/bf16_merge_ulp_2026-12-14.json`
> 原始数据：`docs/audit/bf16_merge_ulp_2026-12-14.json`；代码：`scripts/bf16_merge_ulp_probe.py`

| W0 sigma | `max|Δ|` | mode | changed | lost | `>0.5 ULP` | `max|bf16 Δ|` |
|---:|---:|:---:|---:|---:|---:|---:|
| 0.02 | 2.4e-5 | bf16 | 4.9% | 95.1% | 4.9% | 3.05e-5 |
| 0.02 | 2.4e-5 | fp32 | 10.4% | 89.6% | 4.9% | 4.88e-4 |
| 0.02 | 1.0e-4 | bf16 | 19.8% | 80.2% | 19.8% | 1.22e-4 |
| 0.02 | 1.0e-4 | fp32 | 28.8% | 71.2% | 19.8% | 4.88e-4 |
| 0.02 | 2.4e-4 | bf16 | 41.3% | 58.7% | 41.3% | 2.44e-4 |
| 0.02 | 2.4e-4 | fp32 | 48.1% | 51.9% | 41.3% | 4.88e-4 |
| 0.05 | 2.4e-5 | bf16 | 2.0% | 98.0% | 2.0% | 3.05e-5 |
| 0.10 | 2.4e-5 | bf16 | 1.0% | 99.0% | 1.0% | 3.05e-5 |

**结论**：

1. 在观测到的 `max|W-W0|≈1.6e-5..2.4e-5` 下，bf16 merge 只改变约 **1–5%** 的元素（取决于权重尺度），**>95% 的 LoRA delta 被舍掉**；这与 `k3_adj=0`、`tis_clip=0` 的“策略冻结”一致。sigma=0.02 时 changed=4.9%，**刚好低于 19:18 F5 的 5% gate**；sigma≥0.05 时只有 1–2%，更明确低于 gate。
2. **fp32 merge 不是充分修复**：它只把 changed 从 4.9% 提到 10.4%（sigma=0.02）；因为大多数 delta 仍低于半个 ULP。`max|bf16 ΔW|` 可能跳到 4.88e-4（少数元素跨一个 ULP），但 changed 仍低——**只看 max 会误判**，必须看 changed fraction / `>0.5 ULP` 占比。
3. 要让 changed 进入 20–40% 区间，需要 `max|ΔW|≈1e-4–2.4e-4`；但**不要直接加 lr**（19:18 F6）：先修精度路径（vLLM 原生 LoRA `merge=false` / fp32 master + bf16 rollout / fp16 诊断），最后才改 lr。若最终必须改 lr，8e-5 只是 borderline，1.6e-4 也不保证；必须 TASK addendum + 全臂同步 + parity 表记录。
4. 这是**权重级预检**，强支持“bf16 merge 冻结”假设，但**不是 model-level 证实**；C1 仍需 `KL(logp_bf16||logp_fp32)`、`frac lost`、10×/100× 阳性对照，并写死 merge 算术与 `W0` 定义。19:18/19:20 审计明确要求：**在 C1 通过前，不得把“bf16 冻结”写成已证实。**

---

## 6. 明确不做

- 不租 AutoDL 跑 80 步；
- 不把 9 步诊断写成 “Arm 2b 更好 / RSC 更好”；
- 不在 lag 3–5 下宣称 “异步稳定”；
- 不在没有真 `verl v1` 1-step 的情况下写 “Gate 5b-Colab 已过”；
- 不在没有 Track A/B 分栏的情况下宣称 “边界拒答套件有效”；
- 不在 Arm 2b 仍是 2e-5 的情况下把 Arm 1 r2 的 8e-5 称为 “零混淆头对头”；
- 不把 `1/15` BFCL smoke 或 9 步曲线写进简历/论文 headline。

---

## 7. 证据地图

| 主题 | 文件 |
|---|---|
| Gate 5b-Colab 组件 smoke | `docs/audit/gate5b_colab.md` §2.2 |
| Arm 2b v1 9 步 | `docs/audit/gate5b_colab.md` §3 |
| T0 192 条 | `docs/audit/gate5b_colab.md` §3.1 |
| Arm 1 9/20 + tuned 14/18 | `docs/impl_notes/COLAB_DS_ARM1_REPORT.md` + Orca 记录 |
| 7/7 Gate | `docs/audit/DS_review_results.md`、`gate4/5/6/7` |
| 合成漂移扫描 | `docs/audit/EXP-2026-12-14-async-drift-sweep.md` + JSON |
| 源契约 | `docs/audit/step1_source_audit.md` |
| 任务矩阵/ Gate 5b | `docs/tasks/TASK-matrix.md`、`docs/tasks/TASK-gate5b.md` |
| 接管状态 | `docs/audit/TAKEOVER_STATUS_2026-12-14.md` |
| 接管计划 | `docs/impl_notes/TAKEOVER-2026-12-14.md` |

---

**签字规则**：本文件由接管会话撰写，**不构成自我批准**。代码/实验是否放行，由用户或 fresh 只读 reviewer 在 `docs/reviews/` 另行签字。
