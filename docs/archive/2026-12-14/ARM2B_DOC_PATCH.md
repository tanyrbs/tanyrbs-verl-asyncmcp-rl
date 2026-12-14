> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/runs/arm2b/ARM2B_DOC_PATCH.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# Arm 2b Doc Patch — old → new

> Owner: Arm 2b owner
> Date: 2026-12-14
> Purpose: 给总控/anti 的替换块。**本文件不直接改目标文档**；只写“删哪句 / 换成哪句 / 理由”。
> Binding: `REVIEW-strict-audit-2026-12-14.md`（19:15）优先于 `REVIEW-flagship-direction-2026-12-14.md`（19:05 方向记录）。
> 规则：只改“当前段落”；被删的旧描述原文放 `SUPERSEDED.md`；raw 数字/日志/checkpoint 不删。

---

## 19:55 REAL-DATA OVERRIDE（优先于以下 P0–P11）

> 以下 P0–P11 是 19:49 前基于“未拉 raw”的草稿；19:55 已从 Drive 拉取真实 `metrics/meta/pool/t0`。总控应用时以本节为准，P3/P6/P7 的旧措辞要按这里改。

1. **v2 不是不存在**：`arm2b_rsc_gvpo_l4_v2` 14 行、`global_step=12`、`LATEST=step_012_lora`；`prior_metrics_1_14` 与它同 SHA `bf056ede...`。
2. **v2_cont 不是 21 行**：27 行、`global_step=27`；21 行只是中间快照；27 = 父 14 + continuation 13。
3. **不是全程冻结**：`k3_adj` 在 10 个 step >0（8,12,13,15,19,21,22,23,25,26），峰值 `0.027239`（Step 25）；`Step 16–18 k3_adj=0` 只是局部。bf16 merge 仍可能是部分 step 的原因，需 F5 probe。
4. **pool 35 是最终筛后池**：`screened_k4_pool_v2.json` 的 `mixed_prompts` 长度 35，SHA `37834fd5...`；Arm 1 r2 用的是同一 SHA。320/160/176 是候选/中间数，2,000 是未冻结的生产目标；**不要再写“35 不是 320 = fallback”**。
5. **B_exec 被 1,121 条推翻**：`hard_4xx` rho `0.1043`、`dup_noop` rho `0.0661`，均 `<0.15`，`recommend_include_in_B_exec=false`；此前 192 条的 0.225/0.156 是小样本噪声。
6. **仍然不能做 head-to-head**：pool 同 SHA 只解决了数据池；v2_cont 是 continuation，Arm 1 r2 是 Base W0；lr/lag 也不同。
7. **lag 仍不合格**：`batch_policy_version=0–21`、`staleness_age=0–5`，未到 8–14。

---

## P0 — `HANDOFF.md` §0（旗舰证据口径）

> 说明：19:15 版 §0 已部分修正；若旧版仍保留下面这句，按此替换。

**删这句（旧）**：

> 当前旗舰证据不能采信：`k3_adj=0`、`tis_clip=0` 与“LoRA 合并进 bf16 后被 ULP 量化冻结”一致。

**换成（新）**：

> 当前旗舰证据不能采信：`k3_adj=0` 是 WTC 恒等式 + `max(0, ·)` 截断，`tis_clip=0` 只说明机制未触发；bf16 merge 冻结仍是**主假设**，需 F5 probe + 10×/100× 阳性对照。当前 `staleness_age=0–5` 未到 `a≈8–14`；两路 Colab live status 未验证（strict audit F11）。

**理由**：避免把“恒等式/机制未触发/未验证假设”写成已证实结论。

---

## P1 — `HANDOFF.md` §2.1（旗舰 v1 描述）

**位置**：`HANDOFF.md` §2.1，`- 9 步实证：...` 这一条。

**删这句（旧）**：

> 9 步实证：`RSC+TIS` 在 `lag=3..5` 下极其稳定（`aligned=1.000, p(S)≥0.99995, tis_clip≤0.0002, k3_adj≤0.0077`）；同时定位出未筛题退化率 `77.8%`、`l_norm=2048+lr=1e-5` 致 `grad_norm` 过小（`0.013–0.077`）以及全序列 `lm_head` 显存冗余三项瓶颈，由此定出 **方案 A（`Arm 2b v2`）** 升级。

**换成（新）**：

> v1 9 步在 `lag=3..5` 的近 on-policy 区；`k3_adj≤0.0077`、`tis_clip≤0.0002`、`p(S)≥0.99995` 只是低滞后/实现自检，**不能**证明异步稳定性（`k3_adj` 还是 WTC 恒等式 + `max(0, ·)` 截断）。未筛题退化率含 boundary 组结构性 0 方差；Track A 约 70.4%（strict audit F7），不是 77.8%。`l_norm=2048 + lr=1e-5` 下 `grad_norm=0.013–0.077` 是观察，不是“必须改 lr”的结论；v2 先修 precision，再谈 lr。

**理由**：`k3_adj=0/≤0.0077` 不是算法稳定性；77.8% 混入 boundary；`lr` 不是第一杠杆（strict audit F2/F6/F7）。

---

## P2 — `HANDOFF.md` §2.1（14:39 “外部接手运行中”）

**位置**：`HANDOFF.md` §2.1，`- **最新状态（14:39 用户确认）** ...`。

**删这句（旧）**：

> **最新状态（14:39 用户确认）**：**方案 A (`Arm 2b v2`) 已有独立会话接手并运行约 1 小时**，Google Drive 预计已有新产出。**新主控窗口严禁重复启动或写覆盖该实验**，待其完成后直接只读审计 Drive 数据即可。

**换成（新）**：

> **最新状态（19:15 证据口径）**：`v2_cont` 有 21 行 `metrics.jsonl`（截图可见 Steps 13–21），`k3_adj=0`、`max|W-W0|≈1.6e-5..2.4e-5`；两路 Colab live status 未验证（strict audit F11），不要再用 14:39 的“外部接手运行中”表述。以 Drive/manifest 为唯一事实源。

**理由**：两路连接均 false，14:39 是过期快照；避免新窗口按“仍在跑”背书。

---

## P3 — `HANDOFF.md` §2.2（Arm 1 r2 pool）

**位置**：`HANDOFF.md` §2.2，`- **最新核对（19:05）** ...`。

**删这句（旧）**：

> `scratchpad` 显示 `ds_arm1_dapo_tuned_r2_l4` 的 **`pool_v2 len=35`**（SHA256 前缀 `37834fd5e0bf56af1289a28232068bae1ce76d...`）；35 很可能是 320 候选的最终筛后池，不能仅凭 35≠320 判定 fallback。

**换成（新）**：

> `scratchpad` 显示 `ds_arm1_dapo_tuned_r2_l4` 的 **`pool_v2 len=35`**（SHA256 前缀 `37834fd5e0bf56af1289a28232068bae1ce76d...`）。**35/160/176/320/2,000 的 pool 血缘未定**；35 可能是最终筛后池、也可能是 fallback，**不能定论**。需要 `pool registry`（stage/path/count/SHA/used_by）。

**理由**：`REVIEW-doc-consistency` P1-10 与 strict audit F4 指出 35/160/320/2000 四套数字没有血缘表；不能把 35 写成“最终筛后池”或“fallback”。

---

## P4 — `docs/audit/gate5b_colab.md` §3（配置 16%）

**位置**：`gate5b_colab.md` §3 开头 `> 配置：... 16% 三子类边界拒答）。`

**删这句（旧）**：

> 16% 三子类边界拒答）。

**换成（新）**：

> 16% 三子类边界拒答设计值；**实测每步 2 个 boundary prompt / 8 = 25%**（strict audit F7），且 all-pass/all-fail 会被 `filter_groups` 丢弃。

**理由**：`bnd_pass` 分母是 1/16 的倍数，实测 25%；16% 是设计值，不是实际算力占比。

---

## P5 — `docs/audit/gate5b_colab.md` §4.2（“RSC+TIS 稳定”）

**位置**：`gate5b_colab.md` §4.2 第 2 条。

**删这句（旧）**：

> **`RSC+TIS` 稳定性与受限 TACA 护栏实证**：Steps 1–9 在 `lag=3..5` 下 `sc_support_aligned = 1.000`、`p(S) = 0.99995–0.99999`、`tis_clip ≤ 0.0002`、`k3_adj ≤ 0.0077`；Step 9 坏轮占比 `39%` 时 `b_max=0.20` 正确限制投影幅度（`barA_tool = -0.770`），防止过度抬升。

**换成（新）**：

> **`RSC+TIS` 低滞后自检（不是稳定性结论）**：Steps 1–9 在 `lag=3..5` 下 `sc_support_aligned=1.000`、`p(S)=0.99995–0.99999`、`tis_clip≤0.0002`、`k3_adj≤0.0077`；这些主要是 WTC 恒等式/近 on-policy 的结果，**不能证明异步鲁棒性**。Step 9 `barA_tool=-0.770` 的投影语义需 metric dictionary 才能解释，不能直接当作 TACA 正确性证据。

**理由**：strict audit F2/F9；`k3_adj` 是恒等式+截断，`tis_clip=0` 是机制未触发。

---

## P6 — `docs/audit/gate5b_colab.md` §4.3（77.8% / 160 / T0）

**位置**：`gate5b_colab.md` §4.3 第 3 条。

**删这句（旧）**：

> **未筛题退化率高达 `77.8%`**：`kept_grp` 均值仅 `1.78/8` → **方案 A 必做轻量 `K=4` 难度预筛**（对约 160 道训练候选跑 1 波 `K=4 = 640` 条轨迹，筛出 `0 < pass < 4` 混合题 + 16% 三子类拒答，冻结 `screened_k4_pool_v2.json` 存 Drive 供全臂复用，并同步扩大 T0 审计至 `n=640+`）。

**换成（新）**：

> **Track A 退化率约 `70.4%`**：`kept_grp` 均值 `1.78/8` 混入了 boundary 组结构性 0 方差；剔除 boundary 后 Track A 约 `70.4%`，不是 `77.8%`（strict audit F7）。K=4 筛题仍需要，但 **160/176/320/2,000 的候选→筛后池血缘未定**；`screened_k4_pool_v2.json` 的 count/SHA 未记录，T0 目标仍是 `≥2,000`（640 只是最低扩样）。

**理由**：strict audit F7/F8；77.8% 夸大 Track A；160/176/320/2000 没有 registry；T0 640 不是 2,000。

---

## P7 — `README.md` 当前状态（7/7、bf16、C2）

**位置**：`README.md` `## 当前状态（2026-12-14）` 第 2–4 条。

**删这句（旧）**：

> - **前置门禁 7/7 通过** ...  
> - **19:05 方向纠偏（binding）**：... 与 bf16 merge 冻结一致；Arm 1 r2 实际 `pool len=35`，不是 320。**先做 C1 movement probe → C2 3-step LR gate → C3 lag → C4 parity → C5 证据冻结** ...  
> - **下一步**：按 binding C1–C6 执行 ...

**换成（新）**：

> - **Gate 1–4 / 5a / 6 / 7 通过；Gate 5b 组件 smoke 通过，真 `verl v1 + Ray + TQ` 1-step 未跑；Gate 5b 未过。**  
> - **19:15 严格审计（最新 binding）**：`bf16 merge 冻结`是主假设、待 F5 probe（含 10×/100× 阳性对照）；`k3_adj=0` 是恒等式+截断；pool 35/160/176/320/2,000 血缘未定。**当前顺序：P0-R1/R2 证据冻结+commit → Base eval → F5 movement probe → 真 1-step → 5-step gate → C3/C4**；precision 修复前不得先加 lr。  
> - **下一步**：按 `REVIEW-strict-audit-2026-12-14.md` §5.2 执行；AutoDL 80 步仍 No-Go。

**理由**：README 仍把组件 smoke 写成 7/7、把 bf16 写成已证实、把 C2 lr 当第一杠杆；与 strict audit F5/F6/F9 冲突。

---

## P8 — `TASK-matrix.md` §3.1 Colab-C（15–25 步 / a≈8–14）

**位置**：`TASK-matrix.md` §3.1 `Colab-C` 行。

**删这句（旧）**：

> **并行算法跑动验证①：`Arm 2b (RSC+TIS)` & `Arm 1 (DAPO+TIS)`（各 15–25 步）** ... 保持 `G=8` 不变 ... 显式 `Deque` 模拟稳态滞后 `a ≈ 8–14`；采集 ... 验证零 OOM/NaN 与健康爬坡，按日志微调超参

**换成（新）**：

> **并行算法跑动验证①（诊断，不排序 arms）**：`Arm 2b / Arm 1` 各 15–25 步、`G=8`、`a≈8–14` 仅用于工程健康度与遥测完整性；**8 prompts/step × 1 seed 不能做 arm ranking**（strict audit F3）。Gate 5b-Colab Arm 诊断需重定义为“真 1-step + movement gate + 遥测 + 固定 eval harness”，待用户批准（strict audit §5.5）。

**理由**：strict audit F3/F5.5；15–25 步曲线统计功效不足，不能排序 arms。

---

## P9 — `TASK-matrix.md` §2.3（lr=1e-5 vs 8e-5）

**位置**：`TASK-matrix.md` §2.3，`AdamW 起步 lr = 1.0e-5` 这一句。

**在旧句后加（不是删合同）**：

> **合同值 `lr=1.0e-5` 不变。** 任何 `2e-5 / 8e-5 / 1.6e-4` 只允许作为显式 probe 自变量，必须先写 `TASK-matrix` v2.2 addendum，并在所有臂同步；在 precision 路径（F5）修复前，不得用提高 lr 作为第一杠杆（strict audit F6）。

**理由**：防止 probe lr 悄悄替换生产合同，破坏 parity。

---

## P10 — `TASK-matrix.md` §3.2（Arm 2b 80 步 / 起点）

**位置**：`TASK-matrix.md` §3.2 表 `② Arm 2b（唯一旗舰主推）` 行。

**在旧行后加（不是删 80 步计划）**：

> **起点裁定待用户批准**：主矩阵建议统一从 `Arm 0`（SFT 合并权重）起跑；Base W0 只做 Zero-SFT / movement probe 对照，不混入主表（strict audit §5.5）。在 P0-R1/R2 + Base eval + F5/F6 通过前，80 步仍 **No-Go**；“唯一旗舰主推”不等于“现在可开跑”。

**理由**：`REVIEW-flagship` C4 的 Base W0 与 `TASK-matrix` 的 Arm 0 冲突；strict audit 建议 Arm 0 主矩阵 + Base W0 对照。

---

## 11. `TASK-gate5b.md`（可选 addendum）

**位置**：`TASK-gate5b.md` `Stage A` 第 1–2 条。

**在旧段落加**：

> **Gate 5b-Colab 状态口径**：组件 smoke 通过 ≠ Gate 5b 通过；真 `verl v1 + Ray + TQ` 2×2 1-step、`agent_loop_tq.py:231`、受控 5xx `failure_keys` 未跑。Arm 诊断的“15–25 步 ranking”按 strict audit §5.5 重定义，待用户批准。

**理由**：strict audit F9/F5.5；避免新窗口把组件 smoke 当 Gate 5b 已过。

---

## 12. 应用顺序建议

1. 先应用 P1–P3（HANDOFF），因为它是新窗口的第一入口。
2. 再应用 P4–P6（gate5b_colab），保留原始 9 步表和历史数据，只改描述。
3. 再应用 P7（README）。
4. 最后应用 P8–P11（TASK），并在 `SUPERSEDED.md` 留旧句。
5. 应用后跑一次 `grep -n "RSC+TIS.*稳定\|77.8%\|pool len=35\|7/7"` 确认无残留。
