> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/reviews/REVIEW-flagship-direction-2026-12-14.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# REVIEW — 旗舰 Arm 2b v2 方向纠偏与 Phase 0 深度复核（2026-12-14 19:05）

> Owner: anti（主控 / GPU owner / 裁判）  
> Status: **binding_direction_correction（立即生效）**  
> Scope: Phase 0 Colab；旗舰 **Arm 2b v2**（`colab-mcp-3`，L4）与 **Arm 1 r2**（`colab-mcp-2`，L4）  
> Supersedes: `msg_fa789e1b5360` 中“直接进 `v2_tuned`、`lr=8e-5`”的执行顺序；**保留**其 `l_norm=512`、`lora_alpha=32`、Base-W0 起步、stop-loss 结论  
> Input / ratification: `docs/impl_notes/CORRECTION-2026-12-14.md`（dual-hat 接管会话的十条纠正）在本文件中被 anti 主控复核、收窄为可执行的 C1–C6；两者冲突时以本文件为准  
> Algorithm contract: **不变**。本文件只改 Phase 0 的执行顺序、对照口径与证据标准，不改 `RSC+TIS` / `GVPO-TACA` / 三子类奖励的锁定契约。  
> **19:15 execution-order update**: `docs/reviews/REVIEW-strict-audit-2026-12-14.md` is the current binding direction. This file remains the 19:05 direction record; for current order use strict audit §5.2 (**P0-R1/R2 → Base eval → F5 movement probe → real 1-step → 5-step gate → C3/C4**). Do **not** use C2's `8e-5/1.6e-4` as the first lever.

---

## 0. 一句话裁决

**当前“RSC+TIS 很稳定”的旗舰证据不能采信。**  
`k3_adj=0`、`tis_clip=0` 与“部署策略被 bf16 merge 量化冻结”高度一致，但**尚未由 C1 probe 证实**；当前 `staleness_age=0–5` 未进入批准的 `a≈8–14`；Arm 1 r2 的 `pool_v2` 显示 35 条，但 **35/160/320/2,000 血缘未定**，不能仅凭 35≠320 判 fallback；它是否与 Arm 2b 使用同一 SHA256/顺序也尚未验证——因此“zero-confounder 头对头”目前**未建立**。

**在“策略确实移动”门禁通过前，冻结 `v2_tuned` / `lr` 扫描 / Arm 2b vs Arm 1 headline 对比。**

---

## 1. 现场事实（截至 2026-12-14 19:05）

| 轨道 | 载体 / 笔记本 | GPU | 当前状态 | 关键证据 |
| :--- | :--- | :--- | :--- | :--- |
| **Arm 2b v2_cont（旗舰）** | `colab-mcp-3` / `Untitled3.ipynb`（cell `NORvDvLba1fL`） | **L4 22.5 GB**（已确认；此前 `msg_a7eb...` 的 T4 报告为过期/错误） | 截图显示 Steps 13–21；训练/rollout 进程仍活；属 continuation，不是 Base-W0 新跑 | `metrics.jsonl` 21 行（截图显示 Steps 13–21）；`mode=rsc_tis`、`l_norm=512`、`batch_policy_version=12/15`、`staleness_age=0–5`；vLLM 0.35.0、192 active、176 tool jobs、86.0 s；GPU 12.9/22.5 GB |
| **Arm 1 r2（对照）** | `colab-mcp-2` / `scratchpad` | **L4 22.5 GB** | Warmup Deque wave 1/2，`policy_version=0` | `ds_arm1_dapo_tuned_r2_l4`；`pool len=35`、SHA256 `37834fd5e0bf56af1289a28232068bae1ce76d...`；PID 94652；GPU 9.0/22.5 GB |
| **上一轮纠偏** | `msg_fa789e1b5360` | — | 待执行 | Steps 16–18：`k3_kl_raw=0.00116 < kl_0=0.00135`、`k3_adj=0.0000`、`tis_clip=0.0`；`max|W-W0|≈1.6e-5..2.4e-5` |

### 1.1 三条事实核对

1. **`Untitled3` 是我们的旗舰，`scratchpad` 是 Arm 1。**  
   `Untitled3` 的 `mode=rsc_tis`、`l_norm=512`、`batch_policy_version=12/15` 对应 Arm 2b v2_cont；`scratchpad` 的 `ds_arm1_dapo_tuned_r2_l4`、`pool len=35` 对应 Arm 1 r2。不要在两个 notebook 之间混用指标。

2. **GPU 是 L4，不是 T4。**  
   两张截图都显示 `GPU RAM 22.5 GB`（L4 23034 MiB）。此前 `msg_a7ebf5d0cc01` 的 “Tesla T4 15360 MiB” 是错误/过期信息。**T4-fp16 补丁不应处于激活状态**；若曾应用，必须先确认已回退，且 T4/L4 指标不得混表。

3. **Arm 1 r2 的 `pool_v2` 显示 35 条，血缘未定。**  
   `scratchpad` 显示 `Verified read-only pool_v2: len=35`、SHA256 `37834fd5...`。`msg_7f7e562253ca` 说“320-candidate”，`gate5b_colab.md` §4.3 说“约 160 道候选 × K=4”，`TAKEOVER_STATUS` 又记录 `screen_k4_pool.py` 的 176 候选 × K=4 = 704；**35/160/176/320/2,000 的血缘没有一张 registry**。因此 35 可能是最终筛后池，也可能是 fallback，**不能定论**。真正未验证的是：Arm 2b v2_cont 是否使用同一个 `pool_v2` SHA256、同一 prompt 顺序。**“同池 zero-confounder”当前是“未建立”，不是“已证伪”。**

### 1.2 证据等级（避免把推断写成事实）

| 等级 | 内容 | 说明 |
| :--- | :--- | :--- |
| **A：截图直接可见** | L4 22.5 GB；`metrics.jsonl` 21 行；可见 Steps 13–21；`mode=rsc_tis`、`l_norm=512`、`batch_policy_version=12/15`、`staleness_age=0–5`；Arm 1 r2 `pool_v2 len=35`、SHA256 前缀 `37834fd5...`；GPU 12.9/22.5 与 9.0/22.5 | 截图是当前最硬证据；完整文件仍需只读拉取 |
| **B：Orca steering 记录** | Steps 16–18 `k3_raw=0.00116`、`kl_0=0.00135`、`k3_adj=0`、`tis_clip=0`；`max|W-W0|≈1.6e-5..2.4e-5`；`lr=2.0e-5`；320-candidate 池；T4 报告 | 来自 `msg_fa789e1b5360` / `msg_7f7e562253ca` / `msg_a7eb...`；需 raw `metrics.jsonl`/`meta.json` 复核 |
| **C：待验证假设** | bf16 merge 冻结是 `k3_adj=0` 的主因；`pool_v2` 35 是 320 候选的最终筛后池；当前 `v2_cont` 仍在跑；Arm 2b 与 Arm 1 的 pool SHA 相同 | C1 probe / Drive 文件 / `meta.json` 未读前，只能写“疑似/未验证” |

---

## 2. 为什么当前旗舰数据不能回答实验目标

### 2.1 目标要求的是 `a≈8–14` 的异步对照，当前是 `a≈0–5`

`Untitled3` 的 `batch_policy_version` 在 Steps 13–18 为 `12`、Steps 19–21 为 `15`，对应 `staleness_age=0–5`。  
`TASK-matrix.md` §3.1、`TASK-gate5b.md` §1.2、`REVIEW-algo-decision.md` v2.1 都要求 `a≈8–14`。当前数据仍在近 on-policy 区，`k3_adj=0` 不能区分“估计器稳定”与“策略没动”。

### 2.2 目标要求的是“策略在学”，当前证据与“部署策略冻结”一致

`max|W-W0|≈1.6e-5..2.4e-5` 低于典型 Qwen3 权重（0.01–0.05）的 bf16 ULP（约 `6e-5–2.4e-4`）。如果 LoRA 合并进 bf16 后大部分元素被舍入回 `W0`，那么：

- vLLM rollout 看到的策略没有变化；
- `k3_adj=0`、`tis_clip=0` 是**量化伪影**，不是 `RSC+TIS` 的稳定性；
- 后续 `lr` 扫描、`l_norm` 扫描、Arm 2b vs Arm 1 对比都会变成“两个冻结策略的噪声比较”。

这是当前旗舰最危险的 failure mode，必须先排除。

### 2.3 目标要求的是 paired 对照，当前是 continuation + 35 题池

- Arm 2b v2_cont 是从前一个 checkpoint 继续，不是 Base-W0 新跑；
- Arm 1 r2 是 Base-W0 + `pool_v2`（35 条；35/160/320/2,000 血缘未定）；
- 两边的起始权重、数据池、步数、可能还有 LR 都不同。

即使 `k3_adj` 非零，这也不是“RSC+TIS vs DAPO+TIS”的干净对照。**当前不能产出 head-to-head 结论，也不能写简历/论文。**

### 2.4 目标要求 140 GPU-h 预算纪律，当前方向会烧掉预算而不产生可解释信号

在“策略冻结”未排除前继续 `v2_tuned`、`lr=8e-5`、15–18 步，最可能的结果是：

- `k3_adj` 仍为 0 → 无法判断是 LR 不够、merge 冻结、还是优化器没走；
- 若强行加 LR 到 `1.6e-4+`，又可能在 `a=6` 下触发 stop-loss，得到不可归因的失败；
- 最终既没有算法结论，也没有干净的 quant 诊断。

**先花 10 分钟做 movement probe，比再花 1–2 小时跑 18 步更符合预算纪律。**

---

## 3. 纠偏（Binding，按顺序执行）

### C1 — 先过“部署策略确实移动”门禁（最高优先级）

在 `colab-mcp-3` / `Untitled3` 上，用同一批 8–16 个固定 prompt，比较：

1. `bf16(W0)`：当前 rollout 的基座策略；
2. `fp32(W0+Δ)`：LoRA 合并后的理想策略；
3. `bf16(W0+Δ)`：实际部署的合并策略。

至少记录：

- `KL(bf16_merged || bf16_base)`、`KL(fp32_merged || bf16_base)`；
- `max|bf16(W0+Δ) - W0|`；
- `|ΔW| > 0.5 ULP` 的元素占比；
- `mean |logp_fp32 - logp_bf16|`。

**判定：**

- `fp32` 变了、`bf16` 没变 → 坐实 bf16 merge 冻结；进入 C2 的 LR/merge 修复；
- `fp32` 也没变 → 不是 ULP，问题在优化器/gradient/LoRA 更新；先查 optimizer state、`requires_grad`、loss scale、grad clip，不要加 LR；
- 两者都变 → 才允许进入 C2 的 3-step gate。

### C2 — `v2_tuned` 暂缓；先做 3-step LR gate，不要直接 15–18 步

> **19:15 strict audit correction**: 本节是 19:05 的历史记录，**不是当前指令**。当前顺序是 **先修 precision 路径**（F5 probe + 10×/100× 阳性对照），再决定是否动 `lr`；precision 可修时保持合同 `lr`。任何 `lr` 改动必须写 `TASK-matrix` v2.2 addendum，并在所有臂同步，不能只改单臂。

- 保留 `l_norm=512.0`、`lora_alpha=32`、`Base W0`、`fresh AdamW`；
- 先跑 **3 步** `lr=8.0e-5`，第 3 步就测 C1 的 post-merge 指标与 `k3_raw-kl_0`（带符号，不要只看 `max(0, ...)`）；
- 若 `max|bf16 ΔW| < 1e-4` 或变化元素占比 `<5%`，把 `lr` 提到 `1.6e-4` 再跑 3 步；
- 只有 3-step gate 通过，才允许 15–18 步；否则不要烧长跑。

> 说明：`lr=8e-5` 是当前 `2e-5` 的 4×，线性外推 `max|ΔW|` 约 `6.4e-5–9.6e-5`，仍在 1e-4 附近，不能称为“decisively above ULP”。

### C3 — 修 lag：`lag_waves=3`（a≈9）或 `4`（a≈12）

当前 `lag_waves=2` → `a≈6`，截图实测 `staleness_age=0–5`，低于批准的 `8–14`。  
两种合规做法：

1. 把 `lag_waves` 提到 `3` 或 `4`，重跑 15–18 步；
2. 或把当前 run 明确命名为 `..._quant_calib`，只用于 C1/C2 的量化诊断；另开一轮 `a≈8–14` 的 off-policy 对照。

**不要把 `a=6` 的结果写成“true off-policy”或“稳态异步”。**

### C4 — 暂停 Arm 2b vs Arm 1 headline；先修 parity

当前 Arm 1 r2 的 `pool_v2` 显示 35 条（35/160/320/2,000 血缘未定）；它与 Arm 2b v2_cont 是否同 SHA256/同顺序未验证，且 Arm 2b 是 continuation。  
在以下条件全部满足前，**不得**把两边的 `r_task`/`k3_adj`/`tis_clip` 放在同一张“head-to-head”表里：

- 两边都从 **Base W0** 起步；
- 两边都读同一个 `screened_k4_pool_v2.json`（路径、count、SHA256 写入 `meta.json`）；
- 同 `G=8`、`prompts_per_step=8`、`steps_per_wave`、`lag_waves`、`max_turns=6`、`seed=2026`、`l_norm=512`、`lr`、warmup/min_lr；
- 每步记录 sorted prompt UID hash，逐步对齐；
- 跑完做同一个 50-prompt 固定 eval（`T=0.6` 或 greedy）。

若不满足，只能标 **non-parity diagnostic**，不得进入 headline。

### C5 — 冻结证据，再花 GPU 时间

在任何新长跑前，把以下文件同步到 Drive，并在 `docs/audit/` 留一份 SHA256 清单：

- `arm2b_rsc_gvpo_v2_cont/metrics.jsonl`（21 行，Steps 13–21）；
- `meta.json`、`latest_lora/`、`optimizer.pt`；
- `screened_k4_pool_v2.json` 的 path/count/SHA256；
- `adapter_config.json`（`lora_alpha=32`, `r=32`）；
- C1 的 probe 原始输出。

没有这些，后续任何“改进”都不可复核。

### C6 — 当前 `v2_cont` 的处理

- 若它仍在 Steps 13–27 内正常运行：**让它跑完**，作为“frozen-policy diagnostic”保留；不要重启、不要改配置；
- 若它已经停：**不要 resume 到 `v2_tuned`**；先做 C1/C2，再从 Base W0 开新 run；
- 当前 `v2_cont` 的指标不得混入最终 AutoDL 80 步对比表。

---

## 4. 深度复核：实验目标 vs 当前证据 vs 缺口

| 实验目标 | 当前证据 | 缺口 | 裁决 |
| :--- | :--- | :--- | :--- |
| **RSC+TIS 在 `a≈8–14` 下优于 DAPO+TIS** | 当前 `a≈0–5`；`k3_adj=0`、`tis_clip=0`；可能 bf16 冻结 | 先过 C1；再把 lag 提到 8–14；再 paired 同池同起点 | **No conclusion** |
| **GVPO-TACA 优于 flat Dr.GRPO** | 无 flat arm；无 ablation | 需要 Arm 3C 或至少 15 步同起点对照 | **No data** |
| **三子类边界拒答提升 BFCL Irrelevance/Miss-*** | 边界组 all-pass 被 `filter_groups` 丢弃；无 BFCL 全量 | 需要 Track A/B 分开统计 + 32K 全量 BFCL | **No data** |
| **AWM-Unseen `Avg@4` 胜出** | 无 AWM-Unseen eval；仅训练 `r_task` | 需要 80 环境冻结评测 + bootstrap | **No data** |
| **≤140 GPU-h 完成 80 步矩阵** | 0 AutoDL GPU-h；Colab 诊断中 | 需要 10 步真实步时 + Gate 5b-AutoDL | **Budget intact; not validated** |
| **工程栈可复现** | 无 `src/patches/configs`、无 raw metrics、无 git commit | 需要代码/证据落库 | **P0 provenance gap** |

> 结论：当前旗舰只完成了“工程 smoke + 训练曲线观察”；**离算法结论还差 C1–C4 四个门**。方向纠偏的价值，是避免把“量化冻结”误读成“RSC 稳定”，从而在错误的前提下烧掉 80 步预算。

---

## 5. GO / No-Go 更新

| 门禁 | 状态 | 说明 |
| :--- | :---: | :--- |
| Gate 5b-Colab 组件 smoke | 部分通过 | 4 项 smoke + 2-step 自定义 MCP 冒烟；**真 `verl v1 + Ray + TQ` 1-step 仍未被证据化** |
| Gate 5b-Colab Arm 诊断 | **未通过** | 当前 `a≈0–5`；Arm 2b continuation；Arm 1 r2 `pool_v2` 35 条（同 SHA 未验证）；不满足 15–25 步 + `a≈8–14` + 同池 |
| Gate 5b-AutoDL | 未开始 | 0 GPU-h |
| Gate 7 本地数据核验 | 未完成 | `data/frozen/*.csv` 仍为 `PENDING_DRIVE_PULL` |
| 10 步真实步时 | 未开始 | 无 AutoDL |
| 终测/统计协议 | 未开始 | 32K 全量 BFCL、AWM `Avg@4`、bootstrap 均未跑 |

**AutoDL 80 步：No-Go（0/4 完全满足）。**  
**Phase 0：继续，但旗舰下一步只能先做 C1；C2/C3 通过前不得开 `v2_tuned` 长跑。**

---

## 6. 下一步（按顺序）

1. **连 `colab-mcp-3`（只读）**：读 `Untitled3` 的 `metrics.jsonl`（21 行；截图显示 Steps 13–21）、`meta.json`、`screened_k4_pool_v2.json` SHA256；确认训练进程/PID；**不重启**。
2. **跑 C1 movement probe**（8–16 prompts，10 分钟内）：输出 `bf16`/`fp32` merge 的 KL、`max|ΔW|`、`|ΔW|>0.5 ULP` 占比。
3. **先做 F5 precision path；C2 的 lr gate 仅在 precision 修不了且 TASK v2.2 addendum 批准后**：`lr=8e-5` 先跑 3 步；不够再 `1.6e-4`；仍不够则查 optimizer/gradient，不是继续加 LR。
4. **修 C3 lag**：`lag_waves=3`（a≈9）或 `4`（a≈12）；或把当前 run 标 `quant_calib`，另开 a=8–14。
5. **修 C4 parity**：把 `screened_k4_pool_v2.json`（320 候选的最终筛后池）以 atomic write + SHA256 同步到 Drive；Arm 1 r2 不 fallback；两边都从 Base W0 起跑，记录 pool SHA256 与 prompt UID hash。
6. **C5 冻结证据**：把 raw `metrics.jsonl`、`meta.json`、`adapter_config.json`、probe 输出落 Drive + `docs/audit/`。
7. **再决定是否开 `v2_tuned` 15–18 步**；通过后才允许进入 AutoDL 前置讨论。

---

## 7. 解除纠偏的验收标准

- [ ] C1：`KL(bf16_merged || bf16_base) > 0`，且 `max|bf16(W0+Δ)-W0| ≥ 1e-4`（或变化元素占比 ≥5%，阈值可按首轮 probe 校准）。
- [ ] C2：`lr` gate 后 `k3_raw - kl_0 > 0` 连续 3 步，`tis_clip` 开始非零；`k3_adj` 不再被 `max(0, ...)` 截断为 0。
- [ ] C3：`staleness_age` 稳定落在 `8–14`；不是名义 `lag`，而是真实 `batch_policy_version` 差。
- [ ] C4：两臂同 Base W0、同 pool SHA256、同 `G/prompts/waves/seed/l_norm/lr`；逐步 prompt UID hash 一致；跑完同一 50-prompt 固定 eval。
- [ ] C5：raw `metrics.jsonl` + `meta.json` + `adapter_config.json` + probe 输出可在本地 `docs/audit/` 复核；`data/frozen` SHA256 已本地核验。
- [ ] 真 `verl v1 + Ray + TQ` 1-step 的命令/退出码/日志已落盘（Gate 5b-Colab 的硬缺口）。

---

## 8. 附：本次证据路径

- 旗舰 metrics：`Untitled3.ipynb` → `arm2b_rsc_gvpo_v2_cont/metrics.jsonl`（21 行；截图显示 Steps 13–21）
- Arm 1 r2：`scratchpad` → `ds_arm1_dapo_tuned_r2_l4`（`pool_v2` 35 条；35/160/320/2,000 血缘未定；SHA256 `37834fd5...` 前缀）
- 上一轮纠偏：Orca `msg_fa789e1b5360`
- 算法/任务契约：`docs/tasks/TASK-matrix.md`、`docs/tasks/TASK-gate5b.md`、`docs/reviews/REVIEW-algo-decision.md`
- 旧审计快照：`docs/audit/gate5b_colab.md`、`docs/impl_notes/COLAB_DS_ARM1_REPORT.md`

---

**裁决：方向纠偏成立。**  
**保留**：`l_norm=512`、`lora_alpha=32`、Base-W0 起步、stop-loss、`lr` 而非 `l_norm` 作为学习信号杠杆。  
**撤销/暂停**：直接 `v2_tuned lr=8e-5` 长跑、`a=6` 的“true off-policy”表述、未验证同 `pool_v2` SHA256 的“zero-confounder”head-to-head。  
**下一步唯一入口**：C1 movement probe；通过后再谈 C2/C3/C4。
