> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/runs/arm2b/SUPERSEDED.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# Arm 2b Superseded Descriptions

> Owner: Arm 2b owner
> Date: 2026-12-14
> Purpose: 保存被替换的旧描述原文，供审计追溯。
> **不删任何 raw data / 日志 / checkpoint / metrics**；本文件只归档文字。
> 当前 binding：`REVIEW-strict-audit-2026-12-14.md`（19:15）> `REVIEW-doc-consistency-2026-12-14.md`（19:20）> `REVIEW-flagship-direction-2026-12-14.md`（19:05 方向记录）。

---

## 19:55 真实数据 addendum（对下面旧条的修订）

- **S4 已解决**：`screened_k4_pool_v2.json` 的 `mixed_prompts` 长度 35，SHA `37834fd5...`；Arm 1 r2 同 SHA。35 是最终筛后池，不是 fallback。
- **v2 存在**：`arm2b_rsc_gvpo_l4_v2` 14 行、global_step 12；`prior_metrics_1_14` 与它同 SHA。
- **v2_cont 是 27 行**，不是 21 行；21 是中间快照；27 = 父 14 + continuation 13。
- **S7 修订**：`k3_adj` 在 10 个 step >0，峰值 0.027239（Step 25）；不是全程冻结，bf16 merge 只可能是部分 step 的原因。
- **S11 修订**：v2_cont `meta.global_step=27`、`orch_state.policy_version=27`；按已完成快照处理，不写“仍在跑”。
- **T0 新数据**：1,121 条中 `hard_4xx` rho 0.1043、`dup_noop` 0.0661，均 <0.15；192 条的 B_exec “过线”被推翻。

---

## S1 — “RSC+TIS 在 lag=3..5 下极其稳定”

**来源**：`HANDOFF.md` §2.1（14:40 历史快照）。

**原文**：

> 9 步实证：`RSC+TIS` 在 `lag=3..5` 下极其稳定（`aligned=1.000, p(S)≥0.99995, tis_clip≤0.0002, k3_adj≤0.0077`）。

**为什么撤**：

- `k3_adj` 是 WTC 恒等式 + `max(0, ·)` 截断；`tis_clip=0` 是机制未触发；`p(S)≈1` 是低熵工具词的常态。
- `lag=3..5` 是低滞后；合同要求 `a≈8–14`。
- strict audit F2/F9。

**替代**：v1 9 步是低 lag / 近 on-policy 的工程观察，不是异步稳定性证据。

---

## S2 — “Gate 5b-Colab 4 项核心冒烟全绿”（被读成 Gate 5b 已过）

**来源**：`HANDOFF.md` §2.1 / `gate5b_colab.md` §2。

**原文**：

> `Gate 5b-Colab` 4 项核心冒烟全绿（`GVPO-TACA` 单测、`RSC+TIS` 零漂移 `8.09e-9` & `fp32 logsumexp`、`vllm==0.35.0` `top_k=63, logprobs=64` 零重复槽 & `support_complete=1.000`、1-step 真更新与 `verl#6380` 合并导出）。

**为什么撤**：

- 这 4 项是**组件级** smoke；真 `verl v1 + Ray + TransferQueue` 2×2 1-step、`agent_loop_tq.py:231`、受控 5xx `failure_keys` 未跑。
- strict audit F9；`DS_gate_review` / `CORRECTION` 也指出同一缺口。

**替代**：组件 smoke 通过；真集成 1-step 未跑；Gate 5b-Colab 仍未通过。

---

## S3 — “未筛题退化率 77.8%”

**来源**：`gate5b_colab.md` §4.3 / `HANDOFF.md` §2.1。

**原文**：

> **未筛题退化率高达 `77.8%`**：`kept_grp` 均值仅 `1.78/8`。

**为什么撤**：

- boundary 设计 16%、实测每步 2/8=25%；boundary all-pass/all-fail 被 `filter_groups` 丢弃，结构性 0 方差被算进“退化”。
- 剔除 boundary 后 Track A 约 **70.4%**（strict audit F7）。
- 77.8% 会高估 Track A 难度，并误导 K=4 筛题设计。

**替代**：Track A 约 70.4%；boundary 25% 单独统计；77.8% 只作为“含 boundary 的混合口径”，不再作为 Track A 结论。

---

## S4 — “35 很可能是 320 候选的最终筛后池”

**来源**：`HANDOFF.md` §2.2（19:05 核对）。

**原文**：

> 35 很可能是 320 候选的最终筛后池，不能仅凭 35≠320 判定 fallback。

**为什么撤**：

- 35/160/176/320/2,000 四套数字没有 pool registry；`gate5b_colab.md` §4.3 写 160，`msg_7f7e...` 写 320，`TAKEOVER_STATUS` 记录 176 候选 × K=4 = 704，`TASK-matrix` 写 2,000。
- 35 可能是最终筛后池，也可能是 fallback；**不能定论**。
- strict audit F4 + doc-consistency P1-10。

**替代**：Arm 2b 的 pool path/count/SHA 为 `UNVERIFIED`；Arm 1 r2 的 35 条不是 Arm 2b 的 pool 证据；先建 registry。

---

## S5 — “前置门禁 7/7 通过”

**来源**：`README.md` 当前状态。

**原文**：

> **前置门禁 7/7 通过**（含全量 1,000 环境洗库实测...）。

**为什么撤**：

- Gate 1–4 / 5a / 6 / 7 通过，但 **Gate 5b 未通过**（组件 smoke ≠ 真集成 1-step）。
- strict audit F9/P2-21；`DS_review_results` 的“7/7”是旧口径。

**替代**：Gate 1–4 / 5a / 6 / 7 通过；Gate 5b 组件 smoke 通过、真 1-step 未跑；AutoDL No-Go。

---

## S6 — “T4 15360 MiB”

**来源**：Orca `msg_a7ebf5d0cc01`。

**原文**：

> Connected to colab-mcp-3 (Tesla T4 15360 MiB, 50 GiB RAM, 25G /dev/shm).

**为什么撤**：

- 当前 `Untitled3` / `scratchpad` 截图都是 **L4 22.5 GB (23034 MiB)**。
- 该 T4 消息可能来自旧实例/旧尝试；T4-fp16 补丁状态没有记录。
- strict audit F5/P0-7。

**替代**：当前实例 L4 23034 MiB；T4 消息与当前实例不一致；T4 补丁是否应用/回退为 `UNVERIFIED`。

---

## S7 — “bf16 merge ULP 冻结是真的”

**来源**：`docs/impl_notes/CORRECTION-2026-12-14.md` §0.5。

**原文**：

> bf16 merge ULP 冻结是真的：`max|W-W0|≈2.4e-5`、`k3_adj=0.0000`（Arm 2b v2 Step 18），低于 bf16 有效 ULP。

**为什么撤**：

- `max|W-W0|` 只是 steering 数字，未定义是 pre-merge / post-merge / bf16；没有 `frac changed`、`p99`、阳性对照。
- `merge_and_unload()` 的 `max|delta|=3.815e-6` 低于半 ULP，不能证明部署权重变了。
- strict audit F5：冻结仍是**主假设**，不是已证实。

**替代**：bf16 merge 冻结是主假设；先做 F5 probe（bf16/fp32 merge、10×/100× 阳性对照、`frac changed`/`p99`/`mean`）。

---

## S8 — “C2 直接上 lr=8e-5 / 1.6e-4”

**来源**：`REVIEW-flagship-direction-2026-12-14.md` §C2（19:05 方向记录）。

**原文**：

> 先跑 **3 步** `lr=8.0e-5` ... 若 `max|bf16 ΔW| < 1e-4` 或变化元素占比 `<5%`，把 `lr` 提到 `1.6e-4`。

**为什么撤**：

- `TASK-matrix` 合同 `lr=1.0e-5`；`8e-5/1.6e-4` 没有 TASK addendum，也没有全臂同步。
- AdamW 下先加 lr 会与 merge 精度混淆；strict audit F6。
- 应先修 precision 路径，再谈 lr。

**替代**：先做 F5 precision probe；lr 变更必须 TASK v2.2 addendum + 全臂 parity；precision 可修时保持合同 lr。

---

## S9 — “Steps 10–20 才进入真 off-policy”

**来源**：`docs/impl_notes/COLAB_DS_ARM1_REPORT.md` §6（Arm 1 报告；只读）。

**原文**：

> true off-policy drift begins in Steps 10–20 (`policy_version >= 6`).

**为什么撤**：

- 配置 `steps_per_wave=3, lag_waves=2`，每波 reset 回 lag 0–2/3–5，不会自然涨到 8–14。
- strict audit F4；`CORRECTION` C2 也指出这一点。
- 该报告是 Arm 1 的 9 步快照，不代表 Arm 2b v2_cont。

**替代**：v1/Arm 1 9 步的 lag 是 3–5（训练后 4–6）；要做 8–14 必须显式 `lag_waves=3/4`，不能等“Step 10 以后自然进入”。

---

## S10 — “Arm 1 vs Arm 2b 9 步 head-to-head”

**来源**：`COLAB_DS_ARM1_REPORT.md` §5 / 旧汇总。

**原文**：

> Head-to-Head Comparison: Arm 1 (`DAPO+TIS`) vs Arm 2b (`RSC+TIS`, Read-Only) — Matched Steps 1–9.

**为什么撤**：

- Arm 1 baseline `l_norm=2048, lr=1e-5, 未筛题`；Arm 2b v2 `l_norm=512, lr=2e-5, K=4 筛题`；起点/pool/lr/lag 不同。
- 8 prompts × 1 seed × 9 步，统计功效不足；`r_task` 差 0.029，paired `t≈1.56, p≈0.16`。
- strict audit F3/F4。

**替代**：non-parity diagnostic；不能排序 arms，不能写“Arm 2b 胜”。

---

## S11 — “当前 `v2_cont` 仍在跑”

**来源**：19:05 文档/README 的表述。

**原文**：

> 当前旗舰 `arm2b_rsc_gvpo_v2_cont` ... 训练/rollout 进程仍活。

**为什么撤**：

- 19:15 两路 Colab 连接均返回 false；只有 10:38:53 UTC 的截图快照。
- strict audit F11：应视为 terminated/unverified，以 Drive 为准。

**替代**：最后截图快照；live status `UNVERIFIED`；先拉 Drive 证据。

---

## S12 — “v2_tuned lr=8e-5 是修复方向”

**来源**：Orca `msg_fa789e1b5360`。

**原文**：

> Single active-regime LR lever: `lr=8.0e-5` ... to push post-merge `max|W-W0|` decisively above bf16 ULP.

**为什么撤**：

- 先修 precision；lr 不是第一杠杆（strict audit F6）。
- `8e-5` 是 `2e-5` 的 4×，线性外推 `max|ΔW|` 约 `6.4e-5–9.6e-5`，仍在 1e-4 附近，不能称“decisively above”。
- 没有 TASK addendum / 全臂 parity。

**替代**：F5 precision probe → 5-step movement gate → 才决定 lr；若改 lr，写 TASK v2.2 addendum 并全臂同步。

---

## 保留声明

以上只是**文字口径**的 supersede。以下 raw 资产**未删除、未覆盖**：

- `arm2b_rsc_gvpo_l4_long/{metrics.jsonl,meta.json,step_005_lora/,t0_audit_wave0.json}`
- `arm2b_rsc_gvpo_v2_cont/{metrics.jsonl,meta.json,latest_lora/,optimizer.pt,adapter_config.json}`
- `screened_k4_pool_v2.json`（若存在）
- 所有 Orca 消息、截图、日志

需要时从 Drive/Colab 拉取并记 SHA256。
