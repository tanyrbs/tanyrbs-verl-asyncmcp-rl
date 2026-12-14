> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/tasks/TASK-doc-sync-2026-12-14.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# TASK-doc-sync-2026-12-14 — DS 文档对齐 + 现有 movement probe 复核

> Owner / Approver: **anti**  
> Builder: **DS**  
> Status: **partially_satisfied / narrowed**（`scripts/bf16_merge_ulp_probe.py`、`scripts/merge_movement_probe.py`、`tests/ds_audit/test_bf16_merge_ulp.py` 已由 operator 于 19:13–19:17 创建；本任务改为**复核 + 补文档**，不重写）  
> Priority: **P0**（阻塞 C1；不涉及 GPU 训练）  
> Budget: **0 GPU-h**（本机 CPU 即可；不得连 Colab、不得租 AutoDL）  
> Review loops: **1**  
> Binding inputs: `docs/reviews/REVIEW-strict-audit-2026-12-14.md`、`docs/reviews/REVIEW-flagship-direction-2026-12-14.md`、`docs/reviews/REVIEW-doc-consistency-2026-12-14.md`

---

## 1. 目标

做两件事，**不做训练**：

1. **把 DS lane 的文档改成与 binding 方向一致**（只加状态横幅/改错误结论，不改历史原始数据）；
2. **复核 operator 已创建的 C1 probe**（`bf16_merge_ulp_probe.py`、`merge_movement_probe.py`、`test_bf16_merge_ulp.py`），补齐 `REVIEW-strict-audit` F5 要求的阳性对照/模型级运行说明；**不要重写或覆盖已有文件**。

---

## 2. 允许修改的文件（DS lane only）

| 文件 | 动作 |
|---|---|
| `docs/impl_notes/COLAB_DS_ARM1_REPORT.md` | 复核 operator 顶部 banner；修正正文三处错误结论；保留原始表格与数字 |
| `docs/impl_notes/INDEX.md` | 复核现有状态；补 C1 probe / strict audit 链接 |
| `docs/impl_notes/PLAN-gate5b.md` | 从“草稿/等契约”改为 v2.2；加入 C1/阳性对照/5-step gate 与 Gate 5b 真实缺口 |
| `scripts/bf16_merge_ulp_probe.py` | **已存在（operator 19:13）**；只做 additive 复核，不重写 |
| `scripts/merge_movement_probe.py` | **已存在（operator 19:25）**；只做 additive 复核，不重写 |
| `tests/ds_audit/test_bf16_merge_ulp.py` | **已存在（operator 19:16）**；复核 6/6 测试，不重写 |
| `docs/impl_notes/CHANGESET-doc-sync.md` | 新建；完整改动清单 + 测试证据 + 风险 |

**禁止修改**：`docs/tasks/`、`docs/audit/`、`docs/reviews/`、`HANDOFF.md`、`README.md`、`AGENTS.md`、`OWNERS.md`、`data/frozen/`、任何 Colab/Drive 文件。

---

## 3. 文档对齐要求（DS lane）

### 3.1 `COLAB_DS_ARM1_REPORT.md`

**复核** operator 已加在顶部的 19:05 Takeover note；保留它，不要覆盖。若需要，补一句：

```md
> **Status: HISTORICAL SNAPSHOT (Steps 1–9, 2026-12-14 15:06 CST).**
> 本报告不代表后续 `ds_arm1_dapo_tuned_l4` / `ds_arm1_dapo_tuned_r2_l4` 的现状；
> 当前权威方向见 `docs/reviews/REVIEW-strict-audit-2026-12-14.md`，
> 文档一致性审计见 `docs/reviews/REVIEW-doc-consistency-2026-12-14.md`。
```

并修正以下三处：

1. **删除/改写** “true off-policy drift begins in Steps 10–20 (`policy_version >= 6`)”。  
   正确说法：`steps_per_wave=3, lag_waves=2` 每波 reset，稳态 lag 为 3–5（训练后 4–6）；要 8–14 必须改 `lag_waves=3/4`。
2. **改写** `max|W-W0|=7.6e-6 at Step 6` 的解释。  
   不能写“W still close to W0, no significant tail leakage”；应写：
   > 该值低于典型 bf16 ULP；若这是 post-merge bf16 delta，则部署策略可能被舍回 W0，`p(S)` 高不能作为“无泄漏/稳定”的证据；需 C1 movement probe 判定。
3. **改写** §5 “Head-to-Head” 的定性。  
   标为 **low-lag / unscreened / non-parity diagnostic**，不是算法胜负；补充：两臂 prompt UID hash 未记录，且 Arm 2b 的 `max|W-W0|=7.6e-6` 提示近冻结，不能把 `kept_groups` 差异归因给 DAPO vs RSC。

**不要改**原始表格里的数字；如有计算错误，在表下加 “recompute note”，不要覆盖历史。

### 3.2 `INDEX.md`

**复核**现有 19:20 版本；若仍缺 C1 probe / strict audit 链接，补成：

| Task | 状态 |
|---|---|
| Gate 5b | **Phase 0 / direction corrected**；component smoke 5 项；真 `verl v1+Ray/TQ` 1-step 未证据化；Arm 诊断未过 |
| 10 步 step-time | 未开始（AutoDL 未租） |
| SFT 数据 | 未开始（Arm 0 待制备） |
| K=4 筛题 | 未开始（pool 血缘待登记） |
| 80 步矩阵 | **No-Go（0/4 GO 门）** |

### 3.3 `PLAN-gate5b.md`

- 标题从“草稿，待 TASK-gate5b 对齐”改为 **v2.2（aligned with REVIEW-strict-audit）**；
- 加一节 “C1 movement probe（含阳性对照）”：
  - 输入：Base 权重、adapter/merged checkpoint、8–16 固定 prompts；
  - 比较：`bf16(W0)`、`fp32(W0+Δ)`、`bf16(fp32(W0+Δ))`；
  - 输出：`KL`、`max/p99/mean |ΔW|`、`frac changed`、`frac >0.5 ULP`、`mean |logp diff|`；
  - 判定：`bf16_frozen / optimizer_stuck / policy_moving`。
- 明确 Gate 5b-Colab 的真实缺口：真 Ray+TQ 1-step、`failure_keys` 路由、Arm 0/2,000 池、Arm 15–25 步 `a≈8–14`。

---

## 4. 现有 C1 probe 复核规格

> 下列文件已由 operator 在 19:13–19:25 创建；DS 只做 **复核 + additive 补齐**，不要重写。

### 4.1 输入

```bash
# 1) synthetic weight-level（已存在；CPU，无模型权重）
python scripts/bf16_merge_ulp_probe.py \
  --out docs/audit/bf16_merge_ulp_2026-12-14.json

# 2) model-level（已存在；需要 Base 权重 + adapter；只在用户授权的只读窗口跑）
python scripts/merge_movement_probe.py \
  --base-model /path/to/Qwen3-4B-Instruct-2507 \
  --adapter-dir /path/to/latest_lora \
  --prompts configs/c1_prompts.jsonl \
  --out docs/audit/c1_movement_probe_2026-12-14.json \
  --w0-label base_or_parent
```

### 4.2 计算路径（复核现有脚本是否覆盖）

1. `W_base_bf16`：原始 Base（bf16）；
2. `W_merged_bf16 = bf16(W_base) + bf16(Δ)`：朴素 bf16 合并；
3. `W_merged_fp32 = bf16(fp32(W_base) + fp32(Δ))`：理想 fp32 累加后导出 bf16；
4. `fp32(W_base) + fp32(Δ)`：fp32 参考（不导出 bf16）；
5. `bf16(fp32 merge)` 的 forward：用于判断“修 merge 路径”是否能让部署策略移动。

若 `merge_movement_probe.py` 已覆盖，不要改；若缺第 4/5 条，additive 补。

### 4.3 指标（复核 JSON 是否包含）

- `KL(merged || base)`（bf16 merge / fp32 merge 各一份）；
- `max/p99/mean |ΔW|`；
- `frac_changed`、`lost_frac`、`frac_gt_half_ulp`、`frac_gt_ulp`；
- `mean |logp_fp32 - logp_bf16|`；
- **阳性对照**：`--delta-scale 10` / `100`，确认 probe 能检测到 >1 ULP 的变化；
- `w0_label`：明确 `W0` 是原始 Base 还是父 checkpoint。

### 4.4 判定

现有脚本输出 weight/logp 原始量；**verdict 由 anti 在审计时判定**，不要求 DS 在脚本里硬编码结论。若 DS 加 `verdict` 字段，必须 additive，且不得覆盖原始 metrics。

判定规则（写入 CHANGESET）：
- `kl_fp32 > 0` 且 `kl_bf16 ≈ 0` / `frac_changed_bf16` 很低 → `bf16_frozen`；
- `kl_fp32 ≈ 0` 且 `max_delta_fp32` 很小 → `optimizer_stuck`；
- 两者都显著 > 0 → `policy_moving`；
- 无法判定 → `inconclusive`，并列出缺失输入。

---

## 5. 单测要求

现有 `tests/ds_audit/test_bf16_merge_ulp.py` 已由 operator 创建并跑出 **6/6 pass**（19:16）。DS **复核**，不要重写；它已覆盖：

1. 小 delta 大部分被 bf16 舍掉；
2. 大 delta 可见；
3. fp32 merge 在 2.4e-5 下仍不足；
4. 10×/100× 阳性对照；
5. `max` 不能代替 `frac_changed`；
6. 所有指标 finite。

若补测，优先补 `merge_movement_probe.py` 的 CLI/JSON schema/阳性对照测试；不要改 weight-level 的既有断言。

测试必须可在无 GPU 的 CPU 上跑：

```bash
python -m pytest tests/ds_audit/test_bf16_merge_ulp.py -q
```

---

## 6. 验收标准

- [ ] `COLAB_DS_ARM1_REPORT.md` 顶部有历史快照横幅（operator 已加，复核保留）；三处错误结论已改写；原始数字未改；
- [ ] `INDEX.md` 状态与 `REVIEW-strict-audit` + `REVIEW-doc-consistency` 一致；
- [ ] `PLAN-gate5b.md` 为 v2.2，含 C1/阳性对照/5-step gate 与 Gate 5b 真实缺口；
- [ ] `scripts/bf16_merge_ulp_probe.py` 与 `scripts/merge_movement_probe.py` 可 `--help`；未被重写；
- [ ] `tests/ds_audit/test_bf16_merge_ulp.py` 6/6 全绿；未被重写；
- [ ] `CHANGESET-doc-sync.md` 含：文件表、关键 diff ≤200 行、运行命令、输出摘要、风险与回滚；
- [ ] 未修改 `docs/tasks/`、`docs/audit/`、`docs/reviews/`、`HANDOFF/README/AGENTS/OWNERS`、`data/frozen/`；
- [ ] 未连接 Colab、未跑训练、未租 AutoDL。

---

## 7. 明确不做

- 不跑 `v2_tuned` / 15–18 步 / 80 步；
- 不连 `colab-mcp-2` / `colab-mcp-3`；
- 不改 loss/optimizer/训练代码（本任务只做 probe 与文档）；
- 不把 `COLAB_DS_ARM1_REPORT` 的历史数字重算后覆盖（只加 note）；
- 不写 `docs/reviews/` 裁决。

---

## 8. 交付给 anti 的最小审查包

1. `docs/impl_notes/CHANGESET-doc-sync.md`；
2. `git diff --stat`；
3. `scripts/bf16_merge_ulp_probe.py` 与测试的 1–2 个关键 hunk；
4. 测试命令 + 输出；
5. 若有真实权重的最小 probe 输出 JSON（可先合成/单层）。
