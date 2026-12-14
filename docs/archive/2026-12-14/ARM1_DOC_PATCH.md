> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/runs/arm1/ARM1_DOC_PATCH.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# ARM1_DOC_PATCH — old → new blocks for the controller

> Owner: Arm 1 experiment owner
> Date: 2026-12-14
> Scope: **only** Arm 1 / DS-2 statements. This file is a **proposal** for files outside the Arm-1 write lane; I did not edit `HANDOFF.md`, `README.md`, `INDEX.md`, `docs/audit/`, `docs/tasks/`, or `docs/reviews/` in this task.
> Applied-only file: `docs/impl_notes/COLAB_DS_ARM1_REPORT.md` (allowed).
> Rule: keep raw table numbers; replace only the claim/label/interpretation. If the old string no longer matches, re-grep by section heading before applying.

---

## A. APPLIED — `docs/impl_notes/COLAB_DS_ARM1_REPORT.md`

| # | Delete / old | Replace / new | Reason | Status |
|---|---|---|---|---|
| A1 | `> **Document Status**: **`IN_PROGRESS / HANDOFF_SNAPSHOT (Steps 1–9 Logged; Rollout Wave 4 Running)`**` | `> **Document Status**: **`HISTORICAL SNAPSHOT (baseline Steps 1–9 at 15:06) + POST-HOC §8 (19:xx)`** — 原始状态曾为 ...` | It is a 15:07 snapshot, not live. | APPLIED |
| A2 | `## 5. Head-to-Head Comparison: Arm 1 ... vs Arm 2b ...` | `## 5. Low-lag / unscreened / non-parity diagnostic: Arm 1 ... vs Arm 2b ...` | It is not a head-to-head (code/pool/start/lag differ). | APPLIED |
| A3 | `No significant tail leakage yet (`W` still close to `W0`, `max|W-W0|=7.6e-6` at Step 6); must check Steps 10–20` | ``max|W-W0|=7.6e-6` at Step 6 **低于典型 bf16 ULP，需 C1 判定**；不能据此说“尾部没泄漏”` | 7.6e-6 < half-ULP; freeze hypothesis, not proof. | APPLIED |
| A4 | `Both well below 0.10/0.25 stop-loss; true off-policy drift begins in Steps 10–20 (`policy_version >= 6`)` | `Both well below 0.10/0.25 stop-loss; **19:xx: “true off-policy begins in Steps 10–20” is invalid — lag resets 3–5; see note below**` | `lag_waves=2` resets at each wave; never 8–14. | APPLIED |
| A5 | `### 3.2 Patch B — Rich DAPO Telemetry ...` (no note) | Insert `> **19:xx correction:** this is the baseline `log_p_s_y` code; Stage 2 changed tuned/r2 to full-vocab `log_p_y` + single-ratio (10/10); baseline 9-step is not comparable.` | Cross-run code change. | APPLIED |
| A6 | `## 6. T0 Audit & Controlled Tuning Status (Planned Next)` (no note) | Insert `> **19:xx:** tuned reached 14/18; r2 started with pool=35; “Steps 10–20 true off-policy” is stale/invalidated.` | Tuned/r2 are missing from the old section. | APPLIED |
| A7 | `## 7. Persisted Google Drive Paths ... (Verified at Handoff)` (no note) | Insert `> **19:xx:** Orca step-138 reports baseline 20-step + `t0_audit_arm1.json` complete and Stage 2 harness backup; §7 “pending” is stale; pull/verify.` | Stage 1/2 evidence was not in the old report. | APPLIED |
| A8 | — | Add `## 8. Post-hoc status & faithfulness correction` with run registry, claim status, gaps, next steps. | Baseline/tuned/r2 must be recorded honestly. | APPLIED |
| A9 | `- Complete full 20-step (or matched-step) Head-to-Head comparison vs ...` | `- Complete full 20-step (or matched-step) **low-lag / non-parity diagnostic** vs ... (read-only; **not a head-to-head**).` | §1 plan was also stale. | APPLIED |

**Raw table numbers were not changed.** Only labels/notes were added.

---

## B. PROPOSED — `HANDOFF.md` §2.2 (read-only here)

### B1. Section header

- **Delete**:
  `### 2.2 独立并行实验 `DS-2`（`colab-mcp-2`）— **正在会话外独立运行，跑完后汇总**`
- **Replace with**:
  `### 2.2 独立并行实验 `DS-2`（`colab-mcp-2`）— **historical snapshot; current Arm 1 record in `docs/impl_notes/runs/arm1/ARM1_RUN_CARD.md`**`
- **Reason**: DS-2 is not “one running baseline”; it produced baseline/tuned/r2 and is partially reported.

### B2. “独立任务” line

- **Delete**:
  `- **独立任务**：跑工业界强基线 **`Arm 1` (`DAPO Clip-Higher [0.2, 0.28] + Token-TIS(2.0) + GVPO-TACA`)**（同底盘 `top_k=63, seed=2026` + Patch A + 1 轮数据驱动调参），预期产出 Drive `colab_validation/ds_arm1_dapo_tis_*/` 与本地 `docs/impl_notes/COLAB_DS_ARM1_REPORT.md`。`
- **Replace with**:
  `- **三条实际 run**：baseline `ds_arm1_dapo_tis_l4`（9/20 快照；Orca 报 20-step + T0 完成，raw 未核验）、tuned `ds_arm1_dapo_tuned_l4`（14/18；Stage 2 full-vocab `log_p_y`）、r2 `ds_arm1_dapo_tuned_r2_l4`（`pool=35`、`lr=8e-5`、warmup）。**不是“同底盘 1 轮调参”**；详见 `docs/impl_notes/runs/arm1/ARM1_RUN_CARD.md`。`
- **Reason**: old text collapses three different code/pool/lr regimes into one “same-chassis” run; false.

### B3. “当前操作” line

- **Delete**:
  `- **当前操作**：不干涉 `DS-2`，待其完成后核验并把 `Arm 2b` vs `Arm 1` 头对头结果统一汇总进 `docs/audit/colab_arm_probes.md`。`
- **Replace with**:
  `- **当前操作**：DS-2 已产生 baseline/tuned/r2 三条；**不得**做 `Arm 2b` vs `Arm 1` 头对头（non-parity）；先 C1 movement probe，再 C2/C3/C4。详见 `docs/impl_notes/runs/arm1/ARM1_EVIDENCE.md`。`
- **Reason**: head-to-head is invalid (code/pool/start/lag/Patch A).

---

## C. PROPOSED — `docs/audit/gate5b_colab.md` Arm 1 paragraphs (read-only here)

### C1. §1 DS-2 row

- **Delete** the row beginning:
  `| **独立并行 `DS-2`** | ... | 工业界基线 **`Arm 1` ...** 同底盘对照（`seed=2026`）+ Patch A + 1 轮数据驱动调参 | **正在独立运行中** ... |`
- **Replace with**:
  `| **独立并行 `DS-2`** | `colab-mcp-2` / `scratchpad` | **Arm 1 三条**：baseline 9/20 快照（Orca 报 20/T0 完成，raw 未核验）、tuned 14/18、r2 `pool=35`/`lr=8e-5`/warmup；**不是同底盘，不得头对头** | 见 `docs/impl_notes/runs/arm1/ARM1_RUN_CARD.md` |`
- **Reason**: old row says one same-chassis run with Patch A + one tuning round; false.

### C2. §5.1 “轨道 B” pointer

- **Delete**:
  `- **轨道 B（`DS-2`，`colab-mcp-2`，`Arm 1: DAPO+TIS`）**：正在独立运行中，待完成后只读核验 `docs/impl_notes/COLAB_DS_ARM1_REPORT.md` 与 Drive `colab_validation/ds_arm1_dapo_tis_*/`。`
- **Replace with**:
  `- **轨道 B（`DS-2`，`colab-mcp-2`，`Arm 1: DAPO+TIS`）**：已有 baseline/tuned/r2 三条；见 `docs/impl_notes/runs/arm1/ARM1_RUN_CARD.md`；baseline 9/20 是快照，tuned 14/18，r2 `pool=35`/`lr=8e-5`；**不得头对头**。`
- **Reason**: old says “one run pending”; three runs and pool/code differences.

> Note: the anti has already added §0 (19:05) and §6 (DS-2 Stage 1/2) to this file; C1/C2 are for the older historical rows, so a reader does not stop at the stale “same chassis” line.

---

## D. PROPOSED — `README.md` (read-only here)

### D1. Insert after the 19:05 binding bullet

- **Old** (current):
  `- **19:05 方向纠偏（binding）**：... 当前旗舰 ...；Arm 1 r2 实际 `pool len=35`，不是 320。**先做 C1 ...**`
- **New** (keep old, append):
  `- **Arm 1（DS-2）**：baseline `ds_arm1_dapo_tis_l4` 9/20 快照（Orca 报 20/T0 完成，raw 未核验）、tuned `ds_arm1_dapo_tuned_l4` 14/18、r2 `ds_arm1_dapo_tuned_r2_l4` `pool=35`/`lr=8e-5`；详见 `docs/impl_notes/runs/arm1/ARM1_RUN_CARD.md`；**不得做 Arm 1 vs Arm 2b 头对头**。`
- **Reason**: README only mentions r2 pool=35; baseline/tuned and the non-parity rule are missing.

---

## E. PROPOSED — `docs/impl_notes/INDEX.md` (read-only here)

### E1. Insert a row after the K=4 row

- **Old**:
  `| K=4 筛题（320/2,000） | 待写 | 待写 | 待写 | 待写 | 未开始；r2 实际 `pool=35` |`
- **New** (keep old, add row):
  `| K=4 筛题（320/2,000） | 待写 | 待写 | 待写 | 待写 | 未开始；r2 实际 `pool=35` |`
  `| Arm 1 run card | — | `docs/impl_notes/runs/arm1/ARM1_RUN_CARD.md` + `ARM1_EVIDENCE.md` | — | — | baseline 9/20 snapshot; tuned 14/18; r2 pool=35; all metrics UNVERIFIED raw |`
- **Reason**: the index has no Arm 1 run card/evidence pointer; r2 pool=35 alone is not the full DS-2 record.

---

## F. Apply order & caveats

1. First apply **B** (HANDOFF §2.2) because it is the most-read stale summary.
2. Then **C1/C2** in `gate5b_colab` (or rely on the anti’s §0/§6, but remove/annotate the old same-chassis row).
3. Then **D/E** pointers.
4. Do **not** change any raw number in `COLAB_DS_ARM1_REPORT.md` §4/§5; only labels/notes.
5. If `HANDOFF.md` has been updated by the anti since this patch, re-grep the exact line before applying; do not overwrite newer text.
6. After applying, update the local SHA256 of `COLAB_DS_ARM1_REPORT.md` in `ARM1_EVIDENCE.md` (currently `5A1C73CB...` at the time of writing; it changes after any edit).
7. No new training, no AutoDL, no Colab restart is implied by this patch.
