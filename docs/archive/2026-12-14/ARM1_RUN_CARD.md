> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/runs/arm1/ARM1_RUN_CARD.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# ARM1_RUN_CARD — DAPO+TIS (Arm 1) / DS-2

> Owner: Arm 1 experiment owner（接管会话）
> Date: 2026-12-14
> Scope: **only** `ds_arm1_*` runs on `colab-mcp-2` / `scratchpad`
> Status: **historical + provisional** — no raw `metrics.jsonl`/checkpoint SHA was pulled; all metrics below are **UNVERIFIED (report/Orca-log only)** unless explicitly marked VERIFIED.
> Rule: no path+SHA → `UNVERIFIED`; do not quote as headline; do not claim Arm 1 win/loss.
> **Final Drive-verified update:** see `ARM1_FINAL_STATUS.md`; baseline 20/20, tuned 18/18, r2 18/18; run success, scientific invalid.

---

## 0. Summary

| Run | Status | Completed | l_norm / lr | Pool | Code branch | Key signal |
|---|---|---|---|---|---|---|
| `ds_arm1_dapo_tis_l4` | baseline; 9/20 snapshot; Orca reports 20-step + T0 complete | **9/20 recorded**; 20 `REPORTED` | **2048 / 1e-5** | **UNVERIFIED** (not recorded) | baseline `log_p_s_y` (to verify) | `r_task` mean **-0.411**, `kept=12/72`, `grad_norm 0.021–0.065` |
| `ds_arm1_dapo_tuned_l4` | tuned; 14/18 last recorded; final 18/18 not recorded | **14/18** | **512 / 2e-5** (Orca Plan A; UNVERIFIED) | `screen_k4_pool.py` 176 candidates → final `UNVERIFIED` | Stage 2 full-vocab `log_p_y` (10/10) | Step 13 `r=+0.289`; Step 14 `r=+0.195` |
| `ds_arm1_dapo_tuned_r2_l4` | r2; warmup only | **wave 1/2, policy_version=0** | **512 / 8e-5** (steering; UNVERIFIED) | **`pool len=35`**, SHA prefix `37834fd5...` | Stage 2 full-vocab `log_p_y` | **no training metrics**; PID 94652 |

**Do not use any row as a head-to-head or headline.** The three runs differ in code (`log_p_s_y` vs full-vocab `log_p_y`), pool, l_norm/lr, and lag/staleness; see `ARM1_EVIDENCE.md` Q&A.

> **All numbers in this summary are UNVERIFIED (report/Orca-log only)** unless the row carries a raw SHA; the detailed cards below repeat the status per field.
> **The summary table above is pre-live (15:07 era); §0.1 supersedes it.** The detailed cards are also pre-live; use §0.1 for the 13:07 UTC status.

---

## 0.1 Live snapshot — 2026-12-14 13:07 UTC (colab-mcp-2, read-only)

- **baseline `ds_arm1_dapo_tis_l4`**: **20/20 lines complete**; `metrics.jsonl` SHA256 `2f58be3e748a043e8b5a439e4d6ac01d38b1ccb6beb83a044a980dc126fc3bba`; Step 20 `skipped_degenerate=true`, `kept=0/8`, `r_task=-0.5625`; `t0_audit_arm1.json` **not found in run dir** (only `state/lora_adapter`).
- **tuned `ds_arm1_dapo_tuned_l4`**: **18/18 lines complete**; `metrics.jsonl` SHA256 `7991dd195372081f88d22bf50075923d1cfd7fcdeb42901331e001ea887cf030`; Step 18 `max_w_delta=3.0398e-5`, `kl_0=0.029244`, `k3_adj=0.001593`, `pS=0.9999869`, `tis=3.55e-5`, `dapo_clip=0.00435`, `ratio_p95=1.022`, `r_task=+0.09375`, `kept=5/8`, `entropy=0.152`, `gn=0.0957`.
- **r2 `ds_arm1_dapo_tuned_r2_l4`**: **17/18 at 13:07 UTC; Step 18 in progress**; `metrics.jsonl` SHA256 `3fc91cf45746ba201235de74063410a385e2862ae015757dbb0d106f9a237997` (transient, file still growing). Step 17: `max_w_delta=1.242e-4`, `k3_raw=0.001223`, `k3_adj=0.000377`, `pS=0.999974`, `tis=5.39e-5`, `dapo_clip=0.00434`, `ratio_p95=1.0245`, `r_task=+0.078125`, `kept=5/8`, `entropy=0.136`, `gn=0.0616`. Step 16 `max_w_delta=1.237e-4`; Step 15 `skipped_degenerate=true` (`kept=0/8`).
- **pool**: `arm2b_rsc_gvpo_v2_cont/screened_k4_pool_v2.json`, `mixed_prompts=35`, full SHA256 `37834fd5e0bf56af1289a28232068bae1ce76d37d5bc57b89d57a1218b0b9b9a`; **r2 is using the shared pool; 35 is the final mixed-prompt count, not a 320 fallback**. Still non-parity because start/code/lr differ.
- **GPU/procs**: L4 23034 MiB, `15870 MiB / 23034 MiB`, 100%; `orchestrator_l4.py` PID 94652; `train_wave_worker.py` PID 138769 (wave 0005, global_step 15→18); `awm_env_server.py` PID 34897; `/dev/shm` no stray dirs.

**Decision**: let Step 18 finish; **do not extend beyond 18**. The r2 is a non-parity LR-active diagnostic, not a head-to-head.

---

## 1. `ds_arm1_dapo_tis_l4` — baseline

| Field | Value | Status |
|---|---|---|
| `run_id` | `ds_arm1_dapo_tis_l4` | VERIFIED (name) |
| carrier / MCP | `colab-mcp-2` | VERIFIED (report/Orca) |
| notebook | `scratchpad` (per reviews; report says independent notebook, exact title not recorded) | UNVERIFIED (title) |
| GPU | NVIDIA L4 `23034 MiB` (≈22.5 GB), CUDA 13.0, driver `580.82.07` | UNVERIFIED (report-only; no `nvidia-smi` SHA) |
| parent checkpoint | `Qwen/Qwen3-4B-Instruct-2507` Base W0 (assumed; not raw-verified) | UNVERIFIED |
| start point | Base W0; fresh LoRA `r=32, alpha=32`; fresh AdamW | UNVERIFIED |
| pool path / count / SHA256 | **not recorded in report** | UNVERIFIED |
| `G` / `prompts_per_step` | 8 / 8 | UNVERIFIED (report command) |
| `steps_per_wave` / `lag_waves` | 3 / 2 | UNVERIFIED (report command) |
| `max_turns` / `seed` | 6 / 2026 | UNVERIFIED (report command) |
| `l_norm` / `lr` | **2048 / 1e-5** | UNVERIFIED (report §3.2/§4) |
| completed steps | **9/20** table; Orca step-138 reports 20-step + `t0_audit_arm1.json` complete | 9=REPORTED; 20=REPORTED, raw UNVERIFIED |
| `r_task` | per-step `-0.719 .. +0.078`; mean `-0.411` | UNVERIFIED (report table) |
| `kept_grp` | `12/72` (`1.33/8`); per-step `1,0,2,3,1,1,1,1,2`; Step 2 `0/8` skipped | UNVERIFIED (report table) |
| `k3_raw` | **NO DATA** (only `k3_adj` + `rKL` in report) | NO DATA |
| `kl_0` | `0.0012066393828717992` | UNVERIFIED (report) |
| `k3_adj` | `0.0000–0.0004` | UNVERIFIED (report table) |
| `tis_clip` | `0.0000–0.0003` (peak `0.00026` in §5) | UNVERIFIED |
| `p(S)` | min `0.999925` (Step 8); range `0.99993–0.99999` | UNVERIFIED |
| `grad_norm` | `0.021–0.065` | UNVERIFIED |
| `entropy` | `0.035–0.189`; active-step mean `0.134` | UNVERIFIED |
| `dapo_clip_frac` | `0.0016–0.0057` | UNVERIFIED |
| `ratio_p95` | `1.000–1.035` | UNVERIFIED |
| evidence path | `docs/impl_notes/COLAB_DS_ARM1_REPORT.md` §4/§7/§8 (SHA `5A1C73CB9CDE61E56F5920FFC13A0C595B9F19321A35C8BD353600C21AEEEC25`); `REVIEW-strict-audit-2026-12-14.md` (SHA `29B999D1FB4D883FA127319B9AB613CC60326E803A9B70E82A839E50A90214AF`); Drive `/content/drive/MyDrive/AsyncMCP-RL/colab_validation/ds_arm1_dapo_tis_l4/{metrics.jsonl,meta.json,step_005_lora}`; `t0_audit_arm1.json` (reported) | local docs SHA verified; **raw SHA UNVERIFIED** |
| raw SHA256 | **not available** | UNVERIFIED |

**Notes**:
- Baseline code is the `log_p_s_y` branch (report §3.2); Stage 2 changed tuned/r2 to full-vocab `log_p_y`. The baseline 9-step is **not** a clean DAPO+TIS full-vocab baseline and not comparable to tuned/r2/Arm 2b.
- 9-step table is low-lag (`lag 3–5`), unscreened pool; `k3_adj≈0`, `tis_clip≈0`, `p(S)≈1` are also what a frozen policy would show.
- `t0_audit_arm1.json` and `step_010/015/020_lora` are **reported complete** by Orca step-138 but not raw-verified.

---

## 2. `ds_arm1_dapo_tuned_l4` — tuned

| Field | Value | Status |
|---|---|---|
| `run_id` | `ds_arm1_dapo_tuned_l4` | VERIFIED (name) |
| carrier / MCP | `colab-mcp-2` | VERIFIED (report/Orca) |
| notebook | `scratchpad` | UNVERIFIED (title) |
| GPU | L4 `23034 MiB` (≈22.5 GB) | UNVERIFIED (report/Orca) |
| parent checkpoint | Base W0 (Orca Plan A; not raw-verified) | UNVERIFIED |
| start point | Base W0; fresh LoRA `r=32, alpha=32`; fresh AdamW (Orca spec) | UNVERIFIED |
| pool path / count / SHA256 | `screen_k4_pool.py`: 176 train-only candidates (**140 normal + 36 boundary: 12 tool_missing / 12 param_missing / 12 state_deficient**) × K=4 = 704 traj; final pool **not recorded** | UNVERIFIED |
| `G` / `prompts_per_step` | 8 / 8 | UNVERIFIED (Orca spec) |
| `steps_per_wave` / `lag_waves` | 3 / 2 | UNVERIFIED |
| `max_turns` / `seed` | 6 / 2026 | UNVERIFIED |
| `l_norm` / `lr` | **512 / 2e-5** (Plan A; not raw-verified) | UNVERIFIED |
| completed steps | **14/18 at 15:06**; final 18/18 not recorded | 14=REPORTED; 18=NO DATA |
| `r_task` | Step 13 `+0.289`; Step 14 `+0.195`; other steps **NO DATA** | UNVERIFIED (Orca log) |
| `kept_grp` | **NO DATA** | NO DATA |
| `k3_raw` / `kl_0` / `k3_adj` | **NO DATA** | NO DATA |
| `tis_clip` / `p(S)` | **NO DATA** | NO DATA |
| `grad_norm` | **NO DATA**; `norm` field Step 13 `0.64`, Step 14 `0.59` (not necessarily `grad_norm`) | UNVERIFIED |
| `entropy` | **NO DATA** | NO DATA |
| `dapo_clip_frac` / `ratio_p95` | **NO DATA** | NO DATA |
| evidence path | Orca worker log step-138/step-183; `docs/impl_notes/COLAB_DS_ARM1_REPORT.md` §6/§8 (SHA `5A1C73CB9CDE61E56F5920FFC13A0C595B9F19321A35C8BD353600C21AEEEC25`); `REVIEW-strict-audit-2026-12-14.md` (SHA `29B999D1FB4D883FA127319B9AB613CC60326E803A9B70E82A839E50A90214AF`); Drive `.../ds_arm1_dapo_tuned_l4/`; harness `.../ds_arm1_dapo_tuned_l4/harness/` | local docs SHA verified; **raw SHA UNVERIFIED** |
| raw SHA256 | **not available** | UNVERIFIED |

**Notes**:
- Stage 2 P0 fixes: full-vocab `log_p_y` + single-ratio autograd **10/10**; `awm_env_server.py` HTTP parser **6/6**; patched harness backup to `.../ds_arm1_dapo_tuned_l4/harness/`.
- The report §6 still says “9–12 steps pending”; that is stale — 14/18 was recorded, final 18/18 not.
- 14/18 is **diagnostic only**: 18 steps, single seed, no eval; not headline/resume.

---

## 3. `ds_arm1_dapo_tuned_r2_l4` — r2

| Field | Value | Status |
|---|---|---|
| `run_id` | `ds_arm1_dapo_tuned_r2_l4` | VERIFIED (name) |
| carrier / MCP | `colab-mcp-2` | VERIFIED (review/Orca) |
| notebook | `scratchpad` | UNVERIFIED (title) |
| GPU | L4 `23034 MiB` (≈22.5 GB); PID `94652`; GPU `9.0/22.5 GB` | UNVERIFIED (review/Orca) |
| parent checkpoint | Base W0 (steering; not raw-verified) | UNVERIFIED |
| start point | Base W0; fresh LoRA `r=32, alpha=32`; fresh AdamW | UNVERIFIED |
| pool path / count / SHA256 | `pool len=35`; SHA256 prefix `37834fd5e0bf56af1289a28232068bae1ce76d...`; full SHA **not available**; instructed 320 pool **not present** | UNVERIFIED (partial SHA) |
| `G` / `prompts_per_step` | 8 / 8 | UNVERIFIED (steering) |
| `steps_per_wave` / `lag_waves` | 3 / 2 | UNVERIFIED |
| `max_turns` / `seed` | 6 / 2026 | UNVERIFIED |
| `l_norm` / `lr` | **512 / 8e-5** (warmup 3, cosine min 2e-5 per steering) | UNVERIFIED |
| completed steps | **warmup Deque wave 1/2; `policy_version=0`**; no training step | REPORTED |
| `r_task` / `kept_grp` | **NO DATA** | NO DATA |
| `k3_raw` / `kl_0` / `k3_adj` | **NO DATA** | NO DATA |
| `tis_clip` / `p(S)` | **NO DATA** | NO DATA |
| `grad_norm` / `entropy` | **NO DATA** | NO DATA |
| `dapo_clip_frac` / `ratio_p95` | **NO DATA** | NO DATA |
| evidence path | `docs/reviews/REVIEW-flagship-direction-2026-12-14.md` §1 (SHA `73ACB60C27B1624BDFF422595293A72D0A0556F5887971F7F1451985B753C1CD`); Orca steering; `docs/impl_notes/COLAB_DS_ARM1_REPORT.md` §8 (SHA `5A1C73CB9CDE61E56F5920FFC13A0C595B9F19321A35C8BD353600C21AEEEC25`); Drive `.../ds_arm1_dapo_tuned_r2_l4/` | local docs SHA verified; **raw SHA UNVERIFIED** |
| raw SHA256 | **not available** | UNVERIFIED |

**Notes**:
- r2 is **non-parity LR-active probe**, not zero-confounder head-to-head; `pool=35`, not 320.
- 320-candidate pool was instructed to sync from `arm2b_rsc_gvpo_v2_cont/screened_k4_pool_v2.json`; the DS-2 screen log shows `Existing pool files on Drive: []`, and r2 used 35. Exact fallback path is **UNVERIFIED**.
- Do not compare r2 to baseline/tuned/Arm 2b as a win/loss.

---

## 4. Cross-run caveats

1. **Code differs**: baseline `log_p_s_y`; tuned/r2 full-vocab `log_p_y` + single-ratio (10/10). Baseline 9-step is not a full-vocab DAPO+TIS baseline.
2. **Pool differs**: baseline pool not recorded; tuned uses 176-candidate screen; r2 uses 35. Not parity.
3. **LR/l_norm differs**: 2048/1e-5 (baseline), 512/2e-5 (tuned), 512/8e-5 (r2). Not an LR ablation.
4. **Lag**: all use `lag_waves=2, steps_per_wave=3` → 3–5 (start)/4–6 (end), not 8–14.
5. **Evidence**: no local raw `metrics.jsonl`/checkpoint SHA; all metrics `UNVERIFIED` unless pulled. Local doc hashes are in `ARM1_EVIDENCE.md`.

---

## 5. What would make this run card VERIFIED

Pull from `colab-mcp-2` / Drive (read-only, no restart) and record SHA256:

- `ds_arm1_dapo_tis_l4/{metrics.jsonl, meta.json, step_005/010/015/020_lora/adapter_config.json, t0_audit_arm1.json}`;
- `ds_arm1_dapo_tuned_l4/{metrics.jsonl, meta.json, step_*_lora/adapter_config.json, harness/*}`;
- `ds_arm1_dapo_tuned_r2_l4/{metrics.jsonl, meta.json, latest_lora/adapter_config.json, pool 快照}`;
- `screen_k4_pool.py` output + full pool SHA;
- `test_dapo_p0.py` 10/10 output; `awm_env_server.py` 6/6 parser output.
