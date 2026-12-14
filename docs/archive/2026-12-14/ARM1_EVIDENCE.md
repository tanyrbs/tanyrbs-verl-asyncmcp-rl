> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/runs/arm1/ARM1_EVIDENCE.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# ARM1_EVIDENCE — DAPO+TIS (Arm 1) evidence & Q&A

> Owner: Arm 1 experiment owner
> Date: 2026-12-14
> Rule: **no raw path + SHA256 → `UNVERIFIED`**; local-document SHA only proves the document, not the raw metric. Do not quote as headline. No Arm 1 win/loss.
> SHA256 values below are local at 2026-12-14 20:xx; if a doc changes, recompute.
> **Final Drive-verified update:** see `ARM1_FINAL_STATUS.md`; baseline 20/20, tuned 18/18, r2 18/18; run success, scientific invalid. Q&A (a)/(d)/(f) below are pre-final and superseded where noted.

---

## 0. Evidence tiers

| Tier | Meaning |
|---|---|
| **VERIFIED (RAW)** | Raw `metrics.jsonl`/checkpoint/pool + SHA256 pulled and checked. **Currently none for Arm 1.** |
| **REPORTED** | Orca worker log / report / review states it; no raw SHA. |
| **UNVERIFIED** | Number appears only in a markdown/Orca log; no raw path+SHA. |
| **NO DATA** | No value available. |

**Current status: all Arm 1 metrics are UNVERIFIED (report/Orca-log only).** The local doc hashes below do not upgrade them to raw-verified.

---

## 1. Local evidence files & SHA256

| File | SHA256 | Role |
|---|---|---|
| `docs/impl_notes/COLAB_DS_ARM1_REPORT.md` | `5A1C73CB9CDE61E56F5920FFC13A0C595B9F19321A35C8BD353600C21AEEEC25` | baseline 9-step table + post-hoc §8 |
| `docs/reviews/REVIEW-strict-audit-2026-12-14.md` | `29B999D1FB4D883FA127319B9AB613CC60326E803A9B70E82A839E50A90214AF` | F5/F6/F7/F10, parity, evidence standards |
| `docs/reviews/REVIEW-doc-consistency-2026-12-14.md` | `78FD3F8D2410F0A60507B1807A22E8FC4822BF71CFDDBDD756566FD550E38B8F` | P0-2/P1-8/P1-9/P2-29 |
| `docs/reviews/REVIEW-flagship-direction-2026-12-14.md` | `73ACB60C27B1624BDFF422595293A72D0A0556F5887971F7F1451985B753C1CD` | r2 pool=35; carrier/GPU; C1–C6 |
| `docs/audit/gate5b_colab.md` | `FD4675396535D25095DDF9B4277428E72913400E4A47E41713E604731DA84B2A` | baseline/T0 numbers; Gate 5b status |
| `docs/tasks/TASK-matrix.md` | `740D369361D3D9FC5583A56A7ED0FE7756290047C374B919E53F598CA3546C9C` | locked `lr=1e-5`; stop-loss; AutoDL gate |
| `docs/tasks/TASK-gate5b.md` | `6C111AE9A7322950A81FEC51FF19A687736D6BEF4CAFEA67EC8D25585C0E8979` | Stage A real `verl v1` 1-step |
| `HANDOFF.md` | `E019DE43CE71EA54B0F854C886644D85CA6AC6072676B66506E02CF5CEB1779C` | §0 current; §2.2 historical |
| `AGENTS.md` | `159FBA4064DF941FCFD11F22C88D1C24E054B51A5C7F035ADEF2BE71C9AB6D8D` | role/context rules |
| `OWNERS.md` | `4E033FF5F23EAF723DA79700C7D72D51B4BAB9FEB8059BD68CBDA81B23CCA7CB` | single-writer lanes |

**Raw paths without SHA256 (UNVERIFIED):**

- `ds_arm1_dapo_tis_l4`: `/content/drive/MyDrive/AsyncMCP-RL/colab_validation/ds_arm1_dapo_tis_l4/{metrics.jsonl, meta.json, step_005/010/015/020_lora, t0_audit_arm1.json}`.
- `ds_arm1_dapo_tuned_l4`: `/content/drive/MyDrive/AsyncMCP-RL/colab_validation/ds_arm1_dapo_tuned_l4/{metrics.jsonl, meta.json, step_*_lora, harness/*}`.
- `ds_arm1_dapo_tuned_r2_l4`: `/content/drive/MyDrive/AsyncMCP-RL/colab_validation/ds_arm1_dapo_tuned_r2_l4/{metrics.jsonl, meta.json, latest_lora, pool}`.
- r2 pool SHA prefix only: `37834fd5e0bf56af1289a28232068bae1ce76d...`; full SHA **not available**.

**Orca log sources (no file SHA):** sessions `a400ff41-c047-4dc3-b0ad-2a68553624d8` and `88fb668f-6108-495b-ab2f-ee4d5505e81b`; worker log step-138 (Stage 1/2 complete), step-183 (harness backup), steering `msg_7f7e562253ca`. These are chat/worker logs, not raw metrics.

---

## 2. Seven questions

### (a) 三个 run 的 l_norm / lr

| run | l_norm | lr | Evidence | Status |
|---|---:|---:|---|---|
| `ds_arm1_dapo_tis_l4` baseline | **2048** | **1e-5** | `COLAB_DS_ARM1_REPORT` §3.2 / §4 command | UNVERIFIED (report-only) |
| `ds_arm1_dapo_tuned_l4` tuned | **512** | **2e-5** | Orca Plan A spec; `gate5b_colab` §4.4方案 A | UNVERIFIED (Orca spec) |
| `ds_arm1_dapo_tuned_r2_l4` r2 | **512** | **8e-5** | steering; `REVIEW-flagship` §1 | UNVERIFIED (steering) |

- `TASK-matrix` §2.3 still locks `lr=1.0e-5`; tuned/r2 are **Phase 0 deviations**, not the final contract.
- **Do not say “Arm 1 同底盘”**: 2048/1e-5 vs 512/2e-5 vs 512/8e-5 are three different regimes.
- r2 warmup: `warmup_steps=3`, cosine `min_lr=2e-5` per steering; raw config not pulled.

### (b) r2 的 pool 为什么是 35？320 池是否同步失败/fallback？

- r2 `--pool_json` points to the shared `arm2b_rsc_gvpo_v2_cont/screened_k4_pool_v2.json`; the file exists, `mixed_prompts` len=**35**, full SHA256 `37834fd5e0bf56af1289a28232068bae1ce76d37d5bc57b89d57a1218b0b9b9a`.
- **320 is the candidate count; 35 is the final mixed-prompt count.** r2 is using the shared pool, not a local fallback (based on the launch command + the actual file).
- The earlier `screen_k4_pool.py` 176 candidates (140 normal + 36 boundary; K=4 = 704 trajectories) is a **separate tuned/screen pool**, not the r2 `--pool_json`.
- **Conclusion**: the old “320 not synced / fallback” reading is **corrected**: the shared file exists and r2 uses it, but its `mixed_prompts` is 35. It is still **non-parity** because Arm 2b v2_cont is a continuation and start/code/lr differ; 35 mixed prompts do not support a head-to-head. Do not write “320 final pool”.

### (c) 为什么 “Steps 10–20 才进入真 off-policy” 是错的？

`steps_per_wave=3, lag_waves=2`:

- Each wave is consumed with a behavior policy that is **one wave behind**; the steady lag at the start of a step is `(lag_waves-1)*steps_per_wave .. + (steps_per_wave-1)` = **3..5**; after the step's update it is **4..6**.
- Baseline table: Steps 1–6 `b_ver=0`, `lag 0..5`; Steps 7–9 `b_ver=3`, `lag 3..5`. The lag **resets at each wave**; it does not accumulate to 8–14.
- `policy_version >= 6` is the behavior version, **not** the lag. Step 10 can have `b_ver=6` and still `lag=3` vs current policy.
- Therefore “Steps 10–20 true off-policy” is invalid; the run never reaches the approved `a≈8–14`. If higher lag is needed: `lag_waves=3` (a≈9) or `4` (a≈12), per `REVIEW-flagship` C3.
- Status: derived from the report table; raw `metrics.jsonl` not pulled → **UNVERIFIED**.

### (d) `max|W-W0|=7.6e-6` at Step 6 意味着什么？

Typical Qwen3 weight `|w|≈0.02` → bf16 ULP `2^-13≈1.22e-4`, half-ULP `≈6.1e-5`.

| `|w|` | bf16 ULP | half ULP | 7.6e-6 relation |
|---:|---:|---:|---|
| 0.02 | 1.22e-4 | 6.1e-5 | **below half ULP** |
| 0.01 | 6.1e-5 | 3.05e-5 | **below half ULP** |
| 0.0025 | 1.53e-5 | 7.6e-6 | borderline |

- For typical weights, 7.6e-6 is **below the half-ULP needed to tip a bf16 rounding**; it is consistent with the deployed merged policy being frozen, **not** with “tail leakage is fine”.
- It does **not prove** freeze: `W0` definition (original Base vs parent checkpoint; fp32 pre-merge vs bf16 post-merge) is not recorded. C1 must define it.
- Local synthetic probe (weight-level, not C1): at `max|Δ|=2.4e-5`, bf16 changed only **4.9%** (sigma 0.02), **2.0%** (0.05), **1.0%** (0.1); 7.6e-6 is lower, so the freeze hypothesis is plausible.
- **Live 13:07 UTC**: tuned Step 18 `max_w_delta=3.04e-5`; r2 Step 17 `max_w_delta=1.242e-4` (Step 16 `1.237e-4`). So `lr=8e-5` crossed 1e-4 while `lr=2e-5` did not; this is a **C2 diagnostic**, not a head-to-head. `tis_clip` is still ~5e-5–1e-4 and lag 3–5.
- **Do not write** “W still close to W0 → no tail leakage”; write “below typical bf16 ULP → C1 needed”.
- Sources: `COLAB_DS_ARM1_REPORT` §5/§8; `REVIEW-strict-audit` F5; `REVIEW-doc-consistency` P0-2; `docs/audit/bf16_merge_ulp_2026-12-14.json` (local synthetic).

### (e) `bnd_pass` 为什么不能当学习信号？boundary 实际占比多少？

- `filter_groups` keeps only groups with `r_task` variance >0. Boundary 8/8 all-compliant (`+0.5` each) → variance 0 → dropped; 8/8 all-violating (`-1` each) → dropped; **only mixed groups train**.
- `bnd_pass` is a **rollout** metric; it does not measure gradient. High `bnd_pass` (e.g., 1.00) can coexist with `kept=0/8` (Arm 1 Step 2 is the direct example).
- Boundary actual share: `bnd_pass` values are multiples of `1/16` → **2 boundary prompts/step × G=8 = 16/64 = 25%**, not 16%.
- Denominator caution:
  - **Arm 1 baseline**: 12/72 overall kept = 16.7%; Track A = 54 groups, 12/54 = 22.2% kept → **77.8% Track A degenerate**; overall 83.3% degenerate.
  - **Arm 2b v1**: 16/72 overall = 22.2%; Track A 16/54 = 29.6% kept → **70.4% Track A degenerate**; overall 77.8% degenerate.
  - The single “77.8%” is ambiguous: it is Arm 1 Track A **and** Arm 2b overall. Always state track + denominator.
- Boundary should be screened for `0<pass<K` (K=4) like Track A, or Track B should have a separate `filter_groups` policy; otherwise 20–25% rollout budget produces little/no gradient.
- Sources: `REVIEW-strict-audit` F7; report §4/§5; arithmetic derived; raw **UNVERIFIED**.

### (f) `B_exec` 的 rho 点估计与 95% CI 下界

| Trigger | Count | fail_share | rho point | Fisher-z 95% CI | Lower bound vs 0.15 |
|---|---:|---:|---:|---|---|
| `hard_4xx_invalid_args` | 70/192 (36.5%) | 90% | **0.2252** | **≈ [0.086, 0.355]** | **below 0.15** |
| `dup_noop` | 15/192 (7.8%) | 100% | **0.1564** | **≈ [0.015, 0.292]** | **below 0.15** |

- `B_exec` threshold `rho≥0.15` is **point-estimate pass**, not confidence-lower-bound pass; `dup_noop` has only 15 events and is especially fragile.
- **Screen T0 (704 traj, `screen_k4_pool.log`)**: `dup_noop` count 54, rho **0.158**, fail_share 0.926; `boundary_mutated_db` 14, rho 0.1005; `halluc_tool` 7, rho 0.0707; `hard_4xx` not in the snippet. `dup_noop` CI lower is still ~0.086 (<0.15); `B_exec` remains provisional.
- Need ≥640 (at least) / target ≥2,000 trajectories + environment/question cluster bootstrap; mark `provisional` until then.
- Sources: `gate5b_colab` §3.1; report §6; CI is approximate Fisher-z; raw `t0_audit_arm1.json` not local → **UNVERIFIED**.

### (g) 现在必须撤回/降级的结论

| Claim | Status | Reason |
|---|---|---|
| “Arm 1 vs Arm 2b head-to-head” | **RETRACT** | Non-parity: baseline `log_p_s_y` vs full-vocab `log_p_y`; different pool/start/l_norm/lr; lag 3–5; Arm 2b v1 is custom orchestrator without Patch A |
| “Arm 2b 多 25% 有效轨迹” | **RETRACT as algorithm claim** | Raw count from different runs/pools/code; not an arm effect |
| “Steps 10–20 才进入 true off-policy” | **RETRACT** | Lag resets to 3–5 each wave; never 8–14 |
| “RSC+TIS 很稳定” (from baseline 9-step) | **RETRACT** | `k3_adj≈0`, `tis_clip≈0`, `p(S)≈1` also match a frozen bf16 policy / low lag |
| “77.8% 退化率” | **RETRACT/qualify** | Boundary 25%; Arm 1 Track A 77.8%, Arm 2b Track A 70.4%; overall differs; state track+denominator |
| “bnd_pass 是学习信号” | **RETRACT** | All-pass/all-fail boundary groups are dropped by `filter_groups`; no gradient |
| “B_exec 已过” | **DOWNGRADE to provisional** | rho point passes; 95% CI lower bound <0.15; n=192, dup=15 |
| “14/18 tuned 可以当 headline” | **RETRACT as headline** | 18-step, single seed, no eval; diagnostic only |
| “max|W-W0|=7.6e-6 说明尾部没泄漏” | **RETRACT** | Below typical bf16 half-ULP; freeze hypothesis, needs C1 |
| “r2 用了 320 池” | **RETRACT** | Actual `pool len=35`; 320 never evidenced |
| “baseline 9-step 是 full-vocab DAPO+TIS” | **RETRACT** | Baseline used `log_p_s_y`; Stage 2 changed tuned/r2 to full-vocab `log_p_y` |
| “Arm 1 胜/败” | **NO CLAIM** | No eval, non-parity, UNVERIFIED |
| “baseline 20 步/T0 已完成” | **PROVISIONAL** | Orca step-138 reports complete; raw files not pulled |
| “tuned 18/18 已完成” | **NO DATA** | Last recorded 14/18; final not recorded |

---

## 3. Derived arithmetic (for audit)

- `12/72 = 16.7%`; `12/54 = 22.2%`; `1 - 12/54 = 77.8%` (Arm 1 Track A).
- `16/72 = 22.2%`; `16/54 = 29.6%`; `1 - 16/54 = 70.4%` (Arm 2b v1 Track A).
- `2/8 × G=8 = 16/64 = 25%` boundary per step.
- `70/192 = 36.5%`; `15/192 = 7.8%`; `149/192 = 77.6%` total failure.
- `7.6e-6 < 6.1e-5` (half ULP at |w|≈0.02).

These are arithmetic from report tables, not raw-verified.

---

## 4. What is still missing (minimum evidence pack)

1. baseline `metrics.jsonl` + `meta.json` + `step_010/015/020_lora` + `t0_audit_arm1.json` (reported complete);
2. tuned `metrics.jsonl` + `meta.json` + `step_*_lora` + final 18/18;
3. r2 `metrics.jsonl` + `meta.json` + `pool` full SHA256 + `adapter_config.json`;
4. Stage 2 `test_dapo_p0.py` 10/10 output + `awm_env_server.py` 6/6 parser output;
5. `screen_k4_pool.py` output pool + full SHA256;
6. baseline vs tuned `rsc_tis_loss.py` diff (`log_p_s_y` vs `log_p_y`);
7. `nvidia-smi` + T4-fp16 switch state (P0-7).

**Until these are pulled: the run card is a faithful index of what is known/unknown, not a raw-verified experiment record.**
