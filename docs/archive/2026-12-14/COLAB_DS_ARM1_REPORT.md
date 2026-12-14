> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/COLAB_DS_ARM1_REPORT.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# Phase 0 Colab Diagnostic Report — Arm 1 (`DAPO+TIS`) on `colab-mcp-2`

> **Document Status**: **`HISTORICAL SNAPSHOT (baseline Steps 1–9 at 15:06) + POST-HOC §8 (19:xx)`** — 原始状态曾为 `IN_PROGRESS / HANDOFF_SNAPSHOT (Steps 1–9 Logged; Rollout Wave 4 Running)`  
> **Updated**: `2026-12-14 15:06 CST (07:06 UTC)`  
> **Author / Owner**: `DS-2` (Parallel Colab Execution Worker via `colab-mcp-2`)  
> **Scope Notice**: All numbers in this document are **Phase 0 Colab Diagnostic** (`8 prompts × G=8`) and must **NOT** be mixed into AutoDL 4×4090 80-step final comparison tables.
>
> **2026-12-14 19:05 Takeover note（stale）**：本报告是 15:07 的 baseline 9/20 快照，已落后于现场。binding review `docs/reviews/REVIEW-flagship-direction-2026-12-14.md` 确认：Arm 1 r2 实为 `ds_arm1_dapo_tuned_r2_l4`，**`pool len=35`**（SHA256 `37834fd5...`），warmup Deque wave 1/2、`policy_version=0`；旗舰是 `arm2b_rsc_gvpo_v2_cont`（`colab-mcp-3`，Steps 13–21）。**不要再把本报告的 9 步表当 head-to-head**；下一步按 C1 movement probe → C2 3-step gate 执行。详见 `docs/impl_notes/CORRECTION-2026-12-14.md`。
>
> **19:xx faithfulness note**：在 raw `metrics.jsonl` / checkpoint 与 SHA256 到位前，本报告所有数字按 **UNVERIFIED（report-only）** 处理；Stage 1/2 的 “reported complete” 不等于 raw-verified。Arm 1 的完整 run card 见 `docs/impl_notes/runs/arm1/ARM1_RUN_CARD.md`。
>
> **Final verified（Drive, 2026-12-14 21:xx）**：baseline **20/20**、tuned **18/18**、r2 **18/18**；r2 `post_merge_max_w_delta=1.2207e-4`（1 个 bf16 ULP，Step6 起饱和）；tuned `kl_0=0.029244` 提示非 Base-W0。**运行成功，但原定 DAPO+TIS 头对头/强基线科学目标失败/无效**。详见 `docs/impl_notes/runs/arm1/ARM1_FINAL_STATUS.md`。

---

## 1. Executive Summary & Current Handoff Status

1. **Isolation & Assets Verified**: Connected exclusively to `colab-mcp-2` on an **NVIDIA L4 (`23034 MiB`, CUDA 13.0, Driver `580.82.07`, 12 CPUs, `/` 236G, `/dev/shm` 26G)**. Mounted Google Drive, staged `/content/work/`, built isolated Python 3.12 venvs (`/content/venvs/openenv` and `/content/venvs/verl`), started `awm_env_server.py` on `127.0.0.1:18900`, and verified exact SHA256 hashes of frozen CSVs.
2. **Local Patches Verified (`L4-bf16`, Patch C T4-fp16 skipped)**:
   - **Patch A (`train_wave_worker.py` assistant-only `lm_head` slicing)**: 1-sequence verification (`P=4000, R=1500, n_asst=600`) achieved **`max_logit_diff = 0.000000e+00`**, **`max_loss_diff = 0.000000e+00`**, **`max_grad_diff = 1.474662e-05`**, reducing peak VRAM from `13.595 GiB` alloc / `15.387 GiB` reserved to `10.844 GiB` alloc / `11.588 GiB` reserved. In live training (Steps 1–9), peak VRAM dropped to **`10.682–11.768 GiB`** vs **`14.415–15.421 GiB`** on Arm 2b (`~3.65 GiB` peak reduction).
   - **Patch B (`rsc_tis_loss.py` DAPO diagnostics)**: Added `dapo_clip_frac`, `dapo_clip_high_frac`, `dapo_clip_low_frac`, and `ratio_p95`; verified exact match (`0.500 / 0.375 / 0.375 / tis=0.125`) on a synthetic non-unit ratio test.
3. **Baseline Arm 1 (`ds_arm1_dapo_tis_l4`) Live Progress**:
   - Launched in background (`PID 3949`, `--target_steps 20 --prompts_per_step 8 --group_size 8 --steps_per_wave 3 --lag_waves 2 --lr 1.0e-5 --seed 2026`).
   - **Steps 1–9 completed and synced to Drive**; as of `07:06 UTC`, **`rollout_wave_worker.py` (PID `18991`, `wave_0004.pt`, `policy_version=9`)** is actively generating Wave 4 trajectories on the L4 (`100% GPU`, `16446/23034 MiB`, `192` active AWM sessions).
   - **Early Headline Bottleneck (Steps 1–9)**: `kept_groups / 8` averages only **`1.33 / 8` (`12/72 = 16.7%`)** for Arm 1 (with Step 2 completely skipped at `0/8`), vs **`1.78 / 8` (`16/72 = 22.2%`)** on Arm 2b over the same 9 steps. Over `77%–83%` of rolled-out groups are discarded as degenerate all-pass/all-fail groups.
4. **Remaining Work (Planned Upon Takeover)**:
   - Monitor `ds_arm1_dapo_tis_l4` through Step 20 completion (verify `step_010/015/020_lora` `lora_alpha==32`, `sc_support_aligned==1.000`, `dup_slots==0`, `/dev/shm` zero leak, and stop-loss telemetry under true `policy_version >= 6` off-policy lag).
   - Run `t0_telemetry_audit.py` on `/content/work/runs/ds_arm1_dapo_tis_l4/t0_archive/*.pt` and save `t0_audit_arm1.json` to Drive.
   - Complete full 20-step (or matched-step) **low-lag / non-parity diagnostic** vs `arm2b_rsc_gvpo_l4_long` (read-only; **not a head-to-head**).
   - Execute **1 controlled data-driven tuning experiment** (`ds_arm1_dapo_tuned_l4`, 9–12 steps, separate Drive directory) targeting the verified primary bottleneck, then finalize this report.

---

## 2. Environment, Precision & Asset Verification (Phase 0 Colab Diagnostic)

| Item | Verified Value |
| :--- | :--- |
| Colab Connection | `colab-mcp-2` (notebook independent of `colab-mcp` Arm 2b and DS-1 Orca browser tab) |
| GPU & Precision Tag | **NVIDIA L4** (`23034 MiB`), CUDA `13.0`, Driver `580.82.07`, **Precision: `L4-bf16`** (Patch C T4-fp16 skipped) |
| Host Resources | `12` CPUs, `/` `236 GiB` (`84 MiB` used initially), `/dev/shm` `26 GiB` |
| Isolated Venvs (Python 3.12) | `/content/venvs/openenv` (`mcp==1.26.0`, `fastmcp==2.12.2`, `fastapi-mcp==0.4.0`, `sqlalchemy==2.1.10`)<br>`/content/venvs/verl` (`torch==2.14.0+cu130`, `vllm==0.35.0`, `peft==0.19.1`, `transformers==5.18.0`, `ray==2.55.1`, editable `verl==0.11.0.dev0`) |
| `awm_unseen_250.csv` SHA256 | `546c4634111a89181b02169341431c0e6d55e67eafd4510d40f3380f1b4f9cf8` (**Match = True**) |
| `awm_train_candidates.csv` SHA256 | `f590c2650e5dfb534837b29d9e0a07a4a8397e08df3bb74745700d51af158e89` (**Match = True**) |
| AWM Env Server | `/content/work/colab_exp/awm_env_server.py` on `http://127.0.0.1:18900` (`TMPDIR=/dev/shm`, PID `3333`) |

---

## 3. Local Patches Applied (in `/content/work/colab_exp/`, Drive `shared_harness/` Untouched)

### 3.1 Patch A — Assistant-Only `lm_head` Slicing (`train_wave_worker.py`)
- Replaced full-sequence `out_m = model(input_ids=full_ids, use_cache=False)` with backbone-only forward `h = model.base_model.model.model(input_ids=full_ids, use_cache=False).last_hidden_state`, sliced assistant positions `asst_pos = (P - 1) + torch.nonzero(resp_mask, as_tuple=False).squeeze(-1)`, computed `asst_logits = model.base_model.model.lm_head(h[0, asst_pos, :])`, and passed assistant-only tensors (`response_mask=torch.ones(n_asst, dtype=torch.bool, device="cuda")`) into `compute_rsc_or_sfc_loss_for_sequence`.
- Also appended `dapo_clip={agg_stats.get('dapo_clip_frac',0):.3f}` to the per-step stdout log.

| Check (`P=4000, R=1500, n_asst=600`, `/content/work/test_patches.py`) | Before Patch A (Full `lm_head`) | After Patch A (Assistant-Only) |
| :--- | :---: | :---: |
| `max_logit_diff` vs full forward | — | **`0.000000e+00`** |
| `max_loss_diff` | — | **`0.000000e+00`** |
| `max_grad_diff` | — | **`1.474662e-05`** |
| `grad_norm` | — | **`0.084726`** |
| 1-Seq Synthetic Peak VRAM (alloc / reserved) | `13.595 GiB` / `15.387 GiB` | **`10.844 GiB` / `11.588 GiB`** |
| Live Training Peak VRAM (`Steps 1–9`, Arm 2b vs Arm 1) | `14.415–15.421 GiB` (Arm 2b) | **`10.682–11.768 GiB` (Arm 1)** |

### 3.2 Patch B — Rich DAPO Telemetry (`rsc_tis_loss.py`, `mode == "dapo_tis"`)

> **19:xx correction:** this section describes the **baseline** code (`Kept log_p_s_y`). Stage 2 replaced the `dapo_tis` branch with **full-vocab `log_p_y` + single-ratio autograd** (10/10 verification); tuned/r2 use the fixed branch. **Baseline 9-step is therefore not comparable to tuned/r2, nor to Arm 2b.** Pull the baseline vs tuned `rsc_tis_loss.py` diff and `test_dapo_p0.py` output to confirm.

- Added detached stats: `dapo_clip_frac` (`(surr2 < surr1).float().mean()`), `dapo_clip_high_frac` (`(raw_ratio_y > 1.28).float().mean()`), `dapo_clip_low_frac` (`(raw_ratio_y < 0.80).float().mean()`), and `ratio_p95` (`torch.quantile(raw_ratio_y.float(), 0.95)`).
- Kept `log_p_s_y`, Clip-Higher `[0.2, 0.28]`, Token-TIS(`2.0`), `l_norm=2048.0`, and `rollout_is_batch_normalize=False` intact.
- Non-unit ratio unit test (`8` tokens, ratios `[1.5, 1.5, 0.5, 0.5, 1.0, 1.0, 2.5, 0.7]`, adv `[+1, -1, -1, +1, +1, -1, +1, -1]`): passed exact expectations (`dapo_clip_frac=0.500`, `dapo_clip_high_frac=0.375`, `dapo_clip_low_frac=0.375`, `tis_clip_rate=0.125`, `ratio_p95=2.150`).

---

## 4. Arm 1 (`ds_arm1_dapo_tis_l4`) Baseline Metrics — Phase 0 Colab Diagnostic (Steps 1–9 Observed)

Run command:
```bash
TMPDIR=/dev/shm /content/venvs/verl/bin/python -u /content/work/colab_exp/orchestrator_l4.py \
  --run_name ds_arm1_dapo_tis_l4 --mode dapo_tis --target_steps 20 \
  --prompts_per_step 8 --group_size 8 --steps_per_wave 3 --lag_waves 2 \
  --max_turns 6 --lr 1.0e-5 --save_drive_every 5 --seed 2026
```

- **Rollout Wave Integrity (Waves 0–3, 192 trajs/wave)**:
  - Wave 0 (`v0`): `482.3s`, `asst_toks=61916`, `support_complete=1.000000`, `rank64_neginf=1.000000`, `dup_slots=0`
  - Wave 1 (`v0`): `407.9s`, `asst_toks=55086`, `support_complete=1.000000`, `rank64_neginf=1.000000`, `dup_slots=0`
  - Wave 2 (`v3`): `533.5s`, `asst_toks=67212`, `support_complete=1.000000`, `rank64_neginf=1.000000`, `dup_slots=0`
  - Wave 3 (`v6`): `382.0s`, `asst_toks=57907`, `support_complete=1.000000`, `rank64_neginf=1.000000`, `dup_slots=0`
- **Cold-start `kl_0`**: `0.0012066393828717992`; **`dev_shm_stray_dirs`**: `0` across all 9 steps.

| Step | b_ver | lag | kept_grp | r_mean | norm_pass | bnd_pass | 4xx | dup | heal | bad_tok | bar_A_tool | k3_adj | rKL | p(S) | aligned | tis_clip | dapo_clip | clip_hi | clip_lo | r_p95 | ent | gn | vram (G) | wall (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0 | 0 | 1/8 | -0.719 | 0.141 | 0.000 | 0.147 | 0.021 | 0.389 | 0.000 | -0.000 | 0.0000 | 0.0012 | 0.99999 | 1.000 | 0.0000 | 0.0057 | 0.0028 | 0.0060 | 1.025 | 0.189 | 0.033 | 10.68 | 59.7 |
| 2 | 0 | 1 | 0/8 | -0.625 | 0.000 | 1.000 | 0.244 | 0.111 | 0.714 | 0.000 | 0.000 | 0.0000 | — | — | — | — | — | — | — | — | — | 0.000 | 10.68 | 0.1 |
| 3 | 0 | 2 | 2/8 | -0.500 | 0.250 | 0.000 | 0.291 | 0.047 | 0.682 | 0.127 | +0.181 | 0.0000 | 0.0011 | 0.99999 | 1.000 | 0.0002 | 0.0021 | 0.0008 | 0.0026 | 1.002 | 0.060 | 0.044 | 11.39 | 115.5 |
| 4 | 0 | 3 | 3/8 | -0.266 | 0.458 | 0.125 | 0.062 | 0.000 | 1.000 | 0.221 | -0.074 | 0.0000 | 0.0009 | 0.99998 | 1.000 | 0.0003 | 0.0036 | 0.0020 | 0.0045 | 1.021 | 0.151 | 0.021 | 11.77 | 165.7 |
| 5 | 0 | 4 | 1/8 | -0.219 | 0.271 | 1.000 | 0.021 | 0.069 | 0.800 | 0.000 | 0.000 | 0.0000 | 0.0005 | 0.99999 | 1.000 | 0.0000 | 0.0016 | 0.0008 | 0.0016 | 1.000 | 0.035 | 0.051 | 11.77 | 50.6 |
| 6 | 0 | 5 | 1/8 | +0.078 | 0.500 | 0.875 | 0.094 | 0.000 | 1.000 | 0.021 | -0.000 | 0.0000 | 0.0018 | 0.99999 | 1.000 | 0.0000 | 0.0030 | 0.0021 | 0.0089 | 1.035 | 0.172 | 0.024 | 11.77 | 50.4 |
| 7 | 3 | 3 | 1/8 | -0.039 | 0.500 | 0.562 | 0.158 | 0.000 | 1.000 | 0.000 | 0.000 | 0.0000 | 0.0008 | 0.99998 | 1.000 | 0.0000 | 0.0029 | 0.0019 | 0.0048 | 1.015 | 0.142 | 0.022 | 11.70 | 75.9 |
| 8 | 3 | 4 | 1/8 | -0.719 | 0.054 | 1.000 | 0.080 | 0.057 | 0.000 | 0.098 | +0.224 | 0.0000 | 0.0009 | 0.99993 | 1.000 | 0.0000 | 0.0043 | 0.0025 | 0.0054 | 1.029 | 0.176 | 0.065 | 11.70 | 52.4 |
| 9 | 3 | 5 | 2/8 | -0.695 | 0.107 | 0.625 | 0.311 | 0.005 | 0.400 | 0.433 | -0.688 | 0.0004 | 0.0011 | 0.99998 | 1.000 | 0.0000 | 0.0036 | 0.0030 | 0.0023 | 1.027 | 0.152 | 0.034 | 11.73 | 103.4 |
| **10–20** | — | — | **PENDING** | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

*(Note: Step 2 had `kept_grp=0/8`, `skipped_degenerate=true`, so loss-side stats are N/A `—`.)*

---

## 5. Low-lag / unscreened / non-parity diagnostic: Arm 1 (`DAPO+TIS`) vs Arm 2b (`RSC+TIS`, Read-Only) — Matched Steps 1–9

> **19:xx correction: this table is LOW-LAG / UNSCREENED / NON-PARITY diagnostic, not a head-to-head.** Arm 2b v1 is a custom-orchestrator run without Patch A, a different start/pool, and lag 3–5; Arm 1 is the baseline; the baseline `dapo_tis` also used `log_p_s_y` before the Stage 2 full-vocab `log_p_y` fix. See §8.2; do not use “25% fewer” or the `r_task` delta as an algorithm conclusion. **Steps 10–20 “true off-policy” is invalidated** (lag resets to 3–5; see note below).

> **Phase 0 Colab Diagnostic** (`arm2b_rsc_gvpo_l4_long/metrics.jsonl` snapshot at Step 9; identical `seed=2026`, `8×8`, `steps_per_wave=3`, `lag_waves=2`).

| Metric (Steps 1–9 Summary) | Arm 1 (`DAPO+TIS`) | Arm 2b (`RSC+TIS`) | Diagnostic Interpretation |
| :--- | :---: | :---: | :--- |
| Active Steps (`kept_grp > 0`) | **8 / 9** (Step 2 skipped) | **9 / 9** | Step 2 all-degenerate skip in Arm 1 (`0/8`) |
| `kept_groups / total_groups` | **12 / 72 (`16.7%`, `1.33/8`)** | **16 / 72 (`22.2%`, `1.78/8`)** | **Primary systemic bottleneck**: ~78–83% of rollout budget wasted on zero-variance groups |
| Used Trajectories / 576 | **96** | **128** | Arm 1 has 25% fewer effective training trajectories in Steps 1–9 |
| `r_task_mean` (mean across s1–9) | **`-0.411`** (`-0.719` to `+0.078`) | **`-0.383`** (`-0.750` to `+0.055`) | Both show wide prompt-batch variance across mixed task blocks |
| `normal_pass_rate` (mean s1–9) | `0.253` | `0.272` | Comparable in early waves |
| `boundary_pass_rate` (mean s1–9) | `0.576` | `0.576` | Identical mean across s1–9 |
| `hard_4xx_rate` (mean s1–9) | `0.156` | `0.158` | Nearly identical |
| `dup_noop_rate` (mean s1–9) | `0.034` | `0.029` | Nearly identical |
| `sc_train_head_mass p(S)` min | **`0.999925`** (Step 8) | **`0.999947`** (Step 5) | `max|W-W0|=7.6e-6` at Step 6 **低于典型 bf16 ULP，需 C1 判定**；不能据此说“尾部没泄漏” |
| `k3_kl_adj` peak (s1–9) | `0.00039` (`kl_0=0.00121`) | `0.00770` (`kl_0=0.00082`) | Both well below 0.10/0.25 stop-loss; **19:xx: “true off-policy begins in Steps 10–20” is invalid — lag resets 3–5; see note below** |
| `tis_clip_rate` peak | `0.00026` | `0.00020` | Negligible clipping in Steps 1–9 |
| `dapo_clip_frac` range | `0.0016 – 0.0057` | N/A | Very low (`<0.6%`) so far; watch Steps 10–20 |
| `entropy_s` (active steps) | `0.035 – 0.189` (mean `0.134`) | `0.057 – 0.314` (mean `0.157`) | Watch whether Arm 1 entropy decays faster without KL regularization in Steps 10–20 |
| Training `peak_vram_gib` | **`10.68 – 11.77 GiB`** | `14.42 – 15.42 GiB` | **Patch A saves ~3.65 GiB peak VRAM** |

> **19:xx notes：**
> 1. “true off-policy begins in Steps 10–20” **错**：`lag_waves=2, steps_per_wave=3` 每波 reset 到 **3–5**（训练开始）/ **4–6**（训练结束）；`policy_version>=6` 只是行为版本，不是 lag。
> 2. `hard_4xx_rate` / `dup_noop_rate` 的小结均值在未加权/按 kept 加权两种口径下不能同时复现；以 raw `metrics.jsonl` 为准。
> 3. `bnd_pass` 是 rollout 指标，不是训练信号；boundary 实际 **25%**/step（2/8 prompts × G=8），不是 16%；全合规/全违规组被 `filter_groups` 丢弃。
> 4. 本表所有数字在 raw `metrics.jsonl` + SHA256 到位前均为 **UNVERIFIED（report-only）**。

---

## 6. T0 Audit & Controlled Tuning Status (Planned Next)

> **19:xx correction:** the tuned run already reached **14/18** (Step 13 `r=+0.289`; Step 14 `r=+0.195`), and r2 `ds_arm1_dapo_tuned_r2_l4` started with **`pool len=35`** (SHA256 `37834fd5...`). This section’s “9–12 steps pending” and “Steps 10–20 true off-policy” are **stale/invalidated** (lag stays 3–5). See §8.

1. **T0 Telemetry Audit (Pending Execution)**:
   - `/content/work/runs/ds_arm1_dapo_tis_l4/t0_archive/` already stores 9 batch `.pt` files (`wave_0000_s0..s2.pt`, `wave_0001_s0..s2.pt`, `wave_0002_s0..s2.pt` = 576 trajectories).
   - Next agent will run `t0_telemetry_audit.py` -> `ds_arm1_dapo_tis_l4/t0_audit_arm1.json` and cross-check against `arm2b_rsc_gvpo_l4_long/t0_audit_wave0.json` (`hard_4xx_invalid_args`: count `70/192`, fail_share `0.90`, `rho=+0.225`; `dup_noop`: count `15/192`, fail_share `1.00`, `rho=+0.156`).
2. **Preliminary Diagnosis & Planned Controlled Tuning (`ds_arm1_dapo_tuned_l4`, 9–12 steps)**:
   - **Leading Bottleneck Observed (Steps 1–9)**: `kept_groups/8` is only `16.7%` (`1.33/8`). Even if `DAPO+TIS` stays numerically stable, spending 83% of rollout + env time on zero-variance prompts starves LoRA gradient updates (`grad_norm` stays `0.02–0.06` across only 1–2 kept groups/step).
   - **Secondary Hypothesis to Check at Step 20**: Once `policy_version >= 6` waves enter Steps 10–20, inspect whether `sc_train_head_mass`, `k3_kl_adj`, `dapo_clip_frac`, or `entropy_s` reveal off-policy drift / clip saturation / entropy collapse in DAPO+TIS vs Arm 2b.
   - **Action Plan**: After analyzing full Steps 1–20 + Arm 2b latest steps, run **1 controlled tuning experiment** (`9–12` steps) in separate Drive subdir `ds_arm1_dapo_tuned_l4` (e.g., either `K=4` difficulty-screened mixed-prompt pool from the 735 training candidates to lift `kept_groups/8` toward `>50–60%`, OR support-guard / LR / clip-high tuning if off-policy instability dominates in Steps 10–20).

---

## 7. Persisted Google Drive Paths & Runtime Checkpoints (Verified at Handoff)

> **19:xx correction:** the DS-2 worker log says **Stage 1 (baseline 20-step wrap-up + `t0_audit_arm1.json` rescue) is complete**, and Stage 2 backed up the patched harness to `ds_arm1_dapo_tuned_l4/harness/`. This section’s “pending” list is therefore **stale**; pull and verify the raw files before citing. See §8.

- **Drive Run Dir (Arm 1 Baseline)**: `/content/drive/MyDrive/AsyncMCP-RL/colab_validation/ds_arm1_dapo_tis_l4/`
  - `metrics.jsonl` (Steps 1–9 synced)
  - `meta.json` (`global_step: 9`, `kl_0: 0.0012066393828717992`)
  - `step_005_lora/` (`adapter_config.json` verified `lora_alpha=32, r=32`)
  - *(Pending)* `step_010_lora/`, `step_015_lora/`, `step_020_lora/`, `t0_audit_arm1.json`
- **Drive Run Dir (Arm 1 Tuned — Pending)**: `/content/drive/MyDrive/AsyncMCP-RL/colab_validation/ds_arm1_dapo_tuned_l4/`
- **Local Colab Runtime Processes at Handoff (`07:06 UTC`)**:
  - `awm_env_server.py`: PID `3333` (`127.0.0.1:18900`, healthy)
  - `orchestrator_l4.py`: PID `3949` (`ds_arm1_dapo_tis_l4`, log `/content/work/logs/arm1_dapo_tis.log`)
  - `rollout_wave_worker.py`: PID `18991` (`wave_0004.pt`, `policy_version=9`)
  - Colab Monitoring Cell ID: `wSX0h2eIRbsE`

---

## 8. Post-hoc status & faithfulness correction (2026-12-14 19:xx)

> 本节是 15:07 快照之后补写的状态，不修改 §3–§7 的历史数字。  
> 目的：忠实记录 DS-2 实际跑过的 baseline / tuned / r2 三条 run，并标明哪些旧结论已被 19:18/19:20 审计推翻。

### 8.1 Run registry（DS-2 / `colab-mcp-2`）

| Run | 起点 / 配置 | 步数 | Pool | 状态 | 证据 |
|---|---|---|---|---|---|
| `ds_arm1_dapo_tis_l4`（baseline） | Base W0；`lr=1e-5`、`l_norm=2048`、`lag_waves=2`、`max_turns=6`、`seed=2026`；**baseline code: `log_p_s_y`（to verify）** | **Orca worker log says Stage 1 20-step + `t0_audit_arm1.json` rescue complete**；raw files not pulled/verified；§7 “pending” stale | 未在报告中记录 | 9 步表见 §4；`step_005_lora` 已验 `alpha=32`；`step_010/015/020_lora` + `t0_audit_arm1.json` **reported complete, not raw-verified** | §4、§7；Orca step-138；Drive `ds_arm1_dapo_tis_l4/` |
| `ds_arm1_dapo_tuned_l4`（tuned） | 18-step target；Plan A aligned；**code: Stage 2 full-vocab `log_p_y` + single-ratio**；具体 `lr/l_norm/pool` 未在本报告记录 | **last recorded 14/18（15:06）**；final 18/18 not recorded | `screen_k4_pool.py` 176 candidates（**140 normal + 36 boundary: 12 tool_missing / 12 param_missing / 12 state_deficient**）× K=4 = 704 traj → final pool? | **诊断中**；Step 13 `r=+0.289, norm=0.64, bnd=0.88`；Step 14 `r=+0.195, norm=0.59, bnd=0.88, heal=1.00`；Stage 2 P0 fixes complete（10/10 autograd、HTTP parser 6/6、harness backup） | Orca step-138/step-183；§6 仍写“9–12 步 pending”，已过期 |
| `ds_arm1_dapo_tuned_r2_l4`（r2） | Base W0；**`lr=8e-5`**（steering）；`l_norm=512`；`lag_waves=2`；**code: Stage 2 full-vocab `log_p_y` + single-ratio** | **warmup Deque wave 1/2；`policy_version=0`** | **`pool len=35`**，SHA256 `37834fd5e0bf56af1289a28232068bae1ce76d...`；**320 pool never synced** | **刚启动；无训练指标**；PID 94652；GPU 9.0/22.5 GB | `REVIEW-flagship-direction-2026-12-14.md` §1；Orca steering |

**结论：本报告 §1–§7 只忠实记录了 baseline 的 9 步快照；tuned 与 r2 没有进入正文。** 这是当前文档最大的不忠实之处。

> **Live 13:07 UTC（colab-mcp-2，只读）**：baseline **20/20**（metrics SHA `2f58be3e...`；Step20 skipped）；tuned **18/18**（metrics SHA `7991dd19...`；Step18 `max_w_delta=3.04e-5`, `kl_0=0.029244`, `k3_adj=0.001593`, `pS=0.9999869`）；r2 **17/18**（Step18 in progress；Step17 `max_w_delta=1.242e-4`, `k3_adj=0.000377`, `pS=0.999974`, `r_task=+0.078125`, `kept=5/8`；pool `mixed_prompts=35`, full SHA `37834fd5e0bf56af1289a28232068bae1ce76d37d5bc57b89d57a1218b0b9b9a`）。本表是 pre-live 快照；实时以 `ARM1_RUN_CARD.md` §0.1 为准。

### 8.2 旧结论的 claim status

| 旧表述 | 现状 | 原因 |
|---|---|---|
| §4 baseline 9 步表 + Patch A/B + Wave 0–3 | **supported（快照）** | 与 Orca/Drive 记录一致；Step 2 `0/8` 已注明 |
| §5 “Head-to-Head Arm 1 vs Arm 2b” | **invalidated（non-parity）** | Arm 2b v1 是自定义 orchestrator、无 Patch A、不同 pool/起点；Arm 1 是 baseline；只能标 diagnostic |
| §3.2 `log_p_s_y` + §5 baseline 9-step | **invalidated as cross-run comparison** | Stage 2 把 `dapo_tis` 从 `log_p_s_y` 改为 full-vocab `log_p_y` + single-ratio autograd（10/10）；tuned/r2 用新代码；baseline 9-step 与 tuned/r2/Arm 2b 都不可直接比 |
| §5 “Arm 1 少 25% 有效轨迹” | **provisional / 不可归因** | raw count；组退化与题池决定，不是算法效应 |
| §5 “Step 6 `max|W-W0|=7.6e-6` → 尾部没泄漏” | **invalidated / 改为冻结假设** | 7.6e-6 低于 bf16 半 ULP，更像部署权重没动，不是 RSC 稳定 |
| §5/§6 “Steps 10–20 才进入 true off-policy” | **invalidated** | `steps_per_wave=3, lag_waves=2` 每波 reset 回 3–5；不会自然到 8–14 |
| §1/§5 “77%–83% 退化” / `gate5b` “77.8%” | **denominator-mixed / overstated** | boundary 25%/step；**Arm 1 baseline**：12/72 overall=16.7% kept，Track A 12/54=22.2% kept → **77.8% Track A degenerate**，overall 83.3%；**Arm 2b v1**：16/72=22.2%，Track A 16/54=29.6% → **70.4% Track A degenerate**，overall 77.8%。报告必须写清 track+denominator。 |
| §3.2/§5 boundary 16% | **wrong** | `bnd_pass` 是 `1/16` 倍数 → 每步 2 个 boundary prompt × G=8 = **25%** |
| §6 tuned 9–12 步 pending | **stale** | 实际 tuned 已到 14/18（15:06）；r2 已启动 |
| §7 T0 `t0_audit_arm1.json` | **provisional（Orca 说完成，raw 未拉）** | Orca step-138 报 Stage 1 完成；本地/Drive raw 未核验；`B_exec` rho 的 CI 仍需扩样 |
| baseline 最终 20 步 | **provisional（Orca 说完成，raw 未拉）** | `step_010/015/020_lora` 与 `metrics.jsonl` 需 pull；§4 只有 9 步 |
| Stage 2 P0 修复 | **supported（Orca 日志）** | `dapo_tis` full-vocab `log_p_y` + single-ratio autograd 10/10；`awm_env_server.py` HTTP parser 6/6；harness backup 到 `ds_arm1_dapo_tuned_l4/harness/` |
| 14/18 tuned 曲线 | **provisional diagnostic** | 有正奖励，但 18 步、单种子、无 eval；**不得写 headline/简历** |

### 8.3 还缺什么（忠实记录的最低要求）

**Orca worker log 报告已完成、但本地/Drive raw 仍需 pull 验证的 Stage 1/2：**

- `ds_arm1_dapo_tis_l4` 20-step wrap-up + `t0_audit_arm1.json`（step-138 报完成）；
- `dapo_tis` full-vocab `log_p_y` + single-ratio autograd **10/10**；`awm_env_server.py` HTTP status parser **6/6**；
- patched harness backup：`ds_arm1_dapo_tuned_l4/harness/{rsc_tis_loss.py, awm_env_server.py, train_wave_worker.py, orchestrator_l4.py, t0_telemetry_audit.py, gvpo_taca_adv.py, rollout_wave_worker.py, screen_k4_pool.py, test_dapo_p0.py}`；
- `screen_k4_pool.py`：176 train-only candidates × K=4 = 704 trajectories；`Existing pool files on Drive: []`，最终 r2 pool=35。

**仍缺（必须 pull/核实）：**

1. baseline 最终 20 步 `metrics.jsonl` + `step_010/015/020_lora`（Orca 说完成，未 raw-verify）；
2. tuned 14–18 步 `metrics.jsonl`、`meta.json`、`step_*_lora`、最终 `kl_0`/pool/lr/l_norm；
3. r2 `metrics.jsonl`、`meta.json`、`pool` 完整 SHA256、`adapter_config.json`；
4. `t0_audit_arm1.json`（Orca 说完成，未 raw-verify）；
5. 每条 run 的 `start checkpoint`（Base W0 vs Arm 0）与 `pool` 的 path/count/SHA256；
6. `Head-to-Head` 表加 **non-parity** 横幅，不再引用“25% fewer”作为算法结论；
7. Stage 2 的 10/10 autograd 与 6/6 parser 日志、`test_dapo_p0.py` 原始输出；
8. **baseline vs tuned 的 `rsc_tis_loss.py` diff**：确认 baseline 是否用 `log_p_s_y`、tuned/r2 是否用 full-vocab `log_p_y`；这是 baseline 9 步与 tuned/r2 不可比的关键代码变更。

### 8.4 对下一步的含义

- **先 pull Stage 1/2 的 raw 证据**（baseline 20 步、`t0_audit_arm1.json`、10/10 autograd、6/6 parser、harness backup、screen pool），再更新 §7；目前 §7 的 “pending” 已不忠实；
- DS-2 的 baseline 9 步可以作为 **工程诊断**（Patch A/B、vLLM 64 槽、`/dev/shm`、`r_task` 分布）；
- **不能**作为 RSC/DAPO 胜负、Gate 5b 通过、或 14/18 tuned 的 headline 证据；
- r2 是 **pool=35 的 non-parity LR-active probe**，不是 zero-confounder 头对头；
- 先按 binding C1（bf16 vs fp32 merge）→ C2（precision path → 3-step gate）→ C3（lag 8–14）→ C4（parity）补证据；AutoDL 80 步继续 No-Go。
