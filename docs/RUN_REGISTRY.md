# RUN_REGISTRY — 全仓实验总表（单一真相源）

> Owner: **anti**  
> Last Updated: 2026-12-15  
> Status Enum: `planned | running | snapshot-only | completed | failed | superseded`  
> Claim Enum: `verified | provisional | invalidated | none`  
> Rule: **一行一个 run**；所有配置、步数与状态只在本表维护；其他文档只引用 `run_id` / `pool_id` / `evidence_id` / `claim_id`，不复制数字。  
> Framework Lock (`DEC-004`): Phase 0 custom orchestrator 已全部停跑；下一步实验统一走真 **`verl@9cd40aa v1 + Ray + TQ`**。

---

## 1. 全仓 Run 注册表

| run_id | arm | status | carrier_mcp | notebook | GPU | parent_checkpoint | start_point | pool_id | G | prompts | waves | lag | max_turns | seed | l_norm | lr | steps_done | evidence_id | claim_status | notes |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- | :---: | :--- |
| `arm2b_rsc_gvpo_l4_long` | `2b` | `superseded` | `colab-mcp` | `1eq8av6U44OrXNdlbKWjnKLC7MU2sn04E` | `L4 22.5GB` | `W0_base (ASSUMED)` | `Base W0 (ASSUMED)` | `POOL-UNSCREENED-V1` | `8` | `8` | `3` | `0–5` | `6` | `2026` | `2048 (C-DOC)` | `2e-6..1e-5` | `9/40` | `EV-ARM2B-V1` | `provisional` | custom orchestrator; low-lag diag; superseded by v2 |
| `arm2b_rsc_gvpo_l4_v2` | `2b` | `completed` | `UNVERIFIED` | `UNVERIFIED` | `L4 (ASSUMED)` | `W0_base (ASSUMED)` | `Base W0 (ASSUMED)` | `POOL-K4-V2-35 (ASSUMED)` | `8` | `8` | `3` | `0–5` | `6` | `2026` | `UNVERIFIED` | `4e-6..2e-5 (probe)` | `14 rows (gstep 12; 6 ckpt active + 2 orphan active, 6 skipped)` | `EV-ARM2B-V2` | `provisional` | custom orchestrator; parent of v2_cont (`LATEST=step_012_lora`; rows 13–14 uncheckpointed wave orphans, `CLM-022`; pre-row-13 schema lacks `l_norm`) |
| `arm2b_rsc_gvpo_v2_cont` | `2b` | `completed` | `colab-mcp-3` | `Untitled3.ipynb` | `L4 22.5GB` | `arm2b_rsc_gvpo_l4_v2:step_012_lora` | `continuation` | `POOL-K4-V2-35` | `8` | `8` | `3` | `0–5` | `6` | `2026` | `512 (rows 13–27 only)` | `4e-6..2e-5 (probe)` | `27 rows (gstep 27; 21 active = 6 parent + 15 cont, 6 skipped)` | `EV-ARM2B-V2CONT` | `provisional` | custom orchestrator; 27=12+15 (`CLM-022`); row-13 schema/code switch (`l_norm/patch_a` added) + cosine LR jump +4.1%; 20/20 5xx dropped; diag only, non-parity |
| `arm2b_v2_tuned` | `2b` | `superseded` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `512` | `8e-5 (probe)` | `0` | `—` | `invalidated` | cancelled under `DEC-003`/`DEC-004`; custom orchestrator stopped |
| `ds_arm1_dapo_tis_l4` | `1` | `completed` | `colab-mcp-2` | `scratchpad` | `L4 22.5GB` | `W0_base` | `Base W0` | `POOL-UNSCREENED-ARM1` | `8` | `8` | `3` | `0–5` | `6` | `2026` | `2048 (C-DOC)` | `2e-6..1e-5` | `20/20 (16 active, 4 skipped)` | `EV-ARM1-BASE` | `provisional` | custom orchestrator; old `log_p_s_y` branch (src unverified); diag only |
| `ds_arm1_dapo_tuned_l4` | `1` | `completed` | `colab-mcp-2` | `scratchpad` | `L4 22.5GB` | `UNVERIFIED (fresh LoRA likely)` | `UNVERIFIED (fresh LoRA likely)` | `POOL-K4-ARM1-30` | `8` | `8` | `3` | `0–5` | `6` | `2026` | `512` | `5.16e-6..2e-5 (probe)` | `18/18 (18 active)` | `EV-ARM1-TUNED` | `provisional` | custom orchestrator; `kl_0=0.029244` explained by all-64 mean vs 48-kept (`CLM-023`); Stage 2 full-vocab `log_p_y`; non-parity diag |
| `ds_arm1_dapo_tuned_r2_l4` | `1` | `completed` | `colab-mcp-2` | `scratchpad` | `L4 22.5GB` | `W0_base` | `Base W0` | `POOL-K4-V2-35` | `8` | `8` | `3` | `0–5` | `6` | `2026` | `512` | `2.07e-5..8e-5 (probe)` | `18/18 (17 active, 1 skipped)` | `EV-ARM1-R2` | `provisional` | custom orchestrator; shared pool SHA; Step 6/9 `k3_kl_raw` spikes `43.12/11.47` (`CLM-021`, pre-`g_step>=10`); post-merge 1-ULP cap; stopped |
| `gate5b_colab_component_smoke` | `Base/2b` | `completed` | `colab-mcp` | `1eq8av6U44OrXNdlbKWjnKLC7MU2sn04E` | `L4 22.5GB` | `W0_base` | `Base W0` | `—` | `—` | `—` | `—` | `0` | `5` | `2026` | `—` | `—` | `4 checks + 2-step MCP` | `EV-GATE5B-SMOKE` | `verified` | component smoke only; NOT real `verl v1 + Ray + TQ` 1-step |
| `verl_gate5b_1step` | `2b` | `planned` | `TBD (1×GPU, non-colab-mcp-2)` | `TBD` | `1×L4/A100` | `W0_base` | `Base W0` | `POOL-K4-V2-35` | `2` | `2` | `1` | `0` | `6` | `2026` | `512` | `1e-5 (contract)` | `0/1` | `—` | `none` | **NEXT #1 (`DEC-002`/`DEC-004`)**: local engineering + P0-1..P0-4 fixed at `9b7fed6` (`gate5b_p0_2026-12-15.md`); pending clean-HEAD DEC-009 upload, official OpenEnv live pre-flight, then Stage A 1×GPU `verl v1 + Ray + TQ` 1-step |
| `verl_movement_gate_3step` | `2b` | `planned` | `TBD (1×GPU, non-colab-mcp-2)` | `TBD` | `1×L4/A100` | `W0_base` | `Base W0` | `POOL-K4-V2-35` | `8` | `8` | `1` | `0–2` | `6` | `2026` | `512` | `1e-5 (contract)` | `0/3` | `—` | `none` | **NEXT #2 (`DEC-002`/`DEC-007`)**: real `verl v1` 3-step movement gate + 10×/100× pos control after 1-step green; precision path before `lr` (`DEC-003`) |
| `arm2b_verl_short_diag` | `2b` | `planned` | `TBD (1×GPU)` | `TBD` | `1×L4/A100` | `Arm 0 (SFT)` | `Arm 0 (DEC-001)` | `POOL-PROD-2000` | `8` | `8` | `TBD` | `8–14` | `6` | `2026` | `TBD` | `1e-5 (contract)` | `0` | `—` | `none` | **NEXT #3**: gated on `verl_gate5b_1step` + `verl_movement_gate_3step` + `Arm 0` |
| `arm1_verl_short_diag` | `1` | `planned` | `TBD (1×GPU)` | `TBD` | `1×L4/A100` | `Arm 0 (SFT)` | `Arm 0 (DEC-001)` | `POOL-PROD-2000` | `8` | `8` | `TBD` | `8–14` | `6` | `2026` | `TBD` | `1e-5 (contract)` | `0` | `—` | `none` | gated on real `verl v1` 1-step + movement gate + `Arm 0` |
| `arm2a_verl_short_diag` | `2a` | `planned` | `TBD (1×GPU)` | `TBD` | `1×L4/A100` | `Arm 0 (SFT)` | `Arm 0 (DEC-001)` | `POOL-PROD-2000` | `8` | `8` | `TBD` | `8–14` | `6` | `2026` | `TBD` | `1e-5 (contract)` | `0` | `—` | `none` | gated on real `verl v1`; calibrate AdamW `β₀` gradient ratio |
| `arm0_sft_hermes` | `0` | `planned` | `TBD (1×GPU)` | `TBD` | `1×L4/A100` | `W0_base` | `Base W0` | `POOL-TRAIN-CAND-6107` | `—` | `—` | `—` | `—` | `—` | `2026` | `—` | `SFT` | `0` | `—` | `none` | locked start (`DEC-001`); M4 builder/evaluator landed (0 GPU-h); must pass `lora_alpha==32`, `entropy>=0.12`, `BFCL drop<=1.5pp`; source effective clean via `DEC-010` quarantine; after `verl` gates |
| `baseline_eval_base_w0` | `Base` | `completed` | `colab-mcp-2 (ctx_7d408f13e371)` | `TBD` | `1×L4` | `W0_base` | `Base W0` | `POOL-AWM-UNSEEN-250` | `4 (Avg@4)` | `250` | `—` | `—` | `—` | `2026` | `—` | `—` | `AWM Avg@4 + BFCL Run1` | `EV-BASELINE-EVAL-W0` | `verified` | Gate 1–4/5a/6/7 + frozen CSVs passed (`EV-GATES-1TO7`); Base eval completed (`CLM-025`): AWM-Unseen Avg@4 `0.2160` strict / `0.216867` valid-only (4 judge_error recorded), BFCL v4 Path B Run 1 20-class completed; BFCL Runs 2–3 waived & disclosed (12h L4 limit), 11×400 counted; local mirror 238/238 verified (`MANIFEST SHA 78012adc...`); L4 released |
| `autodl_gate5b_10step` | `2b` | `planned` | `AutoDL` | `—` | `4×RTX 4090` | `Arm 0 (SFT)` | `Arm 0 (DEC-001)` | `POOL-PROD-2000` | `8` | `16` | `TBD` | `8–14` | `6` | `2026` | `TBD` | `1e-5 (contract)` | `0/11` | `—` | `none` | **NO-GO**: blocked on Stage A GPU gates + official OpenEnv pre-flight + `Arm 0` + `POOL-PROD-2000`; Stage B telemetry producers landed at `9b7fed6` (probe + real log parsing, 10-step async overlay) |
| `autodl_arm2b_80step` | `2b` | `planned` | `AutoDL` | `—` | `4×RTX 4090` | `Arm 0 (SFT)` | `Arm 0 (DEC-001)` | `POOL-PROD-2000` | `8` | `16` | `TBD` | `8–14` | `6` | `2026` | `TBD` | `1e-5 (contract)` | `0/80` | `—` | `none` | **NO-GO (0/4 GO gates)**; flagship production arm |
| `autodl_arm1_80step` | `1` | `planned` | `AutoDL` | `—` | `4×RTX 4090` | `Arm 0 (SFT)` | `Arm 0 (DEC-001)` | `POOL-PROD-2000` | `8` | `16` | `TBD` | `8–14` | `6` | `2026` | `TBD` | `1e-5 (contract)` | `0/80` | `—` | `none` | **NO-GO (0/4 GO gates)**; industrial async baseline |
| `autodl_arm2a_80step` | `2a` | `planned` | `AutoDL` | `—` | `4×RTX 4090` | `Arm 0 (SFT)` | `Arm 0 (DEC-001)` | `POOL-PROD-2000` | `8` | `16` | `TBD` | `8–14` | `6` | `2026` | `TBD` | `1e-5 (contract)` | `0/80` | `—` | `none` | **NO-GO (0/4 GO gates)**; forward KL comparison |
| `autodl_arm0rl_80step` | `0-RL` | `planned` | `AutoDL` | `—` | `4×RTX 4090` | `W0_base` | `Base W0` | `POOL-PROD-2000` | `8` | `16` | `TBD` | `8–14` | `6` | `2026` | `TBD` | `1e-5 (contract)` | `0/80` | `—` | `none` | **NO-GO (0/4 GO gates)**; Zero-SFT ablation |

---

## 2. 关联附表

- 数据池血缘与 SHA → [POOL_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/POOL_REGISTRY.md)
- 结论有效性账本 → [CLAIM_LEDGER.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/CLAIM_LEDGER.md)
- 重大裁决 → [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md)
- 原始证据与 Drive SHA 清单 → [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md)
- Phase 0 完整复盘 → [PHASE0_FINDINGS_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/PHASE0_FINDINGS_2026-12-14.md)
