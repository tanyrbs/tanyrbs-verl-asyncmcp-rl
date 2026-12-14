> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/runs/arm1/ARM1_FINAL_STATUS.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# ARM1_FINAL_STATUS — Drive-verified final status (2026-12-14 21:xx)

> Owner: Arm 1 experiment owner
> Source: Google Drive `colab_validation/{ds_arm1_dapo_tis_l4, ds_arm1_dapo_tuned_l4, ds_arm1_dapo_tuned_r2_l4}` downloaded to `docs/impl_notes/runs/arm1/evidence/`
> Mode: read-only; no training, no restart, no AutoDL
> Rule: numbers below use the downloaded raw `metrics.jsonl`/`meta.json`/`t0_audit`/pool files; SHA256 is local.

---

## 0. 一句话结论

- **运行层面：成功。** baseline **20/20**、tuned **18/18**、r2 **18/18**；没有崩溃/NaN/OOM 证据；三个 `adapter_config.json` 都是 `r=32, lora_alpha=32`。
- **原定科学目标：失败/无效。** 没有干净的 Arm 1 vs Arm 2b 头对头；tuned 不是干净 Base-W0；r2 虽然 Base-W0，但 bf16 post-merge 只移动 **1 个 ULP**；没有 AWM/BFCL eval、没有 80 步、没有 `a≈8–14`；不能写 Arm 1 胜/败，也不能写 DAPO+TIS 有效。
- **Phase 0 诊断：部分成功。** 拿到了 bf16 merge 饱和、tuned warm-start 迹象、T0/5xx、pool 血缘；这些直接决定下一步 C1/C2。
- **现在：停 Colab，不再跑。** r2 已 18/18；`post_merge` 从 Step6 起饱和在 1 ULP，继续步数不会改变该指标。

---

## 1. Final run table

| Run | lines | global_step | metrics SHA256 | final step key |
|---|---:|---:|---|---|
| `ds_arm1_dapo_tis_l4` (baseline) | **20** | **20** | `2f58be3e748a043e8b5a439e4d6ac01d38b1ccb6beb83a044a980dc126fc3bba` | Step20 `skipped_degenerate=true`, `kept=0/8`, `r_task=-0.5625`; Step19 `kept=1/8`, `r_task=-0.53125` |
| `ds_arm1_dapo_tuned_l4` (tuned) | **18** | **18** | `7991dd195372081f88d22bf50075923d1cfd7fcdeb42901331e001ea887cf030` | Step18 `max_w_delta=3.0398e-5`, `k3_adj=0.001593`, `pS=0.9999869`, `r_task=+0.09375`, `kept=5/8` |
| `ds_arm1_dapo_tuned_r2_l4` (r2) | **18** | **18** | `999d6921cd6b1cab07160efeedcf07dc0deee9bd77c36cc7dec3616635f6fb5f` | Step18 `max_w_delta=1.243e-4`, **`post_merge_max_w_delta=1.220703125e-4` (2^-13)**, `k3_adj=0.000858`, `pS=0.999980`, `r_task=+0.3046875`, `kept=6/8` |

---

## 2. 为什么说“原定科学目标失败/无效”

1. **没有同起点/同池/同代码的对照**：
   - baseline：Base W0、旧代码（报告称 `log_p_s_y`，但 baseline 源不在 Drive evidence 中，**未核验**）、`l_norm` 未在 metrics 记录、pool 未记录。
   - tuned：`kl_0=0.029244`、`ent_0=0.1053`，与 baseline/r2 差一个量级，**不是干净 Base-W0**；强烈提示 warm-start/不同 q。其 `max_w_delta=3.04e-5` 是相对父 checkpoint，不是相对 Base，不能与 r2 的 1.22e-4 比。
   - r2：Base-W0（`kl_0=0.000846`、`ent_0=0.1817`）、固定代码、共享 35-mixed 池；它是三者中唯一干净 Base-W0 的 run，但仍非 Arm2b continuation 的 parity。
2. **r2 的部署移动只有 1 个 bf16 ULP**：`post_merge_max_w_delta=1.220703125e-4`，Step3 `6.10e-5`，Step6–18 固定 `1.22e-4`；`lora_delta_norm` 从 0.09 涨到 0.945，但 post-merge 饱和。**这支持“merge 精度是瓶颈”，不支持“更多 lr/更多步会持续学习”。**
3. **没有终测**：没有 AWM-Unseen `Avg@4`、没有 BFCL v4 Path B 全量、没有 80 步、没有 `a≈8–14`。任何 Arm 1 胜/败、14/18 headline、DAPO+TIS 有效都不成立。
4. **T0/B_exec 不是统一的**：
   - baseline 576：overall fail **67.5%**；`hard_4xx` `rho=0.2429`，CI **[0.1645,0.3183]** → B_exec 过；`dup_noop` `rho=0.1550`，CI **[0.0742,0.2337]** → 不过。
   - screen 704（176-candidate 池的 T0，不是 tuned 30-pool 的训练 T0）：overall **66.8%**；`hard_4xx` `rho=0.1287`，CI **[0.0554,0.2007]** → 不过；`dup_noop` `rho=0.1581`，CI **[0.0852,0.2293]** → 不过；`http_500_app` **49/704 (6.96%)**，fail 83.7%，rho 0.0982 → 5xx 路由风险具体化。
   - 所以 B_exec 是 **pool-dependent**，没有“全过”；dup 仍不稳健。
5. **tuned 的正奖励不一定是学习**：tuned `max_w_delta=3.04e-5` 低于典型 bf16 半 ULP；`kl_0=0.029244` 提示不是冷启动。它的 Step18 `r_task=+0.09375` 可能是父策略/池的结果，不是更新带来的；不能当强基线。
6. **没有真正的 `verl v1 + Ray/TQ` 1-step**：下载的 harness 是 `orchestrator_l4.py`/`train_wave_worker.py` 自定义编排；Gate 5b 的生产集成仍未证据化；AutoDL 仍 No-Go。

---

## 3. 哪些工程结论仍然成立

- **三个 run 完成**：baseline 20/20、tuned 18/18、r2 18/18；无 NaN/OOM；`adapter_config` 均 `r=32, alpha=32`。
- **r2 是唯一干净 Base-W0 的 run**：`kl_0=0.000846`、`ent_0=0.1817`；Step18 `r_task=+0.3046875`、`kept=6/8`、`k3_adj=0.000858`、`pS=0.999980`、`tis=1.43e-4`、`dapo=0.00510`、`ratio_p95=1.02955`、`entropy=0.1618`、`gn=0.0723`。
- **r2 的 LR 确实把 bf16 post-merge 推过 1e-4**：但只是 **1 ULP**，且 Step6 起饱和；C1 必须看 changed fraction/logp，不能只看 max。
- **tuned 的 `dW=3.04e-5` 低于 1e-4**：与 r2 的 1.22e-4 不可直接比（start/父 checkpoint/池/lr 不同）。
- **pool 血缘**：
  - `screened_k4_pool_v2.json`：`total_prompts=288`、`all_pass=76`、`all_fail=177`、`mixed=35`、`mixed_normal=23`、`mixed_boundary=12`、`total_raw_trajs=1280`；**320 candidate × K=4 = 1280 raw；288 unique；35 mixed**；r2 用 shared `mixed_prompts=35`，**不是 fallback**。
  - `screened_k4_pool_arm1.json`：**30** total（25 normal + 5 boundary；2 tool_missing / 2 state_deficient / 1 param_missing；29 mixed；boundary_share=16.7%）；tuned 用 30。
- **代码**：tuned/r2 `rsc_tis_loss.py` 同 SHA `923e1a9c...`；header 写 P0-1/P0-2 FIXED，`dapo_tis` 用 full-vocab `log_p_y`；baseline 源不在 Drive evidence，`log_p_s_y` 仍是报告声明，未核验。
- **T0**：baseline 576 full audit；screen 704 是 176-candidate 池 audit；r2 没有 `t0_audit` 文件；tuned 30-pool 的训练 T0 未在 Drive evidence 中看到。

---

## 4. 实验失败了吗？分三层回答

| 层面 | 结论 | 依据 |
|---|---|---|
| **运行** | **成功** | baseline 20/20、tuned 18/18、r2 18/18；无 NaN/OOM；adapter `r=32, alpha=32` |
| **原定科学目标（DAPO+TIS 强基线 / 与 Arm2b 头对头）** | **失败/无效** | 无干净 Base-W0/同池/同代码/lr 对照；tuned 疑 warm-start；r2 仅 1 ULP；无 eval/80 步/8–14 lag；B_exec pool-dependent |
| **Phase 0 工程诊断** | **部分成功** | 找到 bf16 merge ULP 饱和、tuned warm-start 迹象、T0/5xx、pool 血缘；决定下一步 C1/C2 |

**一句话：运行没失败，科学结论失败了；作为 Phase 0 诊断没有白跑，但未达“强基线/头对头”的验收。**

---

## 5. 现在做什么

1. **停 Colab**：r2 已 18/18；`post_merge` 从 Step6 起饱和，继续步数无意义；若进程还在 final export/sync，等它写完再停。
2. **冻结 evidence**：`metrics.jsonl`/`meta.json`/`latest_lora`/`adapter_config` + SHA；不再跑新长跑。
3. **C1**：对 r2 做 model-level `bf16(W0)` / `fp32(W0+Δ)` / `bf16(W0+Δ)` 的 logp/KL + `changed fraction`；重点验证“1 ULP 台阶”是否带来可测 logp 变化。
4. **C2**：先修 precision path（native LoRA `merge=false` / fp32 master + bf16 rollout / fp16 诊断），**不要再加 lr**。
5. **不做**：不再跑 r2；不做 Arm1 vs Arm2b 头对头；不写 320 final；不把 14/18 或 r2 18/18 当 headline；不租 AutoDL。

---

## 6. Evidence SHA256 (local downloads)

| File | SHA256 |
|---|---|
| baseline/metrics.jsonl | `2f58be3e748a043e8b5a439e4d6ac01d38b1ccb6beb83a044a980dc126fc3bba` |
| baseline/meta.json | `a1a86f44846daa8e4abec8fa543cc18724ccb81cfbd1b4cf8d4bc37eb9d6bc67` |
| baseline/t0_audit_arm1.json | `87ad534a8bcfe48fcb92d7996842015117718e5352edaa820f009b17508eb6b9` |
| baseline/adapter_config.json | `50b12aaa17a0afd68faec69488a7cb420de6eef192fff2464f34f579f522d546` |
| tuned/metrics.jsonl | `7991dd195372081f88d22bf50075923d1cfd7fcdeb42901331e001ea887cf030` |
| tuned/meta.json | `a75e5ebec89dc5cdd8cf232260eeb057a0331c88b00e298036696a3f7e85f23b` |
| tuned/t0_audit_k4_704.json | `38e5e51227b8db6d9b47357b4c22cb5fb11d17be85f6b65c0613016464a707a5` |
| tuned/screened_k4_pool_arm1.json | `8dd1e8fd1ddf882f7d12f672faa45faab012970e053270cc5dcd9b922d3bfbd9` |
| tuned/adapter_config.json | `521bbe7953935179500ead8fb7d4e8c182d3d833a51e03be2d63b067c1b81c75` |
| r2/metrics.jsonl | `999d6921cd6b1cab07160efeedcf07dc0deee9bd77c36cc7dec3616635f6fb5f` |
| r2/meta.json | `6acbf7d4b38e0d2b41225b5acd12cd8ee412794731256bfad96ad41f4a310207` |
| r2/adapter_config.json | `8ae084aea7414a1a19a3e01f077023a97a10e808bc430a959f279a19532bb803` |
| harness/rsc_tis_loss_tuned.py | `923e1a9c9594f74e3f1f9932304a42a9dd774e909d089a463835e2a4087895b1` |
| harness/rsc_tis_loss_r2.py | `923e1a9c9594f74e3f1f9932304a42a9dd774e909d089a463835e2a4087895b1` |
| screened_k4_pool_v2.json (Arm2b evidence) | `37834fd5e0bf56af1289a28232068bae1ce76d37d5bc57b89d57a1218b0b9b9a` |
