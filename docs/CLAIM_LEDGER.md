# CLAIM_LEDGER — 全仓结论有效性台账

> Owner: **anti**  
> Last Updated: 2026-12-14  
> Status Enum: `verified | provisional | invalidated`  
> Rule: 任何对外汇报、门禁放行或简历口径只能引用 `verified` 项；`invalidated` 项严禁再在现行文档中复述。

---

## 结论账本

| claim_id | run_id | claim | status | evidence(path+sha256) | owner | date |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: |
| `CLM-001` | `baseline_eval_base_w0` | 前置 Gate 1–4 / 5a / 6 / 7 已通过（多轮 topk 补丁、vLLM 0.35.0 LoRA+logprobs、8K 11.98 GiB 显存、奖励对抗、filter_groups、BFCL Path B 冒烟、AWM-Unseen 80 环境/250 题零重叠冻结） | `verified` | `docs/audit/DS_review_results.md` (`e459d706...`) + `gate4..7`（详见 `EV-GATES-1TO7`） | anti | 2026-12-14 |
| `CLM-002` | `gate5b_colab_component_smoke` | Gate 5b-Colab 4 项组件级冒烟 + 2-step 自定义 MCP 冒烟通过（`GVPO-TACA` 单测、`RSC+TIS` 零漂移 `8.09e-9`、vLLM 64 槽零重复 `support_complete=1.0`、1-step merge 导出） | `verified` | `docs/impl_notes/runs/arm2b/evidence/drive_mirror/colab_validation/gate5b_colab/gate5b_colab_report.json` (`59e733f2...`) | anti | 2026-12-14 |
| `CLM-003` | `verl_gate5b_1step` | “Gate 5b-Colab 整体已通过” | `invalidated` | `docs/reviews/REVIEW-strict-audit-2026-12-14.md` §6（真 `verl v1 + Ray + TQ` 1-step 与 `failure_keys` 未执行） | anti | 2026-12-14 |
| `CLM-004` | `arm2b_rsc_gvpo_l4_long` / `l4_v2` / `v2_cont` | Arm 2b 实际存在三条 run：v1 9 行、v2 14 行（`global_step=12`）、v2_cont 27 行（`global_step=27`）；21 行只是中间快照，`27 = 12 共享父行 + 15 新行`（行级分解更正见 `CLM-022`），`prior_metrics_1_14` 与 v2 同 SHA | `verified` | `arm2b_rsc_gvpo_l4_v2/metrics.jsonl` (`bf056ede...`) == `v2_cont/prior_metrics_1_14.jsonl` (`bf056ede...`); `v2_cont/metrics.jsonl` (`881895c9...`) | anti | 2026-12-14 |
| `CLM-005` | `arm2b_rsc_gvpo_v2_cont` | `v2_cont` 不是全程冻结：`k3_kl_adj` 在 10 个 step > 0（Steps 8,12,13,15,19,21,22,23,25,26），峰值 `0.027239`（Step 25）；Step 16–18 为 0 只是局部段 | `verified` | `docs/impl_notes/runs/arm2b/evidence/arm2b_rsc_gvpo_v2_cont/metrics.jsonl` (`881895c9...`) | anti | 2026-12-14 |
| `CLM-006` | `arm2b_rsc_gvpo_v2_cont` | “`v2_cont` 整个 run 完全被 bf16 merge 冻结” | `invalidated` | 被 `CLM-005`（`metrics.jsonl` `881895c9...`）推翻；部分 step 存在 bf16 量化损失仍为待 `C1` 验证的 `provisional` 假设 | anti | 2026-12-14 |
| `CLM-007` | `arm2b_rsc_gvpo_v2_cont` | `v2_cont` 含 6 个 skipped 步（Steps 2,4,7,9,10,11）与 20 条 5xx（全部 dropped）；剔除 skipped 后 active 21 行 `r_task=-0.1356`、`kept=4.762/8`、`k3_adj mean=0.002184` | `verified` | `docs/impl_notes/runs/arm2b/evidence/arm2b_rsc_gvpo_v2_cont/metrics.jsonl` (`881895c9...`) | anti | 2026-12-14 |
| `CLM-008` | `arm2b_rsc_gvpo_v2_cont` / `ds_arm1_dapo_tuned_r2_l4` | `POOL-K4-V2-35`（`screened_k4_pool_v2.json`）是 35 条最终筛后池（320 候选 × K=4 → 35 mixed），Arm 2b `v2_cont` 与 Arm 1 `r2` 同 SHA `37834fd5...` | `verified` | `docs/impl_notes/runs/arm2b/evidence/arm2b_rsc_gvpo_v2_cont/screened_k4_pool_v2.json` (`37834fd5...`) | anti | 2026-12-14 |
| `CLM-009` | `ds_arm1_dapo_tuned_r2_l4` | “Arm 1 r2 的 pool=35 是 320 池同步失败/fallback” | `invalidated` | 被 `CLM-008`（`screened_k4_pool_v2.json` `37834fd5...`）推翻 | anti | 2026-12-14 |
| `CLM-010` | `arm2b_rsc_gvpo_v2_cont` | T0 `n=1,121` 大样本审计下 `hard_4xx` `rho=0.1043`、`dup_noop` `rho=0.0661`，全部事件 `<0.15`，`recommend_include_in_B_exec=false` | `verified` | `docs/impl_notes/runs/arm2b/evidence/arm2b_rsc_gvpo_v2_cont/t0_audit_k4_n640.json` (`cbee8b83...`) | anti | 2026-12-14 |
| `CLM-011` | `arm2b_rsc_gvpo_l4_long` | “192 条样本已证实 `hard_4xx`（0.225）与 `dup_noop`（0.156）通过 `B_exec` 门槛” | `invalidated` | 被 `CLM-010`（`t0_audit_k4_n640.json` `cbee8b83...`）与 `t0_audit_k4_704.json` (`38e5e512...`) 推翻，系小样本噪声且 pool-dependent | anti | 2026-12-14 |
| `CLM-012` | Phase 0 全部 custom runs | Phase 0 六条 run 的 `staleness_age` 均为 `0–5`，未进入合同目标的 `a ≈ 8–14` | `verified` | 全部 6 份 `metrics.jsonl`（`EV-ARM2B-V1/V2/V2CONT` + `EV-ARM1-BASE/TUNED/R2`） | anti | 2026-12-14 |
| `CLM-013` | `ds_arm1_dapo_tis_l4` | “Steps 10–20（`policy_version >= 6`）进入真 off-policy 滞后区” | `invalidated` | `steps_per_wave=3, lag_waves=2` 每波重置 lag 至 `3–5`，详见 `CLM-012` | anti | 2026-12-14 |
| `CLM-014` | `arm2b_rsc_gvpo_v2_cont` vs `ds_arm1_dapo_tuned_r2_l4` | “Phase 0 可做 Arm 2b vs Arm 1 头对头算法胜负或证明 `RSC+TIS` 异步稳定” | `invalidated` | `v2_cont` 为 continuation、`r2` 为 Base W0，lr/代码不同，lag 仅 0–5，无 AWM/BFCL 终测（`REVIEW-strict-audit` F2/F3/F4） | anti | 2026-12-14 |
| `CLM-015` | `ds_arm1_dapo_tuned_r2_l4` | Arm 1 `r2`（Base W0, `lr=8e-5`）完成 18/18 步，但 `post_merge_max_w_delta` 从 Step 6 起饱和于 `1.220703125e-4`（1 个 bf16 ULP） | `verified` | `docs/impl_notes/runs/arm1/evidence/r2/meta.json` (`6acbf7d4...`) + `metrics.jsonl` (`999d6921...`) | anti | 2026-12-14 |
| `CLM-016` | `bf16_merge_ulp_probe` | 合成权重级探针证实 `Δ=2.4e-5` 下 bf16 合并丢弃 90%–99% 更新（`changed_frac` 0.99%–9.79%）；但真实模型级 logp/KL 影响仍待真 `verl` movement gate 验证 | `provisional` | `docs/audit/bf16_merge_ulp_2026-12-14.json` (`d295abc6...`)；模型级 C1 尚未产出 JSON | anti | 2026-12-14 |
| `CLM-017` | `EXP-2026-12-14-async-drift-sweep` | 精确期望合成扫描证实 WTC 在高滞后下常数优势漂移 `≤1e-16`、`TIS cap=2.0` 降方差 3–4×、低熵工具词 top-63 支撑质量 `p(S)≥0.996` | `verified` | `docs/audit/exp_async_drift_2026-12-14.json` (`337ac675...`) + `EXP-2026-12-14-async-drift-sweep.md` (`3d0902fc...`) | anti | 2026-12-14 |
| `CLM-018` | `EV-DRIVE-MIRROR` / `EV-FROZEN-CSV` | Drive 镜像已拉取 `166 files / 3.93 MiB`（清 7 个 `.pyc` 后有效 `159 files`）、跳过 `38 files / 12.43 GiB` 大二进制；冻结 `awm_unseen_250.csv` 与 `awm_train_candidates.csv` SHA256 校验通过 | `verified` | `drive_download_log.json` (`144d2f99...`) + `drive_mirror/MANIFEST.sha256` (`0d400eb3...`) + `data/frozen/EXPECTED_SHA256.txt` | anti | 2026-12-14 |
| `CLM-019` | `arm2b_rsc_gvpo_l4_long` / `ds_arm1_dapo_tis_l4` | “未筛题 Track A 退化率统一为 77.8%”且“`bnd_pass` 是训练学习信号” | `invalidated` | 混入 25% boundary 结构性 0 方差；Arm 2b v1 Track A 为 70.4%（overall 77.8%），Arm 1 Track A 为 77.8%（overall 83.3%）；全合规/全违规 boundary 组被 `filter_groups` 丢弃无梯度 | anti | 2026-12-14 |
| `CLM-020` | `autodl_arm2b_80step` | “满足 AutoDL 80 步开跑条件（GO）” | `invalidated` | 四项 GO 门禁 0/4 满足；真 `verl v1` 1-step、3-step movement gate、Base eval、AutoDL 5b/10 步步时均未完成，**仍为 No-Go** | anti | 2026-12-14 |
| `CLM-021` | `ds_arm1_dapo_tuned_r2_l4` | r2 Steps 6/9 的 `k3_kl_raw=43.12/11.47` 为样本级 k3 估计器单 token 离群放大（同期精确支撑 KL `d_kl_rev_in` 仅 `0.0046/0.0059`、`ratio_p95=1.019/1.034`、`tis_clip_rate≈0.001`），非真实策略漂移；`stop_triggered=False` 符合止损规则「Step 10 后连续 3 步触发」的合同口径，非熔断未接线。**结论：custom harness 的 `k3_kl_raw` 单独不可作 movement/漂移证据，movement 判定一律以权重空间 `changed_frac` + 10×/100× 阳性对照 movement gate 为准（`DEC-002`/`DEC-003`）** | `verified` | `docs/impl_notes/runs/arm1/evidence/r2/metrics.jsonl` (`999d6921...`) + `r2/meta.json` (`6acbf7d4...`) | anti | 2026-12-14 |
| `CLM-022` | `arm2b_rsc_gvpo_l4_v2` / `v2_cont` | `v2_cont` 27 行 = 与 v2 行 1–12 逐字段一致的 **12 共享父行** + **15 条新 Patch-A 行**（行 13–27，`patch_a=true`）；v2 自身行 13–14（旧配置、`policy_version=9`）未进入 v2_cont；旧表述「27 = 14 + 13」仅总数巧合、行级不成立 | `verified` | 逐行比对 `arm2b_rsc_gvpo_l4_v2/metrics.jsonl` (`bf056ede...`) 与 `arm2b_rsc_gvpo_v2_cont/metrics.jsonl` (`881895c9...`)（本仓库文件） | anti | 2026-12-14 |
