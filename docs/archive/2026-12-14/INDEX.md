> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/INDEX.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# DS impl_notes Index

> Owner：DS。anti 只读。  
> 作用：一眼看清每个任务的 TASK / PLAN / CHANGESET / REVIEW 状态。

| Task | TASK (anti) | PLAN (DS) | CHANGESET (DS) | REVIEW (anti) | 状态 |
|---|---|---|---|---|---|
| Gate 5b | `TASK-gate5b.md`（已有 v2.1 + 19:05 correction addendum） | `PLAN-gate5b.md`（草稿，待重写） | 待写 | 待写；binding review `REVIEW-flagship-direction-2026-12-14.md` | **Phase 0 / C1–C6 in progress；真 `verl v1+Ray/TQ` 1-step 未补** |
| 10 步 step-time | 待写 | 待写 | 待写 | 待写 | 未开始 |
| SFT / Arm 0 | 待写 | 待写 | 待写 | 待写 | 未开始 |
| K=4 筛题（320/2,000） | 待写 | 待写 | 待写 | 待写 | 未开始；r2 实际 `pool=35` |
| 80 步矩阵 | 待写 | 待写 | 待写 | 待写 | **No-Go** |
| 方向纠正 / 接管 | — | `CORRECTION-2026-12-14.md`、`TAKEOVER-2026-12-14.md`、`COLAB_HARNESS_PULL.md` | — | `REVIEW-flagship-direction-2026-12-14.md` + `REVIEW-strict-audit-2026-12-14.md` + `REVIEW-doc-consistency-2026-12-14.md`（binding） | **C1 movement probe 待执行；bf16 冻结仍是主假设** |
| bf16 merge 预检 | — | `scripts/bf16_merge_ulp_probe.py` + `tests/ds_audit/test_bf16_merge_ulp.py` | — | 本机结果 `docs/audit/bf16_merge_ulp_2026-12-14.json` | **7/7 tests pass；changed ~1–5% @2.4e-5（低于 5% gate）** |

## 规则

- `TASK` 由 anti 写，DS 不写 `docs/tasks/`。
- `PLAN`/`CHANGESET` 由 DS 写，anti 只读。
- `REVIEW` 由 anti 写，DS 不写 `docs/reviews/` 的最终裁决。
- 每个任务完成后，DS 更新本表状态；anti 在 `REVIEW` 里给 verdict。
