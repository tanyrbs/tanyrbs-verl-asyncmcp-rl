# ARM2B_RSC_TIS — Evidence Index

> Owner: **anti**  
> Last Updated: 2026-12-15  
> Rule: 完整 SHA256 与文件清单统一维护于 [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md)；完整数值分析见 [PHASE0_FINDINGS_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/PHASE0_FINDINGS_2026-12-14.md)。

---

## 1. 原始证据指针（原位保留，绝不删）

| evidence_id | 本地根目录 / 核心文件 | 对应清单 |
| :--- | :--- | :--- |
| `EV-ARM2B-V1` | [docs/impl_notes/runs/arm2b/evidence/arm2b_rsc_gvpo_l4_long/](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/arm2b_rsc_gvpo_l4_long)（`metrics.jsonl`, `meta.json`, `t0_audit_wave0.json`） | `EVIDENCE_MANIFEST.md` §3 |
| `EV-ARM2B-V2` | [docs/impl_notes/runs/arm2b/evidence/arm2b_rsc_gvpo_l4_v2/](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/arm2b_rsc_gvpo_l4_v2)（`metrics.jsonl`, `meta.json`, `LATEST`, `orch_state.json`） | `EVIDENCE_MANIFEST.md` §3 |
| `EV-ARM2B-V2CONT` | [docs/impl_notes/runs/arm2b/evidence/arm2b_rsc_gvpo_v2_cont/](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/arm2b_rsc_gvpo_v2_cont)（`metrics.jsonl`, `meta.json`, `prior_metrics_1_14.jsonl`, `LATEST`, `orch_state.json`） | `EVIDENCE_MANIFEST.md` §3 |
| `EV-POOL-V2-35` | [screened_k4_pool_v2.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/arm2b_rsc_gvpo_v2_cont/screened_k4_pool_v2.json)（`POOL-K4-V2-35`） | `POOL_REGISTRY.md` |
| `EV-ARM2B-T0-1121` | [t0_audit_k4_n640.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/arm2b_rsc_gvpo_v2_cont/t0_audit_k4_n640.json) | `EVIDENCE_MANIFEST.md` §3 |
| `EV-DRIVE-MIRROR` | [drive_mirror/MANIFEST.sha256](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/drive_mirror/MANIFEST.sha256) + [drive_download_log.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/drive_download_log.json) | `EVIDENCE_MANIFEST.md` §1 |
| `EV-LOCAL-PROBES` | [EXP-2026-12-14-async-drift-sweep.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/EXP-2026-12-14-async-drift-sweep.md)、[bf16_merge_ulp_2026-12-14.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/bf16_merge_ulp_2026-12-14.json) | `EVIDENCE_MANIFEST.md` §2 |
| `EV-GATE5B-LOCAL-E2E` | [gate5b_local_e2e/evidence/](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/gate5b_local_e2e/evidence)（`e2e_report.json`, `trajectories.jsonl`, `MANIFEST.sha256`） | `EVIDENCE_MANIFEST.md` §2（R1 本地真实 TCP HTTP+SQLite E2E；`local_http_sqlite_harness_not_official_openenv`，非官方 OpenEnv） |

---

## 2. 关联结论台账（详见 `CLAIM_LEDGER`）

- **已验证（`verified`）**：`CLM-002`、`CLM-004`、`CLM-005`、`CLM-007`、`CLM-008`、`CLM-010`、`CLM-012`、`CLM-017`、`CLM-018`
- **待验证（`provisional`）**：`CLM-016`（bf16 merge 对真实模型 logp/KL 的影响待真 `verl` movement gate 验证）
- **已作废（`invalidated`）**：`CLM-003`、`CLM-006`、`CLM-009`、`CLM-011`、`CLM-014`、`CLM-019`、`CLM-020`

---

## 3. 尚未补齐的证据缺口

1. 本地 0 GPU-h 工程收口已完成（M0b–M6；含 `EV-GATE5B-LOCAL-E2E` 本地 E2E），但 `EV-DRIVE-UPLOAD-001` 真实上行、真 `verl v1 + Ray + TQ` 1-step 运行日志/退出码/`agent_loop_tq.py:231` 与 `failure_keys` 实证仍待 Stage A；官方 `OpenEnv@be4c714` live pre-flight 尚未执行；
2. 真 `verl v1` 3-step movement gate（含 10×/100× 阳性对照）输出 JSON；
3. 生产池 `POOL-PROD-2000` 实际构建/冻结（M4 builder 已交付，池仍 `PENDING`）与 `AWM-Unseen` / `BFCL v4` Path B 评测分数。
