# BASELINE — Evidence Index

> Owner: **anti** | Last Updated: 2026-12-15  
> 完整 SHA256 与字节数见 [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md) §2/§5。

---

## 1. 已验证原始证据（原位保留）

| evidence_id | 本地文件 | 证明内容 |
| :--- | :--- | :--- |
| `EV-GATES-1TO7` | [environment.lock](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/environment.lock)、[step1_source_audit.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/step1_source_audit.md)、[DS_review_results.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/DS_review_results.md)、`gate4..7` 原始日志 | Commit/依赖锁、源码行号与 Gate 1–4 / 5a / 6 / 7 实测（`CLM-001`） |
| `EV-GATE5B-SMOKE` | [gate5b_colab.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate5b_colab.md) + `docs/impl_notes/runs/arm2b/evidence/drive_mirror/colab_validation/gate5b_colab/gate5b_colab_report.json` | Gate 5b-Colab 4 项组件级冒烟（`CLM-002`） |
| `EV-FROZEN-CSV` | `data/frozen/{awm_unseen_250.csv, awm_train_candidates.csv}` + [EXPECTED_SHA256.txt](file:///D:/00_project/AsyncMCP-RL-v2/data/frozen/EXPECTED_SHA256.txt) | 冻结数据 SHA 验签通过（`CLM-018`/`CLM-024`） |
| `EV-LOCAL-PROBES` | [EXP-2026-12-14-async-drift-sweep.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/EXP-2026-12-14-async-drift-sweep.md) + `exp_async_drift_2026-12-14.json` + `bf16_merge_ulp_2026-12-14.json` | 漂移扫描（`CLM-017`）与 ULP 探针（`CLM-016`） |
| `EV-BASELINE-EVAL-W0` | `docs/impl_notes/runs/baseline/evidence/drive_snapshot/MANIFEST.sha256`（SHA `78012adc...`）+ `LOCAL_VERIFY_2026-12-15.md` + `awm_recompute_verifier_errors.json` + [REPORT-base-eval.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/baseline/REPORT-base-eval.md) | Base `Qwen3-4B` AWM-Unseen Avg@4 + BFCL v4 Path B Run 1 完整证据（238/238 本地验签；BFCL Runs 2–3 豁免已披露，`CLM-025`） |

## 2. 缺失/未完成证据

- BFCL v4 Path B Runs 2–3（合同 §4 的 3 次均值口径；当前仅 Run 1，已按实际披露）；
- 真 `verl@9cd40aa` Stage A / Stage B 与官方 `OpenEnv@be4c714` HTTP 包装 live pre-flight 证据（见 [gate5b_p0_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate5b_p0_2026-12-15.md) §4）。
