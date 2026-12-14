# BASELINE — Evidence Index

> Owner: **anti**  
> Last Updated: 2026-12-14  
> Rule: 完整 SHA256 与字节数见 [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md) §2。

---

## 1. 已验证原始证据（原位保留，绝不删）

| evidence_id | 本地文件 | 证明内容 |
| :--- | :--- | :--- |
| `EV-GATES-1TO7` | [environment.lock](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/environment.lock)、[step1_source_audit.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/step1_source_audit.md)、[DS_review_results.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/DS_review_results.md) | Commit/依赖锁、源码行号与 Gate 1–4 / 5a / 6 / 7 实测总表（`CLM-001`） |
| `EV-GATES-1TO7` | [gate4_reward_adversarial.txt](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate4_reward_adversarial.txt)、[gate5_filter_groups.txt](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate5_filter_groups.txt)、[gate6_bfcl_smoke.txt](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate6_bfcl_smoke.txt)、[gate7_awm_unseen_audit.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate7_awm_unseen_audit.json) | Gate 4/5a/6/7 原始日志与零重叠审计 JSON |
| `EV-GATE5B-SMOKE` | [gate5b_colab.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate5b_colab.md) + [gate5b_colab_report.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/drive_mirror/colab_validation/gate5b_colab/gate5b_colab_report.json) | Gate 5b-Colab 4 项组件级冒烟实测（`CLM-002`） |
| `EV-FROZEN-CSV` | `drive_mirror/artifacts/{awm_unseen_250.csv, awm_train_candidates.csv}` + [EXPECTED_SHA256.txt](file:///D:/00_project/AsyncMCP-RL-v2/data/frozen/EXPECTED_SHA256.txt) | 冻结数据 SHA 验签通过（`CLM-018`） |
| `EV-LOCAL-PROBES` | [EXP-2026-12-14-async-drift-sweep.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/EXP-2026-12-14-async-drift-sweep.md) + [exp_async_drift_2026-12-14.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/exp_async_drift_2026-12-14.json) + [bf16_merge_ulp_2026-12-14.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/bf16_merge_ulp_2026-12-14.json) | 精确期望漂移扫描（`CLM-017`）与合成权重级 ULP 探针（`CLM-016`） |

---

## 2. 缺失证据（待执行）

- Base `Qwen3-4B` 在 `POOL-AWM-UNSEEN-250` 上的 `Avg@4` 全量分数 JSON；
- Base `Qwen3-4B` 在 `BFCL v4` Path B 离线全集（`≥32K`）的 3 次均值分数 JSON（注意：Gate 6 仅跑了 `1/15` smoke，严禁写进简历或当基线分）。
