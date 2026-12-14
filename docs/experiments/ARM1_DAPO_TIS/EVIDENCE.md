# ARM1_DAPO_TIS — Evidence Index

> Owner: **anti**  
> Last Updated: 2026-12-15  
> Rule: 完整 SHA256 清单见 [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md) §4；跨臂分析见 [PHASE0_FINDINGS_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/PHASE0_FINDINGS_2026-12-14.md)。

---

## 1. 原始证据指针（14 文件原位保留，绝不删）

| evidence_id | 本地目录 / 核心文件 | 对应清单 |
| :--- | :--- | :--- |
| `EV-ARM1-BASE` | [docs/impl_notes/runs/arm1/evidence/baseline/](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm1/evidence/baseline)（`metrics.jsonl`, `meta.json`, `t0_audit_arm1.json`, `adapter_config.json`） | `EVIDENCE_MANIFEST.md` §4 |
| `EV-ARM1-TUNED` | [docs/impl_notes/runs/arm1/evidence/tuned/](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm1/evidence/tuned)（`metrics.jsonl`, `meta.json`, `t0_audit_k4_704.json`, `adapter_config.json`） | `EVIDENCE_MANIFEST.md` §4 |
| `EV-POOL-ARM1-30` | [screened_k4_pool_arm1.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm1/evidence/tuned/screened_k4_pool_arm1.json)（`POOL-K4-ARM1-30`） | `POOL_REGISTRY.md` |
| `EV-ARM1-R2` | [docs/impl_notes/runs/arm1/evidence/r2/](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm1/evidence/r2)（`metrics.jsonl`, `meta.json`, `adapter_config.json`；使用共享池 `EV-POOL-V2-35`） | `EVIDENCE_MANIFEST.md` §4 |
| `EV-ARM1-HARNESS` | [docs/impl_notes/runs/arm1/evidence/harness/](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm1/evidence/harness)（`rsc_tis_loss_tuned.py`, `rsc_tis_loss_r2.py` 同 SHA） | `EVIDENCE_MANIFEST.md` §4 |

---

## 2. 关键原始发现与关联结论（详见 `CLAIM_LEDGER`）

- **已验证（`verified`）**：`CLM-008`（r2 共享 `POOL-K4-V2-35` 同 SHA）、`CLM-012`（全三条 lag 均 0–5）、`CLM-015`（r2 `post_merge_max_w_delta` 从 Step 6 起饱和 1 bf16 ULP）、`CLM-021`（r2 Step 6/9 `k3_kl_raw=43.12/11.47` 为样本级 k3 估计器单 token 离群放大而非真实策略漂移，精确支撑 KL `d_kl_rev_in` 仅 `0.0046/0.0059`；`k3_kl_raw` 单独不得作 movement/漂移证据）。
- **已作废（`invalidated`）**：`CLM-009`（35=fallback）、`CLM-013`（Steps 10–20 真 off-policy）、`CLM-014`（与 Arm 2b 头对头）、`CLM-019`（无分母 77.8% / `bnd_pass` 信号）。
- **T0 交叉证据**：`t0_audit_k4_704.json`（`EV-ARM1-TUNED`）中 `hard_4xx` 不通过 `B_exec` 门槛且捕获 `http_500_app` 49/704，支持 `DEC-006` 暂缓 `B_exec` 准入与真 `verl` 5xx `failure_keys` 强校验。
