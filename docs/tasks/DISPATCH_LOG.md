# DISPATCH_LOG — 现行子代理 / Worker 状态

> Owner: **anti** | Last Updated: 2026-12-15  
> 历史完整指派流水已归档：[docs/archive/2026-12-15/DISPATCH_LOG_history_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/archive/2026-12-15/DISPATCH_LOG_history_2026-12-15.md)。

---

## 当前轨状态

| 轨 | Worker / 载体 | 状态 | 现行产物与入口 |
| :--- | :--- | :---: | :--- |
| Gate 5b P0 修复（anti + DS） | 本窗本地 CPU 收口 | **completed (local)** | Code commit `9b7fed6`；[gate5b_p0_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate5b_p0_2026-12-15.md)、[CHANGESET-gate5b.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/CHANGESET-gate5b.md)、`tests/ds_audit/test_p0_blockers.py`；113 passed |
| 并行 Base 基线评测轨 | `ctx_7d408f13e371` / `task_138ed74bd07d`（`colab-mcp-2`） | **completed (disclosed limits; L4 released)** | `baseline_eval_base_w0`：AWM-Unseen Avg@4 + BFCL v4 Path B Run 1 完成；BFCL Runs 2–3 豁免已披露；证据 [BASELINE/STATUS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/BASELINE/STATUS.md) / [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md) |
| Stage A / Stage B GPU 轨 | 待非 `colab-mcp-2` 1×GPU 与 AutoDL 4×4090 | **pending (No-Go)** | 需 clean HEAD 重新上传 bundle、官方 OpenEnv live pre-flight、`verl_gate5b_1step`、`verl_movement_gate_3step`、Stage B 1-step + 10-step 后再签收 |

---

## 现行操作约束

- 不再启动 custom orchestrator；AutoDL 80 步矩阵在 4 项 GO 门禁全绿前保持 **NO-GO**。
- 本地 0 GPU-h 测试结果只算工程验证，不替代真 GPU / 官方 `OpenEnv@be4c714` / 真 `verl@9cd40aa` 证据。
- 任何分数/指标引用必须附 `path + SHA256`；实时状态只查 [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md)。
