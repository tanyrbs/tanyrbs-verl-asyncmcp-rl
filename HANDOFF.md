# HANDOFF — AsyncMCP-RL-v2（跨窗口接力棒）

> Owner: **anti** | Updated: 2026-12-15 | 新窗口只读 5 份：[00_THESIS](file:///D:/00_project/AsyncMCP-RL-v2/docs/00_THESIS.md) + [01_CONTRACT](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) + [02_GOVERNANCE](file:///D:/00_project/AsyncMCP-RL-v2/docs/02_GOVERNANCE.md) + [RUN_REGISTRY](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) + 目标实验目录。

---

## 当前状态（只保留现行事实）

1. **Gate 5b P0 工程修复已落地（code commit `9b7fed6`）**：官方 AWM infra/verifier 分类、`tool_missing` server→client 一致性、官方 SQLite/tempdir `/dev/shm` 绑定与 `verify_and_close` 清理、Stage B 真实遥测 producer（4-GPU NCCL/权重广播 probe + 真实 verl/vLLM 日志解析 + 10-step async overlay）均已收口；本地 `113 passed`、`PATCH_APPLY_CHECK: PASS_VERL_9CD40AA`、bundle dry-run 通过；详见 [gate5b_p0_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate5b_p0_2026-12-15.md) 与 [CHANGESET-gate5b.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/CHANGESET-gate5b.md)。
2. **Base 基线评测 `baseline_eval_base_w0` 已完成（`CLM-025`）**：AWM-Unseen Avg@4 + BFCL v4 Path B Run 1 完成；BFCL Runs 2–3 因 L4 12h 上限豁免并披露（非 3 次均值）；本地证据镜像 238/238 条目验签通过（MANIFEST SHA `78012adc...`）；L4 已释放。证据见 [BASELINE/STATUS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/BASELINE/STATUS.md)。
3. **仍缺真实 GPU / 官方 OpenEnv 证据（P0-5）**：本地无 GPU、无官方 `OpenEnv@be4c714` + `awm_data`；Stage A 1-step / 3-step movement、官方 `awm_env_server` live pre-flight、Stage B 与 10 步真实步时门禁仍未执行。`POOL-PROD-2000` 仍 `PENDING`；AutoDL 80 步矩阵仍 **NO-GO**（0/4 GO gates）。

---

## 下一步（严格顺序）

1. 从 clean HEAD 按 `DEC-009` 重新封装上传最新 bundle（`scripts/drive_upload_bundle.py --bundle gate5b`），在非 `colab-mcp-2` 的 1×GPU 完成 `sha256sum -c MANIFEST.sha256` + `validate_verl_patch.py`；
2. 在 Colab 启动真实 `awm_env_server.py`（官方 `OpenEnv@be4c714` + `awm_data`，`TMPDIR=/dev/shm`）跑 `verify_openenv_e2e_1task.py --mode live_openenv`，再跑 `verl_gate5b_1step` 与 `verl_movement_gate_3step`；
3. 门禁全绿后构建 `POOL-PROD-2000` 与 `Arm 0 (SFT)`，再到 AutoDL 4×4090 跑 Stage B 1-step + 10-step 并签收 `docs/audit/gate5b.md`；未签收前禁止 80 步矩阵。

---

## 不要做

- 不要续跑/新建任何 custom orchestrator；
- 不要在 GO 门全绿前租 AutoDL 或启动 80 步矩阵；
- 不要把本地 0 GPU-h 结果或 BFCL 单次 Run 1 当成真 GPU 通过 / 合同 3 次均值；
- 不要在 `HANDOFF`/`README`/`TASK` 复制实时实验数字或新建 prompt 文档。

---

## 权威入口

- Gate 5b 现行审计：[gate5b_p0_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate5b_p0_2026-12-15.md)
- 总表：[RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) | [CLAIM_LEDGER.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/CLAIM_LEDGER.md) | [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md) | [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md)
- 数据池：[POOL_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/POOL_REGISTRY.md)
- 历史归档：`docs/archive/2026-12-14/`、`docs/archive/2026-12-15/`（只读）
- 文档地图：[DOC_MAP.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DOC_MAP.md)
