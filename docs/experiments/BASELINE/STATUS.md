# BASELINE — Current Status

> Owner: **anti** | Last Updated: 2026-12-15  
> Overall State: **`PREREQ_GATES_PASSED / BASE_EVAL_COMPLETED_WITH_DISCLOSURE`**  
> 历史交互流水已归档：[docs/archive/2026-12-15/BASELINE_STATUS_history_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/archive/2026-12-15/BASELINE_STATUS_history_2026-12-15.md)。

---

## 1. 已完成

- **前置门禁**：Gate 1–4 / 5a / 6 / 7 通过（`CLM-001`）；Gate 5b-Colab 组件冒烟通过（`CLM-002`，不代表 Gate 5b 整体通过）；冻结 CSV 已落盘验签（`CLM-018`）。
- **`baseline_eval_base_w0`（Base `Qwen3-4B-Instruct-2507`，Colab 1×L4，0 AutoDL）已完成**：
  - AWM-Unseen `POOL-AWM-UNSEEN-250`：250 题 / 1,000 轨迹 Avg@4 完成，strict `0.2160`、valid-only `0.216867`（4 条 `judge_error` 已单独记账）；`/dev/shm` 零泄漏；
  - BFCL v4 Path B（`max-model-len=49152`，禁 `--tool-call-parser`）：Run 1 全 20 类 4,906 题完成（全部 66.55%；Multi-Turn 21.75%；Hallucination 82.83%；Memory 18.06%）；
  - 偏差已披露：受 L4 12h 会话上限限制未跑 BFCL Runs 2–3（仅 Run 1，未冒充 3 次均值）；11 题因对话中途超过 49,152 输出空结果并按错误计入分母；
  - 证据：本地镜像 `docs/impl_notes/runs/baseline/evidence/drive_snapshot/` 238/238 条目验签通过（`LOCAL_VERIFY_2026-12-15.md`；Drive `MANIFEST.sha256` SHA `78012adc...`）；报告 [REPORT-base-eval.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/baseline/REPORT-base-eval.md)，本地处置见 [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md)；
  - L4 已释放（vLLM / 同步环已停，无训练在跑）。

## 2. 现行边界

- Base 结果只作基线分母；不得把 BFCL 单次 Run 1 当成合同 §4 的 3 次均值。
- `POOL-PROD-2000` 仍 **PENDING**；`Arm 0 (SFT)` 门禁、Stage A 1-step / 3-step 与 Stage B 仍未完成；AutoDL 80 步矩阵维持 **NO-GO**（见 [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md)）。
