# BASELINE — Run Card（Base `Qwen3-4B-Instruct-2507` / 前置 Gate 1–7）

> Owner: **anti** | Last Updated: 2026-12-15  
> SSOT Links: [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) | [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) | [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md) | [STATUS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/BASELINE/STATUS.md)

---

## 1. 定位

- 前置门禁（Gate 1–4 / 5a / 6 / 7）已通过（`CLM-001`），严禁重跑。
- `baseline_eval_base_w0` 提供 Base 评测基线分母（`POOL-AWM-UNSEEN-250` + BFCL v4 Path B），与 Gate 5b 训练/工程门禁相互独立。

## 2. 运行注册（只查 `RUN_REGISTRY`）

| run_id | 内容 | Pool ID | Evidence ID | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| `gate5b_colab_component_smoke` | 4 项组件冒烟 + 2-step 自定义 MCP 冒烟 | — | `EV-GATE5B-SMOKE` | `completed`（仅组件级） |
| `baseline_eval_base_w0` | Base `Qwen3-4B` AWM-Unseen Avg@4 + BFCL v4 Path B Run 1 | `POOL-AWM-UNSEEN-250` | `EV-BASELINE-EVAL-W0` | `completed`（BFCL Runs 2–3 豁免已披露；L4 released） |
