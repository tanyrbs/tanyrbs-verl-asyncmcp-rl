# BASELINE — Run Card（Base `Qwen3-4B-Instruct-2507` 与前置 Gate 1–7）

> Owner: **anti**  
> Last Updated: 2026-12-15  
> SSOT Links: [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) | [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) | [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md)

---

## 1. 定位

1. **前置工程门禁基线（Gate 1–4 / 5a / 6 / 7）**：已全部验收通过（`CLM-001`），严禁重跑。
2. **Base 模型终测基线（`baseline_eval_base_w0`）**：在 `POOL-AWM-UNSEEN-250` 上跑 `Avg@4` 与 `BFCL v4` Path B 离线确定性全集（`≥32K`），为后续所有真 `verl` RL 臂提供不可缺失的分母参照。

---

## 2. 关联 Run（见 `RUN_REGISTRY`）

| run_id | 内容 | 池 ID | 证据 ID | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| `gate5b_colab_component_smoke` | 4 项组件级冒烟 + 2-step 自定义 MCP 冒烟 | — | `EV-GATE5B-SMOKE` | `completed`（仅组件级） |
| `baseline_eval_base_w0` | Base `Qwen3-4B` 全量 `AWM-Unseen Avg@4` + `BFCL v4` Path B `≥32K` | `POOL-AWM-UNSEEN-250` | `EV-GATES-1TO7`（前置门禁；基线证据采集中） | `running`（并行 DS Worker `ctx_7d408f13e371`，见 `STATUS.md` §3） |
