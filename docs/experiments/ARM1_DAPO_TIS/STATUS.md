# ARM1_DAPO_TIS — Current Status

> Owner: **anti**  
> Last Updated: 2026-12-15  
> Overall State: **`PHASE0_CUSTOM_STOPPED`（运行完成 / 科学目标无效）→ `LOCAL_CLOSURE_DONE / STAGE_A_PENDING`** | AutoDL 80-step: **`NO-GO`**

---

## 1. 分层状态结论

1. **运行层：已完成并停跑** — baseline / tuned / r2 三条 custom orchestrator run 均跑满预设步数（见 [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md)），无 NaN/OOM，`adapter_config.json` 均满足 `r=32, lora_alpha=32`。
2. **科学目标层：无效（`CLM-014`）** — 无同起点/同代码/高滞后对照；tuned 的 warm-start 假设未证实（`CLM-023`）；r2 的 bf16 post-merge 饱和在 1 ULP（`CLM-015`），且 `k3_kl_raw` 尖峰为估计器离群而非真实漂移（`CLM-021`）；无 AWM/BFCL 终测。**严禁写 Arm 1 胜/败或把历史诊断步数当 headline**。
3. **诊断价值：已收口** — 暴露了 bf16 合并 1-ULP 饱和、T0 pool-dependent 与 5xx 风险，直接服务后续真 `verl` movement gate 与精度决策树（`DEC-003`）。

---

## 2. 下一步动作（受 `DEC-004` 约束）

- **立即停止**在 custom orchestrator 上继续跑或延长 Arm 1；
- Gate 5b 0 GPU-h 工程收口 `M0b`–`M6` 已入库（见 [FIX_AND_PLAN_DELTA_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/FIX_AND_PLAN_DELTA_2026-12-15.md)）；下一步先完成 `EV-DRIVE-UPLOAD-001` 真实上行（`DEC-009`），再等 `verl_gate5b_1step` 与 `verl_movement_gate_3step` 在真 `verl@9cd40aa v1 + Ray + TQ` 过关、且 `DEC-001` 起点与 `POOL-PROD-2000` 冻结后，再按同起点/同池/同真 `verl` 栈排期 `arm1_verl_short_diag` 或 AutoDL 80 步对照。
