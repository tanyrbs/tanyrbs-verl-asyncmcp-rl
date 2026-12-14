# ARM2B_RSC_TIS — Current Status

> Owner: **anti**  
> Last Updated: 2026-12-15  
> Overall State: **`PHASE0_CUSTOM_STOPPED → LOCAL_CLOSURE_DONE → STAGE_A_PENDING`** | AutoDL 80-step: **`NO-GO`**

---

## 1. 当前状态结论

- **Phase 0 custom orchestrator 已全部收官停跑**：`arm2b_rsc_gvpo_l4_long`、`arm2b_rsc_gvpo_l4_v2`、`arm2b_rsc_gvpo_v2_cont` 原始证据已本地落盘校验（`EV-ARM2B-V1/V2/V2CONT`），完整复盘见 [PHASE0_FINDINGS_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/PHASE0_FINDINGS_2026-12-14.md)。
- **科学结论约束**：Phase 0 产出仅支持工程诊断；**严禁**用于宣称“RSC+TIS 异步稳定”“Gate 5b 已过”或“Arm 2b vs Arm 1 胜负”（`CLM-003`、`CLM-014`）。
- **`arm2b_v2_tuned` 已作废**：按 `DEC-003` 与 `DEC-004`，不再在 custom orchestrator 上加 lr 续跑。
- **Gate 5b 0 GPU-h 工程收口 `M0b`–`M6` 已完成并入库**（见 [FIX_AND_PLAN_DELTA_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/FIX_AND_PLAN_DELTA_2026-12-15.md)）；本地单测/补丁校验/证据已过，但真实 GPU Stage A 尚未执行，AutoDL 80 步仍 **NO-GO**。

---

## 2. 下一步唯一放行路径（强顺序，见 `DEC-002` / `DEC-004` / `DEC-007` / `DEC-009`）

1. **完成 Stage A 真实上行 `EV-DRIVE-UPLOAD-001`**：按 `DEC-009` 从 clean HEAD 执行 `scripts/drive_upload_bundle.py --bundle gate5b`，Colab 先 `sha256sum -c MANIFEST.sha256` 再 `validate_verl_patch.py` + `git apply`；
2. **跑通 `verl_gate5b_1step`**：在非 `colab-mcp-2` 的 1×GPU 上跑真 `verl@9cd40aa v1 + Ray + TQ` 单卡 1-step，4 项 P0 工程雷、5xx `failure_keys` 与 5 项反假绿全绿；
3. **跑通 `verl_movement_gate_3step`**：3 步 + 10×/100× 阳性对照，验证部署权重真实移动（若精度路径受阻先修精度，见 `DEC-003`）；
4. **仅在上述门禁全绿后**，才允许开真 `verl` 单卡高滞后短跑（`arm2b_verl_short_diag`）；**不租 AutoDL、不跑 80 步**。
