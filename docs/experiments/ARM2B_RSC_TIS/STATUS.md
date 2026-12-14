# ARM2B_RSC_TIS — Current Status

> Owner: **anti**  
> Last Updated: 2026-12-14  
> Overall State: **`PHASE0_CUSTOM_STOPPED → TRANSITIONING_TO_REAL_VERL`** | AutoDL 80-step: **`NO-GO`**

---

## 1. 当前状态结论

- **Phase 0 custom orchestrator 已全部收官停跑**：`arm2b_rsc_gvpo_l4_long`、`arm2b_rsc_gvpo_l4_v2`、`arm2b_rsc_gvpo_v2_cont` 原始证据已本地落盘校验（`EV-ARM2B-V1/V2/V2CONT`），完整复盘见 [PHASE0_FINDINGS_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/PHASE0_FINDINGS_2026-12-14.md)。
- **科学结论约束**：Phase 0 产出仅支持工程诊断；**严禁**用于宣称“RSC+TIS 异步稳定”“Gate 5b 已过”或“Arm 2b vs Arm 1 胜负”（`CLM-003`、`CLM-014`）。
- **`arm2b_v2_tuned` 已作废**：按 `DEC-003` 与 `DEC-004`，不再在 custom orchestrator 上加 lr 续跑。

---

## 2. 下一步唯一放行路径（强顺序，见 `DEC-002` / `DEC-004`）

1. **DS 合入真 `verl` 仓库骨架与补丁**：按 [TASK-gate5b.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-gate5b.md) 交付 `PLAN` / `src/` / `patches/` / `configs/` / `tests/ds_audit/` / `CHANGESET`，经 anti 审查 `approve`；
2. **跑通 `verl_gate5b_1step`**：真 `verl@9cd40aa v1 + Ray + TQ` 单卡 1-step，4 项 P0 工程雷与 `failure_keys` 全绿；
3. **跑通 `verl_movement_gate_3step`**：含 10×/100× 阳性对照，验证部署权重真实移动（若精度路径受阻先修精度，见 `DEC-003`）；
4. **仅在上述门禁全绿后**，才允许开真 `verl` 单卡高滞后短跑（`arm2b_verl_short_diag`）；**不租 AutoDL、不跑 80 步**。
