# ARM2A_SFC_KL — Current Status

> Owner: **anti**  
> Last Updated: 2026-12-15  
> Overall State: **`PLANNED（未启动）`** | AutoDL 80-step: **`NO-GO`**

---

## 1. 当前状态

- 尚未启动任何训练 run（早期 Orca DS-1 worker 已搁置，未产生有效证据）。
- 按 `DEC-004`，不再通过 custom orchestrator 启动 `Arm 2a`。
- Gate 5b 0 GPU-h 工程收口 `M0b`–`M6` 已入库（含 M6 精确 `sc_d_kl_fwd_in = D_KL(q||p^S)`、`sfc_kl` fail-closed 去 `-log_support` 回退与 `LOCKED_L_NORM=512.0`；见 [FIX_AND_PLAN_DELTA_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/FIX_AND_PLAN_DELTA_2026-12-15.md)），但尚无 GPU 训练/标定证据。

---

## 2. 阻塞与解锁条件

1. 先完成 `EV-DRIVE-UPLOAD-001` 真实上行（`DEC-009`），再等待 `verl_gate5b_1step` 与 `verl_movement_gate_3step` 在真 `verl@9cd40aa v1 + Ray + TQ`（非 `colab-mcp-2` 1×GPU）全绿；
2. 起点已按 `DEC-001` 锁定为 `Arm 0`（轻度 Hermes SFT）；等待 `POOL-PROD-2000` 在 Step 4 构建/冻结（M4 builder 已交付，池仍 `PENDING`）；
3. 解锁后在真 `verl` 单卡短跑中完成 `Arm 2a` `β₀` 梯度范数比标定 `[0.10, 0.30]`，再进入 AutoDL 80 步排期。
