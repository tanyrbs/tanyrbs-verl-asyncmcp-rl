# ARM2A_SFC_KL — Current Status

> Owner: **anti**  
> Last Updated: 2026-12-14  
> Overall State: **`PLANNED（未启动）`** | AutoDL 80-step: **`NO-GO`**

---

## 1. 当前状态

- 尚未启动任何训练 run（早期 Orca DS-1 worker 已搁置，未产生有效证据）。
- 按 `DEC-004`，不再通过 custom orchestrator 启动 `Arm 2a`。

---

## 2. 阻塞与解锁条件

1. 等待 `verl_gate5b_1step` 与 `verl_movement_gate_3step` 在真 `verl@9cd40aa v1 + Ray + TQ` 全绿；
2. 等待用户拍板 `DEC-001`（起点 `Arm 0` vs `Base W0`）及 `POOL-PROD-2000` 冻结；
3. 解锁后在真 `verl` 单卡短跑中完成 AdamW `β₀` 梯度比标定，再进入 AutoDL 80 步排期。
