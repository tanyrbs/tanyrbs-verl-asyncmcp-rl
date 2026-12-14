# ARM0_SFT — Current Status

> Owner: **anti**  
> Last Updated: 2026-12-15  
> Overall State: **`PLANNED（DEC-001 已锁定为主矩阵统一起点；待真 verl 门禁后制备）`**

---

## 1. 当前状态

- **`DEC-001` 已拍板**：全臂（`Arm 2b / 1 / 2a`）统一从轻度 `Arm 0 (SFT)` 起步，AutoDL 余量补 `Arm 0-RL (Zero-SFT)` 对照。
- `arm0_sft_hermes` 尚未启动；`POOL-PROD-2000` 尚未冻结。
- M4 已在 0 GPU-h 交付 Arm 0 Hermes SFT 数据构造器与 fail-closed 三硬门禁评估器（`src/gate5b/arm0_sft.py`、`configs/arm0_sft.yaml`、`scripts/build_arm0_sft_dataset.py`、`scripts/eval_arm0_gates.py`，本地单测通过；见 [FIX_AND_PLAN_DELTA_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/FIX_AND_PLAN_DELTA_2026-12-15.md)），但尚无 GPU 训练/评测证据。

---

## 2. 制备顺序与硬验收门禁

1. Gate 5b 0 GPU-h 工程收口 `M0b`–`M6` 已入库；先完成 `EV-DRIVE-UPLOAD-001` 真实上行（`DEC-009`），再完成真 `verl v1 + Ray + TQ` 1-step（`verl_gate5b_1step`）与 3 步 movement gate（`verl_movement_gate_3step`），之后启动 `Arm 0` 制备；
2. 仅从 `POOL-TRAIN-CAND-6107`（735 训练环境，零重叠 `AWM-Unseen`；冻结 CSV 不可变，运行时按 `DEC-010` 隔离 3 题后有效洁净源见 `POOL_REGISTRY`）清洗/构造轻度 SFT（`1.0–1.5 Ep`），合并导出须全部通过：**`lora_alpha==32`、`entropy ≥ 0.12 nats`、`BFCL v4` 较 Base 退化 `≤ 1.5 pp`**，过关后方可冻结为统一冷启动权重。
