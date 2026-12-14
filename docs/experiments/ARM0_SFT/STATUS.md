# ARM0_SFT — Current Status

> Owner: **anti**  
> Last Updated: 2026-12-14  
> Overall State: **`PLANNED（DEC-001 已锁定为主矩阵统一起点；待真 verl 门禁后制备）`**

---

## 1. 当前状态

- **`DEC-001` 已拍板**：全臂（`Arm 2b / 1 / 2a`）统一从轻度 `Arm 0 (SFT)` 起步，AutoDL 余量补 `Arm 0-RL (Zero-SFT)` 对照。
- `arm0_sft_hermes` 尚未启动；`POOL-PROD-2000` 尚未冻结。

---

## 2. 制备顺序与硬验收门禁

1. 先完成真 `verl v1 + Ray + TQ` 1-step（`verl_gate5b_1step`）与 3 步 movement gate（`verl_movement_gate_3step`），再启动 `Arm 0` 制备；
2. 仅从 `POOL-TRAIN-CAND-6107`（735 训练环境，零重叠 `AWM-Unseen`）清洗/构造轻度 SFT（`1.0–1.5 Ep`），合并导出须全部通过：**`lora_alpha==32`、`entropy ≥ 0.12 nats`、`BFCL v4` 较 Base 退化 `≤ 1.5 pp`**，过关后方可冻结为统一冷启动权重。
