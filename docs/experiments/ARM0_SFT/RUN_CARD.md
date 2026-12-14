# ARM0_SFT — Run Card（纯原生 Hermes SFT 冷启动资产）

> Owner: **anti**  
> Last Updated: 2026-12-14  
> SSOT Links: [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) | [POOL_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/POOL_REGISTRY.md) | [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md)

---

## 1. 定位与合同

- 计划基于 `POOL-TRAIN-CAND-6107`（735 训练环境，严禁触碰 `POOL-AWM-UNSEEN-250`）训练 1.5 Ep 纯原生 Hermes 格式 SFT，并导出 FP32 完整合并 HF 权重（规避 `verl#6380`）存入 Drive 并记 SHA256。
- 是否作为主矩阵全部 RL 臂的统一冷启动起点，取决于待拍板项 **`DEC-001`**（`Arm 0` vs `Base W0`）。

---

## 2. 关联 Run（见 `RUN_REGISTRY`）

| run_id | 阶段 | 源数据池 | 证据 ID | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `arm0_sft_hermes` | Phase 0 / 1×GPU | `POOL-TRAIN-CAND-6107` | — | SFT 合并权重制备 + `AWM-Unseen Avg@4` / `BFCL Path B` 基线评测 |
| `autodl_arm0rl_80step` | Phase 2 / AutoDL 4×4090 | `POOL-PROD-2000` | — | Zero-SFT 对照（原生 Base W0 直跑旗舰配方）；**NO-GO** |
