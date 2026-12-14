# ARM0_SFT — Evidence Index

> Owner: **anti**  
> Last Updated: 2026-12-15

---

## 1. 已有原始证据

- **上游源数据已核验**：`EV-FROZEN-CSV`（`POOL-TRAIN-CAND-6107` SHA256 与 [EXPECTED_SHA256.txt](file:///D:/00_project/AsyncMCP-RL-v2/data/frozen/EXPECTED_SHA256.txt) 一致，见 [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md) §2）；`DEC-010` 运行时隔离 3 题后有效洁净源与可复算 Gate 7 证据见 `EV-GATE7-REPRO`。
- **0 GPU-h SFT 管线已实现并本地验证**：M4 交付 `src/gate5b/arm0_sft.py`、`configs/arm0_sft.yaml`、`scripts/build_arm0_sft_dataset.py`、`scripts/eval_arm0_gates.py` 与本地单测（见 [FIX_AND_PLAN_DELTA_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/FIX_AND_PLAN_DELTA_2026-12-15.md)）；尚无 SFT 权重、训练日志或 `Arm 0` 评测证据（`NO DATA`，待 Stage A 后 GPU 执行）。

---

## 2. 验收交付清单（开跑后必须落盘）

1. SFT 训练集构造脚本、数据 SHA256 及与 `POOL-AWM-UNSEEN-250` 零重叠检查日志；
2. 完整合并 HF 权重路径 + SHA256 + `lora_alpha` 核验日志；
3. `Arm 0` 的 `AWM-Unseen Avg@4` 与 `BFCL v4` Path B `≥32K` 基线分数及 SHA256。
