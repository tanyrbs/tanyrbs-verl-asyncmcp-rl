# ARM0_SFT — Evidence Index

> Owner: **anti**  
> Last Updated: 2026-12-14

---

## 1. 已有原始证据

- **上游源数据已核验**：`EV-FROZEN-CSV`（`POOL-TRAIN-CAND-6107` SHA256 与 [EXPECTED_SHA256.txt](file:///D:/00_project/AsyncMCP-RL-v2/data/frozen/EXPECTED_SHA256.txt) 一致，见 [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md) §2）。
- **尚无 SFT 权重、训练日志或 `Arm 0` 评测证据**（`NO DATA`）。

---

## 2. 验收交付清单（开跑后必须落盘）

1. SFT 训练集构造脚本、数据 SHA256 及与 `POOL-AWM-UNSEEN-250` 零重叠检查日志；
2. 完整合并 HF 权重路径 + SHA256 + `lora_alpha` 核验日志；
3. `Arm 0` 的 `AWM-Unseen Avg@4` 与 `BFCL v4` Path B `≥32K` 基线分数及 SHA256。
