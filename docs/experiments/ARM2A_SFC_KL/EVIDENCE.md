# ARM2A_SFC_KL — Evidence Index

> Owner: **anti**  
> Last Updated: 2026-12-14

---

## 1. 已有原始证据

- **组件级 1-step 数值冒烟**：`EV-GATE5B-SMOKE`（[gate5b_colab_report.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/drive_mirror/colab_validation/gate5b_colab/gate5b_colab_report.json) 中 `flagship_1step_smoke.sfc_stats`，见 `EVIDENCE_MANIFEST.md` §2）。
- **尚无训练轨迹或 `β₀` 标定实测证据**（`NO DATA`）。

---

## 2. 放行前需补证据

1. 真 `verl v1 + Ray + TQ` 下的 `||β_t·∇KL|| / ||∇L_SFC||` 梯度范数比实测 JSON + SHA256；
2. 完整 `metrics.jsonl`、`meta.json`、`adapter_config.json` 与 `AWM-Unseen` / `BFCL v4` Path B 终测记录。
