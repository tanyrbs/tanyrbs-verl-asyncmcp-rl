# ARM2A_SFC_KL — Evidence Index

> Owner: **anti**  
> Last Updated: 2026-12-15

---

## 1. 已有原始证据

- **组件级 1-step 数值冒烟**：`EV-GATE5B-SMOKE`（[gate5b_colab_report.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/drive_mirror/colab_validation/gate5b_colab/gate5b_colab_report.json) 中 `flagship_1step_smoke.sfc_stats`，见 `EVIDENCE_MANIFEST.md` §2）。
- **0 GPU-h 工程实现与本地测试**：M6 已实装精确 `sc_d_kl_fwd_in = D_KL(q||p^S)`、`sfc_kl` fail-closed（去 `-log_support` 回退）、`beta_t` schedule 与 `LOCKED_L_NORM=512.0`，本地单测通过（见 [FIX_AND_PLAN_DELTA_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/FIX_AND_PLAN_DELTA_2026-12-15.md)）。
- **尚无训练轨迹或 `β₀` 标定实测证据**（`NO DATA`；GPU 运行待 Stage A）。

---

## 2. 放行前需补证据

1. 真 `verl v1 + Ray + TQ` 下的 `||β_t·∇KL|| / ||∇L_SFC||` 梯度范数比实测 JSON + SHA256；
2. 完整 `metrics.jsonl`、`meta.json`、`adapter_config.json` 与 `AWM-Unseen` / `BFCL v4` Path B 终测记录。
