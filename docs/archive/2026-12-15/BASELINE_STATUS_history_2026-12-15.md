# BASELINE — Current Status

> Owner: **anti**  
> Last Updated: 2026-12-14  
> Overall State: **`PREREQ_GATES_PASSED / FULL_BASE_EVAL_PENDING`**

---

## 1. 已通过（严禁重跑）

- Gate 1–4 / 5a / 6 / 7 全部通过（`CLM-001`）；
- Gate 5b-Colab 4 项组件级冒烟通过（`CLM-002`，但不代表 Gate 5b 通过，见 `CLM-003`）；
- 冻结 CSV 已复制落盘 `data/frozen/` 并 SHA 验签通过（`CLM-018`，2026-12-14；Gate 7 本地落盘项完结）。

---

## 2. 待完成

1. 尽早完成 `baseline_eval_base_w0`（`AWM-Unseen Avg@4` + `BFCL v4` Path B `≥32K` 离线全集），为后续真 `verl` 实验提供真实基线分母。
