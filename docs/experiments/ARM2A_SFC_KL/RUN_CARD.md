# ARM2A_SFC_KL — Run Card (`SFC+KL w/o IS + GVPO-TACA`)

> Owner: **anti**  
> Last Updated: 2026-12-14  
> SSOT Links: [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) | [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) | [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md)

---

## 1. 算法定位

前向行为 KL 对照臂：**`SFC+KL`（`loss_type="reinforce"`, `score_centering=true`, `rollout_is=null`, 前向 KL $D_{\mathrm{KL}}(q\|p^S)-\log p_\theta(S)$, $\beta_t = \mathbb{1}[e_t \ge 1]\beta_0/\sqrt{e_t}$, 起步 `β₀=0.08` 待梯度范数比 `[0.10, 0.30]` 标定）+ `GVPO-TACA` + 三子类边界拒答**。

---

## 2. 关联 Run（见 `RUN_REGISTRY`）

| run_id | 阶段 / 框架 | 池 ID | 证据 ID | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `arm2a_verl_short_diag` | Phase 0 / **真 `verl v1 + Ray + TQ`** | `POOL-PROD-2000` | — | 标定 AdamW `β₀` 梯度比；阻塞于真 `verl` 1-step & movement gate |
| `autodl_arm2a_80step` | Phase 2 / **AutoDL 4×4090 真 `verl`** | `POOL-PROD-2000` | — | **NO-GO**（等待 4 项 GO 门全绿与 `DEC-001` 起点拍板） |
