# ARM1_DAPO_TIS — Run Card (`DAPO + Token-TIS + GVPO-TACA`)

> Owner: **anti**  
> Last Updated: 2026-12-15  
> SSOT Links: [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) | [POOL_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/POOL_REGISTRY.md) | [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) | [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md)

---

## 1. 算法定位

工业界异步强基线臂：**`DAPO Clip-Higher [0.2, 0.28] + Token-TIS(cap=2.0)` + `GVPO-TACA` + 三子类边界拒答**，共享 [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) 的 `top_k=63` 与确定性双轨奖励底盘。

---

## 2. 本实验关联 Run（完整配置与步数见 `RUN_REGISTRY`）

| run_id | 阶段 / 框架 | 池 ID | 证据 ID | 与合同的主要差异 |
| :--- | :--- | :--- | :--- | :--- |
| `ds_arm1_dapo_tis_l4`（baseline） | Phase 0 / custom orchestrator | `POOL-UNSCREENED-ARM1` | `EV-ARM1-BASE` | 低 lag；报告称旧 `log_p_s_y` 代码分支（源未核验）；未筛题 |
| `ds_arm1_dapo_tuned_l4`（tuned） | Phase 0 / custom orchestrator | `POOL-K4-ARM1-30` | `EV-ARM1-TUNED` | 低 lag；Stage 2 full-vocab `log_p_y`；冷启动基线异常（warm-start 假设未证实，`CLM-023`）；probe `lr` |
| `ds_arm1_dapo_tuned_r2_l4`（r2） | Phase 0 / custom orchestrator | `POOL-K4-V2-35` | `EV-ARM1-R2` | 低 lag；Base W0；与 Arm 2b `v2_cont` 共享池 SHA，但起点/lr/lag 不同；probe `lr`；post-merge 饱和 1 bf16 ULP；`k3_kl_raw` 尖峰为估计器离群（`CLM-021`） |
| `arm1_verl_short_diag` | Phase 0 / **真 `verl v1 + Ray + TQ`** | `POOL-PROD-2000` | — | 待 `EV-DRIVE-UPLOAD-001` 后过真 `verl` 1-step 与 3-step movement gate 方解锁（`DEC-004`/`DEC-007`/`DEC-009`） |
| `autodl_arm1_80step` | Phase 2 / **AutoDL 4×4090 真 `verl`** | `POOL-PROD-2000` | — | **NO-GO**（等待 4 项 GO 门全绿；起点已按 `DEC-001` 锁定 `Arm 0`） |

---

## 3. 代码分支区分

- `ds_arm1_dapo_tuned_l4` 与 `ds_arm1_dapo_tuned_r2_l4` 共享同一 `rsc_tis_loss`（`EV-ARM1-HARNESS`, full-vocab `log_p_y`）；
- `ds_arm1_dapo_tis_l4` 的旧代码源不在本地镜像中（`UNVERIFIED`），严禁将三条 run 混称为“同底盘 1 轮调参”。
