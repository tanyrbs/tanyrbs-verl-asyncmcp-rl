# ARM2B_RSC_TIS — Run Card (`RSC+TIS + GVPO-TACA`)

> Owner: **anti**  
> Last Updated: 2026-12-15  
> SSOT Links: [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) | [POOL_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/POOL_REGISTRY.md) | [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) | [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md)

---

## 1. 算法定位

唯一旗舰异步策略更新臂：**`RSC+TIS`（Weight-then-Center + `Token-TIS cap=2.0` + 闭式支撑外护栏逆向 KL `β=0.01`, `λ_leak=0.5`）+ `GVPO-TACA` + 三子类边界拒答**。精确公式与不变量见 [00_THESIS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/00_THESIS.md) 与 [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md)。

---

## 2. 本实验关联 Run（完整配置与步数见 `RUN_REGISTRY`）

| run_id | 阶段 / 框架 | 池 ID | 证据 ID | 与合同的主要差异 |
| :--- | :--- | :--- | :--- | :--- |
| `arm2b_rsc_gvpo_l4_long` | Phase 0 / custom orchestrator | `POOL-UNSCREENED-V1` | `EV-ARM2B-V1` | 低 lag；未筛题；无 Patch A；已被 v2 取代 |
| `arm2b_rsc_gvpo_l4_v2` | Phase 0 / custom orchestrator | `POOL-K4-V2-35` (`ASSUMED`) | `EV-ARM2B-V2` | 低 lag；probe `lr`；`v2_cont` 的父 run |
| `arm2b_rsc_gvpo_v2_cont` | Phase 0 / custom orchestrator | `POOL-K4-V2-35` | `EV-ARM2B-V2CONT` | 从 v2 Step 12 续跑（continuation）；低 lag；probe `lr`；仅作诊断 |
| `arm2b_v2_tuned` | Phase 0 / custom orchestrator | — | — | **已取消**（`DEC-003` / `DEC-004`） |
| `verl_gate5b_1step` | Phase 0 / **真 `verl v1 + Ray + TQ`** | `POOL-K4-V2-35` | — | **下一优先门禁（Stage A）**：待 `EV-DRIVE-UPLOAD-001` live upload 后在非 `colab-mcp-2` 1×GPU 验证 4 项 P0 工程雷、`failure_keys` 与 5 项反假绿 |
| `verl_movement_gate_3step` | Phase 0 / **真 `verl v1 + Ray + TQ`** | `POOL-K4-V2-35` | — | **第二门禁**：3 步 movement gate + 10×/100× 阳性对照（`DEC-002`/`DEC-007`） |
| `arm2b_verl_short_diag` | Phase 0 / **真 `verl v1 + Ray + TQ`** | `POOL-PROD-2000` | — | 须先过前两项真 `verl` 门禁，lag 达合同区；起点 `Arm 0`（`DEC-001`） |
| `autodl_arm2b_80step` | Phase 1 / **AutoDL 4×4090 真 `verl`** | `POOL-PROD-2000` | — | **NO-GO**（等待 4 项 GO 门全绿；起点已按 `DEC-001` 锁定 `Arm 0`） |

---

## 3. Phase 0 血缘关系

```text
Base Qwen3-4B (W0, ASSUMED)
  ├─ arm2b_rsc_gvpo_l4_long (v1, superseded)
  └─ arm2b_rsc_gvpo_l4_v2 (parent, LATEST=step_012_lora)
       └─ arm2b_rsc_gvpo_v2_cont (continuation, completed diagnostic)
            └─ arm2b_v2_tuned (cancelled under DEC-004)
```
