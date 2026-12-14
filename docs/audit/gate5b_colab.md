# Gate 5b-Colab 组件级冒烟原始实测记录（`EV-GATE5B-SMOKE`）

> Owner: **anti** | Date: 2026-12-14  
> Role: **原始实测证据记录**（仅保留组件级 smoke 实测事实，不承载现行项目状态）。  
> **状态声明**：本记录仅证实 **4 项组件级冒烟 + 2-step 自定义 MCP 冒烟**通过（`CLM-002`），**不代表 Gate 5b-Colab 整体通过**（真 `verl@9cd40aa v1 + Ray + TransferQueue` 1-step 尚未执行，见 `CLM-003`）。  
> 完整历史快照（含旧 §1–§4）：[gate5b_colab_history_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/archive/2026-12-14/gate5b_colab_history_2026-12-14.md)  
> 现行状态与复盘：[RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) | [PHASE0_FINDINGS_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/PHASE0_FINDINGS_2026-12-14.md)

---

## 1. 原始产物与 SHA256（详见 `EVIDENCE_MANIFEST.md` §2）

- **组件冒烟 JSON**：[gate5b_colab_report.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/drive_mirror/colab_validation/gate5b_colab/gate5b_colab_report.json)  
  SHA256: `59e733f2cf4fefabef2573c2d48d055a5c816eb50d29c68862687f02bb9e2701`（Timestamp: `2026-12-14 03:41:07 UTC`）
- **环境锁与源码核验**：[environment.lock](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/environment.lock)（`b55c8a4a...`）、[step1_source_audit.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/step1_source_audit.md)（`afb9beb9...`）

---

## 2. 源码与组件级实测核验结果（仅组件级）

1. **源码关键核验（`verl@9cd40aa`）**：
   - `verl/workers/rollout/vllm/utils/logprob_utils.py:114` 仅在 `head_log_probs` 出现 `-inf` 时置 `support_complete=True` → 契约锁定 `top_k=63, top_p=1.0, topk_log_probs=64, max_logprobs=64`（详见 [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md)）；
   - `v1/agent_loop_tq.py:46` 与 `v1/trainer_base.py:105` 的 `params["top_k"] = -1` 仅位于 REMAX 专用 `apply_greedy_sampling_params()`。
2. **Check 1 — `gvpo_taca_unit`**：`passed=true`（`total_groups=3, kept_groups=2, dropped_5xx=2, bad_turn_tok_ratio=0.3214, bar_A_tool=-0.1400, adv_var_ratio=0.9386`）。
3. **Check 2 — `rsc_tis_zero_drift`**：`passed=true`（`max_drift=8.091e-09`, `fp32_lsm_err=9.598e-08`）。
4. **Check 3 — `vllm_top63_audit`（实机 `vllm==0.35.0`, L4）**：`passed=true`（`total_toks=256, support_complete=1.0, rank64_neginf=1.0, dup_slot_rows=0, q_mass_min=0.9999995, q_mass_mean=1.0000000, q_mass_max=1.0000005`）。
5. **Check 4 — `flagship_1step_smoke`（HF LoRA 1-step 短句反传 + 合并导出）**：`passed=true`（`rsc_grad_norm=0.1431, sfc_grad_norm=0.1627, peak_vram_gib=9.542, merged_weight_max_delta=3.815e-06, sc_support_aligned=1.0, sc_support_unknown=0.0, tis_clip_rate=0.0, k3_kl=0.00102–0.00146`）。注：`merged_weight_max_delta=3.815e-06` 低于典型 bf16 半 ULP，不能作为“部署权重有效移动”的证据（见 `CLM-016`）。
6. **2-step 自定义 AWM MCP 多轮冒烟（`smoke_2step_arm2b`）**：64 条轨迹，`/dev/shm` 零泄漏，`support_complete=1.0`，`dup_slots=0`（原始目录已镜像至 `drive_mirror/colab_validation/smoke_2step_arm2b/`）。

---

## 3. 尚未通过的真集成缺口

- 真 `verl@9cd40aa v1 + Ray + TransferQueue` 单卡 1-step（`verl_gate5b_1step`）、`agent_loop_tq.py:231` `r_task` 透传与受控 5xx `failure_keys` 实测、以及 3-step movement gate（`verl_movement_gate_3step`）均尚未执行，合同与验收标准见 [TASK-gate5b.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-gate5b.md)。
