# TASK-gate5b — 两阶段 `Gate 5b` 真 `verl v1` 集成与多卡增量验收合同

> Owner / Approver: **anti** | Builder: **DS** | Updated: 2026-12-15  
> Role: **任务合同**（本文件只写目标、范围、交付件与验收标准；实时进度一律查 [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) 与 [ARM2B_RSC_TIS/STATUS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM2B_RSC_TIS/STATUS.md)）  
> Governing Contracts: [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) | [02_GOVERNANCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/02_GOVERNANCE.md) | [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md)（`DEC-002` / `DEC-003` / `DEC-004` / `DEC-007` / `DEC-008` / `DEC-009` / `DEC-010`）

---

## 1. Goal（真 `verl v1` 两阶段门禁）

彻底停用 custom orchestrator（`DEC-004`），在锁定底座 `verl@9cd40aa (v1)` + `OpenEnv@be4c714` + `vllm==0.35.0` 上完成两阶段集成验收：

### Stage A：`Gate 5b-Colab / 1×GPU`（0 AutoDL 租金；`DEC-002` 重定义口径）
1. **真 `verl v1 + Ray + TransferQueue` 单卡 1-step 端到端集成（`verl_gate5b_1step`）**：
   - `n_gpus_per_node=1, fsdp_size=1`、sleep/wake colocated `vllm==0.35.0`、`2 prompts × 2 rollouts` 跑通 1-step；
   - 排完 4 项 P0 工程雷：
     - `agent_loop.py:168` 多轮 `topk_log_probs` 放行 + 观测段 `dummy_rollout_topk` 填充；
     - `v1/trainer_base.py` 防覆写常规 rollout `top_k`，实测断言 `top_k=63, top_p=1.0, topk_log_probs=64, max_logprobs=64, logprobs_mode=processed_logprobs`；
     - 防范 `vllm#42259/#72138`（flat base64 token-ID 传输，断言 **64 槽零重复**、**rank 64 恒 `-inf`**、`sc_support_aligned==1.000`、`sc_support_unknown==0.000`）；
     - 规避 `verl#6380`（导出完整合并 HF 权重并硬校验 `lora_alpha==32`）；
   - 验证 `r_task` 经真实 `agent_loop_tq.py:231` 透传至 `StreamingDataloader._dapo_filtered_keys(metric="r_task")`，受控 5xx 路由至 `failure_keys`（严禁以 `r_task=0.0` 或 `None` 进入 finished partition）；
   - 验证 `@register_adv_est("gvpo_turn_drgrpo")`、`score_centering_ppo_loss` 闭式支撑外护栏 KL（`fp32 logsumexp`）与 `/dev/shm` 零泄漏。
2. **真 `verl v1` 3-step movement gate（`verl_movement_gate_3step`）**：
   - 固定 8–16 prompts，带 **10×/100× 阳性对照**，比较 `bf16(W0)` / `fp32(W0+Δ)` / `bf16(W0+Δ)` 的 `changed_frac`、`max/p99/mean |ΔW|` 与 logp/KL；
   - 若 bf16 merge 阻断部署策略移动，按 `DEC-003` 先修精度/部署路径，**不得先抬高 `lr`**；
   - 确认全套遥测与 `AWM/BFCL` 固定 eval harness 通路可执行。
3. **过关后单卡短跑许可**：仅当上述 ①② 全部绿灯，才允许按合同滞后（`a ≈ 8–14`、`G=8`）开展真 `verl` 单卡短跑与资产制备。

### Stage B：`Gate 5b-AutoDL`（AutoDL `4×RTX 4090`，`≤ 1.0 GPU-h`）
仅验证单卡测不了的 3 项多卡增量契约：
1. `n_gpus_per_node=4, fsdp_size=4` 多卡 FSDP 分片、NCCL 通信与跨卡权重同步零报错；
2. 4×4090 真并发可用 KV blocks 与峰值显存（目标 `< 18.5 GiB`）；
3. 衔接 **10 步真实步时门禁（`16×8`）** 标定真实 `GPU-h/步`，经审查 `approve` 后方可解锁 [TASK-matrix.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-matrix.md) 生产矩阵。

---

## 2. Out of Scope

- 禁止继续使用或扩展任何 custom orchestrator（`orchestrator_l4.py` / `orchestrator_v2.py`）；
- 禁止在 Stage A + Stage B 全绿前租用 AutoDL 跑 80 步矩阵；
- 禁止追 `verl main`、重跑已过 Gate 1–4/5a/6/7、修改 `data/frozen/` 冻结切片；
- DS 禁止修改 `docs/tasks/`、`docs/audit/`、`docs/reviews/`、`docs/experiments/` 与四张总表。

---

## 3. Deliverables（DS Lane Only）

1. `docs/impl_notes/PLAN-gate5b-verl.md`：真 `verl v1` 实现计划、双配置差异、4 项补丁与回滚策略（anti 批准后开工）；
2. `configs/gate5b_colab.yaml` 与 `configs/gate5b_autodl.yaml`：严格锁定 [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) §2 全部不变量，差异仅限于硬件拓扑（1×GPU vs 4×4090）；
3. `src/`：`@register_adv_est("gvpo_turn_drgrpo")` 插件（含 `B_exec` 可开关配置，遵循 `DEC-006`）与 `score_centering_ppo_loss` KL 钩子；
4. `patches/verl_9cd40aa_gate5b.patch`：最小补丁集（`agent_loop.py:168`、`v1/trainer_base.py` 核验/保护、`score_centering_ppo_loss`、5xx `failure_keys` 路由）；
5. `scripts/`：真 `verl` 单卡 1-step、3-step movement gate（复用/对齐既有 `scripts/merge_movement_probe.py` 与 `scripts/bf16_merge_ulp_probe.py`）、`Gate 5b-AutoDL` 一键脚本；
6. `tests/ds_audit/gate5b_smoke.py`：0 GPU-h 本地配置红线校验、SHA256 核验、`r_task`/5xx 路由单测、`gvpo_turn_drgrpo` 与 `RSC+TIS` 数值单测；
7. `docs/impl_notes/CHANGESET-gate5b.md`：按 [CHANGESET_TEMPLATE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/CHANGESET_TEMPLATE.md) 交付（≤2 页、关键 hunk ≤200 行、本地测试证据、风险与回滚）。

---

## 4. Acceptance Criteria

- [x] **本地 0 GPU-h 工程收口完整闭环（DS + anti, `01a13c7..02ea092`）**：M0b–M6 全部验收通过，最终裸跑 `python -m pytest tests/ds_audit/ -v` 全部通过（见 `CHANGESET-gate5b.md` §14.1 与 `docs/audit/FIX_AND_PLAN_DELTA_2026-12-15.md`；含 `DEC-008`/`DEC-009`/`DEC-010` + Step 1.5 真实 AWM 接线/反假绿 + `问题5` 真实生产者 + M1 fail-closed `lora_alpha`/`git_head`/`MANIFEST.sha256` + M2 真实 TCP HTTP+SQLite E2E `EV-GATE5B-LOCAL-E2E` + M3/M4 可复算 Gate 7/工具长度审计 `EV-GATE7-REPRO` + M5 配置/自包含 bootstrap + M6 精确 `sc_d_kl_fwd_in`/`LOCKED_L_NORM=512.0`；`PATCH_APPLY_CHECK: PASS_VERL_9CD40AA`；`data/frozen/` 零改动）；首次 `EV-DRIVE-UPLOAD-001` 已落盘但对应旧代码；M9 修复后需由 clean HEAD 重新上传新 bundle、完成 Colab `sha256sum -c` 后再进入 Stage A 1×GPU（待非 `colab-mcp-2` 载体）；
- [ ] **`verl_gate5b_1step` 全绿（anti, 1×GPU）**：真 `verl v1 + Ray + TQ` 1-step 退出码 `0`；4 项 P0 工程雷、5xx `failure_keys` 零污染、`/dev/shm` 零泄漏全部带 `path + SHA256` 落盘；
- [ ] **`verl_movement_gate_3step` 全绿（anti, 1×GPU）**：阳性对照通过且部署策略真实移动达标（或已验证修复后的精度路径）；
- [ ] **`Gate 5b-AutoDL` 全绿（anti + Reviewer, 4×4090）**：`fsdp_size=4` 1-step 与 10 步步时门禁通过，落盘 `docs/audit/gate5b.md` 并在 `docs/DECISIONS.md` / `docs/CLAIM_LEDGER.md` 登记 `approve`（遵循 `DEC-007`/`DEC-008`，不写入只读 `docs/reviews/`）。

---

## 5. Budget & Roles

- **Stage A (1×GPU)**：0 AutoDL 租金 | **Stage B (4×4090)**：`≤ 1.0 AutoDL GPU-h` | **Review loops**：`≤ 2`
- **Builder**：DS | **Approver & GPU Owner**：anti | **Independent Reviewer**：fresh 只读 subagent / 用户
