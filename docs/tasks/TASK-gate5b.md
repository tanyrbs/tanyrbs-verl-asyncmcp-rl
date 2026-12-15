# TASK-gate5b — 两阶段 `Gate 5b` 真 `verl v1` 集成与多卡增量验收合同

> Owner / Approver: **anti** | Builder: **DS** | Updated: 2026-12-15  
> Role: 任务合同（只写目标、交付件、验收标准；实时状态只查 [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md)、[gate5b_p0_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate5b_p0_2026-12-15.md) 与实验目录 STATUS）  
> Governing: [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) | [02_GOVERNANCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/02_GOVERNANCE.md) | [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md)（`DEC-002/003/004/007/008/009/010`）

---

## 1. Goal（真 `verl v1` 两阶段门禁）

锁定底座 `verl@9cd40aa v1 + OpenEnv@be4c714 + vllm==0.35.0`；停止 custom orchestrator（`DEC-004`）。

### Stage A：`Gate 5b-Colab / 1×GPU`
1. 真 `verl v1 + Ray + TransferQueue` 单卡 1-step（`verl_gate5b_1step`）：`n_gpus_per_node=1, fsdp_size=1`，`2 prompts × 2 rollouts`；核验 4 项 P0 工程雷、采样/支撑契约、`r_task` 透传与受控 5xx → `failure_keys`、`@register_adv_est("gvpo_turn_drgrpo")`、`score_centering_ppo_loss` 闭式 KL 与 `/dev/shm` 零泄漏。
2. 真 `verl v1` 3-step movement gate（`verl_movement_gate_3step`）：固定 8–16 prompts，含 10×/100× 阳性对照，比较 `bf16(W0)` / `fp32(W0+Δ)` / `bf16(W0+Δ)`；按 `DEC-003` 先修精度路径、不先抬 `lr`。
3. 上述全绿后才允许按合同滞后（`a ≈ 8–14`, `G=8`）开展单卡短跑与资产制备。

### Stage B：`Gate 5b-AutoDL`（4×RTX 4090，`≤1.0 GPU-h`）
1. `n_gpus_per_node=4, fsdp_size=4` 多卡 FSDP 分片、NCCL 通信与跨卡权重同步；
2. 4×4090 真并发 KV blocks 与峰值显存（目标 `<18.5 GiB`）；
3. 衔接 10 步真实步时门禁（`16×8`）标定真实 `GPU-h/步`、稳态 `staleness_age` 与冷启动 `kl_0`；经审查 `approve` 后解锁 [TASK-matrix.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-matrix.md)。

---

## 2. Out of Scope

- 禁止继续使用/扩展 custom orchestrator；
- 禁止在 Stage A + Stage B 全绿前租 AutoDL 跑 80 步矩阵；
- 禁止追 `verl main`、重跑已过 Gate 1–4/5a/6/7、修改 `data/frozen/`；
- DS 不写 `docs/audit/`、`docs/reviews/`、`docs/experiments/` 与总表。

---

## 3. Deliverables（DS Lane）

1. `configs/gate5b_colab.yaml` / `configs/gate5b_autodl.yaml` / `configs/gate5b_async_prod.yaml`：锁定 [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) §2 不变量；
2. `src/`：`gvpo_turn_drgrpo` 插件、`score_centering_ppo_loss` KL 钩子与 `mount_support_guarded_kl` 多臂分支；
3. `patches/verl_9cd40aa_gate5b.patch`：4 文件最小补丁（`PASS_VERL_9CD40AA`）；
4. `scripts/`: `verl_gate5b_1step.py`、`verl_movement_gate_3step.py`、`gate5b_autodl_run.py`、`awm_env_server.py`、`verify_openenv_e2e_1task.py`、`validate_verl_patch.py`；
5. `tests/ds_audit/`：0 GPU-h 回归（当前 113 passed）；
6. `docs/impl_notes/CHANGESET-gate5b.md`：现行变更与验证记录。

---

## 4. Acceptance Criteria（状态只看总表与审计报告）

- [x] **本地 0 GPU-h 工程收口（含 P0-1..P0-4 修复）**：`113 passed`、`PATCH_APPLY_CHECK: PASS_VERL_9CD40AA`、Gate5b bundle dry-run 通过、`data/frozen/` 零改动；详见 [gate5b_p0_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate5b_p0_2026-12-15.md)。
- [ ] **官方 OpenEnv HTTP 包装 live pre-flight**（`verify_openenv_e2e_1task.py --mode live_openenv`，真实 `OpenEnv@be4c714` + `awm_data`）：待非 `colab-mcp-2` 载体执行。
- [ ] **`verl_gate5b_1step` 全绿（1×GPU）**：真 `verl v1 + Ray + TQ` 1-step 退出码 0、4 项 P0、5xx `failure_keys`、`/dev/shm` 零泄漏，带 `path + SHA256` 落盘。
- [ ] **`verl_movement_gate_3step` 全绿（1×GPU）**：阳性对照通过，部署权重移动达标或精度路径已验证。
- [ ] **`Gate 5b-AutoDL` 全绿（4×4090）**：Stage B 1-step + 10-step 真实步时/遥测通过，落盘 `docs/audit/gate5b.md` 并在 `DECISIONS.md` / `CLAIM_LEDGER.md` 登记 `approve`。

---

## 5. Budget & Roles

- Stage A（1×GPU）：0 AutoDL 租金 | Stage B（4×4090）：`≤1.0 AutoDL GPU-h` | Review loops `≤2`
- Builder：DS | Approver & GPU Owner：anti | Independent Reviewer：fresh 只读 subagent / 用户
- 并行 Base 基线轨记录见 [BASELINE/STATUS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/BASELINE/STATUS.md)（已完成，不改变本 Gate 5b 验收口径）。
