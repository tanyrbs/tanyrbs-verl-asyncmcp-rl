# TASK-matrix — 实验矩阵与生产执行合同

> Owner / Approver: **anti** | Updated: 2026-12-15  
> Role: **矩阵合同**（只写实验设计、算法公式、预算与降级规则、预注册评测/止损合同；实时进度与历史 run 指标一律查 [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md)、[POOL_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/POOL_REGISTRY.md) 与 [CLAIM_LEDGER.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/CLAIM_LEDGER.md)）  
> Governing Authority: [00_THESIS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/00_THESIS.md) | [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) | [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md)

---

## 1. 两级执行梯队（真 `verl` 单卡预演 → AutoDL `4×4090` 生产）

1. **Phase 0（1×GPU 预演与资产前置，0 AutoDL 租金）**：
   - 执行框架强制为真 **`verl@9cd40aa v1 + Ray + TQ`**（`DEC-004`），停用一切 custom orchestrator；
   - 按 `DEC-002` 先过 `verl_gate5b_1step` 与 `verl_movement_gate_3step`，再完成 `baseline_eval_base_w0`、按 `DEC-001` 制备/冻结统一起点与 `POOL-PROD-2000`、以及真 `verl` 单卡高滞后（`a ≈ 8–14`, `G=8`）短跑标定；
   - **严禁将 Phase 0 单卡结果与 AutoDL 80 步正式实验混表**。
2. **Phase 1–2（AutoDL `4×RTX 4090` 生产核心，精算 `~97.5 GPU-h ≤ 140 GPU-h`）**：
   - `Gate 5b-AutoDL` + 10 步真实步时门禁 → 80 步旗舰 `Arm 2b` → 80 步核心对照（`Arm 1` / `Arm 2a` / `Arm 0-RL`）→ 全量终局评测 + 20 步 `colocate_async` 系统探针。
3. **Phase 3（Optional Backlog，按 `~42.5 GPU-h` 余量选跑）**：`Arm 3C (Flat Dr.GRPO)`、`Arm 3A`、`Arm 3B-high`。

---

## 2. 锁定三层算法公式（与 `01_CONTRACT.md` 对齐）

### 2.1 确定性双轨奖励 + 三子类边界拒答（零正向过程分）
- **Track A（~82%–85%）**：SQLite 终态确定性校验通过 `+1.0`，否则 `-1.0`；逐工具调用记 `ToolCallRecord(http_status, db_hash_before, db_hash_after, tool_name, args_hash)`。
- **Track B（~15%–18%，仅由 `POOL-TRAIN-CAND-6107` 735 训练环境构造；运行时按 `DEC-010` 隔离 3 题后有效洁净源见 `POOL_REGISTRY`）**：`State-Deficient` / `Tool-Missing` / `Param-Missing`；合规拒答且 `ever_mutated_db=False` + 无假成功给 `+0.5`，任何违规改库/编造工具/假成功给 `-1.0`。

### 2.2 信用分配层（`@register_adv_est("gvpo_turn_drgrpo")`）
- 组过滤：`filter_groups.enable=true`, `filter_groups.metric="r_task"`（仅留 $\text{std}(\{R_i^{\text{term}}\}) > 0$ 混合组）；
- 轮次三分类：$\mathcal{B}_i^{\text{hard}}$（违规改库/幻觉工具）、$\mathcal{B}_i^{\text{exec}}$（执行错/空转；**准入受 `DEC-006` 约束，须经大样本整群 Bootstrap 复核后启用**）、$\mathcal{G}_i$（合法探查/写库/自愈轮）；
- 无折扣无 `std` 组中心化（`γ=1.0`，按 `(uid, traj_id)` 去重）+ GVPO 条件塑形（`b_exec=0.20, c_hard=0.25`）+ 受限 TACA 工具 token 投影（`b_max=0.20, A_clip=2.5`，坏轮永不抬正，观测段恒 `0`）：
  $$A_i^{\text{term}} = R_i^{\text{term}} - \frac{1}{G_{\text{valid}}}\sum_{j=1}^{G_{\text{valid}}} R_j^{\text{term}}, \quad b_{x,Z} = \min\!\bigl(\max(-\bar{A}_{x,Z},\, 0),\, b_{\max}\bigr)$$

### 2.3 异步策略更新层（全臂共享 `top_k=63, top_p=1.0, topk_log_probs=64, max_logprobs=64, processed_logprobs, l_norm=512`）
- **旗舰 `Arm 2b`（`RSC+TIS`）**：`loss_type="reinforce", score_centering=true, rollout_is="token", rollout_is_threshold=2.0`, 常数 `β=0.01`（不裁剪）, `l_norm=512`（`LOCKED_L_NORM=512.0`）, 闭式支撑外护栏逆向 KL `fp32 logsumexp`：
  $$\widetilde{D}_{\mathrm{KL}}^{\mathrm{rev}}(p_\theta \| q) = D_{\mathrm{KL}}(p^S \| q) + 0.5\bigl(-\log p_\theta(S)\bigr)$$
- **前向 KL 对照 `Arm 2a`（`SFC+KL`, w/o IS）**：`rollout_is=null`, 精确 $D_{\mathrm{KL}}(q \| p^S)$（`sc_d_kl_fwd_in`）+ $(-\log p_\theta(S))$, $\beta_t = \mathbb{1}[e_t \ge 1]\beta_0/\sqrt{e_t}$（起步 `β₀=0.08`，经真 `verl` 单卡短跑标定梯度范数比 `[0.10, 0.30]`）；`sfc_kl` fail-closed，禁止回退 `-log_support`（M6）。
- **传统异步基线 `Arm 1`（`DAPO+TIS`）**：`Clip-Higher [0.2, 0.28]` + `Token-TIS(2.0)`，共享 `top_k=63` 与 `GVPO-TACA`。
- **合同超参变更红线**：`lr=1.0e-5` 锁定受 `DEC-003` 管控；主矩阵起点受 `DEC-001` 管控；任何调整须以正式 addendum 全臂同步。

---

## 3. AutoDL `4×4090` 生产矩阵与强制降级顺位（硬上限 `≤ 140 GPU-h`）

> 以下起点栏按 `DEC-001` 锁定为 `Arm 0`（轻度原生 Hermes SFT）；当前全部生产臂为 **NO-GO**（见 [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md)）。

| Phase | 顺序 & Run ID | 起点 | 配方（统一 `16×8`, `top_k=63`, `a≈8–14`） | 步数 | 估算 GPU-h |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **P1** | ① `autodl_gate5b_10step` | `DEC-001` | `fsdp_size=4` 1-step 验签 + 10 步真实步时/显存/KV blocks | 1+10 | `~3.0` |
| **P1** | ② `autodl_arm2b_80step`（旗舰） | `DEC-001` | `RSC+TIS (β=0.01, c=2.0, λ=0.5)` + `GVPO-TACA` + 三子类奖励 | **80** | `20.0` |
| **P2** | ③ `autodl_arm1_80step` | `DEC-001` | `DAPO [0.2, 0.28] + TIS(2.0)` + `GVPO-TACA` + 三子类奖励 | **80** | `20.0` |
| **P2** | ④ `autodl_arm2a_80step` | `DEC-001` | `SFC+KL (标定 β₀, w/o IS)` + `GVPO-TACA` + 三子类奖励 | **80** | `20.0` |
| **P2** | ⑤ `autodl_arm0rl_80step` | `Base W0` | Zero-SFT 对照（原生 4B 直跑旗舰配方） | **80** | `20.0` |
| **P2** | ⑥ 终局评测 + `colocate_async` 探针 | 4 权重 | `AWM-Unseen Avg@4` + Path B `BFCL v4` 全集（3 次均值）+ 20 步系统探针 | — | `~11.0` |
| **P3 (Opt)** | ⑦ `Arm 3C` / ⑧ `Arm 3A` / ⑨ `Arm 3B-high` | `DEC-001` | `Flat Dr.GRPO` (50) / 无拒答消融 (20) / 高压纯 KL 方向 (20+20) | 50 / 20 / 40 | `12.5 / 5.0 / 10.0` |

**强制降级顺位**（当 10 步实测 `> 0.30 GPU-h/步` 或预算吃紧时触发）：
1. 跳过全部 Phase 3（`Arm 3B-high → Arm 3A → Arm 3C`）；
2. `autodl_arm0rl_80step` 缩至 48 步（`-8.0 GPU-h`）；
3. `autodl_arm2a_80step` 缩至 64 步（`-4.0 GPU-h`），**死保 `autodl_arm2b_80step` 与 `autodl_arm1_80step` 80 步完整对照**。

---

## 4. 预注册评测、统计判据与早停止损合同

- **评测协议与胜负判据**：统一见 [00_THESIS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/00_THESIS.md) §3–§4 与 [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) §4。
- **两层早停止损线（`DEC-008`）**：
  - **Tier 1 全程灾难杀（Step 1 起生效）**：`NaN/Inf` **或** `k3_kl_raw > 1.0` **或** `sc_train_head_mass < 0.80`（即时报警/止损，杜绝早期单 token 尖峰漏检）；
  - **Tier 2 稳态漂移杀（Step 10 后连续 3 步触发且单次调参 5 步无法恢复即熔断）**：扣除 `kl_0`（`median` 主基线）的 `k3_kl_adj > 0.25` **或** `D_KL(p^S||q) > 0.20` **或** TIS 触顶 `> 35%` **或**联动崩塌杀（`k3_kl_adj > 0.10` 且伴随 5 步滑窗奖回撤 `> 30%` / 工具格式 `< 70%` / `actor/entropy < 0.05` 或 `> 2.0×` 固定 probe `ent_0` / Step-20 快速 50 题拒答探针跌 `> 5.0 pp` 或误拒率 `> 3.0%`）；
  - **防误杀护栏**：仅 `k3_kl_adj ∈ [0.10, 0.25]` 但奖励健康爬坡与格式正常时标黄放行。
- **统计分母与可复算铁律（`DEC-008`）**：全表分报 active 行（剔除 `skipped_degenerate`）与 Track A/B 分模式 `kept_groups`（含边界三子类），同表输出 `k3_kl_raw / k3_kl_p95 / k3_kl_max / ratio_max / kl_0(median) / k3_kl_adj / D_KL(p^S||q)`、`ERROR_CLASSIFIER_VERSION` 与 `staleness_age` 分位数；Step 4 `T0` 复核须留存轨迹级 JSONL + SHA256。

---

## 5. 开跑 AutoDL 前置条件（全部须绿灯）

- [x] `DEC-001` 起点已获用户拍板（锁定轻度 `Arm 0`）；
- [ ] [TASK-gate5b.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-gate5b.md) Stage A（真 `verl v1` 1-step + 3-step movement gate + 遥测/评测通路）全部绿灯；
- [ ] `data/frozen/` 两份 CSV（本地落盘与 SHA256 已核验）与 `POOL-PROD-2000` 完成冻结及 SHA256 核验（基于 `DEC-010` 隔离后有效洁净源，含 `DEC-008`/`DEC-010` 三子类均衡含 `param_missing`、含完整 tool schema 的 tokenizer 长度审计与 `bucket_std+bucket_heavy`/动态 cap 策略、全候选 outcome、`T0` 轨迹级 JSONL、异步生产 overlay 与高滞后 `staleness_age` 分布验收；M4 builder 已交付，池本身 `PENDING`）；
- [ ] `baseline_eval_base_w0`（及 `Arm 0`）完成基线评测；
- [ ] 上 AutoDL 后先过 Stage B（`Gate 5b-AutoDL` + 10 步真实步时门禁），落盘 `docs/audit/gate5b.md` 并在 `docs/DECISIONS.md` / `docs/CLAIM_LEDGER.md` 登记 `approve`（遵循 `DEC-007`/`DEC-008`）。
