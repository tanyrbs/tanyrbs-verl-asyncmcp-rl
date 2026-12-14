# REVIEW-algo-decision

> Reviewer: anti (Architect / Orchestrator)  
> Date: 2026-12-14  
> Target: `docs/impl_notes/DS_ALGO_DECISION.md`

> **Superseded（2026-12-14 19:05+，部分）**：本文件 v1 的 `top_k=64, top_p=0.95`、`130.5 GPU-h`、`Tier 1 108` 均为历史口径；当前契约以 `AGENTS.md` / `docs/tasks/TASK-matrix.md` 的 `top_k=63, top_p=1.0, topk_log_probs=64, max_logprobs=64` 与 `~97.5 GPU-h` 为准。v2/v2.1 addenda 仍有效；v1 正文仅作历史依据。文档冲突见 `docs/reviews/REVIEW-doc-consistency-2026-12-14.md`。

## Verdict
**approve (with 3 architectural refinements locked into `docs/tasks/TASK-matrix.md` & `docs/tasks/TASK-gate5b.md`)**

## Findings
- **[major — resolved in TASK-matrix]** `DS_ALGO_DECISION.md` §5.2 仍按 `TIS + MC 逆向 KL` 评估 `RSC` 实现风险；但在已锁定的 `top_k=64, top_p=0.95` + `processed_logprobs`（Gate 2 实证支撑集和 `1.000000`）下，1-sample full-vocab MC 无法与 `use_fused_kernels=true` 兼容且带采样方差/重算 RNG 风险。**修正**：主线 `Arm 2b` 升级为基于 `[N, 64]` `student_topk_log_probs` 的**闭式零方差支撑集逆向 KL** $D_{\mathrm{KL}}(p^S \| q)$（5 行代码、零方差、100% 兼容 `use_fused_kernels=true` 与 `11.98 GiB` 显存路径）。
- **[major — resolved in TASK-matrix]** `Arm 2a (SFC+KL, w/o IS)` vs `Arm 2b (RSC+TIS)` 同时改变了 KL 方向与是否带 TIS，属于论文推荐配置的**体系级双主力对决**，不能宣称纯 KL 方向消融。**修正**：在 `TASK-matrix.md` 明确标注 `Arm 2a vs 2b` 为体系级 co-primary 对决，并将 `Arm 3B-high (20+20)` 双方统一锁定为 **`w/o IS`**（`SFC+KL w/o IS` vs `RSC w/o IS`），零额外卡时补齐纯 KL 方向单变量消融（彻底闭环 P0-7）。
- **[minor — resolved in TASK-matrix]** `130.5 GPU-h` 仅留 `9.5 GPU-h` 缓冲，略低于 10–15 GPU-h 安全线；且 Step-20 止损若跑全量 1,124 题 Irrelevance 耗时偏长。**修正**：明确 **Tier 1（108 GPU-h 核心闭环）优先于 Tier 2（22.5 GPU-h 消融）** 的执行顺序，将砍项顺位细化为 `Arm 4 (-5) → Arm 3B-high (-10) → Arm 3A (-2.5) → Zero-SFT (-8.75)`，并将 Step-20 止损的拒答监控锁定为 50 题快速 `BFCL Irrelevance` 探针（`< 30 s`）。

## Evidence checked
- `docs/impl_notes/DS_ALGO_DECISION.md`
- `2611.21791v1.pdf`（RSC 原文 Eq. 2–8, Proposition C.15）
- `docs/audit/DS_review_results.md`（Gate 2 `support_mass=1.000000` & Gate 3 `11.98 GiB` Fused LM-Head 实测）

## Decision rationale
1. 接受 `Dr.GRPO` 保持不变（保护 `+0.5/-1.0` vs `+1.0/-1.0` 的 `0.75×` 比例、防小 `G=8` 离散奖励 `std` 放大噪声、零额外混淆）。
2. 接受 `SFC+KL (Arm 2a)` 与 `RSC+TIS (Arm 2b)` **80 步 co-primary + 预注册判定与 Step-20 止损线**：既正面回应了面试官关于 RSC 6 个 Agentic 基准的合理质疑，又保留了 SFC+KL 稳健保底，且“预注册让数据决定 headline”比预设单一主线更具一线研究团队质感。
3. 预算锁定 `130.5 GPU-h ≤ 140 GPU-h`，不重跑已过 7 门。

## Next action
1. DS 按已更新的 `docs/tasks/TASK-gate5b.md`（已加入 `RSC` 的 `ppo_kl / resp_len / entropy / irrelevance` 监控要求与闭式支撑集逆向 KL 契约）提交 `PLAN-gate5b.md` → `CHANGESET-gate5b.md`；
2. 仍严禁在 Gate 5b + 10 步步时门禁全绿前启动 80 步矩阵。

---

## v2 Final Convergence Addendum (2026-12-14 — Locked & Awaiting User Go)

> Basis: `biechi.github.io/blog/{score-centering, offpolicy-proximal-kl, rsc}` + `verl@9cd40aa` source audit (`score_centering.py / core_algos.py / logprob_utils.py`) + 2× Google Deep Research red-team audits + Product Owner priority directive.

### Final Architectural Rulings (Superseding v1 Where Updated)
1. **Flagship Primary Stack（主角先行）**：
   - **Async Layer Hero**：**`RSC + TIS`**（`top_k=63, top_p=1.0, topk_log_probs=64` 零尾偏置精确支撑 + 闭式支撑外护栏逆向 KL $D_{\mathrm{KL}}(p^S\|q) + 0.5\,(-\log p_\theta(S))$ `fp32 logsumexp` + 常数 `β=0.01` 不裁剪 + `TIS cap=2.0` 先加权后中心化；`Arm 2a SFC+KL` 改为 AdamW `β₀=0.08`）。
   - **Advantage / Credit Layer Hero**：正式以 **`GVPO-Calibrated Turn-Aware Dr.GRPO + TACA Projection`**（`γ=1.0`、`b_exec=0.20`、`c_hard=0.25`、`b_max=0.20`、`A_clip=2.5`、`loss_agg_mode="seq-mean-token-sum-norm"`、`filter_groups` 仅按 $R_i^{\text{term}}$ 过滤）替换平铺 `Flat Dr.GRPO`；**明确否决 `GiGPO` / `Dr.GiGPO` 及一切 `db_hash` 锚点族**。
   - **Reward Layer（直击 `BFCL v4`）**：升级为**确定性状态验证双轨奖励 + 三子类边界拒答/追问套件**（`State-Deficient` + `Tool-Missing` + `Param-Missing`，零 LLM-Judge 噪声，零正向过程分）。
2. **Cross-Report Conflict Resolutions**：
   - `loss_agg_mode` 锁 **`seq-mean-token-sum-norm`**（禁 `token-mean`，防止长失败轨诱发负工具信用坍缩）；
   - Score Centering 锁 **`top_k=63, top_p=1.0, topk_log_probs=64`**（$Q_{\text{tail}}\equiv 0$ 零尾部近似偏置，同时触发 `logprob_utils.py` rank-64 `-inf` 完整支撑证明，避开 `k=128` 双倍扣减 24GB 4090 KV Cache）。
3. **3-Phase Priority Execution Ladder（`≤ 140 GPU-h`）**：
   - **Phase 1（`~37.5 GPU-h`）**：T0 离线遥测区分度审计 + Gate 5b + 10 步门禁 → `Arm 0` → **旗舰 `Arm 2b (RSC+TIS + GVPO-TACA)` 80 步优先跑完并立即评测**；
   - **Phase 2（累计 `~114.5 GPU-h`，余量 `~25.5 GPU-h`）**：`Arm 1 (DAPO+TIS)` → `Arm 2a (SFC+KL)` → `Arm 0-RL (Zero-SFT)` → 全量终测（`AWM-Unseen Avg@4` 80 环境整群 Bootstrap `|Δ|≥3.0 pp & 95% CI≠0` + `BFCL v4` Path B 离线确定性全集 3 次均值）；
   - **Phase 3（Optional Backlog，有时间/余量再补）**：`Arm 3C`（Step 0 起跑 50 步 `Flat Dr.GRPO` 对照）→ `Arm 3A`（20 步朴素奖励）→ `Arm 3B-high`（高压纯 KL 方向）；若未补 `Arm 3C`，严禁宣称 `GVPO-TACA` 孤立 `+X pp`。
4. **Stop-Loss & P0 Engineering Fixes**：
   - 废除易误杀 `RSC+TIS` 的 `actor/ppo_kl > 0.05`，重构为扣除 `kl_0` 的 **`rollout_corr/k3_kl` + `D_KL(p^S||q)` 两级复合止损**；
   - Gate 5b 新增 4 项 P0 排雷：`agent_loop.py:168`、`v1/trainer_base.py` 防覆写 `top_k=-1`、`vllm#42259/#72138` 64 槽唯一性与 KV blocks 核验、`verl#6380` 完整合并 HF 权重导出校验。
5. **Execution Hold**：上述最终定型已落盘至 `docs/tasks/TASK-matrix.md`、`docs/tasks/TASK-gate5b.md`、`AGENTS.md`、`HANDOFF.md`；**当前暂停开工，待用户发出开工指令后再通知 DS 启动 `PLAN-gate5b.md`**。

---

## v2.1 Colab-First Pre-Validation Addendum (2026-12-14 — Approved & Locked)

> Basis: Product Owner directive to fully validate all arms, logs, and algorithm refinements across parallel Colab GPUs (7–8h windows each) before renting AutoDL 4×4090; Gate 3 already verified 1×L4 (`22 GiB`) runs 8K `Qwen3-4B` + LoRA + Fused LM-Head + `score_centering` at `11.98 GiB`.

### Approved Two-Tier Execution Architecture
1. **Phase 0 (Parallel Colab Pre-Validation & Asset Prep — 0 AutoDL GPU-h)**：
   - 将 `Gate 5b` 拆分为 **`Gate 5b-Colab`**（单卡排完 4 个 P0 工程雷、5xx `failure_keys`、`RSC+TIS/SFC+KL/GVPO-TACA` 端到端验签）+ **`Arm 0` 合并权重与三子类边界池制备** + **T0 离线遥测审计** + **Base/SFT 评测** + **并行 4 实例对 `Arm 2b / 2a / 1`（及可选 `Flat Dr.GRPO`）各跑 15–25 步深度日志诊断与 `β₀` 梯度比标定**。
   - 效果：将 AutoDL 4×4090 的 Phase 1+2 核心生产预算从 `~114.5 GPU-h` 进一步压降至 **`~97.5 GPU-h`**（余量扩大至 **`~42.5 GPU-h`**），且上 AutoDL 后直接零排错满速开跑 80 步。
2. **4 Hard Parity & Hygiene Guardrails（Colab → AutoDL）**：
   - Colab 诊断必须保持 **`G=8` 不缩减**并显式用 `Deque` 模拟 `a ≈ 8–14` 滞后；
   - **严禁将 Colab 15–25 步预演结果混入 AutoDL 80 步终局对比表**（仅复用经 SHA256 验签存 Drive 的 `Arm 0` 合并权重、2,000 题池及 Base/SFT 确定性基线分）；
   - Colab 所有调参/算法改写必须回写 Git 仓库并通过 `tests/ds_audit/` 回归；
   - 上 AutoDL 4×4090 仍须先过 `5–10 min` 的 **`Gate 5b-AutoDL`**（专验单卡测不了的 `fsdp_size=4` 多卡权重同步、4090 KV blocks 与 10 步真实步时）。
3. **Execution Hold**：已同步更新 `TASK-matrix.md`、`TASK-gate5b.md`、`AGENTS.md`、`HANDOFF.md`；仍保持**暂停开工态**，等用户正式指令再启动 DS。
