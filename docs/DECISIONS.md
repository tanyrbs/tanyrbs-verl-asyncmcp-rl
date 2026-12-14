# DECISIONS — 关键架构与实验裁决日志

> Owner: **anti**（合同级变更须用户拍板）  
> Last Updated: 2026-12-14  
> Role: 集中记录重大分歧、已锁裁决与待用户拍板事项；其他文档只引用 `DEC-xxx`。

---

## 裁决总览

| decision_id | 议题 | 当前状态 | 裁决结论 / 约束 | 影响范围 | 日期 |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **`DEC-001`** | **主矩阵起点：`Arm 0 (SFT)` vs `Base W0`** | **`LOCKED BY USER`** | 主矩阵统一起点锁定为 **`Arm 0`（轻度原生 Hermes SFT，`1.0–1.5 Ep`）**，仅从 `POOL-TRAIN-CAND-6107`（735 训练环境，严格零重叠 `AWM-Unseen`）清洗/构造；合并导出须过三项硬门禁：**`lora_alpha==32`、`entropy ≥ 0.12 nats`、`BFCL v4` 较 Base 退化 `≤ 1.5 pp`**。全臂（`Arm 2b/1/2a`）同从冻结 `Arm 0` 起步确保公平对比；AutoDL 余量补 `Arm 0-RL (Zero-SFT)` 量化 SFT 净贡献。本项**不阻塞**当前真 `verl` 1-step 与 3 步 movement gate。 | `00_THESIS.md`, `TASK-matrix.md`, `ARM0_SFT`, `ARM2B/1/2A`, `RUN_REGISTRY.md` | 2026-12-14 |
| **`DEC-002`** | **`Gate 5b-Colab` Arm 诊断验收重定义** | **`LOCKED（已结合用户指令收敛）`** | 删除旧“Colab 15–25 步多臂排序”验收（`8 prompts × 1 seed` 无统计功效，见 `CLM-014`）；重定义为：**① 真 `verl v1 + Ray + TQ` 单卡 1-step 集成通过 → ② 3-step movement gate（含 10×/100× 阳性对照）通过 → ③ 完整遥测与评测通路打通 → 才允许单卡短跑**。 | `TASK-gate5b.md`, `01_CONTRACT.md`, `PHASE0_FINDINGS` | 2026-12-14 |
| **`DEC-003`** | **`lr` 合同与精度修复先后顺序** | **`LOCKED`** | 合同基线锁定 `lr = 1.0e-5`（[01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) §2）；Phase 0 中 `2e-5` / `8e-5` 仅记为 `probe` 偏离，不自动改写合同。**先修精度/部署路径**（按 `REVIEW-strict-audit` §5.4 决策树：验证 `bf16` vs `fp32` merge、原生 LoRA `merge=false` 等）；仅当精度路径无法解决且真 `verl` movement gate 仍不动时，才经 `TASK-matrix` addendum 批准将 `lr` 作为显式自变量并**全臂同步**。 | `01_CONTRACT.md`, `TASK-matrix.md`, 全臂 | 2026-12-14 |
| **`DEC-004`** | **执行框架切换：停用 custom orchestrator，全面使用真 `verl`** | **`LOCKED BY USER`** | 用户于 2026-12-14 明确拍板：**下一步实验统一走真 `verl`（`verl@9cd40aa v1 + Ray + TQ`），立即停止 custom orchestrator（`orchestrator_l4.py` / `orchestrator_v2.py`）续跑与新实验**；当前阶段不租 AutoDL、不跑 80 步。 | `01_CONTRACT.md`, `HANDOFF.md`, `TASK-gate5b.md`, 全实验 `STATUS.md` | 2026-12-14 |
| **`DEC-005`** | **Review 裁决层级与单一真相源** | **`LOCKED`** | 现行裁决优先级：[REVIEW-strict-audit-2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/reviews/REVIEW-strict-audit-2026-12-14.md)（顶层 binding 审计）> [REVIEW-doc-consistency-2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/reviews/REVIEW-doc-consistency-2026-12-14.md)（一致性补充）。旧 `REVIEW-flagship-direction-2026-12-14.md` 已归档为历史记录；现行实验事实一律以四张总表与 [PHASE0_FINDINGS_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/PHASE0_FINDINGS_2026-12-14.md) 为准。 | `02_GOVERNANCE.md`, `docs/reviews/` | 2026-12-14 |
| **`DEC-006`** | **`B_exec` 轮次惩罚准入暂缓冻结** | **`LOCKED（provisional hold）`** | `t0_audit_k4_n640.json`（`n=1,121`，`EV-ARM2B-T0-1121`）显示 `hard_4xx` 与 `dup_noop` 均低于 `rho ≥ 0.15` 门槛，`B_exec` 全部 `false`（推翻旧 192 条小样本结论，见 `CLM-010`/`CLM-011`）。在真 `verl` 生产池产出 `≥ 2,000` 条轨迹并完成整群 Bootstrap 复核前，严禁将 `B_exec` 标为已验证通过。 | `00_THESIS.md`, `TASK-matrix.md`, `CLAIM_LEDGER.md` | 2026-12-14 |
| **`DEC-007`** | **movement gate 统一 3 步 + `docs/reviews/` 降级为只读历史参考** | **`LOCKED`（用户批准）** | movement gate 合同口径统一为 **3 步**（`verl_movement_gate_3step`，含 10×/100× 阳性对照，承 `DEC-002`）；`REVIEW-strict-audit` / `REVIEW-doc-consistency` 中的「5-step movement gate」为未采纳的历史审查建议，不构成合同；movement 判定一律以权重空间 `changed_frac` + 阳性对照为准，`k3_kl_raw` 单独不得作为证据（`CLM-021`）。`docs/reviews/` 全目录降级为**只读历史参考**，现行裁决一律以本表 + 四张总表为准（重申并延伸 `DEC-005`）。 | `TASK-gate5b.md`, `docs/reviews/`, `01_CONTRACT.md` | 2026-12-14 |

---

## 变更规则

- 新增或变更 `DEC-xxx` 必须同时注明证据 ID（`EV-xxx` / `CLM-xxx`）与影响范围；
- `OPEN` 项获用户回复后，仅更新本表状态并在目标 `TASK-*.md` 同步合同，不新建平行说明文档。
