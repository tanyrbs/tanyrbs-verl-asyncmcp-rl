# 00_THESIS — 项目立意、科学问题、算法主线与成败判据

> Owner: **anti**（重大变更须用户批准）  
> Last Updated: 2026-12-15  
> Role: **顶层权威①**（仅定义“做什么、为什么做、做到什么算赢”；实时实验状态一律查 [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) 与 [CLAIM_LEDGER.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/CLAIM_LEDGER.md)，本文不写任何实时运行数字）

---

## 1. 项目立意与核心科学问题

本项目面向 **多轮有状态 MCP 工具调用智能体**（底座 `Qwen3-4B-Instruct-2507` + `verl@9cd40aa` + `OpenEnv@be4c714` AWM-1K），解决单机中等算力（`4×RTX 4090`、`≤ 140 GPU-h` 硬预算）下异步离策略强化学习的两大耦合瓶颈：

1. **异步离策略更新稳定性（Policy Update Layer）**：多轮长尾工具交互导致 rollout 与 learner 存在显著滞后（目标稳态 `a ≈ 8–14`）；传统乘性截断（PPO/DAPO + IS）在高滞后与低熵工具词上存在方差膨胀或基线漂移。核心科学问题：**在精确 top-k 支撑集截断下，闭式支撑外护栏逆向 KL + 权重先于中心化得分中心化（`RSC+TIS`）能否在长滞后多轮工具智能体上稳定优于传统乘性基线（`DAPO+TIS`）与前向 KL 对照（`SFC+KL`）？**
2. **多轮确定性信用分配与防坍缩（Reward & Credit Layer）**：稀疏终局分在多轮 SQLite 状态环境中存在两类退化——① 合法探索/自愈轮被误伤、幻觉工具或非法改库难定位；② 缺乏不可解/缺工具/缺参拒答约束导致在 `BFCL v4` Irrelevance 与 Miss-Func/Miss-Param 上严重崩塌。核心科学问题：**零 LLM-Judge、零正向过程分的确定性双轨奖励 + 三子类边界拒答套件 + `GVPO-TACA` 信用分配能否在不伤害可解题准确率的前提下显著提升多轮执行与边界拒答能力？**

---

## 2. 锁定算法主线（三层架构）

> 精确实现与数值不变量见 [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md)；详细矩阵与消融顺序见 [TASK-matrix.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-matrix.md)。

1. **奖励层（确定性状态验证双轨奖励 + 三子类边界拒答，零正向过程分）**：
   - **Track A（可解有状态执行，~82%–85%）**：SQLite 终态通过确定性校验器给 `+1.0`，否则 `-1.0`；逐工具调用记录 `ToolCallRecord(http_status, db_hash_before, db_hash_after, tool_name, args_hash)`。
   - **Track B（三子类边界拒答/追问套件，~15%–18%，仅从 735 训练环境构造）**：涵盖 `State-Deficient`、`Tool-Missing`、`Param-Missing`；合规拒答且全程 `ever_mutated_db=False` + 无假成功给 `+0.5`，任何违规改库/编造工具/假成功判 `-1.0`。
2. **优势与多轮信用分配层（`GVPO-Calibrated Turn-Aware Dr.GRPO + TACA Projection`）**：
   - 明确否决 `GiGPO / Dr.GiGPO` 与一切 `db_hash` 锚点族；
   - 无折扣无 `std` 组中心化（`γ=1.0`，`filter_groups.metric="r_task"` 仅保留终局方差 `>0` 的混合组）；
   - 轮次三分类：$\mathcal{B}_i^{\text{hard}}$（违规改库/幻觉工具，$-c_{\text{hard}}$，`c_hard=0.25`）、$\mathcal{B}_i^{\text{exec}}$（经 T0 显著性校验确认的执行错/重复空转，$b_{\text{exec}}=0.20$；当前规则状态见 [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md) `DEC-006`）、$\mathcal{G}_i$（合法探查/写库/自愈轮）；
   - 受限 TACA 工具 token 非负投影（`b_max=0.20`, `A_clip=2.5`，坏轮永不抬正，观测段恒 `0`）。
3. **异步策略更新层（主推 `Arm 2b: RSC+TIS`）**：
   - **旗舰 `Arm 2b`（`RSC+TIS`）**：Weight-then-Center 得分中心化 + `Token-TIS(cap=2.0)` + 常数 `β=0.01` 不裁剪闭式支撑外护栏逆向 KL：
     $$\widetilde{D}_{\mathrm{KL}}^{\mathrm{rev}}(p_\theta \| q) = D_{\mathrm{KL}}(p^S \| q) + 0.5\bigl(-\log p_\theta(S)\bigr)$$
   - **核心对照**：`Arm 1 (DAPO [0.2, 0.28] + TIS 2.0)`、`Arm 2a (SFC+KL, w/o IS)`、`Arm 0-RL (Zero-SFT)`；`Phase 3`（`Flat Dr.GRPO` / `Arm 3A` / `Arm 3B-high`）按算力余量选跑。

---

## 3. 目标指标与硬件预算边界

### 3.1 双主战场指标（详见 [01_CONTRACT.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) §4）
- **主战场 1 — `BFCL v4`（Path B 离线确定性全集）**：`Multi-Turn`（800 题四子类：`base / miss_func / miss_param / long_context`）+ `Hallucination`（1,124 题）+ `Live` + `Non-Live` + `Memory`（465 题）；公开注明离线环境不含外网 `Web Search (200)`；可解题误拒率 `< 2%`。
- **主战场 2 — 冻结 `AWM-Unseen`（80 环境 / 250 题，`POOL-AWM-UNSEEN-250`）**：`Avg@4`（双报 Peak & Final）+ **80 环境整群配对 Bootstrap（`B=10,000`）**。

### 3.2 两级算力与 `≤ 140 GPU-h` 硬预算
- **Phase 0（单卡 Colab / 预演）**：0 AutoDL 租金；仅做工程去风险（真 `verl v1` 1-step、3-step movement gate、Base/SFT 资产制备与基线评测），**严禁与 AutoDL 80 步正式结果混表**。
- **Phase 1–2（AutoDL `4×RTX 4090` 生产主线）**：硬预算 **`≤ 140 GPU-h`**（Phase 1+2 精算 `~97.5 GPU-h`，预留 `~42.5 GPU-h` 缓冲与 Phase 3 选跑空间）；降级顺位见 [TASK-matrix.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-matrix.md) §3.2。

---

## 4. 成功 / 失败判据与归因红线

| 维度 | 明确成功（Win / Pass） | 胶着 / 退化 / 失败（Fail / Kill） |
| :--- | :--- | :--- |
| **终局胜出判据** | `AWM-Unseen` 上 `\|Δ Avg@4\| ≥ 3.0 pp` 且 80 环境整群 Bootstrap 95% CI 不含 0，同时 `BFCL v4 Multi-Turn (800)` 无 `> 1.5 pp` 显著退化 | 若 `AWM-Unseen` 跨 0，可补测至 `Avg@8`；仍跨 0 则诚实报统计等价，改由 `BFCL Multi-Turn (800)` 四子类 + `Irrelevance` + 行为/稳定性指标联合决断 |
| **训练熔断红线** | Step 1 起无极端异常（`k3_kl_raw ≤ 1.0`、`sc_train_head_mass ≥ 0.80`、无 `NaN/Inf`），Step 10 后在扣除 `kl_0 (median)` 的 `k3_kl_adj` 与 `D_KL(p^S\|\|q)` 安全区内持续有效更新 | 两层熔断（`DEC-008`）：Step 1 起触极端灾难杀（`NaN/Inf` / `k3_kl_raw > 1.0` / `sc_train_head_mass < 0.80`），或 Step 10 后连续 3 步触稳态硬杀（`k3_kl_adj > 0.25` / `D_KL(p^S\|\|q) > 0.20` / TIS 触顶 `>35%`）或联动崩塌杀（`k3_kl_adj > 0.10` 且奖回撤 `>30%` / 格式 `<70%` / 熵相对固定 probe `ent_0` 异常 / 探针跌 `>5 pp`） |
| **工程放行判据** | AutoDL 4 项 GO 门全绿（`Gate 5b` 两阶段 + `Gate 7` 本地 CSV 核验 + 10 步真实步时 + 终测协议锁定） | 任一门未绿即 **AutoDL 80 步 No-Go** |
| **归因与简历红线** | 仅引用 [CLAIM_LEDGER.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/CLAIM_LEDGER.md) 中 `verified` 的硬数字与对照臂 | 严禁把 smoke、Phase 0 单卡短跑、non-parity 诊断或未跑的 `Arm 3C` 归因写进 headline 或简历 |

---

## 5. 端到端六步执行路线图（顶层计划）

> 遵循 `DEC-001`（`Arm 0` 轻度 SFT 统一起点）、`DEC-002`/`DEC-007`（3 步 movement gate）、`DEC-003`（精度优先于 `lr`）、`DEC-004`（全面切换真 `verl@9cd40aa v1 + Ray + TQ`）；详细验收合同见 [TASK-gate5b.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-gate5b.md) 与 [TASK-matrix.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-matrix.md)。

| 阶段 | 核心工作 | 算力 | 硬放行门槛（不过不进下一步） |
| :---: | :--- | :---: | :--- |
| **Step 1** | **DS 交付真 `verl` 代码骨架**（`PLAN-gate5b-verl.md` 已归档至 `docs/archive/2026-12-15/`；双 YAML、`src/` 插件与 KL 钩子、`patches/verl_9cd40aa_gate5b.patch`、脚本、`tests/ds_audit/gate5b_smoke.py`、`CHANGESET-gate5b.md`） | 0 GPU | 本地 `pytest tests/ds_audit/` 全绿 + anti 审 `TASK + CHANGESET + 关键 hunk` 出具 `approve` |
| **Step 2** | **真 `verl` 单卡 1-step 集成门禁**（`verl_gate5b_1step`：`verl v1 + Ray + TQ + vllm==0.35.0` `2×2` 1-step + 人为注入 5xx） | 1×GPU (~20m) | 退出码 `0`；4 项 P0 工程雷全绿（`top_k=63` 零覆写、64 槽零重复、`sc_support_aligned==1.0`、`lora_alpha==32`）；`r_task` 过 `agent_loop_tq.py:231` 且 5xx 进 `failure_keys`；`/dev/shm` 零泄漏 |
| **Step 3** | **真 `verl` 3 步 Movement Gate**（`verl_movement_gate_3step`：合同 `lr=1e-5` 跑 3 步 + 10×/100× 阳性对照，比对 `bf16`/`fp32` merge 及必要时原生 LoRA 路径） | 1×GPU (~30m) | 阳性对照显著通过；真实 3 步部署权重 `changed_frac ≥ 5%` 且固定 prompt logp 偏移显著高于底噪；不达标按 `DEC-003` 先定型精度路径，不先抬 `lr` |
| **Step 4** | **基线评测 + `Arm 0 (SFT)` 制备与筛池 + 真 `verl` 高滞后短跑**：① 测 `Base`（`AWM Avg@4` + `BFCL v4` Path B `≥32K`）；② 清洗 735 训练环境构造轻度 `Arm 0` 并测基线分；③ 基于 `Arm 0` 跑 `K=4` 冻结生产池（含三子类均衡/`param_missing` 与全候选 outcome）并留存轨迹级 JSONL（`≥2,000` 轨迹）整群 Bootstrap 敲定 `B_exec`（`DEC-006`/`DEC-008`）；④ 单卡真 `verl` 高滞后（`a≈8–14, G=8`）10–15 步短跑与 `Arm 2a` `β₀` 标定 | 1×GPU (0 AutoDL 租金) | `Base`/`Arm 0` 分数带 SHA 落盘；`Arm 0` 过 `lora_alpha==32`、`entropy ≥ 0.12`、`BFCL` 退化 `≤ 1.5 pp`；生产池过三子类组成与 SHA 冻结；高滞后短跑验收 `staleness_age` 分布（`a≈8–14`）且零崩塌 |
| **Step 5** | **AutoDL `4×RTX 4090` 生产矩阵（`≤ 140 GPU-h`）**：`Gate 5b-AutoDL` + 10 步步时 → 统一 `Arm 0` 起步 80 步（`Arm 2b` → `Arm 1` → `Arm 2a`）→ 全量终测 + 20 步 `colocate_async` 探针 → 余量优先补 `Arm 0-RL (Zero-SFT)` 与 `Arm 3C (Flat Dr.GRPO)` | 4×4090 (`≤ 140 GPU-h`) | 4 卡峰值显存 `<18.5 GiB`、步时 `≤0.30 GPU-h`（超线按 `TASK-matrix` §3 降级）；完成 80 环境整群 Bootstrap + `BFCL` 3 次均值 |
| **Step 6** | **证据收官与简历/论文口径对齐**：全部终测数字按 `path + SHA256` 登记 `CLAIM_LEDGER`（`verified`），替换全部占位分 | 0 GPU | 对外呈现的每一项指标与消融均具备仓库可复核 SHA256 证据 |
