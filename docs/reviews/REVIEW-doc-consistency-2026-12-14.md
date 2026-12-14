# REVIEW — 文档 / 实验状态一致性审计（2026-12-14）

> Owner: anti（主控 / GPU owner / 裁判）  
> Status: **binding_doc_audit**（只读审计；不改变 `REVIEW-flagship-direction-2026-12-14.md` 的 binding 方向，只审查各文档是否与它一致）  
> Relation: **`REVIEW-strict-audit-2026-12-14.md`（19:15）是更新的 binding 方向裁决**；本文件只做文档一致性补充，二者冲突时以 strict audit 为准。  
> Scope: 根目录治理文件 + `docs/{audit,reviews,tasks,impl_notes,plan,reference}`  
> Method: 只读交叉核对；**未连接任何 Colab MCP；未重启/覆盖任何运行中的 kernel；未改生产代码**  
> Inputs: `HANDOFF.md`、`OWNERS.md`、`AGENTS.md`、`README.md`、`docs/tasks/*`、`docs/audit/*`、`docs/reviews/*`、`docs/impl_notes/*`、`docs/plan/*`、`git status/log`、`data/frozen/*`  
> Bottom line: 当前不是“文档有点旧”，而是**四类会直接影响下一步决策的错误**同时存在：证据效力、门禁状态、载体/数据身份、契约口径。

---

## 0. 一句话裁决

**在 C1 movement probe 通过前，仓库里所有“RSC+TIS 很稳定 / Gate 5b 已过 / Arm 1 vs Arm 2b 头对头 / 边界拒答套件有效”的表述，都不能按字面采信。**  
其中“RSC+TIS 稳定”的问题不只污染当前 `v2_cont`，也污染 v1 9 步与 Arm 1 报告；因为 `COLAB_DS_ARM1_REPORT.md` 自己记录的 `max|W-W0|=7.6e-6`（Step 6）已经低于典型 bf16 ULP，却被解释成“权重还接近 W0，所以尾部没泄漏”，而不是“部署策略可能根本没动”。

**当前最该做的不是再开一轮训练，而是三件事：**

1. **Claim freeze**：把所有 headline 声明标成 `supported / provisional / invalidated / no data`，禁止继续引用旧结论；
2. **Run registry**：把“哪个 MCP / 哪个 notebook / 哪个 run / 哪个 pool / 哪个 parent checkpoint / 哪个 SHA”固定成一张表；
3. **C1 movement probe + 原始证据拉取**：先证明“部署策略确实移动”，再谈 precision path / C3/C4。

---

## 1. 先分层：哪些是硬错误，哪些只是历史残留

| 层级 | 含义 | 处理 |
|---|---|---|
| **P0 — 会直接误导下一步动作** | 载体搞错、门禁误标、证据效力不成立、契约与 binding 方向冲突 | 立即改；改前不得开新长跑 |
| **P1 — 会误导归因或统计** | parity、lag、pool、T0 CI、Track A/B、指标主次 | 在 precision path / C3/C4 前必须统一 |
| **P2 — 历史卫生** | 旧预算、旧 top_k、旧目录归属、旧快照 | 加“superseded”横幅即可，不改历史数据 |

---

## 2. P0：会直接误导下一步的错误

### P0-1 载体 / notebook 身份不一致（最高操作风险）

| 文档 | 说法 |
|---|---|
| `HANDOFF.md` §0 | 旗舰 = `colab-mcp-3` / `Untitled3.ipynb`；对照 = `colab-mcp-2` / `scratchpad` |
| `HANDOFF.md` §3.1 | “严禁重启、重跑或写覆盖 `colab-mcp`（方案 A）与 `colab-mcp-2`” |
| `gate5b_colab.md` §1 | “主控 Colab-1（本实验）” = `colab-mcp`，固定 notebook `1eq8av6U44OrXNdlbKWjnKLC7MU2sn04E` |
| `HANDOFF.md` §2.1 | 旧载体 = `colab-mcp`，notebook `1eq8av...`；最新旗舰已切到 `colab-mcp-3` / `Untitled3.ipynb` |

**判定：P0 操作风险。** 同一份 `HANDOFF` 内部，§0 说旗舰在 `colab-mcp-3`，§3 又要求保护 `colab-mcp`；§1/§2 还保留旧 notebook。新窗口若按 §3 去连 `colab-mcp`，可能连到旧 kernel、抢 tab、甚至覆盖旧 v1 运行。

**必须做：**
- 在 `HANDOFF` 顶部加一张 **Carrier → Notebook → Run → GPU → Status** 映射表；
- 所有“`colab-mcp`”引用改成“`colab-mcp`（旧 v1，禁止写）”或“`colab-mcp-3`（旗舰，只读）”；
- 明确“禁止连接/禁止写”的清单，而不是笼统说“保护两路”。

---

### P0-2 “RSC+TIS 稳定”证据被 bf16 merge 冻结污染

| 文档 | 原话 | 问题 |
|---|---|---|
| `HANDOFF.md` §2.1 | “`RSC+TIS` 在 `lag=3..5` 下**极其稳定**（`aligned=1.000, p(S)≥0.99995, tis_clip≤0.0002, k3_adj≤0.0077`）” | 这些指标在“策略冻结”时都会自然成立 |
| `gate5b_colab.md` §4.2 | “**`RSC+TIS` 稳定性**与受限 TACA 护栏实证” | 把“策略没动”误读成“估计器稳定” |
| `COLAB_DS_ARM1_REPORT.md` §5 | “`W` still close to `W0`, `max|W-W0|=7.6e-6` at Step 6” | 这更像冻结证据，不是“尾部没泄漏”的解释 |
| `gate5b_colab.md` §2.2 Check 4 | “`merge_and_unload()` 后权重实变 `max|delta|=3.815e-06 > 0`，PASS” | 3.8e-6 远低于 bf16 ULP；“>0”只证明 fp32 里有更新，不证明部署策略移动 |

**判定：P0 证据效力问题。** `REVIEW-flagship-direction-2026-12-14.md` 只点了当前 `v2_cont`，但同一逻辑适用于 v1 9 步：

- 1-step merge `3.815e-06`；
- Step 6 `7.6e-06`；
- Step 18 `≈2.4e-05`；
- 三者同量级，均低于/接近典型 bf16 ULP（约 `6e-5–2.4e-4`）。

如果部署的 bf16 合并权重把这些 delta 舍回 `W0`，那么 `q≈p`，于是：
- `k3_adj=0`（`max(0, raw-kl_0)` 截断）；
- `tis_clip=0`（ratio≈1）；
- `p(S)≈1`、`sc_support_aligned=1.000`（支撑集几乎不变）；
- `entropy`、`r_task` 的变化只来自采样噪声/数据顺序，不来自策略学习。

**结论：在 C1 之前，v1 9 步与 v2_cont 都不能作为“RSC 稳定”的证据；Arm 1 vs Arm 2b v1 至少要先测出两臂各自的 post-merge delta，才能判断它是不是“算法差异”的证据。**  
**补充（19:14 合成 probe）：** `docs/audit/bf16_merge_ulp_2026-12-14.json` 显示，`max|Δ|=2.4e-5` 时 bf16 merge 的 `changed_frac` 随权重尺度在 `1%–10%`、`lost_frac` 在 `90%–99%`；这不是“完全冻结”，但足以让 `k3_adj` 在冷启动底噪附近不可解释。**模型级 C1 仍是必需，不能只引用合成 probe。**  
**注意：** `max|W-W0|` 目前未说明是 fp32 pre-merge、fp32 post-merge，还是 bf16 post-merge，也未说明 `W0` 是原始 Base 还是父 checkpoint。C1 必须先定义清楚。

---

### P0-3 `k3_adj=0` 被当成“零漂移”

多份表格直接写 `k3_adj=0.0000`，正文把它读成“KL 没涨/很稳定”。但 `REVIEW-flagship-direction-2026-12-14.md` 已经指出：`k3_kl_raw=0.00116 < kl_0=0.00135` 时，`k3_adj` 被 `max(0, ...)` 截成 0。  
**这不是“零漂移”，而是“raw KL 低于冷启动底噪，指标看不见”。**

**必须做：**
- 所有表同时列 `k3_kl_raw`、`kl_0`、`k3_signed = raw - kl_0`、`k3_adj = max(0, k3_signed)`；
- 正文禁止只引用 `k3_adj=0` 就下“稳定”结论；
- 止损线继续用非负 `k3_adj`，但归因时必须看 signed 值。

---

### P0-4 `tis_clip=0` 被当成“TIS 稳健”

`tis_clip=0` 与“策略冻结 / ratio≈1”完全一致，也与“TIS cap=2.0 没触发”一致；两者不能区分。  
**必须做：** 在日志里加 `ratio_p95`、`ratio_max`、`tis_active_rate`；当 `ratio_p95≈1.000` 时，明确写 **“TIS not exercised”**，不得写“TIS 稳定”。

---

### P0-5 Gate 5b 状态被两套口径撕裂

| 文档 | 说法 | 实际 |
|---|---|---|
| `HANDOFF.md` §2.1 | “Gate 5b-Colab 4 项核心冒烟全绿（勿重跑）” | 只是 4 项 P0 工程雷的 component smoke |
| `gate5b_colab.md` §2 标题 | “Gate 5b-Colab 前置核验实测结果（**已全部通过，勿重跑**）” | 同一文件 §0 又说 Arm 诊断**未通过** |
| `REVIEW-flagship-direction-2026-12-14.md` §5 | “Gate 5b-Colab 组件 smoke **部分通过**；真 `verl v1 + Ray + TQ` 1-step 仍未被证据化” | 与“全绿”冲突 |
| `CORRECTION-2026-12-14.md` C1 | “**不能写 Gate 5b 已过**” | 与“全绿”冲突 |
| `TASK-gate5b.md` Acceptance | 真 Ray+TQ 1-step、Arm 15–25 步、Arm 0/池，全部未勾 | 实际未过 |

**判定：P0 状态误标。** 正确表述应拆成三层：

1. **P0 工程雷 component smoke：4/5 项 PASS**（vLLM 64 槽、GVPO-TACA 单测、RSC 零漂移、merge 导出、2-step MCP）；
2. **真 `verl v1 + Ray + TransferQueue` 1-step：NOT EVIDENCED**；
3. **Gate 5b-Colab 整体（含 Arm 诊断、Arm 0、2,000 池）：NOT PASSED**。

---

### P0-6 仓库没有代码 / 没有 commit / 没有冻结 CSV，但多处文档默认“可复现”

| 事实 | 证据 |
|---|---|
| `src/`、`configs/`、`patches/` 不存在 | `Get-ChildItem` 无输出 |
| `tests/ds_audit/` 只有 `README.md` | 无 `gate5b_smoke.py` / reward / filter 测试 |
| `git log` 为空，所有文件 `??` | `fatal: your current branch 'master' does not have any commits yet` |
| `data/frozen/` 只有 `EXPECTED_SHA256.txt` + `README.md` | 两个 CSV 未拉取 |
| `scripts/` 只有迁移来的 `clean_awm_stage12.py`、`toy_verify_core.py` | 无训练/评测/探针脚本 |

这与以下文档直接冲突：
- `TASK-matrix.md` §3 红线 4：“代码与配置单一真相源……必须经 DS 合入 Git 仓库”；
- `README.md`：“下一步先落 `patches/` + `src/` + `configs/`”；
- `TASK-gate5b.md` Files to change：要求 `src/`、`configs/`、`patches/`、`tests/ds_audit/gate5b_smoke.py`；
- `COLAB_DS_ARM1_REPORT.md` / `gate5b_colab.md` 的所有 harness 只在 Drive/Colab。

**判定：P0 provenance gap。** 当前“Gate 5b 可复现 / 80 步可复现”的说法没有仓库级证据。先拉证据包、记 SHA256、做首个 `wip` commit，再谈复现。

---

### P0-7 T4-fp16 补丁是否回退，没有证据

`HANDOFF` §0、`gate5b_colab.md` §0、`REVIEW-flagship` §1.2 都写“此前 T4 报告是错误/过期；T4-fp16 补丁不应激活；若曾应用，先确认回退”。  
但仓库里**没有任何文件记录** `colab-mcp-3` / `colab-mcp-2` 当前是否加载了 T4 补丁、是否已回退。  
**判定：P0 未核实风险。** 在拉取原始证据时，必须同时记录：
- `nvidia-smi` 型号；
- `patch_c` / `T4-fp16` 环境变量或代码开关状态；
- 若曾应用，回退 commit/文件 SHA。

---

### P0-8 最新 binding review 不在 HANDOFF / README 的启动清单

- `HANDOFF.md` §1 只列 `REVIEW-flagship-direction-2026-12-14.md`（19:05），未列 `REVIEW-strict-audit-2026-12-14.md`（19:15）。
- `README.md` 仍写“最新裁决见 `REVIEW-flagship`”，下一步仍是“C1 movement probe → C2 3-step LR gate”。
- 但 `REVIEW-strict-audit` 明确写自己是**更新的 binding 方向裁决**，且 P0-R1/R2（证据冻结 + 仓库骨架）优先于任何 GPU 动作，F6 还要求**先修 precision 再谈 LR**。

**判定：P0 启动路径风险。** 新窗口按 HANDOFF/README 走，会跳过 strict audit 的 P0-R1/R2，并继续 LR-first。  
**必须做：** 在 `HANDOFF` §0/§1 与 `README` 顶部加“当前 binding 顺序：strict audit P0-R1/R2 → C1 → precision path → 5-step gate → C3/C4”；把 `REVIEW-flagship` 标为“19:05 方向；执行顺序已被 strict audit 修正”。

---

### P0-9 并发写入已经造成“文件存在但文档说待写”的新矛盾

| 文档 | 说法 | 实际（19:13–19:25） |
|---|---|---|
| `TAKEOVER_STATUS` §5 | 合成 ULP 探针 / C1 probe / 单测“待写/待跑” | `scripts/bf16_merge_ulp_probe.py`、`scripts/merge_movement_probe.py`、`tests/ds_audit/test_bf16_merge_ulp.py` 已存在 |
| `INDEX.md` | “6/6 tests pass；changed ~1–5% @2.4e-5” | `.pytest_cache`/pycache 显示 19:16–19:17 已跑过 |
| `REVIEW-strict-audit` §2 | `configs/` 不存在 | `configs/c1_prompts.jsonl` 已于 19:17 创建 |
| `README` | “下一步先落 `configs/`” | `configs/` 已有 C1 prompts |

**判定：P0 多写者竞态。** 这不是“谁对谁错”，而是两路 writer 在 19:13–19:25 同时写不同文件，导致任何快照都可能立刻过期。  
**必须做：** 用户指定唯一 writer；另一路只读。所有“待写/已写”状态以 `git status` + 文件时间戳 + 测试输出为准，不以文档自述为准。

---

## 3. P1：会误导归因 / 统计的错误

### P1-8 `COLAB_DS_ARM1_REPORT.md` 的 “Steps 10–20 才进入真 off-policy” 是错的

报告 §5/§6 写：

> “true off-policy drift begins in Steps 10–20 (`policy_version >= 6`)”

但配置是 `steps_per_wave=3, lag_waves=2`，每波 reset 回 lag 0–2，稳态是 3–5（训练后 4–6），**不会自然涨到 8–14**。`CORRECTION-2026-12-14.md` C2 已明确指出这一点。  
**判定：事实错误。** 必须删除/改写；否则下一轮会用“等 Step 10 以后就好了”的错误预期继续跑。

---

### P1-9 Arm 1 vs Arm 2b v1 不是干净头对头，且可能是两个近冻结策略

`COLAB_DS_ARM1_REPORT.md` §5 标题是 “Head-to-Head Comparison … Matched Steps 1–9”。但：

- Arm 1 是 `DAPO+TIS`，Arm 2b 是 `RSC+TIS`（算法不同，这是设计意图）；
- 报告没有给出两臂的 **prompt UID hash**，无法证明同数据序；
- 报告自己记录 Arm 2b `max|W-W0|=7.6e-6`（Step 6），但没有给 Arm 1 的对应值；
- 若两臂都近冻结，`kept_groups` / `r_task` 的差异主要来自 prompt 采样与数据顺序，不是算法学习。

**判定：P1 归因过度。** 可以保留为“低滞后、未筛题、rollout 级诊断”，但不得写“Arm 2b 比 Arm 1 多 25% 有效轨迹”作为算法结论。

---

### P1-10 Pool 尺寸有 35 / 160 / 320 / 2,000 四个版本，血缘不清

| 文档 | 数字 |
|---|---|
| `HANDOFF` §0 / `REVIEW-flagship` | 320-candidate `screened_k4_pool_v2.json` |
| `gate5b_colab.md` §4.3 | “对约 **160** 道训练候选跑 1 波 `K=4 = 640` 条轨迹……冻结 `screened_k4_pool_v2.json`” |
| `COLAB_DS_ARM1_REPORT.md` / `REVIEW-flagship` | Arm 1 r2 实际 `pool len=35`，SHA `37834fd5...` |
| `TASK-matrix.md` / `TASK-gate5b.md` | 最终 **2,000** 题池 |
| `docs/plan/Final_Plan` | 1,840 可解 + 160 不可解 = 2,000 |

这些可能是“候选 → K=4 筛 → 320 → 最终 2,000”的不同阶段，但文档没有一张血缘表。  
**判定：P1 数据身份不清。** 必须建 `pool registry`：`stage / path / count / SHA256 / used_by / created_at / notes`。在 320 池 SHA 未记录前，任何“同池”声明都不成立。

---

### P1-11 T0 `B_exec` 把“点估计过线”写成“统计过线”

`gate5b_colab.md` §3.1 写 `hard_4xx rho=+0.2252`、`dup_noop rho=+0.1564`，“通过 `B_exec` 门槛”。  
`CORRECTION-2026-12-14.md` C6 给出 Fisher-z 95% CI 下界约 `0.086` / `0.015`，**置信下界并不过线**；`dup_noop` 只有 15 条触发，尤其脆。  
**判定：P1 统计过度。** 在扩到 ≥640/2,000 前，`B_exec` 只能标 `provisional`。

---

### P1-12 `77.8%` 与 `77.6%` 不一致，且混入 Track A/B

`gate5b_colab.md` §3.1 写 Wave 0 总失败率 `77.6%`；§4.3 写“未筛题退化率高达 `77.8%`”。  
`CORRECTION-2026-12-14.md` C7 指出 `77.8%` 混入了边界 all-pass/all-fail，夸大了 Track A 难度。  
**判定：P1 数字不可复算。** 必须按 Track A / Track B 分开报 `all-pass / mixed / all-fail`，并从原始 192 条重新算分母；在重算前删掉 `77.8%`。

---

### P1-13 边界拒答套件与 `filter_groups` 的结构冲突没有写进 TASK

`TASK-matrix.md` §2.1 把三子类边界套件列为奖励层核心；`CORRECTION-2026-12-14.md` C7 指出：

- 8 条全合规（各 `+0.5`）→ 组方差 0 → 被 `filter_groups` 丢弃；
- 8 条全违规（各 `-1`）→ 组方差 0 → 也被丢弃；
- 只有混合组进入梯度，`+0.5` 在通过率高时几乎不进入梯度，最该学的全违规负样本也丢失。

**判定：P1 设计冲突。** 这是算法契约级问题，不是文档措辞。必须：
1. TASK 加 addendum，明确 Track B 的有效训练分布；
2. 统计分 Track A / Track B，报 `all-pass / mixed / all-fail`；
3. 决定是否为 Track B 单独放开 `filter_groups` 或改分级拒答奖励；
4. 在这些做完前，不得宣称“边界拒答套件有效”。

---

### P1-14 `TASK-matrix` 生产 LR=1e-5 与后续 probe 的 8e-5 / 1.6e-4 冲突（但 LR 不是第一杠杆）

`TASK-matrix.md` §2.3 仍写：

> “AdamW 起步 `lr = 1.0e-5`（5 步 warmup + 余弦温和降至 `5.0e-6`）”

`REVIEW-flagship-direction-2026-12-14.md` C2 原写：

> “先跑 3 步 `lr=8.0e-5`；若不够，提到 `1.6e-4` 再跑 3 步；只有 gate 通过才允许 15–18 步。”

`REVIEW-strict-audit-2026-12-14.md` F6 **修正了顺序**：在 precision path（bf16 merge / 部署路径）修好前，**不得先把 lr 提到 8e-5/1.6e-4**；否则无法区分“lr 起作用”与“precision 修复起作用”。  
**判定：P1 契约冲突 + 执行顺序风险。** 如果 `1e-5` 确实低于 bf16 merge 的有效移动阈值，那么不仅 Phase 0 gate 会冻结，**AutoDL 80 步生产矩阵按 1e-5 跑也会冻结**。但先加 LR 会把“precision 问题”和“学习率问题”混在一起。  
**必须做：**
- 先做 C1 model-level probe（含 10×/100× 阳性对照），再决定 precision path；
- 只有 precision 修不好、且 5-step movement gate 仍不移动时，才把 LR 作为**显式自变量**，并同步所有臂；
- 在用户批准 TASK addendum 前，§2.3 的 `1e-5` 仍是合同值，不得静默替换；
- 若最终改 LR，生产 80 步矩阵也必须同步，否则会冻结。

---

### P1-15 “co-primary” 与 “唯一旗舰” 两种定位并存

| 文档 | 定位 |
|---|---|
| `DS_ALGO_DECISION.md` §0/§2.2 | RSC 升为 **80 步 co-primary**，与 SFC+KL 同预算、同滞后、同数据 |
| `REVIEW-algo-decision.md` v1 | 接受 `SFC+KL` 与 `RSC+TIS` **80 步 co-primary** |
| `REVIEW-algo-decision.md` v2 | “**Flagship Primary Stack**”“主角先行” |
| `TASK-matrix.md` P1 | Arm 2b “**唯一旗舰主推**”，Arm 2a 在 P2 |
| `TASK-matrix.md` §3.2 | 仍给 Arm 2a 80 步预算，但标题是 flagship-first |

**判定：P1 定位冲突。** 这会影响 headline 口径与砍项顺序。需要一句话定死：
- 若“co-primary”：两臂同 80 步、同优先级、同评测；
- 若“flagship-first”：Arm 2b 是唯一 headline，Arm 2a 是 KL 方向对照，预算可砍。
当前文档两种都能读出来，不能留。

---

### P1-16 AWM 主指标 `Pass@1` vs `Avg@4` 冲突

| 文档 | 主指标 |
|---|---|
| `DS_ALGO_DECISION.md` §2.3 | `AWM-Unseen 250` 的 **`Pass@1`**（final checkpoint）为主；`Avg@4` 为副 |
| `TASK-matrix.md` §4.1 | **`Avg@4`** 为主指标 |
| `AGENTS.md` §4 | **`Avg@4`** + 80 环境整群 Bootstrap |
| `REVIEW-algo-decision.md` v1 | AWM-Unseen 为主指标（未区分 Pass@1/Avg@4） |

**判定：P1 统计协议冲突。** 当前应以 `TASK-matrix` + `AGENTS` 的 `Avg@4` 为准，并在 `DS_ALGO_DECISION` 顶部加 “superseded” 横幅；否则终测会按旧标准判胜负。

---

### P1-17 `DS_gate_review.md` 的目录归属表与 `OWNERS.md` 相反

`DS_gate_review.md` §3 写：

> `src/`、`patches/`、`scripts/`、`configs/` → **anti**；`docs/reviews/` → **DS**

`OWNERS.md` / `AGENTS.md` 写：

> `src/`、`patches/`、`scripts/`、`configs/` → **DS**；`docs/reviews/` → **anti**

**判定：P1 治理冲突。** `DS_gate_review.md` 是历史文档，但仍在 `docs/reviews/` 且被 `HANDOFF` §1 引用；新窗口若照它执行，会写错目录。必须在该文件顶部加：

> **Superseded:** 目录归属以 `OWNERS.md` §2 与 `AGENTS.md` §1 为准；本文件 §3 的归属表为历史草案。

---

### P1-18 Gate 7 “通过”与“本地 CSV 未核验”并存

| 文档 | 说法 |
|---|---|
| `WRAPUP` / `DS_review_results` | Gate 7 通过；CSV SHA `546c4634...` / `f590c265...` |
| `gate5b_colab.md` §2.1 | 冻结数据与源码 SHA256 6/6 一致 |
| `MIGRATION_MANIFEST.md` §2 | 两个 CSV `PENDING_DRIVE_PULL` |
| `data/frozen/` | 只有 `EXPECTED_SHA256.txt` + `README.md` |
| `REVIEW-flagship` §5 | “Gate 7 本地数据核验：未完成” |
| `AGENTS.md` §4 | Gate 7 要求本地 CSV 完成 SHA256 核验 |

**判定：P1 口径混用。** 正确拆法：
- **科学冻结**：已通过（Drive/Colab 侧，80 环境/250 题零重叠）；
- **仓库本地核验**：**未完成**（CSV 未拉入 `data/frozen/`）。
在本地 `sha256sum -c` 通过前，不得写“Gate 7 本地完成”。

---

## 4. P2：历史残留（加横幅即可，不要重写历史）

| ID | 冲突 | 文档 | 处理 |
|---|---|---|---|
| P2-19 | 预算 `122.5/131.5` → `130.5` → `114.5` → `97.5 GPU-h` | `docs/plan/Final_Plan`、`DS_ALGO_DECISION`、`REVIEW-algo-decision` v1/v2/v2.1、`TASK-matrix` | 当前权威 = `97.5`；旧数字加 “historical” 标签；`Final_Plan` 标 “historical baseline，不是当前执行矩阵” |
| P2-20 | `top_k=64, top_p=0.95` vs 当前 `top_k=63, top_p=1.0` | `DS_review_results`、`WRAPUP`、`DS审查意见`、`REVIEW-algo-decision` v1、`docs/reference/README` | 当前权威 = `63/1.0/64/64`；旧 Gate 1/2 证据是 `64/0.95`，不能直接当作新契约证据；新证据是 `gate5b_colab.md` Check 3 |
| P2-21 | “7/7 门全过” vs Gate 5b 未过 | `WRAPUP` 标题、`DS_review_results` 标题、`README` | 改成“Gate 1–4 / 5a / 6 / 7 通过；Gate 5b 未过”；`README` 删掉“7/7 + 下一步 Gate 5b”的自相矛盾 |
| P2-22 | `INDEX.md` 写 Gate 5b “等契约”、10 步/SFT/K=4/80 步 “未开始” | `docs/impl_notes/INDEX.md` | DS 更新；当前是 Phase 0 / direction corrected，不是“等契约” |
| P2-23 | `README` 下一步仍是“先落 patches/src/configs，然后 Gate 5b” | `README.md` | 改成“C1 movement probe → C2/C3/C4 → Gate 5b-Colab 完整验收 → AutoDL” |
| P2-24 | `HANDOFF` §1 读 7 份 vs `AGENTS` §2 读 6 份，清单不同 | `HANDOFF`、`AGENTS` | 以 `HANDOFF` §1 为唯一启动清单，`AGENTS` 引用它；或反之，二选一 |
| P2-25 | `WRAPUP` “当前进程已清零” vs 两路 Colab 仍活 | `WRAPUP` | 标 “2026-12-14 快照；当前 live 状态见 HANDOFF §0” |
| P2-26 | `DS_review_results` 链接指向旧项目 `D:/00_project/AsyncMCP-RL/...` | `DS_review_results` | 改成 v2 相对路径，或标 “旧归档链接” |
| P2-27 | `Arm 3A` 30 步 vs 20 步；`Arm 4` 在不同版本出现/消失 | `DS_ALGO_DECISION` vs `TASK-matrix` | 历史残留；以 `TASK-matrix` v2.1 为准 |
| P2-28 | `environment.lock` 写 `vllm_initial_lock=0.34.0`，当前要求 `0.35.0` | `environment.lock` | 已有 `vllm_target_decision` 说明；在顶部加一句“0.34.0 已否决，必须 0.35.0”即可 |
| P2-29 | `COLAB_DS_ARM1_REPORT` 是 Steps 1–9 快照，后续已有 tuned/r2 | `COLAB_DS_ARM1_REPORT` | DS 加状态横幅；“本报告不代表 tuned/r2 现状” |
| P2-30 | `TAKEOVER_STATUS` / `TAKEOVER` / `CORRECTION` 是 dual-hat 文档，非最终裁决 | `docs/impl_notes/*`、`docs/audit/TAKEOVER_STATUS` | 已有“以 binding review 为准”的横幅；再在 `CORRECTION` §3.4/§3.5 标 “superseded by C1–C6” |

---

## 5. 深度复核：最危险的因果链

把上面的数字连起来，会得到一条很清楚的链：

```text
1-step merge delta = 3.815e-06
Step 6 max|W-W0| = 7.6e-06
Step 18 max|W-W0| = ~2.4e-05
典型 bf16 ULP ≈ 6e-05 .. 2.4e-04

=> 部署的 bf16 合并权重可能大部分舍回 W0
=> rollout 看到的 q ≈ p
=> k3_kl_raw ≈ kl_0（冷启动底噪）
=> k3_adj = max(0, raw - kl_0) = 0
=> tis ratio ≈ 1 -> tis_clip = 0
=> p(S) ≈ 1 -> sc_support_aligned = 1.000
=> “RSC+TIS 极其稳定”其实是“策略没动”
```

**这条链目前是“强假设”，不是已证事实。** 需要 C1 区分三种情况：

| C1 结果 | 解释 | 下一步 |
|---|---|---|
| `fp32(W0+Δ)` 变了，`bf16(W0+Δ)` 没变 | bf16 merge 量化冻结 | 先修 merge/部署路径；LR 只在 precision 修不好且用户批准后作为显式变量 |
| 两者都没变 | 不是 ULP，问题在 optimizer/gradient/LoRA 更新 | 查 optimizer state、`requires_grad`、loss scale、grad clip；不要加 LR |
| 两者都变 | 策略确实移动，之前的 0 是低 LR/低 lag | 才允许进入 5-step movement gate |

**关键补充：** 如果 `v2_cont` 是从父 checkpoint 继续，`max|W-W0|` 的 `W0` 必须是**原始 Base W0**，而不是“继续训练前的父权重”。否则 `2.4e-5` 只是 continuation 的增量，不能代表整个策略相对 Base 的移动量；C1 必须同时报：
- `Δ_from_base = W_current - W_base`；
- `Δ_from_parent = W_current - W_parent`；
- 两者的 `max/p99/mean`、`frac changed`、`frac >0.5 ULP`。

---

## 6. 我建议的执行顺序（按优先级）

### Phase A — 今天，0 GPU：先把“真话”写进文档

1. **写 `CLAIM_LEDGER`（一页）**：列出所有 headline 声明，逐条标 `supported / provisional / invalidated / no data`，附证据路径。  
   建议放在 `docs/audit/CLAIM_LEDGER_2026-12-14.md`（anti 写）。
2. **写 `RUN_REGISTRY`（一页）**：`run_id / MCP / notebook / GPU / parent checkpoint / pool path+count+SHA / lr / l_norm / waves / lag / steps / status / evidence path`。  
   建议放在 `docs/audit/RUN_REGISTRY_2026-12-14.md`（anti 写）。
3. **修 anti 自己的文档**（不改历史数据，只加横幅/改状态）：
   - `HANDOFF` §0/§3：修 carrier 映射；把 v1 9 步“稳定”改成 “frozen-policy diagnostic”；下一步改成 C1；
   - `gate5b_colab`：§2 标题改“component smoke only”；§4.2/§4.3 加冻结警告；§3.1 标 `B_exec provisional`；
   - `WRAPUP` / `DS_review_results`：7/7 改成 “Gate 1–4 / 5a / 6 / 7”；旧 `top_k=64/0.95` 标 historical；
   - `REVIEW-algo-decision`：顶部加 “v1 superseded；当前契约 63/1.0；当前预算 97.5”；
   - `DS_gate_review` / `DS审查意见`：加 “historical；目录归属/契约以 OWNERS + AGENTS + TASK 为准”；
   - `README`：改下一步与权威顺序，删“7/7 + 下一步 Gate 5b”矛盾；
   - `TASK-matrix` / `TASK-gate5b`：加 **v2.2 addendum**（C1–C6、Phase 0 LR override、Gate 5b 状态、pool registry 要求、Track A/B 统计要求）。
4. **给 DS 发 `TASK-doc-sync-2026-12-14`**：
   - 只改 DS lane：`COLAB_DS_ARM1_REPORT.md`、`INDEX.md`、`PLAN-gate5b.md`；
   - 写 `scripts/bf16_merge_ulp_probe.py` + `tests/ds_audit/test_bf16_merge_ulp.py`；
   - 产出 `CHANGESET-doc-sync.md`；
   - 0 GPU-h，本地跑测试。

### Phase B — 只读拉证据（需要用户授权连 MCP）

5. **连 `colab-mcp-3`（只读）**，拉：
   - `metrics.jsonl`、`meta.json`、`adapter_config.json`、`optimizer.pt`（或 hash）；
   - `screened_k4_pool_v2.json`（path/count/SHA）；
   - `t0_audit_*.json`；
   - harness 脚本；
   - `nvidia-smi`、PID、T4 patch 状态。
6. **写 `COLAB_EVIDENCE_MANIFEST_2026-12-14.md` + `MANIFEST.sha256`**；确认 21 行 vs Steps 13–21 的关系（很可能是父 run 12 行 + continuation 9 行，但必须用文件证明）。
7. **不要重启、不要写、不要训练。**

### Phase C — C1 movement probe（10 分钟，CPU/GPU 均可）

8. 用固定 8–16 prompts，比较：
   - `bf16(W0)`；
   - `fp32(W0+Δ)`；
   - `bf16(fp32(W0+Δ))`；
   - 可选 `bf16(W0)+bf16(Δ)`。
9. 记录：`KL`、`max/p99/mean |ΔW|`、`frac changed`、`frac >0.5 ULP`、`mean |logp diff|`。
10. **加阳性对照**：把 Δ 放大 10×/100×，确认 probe 能检测到 >1 ULP 的变化；否则负结果不可解释。
11. 出 verdict：`bf16_frozen / optimizer_stuck / policy_moving`。

### Phase D — 只有 C1 通过才做

12. 按 `REVIEW-strict-audit` F5/F6 先决定 precision path（fp32 accumulate / 分离 rollout 副本 / unmerged LoRA）；**不要先加 LR**。
13. precision 修好后跑 **5-step movement gate**；仍不移动，且用户批准 TASK addendum 后，才把 LR 作为显式自变量。
14. C3 `lag_waves=3/4`，验证真实 `staleness_age` 落在 8–14。
15. C4 parity：同一起点（Base W0 或 Arm 0，待用户裁定）、同 pool SHA、同 `G/prompts/waves/lag/seed/l_norm/lr`、逐步 prompt UID hash、同一 50-prompt eval。
16. 更新生产契约；再谈 Gate 5b-AutoDL 与 80 步。

---

## 7. 需要用户拍板的 6 件事

1. **指定唯一 writer**：当前 `TAKEOVER_STATUS`/`INDEX`/probe 文件在 19:13–19:25 被另一路 DS/operator 并发写入；请确认该会话是“唯一执行 writer”，还是由本 anti 会话接管。两者同时写会继续制造矛盾。
2. **是否授权 anti 直接改 `HANDOFF.md` / `README.md`**（用户-owned；anti 可在授权下更新）？  
   建议：授权只加“状态横幅 + 下一步”，不改历史章节。
3. **是否授权 DS 执行 `TASK-doc-sync-2026-12-14`**（只改 DS lane + 复核现有 probe，不跑训练）？
4. **是否授权只读连接 `colab-mcp-3` / `colab-mcp-2` 拉证据**（不写、不重启、不训练）？
5. **当前 `v2_cont` 是否继续跑完？**  
   建议：如果它已接近结束且不占 C1 需要的卡，让它跑完作 frozen-policy diagnostic；如果它明显在烧配额且阻塞 C1，停掉，优先 C1。
6. **是否批准 `REVIEW-strict-audit` §5.5 的三项合同变更**（Gate 5b-Colab Arm 诊断重定义、主矩阵起点 Base W0 vs Arm 0、LR 触发条件）？  
   这决定 headline、预算与 C4 的 parity 口径。

---

## 8. 附：本审计的证据路径

- 治理：`AGENTS.md`、`OWNERS.md`、`HANDOFF.md`、`README.md`
- 任务：`docs/tasks/TASK-matrix.md`、`docs/tasks/TASK-gate5b.md`
- 审计：`docs/audit/gate5b_colab.md`、`docs/audit/WRAPUP_2026-12-14.md`、`docs/audit/DS_review_results.md`、`docs/audit/TAKEOVER_STATUS_2026-12-14.md`、`docs/audit/EXP-2026-12-14-async-drift-sweep.md`
- 评审：`docs/reviews/REVIEW-flagship-direction-2026-12-14.md`、`docs/reviews/REVIEW-algo-decision.md`、`docs/reviews/DS_gate_review.md`、`docs/reviews/DS审查意见.md`
- 实现报告：`docs/impl_notes/COLAB_DS_ARM1_REPORT.md`、`docs/impl_notes/CORRECTION-2026-12-14.md`、`docs/impl_notes/TAKEOVER-2026-12-14.md`、`docs/impl_notes/DS_ALGO_DECISION.md`、`docs/impl_notes/INDEX.md`、`docs/impl_notes/PLAN-gate5b.md`
- 本地事实：`git status --short`、`git log`、`data/frozen/`、`scripts/`、`tests/ds_audit/`

---

**裁决：文档一致性审计成立。**  
**不改变** `REVIEW-strict-audit-2026-12-14.md` 的 binding 顺序（P0-R1/R2 → C1 → precision path → 5-step movement gate → C3 → C4 → C5/C6）；  
**新增** 一条硬约束：**任何文档在写出“稳定 / 通过 / 头对头 / 有效”之前，必须先查 `CLAIM_LEDGER`；没有证据的声明一律标 `provisional` 或 `invalidated`。**
