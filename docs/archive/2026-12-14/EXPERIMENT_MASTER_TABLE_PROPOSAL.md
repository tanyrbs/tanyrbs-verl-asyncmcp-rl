> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/runs/arm2b/EXPERIMENT_MASTER_TABLE_PROPOSAL.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# 给总控的实验总表提案（Arm 2b owner → anti/总控）

> Owner: Arm 2b owner
> Date: 2026-12-14
> Status: **proposal / reminder**，不是 binding 裁决
> 边界：本文只写 `docs/impl_notes/runs/arm2b/**`；`docs/audit/`、`docs/tasks/`、`HANDOFF.md`、`README.md` 仍由总控/anti 所有。
> 目的：把“实验记录”从 6 份互相矛盾的文档，收口成 **一张主表 + 三张附表**；其他文档只引用 ID，不再复制数字。  
> **19:55 real-data update**：v2 14 行（global 12）、v2_cont 27 行（global 27）；pool 35 是最终筛后池（SHA `37834fd5...`，Arm 1 r2 同 SHA）；T0 1,121 条中 `hard_4xx` rho `0.1043`、`dup_noop` `0.0661`，B_exec 不通过。

---

## 0. 总控请注意（先看这 5 行）

1. **不要再新增第 7 份状态文档。** 现在 `HANDOFF`、`README`、`TASK-matrix`、`TASK-gate5b`、`gate5b_colab`、reviews、run card 各写一份状态；再加一份只会继续漂移。
2. **请建立并拥有四张表**：`RUN_REGISTRY`（一行一个 run）、`POOL_REGISTRY`、`CLAIM_LEDGER`、`DECISIONS`。放在 `docs/audit/`，由 anti 维护。
3. **请让其他文档只引用 ID**：`run_id` / `pool_id` / `claim_id`；不要再复制 `k3_adj`、`pool=35/320`、`7/7`、`lr=8e-5` 这些数字。
4. **请先应用 `ARM2B_DOC_PATCH.md` P0–P11**（或授权我改 §2.1/README/gate5b/TASK 的对应段落），否则总表和旧文会继续打架。
5. **请给证据拉取授权**：Drive/Colab 的 raw `metrics.jsonl`、`meta.json`、`latest_lora/`、`optimizer.pt`、`adapter_config.json` 不拉，Arm 2b 永远只能是 `UNVERIFIED`。

---

## 1. 为什么现在必须做总表

当前同一件事有多个版本：

| 事实 | 文档 A | 文档 B | 冲突 |
| :--- | :--- | :--- | :--- |
| Gate 状态 | `README` “7/7 通过” | `REVIEW-strict-audit` “Gate 5b 未过” | 新窗口会误判 |
| Arm 2b “稳定” | `HANDOFF` §2.1 “lag=3..5 极其稳定” | `REVIEW-strict-audit` F2 “恒等式 + 截断” | 把自检当算法结论 |
| pool | `gate5b_colab` 160 | `msg_7f` 320 / `TAKEOVER_STATUS` 176 | 35/160/176/320/2,000 血缘不清 |
| 起点 | `REVIEW-flagship` Base W0 | `TASK-matrix` Arm 0 | 主矩阵起点不确定 |
| lr | `TASK-matrix` 1e-5 | `REVIEW-flagship` 8e-5/1.6e-4 | 合同与 probe 混写 |
| 运行状态 | 19:05 文档 “仍在跑” | 19:15 连接 false | 用过期快照背书 |
| 21 行 | “Steps 13–21” | 文件 21 行 | 父 run + continuation 未证明 |

这些不是“措辞问题”，是**同一事实没有单一 owner/单一状态**。总表的价值就是让每个数字只有一个家。

---

## 2. 建议的总表结构

### 2.1 主表 `RUN_REGISTRY`（一行一个 run）

| 列 | 说明 |
| :--- | :--- |
| `run_id` | 唯一 ID，如 `arm2b_rsc_gvpo_v2_cont` |
| `arm` | `2b` / `1` / `2a` / `0` / `Base` |
| `status` | `planned / running / snapshot-only / completed / failed / superseded` |
| `carrier_mcp` | `colab-mcp-3` 等 |
| `notebook` / `gpu` | `Untitled3` / `L4 22.5GB` |
| `parent_checkpoint` | `W0_base` / `W0_parent:step12` / `Arm0` |
| `start_point` | Base W0 / Arm 0 / continuation |
| `pool_id` | 引用 `POOL_REGISTRY`，不直接写 35/160/320 |
| `G` / `prompts_per_step` / `steps_per_wave` / `lag_waves` / `max_turns` / `seed` | 配置 |
| `l_norm` / `lr` | 合同值或 probe 值（必须标 `contract` / `probe`） |
| `steps_done` / `last_step` / `last_seen_utc` | 完成到哪、最后确认时间 |
| `evidence_id` | 引用 `EVIDENCE_MANIFEST` |
| `claim_status` | `verified / provisional / invalidated / none` |
| `notes` | 例外与警告 |

> 不建议把每一步的 `r_task/k3_adj/...` 都塞进主表；主表只放 summary，逐 step 数据引用 `metrics.jsonl` + SHA。

### 2.2 附表 `POOL_REGISTRY`

| 列 | 说明 |
| :--- | :--- |
| `pool_id` | `pool_2b_v1_unfiltered` / `pool_v2_k4_35` 等 |
| `stage` | candidate / screened / production |
| `candidate_count` | 160 / 176 / 320 等 |
| `K` | 4 |
| `final_count` | 35 等 |
| `path` | Drive/local path |
| `sha256` | 完整值；没有就 `UNVERIFIED` |
| `used_by` | `arm2b_v1` / `arm2b_v2_cont` / `arm1_r2` |
| `created_at` / `notes` | 时间与血缘 |

**这张表是解决“35 / 160 / 176 / 320 / 2,000”争议的唯一地方。**

### 2.3 附表 `CLAIM_LEDGER`

| 列 | 说明 |
| :--- | :--- |
| `claim_id` | `claim_rsc_stable` / `claim_gate5b_passed` 等 |
| `run_id` | 关联 run |
| `claim` | 一句话结论 |
| `status` | `verified / provisional / invalidated` |
| `evidence` | `path + sha256 + step range` |
| `owner` / `date` | 谁负责、何时 |
| `supersedes` | 被哪条替代 |

**所有“稳定 / 通过 / 更好 / 有效”必须先在这里有行，才能进文档/简历。**

### 2.4 附表 `DECISIONS`

| 列 | 说明 |
| :--- | :--- |
| `id` | `D1` 等 |
| `decision` | 起点 / Gate 5b 重定义 / lr 变更 |
| `options` | 可选项 |
| `chosen` | 用户/总控选择 |
| `owner` / `date` | 谁拍板 |
| `impact` | 影响哪些 run/文档 |

**没有 `DECISIONS` 行，不要开新 run。**

---

## 3. 一个 `v2_cont` 示例行

| run_id | arm | status | carrier | GPU | parent | start | pool_id | config | l_norm/lr | steps | evidence | claim |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `arm2b_rsc_gvpo_v2_cont` | 2b | `snapshot-only` | `colab-mcp-3` / `Untitled3` | L4 22.5GB | `W0_parent?` | continuation | `pool_unknown` | 8/8/3/2/6/2026 | 512 / 2e-5 (probe?) | 21 行（可见 13–21） | `EV-2B-002` (`UNVERIFIED`) | `provisional` |

`?` / `pool_unknown` / `UNVERIFIED` 是允许的；**不要为了好看填数**。

---

## 4. 状态词与证据规则（建议写进 `RUN_REGISTRY` 表头）

1. `running` 必须有 **PID + 时间戳 + 日志**；没有就写 `snapshot-only`。
2. 没有 `path + sha256` 的数字，`claim_status` 只能是 `provisional`。
3. `W0` 必须写 `W0_base` 或 `W0_parent`；`ΔW` 必须写 `premerge / postmerge_fp32 / postmerge_bf16`；禁止裸写 `max|W-W0|`。
4. `lr` 必须标 `contract(1e-5)` 或 `probe(2e-5/8e-5/1.6e-4)`；probe 不能悄悄替换合同。
5. `pool` 只引用 `pool_id`；35/160/176/320/2,000 只在 `POOL_REGISTRY` 出现。
6. 旧描述从当前段落删掉，原文进 `SUPERSEDED`；raw 数据/日志/checkpoint 永不删。

---

## 5. 总控落地顺序（建议）

1. 在 `docs/audit/` 建 `RUN_REGISTRY.md` + `POOL_REGISTRY.md` + `CLAIM_LEDGER.md` + `DECISIONS.md`；先允许 `UNVERIFIED`。
2. 把现有 `v1` / `v2_cont` / `Arm 1 r2` 填进去；`v2` 独立 run 标 `not-found`。
3. 应用 `ARM2B_DOC_PATCH.md` P0–P11；`HANDOFF`/`README`/`TASK`/`gate5b` 只保留“见 registry”的一句话；旧句进 `SUPERSEDED`。
4. 授权证据拉取：Drive/Colab → `docs/audit/evidence/2026-12-14/` 或 `docs/impl_notes/runs/arm2b/evidence/`；补 `MANIFEST.sha256`。
5. 逐项把 `UNVERIFIED` 变成 `VERIFIED`，或保留 `provisional` 并写清缺什么。
6. 最后才开新 run：先登记 `RUN_REGISTRY`，再跑；先写 `CLAIM_LEDGER`，再对外说结论。

---

## 6. 我需要总控拍板的 4 件事

1. **总表 owner**：`docs/audit/RUN_REGISTRY.md` 由 anti 维护；我维护 Arm 2b 行/证据，提交更新，不直接写 `docs/audit/`。确认？
2. **证据落点**：`docs/audit/evidence/2026-12-14/` 还是 `docs/impl_notes/runs/arm2b/evidence/`？我按你定的路径拉。
3. **起点**：主矩阵统一 **Arm 0（SFT）**，还是 Base W0？strict audit 建议 Arm 0；Base W0 只做 Zero-SFT/movement probe。
4. **Gate 5b / lr**：是否按 strict audit §5.5 重定义 Arm 诊断；`lr=1e-5` 合同是否保持，`8e-5/1.6e-4` 只在 F5 precision 修不了且 TASK v2.2 addendum 后启用。

---

## 7. 一句话

**总表不是“再加一份文档”，而是把“事实”从 6 份文档里收回到 4 张表；其他文档只做引用。**  
总控做这四件事，Arm 2b 的记录才能从“互相矛盾”变成“可复核”。
