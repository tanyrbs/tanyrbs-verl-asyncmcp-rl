> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/runs/arm1/ARM1_CONTROLLER_REQUESTS.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# ARM1_CONTROLLER_REQUESTS — 需要总控/anti 做什么，怎么把记录理顺

> From: Arm 1 owner（DAPO+TIS / DS-2）
> To: 总控 / anti（主控、GPU owner、裁判）
> Date: 2026-12-14
> 目的：把“多条 run、多个载体、多个 binding review、多个旧快照”收敛成**一套单一真相源（SSOT）**，让后续记录不再互相矛盾。
> 原则：**一个事实只在一个地方维护**；其他文档只链接，不重复数字；没有 raw path+SHA 的数字一律 `UNVERIFIED`。

---

## 0. 一句话

请总控建立 **3 个 registry + 3 张表 + 1 张 carrier map + 1 份 evidence manifest + 1 个 handoff 索引**，并明确 **1 个 binding review 顺序**；Arm 1 的旧数字全部改为“链接到 registry + 标注 evidence tier”，不再在各文档里各写一套。

---

## 1. 今天就要做的 6 件事（按优先级）

| # | 动作 | 产出 | 为什么 |
|---|---|---|---|
| 1 | **批准/接收** `docs/impl_notes/runs/arm1/{ARM1_RUN_CARD.md, ARM1_EVIDENCE.md, ARM1_DOC_PATCH.md}` | 一个 Arm 1 入口 | 目前 Arm 1 的事实分散在 report/Orca/REVIEW/HANDOFF |
| 2 | **应用** `ARM1_DOC_PATCH.md` 到 `HANDOFF §2.2`、`gate5b_colab` Arm1 段落、`README`、`INDEX`（或授权我在这些文件上只改 Arm1 段落） | 去掉 “同底盘 / 头对头 / 1 轮调参 / 77.8% 无分母” | 这些是当前矛盾的主要来源 |
| 3 | **发布 RUN_REGISTRY**（所有臂，不只 Arm1） | `docs/audit/RUN_REGISTRY.md`，每行：run_id / carrier / notebook / GPU / parent / start / pool / config / steps / status / evidence / SHA | 现在同一个 run 在不同文档有不同步数/状态 |
| 4 | **发布 POOL_REGISTRY + CODE_REGISTRY** | pool_id / source / K / count / SHA / used_by；code_id / commit / harness SHA / loss branch (`log_p_s_y` vs `log_p_y`) | 320/176/35/2,000 与两套 loss 代码是最大归因风险 |
| 5 | **指定 binding review 顺序** | `HANDOFF §0` 一行：direction = `REVIEW-flagship-direction`；evidence/parity = `REVIEW-strict-audit`；doc audit = `REVIEW-doc-consistency`（supplement） | 三份 review 都叫 binding，执行顺序会打架 |
| 6 | **授权一次 `colab-mcp-2` 只读 evidence pull** | raw `metrics.jsonl`/`meta.json`/`step_*_lora`/`t0_audit_arm1.json`/`harness`/`pool` + SHA256 | 没有 raw SHA，Arm1 所有数字只能 `UNVERIFIED` |

**只读 pull 的边界**：不训练、不重启、不 merge、不写 Drive 生产目录；只读复制到本地/`docs/audit` 清单并记 SHA。若总控不授权 MCP，则指定一个 DS worker 做，Arm1 owner 只接收 manifest。

---

## 2. 需要总控梳理的 8 组矛盾

| # | 矛盾 | 现在的写法 | 应收敛为 |
|---|---|---|---|
| C1 | Handoff 当前 vs 历史 | `HANDOFF §0` 说 r2 pool=35；`§2.2` 仍说“DS-2 一条 baseline、同底盘、头对头” | §2.2 加 `HISTORICAL/SUPERSEDED`，链到 RUN_REGISTRY + ARM1_RUN_CARD |
| C2 | Gate5b 文件内部 | `§0` 19:05 说 3 条 run/pool=35；旧 `§1` 表仍写“同底盘 1 轮调参” | 旧表加 `[historical; see §0/§6]` 或按 doc patch 替换 |
| C3 | Arm1 report 内部 | `§1–§7` 是 15:07 的 baseline 9/20；`§8` 是 19:xx 的 baseline/tuned/r2 | 顶部统一 `HISTORICAL SNAPSHOT + §8`；§7 的 “pending” 改为 “reported complete, raw 未核验” |
| C4 | 三份 binding review | flagship-direction / strict-audit / doc-consistency 都说 binding | 明确 hierarchy + 谁覆盖谁；不要在三个文件里各写“立即生效” |
| C5 | lr 合同 | `TASK-matrix` 锁 `lr=1e-5`；tuned=2e-5、r2=8e-5 | 在 TASK 加 v2.2 addendum：Phase 0 exploratory vs final locked；任何 lr 变更全臂同步 |
| C6 | pool 血缘 | 320（steering）/ 176（screen）/ 35（r2）/ 2,000（TASK） | POOL_REGISTRY 固定：candidate→K=4 traj→final pool→SHA→used_by；35 不得写成 320 |
| C7 | 代码分支 | baseline `log_p_s_y`；tuned/r2 full-vocab `log_p_y` | CODE_REGISTRY 固定每个 run 的 `rsc_tis_loss.py` SHA；baseline 9 步标“旧分支，不与 tuned/r2 比” |
| C8 | 分母/指标 | 12/72、12/54、16/54、25%、70.4%、77.8%、`k3_raw`/`k3_adj`、`max\|W-W0\|` 的 W0 未定义 | METRIC_DICTIONARY：每个指标写公式、分子/分母、track A/B、W0 定义、pre/post merge、lag 定义（start/end） |

---

## 3. 三张表 + 一张 map（建议直接放在 `docs/audit/`，anti 维护）

### 3.1 `RUN_REGISTRY.md`

每行一条 run：

```text
run_id | carrier/MCP | notebook | GPU | parent checkpoint | start point |
pool_id | G | prompts/step | steps/wave | lag_waves | max_turns | seed |
l_norm | lr | code_id | completed steps | status |
raw metrics path | raw SHA256 | local evidence path | local doc SHA256
```

Arm 1 三行必须写：

- `ds_arm1_dapo_tis_l4`: baseline; 9/20 snapshot; 20/T0 `REPORTED`; `2048/1e-5`; baseline `log_p_s_y`; pool `UNVERIFIED`.
- `ds_arm1_dapo_tuned_l4`: 14/18; `512/2e-5`; full-vocab `log_p_y`; pool 176-screen `UNVERIFIED`.
- `ds_arm1_dapo_tuned_r2_l4`: warmup 1/2; `512/8e-5`; full-vocab `log_p_y`; `pool=35` SHA prefix `37834fd5...`.

### 3.2 `POOL_REGISTRY.md`

```text
pool_id | created_by | source candidates | boundary mix | K | traj count |
final count | path | SHA256 | used_by | parity status
```

明确：`320` 是否真实存在；`176` screen 的 35 是过滤结果还是 fallback；`2,000` 是目标还是已冻结；35 不得用于 head-to-head。

### 3.3 `CODE_REGISTRY.md`

```text
code_id | git commit / wip snapshot | harness path | rsc_tis_loss.py SHA |
loss branch (log_p_s_y / log_p_y) | DAPO clip / TIS / SC flags |
used_by runs | notes
```

要求每个 run 的 `meta.json` 写 `code_id`；否则不能进对比表。

### 3.4 `CARRIER_MAP.md`

```text
MCP | notebook | run_id | GPU | live/dead | allowed ops | forbidden ops
```

把 `colab-mcp`（旧 v1）、`colab-mcp-2`（Arm1）、`colab-mcp-3`（旗舰）一次写清；所有文档只引用这张 map，不再各自写“保护两路”。

---

## 4. 一张 claim 表（`CLAIM_STATUS.md`）

用四档：`VERIFIED_RAW` / `REPORTED` / `UNVERIFIED` / `INVALIDATED` / `NO DATA`。

至少包含：

- Gate 5b-Colab 组件 smoke：`REPORTED`（不是整体 Gate 5b）。
- 真 `verl v1 + Ray/TQ` 1-step：`NO DATA`。
- Arm 1 baseline 9 步：`REPORTED`；20 步/T0：`REPORTED`。
- tuned 14/18：`REPORTED`；18/18：`NO DATA`。
- r2：`REPORTED`（warmup only）；metrics：`NO DATA`。
- “Arm1 vs Arm2b head-to-head”：`INVALIDATED`。
- “Arm2b 多 25%”：`INVALIDATED` as algorithm claim。
- “Steps 10–20 true off-policy”：`INVALIDATED`。
- “77.8% 退化”：`INVALIDATED/qualify`（写 track+denominator）。
- “B_exec 已过”：`UNVERIFIED/provisional`（CI 下界 <0.15）。
- “bf16 merge 冻结”：`UNVERIFIED`（主假设；C1 未完成）。
- “14/18 headline”：`INVALIDATED` as headline（diagnostic only）。

**规则**：headline 只能用 `VERIFIED_RAW`；`REPORTED` 只能用于工程诊断；`UNVERIFIED` 不得进结果表。

---

## 5. 一张 metric dictionary

每个指标一行：

```text
name | formula | numerator/denominator | track A/B | unit | source field |
expected range | failure mode | example
```

必须覆盖：`r_task`、`kept_grp`、`k3_raw`、`kl_0`、`k3_adj`、`tis_clip`、`p(S)`、`grad_norm`、`entropy`、`dapo_clip_frac`、`ratio_p95`、`bnd_pass`、`max|W-W0|`、`lag`、`staleness_age`。

尤其写死：

- `k3_raw` vs `k3_adj = max(0, k3_raw - kl_0)`（当前实现是否这样？）；
- `max|W-W0|` 是 fp32 pre-merge / fp32 post-merge / bf16 post-merge；`W0` 是 Base 还是 parent checkpoint；
- `lag` 是 start-of-step 还是 end-of-step；`a≈8–14` 用哪个定义；
- `bnd_pass` 的分母是 2/8 prompts 还是 16 条轨迹；`77.8%` 的分母是 72 还是 54。

---

## 6. 流程：怎么让记录不再矛盾

1. **冻结历史**：旧文档的旧数字不改；只加 `[SUPERSEDED by RUN_REGISTRY/CLAIM_STATUS]` 横幅。
2. **单一入口**：`HANDOFF.md` 只保留：当前阶段、carrier map、RUN_REGISTRY、CLAIM_STATUS、Next 3 actions、Blockers；细节全部链到 registry。
3. **一次更新只改一个地方**：run owner 更新 `ARM1_RUN_CARD` + `ARM1_EVIDENCE`；总控合并到 RUN_REGISTRY/CLAIM_STATUS；其他文档只链，不复制数字。
4. **每次 run 启动前**：在 RUN_REGISTRY 写 `code_id`、`pool_id`、`parent`、`config`；没有这些不启动。
5. **每次 run 结束**：在 EVIDENCE_MANIFEST 写 raw path + SHA；没有 SHA 的指标只能 `REPORTED`。
6. **每周一致性 grep**：搜索 `320`、`77.8%`、`Head-to-Head`、`Gate 5b 已过`、`Steps 10–20`、`Arm 1 胜`；逐条对齐。
7. **一个 binding review 顺序**：在 HANDOFF §0 写死；其他 review 标 `supplement`，不得各自“立即生效”。
8. **一个 writer 一个目录**：anti 写 `docs/audit`/`docs/reviews`/`docs/tasks`/`HANDOFF`；DS 写 `docs/impl_notes/runs/<arm>`；跨目录改先写 patch（如 `ARM1_DOC_PATCH`）。
9. **no new run without manifest**：没有 raw evidence path+SHA 不开新长跑；没有 C1 不做 bf16/精度结论。
10. **no headline without VERIFIED_RAW**：14/18、9 步、r2 warmup 都只能 diagnostic。

---

## 7. 我（Arm1 owner）能做什么 / 需要总控做什么

| 事项 | Arm1 owner 可做 | 需要总控/anti |
|---|---|---|
| Arm1 run card / evidence / doc patch | ✅ 已写 | 审阅/接收 |
| `COLAB_DS_ARM1_REPORT` 更新 | ✅ 已改（只加 note，不改原始表） | 确认 §8 的口径 |
| `HANDOFF`/`README`/`INDEX`/`gate5b_colab` | ❌ 只读（当前任务硬规则） | 应用 `ARM1_DOC_PATCH` 或授权我改 |
| RUN_REGISTRY / POOL_REGISTRY / CODE_REGISTRY / CLAIM_STATUS | 可起草模板 | 必须由总控发布到 `docs/audit/` |
| `colab-mcp-2` raw pull | 可执行（只读） | 授权 + 指定时间窗 + 不重启约束 |
| 决定 baseline/tuned/r2 的“官方/诊断”定位 | 建议 | 用户/总控拍板 |
| TASK 的 lr/pool/lag 合同修改 | 建议 | anti 写 TASK addendum + 用户批准 |
| binding review 顺序 | 建议 | anti 在 HANDOFF §0 写死 |

---

## 8. 需要用户/总控现在拍板的 4 件事

1. **Arm1 的官方定位**：baseline 9/20 是否只作 historical？tuned 14/18 是否只作 diagnostic？r2 是否继续/停止？
2. **是否授权只读 `colab-mcp-2` pull**：如果授权，我按 `ARM1_EVIDENCE` §4 的清单拉 raw 并写 SHA；如果不授权，指定 DS worker。
3. **是否应用 `ARM1_DOC_PATCH`**：HANDOFF §2.2 与 gate5b_colab 的旧 “同底盘/头对头” 必须先改，否则新读者仍会被误导。
4. **binding review 顺序**：`strict-audit` 的 P0-R1/R2（证据冻结+commit）是否优先于 `flagship-direction` 的 C1？如果是，请写进 HANDOFF §0，避免“先 C1 还是先 pull”反复。

---

## 9. 一句话总结

**总控不需要再写更多分析；需要的是把“事实”收敛到 RUN/POOL/CODE registry + CLAIM_STATUS + METRIC_DICTIONARY，把所有旧文档改成链接与 superseded 横幅，并授权一次 Arm1 raw pull。** 这样记录才会从“多份互相矛盾的叙事”变成“一套可复核的状态机”。
