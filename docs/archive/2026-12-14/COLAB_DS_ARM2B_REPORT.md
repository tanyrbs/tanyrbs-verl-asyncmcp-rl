> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/COLAB_DS_ARM2B_REPORT.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# COLAB_DS_ARM2B_REPORT — Arm 2b evidence handoff

> Owner: Arm 2b owner（只负责 `RSC+TIS + GVPO-TACA` 这一条线）
> Date: 2026-12-14
> Status: **evidence-backed via `orca drive` / no Colab MCP**
> Binding: `docs/reviews/REVIEW-strict-audit-2026-12-14.md`（19:15）> `REVIEW-doc-consistency-2026-12-14.md`（19:20）> `REVIEW-flagship-direction-2026-12-14.md`（19:05 方向记录）
> Rule: 无路径+SHA 的数字一律 `UNVERIFIED`；不写“RSC 稳定”“Gate 5b 已过”“Arm 2b 胜”。

---

> **给总控的 30 秒摘要（请先看；本任务硬规则把 `HANDOFF.md` 列为只读，所以没有直接写）**
>
> 1. **已拉到真实数据**：v1 9 行、v2 14 行（global_step 12）、v2_cont 27 行（global_step 27）；`metrics.jsonl`/`meta.json`/`pool`/`t0` 已在 `evidence/`，有 SHA；同时镜像 `colab_validation/artifacts/audit_logs/scripts` 共 **166 files / 3.93 MiB** 到 `evidence/drive_mirror/`，清单见 `DRIVE_DOWNLOAD.md`；12.43 GiB `.safetensors`/`.pt` 大二进制未下载。
> 2. **不是全程冻结**：v2_cont 的 `k3_adj` 在 10 个 step >0（8,12,13,15,19,21,22,23,25,26），峰值 `0.027239`（Step 25）；`Step 16–18 k3_adj=0` 只是局部段。bf16 merge 仍可能是部分 step 的原因，需 F5 probe。
> 3. **pool 35 是最终筛后池**：`screened_k4_pool_v2.json` 的 `mixed_prompts` 35 条，SHA `37834fd5...`；Arm 1 r2 用的是同一 SHA。320/160/176 是候选/中间数，2,000 是未冻结的生产目标。
> 4. **B_exec 被 1,121 条推翻**：`hard_4xx` rho `0.1043`、`dup_noop` rho `0.0661`，均 `<0.15`，`recommend_include_in_B_exec=false`；AutoDL 80 步仍 No-Go；下一步 F5 movement probe + lag 8–14。
>
> **可直接粘贴到 `HANDOFF.md` 顶部（本次未写 HANDOFF，避免违反只读规则）**：
>
> `> **2026-12-14 Arm 2b 证据交接（binding）**：真实数据已拉取：v1 9 行、v2 14 行（global 12）、v2_cont 27 行（global 27）；k3_adj 在 10 个 step >0，峰值 0.0272（Step 25），不是全程冻结；pool 35 是最终筛后池，SHA 37834fd5...，Arm 1 r2 同 SHA；T0 1,121 条中 hard_4xx rho 0.1043、dup_noop 0.0661，B_exec 全部不通过。当前只支持工程诊断，AutoDL 80 步 No-Go；下一步 F5 probe + lag 8–14。详见 docs/impl_notes/COLAB_DS_ARM2B_REPORT.md / docs/impl_notes/runs/arm2b/ARM2B_RUN_CARD.md。`
>
> `HANDOFF.md` 的 §0/§2.1 替换块在 `docs/impl_notes/runs/arm2b/ARM2B_DOC_PATCH.md` P0–P3；总控直接应用即可。
>
> **实验总表提案**：`docs/impl_notes/runs/arm2b/EXPERIMENT_MASTER_TABLE_PROPOSAL.md`（RUN_REGISTRY + POOL_REGISTRY + CLAIM_LEDGER + DECISIONS；请总控优先建立）。

---

## 1. 本次产出

| 文件 | 内容 |
| :--- | :--- |
| `docs/impl_notes/runs/arm2b/ARM2B_RUN_CARD.md` | v1 / v2 / v2_cont 三张 run card；所有字段带证据等级 |
| `docs/impl_notes/runs/arm2b/ARM2B_EVIDENCE.md` | 证据路径/SHA 清单 + 6 个问题的回答 |
| `docs/impl_notes/runs/arm2b/ARM2B_DOC_PATCH.md` | 给总控的 old→new 替换块（HANDOFF / gate5b_colab / README / TASK-matrix） |
| `docs/impl_notes/runs/arm2b/EXPERIMENT_MASTER_TABLE_PROPOSAL.md` | 给总控的实验总表提案：四张表 schema + 状态词 + 落地顺序 |
| `docs/impl_notes/runs/arm2b/SUPERSEDED.md` | 被替换的旧描述原文；raw 数据未删 |
| 本文件 | 10 行 handoff + 交付索引 |

---

## 2. 10 行 handoff

1. **已完成**：读完指定文档；用 `orca drive` 拉取 v1/v2/v2_cont 的 `metrics.jsonl`、`meta.json`、`screened_k4_pool_v2.json`、`t0_audit_k4_n640.json`，生成 `evidence/MANIFEST.sha256`。
2. **已完成**：确认 v2 独立 run 存在：14 行、global_step 12；v2_cont 27 行、global_step 27；`prior_metrics_1_14` 与 v2 metrics 同 SHA，父子关系坐实。
3. **关键证据**：v1 `r_task=-0.383`、kept `1.78/8`、`k3_adj≤0.0077`、`kl_0=0.0008216`；v2_cont `r_task=-0.207`、kept `3.70/8`、`kl_0=0.0013542`。
4. **关键证据**：v2_cont `k3_adj` 在 10 个 step >0，峰值 `0.027239`（Step 25）；`Step 16–18` 的 0 只是局部，不是全程冻结。
5. **关键证据**：`screened_k4_pool_v2.json` 是 35 条最终筛后池，SHA `37834fd5...`；Arm 1 r2 用的是同一 SHA，pool 本身不再是不 parity 的理由。
6. **关键证据**：T0 1,121 条中 `hard_4xx` rho `0.1043`、`dup_noop` rho `0.0661`，均 `<0.15`，`recommend_include_in_B_exec=false`；192 条的“过线”被推翻。
7. **最大风险**：lag 仍 0–5，不是 8–14；v2_cont 是 continuation，Arm 1 r2 是 Base W0；lr 也不同，仍不能做 head-to-head。
8. **未完成**：`latest_lora/`/`step_018_lora/`/`step_024_lora/`/`optimizer.pt`/`harness/` 未全拉；T4 补丁状态未记录；没有 Colab MCP 直连。
9. **需要总控/用户决定**：① 起点统一 Arm 0 还是 Base W0；② Gate 5b-Colab Arm 诊断是否按 strict audit §5.5 重定义；③ 只有 F5 precision 修不了才批准 lr addendum；④ 是否继续拉 checkpoint。
10. **结论**：当前 Arm 2b 数据支持“工程诊断 + 部分 step movement”，不支持算法胜负；AutoDL 80 步 No-Go。下一步 F5 probe（含 10×/100× 阳性对照）+ lag 8–14。

---

## 3. 连接说明

- 已用 **`orca drive`** 以只读方式拉取 `AsyncMCP-RL/colab_validation/` 下的 metrics/meta/pool/t0；没有写 Drive、没有改文件。
- **未连接** `colab-mcp-3`/`colab-mcp-2`，未跑任何 Colab cell、未重启/覆盖训练、未租 AutoDL。
- 两个 Google 账号已连接：`haotaotan5@gmail.com`（owner）和 `tanhaotao6@gmail.com`；Drive 状态 `ready`，Docs/Sheets/Contacts API 未启用（不影响 Drive 拉取）。
