> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/runs/arm2b/ARM2B_RUN_CARD.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# Arm 2b Run Card — `RSC+TIS + GVPO-TACA`

> Owner: Arm 2b owner
> Date: 2026-12-14（19:55 真实数据更新）
> Status: **evidence-backed（本地已拉取 metrics/meta/pool/t0；checkpoint 仍未全拉）**
> Binding: `docs/reviews/REVIEW-strict-audit-2026-12-14.md`（19:15）> `REVIEW-doc-consistency-2026-12-14.md`（19:20）> `REVIEW-flagship-direction-2026-12-14.md`（19:05 方向记录）。
> Rule: 数字来自本地 `evidence/` 的 `metrics.jsonl` + SHA；没有的字段标 `UNVERIFIED`。

---

## 0. 标记说明

| 标记 | 含义 |
| :--- | :--- |
| `A-LOCAL` | 本地文件 + 可核 SHA256 |
| `B-DRIVE` | Drive 有路径，但本卡未拉或未核 |
| `C-DOC` | 只在文档/steering/截图里出现 |
| `UNVERIFIED` | 无路径或无法确认 |
| `ASSUMED` | 由 run 名/相邻配置推断 |

---

## 1. `arm2b_rsc_gvpo_l4_long`（v1，9/40）

| 字段 | 值 | 证据 |
| :--- | :--- | :--- |
| `run_id` | `arm2b_rsc_gvpo_l4_long` | `A-LOCAL` metrics |
| 状态 | **9/40 步**；已被 v2 取代 | `A-LOCAL` |
| 载体 / MCP | 旧 `colab-mcp`（14:40 快照） | `C-DOC`：`HANDOFF.md` §2.1 |
| GPU | L4 23034 MiB | `C-DOC` |
| parent / start | **Base Qwen3-4B**（`ASSUMED`） | `UNVERIFIED` |
| pool | 未筛题训练 prompts + boundary（设计 16%，实测 25%）；path/SHA 未记录 | `UNVERIFIED` |
| 配置 | `G=8`、`prompts_per_step=8`、`steps_per_wave=3`、`lag_waves=2`、`max_turns=6`、`seed=2026`、`l_norm=2048`（文档）、`lr=2e-6–1e-5` | `A-LOCAL` / `C-DOC` |
| 完成步数 | 9 | `A-LOCAL` |
| `r_task` | mean **-0.3828**；range `-0.750..+0.0547` | `A-LOCAL` |
| `kept_groups` | mean **1.78/8**；sum 16/72 | `A-LOCAL` |
| `kl_0` | **0.0008216265** | `meta.json` |
| `k3_raw` | mean 0.00213；max **0.008525** | `A-LOCAL` |
| `k3_adj` | mean 0.00131；max **0.007703**（Step 3） | `A-LOCAL` |
| `tis_clip` | max **0.000200** | `A-LOCAL` |
| `p(S)` | min **0.999947** | `A-LOCAL` |
| `grad_norm` | 0.0128–0.0774（mean 0.0396） | `A-LOCAL` |
| `entropy` | 0.0565–0.3144（mean 0.1570） | `A-LOCAL` |
| 证据 | `evidence/arm2b_rsc_gvpo_l4_long/metrics.jsonl` SHA `825982ed...`；`meta.json` `83fe021d...`；`t0_audit_wave0.json` `f09fad98...` | `A-LOCAL` |
| 备注 | 低 lag + 近 on-policy；`k3_adj≤0.0077` **不是**异步稳定性证据 | strict audit F2/F9 |

---

## 2. `arm2b_rsc_gvpo_l4_v2`（v2，14 行 / global_step 12）

| 字段 | 值 | 证据 |
| :--- | :--- | :--- |
| `run_id` | `arm2b_rsc_gvpo_l4_v2` | `A-LOCAL` metrics |
| 状态 | **14 行 metrics；Steps 1–14；meta global_step 12**（2 步 degenerate/skipped） | `A-LOCAL` |
| 载体 / MCP | 未记录（原计划 L4 / `colab-mcp-3`） | `UNVERIFIED` |
| parent / start | **Base Qwen3-4B**（`ASSUMED`；`meta.kl_0` 与 v2_cont 相同） | `ASSUMED` |
| pool | 疑似 `screened_k4_pool_v2.json`（35 条，SHA `37834fd5...`）；v2 目录无 pool 文件 | `ASSUMED` |
| 配置 | `mode=rsc_tis`；`lr=4e-6–2e-5`；`batch_policy_version=0,3,6,9`；`staleness_age=0–5`；`n_used_trajs=0/8/16` | `A-LOCAL` |
| 完成步数 | 14 行；`meta.global_step=12` | `A-LOCAL` |
| `r_task` | mean **-0.4135**；range `-1.0..+0.1875` | `A-LOCAL` |
| `kept_groups` | mean **0.714/8**；max 2 | `A-LOCAL` |
| `kl_0` | **0.0013542455** | `meta.json` |
| `k3_raw` | mean 0.000746；max **0.002347** | `A-LOCAL` |
| `k3_adj` | mean 0.0000719；max **0.000993** | `A-LOCAL` |
| `tis_clip` | max **0.000718** | `A-LOCAL` |
| `p(S)` | min **0.999744** | `A-LOCAL` |
| `grad_norm` | 0–0.2756（mean 0.0927） | `A-LOCAL` |
| `entropy` | 0.0341–0.3453（mean 0.1707） | `A-LOCAL` |
| 证据 | `evidence/arm2b_rsc_gvpo_l4_v2/metrics.jsonl` SHA `bf056ede...`；`meta.json` `5872be33...`；`LATEST=step_012_lora`；`orch_state` policy_version 12 | `A-LOCAL` |
| 备注 | v2 是 v2_cont 的父 run；`prior_metrics_1_14.jsonl` 与它 **完全同 SHA** | `A-LOCAL` |

---

## 3. `arm2b_rsc_gvpo_v2_cont`（v2_cont，27 行 / global_step 27）

| 字段 | 值 | 证据 |
| :--- | :--- | :--- |
| `run_id` | `arm2b_rsc_gvpo_v2_cont` | `A-LOCAL` metrics |
| 状态 | **27 行 metrics；Steps 1–27；meta global_step 27**；此前截图 21 行只是中间快照 | `A-LOCAL` |
| 载体 / MCP | `colab-mcp-3` / `Untitled3.ipynb`（cell `NORvDvLba1fL`） | `C-DOC` |
| GPU | L4 22.5 GB | `C-DOC` |
| parent / start | **v2 的 Step 12 父 checkpoint**（`prior_metrics_1_14` + `meta.global_step=27`）；continuation，不是 Base W0/Arm 0 | `A-LOCAL` / `ASSUMED` |
| pool | **`screened_k4_pool_v2.json`：35 条 mixed prompts；SHA `37834fd5e0bf56af1289a28232068bae1ce76d37d5bc57b89d57a1218b0b9b9a`** | `A-LOCAL` |
| 配置 | `mode=rsc_tis`、`patch_a=true`、`l_norm=512.0`、`lr=4e-6–2e-5`、`batch_policy_version=0–21`、`staleness_age=0–5`、`n_used_trajs=0–63` | `A-LOCAL` |
| 完成步数 | 27 | `A-LOCAL` |
| 5xx / dropped | **20 total / 全部 dropped**；Steps 15,18,19,21,23,24,25,26（3,1,1,1,3,6,1,4） | `A-LOCAL` |
| `r_task` | mean **-0.2073**（全 27 行）；**active 21 行 = -0.1356**；range `-1.0..+0.1875` | `A-LOCAL` |
| `kept_groups` | mean **3.70/8**（全 27 行）；**active 21 行 = 4.76/8**；max 8；`n_used` 0–63 | `A-LOCAL` |
| `kl_0` | **0.0013542455** | `meta.json` |
| `k3_raw` | mean 0.002695；max **0.028594** | `A-LOCAL` |
| `k3_adj` | mean 0.001699（全 27 行）；**active 21 行 = 0.002184**；max **0.027239**（Step 25）；**10 个 step >0** | `A-LOCAL` |
| `tis_clip` | max **0.000718** | `A-LOCAL` |
| `p(S)` | min **0.999860** | `A-LOCAL` |
| `grad_norm` | 0–0.2388（mean 0.0784） | `A-LOCAL` |
| `entropy` | 0.0341–0.2873（mean 0.1557） | `A-LOCAL` |
| 证据 | `evidence/arm2b_rsc_gvpo_v2_cont/metrics.jsonl` SHA `881895c9...`；`meta.json` `ae81f882...`；`screened_k4_pool_v2.json` `37834fd5...`；`t0_audit_k4_n640.json` `cbee8b83...` | `A-LOCAL` |
| T0 n=1121 | `hard_4xx` rho **0.1043**、`dup_noop` rho **0.0661**，均 `<0.15`；`recommend_include_in_B_exec=false` | `A-LOCAL` |
| 备注 | **不是全程冻结**：`k3_adj` 在 Steps 8,12,13,15,19,21,22,23,25,26 >0；此前“Step 16–18 k3_adj=0”只是局部段。lag 仍 0–5，未到 8–14。`skipped_degenerate` Steps 2,4,7,9,10,11；`stop_triggered=false`；`/dev/shm` stray 0；peak VRAM 8.25–12.44 GiB | `A-LOCAL` |

---

## 4. 血缘图（已由真实数据确认）

```text
Base Qwen3-4B (W0, ASSUMED)
  └─ arm2b_rsc_gvpo_l4_long (v1, 9 rows, lr=2e-6..1e-5, l_norm=2048, no Patch A)
       └─ [not the parent of v2; v1 is a separate early run]

Base Qwen3-4B (W0, ASSUMED)
  └─ arm2b_rsc_gvpo_l4_v2 (14 rows, global_step 12, lr=4e-6..2e-5, LATEST=step_012_lora)
       └─ arm2b_rsc_gvpo_v2_cont (27 rows, global_step 27, l_norm=512, Patch A, same kl_0)
            └─ v2_tuned (planned, lr=8e-5, NOT RUN / suspended)
```

> 21 行是 v2_cont 的中间快照；最终文件 27 行 = 父 14 行 + continuation 13 行。  
> `prior_metrics_1_14.jsonl` 与 `arm2b_rsc_gvpo_l4_v2/metrics.jsonl` **同 SHA `bf056ede...`**，坐实父子关系。

---

## 5. 结论（更新版）

1. **`v2_cont` 不是全程冻结**：`k3_adj` 在 10 个 step >0，峰值 `0.027239`（Step 25）；此前 `Step 16–18 k3_adj=0` 只是局部段。bf16 merge 仍可能造成部分 step 的更新被吃掉，但不能再用“整个 run 冻结”概括；F5 probe 仍需做。
2. **lag 仍不合格**：`batch_policy_version=0–21`、`staleness_age=0–5`，未到 `a≈8–14`；不能宣称异步稳定性。
3. **pool 35 是最终筛后池，不是 fallback**：`screened_k4_pool_v2.json` 的 `mixed_prompts` 长度 35，SHA `37834fd5...`；Arm 1 r2 用的是同一 SHA。此前“35 不是 320”是误读；320/160/176 是候选/中间数。
4. **B_exec 的 192 条结论被 1,121 条推翻**：`t0_audit_k4_n640` 的 `hard_4xx` rho 0.1043、`dup_noop` 0.0661，均 `<0.15`，所有 `recommend_include_in_B_exec=false`；之前 192 条的 0.225/0.156 是小样本噪声。
5. **统计必须排除 skipped rows**：6 个 `n_used_trajs=0` 的 step 会把 `r_task`/`kept`/`k3_adj` 拉低；active 21 行是 `r_task=-0.136`、`kept=4.76/8`、`k3_adj mean=0.00218`。所有表都要按 `n_used_trajs>0` 加权。
6. **仍不能做 Arm 2b vs Arm 1 头对头**：虽然 pool SHA 相同，但 v2_cont 是 continuation、Arm 1 r2 是 Base W0；lr/lag 也不同。
7. **下一步**：F5 precision probe（含 10×/100× 阳性对照）→ 5-step movement gate → 修 lag 到 8–14；不做 `v2_tuned` 长跑、不租 AutoDL。
