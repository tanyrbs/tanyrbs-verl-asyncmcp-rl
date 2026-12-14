> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/runs/arm2b/ARM2B_EVIDENCE.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# Arm 2b Evidence Ledger

> Owner: Arm 2b owner
> Date: 2026-12-14（19:55 真实数据更新）
> Rule: 本地 `evidence/` 文件优先；每个数字有 SHA；没有的标 `UNVERIFIED`。
> Manifest: `docs/impl_notes/runs/arm2b/evidence/MANIFEST.sha256`  
> Drive mirror: `docs/impl_notes/runs/arm2b/evidence/drive_mirror/`（166 files，3.93 MiB；含 colab_validation/artifacts/audit_logs/scripts；见 `DRIVE_DOWNLOAD.md`；未下载 `.safetensors`/`.pt` 等 12.43 GiB 大二进制）

---

## 1. 已拉取证据（A-LOCAL）

| 工件 | 本地路径 | SHA256 | 状态 |
| :--- | :--- | :--- | :--- |
| v1 metrics | `evidence/arm2b_rsc_gvpo_l4_long/metrics.jsonl` | `825982edced2e04779ab28f5e5f82a1609b5cc86e5cfd867a26a8545a8981f6a` | 9 行 |
| v1 meta | `.../arm2b_rsc_gvpo_l4_long/meta.json` | `83fe021d9d051d65b57c25a17db3c8f7d2db2f1ac61ffb62b1163ad933d1ae09` | global_step 9 |
| v1 T0 | `.../arm2b_rsc_gvpo_l4_long/t0_audit_wave0.json` | `f09fad989502bfa059a14bcc58a1e25c4aef570a21c95fc6dcbd9b1df4c48258` | 192 条 |
| v2 metrics | `evidence/arm2b_rsc_gvpo_l4_v2/metrics.jsonl` | `bf056edef61fe59392c1734b8e83feef3d2e7fe2bb06a0c95fe6a23312a2b6a7` | 14 行 |
| v2 meta | `.../arm2b_rsc_gvpo_l4_v2/meta.json` | `5872be337894630e79808328a5f2620675c2e9717a7acdfff26a6160d0140390` | global_step 12 |
| v2 LATEST | `.../arm2b_rsc_gvpo_l4_v2/LATEST` | `4c8737795d503dd9b9cceb4a5ba5577ae9fded9319b0af0bbb5cca674d74b9e4` | `step_012_lora` |
| v2 orch | `.../arm2b_rsc_gvpo_l4_v2/orch_state.json` | `4c083e2fb75384aaabc4bec006b21ccbb1a1c9632dd730b26782f13fbb68920c` | policy_version 12 |
| v2_cont metrics | `evidence/arm2b_rsc_gvpo_v2_cont/metrics.jsonl` | `881895c95fac432f6df8683c0e0b4d7cc17ed02a44026f7e651c33d4df6321cc` | 27 行 |
| v2_cont meta | `.../arm2b_rsc_gvpo_v2_cont/meta.json` | `ae81f882d977b94379ca03c142d283d2d56b6682d6c91128f538da1115f11fab` | global_step 27 |
| v2_cont prior metrics | `.../arm2b_rsc_gvpo_v2_cont/prior_metrics_1_14.jsonl` | `bf056edef61fe59392c1734b8e83feef3d2e7fe2bb06a0c95fe6a23312a2b6a7` | 与 v2 metrics 同 SHA |
| pool | `.../arm2b_rsc_gvpo_v2_cont/screened_k4_pool_v2.json` | `37834fd5e0bf56af1289a28232068bae1ce76d37d5bc57b89d57a1218b0b9b9a` | 35 mixed prompts |
| T0 n=1121 | `.../arm2b_rsc_gvpo_v2_cont/t0_audit_k4_n640.json` | `cbee8b83453c18f9fbd09d489a6ec1bfd9fc96e1f4b5287be8719eb8803ad4fe` | 1,121 valid |
| v2_cont LATEST | `.../arm2b_rsc_gvpo_v2_cont/LATEST` | `dc6d113a374713c408469d0b9eed47396c6c853c8f66351f0f2b9e81eee30517` | `latest_lora` |
| v2_cont orch | `.../arm2b_rsc_gvpo_v2_cont/orch_state.json` | `303275ad7177189cc99d86ed4d11bb547428b2571dde79a9a17dc3d1132a724d` | policy_version 27 |

> 未拉：`latest_lora/`、`step_018_lora/`、`step_024_lora/`、`optimizer.pt`、`harness/`、`shared_harness/` 的完整文件；这些仍需补 SHA。

---

## 2. 六个问题（真实数据版）

### Q1 — `metrics.jsonl` 21 行与 Steps 13–21 的关系

**答案：21 行只是 v2_cont 的中间快照；最终文件是 27 行，= 父 14 行 + continuation 13 行。**

- `arm2b_rsc_gvpo_l4_v2/metrics.jsonl`：**14 行，Steps 1–14**；`meta.global_step=12`（有 2 步 degenerate/skipped）。
- `arm2b_rsc_gvpo_v2_cont/prior_metrics_1_14.jsonl` 与 v2 metrics **同 SHA `bf056ede...`**，14 行。
- `arm2b_rsc_gvpo_v2_cont/metrics.jsonl`：**27 行，Steps 1–27**；`meta.global_step=27`。
- 所以 27 = 14 父 + 13 continuation；截图里的 21 行是中间时刻（14 + 7）。
- `batch_policy_version` 最大 21，`staleness_age` 0–5。

### Q2 — `W0` 是 Base 还是父 checkpoint；`max|W-W0|` 是哪个阶段

**答案：v2 的 `W0` 疑似 Base；v2_cont 的 `W0` 是 v2 Step 12 父 checkpoint；`max|W-W0|` 的精度阶段仍未定义。**

- v2：`meta.global_step=12`、`LATEST=step_012_lora`、`kl_0=0.0013542455`；v2_cont 的 `kl_0` 完全相同 → v2_cont 是 v2 的 continuation。
- `prior_metrics_1_14` 与 v2 metrics 同 SHA，进一步坐实父子关系。
- `max|W-W0|≈1.6e-5..2.4e-5` 只在 steering 里出现；**没有说明是 pre-merge fp32、post-merge fp32 还是 bf16 post-merge**。`merge_and_unload()` 的 `3.815e-6` 低于半 ULP，不能当“部署权重已变”证据。
- 重要：v2_cont 的 `k3_adj` 在 **10 个 step >0**（8,12,13,15,19,21,22,23,25,26），峰值 0.027239（Step 25）。所以**不是整个 run 冻结**；bf16 merge 仍可能是部分 step 的原因，但需要 F5 probe 才能定。

### Q3 — `k3_adj=0` 的 raw 值和 `kl_0`

| 量 | 值 | 来源 |
| :--- | ---: | :--- |
| `kl_0` | **0.0013542454908019863** | `meta.json`（v2/v2_cont） |
| `k3_raw` Step 16–18 | 约 **0.00116** | 早期 steering；真实文件需看 step |
| `k3_adj` Step 16–18 | **0.0** | `max(0, k3_raw - kl_0)` |
| `k3_raw` 全 27 步 max | **0.028594** | `metrics.jsonl` |
| `k3_adj` 全 27 步 max | **0.027239**（Step 25） | `metrics.jsonl` |
| `k3_adj > 0` steps | 8,12,13,15,19,21,22,23,25,26 | `metrics.jsonl` |

**结论**：`k3_adj=0` 是恒等式 + 截断，不是“稳定”；但也不能说“全程冻结”，因为后段有明显非零 KL。必须分 step 看。

### Q4 — pool 到底是 35 / 160 / 320 / 2,000 中的哪个？SHA256？

**答案：Arm 2b v2_cont 用的是 `screened_k4_pool_v2.json`，最终 35 条 mixed prompts，SHA `37834fd5...`；35 是最终筛后池，不是 fallback。**

- `screened_k4_pool_v2.json` 结构：`{"stats": ..., "mixed_prompts": [35 items]}`；第一条 `scr_prompt_id=scr_0000_point_of_sale_3_3_tool_missing`，`boundary_mode=tool_missing`，`k4_passes=1/4`。
- 完整 SHA：`37834fd5e0bf56af1289a28232068bae1ce76d37d5bc57b89d57a1218b0b9b9a`。
- **Arm 1 r2 的 `pool_v2 len=35` 是同一个 SHA**；所以 pool 本身是同一份，之前“35 不是 320 = 不 parity”是误读。
- 候选数：`gate5b_colab` 写 160，`TAKEOVER_STATUS` 写 176（`screen_k4_pool.py` 176 candidates × K=4 = 704），steering 写 320；这些是候选/中间数，**最终池是 35**。`TASK-matrix` 的 2,000 是生产池目标，尚未冻结。
- 仍然不是干净头对头：v2_cont 是 continuation，Arm 1 r2 是 Base W0；lr/lag 也不同。

### Q5 — T4-fp16 补丁是否曾应用/回退

**答案：`UNVERIFIED`。**

- 当前截图和 `google status` 都是 L4 22.5 GB；没有 T4 15 GB 的运行证据。
- `metrics.jsonl` 只有 `patch_a=true`，没有 `patch_b`/T4 开关字段。
- 没有 `patch_c`/T4 状态日志；需要只读 `ps`/环境变量/代码开关确认。

### Q6 — 哪些结论必须撤回/改写

| # | 旧结论 | 真实数据 | 新写法 |
| :---: | :--- | :--- | :--- |
| 1 | “v2 独立 run 不存在” | **存在**：14 行，global_step 12 | 补 v2 卡片；它是 v2_cont 的父 |
| 2 | “v2_cont 21 行” | **27 行**，21 是中间快照 | 写 27 行；14 父 + 13 continuation |
| 3 | “`k3_adj=0` 整个 run 冻结” | **10 个 step >0**，峰值 0.0272 | 改为“部分 step 有 movement；F5 仍需定位 merge 影响” |
| 4 | “pool 35 是 fallback / 不是共享池” | **35 是最终筛后池，SHA 与 Arm 1 r2 相同** | pool 同 SHA；差异在起点/lr/lag |
| 5 | “B_exec 192 条过线” | **1,121 条：hard_4xx rho 0.1043、dup_noop 0.0661** | 标 `invalidated`；`recommend_include_in_B_exec=false` |
| 6 | “Gate 5b-Colab 已过” | 组件 smoke 通过，真 `verl v1+Ray+TQ` 1-step 未跑 | 仍写未过 |
| 7 | “Arm 2b 9 步 vs Arm 1 head-to-head” | 起点/lr/lag 不同；8 prompts × 1 seed 功效不足 | 只能 non-parity diagnostic |
| 8 | “T4 15360” | 实际 L4 23046 MiB | 写 L4；T4 状态未记录 |
| 9 | “`v2_tuned lr=8e-5` 是修复方向” | precision 尚未定位；lr 不是第一杠杆 | 先 F5，再 TASK addendum |

---

## 3. T0 1,121 条的关键数

`t0_audit_k4_n640.json`：

| 事件 | count | rate | fail_share | rho | B_exec? |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `hard_4xx_invalid_args` | 87 | 0.0776 | 0.8391 | **0.1043** | false |
| `first_404` | 4 | 0.0036 | 1.000 | 0.0420 | false |
| `repeat_404` | 0 | 0 | 0 | 0 | false |
| `dup_noop` | 33 | 0.0294 | 0.8485 | **0.0661** | false |
| `halluc_tool` | 13 | 0.0116 | 1.000 | 0.0760 | false |
| `boundary_mutated_db` | 37 | 0.0330 | 1.000 | 0.1297 | false |

**结论**：1,121 条样本下，所有 B_exec 事件 rho `<0.15`；之前 192 条的 0.225/0.156 是小样本噪声。B_exec 规则必须重标 `provisional/invalidated`。

---

## 4. 仍需补的证据

1. `latest_lora/` / `step_018_lora/` / `step_024_lora/` 的 `adapter_config.json`、`adapter_model.safetensors`；
2. `optimizer.pt`；
3. `harness/` 与 `shared_harness/` 代码；
4. T4/patch 状态；
5. 用 F5 probe 产出 `ΔW_premerge` / `ΔW_postmerge_fp32` / `ΔW_postmerge_bf16`。
