# PHASE0_FINDINGS_2026-12-14 — Phase 0 下午证据汇总与深度分析

> Owner: **anti**  
> Date: 2026-12-14  
> Scope: Phase 0 单卡 Colab 全部拉回原始证据（Arm 2b 三条 run、Arm 1 三条 run、T0 审计、数据池与 Drive 镜像）的收口复盘  
> Authoritative Links: [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) | [POOL_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/POOL_REGISTRY.md) | [CLAIM_LEDGER.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/CLAIM_LEDGER.md) | [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md) | [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md)

---

## 一句话总判

**Phase 0 custom orchestrator 已全部完成工程诊断使命并停跑**：六条 Colab 单卡 run 在运行层无崩溃/OOM，但**原定科学目标（`Arm 2b` vs `Arm 1` 头对头、异步高滞后稳定性、80 步放行）全部不成立**；真正的收获是拉齐了原始证据与 SHA、推翻了若干早期误判（全程冻结、35=fallback、B_exec 192 条过线），并明确了**立即停止 custom orchestrator、全面切换真 `verl@9cd40aa v1 + Ray + TQ`** 的唯一主路径（`DEC-004`）。**AutoDL 80 步仍为 No-Go（0/4 门禁）**。

---

## 1. Arm 2b 三条 Run 血缘厘清（`CLM-004`）

| run_id | 原始 `metrics.jsonl` 行数 | `meta.global_step` | `evidence_id` / SHA256 | 关系说明 |
| :--- | :---: | :---: | :--- | :--- |
| `arm2b_rsc_gvpo_l4_long`（v1） | **9 行** | `9` | `EV-ARM2B-V1` (`825982ed...`) | 早期未筛题低滞后 run，已被 v2 取代 |
| `arm2b_rsc_gvpo_l4_v2`（v2） | **14 行**（8 active, 6 skipped） | `12` | `EV-ARM2B-V2` (`bf056ede...`) | 独立存在，为 `v2_cont` 的父 run（`LATEST=step_012_lora`；其行 13–14 为旧配置续跑，未进入 v2_cont） |
| `arm2b_rsc_gvpo_v2_cont`（v2_cont） | **27 行**（21 active, 6 skipped） | `27` | `EV-ARM2B-V2CONT` (`881895c9...`) | **21 行只是中间截图快照**；最终 **`27 = 12 共享父行 + 15 新 Patch-A 行`（`CLM-022`；v2 自身行 13–14 未进入）** |

- **父子血缘坐实**：`arm2b_rsc_gvpo_v2_cont/prior_metrics_1_14.jsonl` 与 `arm2b_rsc_gvpo_l4_v2/metrics.jsonl` 的 SHA256 完全一致（均为 `bf056edef61fe59392c1734b8e83feef3d2e7fe2bb06a0c95fe6a23312a2b6a7`），且两者冷启动底噪 `kl_0 = 0.0013542455` 完全相同；`v2_cont` 行 1–12 与 v2 行 1–12 逐字段一致（`CLM-022`）。

---

## 2. `v2_cont` 不是全程冻结，Step 16–18 为 0 只是局部（`CLM-005` / `CLM-006`）

- 核对 `arm2b_rsc_gvpo_v2_cont/metrics.jsonl`（SHA `881895c9...`）全 27 行：
  - `k3_kl_adj > 0` 出现在 **10 个 step**：**Steps `8, 12, 13, 15, 19, 21, 22, 23, 25, 26`**；
  - 峰值 **`k3_kl_adj = 0.027239`**（`k3_kl_raw = 0.028594`）出现在 **Step 25**；
  - 此前截图看到的 **Step 16–18 `k3_kl_adj = 0`** 只是局部区段（`k3_kl_raw < kl_0` 经 `max(0, ·)` 截断），**不能概括为“整个 run 全程冻结”**。
- **叠加 Arm 1 `r2` 诊断信号（`CLM-015` / `CLM-016`）**：
  - `ds_arm1_dapo_tuned_r2_l4`（Base W0, `lr=8e-5`）的 `meta.json`（SHA `6acbf7d4...`）显示 `post_merge_max_w_delta` 在 Step 3 为 `6.1035e-5`，从 Step 6 到 Step 18 **持续饱和在 `1.220703125e-4`（恰好 1 个 bf16 ULP, $2^{-13}$）**；本地合成探针 `bf16_merge_ulp_2026-12-14.json`（SHA `d295abc6...`）也显示 `Δ=2.4e-5` 下 bf16 合并丢弃 `90%–99%` 更新。
  - **结论**：bf16 merge 量化瓶颈仍高度可疑（尤其在低 lr 或局部步上），但必须在真 `verl` 下通过 **3-step movement gate（含 10×/100× 阳性对照）** 实测 `changed_frac` 与 logp/KL，再按 `DEC-003` 先修精度路径、不盲目抬高 lr。

---

## 3. 统计分母严格规范：必须剔除 skipped 行，5xx 全部 dropped（`CLM-007`）

- 在 `arm2b_rsc_gvpo_v2_cont`（27 行）中：
  - **6 个 `skipped_degenerate=true` 行**（`n_used_trajs = 0`）：**Steps `2, 4, 7, 9, 10, 11`**；
  - **20 条 5xx 轨迹全部被正确 dropped**（`beh/n_5xx_trajs = 20`, `adv/dropped_5xx = 20.0`），分布在 Steps `15(3), 18(1), 19(1), 21(1), 23(3), 24(6), 25(1), 26(4)`。
- **分母对比（禁止混算）**：

| 统计口径 | 样本行数 | `r_task` mean | `kept_groups` mean | `k3_kl_adj` mean | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Active 行（权威有效口径）** | **21** | **`-0.1356`** | **`4.76/8`** (`4.762/8`) | **`0.00218`** (`0.002184`) | 剔除 `n_used_trajs=0` 的 6 个 skipped 步 |
| 全 27 行（含 skipped 稀释） | 27 | `-0.2073` | `3.70/8` (`3.704/8`) | `0.00170` (`0.001699`) | **禁止用于报告有效训练均值** |

- 同理，后续所有 `verl` 实验统计必须区分 Track A / Track B 分母，不再使用无分母的“77.8% 退化率”（`CLM-019`）。

---

## 4. 数据池血缘彻底对齐：`35` 是最终筛后池，不是 fallback（`CLM-008` / `CLM-009`）

- **`POOL-K4-V2-35`（`screened_k4_pool_v2.json`）** 本地文件 SHA256 为 **`37834fd5e0bf56af1289a28232068bae1ce76d37d5bc57b89d57a1218b0b9b9a`**，内部统计为 `total_raw_trajs=1280`（320 候选 × K=4）、`total_prompts=288`、`all_pass=76`、`all_fail=177`、**`mixed=35`（23 normal + 12 boundary）**。
- **Arm 1 `r2`（`ds_arm1_dapo_tuned_r2_l4`）与 Arm 2b `v2_cont` 使用完全相同的 SHA**，彻底推翻此前“35 是 320 同步失败 fallback”的误判。
- 历史文档中混杂的 4 个数字完整归位（见 [POOL_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/POOL_REGISTRY.md)）：
  - `160`：早期 `gate5b_colab` 方案 A 预估候选数；
  - `176`：Arm 1 `tuned` 单独筛池 `POOL-K4-ARM1-30` 的候选数（176×4=704 轨迹 → 终池 30 题，SHA `8dd1e8fd...`）；
  - `320`：`POOL-K4-V2-35` 的筛前候选数（→ 终池 35 题）；
  - `2,000`：`POOL-PROD-2000` 生产目标池，**尚未生成或冻结**。

---

## 5. T0 大样本（`n=1,121`）推翻 `B_exec` 192 条过线结论（`CLM-010` / `CLM-011` / `DEC-006`）

- 原始文件 `arm2b_rsc_gvpo_v2_cont/t0_audit_k4_n640.json`（`EV-ARM2B-T0-1121`, SHA `cbee8b83...`, `n_valid_trajs = 1,121`, 总失败率 `67.0%`）实测：
  - **`hard_4xx_invalid_args`**：`87/1,121` (`7.76%`), 条件失败率 `83.9%`, **`rho = 0.1043 < 0.15`** → `recommend_include_in_B_exec = false`；
  - **`dup_noop`**：`33/1,121` (`2.94%`), 条件失败率 `84.8%`, **`rho = 0.0661 < 0.15`** → `recommend_include_in_B_exec = false`；
  - 其余全部事件（`first_404` `0.0420`、`repeat_404` `0.0`、`halluc_tool` `0.0760`、`boundary_mutated_db` `0.1297`）均 `< 0.15`，**`B_exec` 全部不通过**。
- **交叉印证**：此前 `t0_audit_wave0.json`（`n=192`, `EV-ARM2B-V1`）的 `hard_4xx=0.2252` / `dup_noop=0.1564` 属于小样本高方差噪声；Arm 1 的 `t0_audit_k4_704.json`（`n=704`, `EV-ARM1-TUNED`）中 `hard_4xx` 也跌至 `0.1287`（不通过），且暴露了 `http_500_app` 高达 `49/704 (6.96%)`，凸显生产环境中真 `verl` `failure_keys` 隔离的必要性。

---

## 6. Lag 仍为 `0–5` 且起点不同：pool 同 SHA 也不构成 Head-to-Head（`CLM-012` / `CLM-013` / `CLM-014`）

1. **Lag 不达标**：全部 6 条 Phase 0 run 的 `staleness_age` 均为 **`0–5`**（`steps_per_wave=3, lag_waves=2` 每波重置），从未进入合同要求的异步高滞后区 **`a ≈ 8–14`**。
2. **起点与配方失配**：
   - `arm2b_rsc_gvpo_v2_cont` 是从 `arm2b_rsc_gvpo_l4_v2` Step 12 续跑的 **continuation**（`lr ≤ 2e-5`）；
   - `ds_arm1_dapo_tuned_r2_l4` 是从 **Base W0** 冷启动的 probe（`lr = 8e-5`），而 `ds_arm1_dapo_tuned_l4` 存在异常冷启动基线（`kl_0=0.029244`, `ent_0=0.1053`）疑似 warm-start。
3. **结论**：即使 `v2_cont` 与 `Arm 1 r2` 共享 `POOL-K4-V2-35`（同 SHA `37834fd5...`），二者仍**绝不构成 head-to-head 算法对比**；35 题 × 1 seed × 低滞后 + 无 `AWM/BFCL` 终测，不能得出任何臂间胜负结论。

---

## 7. Drive 镜像与原始数据冻结验签完成（`CLM-018`）

- **本地镜像（`EV-DRIVE-MIRROR`）**：只读拉取 `colab_validation/`、`artifacts/`、`audit_logs/`、`scripts/` 共 **`166 文件 / 3.93 MiB`**（`3,934,539 B`, `failed=0`，见 `drive_download_log.json`）；本次清理 `harness/__pycache__/` 下 7 个 `.pyc` 噪声后，重生成 `drive_mirror/MANIFEST.sha256` 共 **`159 有效文件 / 3,818,150 B`**（SHA `0d400eb3...`）。
- **大二进制明确跳过**：`38 文件 / 12.43 GiB`（25 个 `.safetensors` ~6.6 GiB + 13 个 `.pt` ~5.8 GiB）未批量拉取；`hf_cache/`、`awm_data/`、`repos/` 未遍历。
- **冻结 CSV 校验通过（`EV-FROZEN-CSV`）**：`drive_mirror/artifacts/awm_unseen_250.csv`（`546c4634...`）与 `awm_train_candidates.csv`（`f590c265...`）与 [EXPECTED_SHA256.txt](file:///D:/00_project/AsyncMCP-RL-v2/data/frozen/EXPECTED_SHA256.txt) **100% 一致**（待复制入 `data/frozen/` 以完结 Gate 7 本地落盘项）。

---

## 8. 下一步唯一路线（`DEC-002` / `DEC-004` — 全面切换真 `verl`）

1. **彻底停止 custom orchestrator**：不再续跑或新建任何基于 `orchestrator_l4.py` / `orchestrator_v2.py` 的 Colab 实验（`arm2b_v2_tuned` 已作废）。
2. **真 `verl@9cd40aa v1 + Ray + TQ` 单卡 1-step 集成门禁（`verl_gate5b_1step`）**：
   - 先由 DS 将补丁与配置合入仓库（`src/`、`patches/`、`configs/`、`tests/ds_audit/`），通过本地 0 GPU-h 单测后，在单卡上跑通真 `verl v1 + Ray + TQ` `2×2` 1-step；
   - 硬断言：`agent_loop.py:168` 多轮放行、`top_k=63 / top_p=1.0 / logprobs=64` 零覆写且 64 槽无重复、`sc_support_aligned==1.000`、`agent_loop_tq.py:231` `r_task` 透传与受控 5xx 走 `failure_keys`、`verl#6380` 合并导出 `lora_alpha==32`、`/dev/shm` 零泄漏。
3. **真 `verl v1` 3-step movement gate（`verl_movement_gate_3step`）**：
   - 含 10×/100× 阳性对照，实测 `bf16(W0)` vs `fp32(W0+Δ)` vs `bf16(W0+Δ)` 的 `changed_frac` 与 logp/KL；若 bf16 merge 仍压制更新，按 `DEC-003` 先修精度/部署路径。
4. **门禁通过后才允许单卡短跑（真 `verl`、`a ≈ 8–14`）与 Base/Arm 0 基线评测**：同时等待用户就 `DEC-001`（主矩阵起点 `Arm 0` vs `Base W0`）拍板。
5. **红线不变**：在上述门禁全部绿灯前，**不租 AutoDL、不跑 80 步、不写任何臂间对比结论**。
