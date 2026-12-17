# AsyncMCP-RL-v2：Qwen3-1.7B 实验分析、机制排查与数据验证报告

> **窗口归属**：1.7B 打磨窗口（`colab-mcp-2`，A100-SXM4-40GB）｜**审查基准时间**：2026-12-17 05:14 UTC｜**窗口续记更新时间**：2026-12-17 09:38 UTC（Stage 1 重算 + E2 完成；G/D/resume/eval 全自动流水线已启动，后台运行中）  
> **阶段定位**：**算法机制验证、消融排坑与工程闭环预演**（Base `Qwen3-1.7B`，无 SFT，`enable_thinking=false`）。所有 L4 与 A100 1.7B 结果均为 preliminary / 排坑证据，**不替代 4B，不写入论文主表**。  
> **使用说明**：本文件由独立审查窗口底稿落盘至仓库并随后续实验更新；当前已完成 A/B/C、Arm1/2a、E1/E2（含 summary 重算）、pool 构建与 merger 测试；G 运行中，D/resume/eval 已由自动化脚本接管（见 §5.4）。

---

## 1. 证据盘点与 SHA256 独立复核

### 1.1 A100-SXM4-40GB 阶段（`colab-mcp-2`，`master @ aac6469`）

| run_id / 产物 | 状态 | Drive ID | 本地复核 SHA256（前 16 位） | 关键配置 | 核验结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `a100_qwen17_probe_stage_summary.json`（含 9 次 2-step probe） | **完整** | `1i-FTTqPlgVzym-Z2Y03wJlKfpM48LhsO` | `ce80e5154a1e5a51`（与 `HANDOFF_A100_1P7B.md` 一致） | Base `Qwen3-1.7B`, `arm0_rl`, `colocate_async`, `n=8`, `fsdp2+bf16+offload=false`, `thinking=false`, `16384/24576` | 9/9 `rc=0`、0 OOM、0 preempt、topk 全通过；锁参 `batch/mini=8, wm=1, util=0.65, ppo_max=24576, mbt=24576` |
| `pool_1p7b_mixed_screening` | **部分（已暂停）** | Dir `1sPoElR8dc_2NNz0yFz1exlBvqSxCv4tU`；`manifest` `1CebnN-pdGz3YOxRRN_iQrCV4rp0OrtcZ`；`rollouts.jsonl` `17Qz9qJbefFuvkRzMyO4cmNTaUlq4I1Tf` | manifest `5f80c1f85979a2a4`；rollouts `b2ba98167144afc0` | 独立 vLLM，`K=8, T=1.0, top_k=63, disable_thinking=true, seed_base=2026`，1,266 targeted candidates | **7,184 条有效 rollout = 898/1,266 完整 K=8 题（70.9%）**：见 §2.2；已由这 898 题构建 `pool_1p7b_mixed`（见 §5.2），剩余 368 候选未筛 |
| `a100_qwen17_rl_A_default_s2026` | **完整（summary 已重算）** | Dir `1qaVz38n733fm1vqbi3x1CzGHDI-qidiR`；`val_summary` `1UKWMMxNKwH07JRf3Rw5b5ExfdWBRZObG`；`adv_hook` `1bpyiSwY3CPlrJGvuDHC5R2DFxOuIgWoj` | **val_summary `ea1ad8a558e8626f...`**（旧 `b04c7675...`）；manifest `dfb708e235dd2a1a`；adv_hook `5d7fa20d78e17918` | `frontier_1200` (`b4a7bf62...`), 10 steps, `seed=2026`, `b8/n8/u65`, `gvpo_taca (b_max=0, c_hard=0.25, b_exec=true)`, `fg=false`, `lsf=512, alpha=32` | `rc=0`, wall `1230.2s`（均 `105.8s/step`）, `global_step_10` 已同步；step10 有 1 次可恢复 `_run_prompt`（`evicted=1.0`）被 watchdog 豁免；重算后 `nonzero_cross_check_consistent/exact=true` |
| `a100_qwen17_rl_B_group_centered_s2026` | **完整（summary 已重算）** | Dir `1I4VCw3PYwsiGygMyapKMMhlcJaRqdwf2`；`manifest` `1ygYlAGToS2hp_kg1pmEU41vzG3nSErzG`；`adv_hook` `1LGgvBQFBkxv_hViAh4Ck-8WzxYC_2f8Z` | **val_summary `bf90051e21441613...`**（旧 `1b65865a...`）；manifest `b032587d05155b78`；adv_hook `bb5c6c988f800e7a` | 同 Arm A，仅改 `advantage_mode=group_centered` | `rc=0`, wall `1220.2s`（均 `104.7s/step`）；`kept_groups=6/80`（仅 mixed）、`kept_records=48`、`zero_var=74/80` 全 drop、`with_signal=0`、6/10 步非零（indices `[2,3,4,5,6,7]`）、严格零优势 4/10、`adv_nonzero_frac=0.6`、`adv_abs_sum_total=19094.0`、`net_total_sum=-12179.25`；hard nonzero 2.7%、TACA 字段 `null`；cross-check consistent/exact=true |
| `a100_qwen17_rl_C_chard0_s2026` | **完整（summary 已重算）** | Drive `runs/a100_qwen17_rl_C_chard0_s2026/` | **val_summary `37960039d91a6921...`**（旧 `95aebcc5...`） | `frontier_1200` / `seed=2026`, 10 steps, `gvpo_taca` 仅改 `c_hard=0.0` | `rc=0`, wall `1227.0s`；`topk 695/695`、`zero_var=76/80`、`with_signal=0`、仅 3/10 非零（indices `[3,5,9]`）、`adv_nonzero_frac=0.0273`、`net_total_sum=-1311.97`、hard nonzero 0.64%、`evicted_max=2`；cross-check consistent=true / exact=false |
| `a100_qwen17_rl_arm1_ppo_clip_s2026` | **完整（summary 已重算）** | Drive `runs/a100_qwen17_rl_arm1_ppo_clip_s2026/` | **val_summary `7963db9eadb75e41...`**（旧 `5651c921...`） | `arm1_dapo` / `ppo_clip`, `frontier_1200` / 2026, 3 steps | `rc=0`, wall `505.9s`；`loss_modes=['ppo_clip']`、`native_ppo_clip_loss`、`tis_cap=None`、`rsc_beta=None`、`fallback=false`、`l_norm=512`、`topk 238/238`、`with_signal=16`、1 次可恢复 zero-schema `evicted=1` |
| `a100_qwen17_rl_arm2a_sfc_kl_s2026` | **完整（summary 已重算）** | Drive `runs/a100_qwen17_rl_arm2a_sfc_kl_s2026/` | **val_summary `bfd9f55f5841eb36...`**（旧 `bff0dcd0...`） | `arm2a_sfc` / `sfc_kl`, `frontier_1200` / 2026, 3 steps | `rc=0`, wall `500.9s`；`loss_modes=['sfc_kl']`、`sfc_beta_0/t=0.08`、`tis_cap=None`、`rsc_beta=None`、`fallback=false`、`l_norm=512`、`topk 223/223`、`with_signal=17`、0 错误 |
| `a100_qwen17_rl_E1_filter_turnmetric_s2026` | **完整（summary 已生成）** | Drive `runs/a100_qwen17_rl_E1_filter_turnmetric_s2026/` | **val_summary `08630802a98aa6fc...`**（首次生成） | `filter_groups.enable=true, metric=turn_metric`, `frontier_1200` / 2026, 10 steps | `rc=0`, wall `1345.1s`；`topk 885/885`；`total/kept=80/80`、`zero_var=73/80`、`with_signal=73/73`、10/10 非零、`adv_nonzero_frac=0.5310`、`adv_abs_sum_total=46300.14`、`net_total_sum=-35368.76`、hard 1109 轮 100% 非零；`filter_groups/evicted_samples` 触发于步 1/2/3/4/5/7/8/10；cross-check consistent/exact=true；`evicted=1`、`infra_5xx_true=2`（可恢复 zero-schema） |
| `a100_qwen17_rl_E2_filter_rtask_s2026` | **完整（summary 已生成）** | Drive `runs/a100_qwen17_rl_E2_filter_rtask_s2026/` | **val_summary `097e8d97d2dcddcb...`**（首次生成） | `filter_groups.enable=true, metric=r_task`, `frontier_1200` / 2026, 10 steps（与 E1 仅 metric 不同，dry-run diff 确认） | `rc=0`, wall `5580.7s`（mean 534.1s/step）；`topk 8221/8221`；`total/kept=80/80`、`zero_var=0/80`、`with_signal=0`、10/10 非零、`adv_nonzero_frac=0.9365`、`adv_abs_sum_total=234611.4`、`net_total_sum=-132294.0`；日志 `filter_groups/evicted_samples` 每步 `88/57/108/116/181/62/109/53/107/59`（合计 **940** 个零方差组被丢弃）；`trajectories=8221`；`infra_5xx_true=4`、`log_error_lines=10`；cross-check consistent/exact=true；checkpoints/global_step_10 已同步 Drive |
| `a100_qwen17_rl_G_bmax020_mixed_s2026` | **完整（summary 已生成）** | Drive `runs/a100_qwen17_rl_G_bmax020_mixed_s2026/` | **val_summary `cc093c996e838218...`**（首次生成） | `pool_1p7b_mixed` / 2026, 10 steps, `gate5b.b_max=0.20`，其余锁配置同 Arm A | `rc=0`, wall `1334.0s`（mean 114.2s/step）；`topk 689/689`；`total/kept=80/80`、`zero_var=66/80`、`with_signal=48/66`、10/10 非零、`adv_nonzero_frac=0.3054`、`adv_abs_sum_total=47816.4`、`net_total_sum=-25039.5`、hard 629 轮 100% 非零；**`b_max=0.20` 生效但 `bar_A_good_tool=+0.0448>0` → `taca_b_x_z_mean/max=0`、`b_x_applied_groups=0`（10/10 步）；机制未触发诚实记录**；cross-check consistent/exact=true；`infra=0`、`log_errors=0` |
| D (`b_exec=false`, mixed) / resume 2+2 / AWM-Unseen sanity | **进行中/待跑** | — | — | D 运行中（自动化附着）；resume/eval 由自动化排队 | 见 §5.4 |

### 1.2 历史 1×L4 阶段归档（仅作前期初筛，不与 A100 混算）

- 阶段总表 `qwen17_l4_stage_summary.json`（Drive `17QUfTF1PhA--7yODSj_MLtQ6hSNijE-f`，复核 SHA `ddcbf82bec468583`）：涵盖 `qwen17_rl_80step`（80/80 步，孤儿续跑完成，SHA `c1a2848d...`）、`qwen17_uplift_probe_b4`（SHA `d760a35d...`）及 20-step `A_default`（`45aacb20...`）/ `B_group_centered`（更正版 v2 `01315418...`）/ `C_chard0`（`7bdf2f60...`）/ `D_bexec_off`（`1bc38980...`）/ `F_sync`（`14af851f...`）。**E 与 G 未在 L4 运行**。

---

> 2026-12-17 07:35 UTC 运行时恢复：原 1.7B 实例 `908cbdc89001` 已回收；`colab-mcp-2` 当前指向全新 A100-SXM4-40GB 实例 `hostname=33bdd610d693`（40960 MiB，12 CPU，83 GiB RAM，`/dev/shm 41G`）。已从 Drive 恢复模型/池/awm_data/OpenEnv/venv/AWM（PID 5094，`/health ok=true`）与六 run 证据，并完成 Stage 1 重算；未操作 4B 运行时。

## 2. 实验分析与数据验证

### 2.1 A100-40GB 9 次 Probe 锁参分析
- **显存与吞吐**：`util=0.55` 峰值 ~28.0 GiB；升至 `util=0.65` 后峰值 **32.16 / 40.96 GiB（78.5%）**，0 OOM/preempt。
- **被数据否决的调参**：`batch=16`（242–284s/step，6 CPU 核下 per-group 吞吐反而变差）、`watermark=1.25`（b16 下恶化至 284s 且触发 1 次 `evicted`）、`ppo_max_token_len_per_gpu=49152/65536`（`update_actor` 稳态仍 ~43.9s 无收益，显存升至 18.82 GiB）、`rollout.max_num_batched_tokens=32768`（116.5s 劣于默认 24576 的 110.8s）。
- **结论**：锁定 **`b8/mini8/n8/wm1/util0.65/ppo_max24576/mbt24576`** 合理且有完整数据支撑。

### 2.2 `pool_1p7b_mixed_screening` 原始数据验证（独立脚本全量解析 7,184 行）
- **完整性**：7,184 条有效 JSON 行，全部为完整 `K=8` 组（**898/1,266 题 = 70.9%**），无残缺组；`disable_thinking=true, T=1.0, top_k=63`；总 `pass=1,344 (18.7%)`、`protocol_error=2,705 (37.7%)`、`is_infra_5xx=7 (0.10%)`。
- **898 题完整分层分布**：
  - **`mixed`（1..7/8）合计 `149` 题（16.6%）**：`normal:mixed=108`、`param_missing:mixed=18`、`state_deficient:mixed=10`、`tool_missing:mixed=13`；
  - **`all_fail`（0/8）合计 `640` 题（71.3%）**：`normal=532`、`param_missing=32`、`state_deficient=38`、`tool_missing=38`；
  - **`all_pass`（8/8）合计 `102` 题（11.4%）**：`normal=100`、`param_missing=1`、`state_deficient=1`；
  - **`dropped_5xx`**：`7` 题（0.78%）。
- **统计功效结论**：1.7B Base 在 `pool_frontier_1200` 上有 **93.75% 组零方差**（`a100_qwen17_rl_A_default_s2026` 实测 75/80 零方差），导致几乎没有 `A_term > 0` 样本来有效检验 `b_exec_enabled=false` 与 `b_max=0.20`。上述已落盘的 **149 题 mixed + 640 题 all_fail** 已经足够直接（或补完剩余 368 题后）构建 `pool_1p7b_mixed` 专门用于 G (`b_max=0.20`) 与 D (`b_exec_enabled=false`) 机制检验。

### 2.3 A100 Arm A (`a100_qwen17_rl_A_default_s2026`) vs Arm B（10 步完整）与 E1 机制核验
- **Arm A（10 步完整，summary `ea1ad8a5...`）**：
  - `adv_hook`：10/10 aligned、`total/kept=80/80`、`zero_var=75/80 (93.75%)`、`with_signal=56/75 (74.7%)`、`rows_adv_nonzero=10/10`、`adv_nonzero_frac=0.3103`、`net_group_adv_mass_mean=-280.40`、`net_group_adv_mass_total_sum=-22,432.30`、`taca_b_x_z_max=0.0`、`dropped_5xx=0.0`；交叉核验 consistent/exact=true。
  - `turn_diag`：`hard` 788 轮 100% 非零（mean `-0.256`, max `-0.25`）；`exec` 2,744 轮 `positive_frac=0.0`（mean `-0.034`）；`good` 1,124 轮 `positive_frac=7.12%`（mean `+0.027`）。
  - `actor_metrics` & 异步：176/176 行 `rsc_tis, fallback=0, sc_support_aligned_min=0.99999994, unknown=0, l_norm=512`；697/697 `topk_check` 通过；`version_span` 分布 `0:445 / 1:188 / 2:44 / 3:20`（`staleness mean=0.482, max=3`）；`ESS=0.9990, ppo_kl=0.00077, grad_norm=0.0131`。
- **Arm B（10 步完整，summary `bf90051e...`）**：`total_groups=80, kept_groups=6, kept_records=48, zero_var_groups=74, dropped_zero_var_groups=74, zero_var_groups_with_signal=0, adv_nonzero_frac=0.6, advantages_abs_sum_total=19094.0, net_group_adv_mass_total_sum=-12179.25`；`rows_adv_nonzero=6/10`（indices `[2,3,4,5,6,7]`），严格零优势 4/10；turn_diag：hard 807 轮 nonzero 2.7%（mean `-0.0056`）、exec 2385 轮 positive 1.26%、good 1314 轮 positive 8.5%；TACA 缺失字段 `null`；交叉核验 consistent/exact=true。H1 源码修复在 A100 真实生效（不再补 0、不误报 `b_exec_enabled`）。
- **E1 `filter_groups.enable=true, metric=turn_metric`（10 步完整，summary `08630802...`）**：`total/kept=80/80`、`zero_var=73/80`、`with_signal=73/73`、`dropped_zero_var=0`、10/10 步非零、`adv_nonzero_frac=0.5310`、`advantages_abs_sum_total=46300.14`、`net_group_adv_mass_total_sum=-35368.76`；turn_diag：hard 1109 轮 100% 非零（mean `-0.259`）、exec 1687 轮 nonzero 4.5%（positive 0）、good 1247 轮 positive 13.3%；日志 `training/filter_groups/evicted_samples` 非零步 1/2/3/4/5/7/8/10 = 2/4/1/1/5/2/4/4，且每步 `kept_groups=8/8`；`topk 885/885`、`infra_5xx_true=2`（含可恢复 zero-schema 单 prompt 错误）、`evicted_samples=1`、cross-check consistent/exact=true → H2 `turn_metric` 保留含 hard 信号零方差组在 A100 GPU 生效。
- **G `b_max=0.20`（10 步完整，summary `cc093c99...`，`pool_1p7b_mixed`）**：`total/kept=80/80`、`zero_var=66/80`、`with_signal=48/66`、10/10 步非零、`adv_nonzero_frac=0.3054`、`advantages_abs_sum_total=47816.4`、`net_group_adv_mass_total_sum=-25039.5`；turn_diag：hard 629 轮 100% 非零（mean `-0.308`）、exec 3397 轮 nonzero 9.86%（positive 0）、good 1860 轮 positive 19.6%（mean `+0.053`）；`topk 689/689`、0 infra、0 log error、cross-check consistent/exact=true。**关键诚实结果**：`b_max=0.2` 在 config/params 生效，但 `adv_hook.bar_A_good_tool=+0.0448>0`，按 `b_x_z=clamp(-bar_A_good_tool,0,b_max)` 全部组 `b_x_z=0`，10/10 步 `taca_b_x_z_mean/max=0`、`b_x_applied_groups=0` → 该池/该 checkpoint 上 `b_max=0.20` 投影未触发（不是上报缺失）。
- **E2 `filter_groups.enable=true, metric=r_task`（10 步完整，summary `097e8d97...`）与 E1 对照（dry-run 仅 `algorithm.filter_groups.metric` 差异）**：`total/kept=80/80`、`zero_var=0/80`、`with_signal=0`、10/10 步非零、`adv_nonzero_frac=0.9365`、`advantages_abs_sum_total=234611.4`、`net_group_adv_mass_total_sum=-132294.0`；turn_diag：hard 238 轮 100% 非零（mean `-0.737`）、exec 3242 轮 nonzero 85.1%（positive 0）、good 2306 轮 positive 45.6%（mean `+0.072`）；日志 `filter_groups/evicted_samples` 每步 `88/57/108/116/181/62/109/53/107/59`（合计 **940** 个零方差组被丢弃），每步仍 `kept_groups=8/8`；`topk 8221/8221`、`infra_5xx_true=4`、`log_error_lines=10`（可恢复 per-prompt 错误）、cross-check consistent/exact=true；wall `5580.7s`（`trajectories=8221` vs E1 `885`，平均 ~5.9× 轨迹/步时，r_task 过滤重采样开销）→ **H2 对照成立**：`turn_metric` 保留含 hard 零方差组（E1 kept 73 个零方差组且全部含 hard 信号），`r_task` 全部丢弃（E2 仅保留 80 个 mixed 组）。

---

## 3. 机制排查与已知代码/证据质量问题

1. **可恢复 `Error in _run_prompt` 容错验证通过**：Arm A step 10 发生 1 次 `evicted_samples=1.0`（`trajectories.jsonl` 记 1 条 `infra_5xx=true`，`adv_hook.dropped_5xx=0.0`），修复版 watchdog 正确豁免并完赛。
2. **`scripts/summarize_run.py` 两处缺陷（已修复并完成 Stage 1 重算）**：
   - **已修（`a23e54c`）**：新增合并 `_runtime_evidence_superseded/<ts>/` 与当前 `_runtime_evidence` 三流并去重，summary 记录 `evidence_segments`；本地单测 `SUMMARIZER_PATCH_UNIT_OK` 通过。
   - **已修（`3883e08`）**：`idx_kept` 独立按 `kept_records>0` 判定，另报 `nonzero_cross_check_consistent`（`adv_nonzero ⊆ kept_positive`）与 `nonzero_cross_check_exact_match`；发现 TACA 保留无信号零方差组时 `kept_records>0` 但 `advantages_abs_sum=0` 属正常口径（Arm C 实测出现 7/10 步），不能强迫 exact equality。
   - **Stage 1 已重算（2026-12-17 07:41 UTC）并同步 Drive**：A `ea1ad8a5...`、B `bf90051e...`、C `37960039...`（consistent=true/exact=false）、Arm1 `7963db9e...`、Arm2a `bfd9f55f...`、E1 `08630802...`（首次生成）；六份 `evidence_segments` 均为单段（无 resume 归档）。
   - **新发现坑点**：`runner_runtime.run_logged_command` 在 resume 时以 `"wb"` 覆盖 `verl_run.log`，resume 前需备份旧 log，否则 summary 只解析新段 steps（Evidence 流本身已归档）。
3. **溯源注记**：`pool_1p7b_mixed_screening/screening_run_manifest.json` 记 `git_dirty=true`；`environment.lock` 尚未纳入 H2 修改的 `verl/verl/trainer/ppo/v1/streaming_dataloader.py`。

---

## 4. 1.7B 窗口剩余必做排坑清单（面向 4×4090 放行）

- [x] **Stage 1 已完成（2026-12-17 07:45 UTC）**：新 A100-40GB 运行时 `33bdd610d693` 恢复资产/venv/AWM；用最新 `summarize_run.py` 重算 A/B/C/Arm1/Arm2a/E1 六份 summary 并同步 Drive，新 SHA 见 §1.1/§5.1；E1 首次生成 `validation_summary.json`。
- [x] **继续完成**：`a100_qwen17_rl_B_group_centered_s2026`（10 步）**已完成并汇总**（wall 1220.2s；`kept_groups=6/80`、`kept_records=48`、`zero_var=74/80` 全部丢弃、`with_signal=0`、6/10 步非零 indices `[2,3,4,5,6,7]`、4 步严格零优势；TACA 字段为 `null`；summary 重算 `bf90051e...`）。
- [x] **P0 排坑 1（Arm 1 & Arm 2a）**：**已完成**：Arm 1 `arm1_dapo`/ppo_clip 3 步 rc0（wall 505.9s，`loss_modes=['ppo_clip']`、native_ppo_clip_loss、tis_cap=None、fallback=false、topk 238/238，1 次可恢复 zero-schema 错误）；Arm 2a `arm2a_sfc`/sfc_kl 3 步 rc0（wall 500.9s，`loss_modes=['sfc_kl']`、sfc_beta_0=0.08、tis_cap=None、fallback=false、topk 223/223、0 日志错误）。M1/M5 GPU 实测通过。
- [x] **P0 排坑 2（Scheme B H2）已完成**：E1 `turn_metric` 10 步已完成并生成 summary（`08630802...`）：`kept_groups=8/8`、`zero_var=73/80`、`with_signal=73/73`、10/10 非零、`adv_nonzero_frac=0.5310`、`net_total_sum=-35368.76`；`filter_groups/evicted_samples` 非零步 1/2/3/4/5/7/8/10；含 1 次可恢复 zero-schema 错误。**E2 `r_task` 10 步已完成**（summary `097e8d97...`）：每步日志过滤零方差组 `88/57/108/116/181/62/109/53/107/59`（合计 940），仅保留 80 个 mixed 组、`zero_var=0/80`、`with_signal=0`、10/10 非零、`adv_nonzero_frac=0.9365`、`net_total_sum=-132294.0`、`trajectories=8221`、wall `5580.7s`；H2 对照成立。
- [ ] **P0 排坑 3（mixed 池）部分完成**：`pool_1p7b_mixed` 已构建；**G `b_max=0.20` 已完成**（summary `cc093c99...`，10 步，wall 1334s；`b_x_z=0`/`b_x_applied_groups=0` 因 `bar_A_good_tool>0`，诚实记录未触发）；**D `b_exec_enabled=false` 正在运行（自动化附着等待）**；resume/eval 由自动化排队。
- [x] **P0 排坑 4（工程闭环）部分完成**：`verl.model_merger --backend fsdp` 对 Arm A `global_step_10` 导出成功（`merged_global_step_10` 3.3G；`lora_adapter/adapter_config.json` `r=32, lora_alpha=32`，adapter 392 keys / base 311 keys）；**坑点：输出为 base model + 独立 lora_adapter，未自动合入 `model.safetensors`**，vLLM 前需 PEFT merge 或显式加载 adapter。`resume_mode=auto` 2+2 步测试尚未跑（暂停）；`summarize_run.py` 两缺陷已修（`a23e54c`/`3883e08`）并单测通过，旧 summary 待重算。
- **裁剪项（不做/暂停）**：不再在 frontier_1200 扩跑 40–60 步或双 seed C/D/F；1.7B AWM-Unseen-250 Base+A sanity 仅在 merger 跑通且有余量时进行（当前暂停）；E2/G/D/resume 待恢复。

---

## 5. 窗口续记（2026-12-17 09:35 UTC，Stage 1 重算 + E2 完成）

### 5.1 已完成并同步 Drive 的 run

| run_id | 状态 | steps | wall s | validation_summary SHA（重算后） | 关键结论 |
| :-- | :-- | --: | --: | :-- | :-- |
| `a100_qwen17_rl_A_default_s2026` | completed rc0 | 10 | 1230.2 | `ea1ad8a558e8626f...`（旧 `b04c7675...`） | gvpo_taca：75/80 零方差、56 含 hard 信号、10/10 非零、adv_nonzero_frac .3103、net_total -22432.3、hard 100% 非零；cross-check consistent/exact=true |
| `a100_qwen17_rl_B_group_centered_s2026` | completed rc0 | 10 | 1220.2 | `bf90051e21441613...`（旧 `1b65865a...`） | H1 修复实证：kept 6/80 仅 mixed、kept_records 48、zero_var 74 全 drop、with_signal 0、6/10 非零（indices 2–7）、hard nonzero 2.7%、TACA 字段 null；cross-check consistent/exact=true |
| `a100_qwen17_rl_C_chard0_s2026` | completed rc0 | 10 | 1227.0 | `37960039d91a6921...`（旧 `95aebcc5...`） | c_hard=0：76/80 零方差、with_signal 0、仅 3/10 非零（mixed indices 3,5,9）、硬轮 nonzero 0.64%、net_total -1311.97；`evicted_max=2`；consistent=true/exact=false |
| `a100_qwen17_rl_arm1_ppo_clip_s2026` | completed rc0 | 3 | 505.9 | `7963db9eadb75e41...`（旧 `5651c921...`） | ppo_clip：actor loss_modes=['ppo_clip']、native_ppo_clip_loss、tis_cap=None、fallback=false、l_norm512、topk238/238、with_signal16、support aligned；1 次可恢复 zero-schema evicted |
| `a100_qwen17_rl_arm2a_sfc_kl_s2026` | completed rc0 | 3 | 500.9 | `bfd9f55f5841eb36...`（旧 `bff0dcd0...`） | sfc_kl：loss_modes=['sfc_kl']、sfc_beta_0/t=0.08、tis_cap=None、rsc_beta=None、fallback=false、topk223/223、with_signal17、0 错误 |
| `a100_qwen17_rl_E1_filter_turnmetric_s2026` | completed rc0 | 10 | 1345.1 | `08630802a98aa6fc...`（首次生成） | E1 turn_metric：kept_groups 8/8、total/kept 80/80、zero_var 73/80、with_signal 73/73、10/10 非零、adv_nonzero_frac .5310、net_total -35368.76、hard 1109 轮 100% 非零；`filter_groups/evicted_samples` 步 1/2/3/4/5/7/8/10；cross-check consistent/exact=true；`evicted=1`、`infra_5xx_true=2` |
| `a100_qwen17_rl_E2_filter_rtask_s2026` | completed rc0 | 10 | 5580.7 | `097e8d97d2dcddcb...`（首次生成） | E2 r_task：total/kept 80/80、zero_var 0/80、with_signal 0、10/10 非零、adv_nonzero_frac .9365、net_total -132294.0；日志 filter_groups 过滤 940 个零方差组（每步 88/57/108/116/181/62/109/53/107/59）；trajectories 8221、topk 8221/8221、infra_5xx_true 4、wall 5580.7s（约 E1 4.15×）；H2 对照成立 |
| `a100_qwen17_rl_G_bmax020_mixed_s2026` | completed rc0 | 10 | 1334.0 | `cc093c996e838218...`（首次生成） | G b_max=0.20（mixed 池）：total/kept 80/80、zero_var 66/80、with_signal 48、10/10 非零、adv_nonzero_frac .3054、net_total -25039.5、hard 629 轮 100% 非零；`bar_A_good_tool=+0.0448` → `b_x_z=0`、`b_x_applied_groups=0`（机制未触发，诚实记录）；topk 689/689、infra=0、0 log error；summary 与 checkpoints 已同步 Drive |

### 5.2 产物与边界

- `pool_1p7b_mixed`（Drive `/content/drive/MyDrive/AsyncMCP-RL/runs/pool_1p7b_mixed`）：300 题 = normal 255 + boundary 45（15/15/15），mixed=146（48.7%）、frontier(all_fail)=154（51.3%）、all_pass=0、dropped_5xx=0、zero_unseen verified；`pool_1p7b_mixed.jsonl` SHA `4c6a080b...`、`pool_meta.json` SHA `7747b1d5...`。诚实说明：1.7B Base 较弱，mixed 比例低于原 60–70% 目标，但 146 mixed 组足够 G/D 机制测试（尚未跑）。
- `pool_1p7b_mixed_screening`：暂停于 7184 条有效 rollout / 898 满 K=8 候选，Drive 已同步 rollouts/candidates/manifest；剩余 368 候选未筛。
- `merged_global_step_10`（Arm A）：base model + `lora_adapter/`，`lora_alpha=32,r=32`；**未做 PEFT 权重合并**，不可直接当已合并 RL 模型用于 vLLM。
- 暂停时无 1.7B 训练在跑；当前连接曾切到 4B runtime 未做任何操作；2026-12-17 07:35 UTC 起 `colab-mcp-2` 位于全新 A100-40GB 运行时 `33bdd610d693`，已从 Drive 完整恢复 1.7B 资产/venv/AWM（初 PID 5094；E2 重启 7503；G 重启 164058）并完成 Stage 1 六份 summary 重算与 Drive 同步（六份均 `evidence_segments` 单段）。

### 5.4 剩余实验全自动流水线与 Drive 自动上传（2026-12-17 09:34 UTC 启动）

- **后台脚本**：`/content/automation_remaining.py`（PID `174709`，日志 `/content/automation_remaining.log`）、`/content/peft_merge_adapter.py`、`/content/rl_arm_helper2.py`；脚本备份到 Drive `scripts/{automation_remaining.py,peft_merge_adapter.py}`；中间 eval 用配置 `/content/eval_awm_unseen_qwen17_nothink.yaml` 也备份到 Drive `scripts/`。
- **自动上传/状态**：G/D/resume 每阶段结束自动 `summarize_run.py` + `rsync -a` 整个 run 目录到 Drive 并校验 `validation_summary.json` SHA；状态实时写 Drive `runs/a100_qwen17_automation_status.json`；最终结果写 Drive `runs/a100_qwen17_stage3_4_automation_summary.json`（含 G/D/resume/eval 的 summary SHA、机制指标、resume checks、eval summary）。
- **自动顺序**：
  1. **G** `a100_qwen17_rl_G_bmax020_mixed_s2026`（已手动启动于 09:26 UTC，watch PID `164070`，`pool_1p7b_mixed` + `gate5b.b_max=0.20`，10 步）→ 脚本附着等待、汇总、同步；09:35 UTC 时 `adv_hook=3` 正常推进；验收 `taca_b_x_z_mean/max>0`、`b_x_applied_groups>0`。
  2. **D** `a100_qwen17_rl_D_bexec_off_mixed_s2026`（`pool_1p7b_mixed` + `gate5b.b_exec_enabled=false`，10 步；每次重启 AWM 清零会话、GPU 空闲后启动）。
  3. **resume 2+2** `a100_qwen17_rl_resume_test`（frontier_1200）：先 2 步保存 `global_step_2`，备份 `verl_run.log` 到 `_runtime_evidence_superseded/<ts>/verl_run.log`，同目录 4 步 `resume_mode=auto`；因 `run_logged_command` 重启时覆盖日志，脚本保留旧日志并在续跑后把 phase1+phase2 日志合并回 `verl_run.log`（证据流由 `train_verl.py` 自动归档到 superseded 并被 summarizer 去重合并），验证 `steps_completed=4`、timeseries `[1,2,3,4]`、`adv_hook.rows=4`、`evidence_segments` 多段去重、`nonzero_cross_check_consistent=true`。
  4. **AWM-Unseen-250 sanity**：Base（served name `qwen17-base`）→ `verl.model_merger` 导出 Arm A `global_step_10` base+lora_adapter（校验 `lora_alpha=32,r=32`）→ PEFT `merge_and_unload` 到 `runs/a100_qwen17_rl_A_default_s2026/merged_global_step_10_peft_merged/` 并上传 Drive → Arm A eval（`qwen17-armA-step10`，`--paired-baseline-dir` 指向 1.7B Base eval）；独立 vLLM `--max-model-len 24576 --gpu-memory-utilization 0.85 --dtype bfloat16 --enable-prefix-caching`，`concurrency=48`，`T=0.6`，4 seeds，`16384/24576`，`enable_thinking=false`；输出 `a100_qwen17_eval_awm_unseen_base_s2026` / `a100_qwen17_eval_awm_unseen_A_step10_s2026` 并 rsync 到 Drive。
- **容错与边界**：阶段级 try/except 记录失败状态并继续；`data/frozen/` 未改；4B 文件与主文档未触碰；自动结果尚未返回，文档不提前宣称 G/D/resume/eval 的结论。

### 5.3 恢复后的待做清单（严格按审查优先级）

1. [x] 新运行时已恢复；已用最新 `summarize_run.py` 重算 A/B/C/Arm1/Arm2a/E1 六份 summary，新 SHA 已回填本报告/`HANDOFF_A100_1P7B.md` 并同步 Drive。
2. [x] E2（`filter_groups.enable=true, metric=r_task`，10 步）与 E1 对照已完成：E2 summary `097e8d97...`，日志过滤 940 个零方差组、仅保留 80 个 mixed 组（`zero_var=0/80`、`adv_nonzero_frac=.9365`），E1 保留含 hard 信号零方差组 73/73；H2 语义验证通过。
3. 在 `pool_1p7b_mixed` 上跑 G（`b_max=0.20`）与 D（`b_exec_enabled=false`）各 10 步，检验 `taca_b_x_z > 0`、`b_x_applied_groups > 0` 与 exec 轮优势分布变化。——**G 已完成**（`b_x_z=0`/`b_x_applied_groups=0`，因 `bar_A_good_tool>0`，诚实记录未触发）；**D 运行中**（自动化附着等待）。
4. `resume_mode=auto` 2+2 步测试：先备份 `verl_run.log` 到 `_runtime_evidence_superseded/<ts>/`，确认 `evidence_segments` 合并去重、steps=4 完整、无重复证据。——已由后台自动化接管。
5. 若有 Ab 余量：1.7B AWM-Unseen-250 Base + A checkpoint sanity（先做 PEFT merge 或显式 adapter 加载，禁止把未合并 base 当 merged 结果）。——已由后台自动化接管。
