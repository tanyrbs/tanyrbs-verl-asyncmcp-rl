# AsyncMCP-RL-v2：Qwen3-4B S* 实验分析、机制排查与数据验证报告

> **窗口归属**：4B 预演窗口（`colab-mcp-3`，A100-SXM4-40GB）｜**审查基准时间**：2026-12-17 05:14 UTC  
> **阶段定位**：从锁定起点 **`S* = runs/arm0_sft_s2/model/merged`**（`S2-Hybrid`）出发，完成 4B 旗舰两臂（`gvpo_taca` vs `group_centered`）80-step 训练与配对 `AWM-Unseen-250` 评测闭环，为进入 **AutoDL 4×RTX 4090** 正式训练提供方法方向验证与工程排坑依据。**A100-40GB 4B 结果仅作预演/preliminary，不混入 4×4090 论文主表。**  
> **使用说明**：本文件由独立审查窗口依据 Google Drive 原始产物核验生成，供 4B 窗口落盘至仓库并随 Arm A 完结、Arm B 训练及配对评测持续追加更新。

---

## 1. 证据盘点与 SHA256 独立复核

### 1.1 锁定评测基线与 `S*` 起点（A100-80GB 归档，独立复核通过）

| 资产 / run_id | Drive `summary.json` ID | 复核 SHA256（前 16 位） | `Avg@4`（95% Cluster CI） | 配对 Base 差值 | 关键诊断 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `base_awm_unseen_20t_16k`（唯一配对基线） | `10XsfJAkA7s8tmigZTaQJVp9tgOxe787h` | `d72e55713a6f471d` | **17.40%** `[13.13%, 21.81%]` | — | `protocol_error=17.9%`（93.85% 为并行超限）, `infra=0`, `dev_shm_leak=0`, `csv_sha=546c4634...` |
| `s1_sft_awm_unseen_20t_16k`（Self-RFT 基线） | `1iG36SHOb8AA3a-8wfGbb8FpRRGoVkCyN` | `33b350a99b6bba29` | **19.20%** | `+1.80 pp [+0.40, +3.31]` | `protocol_error=15.2%`, `n_infra=3`, `dev_shm_leak=0` |
| `s2_sft_awm_unseen_20t_16k`（**锁定 `S*`**） | `1w9N2NrBwtl2FUE3cxszw8kU2dawUDc-A` | `e003e59044902ef9` | **20.70%** `[16.10%, 25.50%]` | **`+3.30 pp [+1.77, +5.00]`** | 4 种子 `20.4/19.6/21.6/21.2%`, `protocol_error=16.0%`, `n_infra=2`, `dev_shm_leak=0` |

### 1.2 4B A100-SXM4-40GB 预演运行清单（`colab-mcp-3`，`master @ ded63329`）

| run_id | 状态 | Drive Folder / 关键文件 ID | 复核 SHA256（前 16 位） | 关键配置（均从 `S*` 起步、`frontier_1200`） | 核验结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `qwen4b_preflight_dryrun` | **完整（dry-run）** | Dir `1HzN4aCrNSL-xux3A72hCRMDign-FKEFK`；`preflight_summary` `1yKx5WracvXNV2N-HDs8lyDyhEvSpSZon` | `7f53b1173f2f62f3` | `arm2b_rsc`, `colab_1x_a100_40g`, `b4/n8` | 环境、`S*` 路径、`lora_alpha=32`、`lsf=512` 校验通过 |
| `qwen4b_a100_probe_n8` | **完整** | Dir `1WbwhLh-T1ZUEBQ5vqmmzW6HH9WkweiYy`；`val_summary` `1uY-aZh3sOeG6mTR1BIBhiNfCmWkx0BU8` | val_summary `f3210e20561674d1`；manifest `79c433960e07e140` | 2 steps, `b4/mini4/n8/u55/wm1`, `fsdp2+bf16+offload=false`, `gvpo_taca`, `fg=false` | `rc=0`, wall `537.25s`, 非保存稳态 `56.24s/step`（14.06s/组）, GPU 峰值 ~30.4 GB, raw `adv_hook`/`actor_metrics` 复算一致 |
| `qwen4b_arm2b_gvpo_80step_aborted_lowmem_start` | **Aborted（已归档）** | Dir `1_ly6ViSX-X6pyM0mO8SIFMm5pjWn3Ro4`；`wd_summary` `16OrJyovi-5OEj4NUwqdygU9oq6tRhm3N` | wd_summary `992de0b2f7d1aa5e` | 0 steps, `b4/u55` | 按“拉满 A100 显存”指示主动 `signal_15` 中止并归档，不计入实验 |
| `qwen4b_a100_probe_n8_b8_util70` | **完整** | Dir `16dJ-gGSam7v3iGnh1ySQRoTPYAAGCI51`；`val_summary` `1UOej9odc3zkuuM_OfHw7UNPWUCJ-2K-1` | val_summary `71246b06e1c14834`；manifest `b44bcc8c00f87120` | 2 steps, **`b8/mini8/n8/u70/wm1`**, `fsdp2+bf16+offload=false`, `gvpo_taca`, `fg=false` | `rc=0`, wall `487.09s`, 非保存稳态 `103.58s/step`（12.95s/组, +8.6%）, GPU 峰值 `38.17 GB (93.2%)`, raw 复算一致 |
| `qwen4b_arm2b_gvpo_80step` | **已完成（80/80 步，rc=0，wall 13772.7s）** | Dir `1WVN1Fl-Wph9Ww7hmPwvbAmu1aklJz7bP`；`verl_run.log` `1rio28TptpfLIJ8cqZSb-Pxdl1T2odm3z`；`adv_hook` `1axXH44HX9YpSkOYFARw6tpZjm4RVG4hB`；`actor_metrics` `1oanf7n_YAB5rqBS4GugbLveWRt_n2v71` | `validation_summary` **`6b2f4331359d7fb37a7af473808287072faf118bce44045be93c80e579bc0527`**；manifest `3b87a8834cf3982f`；config `c114e0a2e8cd425f`；adv_hook `67412b289d732a82` | 80 steps, 锁参 `b8/mini8/n8/u70/wm1/resume=auto/save_freq=10`, `gvpo_taca (b_max=0, c_hard=0.25, b_exec=true)`, `fg=false`, `seed=2026` | **80/80 完成**：watchdog `status=success`、`rc=0`、`shm.leak=false`、`sync.count=8/final_ok=true`、`global_step_10..80` 全部本地+Drive；`adv_hook` 80 行全 aligned、`kept_groups=640/640`、`zero_var_groups=395`、`with_signal=107`、`rows_adv_nonzero=80/80`、`strict_zero=0`、`actor_metrics` 1347 行全 `rsc_tis/fallback=false`；详析见 §2.4 |
| `qwen4b_arm2b_group_centered_80step` + A/B merge & 评测 | **中止（runtime 被替换为 CPU-only，无有效训练步）；待恢复 A100 后重跑** | Drive `runs/qwen4b_arm2b_group_centered_80step` 可能仅残留 06:29 启动配置（无 `global_step_*`）；旧 runtime 本地丢失 | — | 同 Arm A 锁参，仅改 `advantage_mode=group_centered`（composed config 全字段 diff 仅此 1 项，已核验） | 暂停交接（见 §4）；4×4090 放行 P0 硬门槛未清零 |

---

## 2. `qwen4b_arm2b_gvpo_80step`（前 55 步实时原始证据深度分析）

以下数据全部由独立审计脚本直接解析 Drive 上的 `verl_run.log`（955 KB）、`adv_hook.jsonl`（2.31 MB，56 行）、`actor_metrics.jsonl`（487 KB，918 行）与 `watchdog_events.jsonl`（349 KB，435 次心跳）复算得出：

### 2.1 机制有效性（强信号）
- **起点与开关交叉核对**：`manifest.json` 与 `composed_config.yaml` 均确认 `init_model.path = /content/AsyncMCP-RL-v2/runs/arm0_sft_s2/model/merged`、`lora_alpha=32`、`loss_scale_factor=512`、`advantage_mode=gvpo_taca`、`b_max=0.0`、`c_hard=0.25`、`b_exec_enabled=true`、`filter_groups.enable=false`。
- **组分布与零方差恢复**：56 步共 `448` 组（`3,584` 条记录），全部保留（`kept_groups=448`）：
  - **mixed 组 `177/448`（39.5%）**、**零方差组 `271/448`（60.5%）**——相比 1.7B Base 在同池上 93.75% 零方差，4B `S*` 在 `pool_frontier_1200` 上具备充足的 mixed 与 zero-var 双重统计功效（证明 `pool_frontier_1200` 无需更换）；
  - 271 个零方差组中 **`85` 组（31.4%）通过 `hard` 轮恢复出非零梯度**；**56/56 步全部非零优势**（严格零优势 `0/56`），`adv_nonzero_frac` 均值 `0.425`、`net_group_adv_mass_mean = -80.99`（总质量 `-36,283.31`）、`taca_b_x_z_max = 0.0`、`dropped_5xx = 0.0`。
- **Turn-label 优势分布与策略动态响应**：
  - `hard` 轮（772 轮 / 110,286 tok）：`nonzero_frac = 100%`、`positive_frac = 0%`、`mean_adv = -0.494`（range `[-2.0, -0.25]`）；
  - `exec` 轮（2,072 轮 / 221,020 tok）：`nonzero_frac = 21.3%`、`positive_frac = 0%`、`mean_adv = -0.152`（range `[-2.1, 0.0]`）；
  - `good` 轮（13,715 轮 / 1,449,568 tok）：`positive_frac = 20.9%`、`mean_adv = +0.0276`（range `[-1.75, +1.75]`）；
  - **关键动态趋势**：**`adv/hard_turn_tok_ratio` 从前 10 步均值 `10.74%` 下降至最近 10 步（step 46–55）均值 `2.73%`（降幅 4×）**；训练批 `critic/score/mean` 前 10 步 `-0.623` → 中段 `-0.730` → 后 10 步 `-0.542`（诚实边界：训练批得分噪声大，**不代表 unseen 提升**，必须以 AWM-Unseen-250 配对评测为准）。

### 2.2 异步与 RSC/TIS 数值稳定性（极稳）
- **跨版本异步真实生效**：`trajectory_spans/mean = 1.765`（max `2.219`）、`trajectory_staleness/mean = 0.546`（worst max `6`）。
- **RSC/TIS 与优化器全稳**：`actor_metrics` 918/918 行 `loss_mode=rsc_tis, fallback=0, sc_support_aligned_min=0.99999994, sc_support_unknown_max=0.0, q_mass∈[0.99999994, 1.0], l_norm=512.0`；step 日志 `ESS` 均 `0.9968`（min `0.9958`）、`ppo_kl` 均 `0.0019`（max `0.0042`）、`kl_loss` 均 `0.0020`、`grad_norm` 均 `0.0447`（max `0.0786`）。

### 2.3 吞吐、显存与容错实测（含 2 项重要工程预警）
1. **[显存预警] GPU 峰值已逼近 40GB 天花板**：watchdog 435 次心跳录得峰值 **`38,961 / 40,960 MiB`（95.1%，仅余 ~2.0 GiB）**，actor 自身峰值 `17.65 GiB alloc / 18.68 GiB reserved`。虽然 55 步 0 OOM，但余量极窄，Arm B 跑同锁参 `b8/u70` 时需密切监控。
2. **[步时预警] 实际步时比 2-step probe 慢 +56%**：55 步实测 `timing_s/step` 均值 **`162.3s`（中位 `161.3s`，min `111.7s`，max `219.0s`）**，其中 `gen` 均值 `48.7s`（probe 为 `19.9s`）、`update_actor` 均值 `101.8s`（probe 为 `75.3s`）、`update_weights` 均值 `8.4s`。80 步实际耗时约 **3.6 小时**（非 probe 预估的 2.4 小时）。
3. **容错与同步验证**：step 30–40 间出现 1 次可恢复 `Error in _run_prompt for uid=79bc1c1c...`（`evicted_samples=1.0`），修复版 watchdog 正确触发 `recoverable_log_error_ignored` 未中断训练；`global_step_10 / 20 / 30 / 40 / 50` 全部 `sync_ok` 落盘 Drive。

### 2.4 Arm A 80/80 完结汇总（2026-12-17 06:28 UTC 追加）
- **运行终态**：`manifest.status=completed`、`returncode=0`、wall `13772.72s`（≈3h49m33s）；`watchdog_summary.status=success`、`reason=process_exit`、`ready_after_s=213.5`、`shm.leak=false`、`sync={count:8, failures:0, final_ok:true, final_step:80}`；`global_step_10..80` 本地+Drive 全部同步；GPU 已释放。
- **证据 SHA256**：`validation_summary.json` **`6b2f4331359d7fb37a7af473808287072faf118bce44045be93c80e579bc0527`**；`composed_config.yaml` 与 Arm A 锁参一致（与 Arm B 仅差 `gate5b.advantage_mode`）。
- **吞吐/显存**：`timing_s/step` mean `169.71s` / median `164.96` / min `111.72` / max `258.92`；`timing_s/gen` mean `53.33s`、`update_actor` mean `104.39s`、`update_weights` mean `8.50s`；actor peak `17.65 GB alloc / 18.70 GB reserved`；heartbeat GPU 峰值 `38,961 / 40,960 MiB`（95.1%，余量 ~2.0 GiB）。
- **机制终态**：`adv_hook` 80/80 行 `gvpo_taca`、`alignment_checked_all=true`、`gvpo_taca_invoked_all=true`；`total_groups=640 / kept_groups=640`、`kept_records=5120`、`advantages_abs_sum_total=763,990.34`、`rows_adv_nonzero=80/80`、`strict_zero_rows=0`、`nonzero_cross_check_consistent=true`；`zero_var_groups=395`（61.7%）、`zero_var_groups_with_signal=107`（零方差组 27.1%）；`adv_nonzero_frac` mean `0.4106`；`net_group_adv_mass_mean=-75.61`（`total_sum=-48,390.09`）；`hard_turn_count=919 / exec=3072 / good=21013`；`hard_turn_tok_ratio` 10 步块 `0.1074→0.0748→0.0596→0.0795→0.0443→0.0126→0.0169→0.0209`（末 10 步 2.09%）；`taca_b_x_z_mean/max=0`；`dropped_5xx=0`、`deduped_trajs=0`、`small_groups=0`。
- **Turn 标签（80 步）**：`hard` 919 轮 mean `-0.5236`（nonzero 100%、positive 0%）；`exec` 3072 轮 mean `-0.1663`（nonzero 22.1%、positive 0%）；`good` 21013 轮 mean `+0.0243`（nonzero 40.9%、positive 19.8%）。
- **Actor/优化**：`actor_metrics` 1347 行全 `rsc_tis`、`fallback_count=0`、`sc_support_aligned_min=0.99999994`、`sc_support_unknown_max=0`、`q_mass≈1.0`、`l_norm=512`、`rsc_beta=0.01`、`rsc_lambda_leak=0.5`、`tis_cap=2.0`；step 日志 `ppo_kl` mean `0.001921`、`grad_norm` mean `0.04566`、`ESS` mean `0.99671`（min `0.99576`）、`kl_loss` mean `0.002157`。
- **轨迹/异常诚实记录**：`5163` 行（含异步预取/退出在途）；`topk_check 5163/5163` 通过；`boundary_modes normal 4285 / state_deficient 323 / param_missing 250 / tool_missing 305`；`infra_5xx_true=2`（step37 `scr_2026_02400_operations_management_3_0_normal`、step75 `scr_2026_01441_billing_and_invoicing_2_3_normal`，均 `r_task=null`/未计入 advantage，`adv/dropped_5xx=0`）；`max_turns_reached=50`、`verified_true=770`、`had_hallucinated_tool=99`；`version_span 0:1995/1:2457/2:587/3:111/4:11/5:1/6:1`，`trajectory_spans 1:1995/2:2457/3:587/4:111/5:11/6:1/7:1`，`staleness mean=0.7784 / max=6.0`；2 次可恢复 per-prompt 错误（04:17:54 uid `79bc1c1c…`、06:16:27 uid `5ccb9081…`，steps 39/79 `evicted_samples=1.0`，watchdog 均 `recoverable_log_error_ignored` 未中断；`log_error_line_count=4` 即 2 ERROR + 2 Traceback）。
- **训练批 reward 10 步块**：`-0.623 / -0.687 / -0.726 / -0.405 / -0.531 / -0.578 / -0.491 / -0.527`（前 30 步 mean `-0.679`，31–80 步 mean `-0.511`；非单调，仅训练侧曲线，最终质量以配对评测为准）。

---

## 3. 4B 窗口待完成清单（4×4090 放行 P0 门槛）

- [x] **步骤 1（Arm A 80/80 完结）**：`qwen4b_arm2b_gvpo_80step` 已于 06:28 UTC 完成 80/80（`rc=0`，wall `13772.72s`），`summarize_run.py` 已生成 `validation_summary.json`（SHA `6b2f4331359d7fb37a7af473808287072faf118bce44045be93c80e579bc0527`），已同步 Drive；终态见 §2.4。
- [ ] **步骤 2（同锁参 Arm B，已中止待恢复）**：`qwen4b_arm2b_group_centered_80step` 曾于 06:29:57 UTC 启动（watchdog PID `179500`、sync daemon PID `179501`），composed config 与 Arm A 全字段 diff 仅 `gate5b.advantage_mode=group_centered`，其余锁参完全一致（`batch=8, mini=8, n=8, util=0.70, watermark=1, seed=2026, save_freq=10, resume_mode=auto`）。**但启动后约 1–3 分钟，原 A100 runtime（host `aaa5182cde08`）被回收并替换为 CPU-only runtime（host `6975a6d08621`，`COLAB_IMAGE_TYPE=cpu`、无 GPU 设备），Arm B 无有效训练步/证据**；用户 06:35 UTC 指示“先不跑了”，暂停任务。需恢复 A100 后核查 Drive 是否只有 Arm B 启动配置（无 `global_step_*`），归档后按同一命令干净重跑；若触发 `resume_mode=auto`，注意当前 `scripts/summarize_run.py` 未合并 `_runtime_evidence_superseded/`（PLAN B4），汇总时需跨段按 step/uid 去重核验。
- [ ] **步骤 3（合并导出 + 配对评测闭环 — 最关键）**：对 Arm A 与 Arm B 的 `global_step_80` 执行 **`verl.model_merger` 合并导出并核验 `lora_alpha==32`**，在独立 vLLM（`--max-model-len 24576 --dtype bfloat16 --enable-prefix-caching`）上跑锁定 `16384/24576` `eval_base_awm_unseen.py`（`--paired-baseline-dir runs/base_awm_unseen_20t_16k`，并同时对比 `S*` 20.70%），完整记录 `Avg@4`、paired CI、`protocol_error`、`non_protocol_error_pass_rate`、`n_infra_errors`、`dev_shm_leak`。Arm A `global_step_80` 已在 Drive；需拷回本地后 merge。评测参考：`gate5b-openenv` python + `--model <served_name> --local-model-path <merged_dir> --server http://127.0.0.1:8000`，vLLM 由 `gate5b-verl` 启动并 `--served-model-name` 对齐。
- [ ] **步骤 4（决策汇报）**：以 4B A vs B 真实配对评测分决定进入 4×4090 前是否需要微调超参（如 `c_hard` / `lr`），更新本文与 `HANDOFF_4B.md` 同步 Drive 并 push。
- **不做项**：不在 A100-40GB 扩跑 4B C/D/E/F/G 消融；上 4×4090 前绝不直接沿用当前 `configs/hardware/autodl_4x4090.yaml`（需先改为 `fsdp2 + bf16` 并实测 2-step probe）。

---

## 4. 暂停交接状态（2026-12-17 06:35 UTC）

- **状态**：用户指示“先不跑了”；暂停全部训练/评测/同步任务，**当前没有运行中的进程**。
- **有效结果**：仅 **Arm A `qwen4b_arm2b_gvpo_80step` 完整 80/80**（`rc=0`，wall `13772.7s`，`validation_summary.json` SHA `6b2f4331359d7fb37a7af473808287072faf118bce44045be93c80e579bc0527`，Drive 已完整同步含 `global_step_10..80`）；终态机制/吞吐/异常详见 §2.4。
- **无效结果**：Arm B 因 runtime 被替换为 CPU-only（新 host `6975a6d08621`，CPU 镜像、无 `/dev/nvidia*`、`nvidia-smi` 不存在、`/content` 清空、Python 3.13）中断，**无有效步数，不计入任何结论**；旧 runtime 本地文件已丢失，Drive 恢复资产（S*、pools、awm_data、OpenEnv、base 评测、4B base 缓存、Arm A 完整 run 目录）均完好。
- **恢复与续跑完整命令/坑**：见 `HANDOFF_4B.md` §10.2（需先让用户/总控为 `colab-mcp-3` 重新分配 A100；重建 venv/资产；重启 AWM；重跑 Arm B 同锁参命令；另起独立 45s rsync 守护；Arm B 完成后 `summarize_run.py` → `verl.model_merger` 导出+`lora_alpha==32` 核验 → 独立 vLLM + `eval_base_awm_unseen.py` 配对评测 → 更新两文档、只提交本窗口文件并 HTTPS push）。
- **重要边界**：不触碰 1.7B 窗口文件；4×4090 P0 阻塞项（B1–B5，见 `PLAN_4X4090_MATRIX_AND_BUDGET.md`）尚未清零，4×4090 不得直接开跑。
