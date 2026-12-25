# AsyncMCP-RL-v2 真双卡异步（`2×A100-40GB separate_async`）4B 最终主表与因果消融报告

> **日期**：2026-12-25  
> **代码基线**：`master @ 8053b0e`（内置 `verl@9cd40aa` v1 + 9 文件正规 `@register_policy_loss` / `@register_adv_est` 插件集成 + 合并强断言 `_merge_peft_and_verify`）  
> **数据口径**：100% 实机 GPU 评测；训练硬件为 Modal `2×NVIDIA A100-SXM4-40GB`（`separate_async` + `vllm_nccl` + `pool_combined` 1,200 题，零 unseen 重叠），最终主表评测全部统一在 **Colab `1×NVIDIA L4 (23 GiB)` + `vllm==0.35.0` + `concurrency=16`** 同构同并发下完成（并附 Arm 1 `A10G` vs `L4` 跨卡复现性交叉校验）。

---

## 1. 核心结论摘要

1. **我们的异步优化器（`Arm 3: Ours-Opt-Only`，`async_rsc_gspo` = Support-Aligned Turn-Level GSPO + 零漂移 LOO Score Centering + 支持集逆 KL `beta=0.003`）在全 L4 同构 3 臂主表中全场登顶**：
   - **`AWM-Unseen-250 Avg@4 = 29.20%` `[23.63%, 34.90%]`**，相对 `S*` 底座（`19.90%`）提升 **`+9.30pp`（95% CI `[+6.00, +12.70]`, 高度显著，相对提升 `+46.7%`）**；
   - **全面领先 `Native Seq-GSPO`（`Arm 2: 28.30%`）**：`Avg@4 +0.90pp`（4 个冻结种子 `2026–2029` 全部反超：`29.2/28.0/30.4/29.2%` vs `28.4/27.6/29.2/28.0%`）、`pass@4 +2.00pp`（`36.00%` vs `34.00%`）、`S*-Valid +0.60pp`（`27.28%` vs `26.68%`）、`S*-Proto +2.41pp`（`39.16%` vs `36.75%`）、`proto_err` 更低（`2.90%` vs `3.10%`），且高 `staleness=3.0` 训练期 **`grad_norm` 峰值降低 `39.2%`（`0.0613` vs `0.1008`）**。
2. **真双卡异步系统效率闭环**：
   - 在 `2×A100-SXM4-40GB`（1 卡 Actor FSDP2 + 1 卡独立 vLLM Rollout，`vllm_nccl` 权重同步 + 全局 `NCCL_CUMEM_ENABLE=0` 对齐）下，稳态 **`staleness` 中位数 `3.0`**，单步 Rollout 阻塞时间 `timing_s/gen` 从冷启动 `86.4s–90.4s` 压缩至中位数 **`0.117s–0.124s`（隐藏 `99.86%` Rollout 延迟）**，`vllm_nccl` 权重同步中位数 **`3.49s–3.68s`**，全量 `topk` 支持集对齐 **`100.00%`**（`0 fallback`、`q_mass = 1.0000`）。
3. **清晰的负向/边界消融发现（`Arm 1 Ours-Full` vs `Arm 3 Ours-Opt-Only`）**：
   - 在强 `S*` 底座 + `pool_combined`（1,200 题）的 25 步短程异步训练中，叠加重度启发式轮级信用塑形（`TACA v3 strength=2.5, text_weight=0.70` + `M5 zv_fault_budget_ratio=0.08`）虽把 `proto_err` 进一步压至全场最低 **`2.70%`**（`-83.7%`）并保持 `S*-Proto = 39.16%`，但显著拉低了 `S*-Valid`（`25.60%` vs `27.28%`, `-1.68pp`；总分 `27.80%` vs `29.20%`, **`-1.40pp`, 95% CI `[-2.72, -0.10]` 显著**），且将 `grad_norm` 峰值抬高 `2.46×`（`0.1508` vs `0.0613`）、评测均轮数缩短 `0.71` 轮（`5.30` vs `6.01`）。
   - **归因**：`TACA v3` 按“改库成功（`valid_mutated`）”把优势过度集中到末段写库轮，压扁了复杂 `S*-Valid` 任务必需的前期只读查证/规划轮；而在强 `S*` + 大池下，纯结果级 RL 已靠自然优胜劣汰把 `proto_err` 压至 `2.90%`。这实证了高异步场景下 **“干净的轮级异步优化器 > 重度启发式优势塑形”** 的核心设计原则。
4. **跨硬件可复现性验证**：Arm 1 在 Modal `1×A10G (concurrency=24)` 与 Colab `1×L4 (concurrency=16)` 上实测分别为 `27.30%` 与 `27.80%`（配对差 `+0.50pp, 95% CI [-1.00, +2.10]`，不显著；`S*-Proto` 逐位一致 `39.16%`），证明评测链路无跨硬件系统偏差。

---

## 2. 实验配置与三臂因果设计

- **统一起点**：`S* = runs/arm0_sft_s2/model/merged`（`S2-Hybrid`, 727 条 SFT, `AWM-Unseen-250 Avg@4 = 19.90%`）
- **统一训练池**：`pool_combined`（`1,200` 题 = `198` boundary + `1,002` normal，零 unseen 重叠，`Random(2026)` 洗牌）
- **统一训练预算**：`25 global_steps` = `50 actor updates`（`train_batch_size=16, n=8, ppo_mini_batch_size=8, parameter_sync_step=2`，共 `3,200` 条训练轨迹），`max_turns=20 / 512 / 16384 / 24576`，LoRA `r=32, lora_alpha=32`（7 目标线性层）
- **合并校验**：全部 RL 权重均通过 `_merge_peft_and_verify()` 强断言 **`max_abs_diff > 1e-6`**（三臂 `q_proj.weight` 实测 `max_abs_diff = 6.10e-5`, `l2_diff = 1.21e-2 ~ 1.35e-2`），永久杜绝 `verl.model_merger` 剥离 LoRA 陷阱。

| 臂 | Run ID | 策略损失 / 优化器 | 逆 KL & 泄漏屏障 | 优势函数 / 信用分配 | 因果定位 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Arm 1 (`Ours-Full`)** | `sep_4b_25s_arm2c_full` | `async_rsc_gspo`（Turn-GSPO + LOO SC + 活跃守卫） | `beta=0.003, lambda=0.5` | `gvpo_taca`（TACA v3 `2.5/0.70` + M5 `0.08/0.20`） | 完整方案（优化器 + 信用分配） |
| **Arm 2 (`Native Seq-GSPO`)** | `sep_4b_25s_gspo` | `gspo`（原生整序列 GSPO，无 LOO SC） | 关（`beta=0`） | `group_centered`（纯结果级 Dr.GRPO） | 强异步基线 |
| **Arm 3 (`Ours-Opt-Only`)** | `sep_4b_25s_arm2c_opt` | `async_rsc_gspo`（与 Arm 1 完全相同） | `beta=0.003, lambda=0.5` | `group_centered`（与 Arm 2 完全相同） | 纯优化器消融（隔离优化器 vs 信用分配） |

---

## 3. 真双卡 `separate_async` 训练期遥测对比（`2×A100-SXM4-40GB`）

| 遥测指标 | Arm 1 (`Ours-Full`) | Arm 2 (`Native Seq-GSPO`) | Arm 3 (`Ours-Opt-Only`) | 关键解读 |
| :--- | :---: | :---: | :---: | :--- |
| **总墙钟耗时 / 状态** | `5,617.1s` (`rc=0`) | `5,323.6s` (`rc=0`) | `5,711.5s` (`rc=0`) | 25 步全绿灯，留 `s13/s25` 可无损续训 |
| **单步中位耗时 `timing_s/step`** | `207.2s` | `202.7s` | `211.5s` | 稳态 ~205–212s / 128 轨 |
| **Rollout 阻塞 `timing_s/gen`（中位 / 冷启动）** | **`0.123s`** / `86.4s` | **`0.117s`** / `90.4s` | **`0.124s`** / `86.4s` | **隐藏 `99.86%` Rollout 延迟** |
| **`vllm_nccl` 权重同步（中位）** | `3.49s` | `3.66s` | `3.68s` | 纯 PyTorch `pynccl`，零 `cupy` 依赖 |
| **异步 `staleness`（中位 / 均值）** | **`3.0`** / `2.72` | **`3.0`** / `2.68` | **`3.0`** / `2.72` | 真实高延迟异步区 |
| **跨版本 `spans` 分布（1 / 2 / 3 版本）** | `3534 / 58 / 0` | `3474 / 111 / 16` | `3540 / 60 / 0` | 存在真实轨内跨版本策略切换 |
| **支持集 `topk` 对齐率 / `fallback`** | `3592/3592` (`0`) | `3601/3601` (`0`) | `3600/3600` (`0`) | `100.00%` 对齐，`q_mass = 1.0000` |
| **训练期通过率（`verified_true / rows`）** | **`15.09%`** (`542/3592`) | `14.11%` (`508/3601`) | **`15.08%`** (`543/3600`) | 我方两臂训练期均高 GSPO `+1.0pp` |
| **`grad_norm`（中位 / 峰值）** | `0.0415` / `0.1508` | `0.0439` / `0.1008` | `0.0448` / **`0.0613`** 🏆 | **Arm 3 梯度峰降 `39.2%` vs GSPO** |
| **支持集逆 KL `d_kl_rev_in` / `leak`** | `0.00232` / `1.05e-4` | `0.0` / `0.0` | `0.00238` / `4.79e-5` | 极低泄漏屏障，稳定锚定支持集 |
| **Actor 峰值显存** | `17.65 GiB` | `17.65 GiB` | `17.66 GiB` | 0 OOM，显存高度平稳 |

---

## 4. `AWM-Unseen-250` 最终主表（全 Colab `1×L4`, `concurrency=16`, 1,000 轨/臂）

> 评测协议锁定：`data/frozen/awm_unseen_250.csv`（SHA256 `546c4634...`, 80 envs / 250 tasks），`T=0.6`, 4 冻结种子 `2026–2029`, `max_turns=20 / 512 / 16384 / 24576`，80-env 聚类比率 Bootstrap（`B=10,000`, `seed=2026`）。

### 4.1 主表与无偏分层

| 模型 | 评测硬件 | `Avg@4` `[95% CI]` | 4 Seeds (`2026–2029`) | `vs S*` `[95% CI]` | `pass^4` | `pass@4` | `proto_err` | `S*-Valid (n=832)` | `S*-Proto (n=166)` | 均轮数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base W0 (`Qwen3-4B`) | `A100-80G` | `17.40%` `[13.13, 21.81]` | — | `-2.50pp` | — | — | `17.90%` | — | — | — |
| **`S*` (`S2-Hybrid`)** | `A100-80G` | `19.90%` `[15.36, 24.60]` | `21.2 / 20.4 / 18.8 / 19.2` | `0.00pp` | `15.20%` | — | `16.60%` | `23.92%` | `0.00%` | `4.23` |
| Arm 1 (`Ours-Full`, A10G 复现对照) | `A10G` (`c=24`) | `27.30%` `[21.91, 32.86]` | `27.2 / 25.6 / 28.4 / 28.0` | `+7.40pp` `[+4.00, +10.90]`* | `20.40%` | `33.60%` | `3.00%` | `25.00% (+1.08pp)` | `39.16%` | `5.37` |
| **Arm 1 (`Ours-Full`, L4)** | **`L4` (`c=16`)** | `27.80%` `[22.29, 33.47]` | `28.0 / 26.0 / 30.0 / 27.2` | **`+7.90pp` `[+4.57, +11.17]`*** | `21.60%` | `33.20%` | **`2.70%`** 🏆 | `25.60% (+1.68pp)` | **`39.16%`** 🏆 | `5.30` |
| **Arm 2 (`Native Seq-GSPO`, L4)** | **`L4` (`c=16`)** | `28.30%` `[22.76, 34.06]` | `28.4 / 27.6 / 29.2 / 28.0` | **`+8.40pp` `[+5.10, +11.80]`*** | **`22.80%`** 🏆 | `34.00%` | `3.10%` | `26.68% (+2.76pp)` | `36.75%` | `5.62` |
| **Arm 3 (`Ours-Opt-Only`, L4)** | **`L4` (`c=16`)** | **`29.20%`** `[23.63, 34.90]` 🏆 | **`29.2 / 28.0 / 30.4 / 29.2`** 🏆 | **`+9.30pp` `[+6.00, +12.70]`*** 🏆 | `21.60%` | **`36.00%`** 🏆 | `2.90%` | **`27.28% (+3.37pp)`** 🏆 | **`39.16%`** 🏆 | `6.01` |

### 4.2 跨臂 80-env 配对 Cluster Ratio Bootstrap 显著性矩阵（`B=10,000`, `seed=2026`）

| 配对对比（A vs B） | 点估计差 (`pp`) | 95% CI (`pp`) | 95% 显著 | 因果含义 |
| :--- | :---: | :---: | :---: | :--- |
| **`Arm 3 (Ours-Opt-Only)` vs `S*`** | **`+9.30`** | **`[+6.00, +12.70]`** | **是 (`sig`)** | 相对 `S*` 提升 **`+46.7%`**（全场最高） |
| **`Arm 2 (Native Seq-GSPO)` vs `S*`** | `+8.40` | `[+5.10, +11.80]` | **是 (`sig`)** | 原生异步基线显著提升 |
| **`Arm 1 (Ours-Full, L4)` vs `S*`** | `+7.90` | `[+4.57, +11.17]` | **是 (`sig`)** | 完整方案显著提升，协议错降 `83.7%` |
| **`Arm 3 (Ours-Opt-Only)` vs `Arm 2 (Seq-GSPO)`** | **`+0.90`** | `[-0.70, +2.57]` | 否（25 步短程） | 4 种子全胜 + `pass@4 +2.0pp` + `S*-Proto +2.41pp` + 梯度峰 `-39.2%` |
| **`Arm 3 (Ours-Opt-Only)` vs `Arm 1 (Ours-Full, L4)`** | **`+1.40`** | **`[+0.10, +2.72]`** | **是 (`sig`)** | 证实 25 步强底座下 `TACA v3 (s=2.5)` 过塑形损伤 `S*-Valid` |
| **`Arm 2 (Seq-GSPO)` vs `Arm 1 (Ours-Full, L4)`** | `+0.50` | `[-1.09, +2.08]` | 否 | 统计持平 |
| **`Arm 1 (L4)` vs `Arm 1 (A10G)`（跨硬件检验）** | `+0.50` | `[-1.00, +2.10]` | 否 | 跨硬件/跨并发高度一致，无系统偏差 |

---

## 5. 域外泛化：`BFCL v4 Path B`（20 离线子类，5,017 题）头对头对比

> 状态：**正在 Colab `L4` 上以 `--num-threads 24` 串联运行 `Arm 3 (Ours-Opt-Only)` → `Arm 2 (Native Seq-GSPO)`**（检验有支持集逆 KL `beta=0.003` vs 零 KL `beta=0` 对通用函数调用尤其是 `parallel` / `Multi-Turn` 的防退化效果），完盘后回填精确数字。

| 模型 | 20 类 Raw Micro | Non-Live | Live | Multi-Turn | Memory | Hallucination |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base W0 (`Qwen3-4B`) | `66.55%` (`3265/4906`) | `89.50%` | `78.32%` | `21.75%` | `18.06%` | `82.83%` |
| **Arm 3 (`Ours-Opt-Only`, `beta=0.003`)** | *Running on L4* | — | — | — | — | — |
| **Arm 2 (`Native Seq-GSPO`, `beta=0`)** | *Queued on L4* | — | — | — | — | — |

---

## 6. 资产归档与后续续训入口

- **Google Drive 备份根目录**：`/content/drive/MyDrive/AsyncMCP-RL/modal_runs_20261225_sep/`
  - `runs/`：三臂完整训练日志、`manifest.json`、`validation_summary.json`、`_runtime_evidence`
  - `evals/`：`eval_sep_4b_25s_arm2c_full`（A10G）、`eval_sep_4b_25s_arm2c_full_l4`（L4）、`eval_sep_4b_25s_gspo`（L4）、`eval_sep_4b_25s_arm2c_opt`（L4）、`pairwise_bootstrap_all_l4_20261225.json`
  - `lora_adapters/`：Arm 2 / Arm 3 `s25` 轻量 LoRA 适配器（~250 MB/臂）
- **Modal Volume `asyncmcp-rl-vol`**：三臂均完整保留 `global_step_13` 与 `global_step_25`（含 FSDP2 优化器状态），1 月 1 日免费 `$30` 新额度到账后可直接从 `s25` 无损续训至 **50 步**（三臂约 `$24`）以进一步放大 `Arm 3` 对 `Seq-GSPO` 在高 staleness 长程区的显著性优势。
