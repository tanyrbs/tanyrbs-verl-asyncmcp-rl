# AsyncMCP-RL-v2：4×RTX 4090 正式实验矩阵、放行审查与预算建议（总控/用户专版）

> **文档定位**：面向总控与用户的 **AutoDL 单节点 4×RTX 4090（4×24GB，参考上限 ≤140 GPU-h）** 正式实验规划、放行门禁与成本条件化预算方案。  
> **审查基线**：2026-12-17 05:14 UTC（基于 Google Drive 原始训练/评测证据与仓库代码 `master @ aac6469` 独立只读复核）。  
> **最新状态同步（2026-12-20；Phase 3 Round 3）**：Wave 1B 三臂 50 步完成并终审（`S0 24.40% / S1 25.30% / S2 24.70%`；`S*-Valid` 口径 `S0 vs S* +2.30pp, p=0.0066`，`S1/S2` Headline 领先被证明来自协议修复加速但真解题退化 + `+38%` 长度膨胀），终审判决 `最小单变量 Pivot` → Carbon 红队 `CONDITIONAL GO`（4 项必改）→ **`Arm-P1-Fixed` 5 文件实现 + L1 9/9 + 真实 4B 批次 CPU 离线重放（`redistributed/saved=1.000`、误差 ≤`2.4e-4`；仅搬动 mixed 组约 `2.6%–2.8%` 梯度质量）**已提交；尚无 P1 GPU 结果。**当前无 4×4090 实机 → 4×4090 正式主矩阵仍 NO-GO**；下一阶段计划改为 Colab L4（Qwen3-1.7B 机制档，17 CU≈3.5h）+ **AutoDL 4×32GB 4B 矩阵**（租机前先确认实际 GPU 型号是否支持 `fsdp2+bf16`；矩阵含 `S0` vs `P1-Fixed` 80 步、联合门控、`P0.5`、3-step staleness 探针与 `B1/B2/B3`；详见 `HANDOFF.md` 顶部 Round 3 节与 `DECISIONS.md` `DEC-035`..`DEC-037`）。**旧历史状态**：2026-12-19（实验基线 2026-12-17 16:21 UTC，Phase 3 R2 代码本地已落地未提交/未跑新 GPU）：B1（4B Arm A/B 80 步 + merge + 配对 AWM-Unseen-250：A `26.20%`、B `25.40%` vs Base `17.40%` / `S*` `20.70%`）、B2（1.7B Arm1/Arm2a/E1/E2/G 真实 GPU 冒烟与配置路径验证；G 的 `b_x_z` 投影未触发、未验证）、B4（summarize 修复 + resume 2+2 实测）均已清零/完成；B3（`autodl_4x4090.yaml` 显式 `fsdp2+bf16` + 实机 P0-0 probe）仍未清零；B5 的锁文件部分已在本地补齐（`environment.lock` 6 文件哈希含 `streaming_dataloader.py` 与更新后的 `trainer_base.py`，L1 8/8 通过），且 Phase 3 R2 改动已于 commit `5ed4df5` / 本轮 R3 改动已于最新 commit 提交推送，`git_dirty=false`。**当前无 4×4090 实机 → 4×4090 正式主矩阵暂缓/NO-GO 依旧**。硬件风险分析、预算表与实验矩阵设计未改动；4B 单卡 80-step 终态 step mean 实测 `169.71/169.56s`（Arm A/B），高于 55-step 阶段 `162.3s`，预算表保守系数仍适用。
> **核心纪律**：所有写进论文主表的 RL 正式结果必须在 **4×RTX 4090** 上同硬件、同协议、单变量完成；Colab 1×L4 与 1×A100-40GB 的 1.7B/4B 结果仅作为 preliminary / 工程与机制预演证据，**严禁跨硬件混表**。

---

## 1. 当前放行状态：**NO-GO / 暂缓（无 4×4090 实机；B1/B2/B4 已清零；B3/B5 未清零）**

原始审查（2026-12-17 05:14 UTC）基于单卡 A100-40GB 预演提出 5 项 P0 阻塞。**最新状态同步（2026-12-17 16:21 UTC）**：B1/B2/B4 已由后续 1.7B A100 与 4B A/B 80-step + merge + 配对评测清零；**仍余 B3（配置修正 + 4×4090 实机 P0-0 2-step probe）与 B5（`environment.lock` 补 `streaming_dataloader.py`）未清零，且无 4×4090 实机**，因此 4×4090 正式训练仍暂缓/NO-GO；禁止直接把 A100-40GB 步时/显存或结果外推到 4×4090。

| 阻塞项 | 风险描述 | 对应代码/证据位置 | 清零判据 | 责任窗口 |
| :--- | :--- | :--- | :--- | :--- |
| **B1（已清零 2026-12-17 16:18 UTC）：0 个 RL checkpoint 完成 merge → 评测闭环** | 迄今无任何 1.7B/4B RL checkpoint 跑过 `verl.model_merger` → vLLM → `eval_base_awm_unseen.py`；训练侧机制信号不能替代 unseen 质量提升。 | `verl/verl/model_merger/`、`scripts/eval_base_awm_unseen.py` | 4B A100 Arm A & B 跑完 80 步 → `verl.model_merger` 导出并核验 `lora_alpha==32` → 配对 `AWM-Unseen-250` 出分（对照 Base 17.40% 与 `S*` 20.70%），确认不退化且方向合理。 | 4B 窗口（`colab-mcp-3`） |
| **B2（已完成代码路径 GPU 冒烟；`b_max=0.20` 投影未触发需诚实注记/未验证）：4 条算法/消融代码路径 GPU 0 步** | `Arm 1 (ppo_clip)`、`Arm 2a (sfc_kl)`（M1/M5 修复后）、Scheme B `filter_groups.enable=true`（H2 `turn_metric` vs `r_task`）、`b_max=0.20` 均从未在真实 GPU 上跑过 1 步。 | `src/gate5b/rsc_tis.py`、`verl/verl/trainer/ppo/v1/streaming_dataloader.py`、`configs/arms/arm{1_dapo,2a_sfc}.yaml` | 在 1.7B A100 上分别完成 2–10 步真实 GPU 冒烟，确认零报错、support/topk 校验通过、指标符合机制预期；`b_max=0.20` 另需有 normal 组触发（`b_x_applied_groups>0`）才能验证投影效果。 | 1.7B 窗口（`colab-mcp-2`） |
| **B3（仍未清零）：`autodl_4x4090.yaml` 配置隐患 + 0 实测** | `configs/hardware/autodl_4x4090.yaml` 未覆盖 `actor.strategy`、`model_dtype`、`offload_policy`，直接继承 `base.yaml` 的 **`fsdp`（FSDP1）+ `fp32` + `param/optimizer_offload=true`**，与所有已验证的 `fsdp2 + bf16` 配方不一致；且 4090 24GB 下 `util=0.55`（13.2GB）扣除 4B 权重 7.6GB 后 KV 余量极窄。 | `configs/hardware/autodl_4x4090.yaml:1-32`、`configs/base.yaml:15-68` | 上机前先修正 `autodl_4x4090.yaml` 为 `fsdp2 + bf16`；到 4×4090 实机后先跑 **2-step probe** 实测 `offload_policy=false/true`、`util=0.50-0.65`、`batch=8/16`、`wm=1/1.25`、NCCL 通信与 `awm_env_server` 128 并发承载力，再锁参开跑。 | 总控 / 4×4090 窗口 |
| **B4（已清零：修复 + resume 2+2 实测通过）：`summarize_run.py` 两处汇总缺陷 + resume 未实测** | ① `scripts/summarize_run.py:629-632` 只读 `_runtime_evidence/`，未合并 `_runtime_evidence_superseded/`，一旦触发 `resume_mode=auto` 会静默丢失前半段证据；② `:231-234` `idx_kept` 嵌套了 `abs_sum > 0` 条件，交叉核验成同义反复。 | `scripts/summarize_run.py:231-234, 629-632` | 修复 `summarize_run.py` 并实测一次 `resume_mode=auto`（2+2 步）跨段合并汇总，确保长跑中断可无损接续。 | 1.7B 窗口 / 总控 |
| **B5（部分清零，仍未完全清零）：`environment.lock` 锁文件已本地补齐 + `git_dirty` 未清零** | Phase 3 R2 本地已把 H2/P0 修改后的 `verl/verl/trainer/ppo/v1/streaming_dataloader.py` 纳入 `environment.lock` 并更新 `trainer_base.py`，当前 6 个 verl 文件 SHA256/行数与磁盘精确匹配（L1 check 8 通过）；但 13 个 Allowed 代码/配置改动与文档同步仍在本地未 commit/push，多份历史 manifest 仍记录 `git_dirty=true`。 | `environment.lock:25-31` | 审阅后 commit/push 干净 commit（`git_dirty=false`）并保持 `environment.lock` 6 文件匹配；HF/Drive 归档同步按权限执行；4×4090 启动前再核验。 | 总控 / 用户确认 |

---

## 2. 4×RTX 4090 硬件迁移风险分析（不可拿 A100-40GB 线性外推）

1. **显存墙（24GB vs A100 40GB）**：
   - 4B `S*` 在 A100-40GB 上 `batch=8, util=0.70, offload=false` 实测峰值已达 **`38.96 / 40.96 GiB`（95.1%）**，actor 自身峰值 **`17.65 GiB alloc / 18.68 GiB reserved`**。
   - 迁移到 4×RTX 4090（每卡 24GB，`fsdp_size=4`）时：FSDP2 将模型/梯度/优化器分片到 4 卡，单卡 actor 静态显存可大幅下降，但 **vLLM rollout（`TP=1, DP=4`）每卡仍需完整加载 4B bf16 权重（~7.6 GiB）** + 24576 上下文 KV cache + CUDA graphs。因此 `gpu_memory_utilization=0.55`（13.2 GiB）在 4090 上可能触发 KV 抢占，而盲目拉高 `util` 又可能与 actor 激活争抢导致 OOM。**必须用 2-step probe 实测 `offload_policy=false` vs `true` 以及 `util=0.50 / 0.55 / 0.60` 的真实峰值。**
2. **步时与吞吐（禁止用 2-step probe 估 80 步总时长）**：
   - 4B A100-40GB 2-step probe 稳态为 `103.6s/step`，但 55 步真实长跑均值为 **`162.3s/step`（+56%，中位 `161.3s`，max `219.0s`）**，长尾多轮轨迹显著拉长 `gen`（19.9s→48.7s）与 `update_actor`（75.3s→101.8s）。
   - 因此 4×4090 的单臂成本必须在 **2-step probe 实测步时基础上乘以 1.3–1.5× 长尾系数** 进行预算保守估算。
3. **单进程 AWM Server 与主机 CPU/RAM 承载**：
   - 4×4090 下 `batch=16, n=8` 对应单批 128 条轨迹（叠加 `watermark_batches=1` 异步预取可达 ~160–200 在途会话），按实测 `~810 MiB + 93 MiB × active_sessions` 计算，AWM server RAM 需求约 **16–20 GiB**，需确认 AutoDL 宿主机 CPU 核数（建议 ≥24 核）、RAM（建议 ≥128 GiB）及 `/dev/shm`（建议 ≥32 GiB）。
4. **NCCL / PCIe 通信与 `update_weights`**：
   - 4090 无 NVLink（走 PCIe Gen4），`fsdp_size=4` 下 `all_gather`/`reduce_scatter` 与 `update_weights` 耗时从未实测；建议 probe 中显式检查 `nccl_timeout=600`、PCIe P2P 设置（必要时 `NCCL_P2P_DISABLE` 排查）及 `timing_s/update_weights` 占比。

---

## 3. 4×RTX 4090 正式实验矩阵与论文定位

> **全臂锁定公共条件**：起点 `S* = runs/arm0_sft_s2/model/merged`（仅 Arm 0-RL 用 Base W0）；主池 `runs/pool_frontier_1200/pool_frontier_1200.jsonl`（SHA `b4a7bf62...`，4B S* 实测含 39.5% mixed + 60.5% zero-var，功效充足无需换池）；预算 `max_turns=20 / max_tokens_per_turn=512 / 8192+16384=24576 / max_tool_response_length=1200 / loss_scale_factor=512`；`rollout.n=8`；`seed=2026`；`save_freq=10`；`resume_mode=auto`；所有主对比严格单变量。

### 3.1 推荐实验矩阵（按优先级分档）

| 档位 | 臂名称 | 关键变量覆盖（相对旗舰 Arm 2b） | 步数 | 论文定位 | 评测范围 |
| :--- | :--- | :--- | --: | :--- | :--- |
| **P0-0** | `4x4090_probe_*` | 测 `fsdp2+bf16`、`offload=false/true`、`util`、`batch=8/16`、`wm=1/1.25` | 2×2~4 | 工程准入 / 锁参 | 仅机制与吞吐，不评测 |
| **P0-1** | **Arm 2b (`gvpo_taca`, 旗舰)** | 默认：`rsc_tis (beta=0.01, lam=0.5)`, `gvpo_taca (b_max=0, c_hard=0.25, b_exec=true)`, `fg=false` | 80 | **论文主表（主方法）** | AWM-Unseen-250（配对 Base & `S*`）+ BFCL v4 + $\tau^2$-bench |
| **P0-2** | **Arm 2b (`group_centered`)** | `--override gate5b.advantage_mode=group_centered` | 80 | **论文主表（核心信用分配对照）** | AWM-Unseen-250 + BFCL v4 |
| **P0-3** | **Arm 1 (`ppo_clip`)** | `--arm arm1_dapo`（`bypass_mode + ppo_clip [0.2, 0.28]`, 零额外 KL） | 80 | **论文主表（Loss/TIS 对照）** | AWM-Unseen-250 + BFCL v4 |
| **P0-4** | **Arm 2a (`sfc_kl`)** | `--arm arm2a_sfc`（`sfc_beta_0=0.08` forward KL, 无 IS） | 80 | **论文主表（KL 方向对照）** | AWM-Unseen-250 + BFCL v4 |
| **P1-1** | **Arm 0-RL（Zero-SFT）** | `--arm arm0_rl`（Base W0 起步，其余同旗舰） | 80 | **主表 / 消融表（验证 `S*` 必要性）** | AWM-Unseen-250 |
| **P1-2** | **消融 C (`c_hard=0`)** | `--override gate5b.c_hard=0.0` | 80 | **消融表（隔离零方差组 hard 恢复）** | AWM-Unseen-250 |
| **P1-3** | **消融 D (`b_exec_enabled=false`)** | `--override gate5b.b_exec_enabled=false` | 80 | **消融表（隔离 exec 轮重加权）** | AWM-Unseen-250 |
| **P1-4** | **消融 E1/E2（Scheme B DAPO）** | `filter_groups.enable=true` 下 `metric=turn_metric` vs `metric=r_task` | 80×2（或 40×2） | **消融表（DAPO 过滤耦合对照）** | AWM-Unseen-250 |
| **P2** | **稳健性与扩展项** | ① 旗舰第二 seed (`2027`)；② `b_max=0.20`（仅当 1.7B mixed 池证实正向增益时上 4B）；③ `pool_mixed_292` 对照；④ `sync` vs `colocate_async` 短程吞吐对照 | 视余量 | **附录 / 稳健性分析** | 按需 AWM-Unseen-250 |

---

## 4. 条件化 GPU-h 预算测算（上限 ≤140 GPU-h）

因 4×4090 尚未实测，预算按 **两种实测场景** 条件化给出（每小时墙钟 = 4 GPU-h；单次 AWM-Unseen-250 + BFCL 独立 vLLM 评测按 1–2 GPU-h 计）：

| 场景假设（由 P0-0 probe 实测拍板） | 单 80-step 臂墙钟 / GPU-h（含 ~1.4× 长尾与 save） | P0 全套（Probe + 4 主臂 + 评测） | P0 + P1 精选（再加 Arm 0-RL + C + D + E1/E2） | 预算裁决策略 |
| :--- | :--- | :--- | :--- | :--- |
| **乐观/基准场景**：`fsdp2+bf16, offload=false`, 实测均值 `120–160s/step` | 2.7–3.6 h / **10.7–14.2 GPU-h** | **~52–68 GPU-h** | **~110–138 GPU-h**（全部控制在 ≤140 GPU-h 内） | 跑齐 P0（4 主臂）+ P1（Arm 0-RL + C + D + E1/E2），余量补旗舰 seed 2027 或 `b_max=0.20`。 |
| **保守场景**：24GB 迫使开 `offload_policy=true`, 实测均值 `220–270s/step` | 4.9–6.0 h / **19.6–24.0 GPU-h** | **~88–106 GPU-h** | 超出 140 GPU-h，需裁剪 P1 | **保 P0 四主臂（~95 GPU-h）+ 优先补 P1-1 (Arm 0-RL) 与 P1-2 (`c_hard=0`)**（合计 ~135 GPU-h）；D/E/G 消融以 40-step 同口径或留待增补预算。 |

---

## 5. 上机前最后检查单（Go / No-Go Checklist）

- [x] 4B A100 Arm A & Arm B 80-step 均完成，经 `verl.model_merger` 导出（`lora_alpha==32`）并完成配对 `AWM-Unseen-250` 评测；确认无须修改核心算法或超参。（已完成：A `26.20%`、B `25.40%`，vs Base `17.40%`/`S*` `20.70%` 均显著；A vs B `+0.80pp` 不显著）
- [x] 1.7B A100 完成 Arm 1 (`ppo_clip`)、Arm 2a (`sfc_kl`)、Scheme B (`turn_metric` vs `r_task`)、`b_max=0.20` 真实 GPU 冒烟与 `resume_mode=auto` 验证。（已完成代码路径/机制冒烟；附注：G 的 `b_x_applied_groups=0`、`b_x_z` 投影未触发且未验证正向效果）
- [ ] 修复 `configs/hardware/autodl_4x4090.yaml`（显式 `fsdp2 + bf16`）、审阅并提交 Phase 3 R2 本地 13 个代码/配置改动（含 `scripts/summarize_run.py` step-sum、`environment.lock` 6 文件哈希、文档同步），并推送干净 commit（`git_dirty=false`）。（summarize/resume 与 `environment.lock` 本地已完成；autodl 配置与 commit/push 仍未清零）
- [ ] 4×4090 到机后先跑 P0-0 2-step probe，拿到真实步时与显存峰值，按第 4 节预算表二选一锁定最终臂数，随后一气呵成跑完主矩阵。（当前无 4×4090 实机，暂缓）
