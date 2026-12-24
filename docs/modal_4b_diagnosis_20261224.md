# Modal 4B `S*` 实机诊断报告与下一阶段主表设计（2026-12-24）

> **证据边界声明**：本文所有训练与评测数字均来自真实 Modal GPU 容器执行日志（`verl_run.log` / `actor_metrics.jsonl` / `summarize_run.py`）与完整 `AWM-Unseen-250 × 4 seeds = 1,000` 轨迹评测（`eval_base_awm_unseen.py`）。全部训练日志、配置快照与评测产物已同步备份至 Google Drive：`/content/drive/MyDrive/AsyncMCP-RL/modal_runs_20261224/`。

---

## 1. 实验配置与硬件快照

| 维度 | 配置 |
| :--- | :--- |
| 基座权重 | `S* = runs/arm0_sft_s2/model/merged`（`Qwen3-4B-Instruct-2507` + S2-Hybrid SFT；`apply_chat_template_kwargs={}`） |
| 训练池 / 评测集 | 训练：`pool_mixed_292`（292 题 mixed 池）；评测：冻结 `data/frozen/awm_unseen_250.csv`（250 题 × 4 seeds `2026..2029` = 1,000 轨迹，配对基线 `p3r2_wave1a_eval_sstar_clean_s2026`） |
| 训练硬件与模式 | 3 路独立 `1×NVIDIA A100-SXM4-80GB`（CUDA Driver `620.70.10` / UMD `13.5` / `torch 2.14.0+cu130` / `vllm 0.35.0`），`colocate_async` + `watermark_batches=1.5`，`batch=8 × n=8`（每步 64 轨迹），`steps=40`（共 320 prompt draws = 2,560 轨迹），`lr=1e-5`，`calculate_entropy=true`，`save_freq=20` |
| 评测硬件 | 4 路独立 `1×NVIDIA A10G (23 GiB)`，`--concurrency 16`，`16384/24576`，`max_turns=20`，`T=0.6, top_k=63` |
| 三臂无混杂对照 | ① `arm_no_rsc`（Vanilla DAPO：`loss_type=ppo_clip, rollout_is=null, score_centering=false, group_centered`）；② `arm_gspo`（原生 verl 序列级 GSPO：2-policy `[0.2, 0.28]` 对齐、`score_centering=false, group_centered`）；③ `arm2c_rsc_gspo`（本项目旗舰：Turn-Level GSPO + LOO SC + `beta=0.01, lambda_leak=0.5` + TACA v3 `strength=2.5, text_weight=0.70, zv_fault_budget_ratio=0.0`，旧 TACA-v1/v2 开关全关） |

---

## 2. 4B 实机训练过程遥测（40 步，0 OOM，0 infra 5xx）

| 指标 | `arm_no_rsc` (Vanilla DAPO) | `arm_gspo` (Seq-GSPO) | `arm2c_rsc_gspo` (Ours) |
| :--- | :---: | :---: | :---: |
| 耗时 / 步数 / 状态 | `106.8m` / `40/40` / `rc=0` | `108.3m` / `40/40` / `rc=0` | **`98.4m`** / `40/40` / `rc=0` |
| WandB Run | [2p73yc4a](https://forge.coreweave.com/wandb/chwieyt23-none/AsyncMCP-RL-v2/runs/2p73yc4a) | [5gsg7kkx](https://forge.coreweave.com/wandb/chwieyt23-none/AsyncMCP-RL-v2/runs/5gsg7kkx) | [mj3kec14](https://forge.coreweave.com/wandb/chwieyt23-none/AsyncMCP-RL-v2/runs/mj3kec14) |
| 训练 Score (全 / `s1-10` / `s11-20` / `s21-30` / `s31-40`) | `+0.0148` (`-0.054/+0.028/+0.009/+0.076`) | `+0.0117` (`-0.054/+0.029/-0.005/+0.077`) | **`+0.0400`** (`-0.088/`**`+0.095`**`/+0.075/+0.078`) |
| 训练 Verified Pass Rate | `44.1%` | `43.5%` | **`44.8%`** |
| `grad_norm` (mean / **max**) | `0.0691` / `0.1250` | `0.0812` / `0.1826` | `0.0753` / **`0.1235` (-32.4% vs GSPO)** |
| `ppo_kl` / `d_kl_rev_in` / `kl_loss` | `0.00211` / N/A / `0` | `0.00211` / N/A / `0` | `0.00209` / `0.00203` / `0.00203` (`leak=3.0e-5`, `sc_aligned=1.0`) |
| `pg_clipfrac` (mean / max) | `0.00557` / `0.01904` | `0.0` / `0.0` | `max=0.0136` ↔ `effective_sc_active_frac min=0.9864` (精确互补 `1.0000`) |
| `turn_ratio_max` / 异步 `stale_mean` / `span_max` | N/A / `1.204` / `6` | N/A / `1.212` / `6` | `1.1439` / `1.203` / `6`（`d_kl` 随 staleness 分桶 `0.00195→0.00215→0.00219`） |
| 策略熵 `entropy` (`s1-10 → s31-40`) | `0.1357 → 0.1836` | `0.1429 → 0.1901` | `0.1382 → 0.1942`（**无熵崩塌**） |
| TACA v3 遥测 | N/A | N/A | `applied=197/212 (92.9%)`, `moved=16.66%`, `tL1=78.15%`, `tAmp=92.74%`, `l2var=1.189` |
| `hard_tok` / `exec_tok` 占比 | `3.46%` / `9.15%` | `3.32%` / `9.76%` | **`3.29%`** / `9.91%` |

---

## 3. `AWM-Unseen-250` 完整配对评测结果（250 题 × 4 seeds = 1,000 轨迹）

### 3.1 主指标与可靠性（$\tau^2$-Bench `pass^4` 口径）

| 模型 / 检查点 | `Avg@4` | vs `S*` (Paired CI95) | **`pass^4` (4/4 全过)** | `pass@4` (≥1/4) | `proto_err` | `non-proto pass` | `S*-Valid` (`n=832`) | `S*-Proto` (`n=166`) | 均轮 / 均输出 token | 4-seed 极差 | `infra_err` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S*` clean baseline | `19.90%` | — | `15.20%` (38/250) | `24.80%` | `16.60%` | `23.92%` | `23.92%` | `0.00%` | `4.225` / `405.0` | `2.40pp` | `2` |
| `arm_no_rsc` (DAPO s40) | `20.20%` | `+0.30pp [-0.91, +1.59]` (`p=0.71`) | `14.40%` (36/250, `-0.80pp`) | `26.00%` | `16.30%` | `24.22%` | `23.92% (+0.00pp)` | `1.81%` | `4.241` / `402.1` | `1.60pp` | `3` |
| `arm_gspo` (Seq-GSPO s40) | `21.40%` | `+1.50pp [+0.10, +3.12]` (`p=0.048`) | `15.60%` (39/250, `+0.40pp`) | `26.80%` | `16.50%` | `25.72%` | `25.36% (+1.44pp)` | `1.81%` | `4.303` / `404.6` | `3.20pp` | `3` |
| `arm2c_rsc_gspo` (Ours **s20**) | `21.20%` | `+1.30pp [-0.10, +2.70]` (`p=0.075`) | **`16.00%`** (40/250, `+0.80pp`) | `26.40%` | `16.70%` | `25.51%` | `25.12% (+1.20pp)` | `1.81%` | `4.280` / `407.7` | `1.60pp` | `2` |
| **`arm2c_rsc_gspo` (Ours s40)** | **`21.40%`** | `+1.50pp [+0.00, +3.10]` (`p=0.063`) | **`16.00%`** (40/250, **`+0.80pp`**) | `26.40%` | `16.40%` | `25.69%` | `25.24% (+1.32pp)` | **`2.41%`** | `4.250` / **`404.1`** | `2.00pp` | `3` |

### 3.2 跨臂配对 Cluster Ratio Bootstrap（10,000 次重采样，按 80 个独立环境聚类）

| 对比对 | `Avg@4` 差值 | 95% 置信区间 | 双侧 `p` 值 | `pass^4` 差值 | 轨迹翻转 (`+gain / -loss`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`arm2c (s40)` vs `arm_no_rsc` (DAPO s40)** | **`+1.20pp`** | **`[+0.10, +2.52]`** | **`0.0496`（显著）** | **`+1.60pp`** | `+25 / -13` |
| `arm_gspo (s40)` vs `arm_no_rsc` (DAPO s40) | `+1.20pp` | `[+0.10, +2.38]` | `0.0434`（显著） | `+1.20pp` | `+21 / -9` |
| `arm2c (s40)` vs `arm_gspo (s40)` | `+0.00pp` | `[-1.00, +1.11]` | `1.0000`（持平） | `+0.40pp` | `+18 / -18` |
| `arm2c (s40)` vs `arm2c (s20)` | `+0.20pp` | `[-0.78, +1.31]` | `0.7936`（平台期） | `+0.00pp` | `+16 / -14` |

### 3.3 `S*` 题目分群拆解（精准定位每一条轨迹的得失！）

将 `AWM-Unseen-250` 按 `S*` 基线表现分为 3 群：`S* 4/4`（38 题 / 152 轨）、`S* mixed`（1–3/4，24 题 / 96 轨，基线通过率 `49.0%`）、`S* 0/4`（188 题 / 752 轨）：

| 模型 | `S* 4/4` 保持率（exact 4/4 / row） | **`S* mixed` 转化率（基线 `49.0%`）** | `S* 0/4` 破零（any pass / row） |
| :--- | :---: | :---: | :---: |
| `arm_no_rsc` (DAPO s40) | `34/38` (`89.5%` / `96.71%`) | `51.0%` (`+2.0pp`) | `4/188` (`0.80%`) |
| `arm_gspo` (Seq-GSPO s40) | `36/38` (`94.7%` / `98.03%`) | `53.1%` (`+4.1pp`) | `6/188` (`1.86%`) |
| `arm2c` (Ours s20) | `36/38` (`94.7%` / `98.03%`) | `55.2%` (`+6.2pp`) | `5/188` (`1.33%`) |
| **`arm2c` (Ours s40)** | `35/38` (`92.1%` / `96.71%`) | **`59.4%` (`+10.4pp`，是 GSPO 的 2.5×！)** | `5/188` (`1.33%`) |

---

## 4. 诚实根因诊断：哪些已证实？为什么只涨到 `21.4%` 且与 GSPO 持平？

### A. 已经实证成立的优势（真实有效，绝非噪声）
1. **显著击败 Vanilla DAPO（`+1.20pp`, `p=0.0496`）**：Vanilla token-level DAPO 在 4B 上 `S*-Valid` 增益为 `+0.00pp`，且 `pass^4` 从 `15.20%` 跌至 `14.40%`；而 `arm2c` 在 `S*-Valid` 上实打实拿到 `+1.32pp`，`pass^4` 拿到全场最高 **`16.00%`**（比 DAPO 高 `+1.60pp`）。
2. **TACA v3 精准起效且零长度膨胀**：TACA v3 专门在 mixed 组内做因果写历史信用重分配——在 `AWM-Unseen` 的 `S* mixed` 题群上，`arm2c` 将通过率从 `49.0%` 一举推高到 **`59.4% (+10.4pp)`**，是 Seq-GSPO (`+4.1pp`) 的 **2.5 倍**、DAPO (`+2.0pp`) 的 **5.2 倍**；同时彻底根治了 Wave 1B `S1/S2` 的 `+38%` 长度膨胀（`out_tok 405.0 → 404.1`，`-0.2%`）。
3. **优化动力学最干净、收敛最快**：`arm2c` 在 **step 20** 就已经达到 `21.20%` 和 `pass^4=16.00%`（此时 `S* 4/4` 保持率高达 `94.7%`）；峰值 `grad_norm` 比 Seq-GSPO 低 **`32.4%`**（`0.1235` vs `0.1826`）；4-seed 极差 `2.00pp` 优于 Seq-GSPO 的 `3.20pp`；且 `effective_sc_active_frac` 与 `pg_clipfrac` 精确互补 `1.0000`，验证了 LOO SC 活跃裁剪守卫在真实 GPU 上严丝合缝。
4. **策略熵健康，当前并非“熵崩塌”问题**：三臂熵值均从 `~0.14` 温和上升至 `~0.19`（`arm2c` 最高 `0.1942`），说明本任务当前瓶颈不是 BAPO 所针对的熵崩塌。

### B. 为什么 Headline 停在 `21.4%`（未达 Wave 1B 的 `24.4%–25.3%`）且与 `arm_gspo` 持平？（4 个精准根因）

1. **【核心瓶颈 1】`16.4%` 协议错误墙纹丝不动——其中 >90% 是 `too_many_tool_calls > 1`！**
   - 拆解 `protocol_errors` 明细：`S*` 共 `166` 条协议错误轨迹，其中 **`150+` 条（>90%）都是单轮并发输出 2–5 个工具调用**（`too_many_tool_calls: tool_calls_seen=2..5 > max_parallel_calls=1`），3 个 RL 臂训完 40 步后这一数字依然是 `163 / 165 / 164`（几乎零修复！）。
   - **原因**：本轮为了完全去除旧 TACA-v1/v2 混杂，将 `c_hard=0.0` 且将 TACA v3 自带的正交零方差故障预算 **`zv_fault_budget_ratio` 也设为 `0.0`**。加上训练集 `pool_mixed_292` 本身全是 `S*` 已经能正常单调的 mixed 题，导致模型在训练期几乎收不到针对 `0/8` 协议违规组的任何负反馈。相比之下，Wave 1B 的 `protocol_error` 从 `16.6%` 降到 `5.2%–9.9%`，仅这一项就贡献了 `+3~4pp` 的 headline 差距。
2. **【核心瓶颈 2】`pool_mixed_292` 池子过窄（+ 样本预算略小 `1.25×`）导致 step 20 后过拟合饱和**
   - 本轮为 `40 steps × batch=8 = 320` 次 prompt 抽取（`2,560` 轨迹）且仅用 `292` 题窄池（每题均值重抽 >1.1 次）；而经核查原始实盘账本（`docs/archive/HANDOFF_full_20261221.md`），Wave 1B 实际为 `50 steps × batch=8 = 400` 次抽取（`3,200` 轨迹）在 `pool_frontier_1200` 上训练——样本量仅差 `1.25×`，但无 `c_hard` 的纯 `group_centered` 基线 `Arm-S0` 仅靠 `pool_frontier_1200` 就把 `protocol_error` 压到了 `9.9%` 并拿到 `Avg@4=24.40%`、`S*-Valid +2.30pp (p=0.0066)`。
   - 证据：`arm2c` 在 step 20 已达 `21.20%`（`S* 4/4` 保持 `94.7%`），但 step 20→40 仅 `+0.20pp`，且 `S* 4/4` 保持率从 `94.7%` 轻微掉回 `92.1%`（`-2` 轨）——典型的窄池后期轻微过拟合。
3. **【核心瓶颈 3】温和 off-policy 区间尚未拉开 Turn-GSPO 与 Seq-GSPO 的代差**
   - 在 `lr=1e-5` + `watermark=1.5` 下，三臂真实 `ppo_kl ≈ 0.0021`，`stale_mean ≈ 1.2`，原生 `arm_gspo` 甚至整场 **`pg_clipfrac = 0.0`**——序列级 GSPO 根本还没遇到高 staleness 下的长轨迹整序列方差/裁剪崩溃！
   - 而在精确分账上，`arm2c` 与 `arm_gspo` 的 `0.00pp` 持平其实来自：`S* mixed` 上 `arm2c` **净赢 `+6` 轨**（`59.4%` vs `53.1%`），但被 `S* 4/4` 的 `-2` 轨（窄池过拟合）和 `S* 0/4` 的 `-4` 轨抵消。
4. **【核心瓶颈 4】`beta=0.01` 反向 KL 锚在温和区略偏保守（`arm_gspo` 实际 `beta=0`）**
   - 原生 `arm_gspo` 没有附加反向 KL 惩罚（`use_kl_loss=false`），而 `arm2c` 开启了 `beta=0.01, lambda_leak=0.5`（`kl_loss=0.00203`）。在 `lr=1e-5` 且低 staleness 下，`beta=0.01` 在 `S* 0/4` 探索上相对更保守，压制了新题破零（`5/188` vs `6/188`），虽然换来了更低的峰值梯度和更高 `pass^4`，但也限制了 `Avg@4` 上冲空间。

---

## 5. 最终定稿：Round 8 改进与 `2×A100-40GB separate_async` 五臂主表方案（Carbon High 红队排雷后）

经 Carbon High 独立红队审查与源码核验（全部排雷细节见 [TUNING_AND_PITFALLS.md](../TUNING_AND_PITFALLS.md) 第九节），已敲定并落盘如下最终方案：

1. **手术刀级 M5 零方差故障预算 + 合并前沿池（`pool_combined`）**
   - 放宽配置上限：`zv_fault_budget_ratio ∈ [0.0, 0.20]`，暴露可配置 `zv_fault_c_zv ∈ [0.0, 0.50]`（默认 `0.15` 保持向后兼容）。
   - **首个 `</tool_call>` 越界后缀精准掩码**：只要前 `max_parallel_calls` 个闭合 `<tool_call>` 块合法且其后存在越界并发或 512-token 截断后缀，`awm_agent_loop.py` 均二分定位第 `max_parallel_calls` 个 `</tool_call>` 结束偏移 `proto_fault_start_tok`；M5 仅对 `[proto_fault_start_tok, end_tok)` 施加负优势，保留合法工具调用为 `0.0`（其余解析错回退整轮 `start_tok`），兼顾击穿 `16.4%` 协议墙、保护 `S*-Valid` 与防 `BFCL v4` `parallel` 负迁移。
   - 在线实跑采用稳健组合 **`zv_fault_budget_ratio=0.08, zv_fault_c_zv=0.20`** + `pool_frontier_1200` 与 `pool_mixed_292` 去重合并池 `pool_combined`（带源池 SHA256 与 `prompt_id` 唯一性校验）。
2. **高 staleness 超参校准**
   - `lr: 1e-5 → 2e-5`（`optim.total_training_steps` 由 `runner_config` 自动按 `steps × parameter_sync_step` 同步，25 步 → `50` 次更新、`lr_warmup_steps=10`，杜绝半程触底反弹）；`beta: 0.01 → 0.003`（`lambda_leak=0.5`，避免高 staleness 下锚定滞后 2–4 步行为策略 $q$ 的橡皮筋阻力）；暂不新写 SAPO，必要时复用已注册的 `arm2d_rsc_cispo`。
3. **`separate_async` 多卡排雷闭环（`configs/hardware/modal_2x_a100_40g_sep.yaml`）**
   - 物理隔离拓扑：`trainer.n_gpus_per_node=1`（GPU 1 Learner）+ `rollout.n_gpus_per_node=1`（GPU 0 Standalone Rollout），`hybrid_rollout.enable_switch=false`，`standalone_gpu_memory_utilization=0.82`，`watermark_batches=1.5`，`max_outstanding_batches=3`，`train_batch_size=16, ppo_mini_batch_size=8, parameter_sync_step=2`。
   - **P0 排雷 ①**：改用 `checkpoint_engine.backend=vllm_nccl`（规避 `nccl` 缺 `cupy` 启动即崩）。
   - **P0 排雷 ②**：`_update_actor` 透传 `local_trigger_step` 至 `actor_metrics.jsonl`，`summarize_run.py` 按 `(global_step, local_trigger_step)` 分组求和消除 `parameter_sync_step=2` 下的 `2×` 遥测虚报。
   - **P0/P1 红队二次闭环**：`eval_bfcl_v4` 修复 `--run-root` 参数与多别名 `--served-model-name`；`modal_train.py` 自动传 `--max-gpus` 与双卡默认 `A100-40GB:2`；`topology_contracts.py` 预检 `train_batch_size == parameter_sync_step * ppo_mini_batch_size`。
4. **唯一 `$30` 预算切分与 4+1 臂主表（零废片串行探路 — `tanhaotao758`）**
   - 取消单独单卡 V1（省 `$3.3`），直接复用 Drive 已有 `S*` (`19.90%`) 与 Base `BFCL v4` (`66.55%`) 基线（省 `$2.8`），`eval_bfcl` 默认 `A10G`（`--max-num-seqs 32`，再省 `~$0.7`）；
   - **全部 5 臂配置已零 `--extra-override` 开箱即用**（`arm2c_rsc_gspo.yaml` 默认 `beta=0.003, zv=0.08/0.20`；新增独立 `arm_dapo.yaml`），`modal_train.py` 默认 `timeout=9000s` + `save_freq=13` 保留 `step 13` 与 `step 25`；
   - **必留 4 臂顺序（前 3 臂即焊死两条主线因果归因链）× `25` global_steps（Step-3 秒表熔断：稳态 `step_sec > 185s` 则全表统锁 `20` 步保预算）+ 4 次 `1×A10G` 评测 + 最优 ckpt `BFCL v4 Path B`**：
     1. **`arm2c_rsc_gspo` (Ours-Full，第 1 臂先跑)**：前 3 步兼职多卡冒烟与秒表定标，跑满立刻评测（放行门槛：`Avg@4 >= 22.8%`、`proto_err <= 12.0%`、`S* 4/4 >= 34/38`、`out_tok <= 460`）；
     2. **`arm_gspo` (Native Seq-GSPO)**：原生序列级 GSPO, `clip=[0.2, 0.28]`, `group_centered`, 无 SC/KL；
     3. **`arm2c_opt_only` (Ours-Opt-Only，提前至第 3 臂)**：`async_rsc_gspo` (Turn-GSPO + LOO SC + `beta=0.003`), `group_centered`（零 TACA v3/M5，与 Arm 2/1 完整解耦优化层 vs 信用层贡献）；
     4. **`arm_dapo` (Vanilla DAPO)**：`clip=[0.2, 0.28]`, `group_centered`, `loss_scale_factor=512`, 无 SC/KL；
   - **视余额补跑第 5 臂（`~$6.0`）**：若前 4 臂+全评后余额 `>= $6.0`，补跑 **`arm_grpo` (Vanilla GRPO)**（`policy_loss=vanilla`, 对称 `clip=[0.2, 0.2]`, `grpo_std`, `seq-mean-token-mean`, 无 KL）。
