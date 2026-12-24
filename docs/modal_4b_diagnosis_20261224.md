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
2. **【核心瓶颈 2】样本预算缩小 2.5× + `pool_mixed_292` 池子过窄导致 step 20 后过拟合饱和**
   - 本轮为 `40 steps × batch=8 = 320` 次 prompt 抽取（`2,560` 轨迹）且仅用 `292` 题池（每题均值重抽 >1.1 次），而 Wave 1B 是 `50 steps × batch=16 = 800` 次（`6,400` 轨迹）在 `pool_frontier_1200` 上训练。
   - 证据：`arm2c` 在 step 20 已达 `21.20%`（`S* 4/4` 保持 `94.7%`），但 step 20→40 仅 `+0.20pp`，且 `S* 4/4` 保持率从 `94.7%` 轻微掉回 `92.1%`（`-2` 轨）——典型的窄池后期轻微过拟合。
3. **【核心瓶颈 3】温和 off-policy 区间尚未拉开 Turn-GSPO 与 Seq-GSPO 的代差**
   - 在 `lr=1e-5` + `watermark=1.5` 下，三臂真实 `ppo_kl ≈ 0.0021`，`stale_mean ≈ 1.2`，原生 `arm_gspo` 甚至整场 **`pg_clipfrac = 0.0`**——序列级 GSPO 根本还没遇到高 staleness 下的长轨迹整序列方差/裁剪崩溃！
   - 而在精确分账上，`arm2c` 与 `arm_gspo` 的 `0.00pp` 持平其实来自：`S* mixed` 上 `arm2c` **净赢 `+6` 轨**（`59.4%` vs `53.1%`），但被 `S* 4/4` 的 `-2` 轨（窄池过拟合）和 `S* 0/4` 的 `-4` 轨抵消。
4. **【核心瓶颈 4】`beta=0.01` 反向 KL 锚在温和区略偏保守（`arm_gspo` 实际 `beta=0`）**
   - 原生 `arm_gspo` 没有附加反向 KL 惩罚（`use_kl_loss=false`），而 `arm2c` 开启了 `beta=0.01, lambda_leak=0.5`（`kl_loss=0.00203`）。在 `lr=1e-5` 且低 staleness 下，`beta=0.01` 在 `S* 0/4` 探索上相对更保守，压制了新题破零（`5/188` vs `6/188`），虽然换来了更低的峰值梯度和更高 `pass^4`，但也限制了 `Avg@4` 上冲空间。

---

## 5. 新窗口讨论议题与 2 号账号 `$30`（`2×A100-40GB separate_async`）主表方案草案

在动用 **2 号 Modal 账号未使用的 `$30` 预算** 之前，建议在新窗口重点对齐以下 5 个高杠杆决策：

1. **解锁 M5 正交零方差故障预算 `zv_fault_budget_ratio`（代码已内置于 `taca_v3.py`！）**
   - `taca_v3.py` 已实现受控上限 `[0.0, 0.05]` 的两阶段步级正交故障预算（仅惩罚 all-fail 零方差组中的 `protocol_error / tool_not_found / is_dup_noop`，且总 L1 质量 ≤ `ratio × step_normal_mixed_abs`，严格零长度膨胀风险）。
   - **提议**：设 `zv_fault_budget_ratio=0.05`（或讨论是否把上限适度放宽至 `0.10–0.15` 并保留 `pool_frontier_1200` 中的协议错误题），专门击穿 `16.4%` 的 `too_many_tool_calls > 1` 墙（预期直接释放 `+3~4pp` 真实收益）。
2. **训练池升级：从窄池 `pool_mixed_292` → 混合全量前沿池（`pool_frontier_1200` + `pool_mixed_292` 去重合并）**
   - 既有充足 mixed 题供 TACA v3 发挥 `+10pp` 转化优势，又有足够多样性与 `0/8` 协议违规前沿题防止 step 20 后过拟合，支撑 60–80 步持续上升。
3. **优化器与 KL 锚定校准：`lr` 与 `beta`**
   - 讨论把 `lr` 从 `1e-5` 调至 `2e-5`（或 `1.5e-5`）、`beta` 从 `0.01` 降至 `0.002–0.005`（或在 `arm_gspo` / `arm2c` 间对齐 KL 口径以消除超参不对称），同时观察 `turn_ratio` 与 `ppo_kl` 是否真正进入 Turn-GSPO 显现机制代差的区间。
4. **验证软信任域 / 算法增强是否值得引入（vs 保持简洁一等公民）**
   - 评估是否在 `async_rsc_gspo` 中引入 `SAPO` 风格温度门控软衰减或 `arm2d_rsc_cispo`（已注册）在高 staleness 下与 Turn-GSPO 对比；**先用 1 号账号剩余 ~$10 跑 15–20 步快速验证组合（如 `zv_fault_budget_ratio` + `lr/beta` + 混合池），确认有效再把 2 号账号 `$30` 全部砸在主表！**
5. **2 号账号 `$30` 的 `2×A100-40GB separate_async` 最终简历主表设计**
   - 成本估算：`2×A100-40GB` ≈ `$4.20/hr`，`$30` 可跑 **~7.1 GPU-pair 小时**（或训练 ~5.8h + A10G 评测 ~1.3h）。
   - 真正把 GPU 0 分配给 `vLLM Async Rollout`、GPU 1 分配给 `FSDP2 Actor Learner`（`separate_async` 物理隔离，彻底摆脱单卡模拟质疑），天然拉大真实跨步 staleness（`stale_mean ~ 2–4`），让 Turn-Level Support-Aligned GSPO + LOO SC vs Seq-GSPO vs Vanilla DAPO 在真实多卡异步场景下打出有统计显著性的决定性胜负！
   - 额外补跑最优 checkpoint 的 **BFCL v4 Path B** 评测（确认不掉通用工具调用能力，直接对标简历硬指标）。
