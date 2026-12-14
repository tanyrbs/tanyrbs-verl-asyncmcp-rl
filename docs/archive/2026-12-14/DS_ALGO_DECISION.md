> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/DS_ALGO_DECISION.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# DS 算法决策：Dr. GRPO 的取舍，以及 RSC 是否升为主线

> 状态：**DS 建议，待 anti（Architect）审批并更新实验矩阵/TASK。**  
> 背景：面试官会问两个问题——① 为什么用 Dr. GRPO，不用 PPO / GRPO(std) / RLOO / DAPO / GSPO？② RSC 论文有 agentic 环境测试，为什么不以 RSC 为主力？  
> 我的决定：**Dr. GRPO 不改；RSC 从 45 步 Arm 3B 升为 80 步 co-primary；SFC+KL 同为 80 步 co-primary；预注册决策规则，让数据决定 headline。**

---

## 0. 结论

1. **Advantage estimator 保持 Dr. GRPO**：`norm_adv_by_std_in_grpo=false`，纯组均值中心化，不做 std / length 归一化。理由见第 1 节。
2. **RSC 不再只是 45 步 Arm 3B**：升为 **80 步 co-primary**，与 SFC+KL 同预算、同滞后、同数据、同评测。
3. **预注册决策规则**：AWM-Unseen 为主指标，BFCL 与稳定性为副指标；RSC 赢就写 RSC，SFC+KL 赢就写 SFC+KL，平局就写“无显著差异 + 权衡”。
4. **预算从 122.5–131.5 调到 130.5 GPU-h**，仍 ≤140；通过缩短 high-lag / naive / Pure SC 腾出 20 GPU-h。
5. **面试答案从“我们选了 SFC+KL”变成“我们做了同等预算的预注册头对头，数据决定 headline”**——这是更强的回答。

---

## 1. 为什么是 Dr. GRPO，不用其他 estimator

### 1.1 一句话

**Dr. GRPO 是最小、最干净、最不引入额外混淆的 critic-free baseline；它只做组均值中心化，不做 std/length 归一化，正好保护我们设计的 `+0.5/-1.0` vs `+1.0/-1.0` 奖励比例，也避免小样本组 std 放大噪声。**

### 1.2 对比表

| Estimator | Advantage | 优点 | 对本项目的硬伤 | 裁决 |
|---|---|---|---|---|
| **PPO + critic** | 学习 \(V_\psi(s)\) | 方差低、可做 token-level credit | 多轮 DB 状态的值函数难学；value net 显存/调参/稳定性成本高；4×4090 + 2–3 周不划算 | 不用 |
| **GRPO (std)** | \((R-\mu)/\sigma\) | 标准、常见 | 组内 std 小的时候放大噪声；离散奖励 + G=8 时 std 不稳；全同分组 std=0；会扭曲 `+0.5/-1.0` 的 0.75× 比例 | 不用 |
| **Dr. GRPO** | \(R-\mu\) | critic-free；稳定；保留原始奖励尺度；实现最简；与 `filter_groups` 天然配合 | 不做 length/std 归一化，需要靠奖励设计/过滤控制方差 | **用** |
| **RLOO** | \(R_i-\frac{1}{G-1}\sum_{j\ne i}R_j\) | leave-one-out，baseline 无偏性更好 | 与组均值差异仅 \(1/(G-1)\)；换 estimator 会多一个混淆变量；不是本项目的研究问题 | 可做 10 步 sanity，不做主线 |
| **DAPO** | Clip-Higher + 动态采样 | 强基线；工业界常用 | Clip 与 SC 的零漂移恒等式冲突；动态采样与 `filter_groups` 重叠 | **Arm 1 基线**，不做 estimator |
| **GSPO / SAPO** | 序列级 importance ratio | MoE/长序列更稳 | 4B dense + token-level 已足够；会改变 SC 的代数；增加实现风险 | 规模外推/未来工作 |
| **REINFORCE 无 baseline** | \(R\) | 最简单 | 方差高；多轮工具奖励稀疏，训练不稳 | 不用 |

### 1.3 为什么“不用 std”是认真的，不是省事

- 我们的奖励是离散的：`+1.0 / -1.0 / +0.5`；组内 G=8。std 在“接近全同分”的组里非常小，\(\sigma\to0\) 会把微小分差放大成巨大 advantage；`filter_groups` 只能过滤“完全同分”，过滤不了“几乎同分”。
- 我们刻意设计了不可解题 `+0.5/-1.0` 相对可解题 `+1.0/-1.0` 的 **0.75× 梯度幅度**；std 归一化会按组内方差把这个比例改掉，破坏奖励设计。
- Dr. GRPO 的均值中心化保留原始尺度；变长轨迹用“有效 token 求和 / 全局有效 token 数”归一，而不是 per-sequence mean；这和多轮工具轨迹的稀疏奖励更匹配。
- 这不是“Dr. GRPO 一定比 GRPO 好”，而是“在本项目的奖励结构 + 小 G + 变长多轮下，std 归一化引入的方差/比例失真大于它带来的好处”。

### 1.4 面试时的标准回答

> “我们不是在比 estimator，而是在比 SC/KL 的算法路线。Dr. GRPO 是最小混淆的 critic-free baseline：组均值中心化，不做 std/length 归一化。PPO 的 critic 在多轮 DB 状态上太贵；GRPO 的 std 在小 G、离散奖励、近同分组里会放大噪声，还会扭曲我们刻意设计的 0.5/1.0 奖励比例；RLOO 是 drop-in 替代，可以做 sanity，但不值得作为主线；DAPO 是我们的强基线，不是 estimator；GSPO/SAPO 是 32B/MoE 的规模外推，不是 4B dense 的必要项。”

---

## 2. RSC 要不要升为主线

### 2.1 先承认：RSC 的 agentic 证据是真的

RSC 论文（`arXiv:2611.21791`）在 6 个 agent 基准上有结果：AppWorld 较 SC/SC+TIS **+14.3%**、BabyAI 对 IS-PPOClip **9.9×**、Crafter **+52%**、全异步 SWE Config B **+127%（无 IS）/+51%（TIS）**。所以“RSC 有 agentic 环境测试”这个说法成立；面试官问“为什么不以 RSC 为主力”是合理的。

### 2.2 但“有 agentic 证据”不等于“应当唯一主线”

| 维度 | SFC+KL | RSC+TIS |
|---|---|---|
| KL 方向 | 前向 KL（mode-covering） | 逆向 KL（mode-seeking） |
| 强项 | 全分布约束、稳、抗高陈旧度；报告里 7 组高陈旧度实验“唯一全部跑完” | 果断剪枝错误工具词；6 个 agent 基准最强 |
| 弱项 | 剪枝旧错误工具时有“倒拉”惯性 | TIS 方差/长度膨胀；逆向 KL 对低熵 JSON/SQL 工具词更敏感 |
| AWM-1K 证据 | 无直接证据，但机制更保守 | 无直接证据；论文证据来自其他 agent 环境 |
| 4B LoRA 风险 | 低 | 中—高（TIS + MC 逆向 KL + 高滞后） |
| 项目定位 | 稳定性优先的保底主线 | 论文对齐的高风险/高回报挑战者 |

**我的判断**：RSC 值得升到 **80 步 co-primary**，但不适合“唯一主线”：
- 如果 RSC 是唯一主线，一旦 TIS 长度膨胀/逆向 KL 在 SQL/JSON 工具词上不稳，项目就没有干净的主结果；
- 如果 SFC+KL 是唯一主线，面试官会问“RSC 有 agentic 证据，你为什么不比？”——这是个合理的质疑；
- **co-primary + 预注册决策规则**同时解决这两个问题：两条都跑满 80 步，谁赢谁上 headline，输的那条也是机制对比的一部分。

### 2.3 预注册决策规则

- **主指标**：`AWM-Unseen 250` 的 `Pass@1`（final checkpoint）。
- **副指标**：`AWM-Unseen Avg@4`、`BFCL v4 Multi-Turn`（Path B，3 次均值）、`Irrelevance`、`actor/ppo_kl`、`resp_len`、`entropy`、`staleness_age`。
- **判定**：
  - RSC 胜：AWM 主指标 `≥ +2 pp`，且 BFCL 不差于 SFC+KL 超过 `1 pp`；
  - SFC+KL 胜：反向条件；
  - 平局/噪声：`|Δ| < 2 pp`，写“无显著差异 + 稳定性/剪枝权衡”，不硬选赢家。
- **止损**：RSC 在 20 步时若 `actor/ppo_kl > 0.05`、`resp_len > 2×` baseline、或 `Irrelevance` 掉超过 `5 pp`，停止 RSC，写失败诊断，不烧满 80 步。

---

## 3. 修改后的实验矩阵与预算

| 臂 | 起点 | 算法 | 步数 | GPU-h |
|---|---|---|---|---|
| SFT | 原生 Qwen3-4B | 纯原生 Hermes SFT，1.5 Ep | — | 10 |
| Zero-SFT | 原生 Qwen3-4B | SFC+KL (β_t) | 80 | 20 |
| Arm 1 | SFT | DAPO + Token-TIS | 80 | 20 |
| **Arm 2a（co-primary）** | SFT | **SFC+KL (β_t)** | 80 | 20 |
| **Arm 2b（co-primary）** | SFT | **RSC (β_t) + Token-TIS** | 80 | 20 |
| Arm 3A | SFT | 朴素二值奖励 | 30 | 7.5 |
| Arm 3B-high | SFT | 高压 SFC+KL (a≈20–25) | 20 | 5 |
| Arm 3B-high-RSC | SFT | 高压 RSC (a≈20–25) | 20 | 5 |
| Arm 4 | SFT | Pure SC+TIS（崩盘靶子） | 20 | 5 |
| 评测 | — | AWM-Unseen 250 + BFCL 1,924 | — | 18 |
| **合计** | | | | **130.5** |

- 预算 ≤140，留 **9.5 GPU-h** 缓冲。
- 如果 10 步 step-time >0.25 GPU-h/步：先砍 `Arm 3B-high`（-10），再砍 `Arm 3A` 到 20 步（-2.5），再砍 `Zero-SFT` 到 45 步（-8.75）。
- `Arm 2a` / `Arm 2b` 必须同池、同奖励、同滞后、同 80 步；否则“headline 由数据决定”不成立。

---

## 4. 简历 Bullet 3 的改写

> **③ 跨基准效果与细粒度行为优化**  
> 在 250 题冻结 `AWM-Unseen` 与 1,924 题官方 `BFCL v4`（Multi-Turn 800 + Irrelevance 1,124，Path B `QwenFCHandler`，finalist 3 次均值）上，完成 **SFC+KL vs RSC+TIS 的同等 80 步/同等滞后预注册头对头**：RSC 在 AWM-Unseen 上 `[+X pp]`、BFCL multi-turn `[+Y pp]`（或 SFC+KL 以 `[+Z pp]` 胜出，以最终指标为准），并给出前向/逆向 KL 的“稳定性 vs 剪枝”权衡；`BFCL v4` 多轮从 `[B0%]` 提升至 `[B2%]`，Irrelevance 从 `[C_naive%]` 恢复到 `[C2%]`；正确且零冗余轨迹占比 `[Q0%→Q2%]`、首次 4xx 自愈率 `[R0%→R2%]`、状态不变重复调用率 `[D0%→D2%]`。

这样写，面试官问“为什么不用 RSC 当主力”时，答案是“我们没预设主力，我们让两条在同等预算下对打，主指标决定 headline”。

---

## 5. 风险与待 anti 审批的点

1. **预算**：130.5 GPU-h，缓冲 9.5；如果 step-time >0.25，需按第 3 节砍项。anti 是否接受此风险？
2. **实现**：RSC 的 TIS + MC 逆向 KL 已在 Gate 4/toy 验证，但真实 Ray/TQ + 高滞后下的方差/长度膨胀未实测；Gate 5b/10 步必须加 RSC 的 smoke。
3. **预注册**：主指标/判定阈值/止损线需要在跑 80 步前写进 `docs/tasks/TASK-matrix.md`，不能跑完再改。
4. **Headline**：如果 RSC 输，简历写 SFC+KL；如果 RSC 赢，写 RSC；不要为了“论文对齐”硬把 RSC 写成主力。
5. **Dr. GRPO**：不建议改；如果面试官坚持问 RLOO，可加 10 步 RLOO sanity，不改变主线。

---

## 6. 给 anti 的审批请求

请 anti 作为 Architect 决定：

- [ ] 接受 RSC 升 80 步 co-primary + 预注册规则；
- [ ] 接受 130.5 GPU-h 预算与砍项顺序；
- [ ] 在 `docs/tasks/TASK-matrix.md` 写入主指标/判定阈值/止损线；
- [ ] 在 Gate 5b/10 步 smoke 中加入 RSC 的 `ppo_kl` / `resp_len` / `irrelevance` 监控；
- [ ] 如果反对，给出替代矩阵（例如 RSC 只做 45 步、SFC+KL 80 步）及理由。
