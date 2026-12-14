# REVIEW — 严格审计：实验、数据、日志与方向（2026-12-14 19:15）

> Owner: anti（主控 / GPU owner / 裁判）
> Status: **binding_audit（立即生效）**
> Scope: Phase 0 全部本地证据 + 两路 Colab 实验的文档/日志口径 + 仓库可复核性
> Relation: **不撤销** `REVIEW-flagship-direction-2026-12-14.md` 的 C1–C6；本文件修正其执行优先级、验收标准，并补上此前漏掉的 P0 证据问题
> Algorithm contract: **不变**（`RSC+TIS` / `GVPO-TACA` / 三子类边界奖励仍未改动）

---

## 0. 一句话裁决

**当前 Phase 0 证据包不能支撑任何算法结论，也不能作为 AutoDL 80 步的放行依据。**

四个 P0 问题同时成立：

1. **证据链断裂**：仓库无 commit、无 `src/configs/patches`、无原始 `metrics.jsonl`/checkpoint、无冻结 CSV；真正的 harness 只存在于 Drive。
2. **主指标是同义反复**：`k3_adj=0` 是 WTC 的代数恒等式再加 `max(0, ·)` 截断，不是“RSC 在异步下稳定”的实证。
3. **统计功效不足**：`8 prompts × 1 seed × 20 steps` 的单步方差远大于任何臂间差异，训练曲线不能排序 arms。
4. **parity 不成立且合同自相矛盾**：pool=35、start point（Base W0 vs Arm 0）、lr、`l_norm`、boundary 比例全部不一致；“320 池”与“160×K=4”两份文档对不上。

**方向纠正：停止继续堆 Colab 15–25 步 arm probe。** 当前边际信息量接近零，而真正卡住结果的是“证据冻结 + Base 评测 + movement gate + 真 `verl v1` 1-step”。顺序改为：**证据冻结 → Base/Arm 0 评测 → movement gate（带阳性对照）→ 真 1-step → `Gate 5b-AutoDL` → 80 步 A/B**。

**AutoDL 80 步：仍为 No-Go（0/4 GO 门）。**

---

## 1. 审查方法与边界

### 1.1 本轮实际做了什么

- 只读本地：`HANDOFF.md`、`OWNERS.md`、`AGENTS.md`、`docs/tasks/{TASK-matrix,TASK-gate5b}.md`、`docs/reviews/*`、`docs/audit/*`、`docs/impl_notes/*`。
- 只读文件系统：`git status/log`、`src/`、`configs/`、`patches/`、`tests/`、`data/frozen/`、`scripts/`。
- 连接尝试：`colab-mcp-3`、`colab-mcp-2` 各一次，均返回 `false`。
- **未执行**任何 Colab cell、未启动/停止/重启任何训练、未写生产代码、未租 AutoDL。

### 1.2 审查边界

- 本文件不替代 `REVIEW-gate5b.md`；Gate 5b 的正式放行仍需 fresh 只读 reviewer 或用户签字。
- 本文件不判断“RSC+TIS 是否优于 DAPO+TIS”；当前没有任何数据能回答这个问题。
- 本文件只回答：**现有证据是否可信、实验是否在设计上能回答问题、下一步该做什么。**

---

## 2. 现场事实核对

| 项 | 实测结果 | 判定 |
|---|---|---|
| Git | `git log` 无任何 commit；`git status` 全部 `??` | **P0：无版本基线** |
| `src/` | 不存在 | **P0：算法实现不在仓库** |
| `configs/` | 不存在 | **P0：无锁定配置** |
| `patches/` | 不存在 | **P0：无 `verl` 最小补丁** |
| `tests/ds_audit/` | 仅 `README.md` | **P0：无回归测试** |
| `data/frozen/` | 仅 `EXPECTED_SHA256.txt` + `README.md`，两个 CSV 缺失 | **P0：Gate 7 无法本地复核** |
| 原始 `metrics.jsonl` | 仓库内 0 个 | **P0：所有表格无法复算** |
| checkpoint / `meta.json` / `adapter_config.json` | 仓库内 0 个 | **P0：无法核对 `lora_alpha`、pool SHA、步数** |
| `scripts/` | 仅 `clean_awm_stage12.py`、`toy_verify_core.py` | 无 `orchestrator_l4.py` / `rollout_wave_worker.py` / `train_wave_worker.py` / `rsc_tis_loss.py` / `awm_env_server.py` |
| 旧仓库 `D:\00_project\AsyncMCP-RL` | 存在；`scripts/` 只有 3 个文件，同样没有 harness | harness 只在 Drive `colab_validation/shared_harness*/` |
| `colab-mcp-3` | 连接返回 `false` | 本窗口无法确认旗舰是否仍活 |
| `colab-mcp-2` | 连接返回 `false` | 本窗口无法确认 Arm 1 是否仍活 |

**结论**：当前“实验”的可复核性为零。任何 reviewer 只能读文档里的二手数字，无法从仓库重算；任何 Colab 回收都可能让活数据永久丢失。

---

## 3. 发现清单

### F1（P0）证据链断裂：代码、原始日志、数据、commit 全部不在仓库

**证据**：见 §2。旧仓库的 `docs/audit/*` 证据（Gate 4/5a/6/7）确实存在，且与 v2 副本大小一致；但这些证据只覆盖旧的独立脚本，**不覆盖当前自定义 `orchestrator_l4.py` + `rollout_wave_worker.py` + `train_wave_worker.py` + `rsc_tis_loss.py`**。

**影响**：

- `AGENTS.md` §2 的“`TASK + CHANGESET + 关键 hunk`”审查流程完全不可用；
- 无法确认 RSC/TACA/奖励函数与合同一致；
- 无法确认 `lora_alpha=32`、pool SHA、`kl_0`、步数、`b_aligned` 等关键字段；
- 任何“复现”都要从 Drive 拉一份未版本化的代码，等于没有复现。

**必须动作**（0 GPU-h，最高优先级）：

1. 拉取 Drive `colab_validation/shared_harness*/`、全部 `metrics.jsonl`、`meta.json`、`t0_audit_*.json`、`step_*_lora/adapter_config.json`、`screened_k4_pool_v2.json`、`opt_state*`。
2. 生成 `docs/audit/COLAB_EVIDENCE_MANIFEST_2026-12-14.md` + `MANIFEST.sha256`（逐文件 SHA256 + 字节数 + 拉取时间）。
3. 原始证据落 `docs/audit/evidence/2026-12-14/`（anti lane）；**代码落 `scripts/colab_harness/`（DS lane）**。
4. 首个 `wip/colab-harness` commit；在 commit message 里写清“未验证、仅冻结”。
5. 在完成 1–4 之前，**不允许开新的长跑**。

---

### F2（P0）`k3_adj=0` 是代数恒等式 + 截断，不是 RSC 稳定性证据

**证据**：

- 你们自己的 `docs/audit/EXP-2026-12-14-async-drift-sweep.md` 已证明：WTC 的常数优势期望梯度在任意 `KL(p‖q)`、任意 cap 下都 `≤1e-16`。也就是说，**只要实现是 WTC，`k3_adj=0` 是必然结果，不是训练观察**。
- 训练日志里的 `k3_adj = max(0, k3_kl_raw - kl_0)` 又加了一层下截断；`k3_kl_raw=0.00116 < kl_0=0.00135` 时，它只能输出 0。
- `tis_clip=0` 同理：当 `p≈q` 时，TIS 权重恒为 1，截断率必然为 0。

**影响**：

- “`RSC+TIS` 在 `lag=3..5` 下极其稳定”这句话，**在观测层面没有信息量**；
- Gate 1 已经验过这个恒等式；再用训练日志重复一遍，不构成新证据；
- 真正能区分算法的量是 **TIS cap 带来的偏差/方差**、**支撑外护栏**、**最终 eval**，这些都需要策略真的移动。

**必须动作**：

1. 把 `k3_adj=0` 从“结果”降级为“实现自检”；文档中删除“RSC 稳定”的表述。
2. 预注册：异步层的主张是“**同 lag 下方差更低、终评更高**”，不是“漂移为 0”。
3. 每步同时记录 **带符号** 的 `k3_kl_raw - kl_0`、`ratio_p95`、`tis_clip`、`D_KL(p^S||q)`、`p(S)`、`-log p(S)`、`entropy`、`grad_norm`，以及**权重移动比例**。

---

### F3（P0）统计功效不足：8 prompts × 1 seed × 20 steps 不能排序 arms

**证据（用你们自己的表复算）**：

- Arm 2b v1 `normal_pass` 九步：`0.12, 0, 0.31, 0.46, 0.31, 0.50, 0.56, 0.07, 0.11`，均值 `0.271`，单步标准差 `≈0.20`。
- 20 步均值的标准误 `≈0.20/√20 ≈ 0.045`；**3.0 pp 的臂间差异只有 0.67 SE**，不可检测。
- `r_task` 九步从 `-0.750` 摆到 `+0.055`，单步标准差 `≈0.30`；20 步 SE `≈0.067`。
- `kept_grp` 每步只有 1–3 个 prompt；梯度由 prompt 抽样方差主导，不是由算法差异主导。

**影响**：

- 当前 15–25 步 Colab 曲线只能用于“有没有 NaN/OOM/崩溃”，**不能用于“哪个臂更好”**；
- 继续加步数到 40 也不会解决，因为每步只有 8 个 prompt；需要增加 `prompts_per_step` 或 seeds。

**必须动作**：

1. **每次 probe 结束必须跑同一个固定 eval**（≥50 prompts，greedy 或 `T=0.6`），否则该 run 不产生可比较数字。
2. 训练曲线只报“工程健康度”，不报胜负。
3. 任何 arm ranking 只在 `AWM-Unseen Avg@4` + `BFCL v4` 上做，并带 80 环境 cluster bootstrap CI。
4. 如果一定要在训练中比较，至少 `16–32 prompts/step × 2 seeds`；否则不要比。

---

### F4（P0）parity 不成立，且“起点”合同自相矛盾

**证据**：

| 轴 | Arm 2b | Arm 1 | 合同要求 |
|---|---|---|---|
| 起点 | continuation（v2_cont） | Base W0 | `TASK-matrix` §3.2 写 **Arm 0 (SFT)**；`REVIEW-flagship` C4 写 **Base W0** |
| pool | 未记录（疑似未筛题） | **len=35**，SHA `37834fd5…` | 320-candidate `screened_k4_pool_v2.json` |
| `l_norm` | 512 | 2048（baseline）/ 512（r2?） | 512 |
| `lr` | 2.0e-5（v2_cont） | 1.0e-5（baseline）/ 8.0e-5（r2） | 1.0e-5 cosine→5e-6（合同） |
| boundary 比例 | 25%/step（实测 2/8） | 25%/step（实测 2/8） | 16% |
| lag | 0–5 | 0–5 | 8–14 |

**额外矛盾**：

- “320-candidate pool”与 `gate5b_colab.md` §4.3 的“约 160 道候选 × K=4 = 640 条轨迹”对不上；`screened_k4_pool_v2.json` 到底是 160 还是 320，文档没有唯一答案。
- Arm 1 r2 的 `pool len=35` 说明共享池同步失败或 fallback；35 题不足以支撑任何臂间比较。
- 起点是 Base W0 还是 Arm 0，直接决定所有 Colab 诊断能否迁移到 AutoDL。当前两份 binding 文档给了两个答案。

**必须动作**：

1. 出一张 **parity spec 表**，每臂一行，列：start checkpoint SHA、pool path/count/SHA、`G`、`prompts_per_step`、`steps_per_wave`、`lag_waves`、`max_turns`、`seed`、`l_norm`、`lr`、boundary 比例、Patch A 版本。
2. 在表冻结前，任何“head-to-head”表都标 **non-parity diagnostic**，不得进 headline。
3. 明确起点：建议 **最终 AutoDL 矩阵统一从 Arm 0（SFT 合并权重）起跑**；Base W0 只作为“Zero-SFT / movement probe”的对照，不混入主表。
4. 320 / 160 / 2,000 三个数字必须统一到一个可执行定义：候选数 → K=4 轨迹数 → 最终池题数 → SHA256。

---

### F5（P1）bf16 merge 冻结仍是假设；现有“权重实变”检查无效

**证据**：

- `max|W-W0|≈1.6e-5..2.4e-5`；Qwen3 典型权重 `|w|≈0.02` 时 bf16 ULP `=2^-13≈1.22e-4`，半 ULP `≈6.1e-5`。**连最大值都低于半 ULP**，冻结假设合理。
- 但 `gate5b_colab.md` §2.2 Check 4 用 `merge_and_unload()` 后 `max|delta|=3.815e-06 > 0` 作为“权重实变”的证据——3.8e-6 远低于半 ULP，这个检查**不能证明 merge 后权重真的变了**。
- `CORRECTION-2026-12-14.md` §0.5 直接写“bf16 merge ULP 冻结是真的”，但 §5 的 probe 结果仍是“待填”。**结论先于证据**。
- 没有 `frac changed`、没有 `p99`、没有阳性对照。

**影响**：

- 如果冻结假设是错的（例如只有 5% 元素变化，但 logits 已有 1e-3 级差异），后面所有“加 lr”的动作都是在追一个不存在的病。
- 如果冻结假设是对的，当前 2e-5 的 LR 无论跑多少步都不会产生可测的部署策略移动。

**必须动作（C1 修正版）**：

1. 用当前 adapter Δ，比较：
   - `bf16(bf16(W0) + bf16(Δ))`（双舍入，最差）；
   - `bf16(fp32(W0) + fp32(Δ))`（理想 merge）；
   - `fp32(W0 + Δ)`（参考）。
2. 报告 `max / p99 / mean |ΔW|`、`frac changed`、`frac |ΔW| > 0.5 ULP`、`frac lost`、`KL(logp_bf16 || logp_fp32)`。
3. **加阳性对照**：把 Δ 放大 10×、100×，确认 probe 能检测到 >1 ULP 的变化；否则负结果不可解释。
4. 明确 merge 的算术精度（bf16 累加还是 fp32 累加后 round），并在文档里写死。

---

### F6（P1）提高 lr 跨 ULP 是错误的第一杠杆，且违反已锁定合同

**证据**：

- `TASK-matrix.md` §2.3 锁定 `lr=1.0e-5`（5 步 warmup + cosine 到 `5.0e-6`）。
- `REVIEW-flagship` C2 提出 `8e-5` → `1.6e-4`，但**没有 TASK addendum**，也没有同步到 `TASK-matrix`。
- AdamW 的逐元素步长上界约等于 `lr`；`2e-5 × 9 步` 的随机游走约 `6e-5`，实测 `2.4e-5`，说明更新确实存在但被抵消/舍入。把 lr 提到 `1.6e-4` 是 16× 合同值，配合每步 1–2 个 kept group，极易得到不可归因的崩坏。

**影响**：

- 如果先加 lr 再修 merge，你无法区分“lr 起作用”与“merge 精度起作用”；
- 如果 lr 改了但其它臂没改，parity 再次破裂；
- 合同值被临时 probe 悄悄替换，后续 AutoDL 配置会继承一个未审计的 lr。

**必须动作**：

1. 先做 F5 的 probe；**先修精度路径，再谈 lr**。
2. 精度路径的候选（按优先级）：
   - **vLLM 原生 LoRA（`merge=false`）**：直接验证 adapter 是否真的生效（对比加载/不加载 adapter 的 logp）；若 `verl#6380` 不复现，这是最干净的路径。
   - **fp32 master + 单独 bf16 rollout 副本**：训练更新不被 merge 舍入，rollout 仍用 bf16。
   - **fp16 rollout**（仅 L4 诊断）：ULP 减半，但违反 bf16 合同，只能做 probe，不能进主表。
   - 最后才是提高 lr / `lora_alpha`。
3. 如果最终必须改 lr：写 `TASK-matrix` v2.2 addendum，明确“lr 是自变量”，所有臂同步改，并在 parity 表里记录。

---

### F7（P1）三子类边界套件结构性失效：25% 算力、零梯度、指标无区分度

**证据（用表复算）**：

- `bnd_pass` 取值 `0.94, 0.12, 0.81, 0.56, 0.625, 0.75…`，全部是 `1/16` 的倍数 → 每步 **2 个 boundary prompt × G=8 = 16 条轨迹**，实际占比 **25%**，不是文档写的 16%。
- Arm 1 与 Arm 2b 的九步 `bnd_pass` 均值都约 `0.576`；逐点差异只有 1 条轨迹。说明 boundary 结果几乎由 **prompt 本身** 决定，对策略变化不敏感。
- `filter_groups` 只保留 `r_task` 方差 >0 的组：boundary 全合规（全 +0.5）和全违规（全 -1）都被丢弃 → **boundary 组永远不产生梯度**。
- 因此 `kept_grp` 的理论上限是 `6/8=75%`；实测 `22.2%` 是“22.2% of all groups”，换算成 Track A 是 `16/(9×6)=29.6%`，真实退化率 `70.4%`，不是文档反复引用的 `77.8%`。

**影响**：

- 20–25% 的 rollout 预算被用于一个不产生学习信号、也不区分 arms 的套件；
- “77.8% 退化率”被 boundary 的结构性 0 方差夸大，导致 K=4 筛题的设计依据被高估；
- 简历/论文里若写“三子类边界拒答提升”，当前数据不支持。

**必须动作**：

1. 统计强制分 **Track A / Track B**，各报 `all-pass / mixed / all-fail`。
2. 训练中 boundary 比例降到 **≤1 prompt/step（12.5%）**，或干脆移出训练、只做 eval。
3. 若保留训练：boundary 题也必须做 K=4 难度筛，优先 `0<pass<4`；并为 Track B 单独设计不被 `filter_groups` 丢弃的损失/基线（需 TASK addendum）。
4. 所有“77.8%”引用改为“Track A 70.4%（boundary 已剔除）”。

---

### F8（P1）T0 审计统计上不够，`B_exec` 只能标 provisional

**证据**：

- `hard_4xx`：70/192，`rho=0.2252`；Fisher-z 95% CI 约 `[0.086, 0.355]`，下界 < 0.15。
- `dup_noop`：15/192，`rho=0.1564`；95% CI 约 `[0.015, 0.292]`，下界远 < 0.15。
- 这两项是 `B_exec` 的门槛；点估计过，置信下界不过。

**影响**：

- `B_exec` 的规则（首次 404 是否纳入、dup_noop 是否算坏轮）建立在一个 15 条样本的触发数上；
- 如果真实 rho 接近下界，TACA 的 `b_exec` 塑形可能作用在噪声上。

**必须动作**：

1. 扩到 ≥640（目标 2,000）条，按环境/题 cluster bootstrap，报 rho 的 95% CI。
2. 在扩样前，`B_exec` 标 `provisional`，不写进论文/简历的确定性结论。

---

### F9（P1）Gate 5b 状态被夸大：组件 smoke ≠ 真 `verl v1 + Ray + TQ`

**证据**：

- `gate5b_colab.md` §2.2 的 4 项是：GVPO-TACA 单测、RSC 零漂移、vLLM 64 槽、1-step LoRA 反传 + merge。全部跑在自定义 `train_wave_worker.py` / `rsc_tis_loss.py` 上。
- 真 `verl v1 + Ray + TransferQueue` 2×2 1-step、`agent_loop_tq.py:231`、5xx `failure_keys` 路由、`v1/trainer_base.py` 的 `top_k=-1` 防覆写，**仍未被执行**。
- `HANDOFF.md` §2.1 却写“已验证通过（勿重跑）”，这与 `CORRECTION` C1、`REVIEW-flagship` §5 的“未证据化”直接矛盾。

**影响**：

- 新窗口会把“组件 smoke”误读成“Gate 5b 已过”，从而跳过最关键的多进程集成风险；
- 5xx 路由、TQ 丢样本、`top_k` 覆写这三类问题只在真集成里出现，组件测试测不到。

**必须动作**：

1. 文档统一改称 **“Gate 5b-Colab 组件 smoke 通过；真集成 1-step 未跑”**。
2. 跑一次真 1-step，记录命令、退出码、Ray/TQ 日志、`agent_loop_tq.py:231` trace、受控 5xx 的 `failure_keys` 路径、64 槽唯一、`sc_support_aligned=1.000`、`lora_alpha=32`。
3. 在这条证据落盘前，**Gate 5b-Colab 标未通过**。

---

### F10（P1）测量底噪大于信号：`k3_kl` 在当前 LR 下不可用作 movement 证据

**证据**：

- `kl_0` 在不同 run 分别是 `0.000822`（v1）、`0.001207`（Arm 1）、`0.00102–0.00146`（smoke），相差近 1.8×。
- `k3_kl_raw=0.00116`，比 `kl_0=0.00135` 还小；改 `lr` 到 `8e-5` 后，预期真实 KL 增量大约 `1e-4–1e-3`，仍与底噪同量级。
- `k3_adj` 用固定常数 `kl_0` 做减法，且下截断为 0；底噪本身是随 prompt/step 波动的分布，不是常数。

**影响**：

- 即使策略真的移动了，`k3_adj` 也可能因为底噪估计偏差而保持 0；
- 反过来，底噪波动也可能制造假的非零 `k3_adj`；
- 用 `k3_adj>0` 作为 C2 的放行条件，会把“底噪抖动”误判成“策略移动”。

**必须动作**：

1. movement 的主判据改为 **权重空间**（`frac changed`、`|ΔW|>0.5 ULP`），`k3_kl` 只作辅助。
2. 至少在 step 0、mid、end 用**同一组固定 prompt、同一权重**重测 vLLM vs trainer 的噪声底，估计 per-step 底噪分布，而不是一个标量。
3. 报告带符号的 `k3_kl_raw - kl_0`，不要只报 `max(0, ·)`。

---

### F11（P0 运营）两路 Colab 在本窗口均不可达；不能用“仍在跑”背书

**证据**：`colab-mcp-3` 与 `colab-mcp-2` 的连接均返回 `false`（2026-12-14 19:15）。

**影响**：

- 无法确认 kernel 是否还活、`metrics.jsonl` 是否已写到最新 wave；
- 如果 Colab 已被回收，内存里的 run 已结束，Drive 可能落后一个 wave；
- 任何“当前 Steps 13–21 仍在跑”“Arm 1 r2 正在跑”的表述都只是**过期快照**。

**必须动作**：

1. 把两路 run 视为 **terminated / unverified**，只以 Drive 落盘文件为准。
2. 从 Drive 拉证据 + SHA；在 manifest 里写清“最后写入时间”。
3. 未来每个 wave 必须同时写 Drive 和本地 manifest；不允许“只在内存里跑”。

---

### F12（P2）文档不一致，必须收口

**已确认的矛盾**：

| # | 矛盾 | 位置 |
|---|---|---|
| 1 | 320-candidate pool vs 160 候选 × K=4 | `REVIEW-flagship` / `gate5b_colab.md` §4.3 |
| 2 | 起点 Base W0 vs Arm 0 | `REVIEW-flagship` C4 / `TASK-matrix` §3.2 |
| 3 | lr=1e-5（合同） vs 8e-5 / 1.6e-4（probe） | `TASK-matrix` §2.3 / `REVIEW-flagship` C2 |
| 4 | “bf16 冻结是真的” vs “待 probe” | `CORRECTION` §0.5 / §5 |
| 5 | “Gate 5b 已验证通过” vs “真集成未跑” | `HANDOFF` §2.1 / `CORRECTION` C1 |
| 6 | “77.8% 退化” vs Track A 70.4% | `gate5b_colab.md` §4.3 / 本文件 F7 |
| 7 | boundary 16% vs 实测 25% | `TASK-matrix` / `gate5b_colab` 表 |

**必须动作**：建立一张单一状态表（见 §5.2），所有文档只引用它；旧表述加 `[DEPRECATED 2026-12-14 19:15]`，不再重复。

---

## 4. 数值复核：哪些对、哪些不对

### 4.1 复核通过（说明表格不是凭空编的）

- **T0 rho**：用 70/192、90% 失败率、总失败率 77.6% 复算，`rho=0.225`；用 15/192、100% 失败率复算，`rho=0.156`。与文档一致。
- **boundary 分母**：`0.94=15/16`、`0.81≈13/16`、`0.56=9/16`，确认每步 2 个 boundary prompt、16 条轨迹。
- **SHA256**：`awm_unseen_250.csv=546c4634…`、`awm_train_candidates.csv=f590c265…` 在 `EXPECTED_SHA256.txt`、`gate7_awm_unseen_audit.json`、`COLAB_DS_ARM1_REPORT.md`、`HANDOFF.md` 四处一致。
- **64 槽 smoke**：`support_complete=1.000000`、`rank64_neginf=1.000000`、`dup_slots=0` 三项口径自洽。

### 4.2 复核不通过 / 不能采信

- **`max|delta|=3.815e-06 > 0` 作为 merge 实变证据**：< 半 ULP，不能证明部署权重变了。
- **`k3_adj=0` 作为 RSC 稳定证据**：代数恒等式 + 截断，见 F2。
- **`77.8%` 作为 Track A 退化率**：未剔除 boundary 的结构性 0 方差，真实 `70.4%`。
- **`bnd_pass` 作为算法差异**：两臂均值相同、逐点差 1 条轨迹、二项 SE 0.125，不可区分。
- **`max|W-W0|` 作为唯一 movement 指标**：只报最大值会高估；必须报 `p99`、`mean`、`frac changed`。

### 4.3 ULP 对照（用于 F5）

| `|w|` 区间 | bf16 ULP | 半 ULP | 2.4e-5 的 Δ 能否改变 |
|---|---|---|---|
| `[0.0156, 0.0313)`（Qwen3 主体） | `1.22e-4` | `6.10e-5` | 否 |
| `[0.0078, 0.0156)` | `6.10e-5` | `3.05e-5` | 否 |
| `[0.0039, 0.0078)` | `3.05e-5` | `1.53e-5` | 可能 1–2 ULP |
| `[0.0020, 0.0039)` | `1.53e-5` | `7.63e-6` | 可能 2–3 ULP |

**结论**：只有小权重尾部会变；主体可能完全冻结。但“可能”不是证据——必须测 `frac changed`。

---

## 5. 方向纠正（Binding）

### 5.1 立即停止（Kill List）

1. **停止** `v2_tuned` / 15–18 步长跑。
2. **停止** 在修 precision 之前提高 lr 到 `8e-5` / `1.6e-4`。
3. **停止** 继续开 4 路 Colab arm probe；当前 8 prompts/step 的曲线不能排序 arms。
4. **停止** 任何 pool=35 的 head-to-head 表。
5. **停止** 在文档里写“Gate 5b 已过”“RSC 稳定”“bf16 冻结已证实”。
6. **停止** 把 `1/15` BFCL smoke、9 步曲线、14/18 tuned run 写进简历/论文 headline。

### 5.2 纠正后的执行顺序

| 阶段 | 任务 | 预算 | 产出/验收 |
|---|---|---|---|
| **P0-R1** | 证据冻结：Drive 全量拉取 + SHA manifest + 首个 commit | 0 GPU-h | `COLAB_EVIDENCE_MANIFEST` + `MANIFEST.sha256` |
| **P0-R2** | 仓库骨架：`src/configs/patches/tests` + harness 落 `scripts/colab_harness/` | 0 GPU-h | 可 `git clone` 后复算的最小工程 |
| **P0-R3** | Base/Arm 0 eval harness：AWM 250×Avg@4 + BFCL Path B（≥32K）小样本 dry-run | 0–1 GPU-h | 5 题 smoke 通，命令/日志/分数落盘 |
| **P0-R4** | movement probe（F5 修正版，含 10×/100× 阳性对照） | ~10 min | `bf16_merge_ulp_*.json` + 判定 |
| **P0-R5** | 真 `verl v1 + Ray + TQ` 2×2 1-step | ~20 min | 退出码 0 + `failure_keys` + `top_k` 断言 |
| **P0-S1** | 修 precision 后 **5 步 movement gate** | ~30 min | `frac changed ≥5%` 或 `|ΔW|≥1e-4`；否则停 |
| **P0-S2** | Base-W0 全量 eval（250×4） | ~1–2 h L4 | Base `Avg@4` + BFCL 基线 |
| **P0-S3** | （可选）Arm 0 SFT 1.5 Ep | ~2–3 h L4 | 合并权重 + SHA + eval |
| **P1** | `Gate 5b-AutoDL` + 10 步真实步时 | ≤1 GPU-h | 4 卡 FSDP/NCCL/KV blocks/步时 |
| **P2** | **Arm 2b 80 步 + Arm 1 80 步 + 终评** | ~45–55 GPU-h | AWM Avg@4 + BFCL + bootstrap |
| **P3** | Arm 2a / Zero-SFT / Flat（按余量） | ≤42.5 GPU-h | 可选消融 |

**关键顺序变化**：

- **Base eval 提前到 P0**，不再等所有 arm 跑完。没有 Base 分母，任何 arm 数字都无法解释。
- **movement gate 缩到 5 步**，不再是 15–18 步。5 步内 `frac changed` 不达标就换 precision 路径，不烧长跑。
- **Colab 只做工程去风险**；arm 胜负留到 AutoDL 80 步 + 终评。
- **Gate 5b-Colab Arm 诊断重新定义**（需用户批准）：不再要求“15–25 步 arm ranking”；改为 ① 真 1-step 集成通过；② movement gate 通过；③ 每步遥测完整；④ 固定 eval harness 可跑通。

### 5.3 两路现有 run 的处置

- **`arm2b_rsc_gvpo_v2_cont`**：视为 **frozen-policy diagnostic**，不再续跑、不再改配置；只作为“部署策略未移动”的案例证据（若 F5 证实）。
- **`ds_arm1_dapo_tuned_r2_l4`**：视为 **pool=35 的 non-parity LR-active probe**；保留日志，不进任何对比表。
- 两者都只在 Drive 上审计，不重启。

### 5.4 precision 路径决策树

```
C1 probe
├─ 阳性对照失败（10× Δ 仍无变化） → probe 实现有 bug，先修 probe
├─ bf16 merge frac_changed < 5% 且 fp32 merge 明显更高
│    → 修 merge 精度（fp32 accumulate / 分离 rollout 副本）
├─ 两者都低，但 vLLM 原生 LoRA（merge=false）能检测到 adapter
│    → 改用 unmerged LoRA 做 rollout（验证 #6380 是否复现）
├─ 两者都低且 unmerged 也不生效
│    → 查 optimizer state / requires_grad / grad clip / loss scale，不要加 lr
└─ 两者都高（frac_changed ≥5%）
     → 才允许进 5-step movement gate；lr 保持合同值
```

### 5.5 需要用户批准的三项合同变更

1. **重定义 `Gate 5b-Colab` Arm 诊断验收**：删除“15–25 步 arm ranking”，改为“真 1-step + movement gate + 遥测 + eval harness”。理由：8 prompts/step 的 20 步曲线没有统计功效（F3）。
2. **确定主矩阵起点**：建议统一 **Arm 0（SFT）**；Base W0 只做 Zero-SFT 对照。理由：`TASK-matrix` 与 `REVIEW-flagship` 当前冲突（F4）。
3. **lr 合同变更的触发条件**：只有在 F5 证明 precision 路径无法修复、且 5-step gate 仍不移动时，才允许把 lr 作为**显式自变量**写入 TASK addendum，并同步所有臂。理由：防止 lr 被临时 probe 悄悄改掉（F6）。

---

## 6. GO / No-Go 更新

| 门禁 | 旧口径 | 本文件裁决 | 说明 |
|---|---|---|---|
| Gate 5b-Colab 组件 smoke | 通过 | **部分通过** | 4 项组件 + 2-step 自定义 MCP；真 `verl v1+Ray+TQ` 未跑 |
| Gate 5b-Colab 真集成 1-step | 未跑 | **未通过** | 必须先补 |
| Gate 5b-Colab Arm 诊断 | 未通过 | **重新定义（待批）** | 15–25 步 ranking 不可行；改为 movement + 遥测 + eval |
| Gate 5b-AutoDL | 未开始 | **No-Go** | 0 GPU-h |
| Gate 7 本地数据核验 | 未完成 | **No-Go** | 两个 CSV 不在仓库；SHA 只在文档 |
| 10 步真实步时 | 未开始 | **No-Go** | 无 AutoDL |
| 终测协议 | 未开始 | **No-Go** | Base eval 都没有 |
| 仓库可复核性 | 无 | **No-Go（P0）** | 无 commit、无代码、无原始日志 |
| AutoDL 80 步 | No-Go | **No-Go（0/4）** | 四项 GO 门 0 满足 |

---

## 7. 本文件对 19:05 review 的关系

- **保留**：C1 movement probe、C2 3-step LR gate 的“先小后大”思想、C3 lag 8–14、C4 parity、C5 证据冻结、C6 不重启。
- **修正**：
  - C1 必须加 **10×/100× 阳性对照**，否则负结果不可解释；
  - C2 的“直接上 8e-5”改为 **先修 precision 路径**，再决定 lr；
  - C4 的“Base W0”与 `TASK-matrix` 的“Arm 0”冲突，需用户裁定；
  - 新增 P0：仓库证据链、统计功效、boundary 结构性失效、Gate 5b 状态夸大、`k3_adj` 同义反复。
- **优先级**：本文件的 P0-R1/R2（证据冻结 + commit）**高于**任何 GPU 动作。

---

## 8. 附：证据拉取清单（P0-R1）

```
# Drive: /content/drive/MyDrive/AsyncMCP-RL/colab_validation/
shared_harness/                     # 8 个已验证 .py
shared_harness_v2/                  # Patch A + 筛题脚本
arm2b_rsc_gvpo_l4_long/             # v1: metrics.jsonl(9), meta.json, step_005_lora/, t0_audit_wave0.json
arm2b_rsc_gvpo_v2_cont/             # v2_cont: metrics.jsonl(21), meta.json, latest_lora/, optimizer.pt, adapter_config.json
ds_arm1_dapo_tis_l4/                # Arm 1 baseline: metrics.jsonl, meta.json, step_005_lora/, t0_archive/
ds_arm1_dapo_tuned_r2_l4/           # Arm 1 r2: 全量
ds_arm1_dapo_tuned_l4/              # Arm 1 tuned: 全量
screened_k4_pool_v2.json            # path/count/SHA256
smoke_2step_arm2b/                  # 2-step MCP smoke
gate5b_colab/gate5b_colab_report.json
```

**每个文件记录**：`relpath, bytes, sha256, mtime, source_url`。落 `docs/audit/COLAB_EVIDENCE_MANIFEST_2026-12-14.md`，并生成 `MANIFEST.sha256`。

---

## 9. 签字

- 本文件由 anti 撰写，**不构成对 DS 代码的批准**；DS 代码仍需 `TASK + CHANGESET + hunk` 流程。
- 本文件是**方向与证据裁决**，优先级高于 `HANDOFF.md` §0 的执行顺序；与 `REVIEW-flagship-direction-2026-12-14.md` 冲突处，以本文件的 P0-R1/R2 优先。
- 三项合同变更（§5.5）需用户明确批准后，才能写入 `TASK-matrix` v2.2。

**总裁决：Reject（当前证据包）；Approve only engineering diagnostics；AutoDL 80 步 No-Go。**

---

## 10. 19:45 补记（并发工件，防止本文件自身过期）

本文件 19:18 写就后，operator 在 19:13–19:32 又落盘了以下工件；§2 的“`configs/` 不存在 / 原始证据 0”需按此更新：

| 工件 | 实测状态 | 对本文件的影响 |
|---|---|---|
| `scripts/bf16_merge_ulp_probe.py` | 已存在（19:13） | F5 的“probe 未跑”改为“**合成** probe 已跑；模型级 C1 未跑” |
| `tests/ds_audit/test_bf16_merge_ulp.py` | 已存在；`pytest -q` 实测 **7 passed in 9.88s** | 不是 6/6；`TASK-doc-sync` 的 6/6 是错的 |
| `docs/audit/bf16_merge_ulp_2026-12-14.json` | 已存在（40 行聚合） | 2.4e-5 下 `changed_frac` 为 **0.99%–9.79%**（σ=0.1→0.01）；不是模型级证据 |
| `scripts/merge_movement_probe.py` | 已存在（19:25）；含 `--delta-scale` 阳性对照 | 模型级 C1 仍未执行（无 `c1_movement_probe_*.json`） |
| `configs/c1_prompts.jsonl` | 已存在（8 条合成 prompt） | §2 “`configs/` 不存在”作废 |

**不变**：P0-1（无 commit / 无 `src/`+`patches/` / 无模型级 raw metrics）、P0-2（`k3_adj` 同义反复）、P0-3（统计功效）、P0-4（parity）仍成立。合成 probe 只能说明“bf16 在 2.4e-5 下会丢掉 90–99% 的更新”，**不能**说明 Qwen3 实际层的分布，也不能替代 C1。

新增矛盾与裁决见 `docs/reviews/REVIEW-contradiction-matrix-2026-12-14.md`。
