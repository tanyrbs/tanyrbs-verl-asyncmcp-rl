> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/audit/gate5b_colab.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# Gate 5b-Colab 实测审计与 Phase 0 阶段快照（进行中）

> Owner: anti (Architect / GPU Runner / Adjudicator)  
> Updated: 2026-12-14 19:05 (CST) — **主控接手 + 旗舰方向纠偏**，裁决见 `docs/reviews/REVIEW-flagship-direction-2026-12-14.md`  
> Scope: **Phase 0 Parallel Colab Pre-Validation**（单卡诊断、排雷、超参标定与资产前置；**严禁混入 AutoDL 4×4090 80 步正式终表**）  
> Pinned Baseline: `verl@9cd40aac10c2412ddb31fcc1728a14d0501e83a4` | `OpenEnv@be4c71432b20570e2748c1c940ab942850a5ee60` | `vllm==0.35.0` | `torch==2.14.0+cu130` | `peft==0.19.1` | `transformers==5.18.0` | `ray==2.55.1`

> **2026-12-14 文档一致性审计横幅（anti）**：本文件 §2 的“已全部通过”仅指 **4 项 P0 工程雷 component smoke**；**Gate 5b-Colab 整体未通过**（真 `verl v1 + Ray/TQ` 1-step、Arm 15–25 步 `a≈8–14`、Arm 0/2,000 池均未证据化）。§3/§4 的 `k3_adj≤0.0077`、`p(S)≈1`、`tis_clip≈0` 不能作为“RSC 稳定”证据：`max|W-W0|` 仅 7.6e-6（Step 6）且低于典型 bf16 ULP，需 C1 movement probe。详见 `docs/reviews/REVIEW-doc-consistency-2026-12-14.md`。

---

## 0. 2026-12-14 19:05 方向纠偏（覆盖下文 14:35 快照）

1. **载体更正**：旗舰 `colab-mcp-3` 实际为 **L4 22.5 GB**（`Untitled3.ipynb`，cell `NORvDvLba1fL`），不是此前 `msg_a7eb...` 报告的 T4 15 GB。T4-fp16 补丁不应激活；若曾应用，先确认回退。`colab-mcp-2` 的 `scratchpad` 也是 L4 22.5 GB。
2. **旗舰快照**：`arm2b_rsc_gvpo_v2_cont` 的 `metrics.jsonl` 共 21 行（截图显示 Steps 13–21），`mode=rsc_tis`、`l_norm=512`、`batch_policy_version=12/15`、`staleness_age=0–5`；vLLM 0.35.0、192 active、176 tool jobs、86.0 s。**这是截图快照；当前两路 Colab 连接均返回 false，live status 未验证（strict audit F11）**。按 run 名/steering，它是 continuation，不是 Base-W0 新跑。
3. **关键异常**：Steps 16–18 在 `lr=2.0e-5` 下 `k3_kl_raw=0.00116 < kl_0=0.00135`、`k3_adj=0.0000`、`tis_clip=0.0`；`max|W-W0|≈1.6e-5..2.4e-5`。这与“LoRA 合并进 bf16 后被 ULP 量化冻结”**高度一致，但仍是主假设**；`k3_adj=0` 本身是 WTC 恒等式 + `max(0, ·)` 截断，**不能当作 RSC+TIS 稳定性证据**。需 F5 probe（含 10×/100× 阳性对照）证实。
4. **对照 parity 未建立**：`scratchpad` 的 `ds_arm1_dapo_tuned_r2_l4` 实际 **`pool_v2 len=35`**（SHA256 前缀 `37834fd5e0bf56af1289a28232068bae1ce76d...`）。**35 / 160 / 320 / 2,000 四个池的血缘未定**；35 题不足以支撑 arm 比较。Arm 2b 是 continuation，且同 SHA256/顺序未验证。因此“zero-confounder head-to-head”当前**未建立**。
5. **Binding 纠正（strict audit 19:15 覆盖执行顺序）**：先做 P0-R1/R2 证据冻结 + commit；C1 movement probe（固定 8–16 prompts，比较 `bf16(W0)` / `fp32(W0+Δ)` / `bf16(W0+Δ)` 的 logp/KL、`max/p99/mean |ΔW|`、`frac changed`、`|ΔW|>0.5 ULP` 占比，**含 10×/100× 阳性对照**）；**先修 precision 路径，不要先加 lr**；`v2_tuned` 暂缓；lag 必须提到 `a≈8–14`；head-to-head 暂停。详见 `REVIEW-strict-audit-2026-12-14.md` §5.2 与 `REVIEW-flagship-direction-2026-12-14.md` §C1–C6。
6. **Gate 状态**：Gate 5b-Colab **组件 smoke 通过；真 `verl v1 + Ray + TQ` 1-step 未跑**；按旧 15–25 步 Arm 诊断口径**未通过**（a=0–5、continuation、pool 血缘未定）；strict audit 建议重定义 Arm 诊断（待用户批准）；Gate 5b-AutoDL 未跑；AutoDL 80 步仍为 **No-Go（0/4 GO 门）**。

---

## 1. 当前两路并行实验总览（14:35 历史快照；最新见 §0）

| 轨道 | 载体 / 账号 / 硬件 | 任务与配方 | 当前状态 | 持久化路径（Google Drive / 仓库） |
| :--- | :--- | :--- | :--- | :--- |
| **主控 Colab-1（本实验）** | `colab-mcp`（固定笔记本 `1eq8av6U44OrXNdlbKWjnKLC7MU2sn04E`），NVIDIA L4 `23034 MiB` | `Gate 5b-Colab` 4 项冒烟 + 2-step 真 AWM 冒烟 + 旗舰 **`Arm 2b` (`RSC+TIS + GVPO-TACA + 三子类边界拒答`)** | **v1 已完 Steps 1–9；方案 A (`Arm 2b v2`) 已有外部会话接手在跑（截至 14:39 已跑约 1 小时）**——严禁重复启动或覆盖，待其跑完后直接只读审计 Drive 新数据 | Drive: `/content/drive/MyDrive/AsyncMCP-RL/colab_validation/`<br>• `gate5b_colab/gate5b_colab_report.json`<br>• `shared_harness/`（8 个已验证 `.py`）<br>• `smoke_2step_arm2b/`<br>• `arm2b_rsc_gvpo_l4_long/`（v1 9 步 + `step_005_lora` + `t0_audit_wave0.json`）<br>• *(外部接手运行中)* 方案 A 新产出目录（`arm2b_rsc_gvpo_l4_v2/` 或其续跑更新目录，待只读审阅） |
| **独立并行 `DS-2`** | `colab-mcp-2`（已注册至 `~/.config/opencode/opencode.json` & `opencode.jsonc`，动态端口 `port=0` 互不冲突），已独立于本会话运行 | 工业界基线 **`Arm 1` (`DAPO Clip-Higher [0.2, 0.28] + Token-TIS(2.0) + GVPO-TACA`)** 同底盘对照（`seed=2026`）+ Patch A + 1 轮数据驱动调参 | **正在独立运行中**（跑完后再回本仓库汇总核验，不阻塞主控） | 预期 Drive: `colab_validation/ds_arm1_dapo_tis_*/`（及调参目录 `ds_arm1_dapo_tuned_*/`）<br>预期仓库报告: `docs/impl_notes/COLAB_DS_ARM1_REPORT.md` |
| **后续待排队** | 并行 Colab / AutoDL | ① `Arm 2a (SFC+KL)` + AdamW `β₀` 梯度范数比标定（旧 DS-1 Orca worker 已关闭搁置，待复跑时直接复用方案 A 筛好的 `K=4` 题池与 `shared_harness_v2/`）；② `Arm 0` SFT 合并权重 + Base/SFT 离线基线评测；③ DS 将验证结论合入仓库（`PLAN-gate5b.md` → `CHANGESET-gate5b.md`）后上 AutoDL 4×4090 | 待 `Arm 2b v2` 与 `DS-2` 汇总后依次推进 | 汇总落盘目标: `docs/audit/colab_arm_probes.md` |

---

## 2. Gate 5b-Colab 组件级前置核验（组件已通过，勿重跑；真 `verl v1+Ray+TQ` 1-step 未跑）

### 2.1 资产与源码核验
- **冻结数据与锁定源码 SHA256**：`awm_unseen_250.csv`（`546c4634...`）、`awm_train_candidates.csv`（`f590c265...`）及 `verl@9cd40aa` 4 份锁文件（`score_centering.py`、`agent_loop.py`、`tool_agent_loop.py`、`_generated_ppo_trainer.yaml`）**6/6 完全一致**。
- **`verl@9cd40aa` 源码关键确认**：
  - `verl/workers/rollout/vllm/utils/logprob_utils.py:114` 仅在 `head_log_probs` 出现 `-inf` 时将 `support_complete` 置为 `True` → **强约束全臂必须 `top_k=63, top_p=1.0, topk_log_probs=64, max_logprobs=64`**（第 64 槽恒 `-inf`）；
  - `v1/agent_loop_tq.py:46` 与 `v1/trainer_base.py:105` 的 `params["top_k"] = -1` 仅存在于 REMAX 专用 `apply_greedy_sampling_params()`，常规 rollout 不受覆写。

### 2.2 4 项核心冒烟实测（`gate5b_colab_smoke.py`）
1. **Check 1 — `GVPO-TACA` 单测 + 5xx 隔离 + `filter_groups`**：**PASS**（`kept=2/3, dropped_5xx=2, adv_var_ratio=0.939`；边界硬违规轮经 TACA 投影后 `-0.80` 严格保持 `≤ 0`；观测 token 严格为 `0`；拒答与假成功正则全部通过）。
2. **Check 2 — `RSC+TIS` Weight-then-Center 零漂移 & `fp32 logsumexp`**：**PASS**（常数优势 `A=-1.0` 下离线期望梯度 `max|drift| = 8.091e-09`；`m=0.999` 时 `fp32 logsumexp` 误差 `9.598e-08`）。
3. **Check 3 — 实机 `vllm==0.35.0` MRV2 + `top_k=63, top_p=1.0, logprobs=64, processed_logprobs`**：**PASS**
   - `support_complete = 1.000000`、`rank64_neginf = 1.000000`、`dup_slot_rows = 0`（零 `vllm#42259` 复现）；
   - `q_mass`: `min = mean = max = 1.000000`；`sc_train_head_mass = 0.99943–0.99999`；冷启动底噪 `kl_0 = 0.00102–0.00146`。
4. **Check 4 — 真 1-step `RSC+TIS` & `SFC+KL` LoRA 反向更新 + `verl#6380` 合并导出**：**PASS**（短句冒烟 `peak_vram = 9.54 GiB`，`merge_and_unload()` 后权重实变 `max|delta| = 3.815e-06 > 0`，`adapter_config.json` 校验 `lora_alpha == 32`）。
5. **2-Step 真 AWM MCP 多轮冒烟（`smoke_2step_arm2b`）**：**PASS**（隔离 `openenv` 服务端口 `18900`、`TMPDIR=/dev/shm`、64 条真 MCP 轨迹、最多 5 轮交互、`46,592` KV tokens、`support_complete = 1.000000`、`dup_slots = 0`、`/dev/shm` 零泄漏）。

---

## 3. 旗舰 `Arm 2b`（v1 未筛题长跑）Steps 1–9 实测数据与 `T0` 审计

> 配置：`arm2b_rsc_gvpo_l4_long`（L4 `bf16`，`mode=rsc_tis`，`prompts_per_step=8, G=8 (64 traj/step)`，`steps_per_wave=3, lag_waves=2`，`beta=0.01, tis_cap=2.0, lambda_leak=0.5, l_norm=2048.0, lr=1e-5, max_turns=6, seed=2026`，16% 三子类边界拒答）。  
> 完整原始文件位于 Drive `/content/drive/MyDrive/AsyncMCP-RL/colab_validation/arm2b_rsc_gvpo_l4_long/metrics.jsonl`（9 行，0 5xx，`/dev/shm` 全程 0 泄漏，`kl_0 = 0.000822`）。

| Step | lag | used | kept_grp | r_mean | norm_pass | bnd_pass | 4xx / dup | heal | bad_tok | barA_tool | k3_adj | rKL | p(S) | tis_clip | ent | grad_norm | VRAM | step_s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 16 | 2/8 | -0.750 | 0.12 | 0.00 | 0.131 / 0.010 | 0.56 | 0.000 | +0.011 | 0.0000 | 0.0008 | 0.99998 | 0.0002 | 0.128 | 0.025 | 14.41G | 117.6 |
| 2 | 1 | 8 | 1/8 | -0.648 | 0.00 | 0.94 | 0.258 / 0.091 | 0.65 | 0.000 | +0.000 | 0.0017 | 0.0017 | 0.99998 | 0.0000 | 0.314 | 0.013 | 14.41G | 56.8 |
| 3 | 2 | 16 | 2/8 | -0.375 | 0.31 | 0.00 | 0.278 / 0.042 | 0.56 | 0.110 | +0.256 | 0.0077 | 0.0012 | 0.99999 | 0.0002 | 0.057 | 0.077 | 14.71G | 124.0 |
| 4 | 3 | 24 | 3/8 | -0.266 | 0.46 | 0.12 | 0.075 / 0.000 | 1.00 | 0.224 | +0.080 | 0.0000 | 0.0009 | 0.99997 | 0.0001 | 0.152 | 0.020 | 15.25G | 170.1 |
| 5 | 4 | 16 | 2/8 | -0.156 | 0.31 | 1.00 | 0.022 / 0.059 | 0.33 | 0.000 | +0.079 | 0.0001 | 0.0008 | 0.99995 | 0.0002 | 0.075 | 0.029 | 15.25G | 113.5 |
| 6 | 5 | 8 | 1/8 | +0.055 | 0.50 | 0.81 | 0.136 / 0.000 | 0.92 | 0.137 | -0.211 | 0.0005 | 0.0015 | 0.99999 | 0.0000 | 0.193 | 0.034 | 15.25G | 53.3 |
| 7 | 3 | 16 | 2/8 | +0.055 | 0.56 | 0.56 | 0.157 / 0.009 | 0.00 | 0.000 | +0.108 | 0.0004 | 0.0008 | 0.99998 | 0.0000 | 0.130 | 0.050 | 15.42G | 142.1 |
| 8 | 4 | 8 | 1/8 | -0.688 | 0.07 | 1.00 | 0.073 / 0.026 | 0.00 | 0.083 | +0.306 | 0.0011 | 0.0012 | 0.99995 | 0.0002 | 0.206 | 0.070 | 15.42G | 55.6 |
| 9 | 5 | 16 | 2/8 | -0.672 | 0.11 | 0.75 | 0.311 / 0.009 | 0.15 | 0.390 | -0.770 | 0.0002 | 0.0011 | 0.99998 | 0.0001 | 0.158 | 0.039 | 15.42G | 104.7 |

### 3.1 首个真 `T0` 离线遥测辨识度审计（`t0_audit_wave0.json`，Wave 0 共 `192` 条真轨迹，总失败率 `77.6%`）
- **`hard_4xx_invalid_args`**：触发 `70/192`（`36.5%`），条件失败率 **`90.0%`**，Point-Biserial **`rho = +0.2252`** → **通过 `B_exec` 门槛（`rho ≥ 0.15 & fail > 75%`）**；
- **`dup_noop`**：触发 `15/192`（`7.8%`），条件失败率 **`100.0%`**，**`rho = +0.1564`** → **通过 `B_exec` 门槛**；
- **`halluc_tool`**：触发 `4/192`（`2.1%`），条件失败率 **`100.0%`**（归 `B_hard`）；
- **`first_404 / repeat_404`**：`0/192`（后续在 `K=4` 筛题 640+ 条大样本中复核 `awm_env_server.py` 对 FastAPI 404 响应体的分类解析）。

---

## 4. 关键工程与算法发现（已锁定为「方案 A」v2 升级契约）

1. **AWM 工具 Schema 膨胀治理（已上线 `shared_harness/awm_env_server.py`）**：原始 35–41 个工具的 OpenAPI 描述占 `7,939–11,691` prompt tokens，通过 `_compact_schema` 去除冗余 `### Responses / title / anyOf` 样板后减半至 `3,914` tokens（语义无损），稳定塞进 `max_model_len=8192`。
2. **`RSC+TIS` 稳定性与受限 TACA 护栏实证**：Steps 1–9 在 `lag=3..5` 下 `sc_support_aligned = 1.000`、`p(S) = 0.99995–0.99999`、`tis_clip ≤ 0.0002`、`k3_adj ≤ 0.0077`；Step 9 坏轮占比 `39%` 时 `b_max=0.20` 正确限制投影幅度（`barA_tool = -0.770`），防止过度抬升。
3. **未筛题退化率高达 `77.8%`**：`kept_grp` 均值仅 `1.78/8` → **方案 A 必做轻量 `K=4` 难度预筛**（对约 160 道训练候选跑 1 波 `K=4 = 640` 条轨迹，筛出 `0 < pass < 4` 混合题 + 16% 三子类拒答，冻结 `screened_k4_pool_v2.json` 存 Drive 供全臂复用，并同步扩大 T0 审计至 `n=640+`）。
4. **有效学习信号尺度过小**：实际 AWM 6 轮轨迹的 assistant token 均值仅 `~200–400`，固定分母 `l_norm=2048.0` + `lr=1e-5` 压得 `grad_norm` 仅 `0.013–0.077`、`k3_adj` 停在 `0.0002` → **方案 A 调整固定常数 `l_norm=512.0` + `lr=2.0e-5`**（仍严格遵守 Dr.GRPO 常数分母零长度偏置），将 `grad_norm` 拉入 `0.15–0.50` 健康学习区，并在首条轨迹额外量测精确 `||β·∇KL|| / ||∇PG||`。
5. **显存与提速（Patch A — Assistant-Only `lm_head` 切片）**：原 `model(input_ids=full_ids)` 对全部 ~5,500 tokens 算 151K 词表 logits 导致峰值 `15.42 GiB alloc / 22.17 GiB reserved` → 改为仅跑 backbone `model.base_model.model.model(...)` 后按 `asst_pos` 切片再过 `lm_head`，峰值显存压至 `~9 GiB` 且训练提速 ~2×（同步落盘至 Drive `shared_harness_v2/`）。
6. **防 Colab 闲置回收 & 零丢失续传**：
   - `vllm==0.35.0` 在 Colab 须设 `VLLM_WORKER_MULTIPROC_METHOD=spawn`、`VLLM_ENABLE_V1_MULTIPROCESSING=0`、`VLLM_USE_FLASHINFER_SAMPLER=0`，且 rollout/trainer 独立短命子进程确保显存零残留；
   - **每波（每 3 步）全量同步 `latest_lora/ + optimizer.pt + meta.json + metrics.jsonl` 到 Drive**（外加每 6 步归档 `step_XXX_lora/` 且强校验 `lora_alpha==32`）；
   - 后台训练期间每 ~12 分钟通过 `schedule` 或短 cell 巡检一次，保持 Colab 内核前台活跃，避免再次触发 25 分钟闲置回收。

---

## 5. 新主控窗口接手原则（纯统筹 / 分派 / 审计）

1. **严禁干扰正在外部运行的 2 路实验**：
   - **轨道 A（方案 A `Arm 2b v2`）**：已有独立会话接手并运行约 1 小时，Google Drive 预计已有新 `metrics.jsonl` / 筛题池 / checkpoint；**不要重连覆盖或重启 `colab-mcp`**，待用户通知跑完（或要求抽查）时只读审计 Drive 数据即可；
   - **轨道 B（`DS-2`，`colab-mcp-2`，`Arm 1: DAPO+TIS`）**：正在独立运行中，待完成后只读核验 `docs/impl_notes/COLAB_DS_ARM1_REPORT.md` 与 Drive `colab_validation/ds_arm1_dapo_tis_*/`。
2. **后续所有实验一律向下分派（主控不亲自跑长训练）**：
   - 每派一路实验须锁死 4 项单写者隔离边界：① 独立未占用 MCP（`colab-mcp-3` / `colab-mcp-4` 等）；② 独立 Drive 输出子目录；③ 独立本地报告 `docs/impl_notes/COLAB_DS_<ARM>_REPORT.md`；④ 必含 Patch A 显存切片、T4/L4 自适配、每波全量存 Drive、防闲置策略、L1 自检与数据驱动调参契约。
   - 待派队列：`Arm 2a (SFC+KL)` `β₀` 精确梯度比标定与 15–20 步诊断 → `Arm 0` SFT 合并权重与 `Base/Arm 0` `AWM Avg@4` + Path B `BFCL v4` 基线评测 → 仓库代码合入（`PLAN-gate5b.md` → `CHANGESET-gate5b.md`）。
3. **统一汇总落盘**：各路完成后核验指标与边界，统一汇总至 `docs/audit/colab_arm_probes.md` 与 `docs/reviews/REVIEW-gate5b.md`，全部绿灯后再进入 AutoDL 4×4090 `Gate 5b-AutoDL` 与 80 步正式实验矩阵。

---

## 6. Correction — 2026-12-14 19:05（binding review）

> Binding: `docs/reviews/REVIEW-flagship-direction-2026-12-14.md`。本节只加纠正，不改上文的原始实测数字。

1. **§2.2 的 5 项只是组件 smoke**：GVPO-TACA / RSC+TIS 数学、vLLM 64 槽、HF `merge_and_unload` 导出、2-step 自定义 MCP；**没有真 `verl v1 + Ray + TQ` 1-step**，也没有 `agent_loop_tq.py:231` / `failure_keys` / `score_centering` 的运行时证据。不能据此写“Gate 5b-Colab 已过”。
2. **§3 的 v1 9 步在 lag 3–5**（训练前 3–5，训练后 4–6），不是 `a≈8–14`；其 `k3_adj≤0.0077`、`tis_clip≤0.0002` 不能当异步稳定性证据。**当前 `v2_cont` 的 `k3_adj=0` 才与 bf16 merge 冻结高度一致（待 C1 证实）**，两者不要混写。
3. **当前旗舰是 `arm2b_rsc_gvpo_v2_cont`（`colab-mcp-3`，`metrics.jsonl` 21 行；截图显示 Steps 13–21）**，不是 14:40 快照里的 v1/v2 新跑；`max|W-W0|≈1.6e-5..2.4e-5`、`k3_adj=0`，需先做 C1 movement probe。
4. **Arm 1 r2 实际 `pool_v2 len=35`（SHA256 前缀 `37834fd5...`）**；320 是筛前候选数，35 很可能是最终筛后池，**不能仅凭 35≠320 判定 fallback**。Arm 2b 是 continuation，同 SHA256/顺序未验证；当前 “zero-confounder” head-to-head **未建立**。
5. **不要重启/覆盖两路 Colab**；先 C1 → C2 3-step gate → C3 lag → C4 parity → C5 证据冻结；AutoDL 80 步仍 No-Go。详见 `docs/impl_notes/CORRECTION-2026-12-14.md` 与 `docs/audit/TAKEOVER_STATUS_2026-12-14.md`。
6. **DS-2 Stage 1/2 的状态**：Orca step-138 报 baseline 20-step + `t0_audit_arm1.json` 完成、Stage 2 10/10 autograd + 6/6 parser、harness backup；tuned 14/18；r2 `pool=35`；baseline `log_p_s_y` → tuned/r2 full-vocab `log_p_y` 是跨 run 代码变更。**本文件 §1 的 “9/20” 是 15:07 快照，不是 DS-2 的完整记录**；详见 `docs/impl_notes/COLAB_DS_ARM1_REPORT.md` §8。
