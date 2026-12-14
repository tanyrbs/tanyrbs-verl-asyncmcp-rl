> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`HANDOFF.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# HANDOFF — AsyncMCP-RL-v2（干净新窗口起点）

> **2026-12-14 Arm 2b 证据交接（binding）**  
> 1. **真实数据已拉取**：v1 9 行、v2 14 行（global 12）、v2_cont 27 行（global 27）；`metrics/meta/pool/t0` 已在 `docs/impl_notes/runs/arm2b/evidence/`，有 SHA。  
> 2. **不是全程冻结**：v2_cont `k3_adj` 在 10 个 step >0（8,12,13,15,19,21,22,23,25,26），峰值 `0.027239`（Step 25）；`Step 16–18` 的 0 只是局部。  
> 3. **pool 35 是最终筛后池**：`screened_k4_pool_v2.json` 35 条 mixed prompts，SHA `37834fd5...`；Arm 1 r2 同 SHA。差异在起点（continuation vs Base W0）、lr、lag。  
> 4. **B_exec 被 1,121 条推翻**：`hard_4xx` rho `0.1043`、`dup_noop` rho `0.0661`，均 `<0.15`；`recommend_include_in_B_exec=false`。  
> 5. 当前只支持工程诊断；AutoDL 80 步 No-Go；下一步 F5 probe（含 10×/100× 阳性对照）+ lag 8–14。详见 `docs/impl_notes/COLAB_DS_ARM2B_REPORT.md` / `docs/impl_notes/runs/arm2b/ARM2B_RUN_CARD.md`。

> **2026-12-14 19:05 主控接管（额度墙后的第二次交接）**：旧主控与 DS-2 均撞额度墙；dual-hat 接管会话已落盘 `docs/impl_notes/CORRECTION-2026-12-14.md`、`docs/impl_notes/TAKEOVER-2026-12-14.md`、`docs/audit/TAKEOVER_STATUS_2026-12-14.md`，但未连 MCP。现由本会话按用户授权接 **anti 主控位**，对旗舰实验做 binding 方向纠偏。**当前 binding 顺序：`REVIEW-strict-audit-2026-12-14.md`（19:15）→ `REVIEW-doc-consistency-2026-12-14.md`（19:20）→ `REVIEW-flagship-direction-2026-12-14.md`（19:05 方向记录）**；冲突时以 strict audit 的 P0-R1/R2 + F5/F6 为准。当前未连 MCP、未重启/覆盖两路 Colab；**AutoDL 80 步仍 No-Go**。

> 更新时间：2026-12-14 19:05（主控接手 + 旗舰方向纠偏；`colab-mcp-3` 确认为 L4；`v2_tuned` 暂缓）  
> 当前阶段：**Phase 0 方向纠偏 / 证据门禁** — 先证明“部署策略确实移动”，再允许 `v2_tuned` 与 Arm 1 headline 对比  
> 当前 binding 顺序：**`docs/reviews/REVIEW-strict-audit-2026-12-14.md`（19:15）→ `REVIEW-doc-consistency-2026-12-14.md`（19:20）→ `REVIEW-flagship-direction-2026-12-14.md`（19:05 方向记录）**；冲突时以 strict audit 的 P0-R1/R2 + F5/F6 为准。  
> 历史归档目录：`D:\00_project\AsyncMCP-RL`（只读留存）  
> 外部重资产（Google Drive）：`MyDrive/AsyncMCP-RL/{awm_data, artifacts, hf_cache/Qwen3-4B-Instruct-2507, repos, audit_logs, colab_validation}`

---

## 0. 2026-12-14 19:05 主控接手：旗舰方向纠偏（最新，优先阅读）

> 本节覆盖 §2 的 14:40 快照；§2 仅保留为历史断点。

1. **现场身份已厘清**：
   - **旗舰 = `Untitled3.ipynb` / `colab-mcp-3` / L4 22.5 GB**：`metrics.jsonl` 21 行，Steps 13–21，`mode=rsc_tis`、`l_norm=512`、`batch_policy_version=12/15`、`staleness_age=0–5`；vLLM 0.35.0、192 active、176 tool jobs、86.0 s。它是 `arm2b_rsc_gvpo_v2_cont` 的 continuation，**不是 Base-W0 新跑**。
   - **对照 = `scratchpad` / `colab-mcp-2` / L4 22.5 GB**：`ds_arm1_dapo_tuned_r2_l4`，**`pool_v2 len=35`**（SHA256 前缀 `37834fd5e0bf56af1289a28232068bae1ce76d...`），warmup Deque wave 1/2，`policy_version=0`。320 是筛前候选数，35 很可能是最终筛后池；它是否与 Arm 2b 使用同一 SHA256/顺序尚未验证。
   - **GPU 更正**：此前 `msg_a7eb...` 的 “T4 15360 MiB” 与当前实例不一致（可能来自旧实例/旧消息）；实际两张卡都是 **L4 23034 MiB**。T4-fp16 补丁状态未记录；若曾应用，先确认回退，T4/L4 指标不得混表。
2. **当前旗舰证据不能采信**：`k3_adj=0` 是 WTC 恒等式 + `max(0, ·)` 截断，不是稳定性证据；`tis_clip=0` 只说明机制未触发。bf16 merge 冻结仍是**主假设**（`max|W-W0|≈1.6e-5..2.4e-5`，低于典型半 ULP），需 F5 probe + 10×/100× 阳性对照证实。当前 `staleness_age=0–5`，也未进入批准的 `a≈8–14`。
3. **Binding 纠偏（以 strict audit 为准）**：
   - **P0-R1/R2 先做**：Drive 全量拉取 + SHA manifest + 首个 `wip/colab-harness` commit；在证据冻结前不开新长跑。
   - **C1 movement probe**：固定 8–16 prompts，比较 `bf16(W0)` / `fp32(W0+Δ)` / `bf16(W0+Δ)` 的 logp/KL、`max/p99/mean |ΔW|`、`frac changed`、`|ΔW|>0.5 ULP` 占比；**必须带 10×/100× 阳性对照**。
   - **C2 先修 precision，不要先加 lr**：`lr=8e-5/1.6e-4` 暂停；先试 vLLM 原生 LoRA (`merge=false`) / fp32 master + bf16 rollout 等路径；只有 precision 修不了且 `TASK-matrix` v2.2 addendum 批准后，才允许把 lr 作为显式自变量并全臂同步。
   - **C3 修 lag**：`lag_waves=3`（a≈9）或 `4`（a≈12）；或把当前 run 标 `quant_calib`，另开 a=8–14 对照。
   - **C4 暂停 head-to-head**：`pool_v2` 35/160/320/2000 血缘未定；35 题不足以支撑 arm 比较；起点 Base W0 vs Arm 0 待用户裁定；未验证同 pool SHA256/顺序前，只能标 non-parity diagnostic。
   - **C5 冻结证据**：`metrics.jsonl`、`meta.json`、`adapter_config.json`、pool SHA256、probe 输出落 Drive + `docs/audit/`。
   - **C6 现有 run 处置**：`v2_cont` 视为 frozen-policy diagnostic，不续跑、不改配置；`ds_arm1_dapo_tuned_r2_l4` 视为 `pool_v2=35` 的 non-parity LR-active probe（35/160/320/2,000 血缘未定），保留日志，不进对比表；两路 live status 以 Drive/manifest 为准。
4. **AutoDL 80 步仍是 No-Go**：Gate 5b-Colab Arm 诊断未过、Gate 5b-AutoDL 未跑、Gate 7 本地 CSV 未核验、10 步真实步时未跑；四项 GO 门禁 0/4 完全满足。

---

## 1. 新开 anti 窗口最小读取清单（强制 Context Hygiene，不扫 `src/`，不重读 `1.md`）
1. 根目录治理：`OWNERS.md` + `AGENTS.md` + `HANDOFF.md`
2. 核心实测与裁决（仅 7 份）：
   - **`docs/audit/gate5b_colab.md`**（**必读最新进展**：Gate 5b-Colab 4 项冒烟结果、Arm 2b 9 步实测表、Wave 0 T0 审计、方案 A 升级契约与 `DS-2` 独立轨指针）
   - `docs/audit/environment.lock`（pinned `verl@9cd40aa` / `OpenEnv@be4c714` / `vllm==0.35.0`）
   - `docs/audit/DS_review_results.md`（前 7/7 门禁实测证据总表）
   - `docs/audit/step1_source_audit.md`（`verl@9cd40aa` 关键行号契约）
   - `docs/reviews/DS_gate_review.md`（3 个 GO 条件与 P1 警告）
   - `docs/reviews/REVIEW-algo-decision.md`（含 v2 & v2.1 Colab-First Addenda）
   - **`docs/reviews/REVIEW-strict-audit-2026-12-14.md`**（19:15 最新 binding 方向裁决；P0-R1/R2 + F5/F6 优先）
   - **`docs/reviews/REVIEW-doc-consistency-2026-12-14.md`**（19:20 文档一致性审计；载体验证 / Gate 状态 / pool 血缘）
   - **`docs/reviews/REVIEW-flagship-direction-2026-12-14.md`**（19:05 方向记录；执行顺序已被 strict audit 修正）
   - `docs/tasks/TASK-matrix.md` + `docs/tasks/TASK-gate5b.md`（v2.2 状态 addendum + v2.1 两级执行版）

---

## 2. 当前实时进度快照（2026-12-14 14:40）

### 2.1 旗舰实验轨道 — `Arm 2b (RSC+TIS + GVPO-TACA)`（14:40 历史快照；最新见 §0）

> 旧载体：`colab-mcp`，笔记本 `1eq8av6U44OrXNdlbKWjnKLC7MU2sn04E`，L4。最新旗舰已切到 `colab-mcp-3` / `Untitled3.ipynb`，见 §0。
- **组件 smoke 通过（勿重跑这些组件；真 `verl v1 + Ray + TQ` 1-step 未跑）**：
  - `Gate 5b-Colab` 4 项组件冒烟全绿（`GVPO-TACA` 单测、`RSC+TIS` 零漂移 `8.09e-9` & `fp32 logsumexp`、`vllm==0.35.0` `top_k=63, logprobs=64` 零重复槽 & `support_complete=1.000`、1-step LoRA 反传与 `verl#6380` 合并导出）；
  - 2-step 真 AWM MCP 多轮冒烟全绿（64 条轨迹，`/dev/shm` 零泄漏）；
  - 8 个已验证脚本同步至 Drive `colab_validation/shared_harness/`；
  - **但真 `verl v1 + Ray + TQ` 2×2 1-step、`agent_loop_tq.py:231`、受控 5xx `failure_keys` 仍未执行**（strict audit F9）。Gate 5b-Colab 仍未通过。
- **v1 已完成 Steps 1–9/40（Drive 完整留存）**：
  - Drive `arm2b_rsc_gvpo_l4_long/` 保留 `metrics.jsonl`（9 行）、`meta.json`、`step_005_lora/`（`lora_alpha=32`）与 Wave 0 192 条轨迹 `t0_audit_wave0.json`（`hard_4xx` `rho=+0.225, fail=90%`、`dup_noop` `rho=+0.156, fail=100%`，双双过 `B_exec` 门槛）。
  - 9 步实证：`RSC+TIS` 在 `lag=3..5` 下极其稳定（`aligned=1.000, p(S)≥0.99995, tis_clip≤0.0002, k3_adj≤0.0077`）；同时定位出未筛题退化率 `77.8%`、`l_norm=2048+lr=1e-5` 致 `grad_norm` 过小（`0.013–0.077`）以及全序列 `lm_head` 显存冗余三项瓶颈，由此定出 **方案 A（`Arm 2b v2`）** 升级。
- **最新状态（14:39 用户确认）**：**方案 A (`Arm 2b v2`) 已有独立会话接手并运行约 1 小时**，Google Drive 预计已有新产出。**新主控窗口严禁重复启动或写覆盖该实验**，待其完成后直接只读审计 Drive 数据即可。

### 2.2 独立并行实验 `DS-2`（`colab-mcp-2`）— **正在会话外独立运行，跑完后汇总**
- **配置说明**：`colab-mcp-2` 已写入全局 OpenCode 配置（`~/.config/opencode/opencode.json` & `opencode.jsonc`，`codemode: false, timeout: 180000`），与 `colab-mcp` 动态端口 `port=0` 完全隔离。
- **独立任务**：跑工业界强基线 **`Arm 1` (`DAPO Clip-Higher [0.2, 0.28] + Token-TIS(2.0) + GVPO-TACA`)**（同底盘 `top_k=63, seed=2026` + Patch A + 1 轮数据驱动调参），预期产出 Drive `colab_validation/ds_arm1_dapo_tis_*/` 与本地 `docs/impl_notes/COLAB_DS_ARM1_REPORT.md`。
- **当前操作**：不干涉 `DS-2`，待其完成后核验并把 `Arm 2b` vs `Arm 1` 头对头结果统一汇总进 `docs/audit/colab_arm_probes.md`。
- *(注：早期 Orca 浏览器里的 `DS-1` worker 已关闭搁置；后续分派 `Arm 2a (SFC+KL)` 时可直接复用 Drive 最新 `shared_harness*` 与筛题池。)*
- **最新核对（19:05）**：`scratchpad` 显示 `ds_arm1_dapo_tuned_r2_l4` 的 **`pool_v2 len=35`**（SHA256 前缀 `37834fd5e0bf56af1289a28232068bae1ce76d...`）；35 很可能是 320 候选的最终筛后池，不能仅凭 35≠320 判定 fallback。当前 “zero-confounder” head-to-head **未建立**（同 SHA/顺序未验证）。详见 `docs/reviews/REVIEW-flagship-direction-2026-12-14.md` §C4。

---

## 3. 新主控窗口职责与分派清单（纯统筹/派单/审计，不亲自跑长实验）
1. **先固定载体身份，再谈保护**：`colab-mcp` 是旧 v1（禁止写；只读历史）；`colab-mcp-3` 是旗舰 `v2_cont`（只读、Drive-first）；`colab-mcp-2` 是 Arm 1 r2（只读、Drive-first）。两路 live status **未验证**（strict audit F11）；不得用“仍在跑”背书，也不得按旧 §3 去连 `colab-mcp`。等 Drive/manifest 证据落盘后，再只读审查。
2. **所有后续实验全部下发独立执行节点（DS / 外部 Worker）**，每路必须锁死四项隔离契约（独立未使用 MCP 如 `colab-mcp-3` / `colab-mcp-4`、独立 Drive 输出目录、独立本地报告 `docs/impl_notes/COLAB_DS_<ARM>_REPORT.md`、必装 Patch A 显存切片 + T4/L4 自适配 + 每波存 Drive + L1 自检）：
   - **待派 ① — `Arm 2a (SFC+KL, w/o IS)`**：精确量测 `||β_t·∇KL|| / ||∇PG||` 标定 AdamW `β₀`（目标 `[0.10, 0.30]`）+ 15–20 步诊断 + T0 复核；
   - **待派 ② — `Arm 0` 生产资产制备与基线评测**：纯原生 Hermes SFT（1.5 Ep → FP32 合并权重）+ 2,000 题筛池 SHA256 冻结 + `Base / Arm 0` 的 `AWM-Unseen Avg@4` 与 Path B `BFCL v4` 离线全集基线分；
   - **待派 ③ — 仓库代码合入（`PLAN-gate5b.md` → `CHANGESET-gate5b.md`）**：汇总全部 Colab 实证结论后派 DS 将最终公式与超参合入 `src/configs/patches/tests`。
3. **统一审计与晋级门禁**：各路完成后核查 Drive `metrics.jsonl` + 报告 + `git status --short`，汇总写入 `docs/audit/colab_arm_probes.md` 与 `docs/reviews/REVIEW-gate5b.md`，全部绿灯后再租 AutoDL 4×4090 跑 `Gate 5b-AutoDL` + 80 步正式矩阵（`≤ 140 GPU-h`）。

---

## 4. 冻结基线与红线（切勿重跑前 7 门或违背契约）
- **pinned commits**：`verl@9cd40aac10c2412ddb31fcc1728a14d0501e83a4` | `OpenEnv@be4c71432b20570e2748c1c940ab942850a5ee60`
- **锁定推理/训练契约**：`vllm==0.35.0` + `model.lora.merge=true`（导出完整合并 HF 权重 / 硬校验 `lora_alpha==32` 防 `verl#6380`）+ 全臂统一 `top_k=63, top_p=1.0, topk_log_probs=64, max_logprobs=64` + `logprobs_mode=processed_logprobs` + `use_fused_kernels=true` + `loss_agg_mode="seq-mean-token-sum-norm"` + `GVPO-TACA Dr.GRPO` + `verl v1` trainer
- **冻结数据 SHA256**：`awm_unseen_250.csv` (`546c4634...`)、`awm_train_candidates.csv` (`f590c265...`)；Colab 诊断数据严禁混入 AutoDL 80 步正式对比表；SQLite 永远落 `/dev/shm` 零泄漏。
