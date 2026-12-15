# SFT / RL 数据与工程实现记录 v1

> **历史快照（冻结）**：本文件保留 v1 原始记录，不再作为当前设计 / 实验矩阵依据；当前口径见 [DESIGN_v2.md](DESIGN_v2.md)。
> 版本：**v1**（2026-12-15）  
> 范围：SFT/RL 数据切分核心思路、当前 `verl` 主线的工程实现、对外部调研结论的采纳与纠偏  
> 依据：[PROTOCOL.md](PROTOCOL.md)、[DESIGN_v1.md](DESIGN_v1.md)、[DECISIONS.md](DECISIONS.md)；外部调研 `D:\01_kownledge\Obsidian\00_收件箱\sft与rl.md`  
> 说明：硬约束只以 `PROTOCOL.md` 为准；本文件不新增 gate / Stage / 静态 YAML 合同 / 环境变量超参链 / 平行 loss 实现 / 合成数据；超参以 `configs/` 与 `runs/<run_id>/manifest.json` 为准。

---

## 1. 核心结论

1. **SFT 与 RL 同源分布、task-level disjoint**：共享 735 个训练环境，但 SFT/RL 使用不同 task ID；`AWM-Unseen`（80 环境 / 250 题）与 `DEV-INT`（如使用）只做评测/内部验证，不参与训练；不按环境切分。
2. **静态全 mixed RL 池供需失配**：80 步 × 16 prompts = 1,280 次 prompt 访问；4,894 个 RL 候选在 15%–25% mixed 率下只有 734–1,223 条 mixed，凑满 2,000 需要 ≥40.9% mixed 率。核心建议是改为“活跃前沿池 + 难题储备池 + 在线预过滤/高方差子集更新”，而不是静态 `POOL-PROD-2000`。
3. **切分顺序应先探针后锁 task**：先 Base K=2 探针（剩余 5,944 题）→ 按环境/任务类型/工具桶/难度/域分层 → 锁定 SFT task 与 RL 候选 task → 再生成 SFT 轨迹和 RL 探针；避免 Base 全池自采样先把中易题抽干。
4. **当前 Arm 0 SFT 是纯 Track-A verified rollout SFT**：`src/gate5b/arm0_sft.py` 明确只接受 official verifier 成功的 Track-A 轨迹，拒绝 `boundary_mode != "normal"`；外部调研里的 13% boundary / 两轮闭环 / 4xx 步级掩码属于**未采纳的合成数据提案**，当前实现不包含。
5. **当前默认口径**：`max_assistant_turns=max_user_turns=8`（不是外部调研的 6）；`max_prompt_length=8192`、`max_model_len=16384`、`max_response_length=2048`；`lr=1e-5`；`G=8`、batch 16、80 步、async/`colocate_async`。`AWM-Unseen` 的 Base 21.60% 是历史 6-turn 口径，比较时需注明口径。

---

## 2. SFT v1（当前实现）

### 2.1 数据边界

- 训练源：`data/frozen/awm_train_candidates.csv`，6,107 行 = **6,104 有效洁净题** + 3 题运行时隔离（`QUARANTINED_TRAIN_TASKS`）；加载器另做 short-task filter（`min_task_chars≥20`）。
- 评测源：`data/frozen/awm_unseen_250.csv`（80 环境 / 250 题 / 4 固定种子），只读、永不训练。
- 历史清洗结果：1,000 环境 → 815 洁净环境；8,150 unique = 6,760 unique clean（6,104 train + 656 unseen）+ 1,387 null-action 假阳性 + 2 verifier errors + 1 malformed short（`social_bookmarking_1/9` `"Ident"`）。当前 6,104 训练题已通过纯 code verifier 的空动作检查，不需要重新全量清洗。

### 2.2 Arm 0 SFT 实现

- 配置：`configs/arms/arm0_sft.yaml`
  - `Qwen/Qwen3-4B-Instruct-2507`；LoRA `r=32, alpha=32, merge_on_export=true`；`seed=2026`；
  - `num_train_epochs=1.2`；`max_seq_len=8192`；`max_prompt_length=8192`；
  - `dataset.min_r_task=0.0`、`require_verified_metadata=true`、`dedup=true`、`reject_hallucinated_tools=true`；
  - `trainer.script=scripts/train_arm0_sft.py`、`backend=transformers_peft_lora_sft`、`assistant_only_loss=true`；
  - 评估门限配置：`min_entropy_nats=0.12`、`max_bfcl_drop_pp=1.5`、`max_solvable_false_refusal_rate=0.02`。
- 管線：`src/gate5b/arm0_sft.py` + `scripts/build_arm0_sft_dataset.py` + `scripts/train_arm0_sft.py` + `scripts/export_arm0_messages.py`
  - 输入：Base 在训练子集的真实 rollout；
  - 过滤：official verifier 成功、`verified=true`、`r_task>0`、verifier 元数据齐全、非 infra、无幻觉工具/未声明调用、真实 AWM tool schema、原生 Hermes messages；
  - 拒绝：`boundary_mode != "normal"`、unseen scenario/schema/task 重叠、quarantine 题、重复轨迹；
  - 输出：Hermes/Qwen3 SFT JSONL；不生成合成 SFT 数据，不做 13% boundary 配比，不做两轮 boundary 闭环，不做 4xx 步级 mask。
- 当前 Arm 0 定位：轻量 SFT warm start（RFT/STaR 风格 verified rollout SFT）；`Arm 0-RL` 是 Zero-SFT 消融（`configs/arms/arm0_rl.yaml`）。

### 2.3 SFT 数据切分建议（核心思路，待配置/决策）

- 若要执行“先探针后锁 task”：
  1. 留出 `DEV-INT`（20 环境 / 160 题，只作内部选点，不参与训练/最终评测）；
  2. 对剩余 715 环境 / 5,944 题跑 Base K=2 探针；
  3. 按 `(env配额, task_type, tool_bucket, base_pass_k2, domain)` 锁 1,050 个 SFT task 与 4,894 个 RL 候选；
  4. 每环境 1–2 个 SFT task，覆盖全部 715 环境；`base_pass_k2=1` 的前沿题优先留给 RL（约 86% 留给 RL）；
  5. 导出不可变 `exclude_sft_task_ids.json` / `split_manifest.json`。
- 上述是数据切分设计；当前 `arm0_sft` 代码不包含 boundary/合成数据逻辑；是否将 boundary 纳入 SFT 属于待决策项（见 §5）。

---

## 3. RL v1（当前实现 + 数据方案）

### 3.1 当前 RL 工程配置

- 分层配置：`configs/base.yaml` + `configs/hardware/<hw>.yaml` + `configs/arms/<arm>.yaml` + `configs/eval/*.yaml`；`gate5b.runner.compose_verl_config` 运行时合成 OmegaConf，禁止静态 composed YAML 当真相。
- 运行记录：`runs/<run_id>/manifest.json` 记录 resolved config、git SHA、数据 SHA、关键参数、日志路径。
- 默认（`configs/base.yaml` / `autodl_4x4090.yaml`）：
  - `train_batch_size=16`、`rollout.n=8`（G=8）、`total_training_steps=80`；`trainer.v1.trainer_mode=colocate_async`；
  - `lr=1.0e-5`、`loss_scale_factor=512`；`max_prompt_length=8192`、`max_model_len=16384`、`max_response_length=2048`；
  - `multi_turn.max_assistant_turns=8`、`max_user_turns=8`；
  - `rollout.mode=async`、`temperature=1.0`、`top_k=63`、`top_p=1.0`、`topk_log_probs=64`、`logprobs_mode=processed_logprobs`；
  - `loss_type=reinforce`、`score_centering=true`、`rollout_is=token`、`rollout_is_threshold=2.0`、`rollout_is_batch_normalize=false`、`use_kl_loss=false`；
  - 默认优势：简单组中心化终局优势；`GVPO-TACA` 可选（`gate5b.advantage_mode=gvpo_taca`，`b_exec_enabled=false`，`DEC-006` provisional hold）；
  - 当前默认 `data.train_files=runs/pool_prod_2000.jsonl`，`val_files=runs/awm_unseen_250.jsonl`。
- 臂：`configs/arms/{arm0_sft,arm0_rl,arm1_dapo,arm2a_sfc,arm2b_rsc}.yaml`；补丁 `patches/verl_9cd40aa_gate5b.patch` 只改 4 个上游文件（多轮 topk、exact KL 坐标、5xx 路由、插件 hook）。具体算法实现见 [DESIGN_v1.md](DESIGN_v1.md)。

### 3.2 RL 数据方案（核心建议）

- **动态池替代静态 2,000 全 mixed**：
  - Tier 1 活跃前沿池 1,000–1,280 题（与 1,280 次访问匹配，约 1.00–1.28 epochs）；
  - Tier 2 难题储备池 600–800 题（0/8 但工具格式合法率 >60% 或存在 DB 进展；Tier 1 连续 all-correct 被在线跳过时替补）；
  - 在线 k=1 预过滤（连续 all-correct 的 prompt 跳过）；
  - 更新前 max-variance rollout down-sampling（G=8 采样，只回传高方差子集，缓解 `update_actor` 成本）；
  - 作为配置/run manifest 决策；当前 `base.yaml` 仍指向静态 `runs/pool_prod_2000.jsonl`，采纳时需改配置/数据文件并记录 SHA。
- **两阶段探针**：先 K=2 全量筛，再对 `0/2` 有潜力题补采 K=6（合成 K=8），降低 K=4 对前沿题的假零方差错杀。
- **SFT/RL 隔离**：`exclude_sft_task_ids.json` 强制 0% task 重叠；`DEV-INT` 与 `AWM-Unseen` 不训练。
- **分布**：RL 候选保留约 84.1% std（≤42 工具）/ 15.8% heavy（>42 工具）；`max_turns` 当前为 8，若按调研建议升到 10–12，需同步 train/eval 并记录 manifest；重工具 schema 需压缩/长度审计。
- **奖励约束不变**：`PROTOCOL.md` 的 Track A `+1/-1`、Track B `+0.5/-1.0`、零正向过程分、禁用 LLM-Judge；不新增 `-0.3` 误拒 shaping（如需，先作为配置决策）。
- **学习率**：当前 `1e-5` 是默认配置值；外部调研引用 PROVE（GRPO、不同数据）建议 1e-6，但不能直接外推到 `GVPO-TACA+RSC+TIS`；如要试探，使用现有 config/CLI override 记录在 manifest，并保持同阶段所有臂设置一致。

### 3.3 评测口径

- `AWM-Unseen`：task-weighted `Avg@4 = sum(r_task)/sum(rows)`，80-env cluster ratio bootstrap，4 固定种子；当前 `max_turns=8`。
- `BFCL v4`：Path B 20 类，输出 raw category accuracy；**不冒充**官方 weighted Overall（Agentic 40% + Multi-Turn 30% + Live 10% + Non-Live 10% + Hallucination 10%；Web Search/format sensitivity 排除）；`screening: 1`、`finalist: 3` 次（`configs/eval/bfcl_v4.yaml` / `DECISIONS.md` OPEN）。

---

## 4. 当前工程实现要点（verl 主线）

- 执行框架：`verl@9cd40aa v1 + Ray + TransferQueue`；`configs/base.yaml` 是默认单源，硬件/臂/评测分层 overlay；`configs/hardware/autodl_4x4090.yaml` 默认 `colocate_async`（单机 4-GPU 池），`separate_async_example.yaml` 仅作有独立资源时参考。
- 补丁：`patches/verl_9cd40aa_gate5b.patch`（4 文件）：多轮 `topk_log_probs` 放行 + dummy top-k padding；exact `D_KL(p^S||q)`/`D_KL(q||p^S)`/`log p_theta(S)`；`agent_loop_tq.py` 的 `r_task`/`infra_5xx` 路由；`v1/trainer_base.py` 的 advantage hook。
- 训练入口：`scripts/verl_gate5b_1step.py`、`scripts/verl_movement_gate_3step.py`、`scripts/gate5b_autodl_run.py`，通过 `--hardware` / `--arm` 切换；输出 `runs/<run_id>/manifest.json`。
- 数据/奖励/边界：`scripts/build_arm0_sft_dataset.py`、`scripts/train_arm0_sft.py`、`src/gate5b/reward.py`、`src/gate5b/boundary_gen.py`、`scripts/awm_env_server.py`；不在本文件新增实现。
- 当前待验证（不在本文件宣称通过）：真实 GPU 的 1-step/movement/10-step/80-step 证据、`runs/<run_id>/manifest.json`、`actor.policy_loss.gate5b` 在 verl structured config 中的保留性、`loss_scale_factor=512` 的真实分母、真实 tokenizer 长度审计。

---

## 5. 纠偏与待决策

| 事项 | 外部调研说法 | 当前事实 / 处理 |
| :--- | :--- | :--- |
| Arm 0 SFT boundary | 13% boundary、两轮闭环、4xx 步级掩码 | 当前 `arm0_sft.py` 只接受 Track-A verified successes，拒绝 boundary；是否纳入需用户决定，v1 不添加合成数据 |
| `max_turns` | 反复以 6 为基线 | 当前默认 8（train/eval 一致）；Base 21.60% 为历史 6-turn 口径；如改 10–12 需 config/manifest 同步 |
| Null-Action | 6,104 可能含 1–3% FP | 已清洗：1,387 FP / 2 verifier errors / 1 malformed 已剔除；6,104 已洁净，只需 live verifier 残差抽查 |
| 数据计数 | 6,770 / 8,159 / 6,107 | 当前权威：8,150 = 6,760 clean + 1,387 FP + 2 error + 1 malformed；6,107 CSV = 6,104 effective + 3 quarantine |
| BFCL 次数 | 必须 ≥3 种子 | 当前 staged：screening 1 次、finalist 3 次均值 |
| 奖励 shaping | 正常题误拒 `-0.3` | 与 `PROTOCOL.md` 固定 Track A/Track B 奖励冲突；不采纳 |
| 静态池 | 必须替换 `POOL-PROD-2000` | `base.yaml` 仍默认 `runs/pool_prod_2000.jsonl`；动态池是建议/config 变更，未改默认 |
| `lr=1e-6` | 直接当最优 | PROVE 是 GRPO + 不同数据；仅作为 pilot 假设；当前默认 `1e-5` |
| 归档合同 | 引用旧 DEC-011/旧 6-turn 等 | 不复活 `docs/archive/2026-12-15/contract_disease/`；以根 `PROTOCOL.md`/`DECISIONS.md` 为准 |

待决策：
1. Arm 0 SFT 是否继续保持当前纯 Track-A（推荐按当前 `PROTOCOL`/代码，不添加合成数据），还是未来单独评估 boundary SFT。
2. 是否把静态 `runs/pool_prod_2000.jsonl` 默认改为动态 Tier 1/Tier 2 池（config/CLI + manifest）。
3. `max_turns` 是否保持 8 还是升到 10–12（需 train/eval 同步与口径披露）。
4. `lr` 是否做 `3e-6` vs `1e-5` 短跑对照（同阶段全臂共享）。
5. `DECISIONS.md` 现有 OPEN：Arm 1 TIS 语义、Arm 2a beta 常数、prompt/token 预算、BFCL 3-run waiver。

---

## 6. 版本变更记录

| 版本 | 主题 | 变更摘要 | 状态 |
| :--- | :--- | :--- | :--- |
| **v1** | SFT/RL 数据与工程实现记录 | 摘取外部调研核心（静态池失配、先探针后切分、动态池、SFT/RL 隔离），对齐当前 `PROTOCOL.md`/`DESIGN_v1.md`/`configs`/`arm0_sft.py` 实现，标明 8-turn、Null-Action 已清洗、Arm0 拒绝 boundary、staged BFCL、无新增 gate/合成数据 | 记录完成；待用户决策 |
| v2+ | 下一次主题迭代 | 按实际决策/实验更新 | 待续 |
