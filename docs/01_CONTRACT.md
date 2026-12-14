# 01_CONTRACT — 锁定技术与评测硬契约

> Owner: **anti**（契约变更须经 [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md) 记录并获用户批准）  
> Last Updated: 2026-12-14  
> Role: **顶层权威②**（全仓唯一参数与底座锁定表；原始锁文件见 [environment.lock](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/environment.lock)，源码行号审计见 [step1_source_audit.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/step1_source_audit.md)）

---

## 1. 仓库 Commit 与依赖锁（严禁追 `verl main`）

| 组件 | 锁定版本 / Commit | 核验来源 |
| :--- | :--- | :--- |
| **`verl`** | `9cd40aac10c2412ddb31fcc1728a14d0501e83a4`（`v1` trainer） | [environment.lock](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/environment.lock) |
| **`OpenEnv`** | `be4c71432b20570e2748c1c940ab942850a5ee60` | [environment.lock](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/environment.lock) |
| **`vllm`** | `0.35.0`（禁 `0.34.0` 跑 `--enable-lora + logprobs=128`） | [environment.lock](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/environment.lock) |
| **`torch` / `peft` / `transformers` / `ray` / `flash_attn`** | `2.14.0+cu130` / `0.19.1` / `5.18.0` / `2.55.1` / `2.8.3` | [environment.lock](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/environment.lock) |
| **`openenv` 隔离 venv** | Python `3.12.3`；`mcp==1.26.0`, `fastmcp==2.12.2`, `fastapi-mcp==0.4.0`, `sqlalchemy==2.1.10` | [environment.lock](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/environment.lock) |
| **`bfcl` 隔离 venv** | Python `3.12.3`；`bfcl-eval==2026.3.23` + `soundfile`, `transformers==5.27.1` | [environment.lock](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/environment.lock) |
| **执行框架（2026-12-14 锁定）** | **真 `verl@9cd40aa v1 + Ray + TransferQueue`**（停用一切 custom orchestrator；见 [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md) `DEC-004`） | 用户拍板 |

---

## 2. 采样、LoRA、Loss 与 `verl v1` 不变量

| 契约项 | 锁定值 | 工程原因与硬断言 |
| :--- | :--- | :--- |
| **LoRA 规格与合并导出** | All-Linear LoRA `r=32`, `lora_alpha=32`, `actor_rollout_ref.model.lora.merge=true` | 规避 `verl#6380`（`lora_alpha=0`）；评测前必须导出完整合并 HF 权重或硬校验 `lora_alpha==32`；若 movement gate 证实 bf16 merge 阻断更新，须按 `DEC-003` / 精度决策树走正式 addendum |
| **采样支撑集（全臂统一）** | `top_k=63`, `top_p=1.0`, `topk_log_probs=64`, `max_logprobs=64` | 强制 rank 64 恒为 `-inf`，触发 `verl` `logprob_utils.py:114` `support_complete=100%`（`sc_support_aligned==1.000`, `sc_support_unknown==0.000`, 64 槽 token ID 零重复，规避 `vllm#42259/#72138`） |
| **Logprobs 传输模式** | `rollout.logprobs_mode=processed_logprobs`（flat base64 token-ID，禁 OpenAI JSON 文本键） | 保证 $Q_{\text{tail}} \equiv 0$、$q$ 支撑集归一和 `1.000000` |
| **Fused Kernel 与显存** | `use_fused_kernels=true`, `use_remove_padding=true`, `pad_to_length=false` | 8K 反向显存压至 `11.98 GiB`（Gate 3 实测）；原生兼容 `score_centering` |
| **Loss 聚合与 KL 开关** | `loss_agg_mode="seq-mean-token-sum-norm"`, `ppo_epochs=1`, `actor.use_rollout_log_probs=true`, `actor.policy_loss.loss_mode=bypass_mode`, `actor.use_kl_loss=false`, `algorithm.use_kl_in_reward=false` | 遵循 Dr.GRPO 常数分母无长度偏置；KL 仅通过 `score_centering_ppo_loss` 精确计算 |
| **Rollout Correction（`Arm 2b`）** | `loss_type="reinforce"`, `score_centering=true`, `rollout_is="token"`, `rollout_is_threshold=2.0`, `rollout_is_batch_normalize=false`, `rollout_rs=null`, `rollout_token_veto_threshold=null`, `β=0.01`（不裁剪）, `λ_leak=0.5`, `fp32 logsumexp` | Weight-then-Center 保证高滞后下期望基线零漂移 |
| **组过滤与 5xx 隔离** | `algorithm.filter_groups.enable=true`, `algorithm.filter_groups.metric="r_task"` | 仅按终局 $R_i^{\text{term}}$ 过滤退化组；受控 5xx 路由至 `failure_keys`，严禁以 `r_task=0.0` 或 `None` 进入 finished partition |
| **优势插件参数** | `@register_adv_est("gvpo_turn_drgrpo")`: `γ=1.0`, `b_exec=0.20`, `c_hard=0.25`, `b_max=0.20`, `A_clip=2.5` | 按 `(uid, traj_id)` 去重；观测段 `response_mask==0` 严格为 `0`；`B_exec` 准入受 `DEC-006` 约束 |
| **优化器与批次合同** | 生产批 `16 prompts × G=8 = 128 traj/step`（单卡预演可降 prompt 数但严禁 `G < 8`）；合同基线 `lr=1.0e-5`（5 步 warmup + 余弦至 `5.0e-6`）；目标异步滞后 `a ≈ 8–14` | `lr` 变更受 [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md) `DEC-003` 管控；主矩阵起点受 `DEC-001` 管控 |
| **必需 `verl@9cd40aa` 最小补丁** | ① `agent_loop.py:168` 放行多轮 `topk_log_probs` + 观测段 `dummy_rollout_topk`；② 核验 `v1/trainer_base.py` 不覆写常规 rollout `top_k`；③ `score_centering_ppo_loss` 挂载闭式支撑外护栏 KL；④ `agent_loop_tq.py:231` `r_task` 透传与 5xx `failure_keys` | 全部须以真 `verl v1 + Ray + TQ` 1-step 实测过关 |

---

## 3. 冻结数据与运行卫生契约

- **冻结数据 SHA256**（完整台账见 [POOL_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/POOL_REGISTRY.md) 与 [EXPECTED_SHA256.txt](file:///D:/00_project/AsyncMCP-RL-v2/data/frozen/EXPECTED_SHA256.txt)）：
  - `POOL-AWM-UNSEEN-250` (`awm_unseen_250.csv`)：`546c4634111a89181b02169341431c0e6d55e67eafd4510d40f3380f1b4f9cf8`（80 环境 / 250 题，永久冻结不改）
  - `POOL-TRAIN-CAND-6107` (`awm_train_candidates.csv`)：`f590c2650e5dfb534837b29d9e0a07a4a8397e08df3bb74745700d51af158e89`（735 训练环境 / 6,107 题）
- **SQLite 与 `/dev/shm` 卫生**：所有环境 SQLite 会话永远落 `/dev/shm`，每条轨迹强制 `try...finally: env.close()`，单步验收断言 `/dev/shm` 零残留目录。
- **Git 卫生**：严禁提交 `data/raw/`、`hf_cache/`、`.venv/`、`*.log`、`__pycache__/`、`*.pyc`、大权重 `.safetensors`/`.pt`。

---

## 4. 评测与统计硬契约

- **`BFCL v4`（Path B 离线确定性全集）**：
  - 协议：`Qwen/Qwen3-4B-Instruct-2507-FC`（`QwenFCHandler`，`/v1/completions`，**禁 `--tool-call-parser`**，`max-model-len ≥ 32K`，隔离 `--result-dir` / `--score-dir`）；
  - 范围：`Multi-Turn (800)` 四子类 + `Hallucination (1,124)` + `Live` + `Non-Live` + `Memory (465)`（注明不含外网 `Web Search (200)`）；
  - 重复性：因 `vllm==0.35.0` 将 `temp=0.001` 钳至 `0.01`，finalist 强制 **3 次独立评测取均值**。
- **`AWM-Unseen`（80 环境 / 250 题）**：
  - 协议：**`Avg@4`**（固定 `T=0.6` 与冻结种子池，双报 Peak & Final）+ **80 环境整群配对 Bootstrap（`B=10,000`）**。

---

## 5. AutoDL 80 步强制 GO 门禁（缺一即 No-Go）

1. **Gate 5b 两阶段绿灯**：`5b-Colab/1×GPU`（真 `verl v1 + Ray + TQ` 1-step + 3-step movement gate + 遥测/评测通路）→ `5b-AutoDL`（4×4090 `fsdp_size=4` 多卡分片/NCCL/权重同步与 KV blocks）；
2. **Gate 7 本地数据落盘核验**：`data/frozen/{awm_unseen_250.csv, awm_train_candidates.csv}` 及冻结生产训练池 SHA256 校验通过；
3. **AutoDL 10 步真实步时门禁**：4×4090 生产批 `16×8` 实测壁钟时间、GPU-h/步、峰值显存、稳态 `staleness_age` 与冷启动 `kl_0`；
4. **终测与统计协议就绪**：Base（及若批准的 `Arm 0`）已在 Path B `≥32K` 与 `AWM-Unseen Avg@4` 跑通基线分。
