# 核心目标与约束

## 目标
多轮有状态 MCP 工具智能体 RL：`Qwen3-4B-Instruct-2507` + `verl@9cd40aac10c2412ddb31fcc1728a14d0501e83a4`（v1 + Ray + TransferQueue）+ `OpenEnv@be4c71432b20570e2748c1c940ab942850a5ee60`（AWM-1K）。主矩阵在 `4×RTX 4090`、`≤140 GPU-h` 内完成。

## 核心思想
- **数据边界**：评测只用冻结 `POOL-AWM-UNSEEN-250`（80 env / 250 题 / 4 固定种子，SHA256 可复算）；训练用冻结 train CSV 并隔离 3 条坏题 + 短题过滤，训练/eval 零重叠，禁止泄露答案或拒答模板。
- **模型起点**：`Qwen3-4B-Instruct-2507`，All-Linear LoRA `r=32 / alpha=32 / merge=true`（合并导出并校验 `lora_alpha==32`）。
- **对比公平**：所有实验臂共用同一评测脚本、测试集、协议、精度与种子策略；只有算法变量不同。超参放 config/CLI 并写入 run manifest，不做静态 YAML 断言锁。
- **Arm 定义**：
  - Arm 0：轻度 SFT 起点（RFT/STaR 风格：base rollout 训练子集 → 官方 verifier 筛选 `r_task>0` 且 verified 元数据齐全 → 去重/拒绝幻觉工具 → Hermes/Qwen3 SFT JSONL）；Arm 0-RL 为从 Base W0 起步的 Zero-SFT 消融。
  - Arm 1：DAPO Clip-Higher `[0.2, 0.28]` + token IS 语义，走 verl 原生 `bypass_mode` + `rollout_correction.loss_type=ppo_clip` + `score_centering=true`，插件只加零额外 KL。
  - Arm 2a：SFC+KL，verl 原生 `reinforce` + `score_centering`，`rollout_is=null`；KL hook 注入常数 `beta_0=0.08` 的 forward KL `D_KL(q||p^S) + (-log p_theta(S))`。
  - Arm 2b（旗舰）：RSC+TIS，verl 原生 `reinforce` + token rollout IS（threshold 2.0，不归一）+ `score_centering=true`；KL hook 注入 support-aligned reverse KL `D_KL(p^S||q) + 0.5*(-log p_theta(S))`，`beta=0.01`，`fp32 logsumexp`。
- **奖励与边界**：确定性双轨奖励——Track A 官方 verifier `+1/-1`；Track B 合规拒答 `+0.5` 否则 `-1.0`；infra/verifier 错误路由 `infra_5xx`/`failure_keys`（无 `r_task`），零正向过程分。
- **优势估计**：默认简单终局组中心化优势（Dr.GRPO/DAPO 思路，`filter_groups.metric=r_task`，`gamma=1.0`，不除以 std）；GVPO-TACA 作为 `advantage_mode=gvpo_taca` 可选实验开关（`b_exec_enabled=false`）。
- **诚实证据**：对外数字必须可由 `path + SHA256` 复算；GPU 结论不能由 CPU mock 或静态 YAML 冒充。

## 评测口径
- AWM-Unseen：task-weighted `Avg@4 = sum(r_task)/sum(rows)`，80-env cluster ratio bootstrap（`B=10,000`）；配对比较用 paired cluster ratio bootstrap；阶段化评测（筛选可 1 次固定种子，finalist 3 次均值确认）。
- BFCL v4 Path B 离线 20 类（`QwenFCHandler`，`/v1/completions`，无 `--tool-call-parser`，`max-model-len>=32K`）：报告每类 raw accuracy，不冒充官方 weighted Overall（Agentic 40% + Multi-Turn 30% + Live 10% + Non-Live 10% + Hallucination 10%；不含 Web Search / format sensitivity）。

## 不做的事
不要门禁/gate/Stage A/B、不要测试留档、不要过期合同与多份总表、不要 env 超参链、不要平行 loss/PG 实现、不要合成假工具或伪造 verified/success 数据。
