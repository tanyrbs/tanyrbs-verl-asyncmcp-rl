# 项目结构评估 v1

> 日期：2026-12-15  
> 范围：当前清理后的 verl 主线 + RSC RL 工程实现；不包含已删除的 gate/Stage/测试/旧文档。
> 当前设计 / 实验矩阵 / 配置与验证口径见 [DESIGN_v2.md](DESIGN_v2.md)；本文件只描述目录结构与结构评估。

## 当前结构

```text
.
├── PROTOCOL.md / DESIGN_v2.md / DECISIONS.md
├── DESIGN_v1.md / SFT_RL_DESIGN_v1.md（历史快照）
├── README.md / HANDOFF.md / AGENTS.md / OWNERS.md
├── environment.lock
├── verl/                                        # 内置 pinned verl 源码（baseline 9cd40aa + 5 文件 hooks）
├── configs/
│   ├── base.yaml
│   ├── hardware/autodl_4x4090.yaml
│   ├── arms/{arm0_sft,arm0_rl,arm1_dapo,arm2a_sfc,arm2b_rsc}.yaml
│   ├── eval/{awm_unseen,bfcl_v4}.yaml
│   └── gate5b_agent_loop.yaml
├── src/gate5b/
│   ├── awm_agent_loop.py / awm_prompt.py        # 多轮 agent loop + 共享 prompt/schema
│   ├── env_adapter.py / tool_env.py             # OpenEnv/AWM 客户端与纯 stdlib 异步 ToolEnv 协议
│   ├── reward.py / gvpo_taca.py                 # 确定性奖励 + 优势
│   ├── rsc_tis.py / register.py                 # RSC/Arm loss hook + verl 注册
│   ├── boundary_gen.py / pool_builder.py        # 数据池/边界构建
│   ├── arm0_sft.py                              # RFT/STaR SFT 数据管线
│   ├── stats.py / telemetry.py / evidence_collector.py
│   ├── runner.py                                # 兼容 re-export façade
│   ├── runner_runtime.py / runner_config.py     # 运行时/路径 + recipe compose
│   ├── runner_manifest.py / runner_pool_export.py # manifest + pool→verl JSONL 导出
│   ├── p0_contracts.py / contract_core.py       # 兼容 façade + 共享常量/异常
│   └── topk_validation.py / topology_contracts.py / shm_contracts.py / trajectory_contracts.py / pool_validation.py
└── scripts/
    ├── train_verl.py                            # 训练主入口
    ├── eval_base_awm_unseen.py / eval_base_bfcl.py
    ├── build_arm0_sft_dataset.py / train_arm0_sft.py / export_arm0_messages.py
    ├── build_prod_pool_2000.py / merge_pool_outcomes.py
    ├── awm_env_server.py / bootstrap_repro_env.py
    └── audit_tool_schema_lengths.py
```

## 是否合理

整体**合理**，适合“verl 插件式研究工程”，而不是把 verl fork 成另一个训练框架：

- 训练/评测/数据/SFT 四条链路入口清晰，核心逻辑主要在 `src/gate5b`（`awm_env_server` / eval 等脚本仍较厚，列入结构债）。
- 配置分层与 verl 的 recipe 思路一致：`base + hardware + arm + eval`，运行时 OmegaConf 组合，超参不进入静态合同。
- 算法与工程解耦：`rsc_tis.py` 只做 loss 数学和 fail-closed hook；`register.py` 只做 verl 注册/优势桥；agent loop/prompt/reward 各自独立。
- 评测入口统一位于 `scripts/eval_*` 并加载 `configs/eval/*`；训练与 AWM 评测共享 `awm_prompt` 的 schema/message 约定（AWM/BFCL 当前实际生效字段范围见 `DESIGN_v2.md` §1.6）。
- 证据链集中：`runs/<run_id>/manifest.json` 记录 resolved config、git SHA、数据 SHA256、关键参数与日志。

## 与优秀实现的对照

| 参考 | 采纳的结构/做法 | 当前对应 |
| :--- | :--- | :--- |
| **verl recipe / verl-recipe** | 分层 OmegaConf recipe + 运行时组合，不维护手写 composed YAML | `configs/base.yaml` + hardware/arms + `runner.compose_verl_config` |
| **verl-agent** | Gym 风格 group env + `examples/<algo>/run_*.sh` 薄脚本 | `train_verl.py --arm ...` + AWM env adapter/server |
| **verl-tool / agent-loop** | 原生多轮 tool loop、结构化 tool_calls/role=tool、TITO | `awm_agent_loop.py` + `awm_prompt.py` |
| **slime search-r1 / tau-bench** | 最小 custom generate + reward 分离，rollout→SFT 过滤 | `reward.py` + `arm0_sft.py` 的 verified rollout 筛选 |
| **SkyRL** | token-in-token-out、环境 generator、colocated/async | TITO/CT merge + `trainer.v1.trainer_mode=colocate_async` |
| **RSC 论文/官方实现** | Weight-then-Center、TIS cap、support-aligned KL | `rsc_tis.support_kl_in` / `compute_rsc_tis_loss` / `mount_support_guarded_kl` |

## 亮点

1. **单一训练入口 + 统一 manifest**：arm/hardware 只改 CLI，所有运行参数、数据 SHA 和日志路径自动落盘，避免多份实验表漂移。
2. **typed config 注入而非 env 超参链**：`RolloutCorrectionConfig` 增加 typed 字段，actor worker 经 structured config 仍能读取 RSC 参数；runner 只做一次投影/镜像。
3. **loss 归一化一致**：PG/KL 共用 `seq-mean-token-sum-norm` + `loss_scale_factor=512`，hook 在缺失/不一致时 fail-closed。
4. **精确 support-aligned KL**：共享 `support_kl_in`，patch 与 standalone 实现不分叉；KL 不做 log-ratio clamp，TIS clamp 只作用于权重。
5. **agent loop 工程细节完整**：CT merge 的 prefix 删除/边界插入与 mask/logprob/top-k/support rows 同步；observation dummy support；无 CT helper fail-closed。
6. **奖励/优势/边界解耦**：确定性双轨奖励、infra `failure_keys`、默认 `gvpo_taca` 主控（`b_exec_enabled=true`、`b_max=0.0`）、`group_centered` 可选对照，避免把算法开关塞进 reward。
7. **评测口径诚实**：AWM 用 task-weighted cluster ratio bootstrap；BFCL 只报 raw accuracy，明确不冒充官方 weighted Overall。

## 已知结构债（建议后续 v2 再做）

- **`awm_agent_loop.py` 较大**：CT merge/top-k accumulator 可拆独立模块，降低单文件复杂度。
- **`evidence_collector` / `audit_tool_schema_lengths`** 名字仍偏审计；若后续不需要证据流水线，可进一步并入 `telemetry.py` 或删除。
- **环境/脚本名**：`bootstrap_repro_env.py` 保留是合理的工程工具；不再引入 gate 概念即可。

## 命名映射与迁移边界（M3 方案）

目标品牌：包 `asyncmcp_rl` / distribution `asyncmcp-rl`（与 `AsyncMCP-RL-v2` 一致）；本模块只记录映射，不执行重命名、不建 alias。

| 类别 | 旧名 | 目标 / 处理 |
| :--- | :--- | :--- |
| 包与项目 | `src/gate5b/`、`pyproject.toml` `gate5b`/`gate5b*` | `src/asyncmcp_rl/`、`asyncmcp-rl`/`asyncmcp_rl*` |
| 导入与入口 | `from gate5b...`、`_target_: gate5b.awm_agent_loop.AWMMCPAgentLoop`、`src/gate5b/reward.py` | `asyncmcp_rl.*`、`configs/base.yaml` reward 路径改 `src/asyncmcp_rl/reward.py` |
| 内置 `verl/` | 原 patch 内的 `gate5b.register/rsc_tis` 与 `gate5b_*` 局部名 | 改名为 `asyncmcp_rl.register/rsc_tis` 与 `asyncmcp_rl_*`（typed 字段冻结不改） |
| config 根键 | `gate5b`、`gate5b.loss_mode`、`gate5b.seed_resolution`、`gate5b.init_model_resolution` | `asyncmcp_rl`、`asyncmcp_rl.loss_mode`、`asyncmcp_rl.seed_resolution`、`asyncmcp_rl.init_model_resolution` |
| config 路径/输出 | `configs/gate5b_agent_loop.yaml`、`gate5b_autodl`、`runs/gate5b_autodl/checkpoints` | `configs/asyncmcp_rl_agent_loop.yaml`、`asyncmcp_rl_autodl`、`runs/asyncmcp_rl_autodl/checkpoints` |
| 环境变量 | `GATE5B_{ENABLE_PLUGIN,SHM_DIR,AWM_SERVER_URL,EVIDENCE_DIR,MODEL_PATH,SRC_DIR}`、`GATE5B_VERL_DIR` | `ASYNC_MCP_RL_{...}`；`GATE5B_VERL_DIR` 合入已有 `VERL_DIR` |
| 指标/标签 | `actor/gate5b_*`、`gate5b_awm_env_server`、`Gate5bAWMEnvServer/2.0`、SHM/request/bootstrap 前缀 | `actor/asyncmcp_rl_*`、`asyncmcp_rl_awm_env_server`、`AsyncMCPRLAWMEnvServer/2.0`、对应 `asyncmcp_rl` 前缀 |
| typed 字段 | `gate5b_loss_mode`、`rsc_beta`、`rsc_lambda_leak`、`sfc_beta_0` | 不改（长期冻结；`gate5b_loss_mode` 是 verl structured config 字段） |
| 轨迹 schema | `gate5b_traj*`（含 `gate5b_trajs`/`gate5b_traj_present`/`gate5b_traj_valid`/`missing_gate5b_traj`） | M3a–M3c 不改（deferred freeze） |
| 产物/schema | `gate5b_prompts.jsonl`、`gate5b_merge_meta.json`、`gate5b_merge_meta_v1`、`gate5b_errcls_v1`、`gate5b_repro_env_*`、`run_manifest_v1` 及顶层字段 | M3a–M3c 不改（deferred freeze） |

- **deferred freeze**：轨迹 schema 与产物/schema 常量在 M3a–M3c 不改；若未来要改名必须显式升 schema/版本并单独成模块。
- **兼容边界**：`runs/*/manifest.json` 与旧 resolved config 仅作只读历史、不迁移；旧产物名/schema 保留因此仍可读；新 manifest 顶层 schema 不变，M3b 后嵌入 config 根键为新名。
- **无 alias、分阶段原子更新**：按 M3a→M3b→M3c 每阶段独立提交；内置 `verl/` 改动随项目一起 commit/push，并同步 `environment.lock` 的 5 文件 hash。
- **M3a**：包与 import/局部命名（`src/gate5b`→`src/asyncmcp_rl`、pyproject、`_target_`/reward 路径、内置 `verl/` 源码）；typed 字段与 config 根键不动。
- **M3b**：config 根键 `gate5b`→`asyncmcp_rl`（含 resolution 字段）、`agent_loop` yaml 与 hardware 输出名；reader/writer 同步，不提供双根 fallback。
- **M3c**：env/指标/诊断/服务/工具标签（`GATE5B_*`→`ASYNC_MCP_RL_*`，`GATE5B_VERL_DIR` 合入 `VERL_DIR`，不保留双 env 链）；产物/schema 仍 deferred freeze。

## 结论

当前结构对“verl 主线 + RSC 研究算法”是合理的：配置、算法、环境、数据、评测边界清楚，关键数学与归一化有 fail-closed 保护，且没有旧 orchestrator/门禁/并行实现。最大的结构性问题是历史 `gate5b` 命名和两个超大模块；这属于可渐进整理的技术债。真实 `verl@9cd40aa` / GPU 正确性未在本文件验证，当前未验证边界与已知待修项见 `DESIGN_v2.md` §5。
