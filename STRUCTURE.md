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
├── configs/
│   ├── base.yaml
│   ├── hardware/autodl_4x4090.yaml
│   ├── arms/{arm0_sft,arm0_rl,arm1_dapo,arm2a_sfc,arm2b_rsc}.yaml
│   ├── eval/{awm_unseen,bfcl_v4}.yaml
│   └── gate5b_agent_loop.yaml
├── patches/verl_9cd40aa_gate5b.patch
├── src/gate5b/
│   ├── awm_agent_loop.py / awm_prompt.py        # 多轮 agent loop + 共享 prompt/schema
│   ├── env_adapter.py                           # OpenEnv/AWM 客户端与 official_env 适配
│   ├── reward.py / gvpo_taca.py                 # 确定性奖励 + 优势
│   ├── rsc_tis.py / register.py                 # RSC/Arm loss hook + verl 注册
│   ├── boundary_gen.py / pool_builder.py        # 数据池/边界构建
│   ├── arm0_sft.py                              # RFT/STaR SFT 数据管线
│   ├── stats.py / telemetry.py / evidence_collector.py
│   ├── runner.py                                # 配置组合 + manifest + 数据导出/日志解析
│   └── p0_contracts.py                          # 运行时校验/top-k/LoRA/shm 等
└── scripts/
    ├── train_verl.py                            # 训练主入口
    ├── eval_base_awm_unseen.py / eval_base_bfcl.py
    ├── build_arm0_sft_dataset.py / train_arm0_sft.py / export_arm0_messages.py
    ├── build_prod_pool_2000.py / merge_pool_outcomes.py
    ├── awm_env_server.py / bootstrap_repro_env.py / validate_verl_patch.py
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
6. **奖励/优势/边界解耦**：确定性双轨奖励、infra failure_keys、默认 group-centered 优势、GVPO-TACA 可选，避免把算法开关塞进 reward。
7. **评测口径诚实**：AWM 用 task-weighted cluster ratio bootstrap；BFCL 只报 raw accuracy，明确不冒充官方 weighted Overall。

## 已知结构债（建议后续 v2 再做）

- **`gate5b` 命名仍是历史遗留**：包名、config 根键、patch 名和部分指标前缀还带 gate5b；建议后续统一改成 `amcp_rl` / `rl`，一次性更新 patch import 与 config/manifest key。
- **`p0_contracts.py` 是 grab-bag**：包含 top-k、base64、LoRA、shm、pool 校验、error rate 等；可拆成 `runtime/` 或 `artifacts.py` + `pool_validation.py`。
- **`runner.py` 过大**：配置组合、run manifest、pool→verl JSONL 导出、日志解析混在一起；可拆成 `config/`, `manifest.py`, `data_export.py`, `log_parse.py`。
- **`awm_agent_loop.py` 较大**：CT merge/top-k accumulator 可拆独立模块，降低单文件复杂度。
- **`evidence_collector` / `audit_tool_schema_lengths`** 名字仍偏审计；若后续不需要证据流水线，可进一步并入 `telemetry.py` 或删除。
- **环境/脚本名**：`bootstrap_repro_env.py`、`validate_verl_patch.py` 保留是合理的工程工具；不再引入 gate 概念即可。

## 结论

当前结构对“verl 主线 + RSC 研究算法”是合理的：配置、算法、环境、数据、评测边界清楚，关键数学与归一化有 fail-closed 保护，且没有旧 orchestrator/门禁/并行实现。最大的结构性问题是历史 `gate5b` 命名和两个超大模块；这属于可渐进整理的技术债。真实 `verl@9cd40aa` / GPU 正确性未在本文件验证，当前未验证边界与已知待修项见 `DESIGN_v2.md` §5。
