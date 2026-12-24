# 项目结构说明

> 更新日期：2026-12-23（Phase 3 Round 7：升级为 9 文件正规 `verl` 一等公民插件注册架构、拆分 `losses/` 与 `algorithms/` 核心子包、新增 `arm_gspo`/`arm2c_rsc_gspo`/`arm2d_rsc_cispo`）。
> 当前设计与配置规范见 [DESIGN_v2.md](DESIGN_v2.md)，历史文档与归档快照见 [docs/archive/INDEX.md](docs/archive/INDEX.md)。

## 目录结构

```text
.
├── AGENTS.md / OWNERS.md / PROTOCOL.md
├── README.md / HANDOFF.md / DESIGN_v2.md / DECISIONS.md
├── TUNING_AND_PITFALLS.md / STRUCTURE.md
├── environment.lock                             # 内置 verl/ 9 文件哈希与三 venv 版本锁
├── docs/archive/                                # 历史长文档、旧设计快照（含 pre-R5/pre-R7）与 INDEX.md
├── archive/reference/                           # 既有历史参考脚本与建议
├── data/frozen/                                 # 只读冻结 CSV 与 EXPECTED_SHA256.txt
├── verl/                                        # 内置 pinned verl 源码（baseline 9cd40aa + 9 文件正规插件集成）
├── configs/
│   ├── base.yaml
│   ├── hardware/{autodl_4x4090,autodl_4x32g,colab_1x_a100_80g,colab_1x_l4}.yaml
│   ├── arms/
│   │   ├── arm0_sft.yaml / arm0_rl.yaml
│   │   ├── arm1_dapo.yaml                       # DAPO Clip-Higher + SC（无混杂 group_centered）
│   │   ├── arm_no_rsc.yaml                      # 真 No-RSC / Vanilla DAPO（统一 actor_metrics 遥测）
│   │   ├── arm_gspo.yaml                        # 原生 verl 序列级 GSPO 基线（无混杂）
│   │   ├── arm2a_sfc.yaml                       # Support-Aligned Forward KL
│   │   ├── arm2b_rsc.yaml                       # Support-Aligned Token RSC+TIS
│   │   ├── arm2c_rsc_gspo.yaml                  # 一等公民注册 Turn-Level GSPO + LOO SC + TACA v3
│   │   └── arm2d_rsc_cispo.yaml                 # 一等公民注册 Turn-Level CISPO + LOO SC + TACA v3
│   ├── eval/{awm_unseen,bfcl_v4}.yaml
│   └── gate5b_agent_loop.yaml
├── src/gate5b/
│   ├── losses/                                  # [Round 7] 一等公民 @register_policy_loss 子包
│   │   ├── support_kl.py                        # fp32 闭式支持集 KL、SC 权重原语、向量化 inclusive/LOO 轮级比率
│   │   └── policy_losses.py                     # async_rsc_{tis,gspo,cispo} / async_sfc_kl / async_ppo_clip
│   ├── algorithms/                              # [Round 7] 独立算法子包（去耦旧 v1/v2）
│   │   └── taca_v3.py                           # 因果写历史 DAG (M1-M6) + 层次贝叶斯 + 盒约束水填充 + M5 ZV
│   ├── awm_agent_loop.py / awm_prompt.py        # 多轮 agent loop + 共享 prompt/schema
│   ├── env_adapter.py / tool_env.py             # OpenEnv 客户端 + stdlib-only 异步 ToolEnv / 端口锁
│   ├── reward.py / gvpo_taca.py                 # 确定性双轨奖励 + 优势入口/旧版兼容层
│   ├── rsc_tis.py / register.py                 # 统一 actor 遥测/分桶诊断/校验 + verl 双注册表注册与 turn_ids 构造
│   ├── boundary_gen.py / pool_builder.py        # Track B 边界生成与数据池构建
│   ├── arm0_sft.py                              # RFT/STaR SFT 数据管线
│   ├── stats.py / telemetry.py / evidence_collector.py
│   ├── runner.py / runner_runtime.py / runner_config.py / runner_manifest.py / runner_pool_export.py
│   └── p0_contracts.py / contract_core.py / topk_validation.py / topology_contracts.py / shm_contracts.py / trajectory_contracts.py / pool_validation.py
└── scripts/
    ├── train_verl.py                            # 训练主入口
    ├── summarize_run.py                         # 证据汇总（dp_size 归一化 + Kish ESS 分桶池化 + TACA v3 字段）
    ├── eval_base_awm_unseen.py / eval_base_bfcl.py
    ├── build_arm0_sft_dataset.py / train_arm0_sft.py / export_arm0_messages.py
    ├── build_prod_pool_2000.py / merge_pool_outcomes.py
    ├── run_screening_k4.py / run_teacher_thinking_rollouts.py
    ├── awm_env_server.py / bootstrap_repro_env.py / audit_tool_schema_lengths.py / watch_run.py
```

## 架构特点与边界

- **正规一等公民 `verl` 插件集成**：通过 `@register_policy_loss` 与 `@register_adv_est` 注册核心算法，9 个改动 `verl/` 文件随仓库统一版本管理并由 `environment.lock` SHA256 精确锁定（`bootstrap_repro_env.py --ensure-verl-readonly`）。
- **核心数学与工程解耦**：`src/gate5b/losses/` 与 `src/gate5b/algorithms/` 为纯 PyTorch、零 `ray` 强依赖的独立数学子包；`gvpo_taca.py` 与 `rsc_tis.py` 保留既有接口与旧证据完全兼容。
- **全臂统一可观测证据链**：`verl/workers/utils/losses.py` 对全部注册臂及 off-SC 基线（含 `arm_no_rsc`、`arm_gspo`）统一输出 `actor_metrics.jsonl`（含 `dp_size`、`global_step`、`version_span` 与 `traj_staleness` 分桶），`summarize_run.py` 统一池化汇总。
