# 项目结构说明

> 更新日期：2026-12-21（Phase 3 Round 5 文档重构与 6 文件 `verl/` 锁同步）。
> 当前设计与配置规范见 [DESIGN_v2.md](DESIGN_v2.md)，历史文档见 [docs/archive/INDEX.md](docs/archive/INDEX.md)。

## 目录结构

```text
.
├── AGENTS.md / OWNERS.md / PROTOCOL.md
├── README.md / HANDOFF.md / DESIGN_v2.md / DECISIONS.md
├── TUNING_AND_PITFALLS.md / STRUCTURE.md
├── environment.lock                             # 内置 verl/ 6 文件哈希与三 venv 版本锁
├── docs/archive/                                # 历史长文档、旧设计快照与精简前主文档原文 + INDEX.md
├── archive/reference/                           # 既有历史参考脚本与建议
├── data/frozen/                                 # 只读冻结 CSV 与 EXPECTED_SHA256.txt
├── verl/                                        # 内置 pinned verl 源码（baseline 9cd40aa + 6 文件钩子）
├── configs/
│   ├── base.yaml
│   ├── hardware/{autodl_4x4090,autodl_4x32g,colab_1x_a100_80g,colab_1x_l4}.yaml
│   ├── arms/{arm0_sft,arm0_rl,arm1_dapo,arm2a_sfc,arm2b_rsc,arm_no_rsc}.yaml
│   ├── eval/{awm_unseen,bfcl_v4}.yaml
│   └── gate5b_agent_loop.yaml
├── src/gate5b/
│   ├── awm_agent_loop.py / awm_prompt.py        # 多轮 agent loop + 共享 prompt/schema
│   ├── env_adapter.py / tool_env.py             # OpenEnv 客户端 + stdlib-only 异步 ToolEnv / 端口锁
│   ├── reward.py / gvpo_taca.py                 # 确定性双轨奖励 + GVPO-TACA / TACA v3 / group_centered
│   ├── rsc_tis.py / register.py                 # RSC/TIS/SFC loss hook + 分桶诊断 + verl 注册与校验
│   ├── boundary_gen.py / pool_builder.py        # Track B 边界生成与数据池构建
│   ├── arm0_sft.py                              # RFT/STaR SFT 数据管线
│   ├── stats.py / telemetry.py / evidence_collector.py
│   ├── runner.py / runner_runtime.py / runner_config.py / runner_manifest.py / runner_pool_export.py
│   └── p0_contracts.py / contract_core.py / topk_validation.py / topology_contracts.py / shm_contracts.py / trajectory_contracts.py / pool_validation.py
└── scripts/
    ├── train_verl.py                            # 训练主入口
    ├── summarize_run.py                         # 证据汇总（含 actor_by_version_span/staleness Kish 池化）
    ├── eval_base_awm_unseen.py / eval_base_bfcl.py
    ├── build_arm0_sft_dataset.py / train_arm0_sft.py / export_arm0_messages.py
    ├── build_prod_pool_2000.py / merge_pool_outcomes.py
    ├── run_screening_k4.py / run_teacher_thinking_rollouts.py
    ├── awm_env_server.py / bootstrap_repro_env.py / audit_tool_schema_lengths.py / watch_run.py
```

## 架构特点与边界

- **插件式 verl 主线**：不 fork 平行训练框架，6 个 `verl/` 钩子文件随仓库统一版本管理并由 `environment.lock` 校验（`bootstrap_repro_env.py --ensure-verl-readonly`）。
- **三层配置与校验**：`base <- hardware <- arm <- CLI overrides` 经 `runner_config.py` fail-closed 组合；`register.py` 与 `gvpo_taca.py` 同步拦截 TACA v3 / `zv` 与 legacy 开关冲突；运行参数统一落盘 `runs/<run_id>/manifest.json`。
- **可观测证据链**：`evidence_collector.py` 落盘 `_runtime_evidence/{trajectories,rewards,adv_hook,actor_metrics}.jsonl`；`summarize_run.py` 汇总为 `validation_summary.json`（含 `global_step` 段去重、Kish ESS 池化、`bucket_metrics_error_count`）。
- **已知结构债**：历史 `gate5b` 命名暂缓统一迁移（保持 schema/旧证据兼容）；`awm_agent_loop.py` 与 `gvpo_taca.py` 单文件体量较大，待 GPU 主结果稳定后再评估拆分。
