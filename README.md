# AsyncMCP-RL-v2

多轮有状态 MCP 工具智能体 RL（`Qwen3-4B-Instruct-2507` + `verl@9cd40aa` v1 + Ray + TransferQueue + `OpenEnv@be4c714` AWM-1K）。

- 目标、核心思想与硬约束：[PROTOCOL.md](PROTOCOL.md)
- verl 修改 / RL 算法 / 工程实现与版本记录：[DESIGN_v1.md](DESIGN_v1.md)
- 待拍板事项：[DECISIONS.md](DECISIONS.md)

## 目录
- `configs/`：`base.yaml` + `hardware/autodl_4x4090.yaml` + `arms/{arm0_sft,arm0_rl,arm1_dapo,arm2a_sfc,arm2b_rsc}.yaml` + `eval/{awm_unseen,bfcl_v4}.yaml`；运行时按 `base <- hardware <- arm <- overrides` 用 OmegaConf 组合。
- `src/gate5b/`：agent loop、共享 prompt/schema、reward、advantage、RSC loss 钩子、boundary/pool 构建、Arm0 SFT 构建、统计、telemetry、runner。
- `scripts/`：`train_verl.py`（训练主入口）、`eval_base_awm_unseen.py`、`eval_base_bfcl.py`、`build_arm0_sft_dataset.py`、`train_arm0_sft.py`、`export_arm0_messages.py`、`build_prod_pool_2000.py`、`merge_pool_outcomes.py`、`awm_env_server.py`、`bootstrap_repro_env.py`、`validate_verl_patch.py`、`audit_tool_schema_lengths.py`。
- `patches/verl_9cd40aa_gate5b.patch`：对 verl@9cd40aa 的最小修改。
- `runs/<run_id>/manifest.json`：统一记录 resolved config、git SHA、数据 SHA256、关键参数与日志路径。

## 快速使用
```bash
# 1) 准备/校验环境
python scripts/bootstrap_repro_env.py --print-install-commands
python scripts/validate_verl_patch.py --verl-dir <verl@9cd40aa>

# 2) 启动 verl 训练（arm/hardware 一行切换；--dry-run 只组合配置与 manifest）
python scripts/train_verl.py --hardware autodl_4x4090 --arm arm2b_rsc \
  --verl-dir <verl@9cd40aa> --train-files runs/pool_prod_2000.jsonl \
  --val-files runs/awm_unseen_250.jsonl --out-dir runs/arm2b_80step --dry-run

# 3) Arm 0 SFT 数据与训练
python scripts/build_arm0_sft_dataset.py --trajectories <rollouts.jsonl> --out-dir runs/arm0_sft
python scripts/train_arm0_sft.py --config configs/arms/arm0_sft.yaml --dataset runs/arm0_sft/arm0_sft_train.jsonl

# 4) 评测
python scripts/eval_base_awm_unseen.py --config configs/eval/awm_unseen.yaml \
  --csv data/frozen/awm_unseen_250.csv --out-dir runs/base_awm
python scripts/eval_base_bfcl.py --config configs/eval/bfcl_v4.yaml --run-idx 1
```
