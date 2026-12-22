# AsyncMCP-RL-v2

多轮有状态 MCP 工具智能体 RL（`Qwen3-4B-Instruct-2507` + 内置 `verl@9cd40aa` v1 / Ray / TransferQueue + `OpenEnv@be4c714` AWM-1K）。

> **当前状态（2026-12-21，Phase 3 Round 6）**：
> - **GPU 已验证基线**（Colab 单卡 `1×A100-40GB/80GB`，均标注为单卡/preliminary，不混入 4×4090 主表）：Base `17.40%`、`S1` `19.20%`、`S2-Hybrid (S*)` `20.70%`（Wave 1A 干净重评 `19.90%`）、旧 Arm A/B 80-step（干净重评 `25.10% / 26.60%`）、Wave 1B `S0/S1/S2` 50-step `sync`（`24.40% / 25.30% / 24.70%`，`S*-Valid` 口径 `S0 vs S* +2.30pp p=0.0066, n=827`）。
> - **Round 4–6 算法与工程修复（CPU 离线验证，无新 GPU 结果）**：TACA v3（M1–M6）+ D-Minimal（6 文件 `verl/` 锁于 `environment.lock`）+ Round 5–6 缺陷修复（胜轨 `hard/exec` 降权 `pass_recovered_err` + `hi_m=1.0`、4-GPU `dp_size` 写入与步级除以 `dp_size`、`--verl-dir ./verl` 绝对路径解析、`arm1_dapo.yaml` / `arm_no_rsc.yaml` 无混杂默认与 `--dry-run` `rollout_correction` fail-closed、缺失 `d_kl`/`head_mass` 输出 `None`、`version_span` 命名澄清与 TACA v3 字段补齐、`gate5b_adv_est` 拒 `bool`、早返 clamp 与 manifest hardware 摘要）；单测 **150/150 PASS**；`bootstrap_repro_env.py --ensure-verl-readonly` **6/6 ok**；Wave 1B 离线复算 **ALL_OK**（胜轨错误轮 `w>1.0` 归零 `0/0/0`）。
> - **待上机（GPU `[待实测]`）**：本机无 GPU，无 4×4090 / 4×32GB 授权实机。TACA v3、D-Minimal `no_rsc` 与公平 DAPO vs V3 对比矩阵均待上机实测。

## 文档地图

- [PROTOCOL.md](PROTOCOL.md) — 硬底线、默认方案与评测口径
- [HANDOFF.md](HANDOFF.md) — 当前真实状态、已验证/待验证清单与下一入口
- [DESIGN_v2.md](DESIGN_v2.md) — 当前架构、TACA v3 / D-Minimal 规范、Arm 矩阵与 `verl/` 6 文件改动
- [DECISIONS.md](DECISIONS.md) — 活跃决策表（`DEC-001`–`DEC-040`）
- [TUNING_AND_PITFALLS.md](TUNING_AND_PITFALLS.md) — 有效工程调优经验与踩坑实录
- [STRUCTURE.md](STRUCTURE.md) — 目录结构与模块职责
- [docs/archive/INDEX.md](docs/archive/INDEX.md) — 完整历史文档与快照归档（保留原文）

## 目录概览

- `configs/`：`base.yaml` + `hardware/{autodl_4x4090,autodl_4x32g,colab_1x_a100_80g,colab_1x_l4}.yaml` + `arms/{arm0_sft,arm0_rl,arm1_dapo,arm2a_sfc,arm2b_rsc,arm_no_rsc}.yaml` + `eval/{awm_unseen,bfcl_v4}.yaml`；运行时按 `base <- hardware <- arm <- overrides` 组合。
- `src/gate5b/`：agent loop、prompt/schema、`tool_env.py`（stdlib-only + 端口 TOCTOU 保护）、reward、advantage（`gvpo_taca` / TACA v3 / `group_centered`）、`rsc_tis.py`（RSC/TIS/SFC/分桶诊断）、`register.py`、runner 与 manifest。
- `scripts/`：`train_verl.py`、`summarize_run.py`（含 Kish ESS 分桶汇总）、`eval_base_awm_unseen.py`、`eval_base_bfcl.py`、`build_arm0_sft_dataset.py`、`train_arm0_sft.py`、`awm_env_server.py`、`bootstrap_repro_env.py`、`watch_run.py` 等。
- `verl/`：内置 pinned verl 源码（baseline `verl@9cd40aa` + 6 文件插件钩子，哈希锁于 `environment.lock`）。
- `data/frozen/`：只读冻结数据（SHA 见 `data/frozen/EXPECTED_SHA256.txt`）。
- `docs/archive/`：历史报告、旧设计快照与精简前完整主文档原文。

## 环境准备

```bash
git clone https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git AsyncMCP-RL-v2
cd AsyncMCP-RL-v2
python scripts/bootstrap_repro_env.py --ensure-verl-readonly   # 校验内置 verl/ 6 文件 hash
python scripts/bootstrap_repro_env.py --ensure-openenv-readonly "$HOME/OpenEnv-pinned"
python scripts/bootstrap_repro_env.py --print-install-commands > /tmp/install_env.sh
bash /tmp/install_env.sh   # 创建 gate5b-verl / gate5b-openenv / gate5b-bfcl
```

Windows 仅做 CPU/静态检查；训练与真实评测在 Linux（Colab / AutoDL）执行。

## 快速开始（无混杂示例命令）

```bash
# 1) DAPO Clip-Higher + SC 基线（arm1_dapo.yaml 已显式关闭旧 TACA 惩罚）
python scripts/train_verl.py --hardware autodl_4x4090 --arm arm1_dapo \
  --verl-dir ./verl --train-files runs/pool_frontier_1200/pool_frontier_1200.jsonl \
  --val-files runs/awm_unseen_250.jsonl --out-dir runs/dapo_sc_80 --dry-run

# 2) 真 Vanilla DAPO（arm_no_rsc.yaml 已显式清零旧 TACA 开关；无 actor_metrics.jsonl，须读 verl_run.log + trajectories.jsonl）
python scripts/train_verl.py --hardware autodl_4x4090 --arm arm_no_rsc \
  --verl-dir ./verl --train-files runs/pool_frontier_1200/pool_frontier_1200.jsonl \
  --val-files runs/awm_unseen_250.jsonl --out-dir runs/dapo_vanilla_80 --dry-run \
  --override actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=ppo_clip \
  --override actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is=null \
  --override actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold=null

# 3) TACA v3 主配置（RSC+TIS + 显式关闭旧开关 + 预注册 PRIMARY 2.5/0.70）
python scripts/train_verl.py --hardware autodl_4x32g --arm arm2b_rsc \
  --verl-dir ./verl --train-files runs/pool_frontier_1200/pool_frontier_1200.jsonl \
  --val-files runs/awm_unseen_250.jsonl --out-dir runs/v3_rsc_80 --dry-run \
  --override gate5b.c_hard=0.0 --override gate5b.b_exec_enabled=false --override gate5b.b_max=0.0 \
  --override gate5b.taca_v3_strength=2.5 --override gate5b.taca_v3_text_weight=0.70

# 4) 汇总运行证据（actor_by_version_span/staleness 仅适用于 score_centering=true 臂；arm_no_rsc 请读 verl_run.log + trajectories.jsonl）
python scripts/summarize_run.py --run-dir runs/v3_rsc_80
```

## 常用存储与 Drive 约定

- Base 模型：`Qwen/Qwen3-4B-Instruct-2507`（优先级见 `runner_runtime.resolve_model_path_info`）；锁定 RL 起点 `S*`：`runs/arm0_sft_s2/model/merged/`（不入库，持久备份在 Google Drive `/content/drive/MyDrive/AsyncMCP-RL/runs/`）。
- AutoDL 无法直接挂载 Drive，请将权重与 `awm_data` 置于持久盘（如 `/root/autodl-tmp/`），通过 `GATE5B_MODEL_PATH` 或 `--model-path` 显式传入。
- 常用环境变量：`VERL_DIR` / `GATE5B_VERL_DIR`、`GATE5B_MODEL_PATH`、`GATE5B_SHM_DIR`、`GATE5B_AWM_SERVER_URL`（默认 `http://127.0.0.1:18900`）、`GATE5B_EVIDENCE_DIR`、`OPENENV_DIR`、`AWM_DATA_DIR`、`WORK_ROOT`。
