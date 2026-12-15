# Handoff

1. 读 `PROTOCOL.md`（目标与核心约束）、`DESIGN_v2.md`（当前设计 / 实验矩阵 / 真实配置与边界）、`DECISIONS.md`；`DESIGN_v1.md` 与 `SFT_RL_DESIGN_v1.md` 为冻结历史快照，不再作为当前事实依据。
2. 训练配置按 `configs/base.yaml <- hardware <- arms` 分层组合；主入口 `scripts/train_verl.py`，每次运行写入 `runs/<run_id>/manifest.json`。主矩阵 Arm 1/2a/2b 由 config `gate5b.init_model_path=runs/arm0_sft/model/merged` 绑定 Arm0 SFT merged（目录缺失在 compose 阶段 fail-closed；`--model-path` / `--override actor_rollout_ref.model.path` 优先）；Arm0-RL 为 `null`，从 Base W0 起步；RL seed 由 root seed 单源解析，`--override seed=...` 生效并记录在 manifest `key_params.seeds`。
3. 旧的门禁、Stage A/B、测试与历史文档已删除；不要重新引入静态门禁、env 超参链、平行 loss 实现或假工具/假 verified 数据。
4. 代码/verl/OpenEnv 拉取方式、三隔离 venv、模型与数据存储路径、Google Drive 上传/下载（Colab / AutoDL）见 `README.md` 的「拉取与环境准备」「模型与数据存储」「Google Drive 上传 / 下载」。
5. 待用户拍板项见 `DECISIONS.md`；实际预算、训练/评测 `r_task` 差异及真实 verl/GPU 未验证边界见 `DESIGN_v2.md`。
