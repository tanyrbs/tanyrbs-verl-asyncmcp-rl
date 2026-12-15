# Handoff

1. 读 `PROTOCOL.md`（目标与核心约束）、`DESIGN_v2.md`（当前设计 / 实验矩阵 / 真实配置与边界）、`DECISIONS.md`；`DESIGN_v1.md` 与 `SFT_RL_DESIGN_v1.md` 为冻结历史快照，不再作为当前事实依据。
2. 训练配置按 `configs/base.yaml <- hardware <- arms` 分层组合；主入口 `scripts/train_verl.py`，每次运行写入 `runs/<run_id>/manifest.json`。主矩阵 Arm 1/2a/2b 由 config `gate5b.init_model_path=runs/arm0_sft/model/merged` 绑定 Arm0 SFT merged（目录缺失在 compose 阶段 fail-closed；`--model-path` / `--override actor_rollout_ref.model.path` 优先）；Arm0-RL 为 `null`，从 Base W0 起步；RL seed 由 root seed 单源解析，`--override seed=...` 生效并记录在 manifest `key_params.seeds`。
3. 旧的门禁、Stage A/B、测试与历史文档已删除；不要重新引入静态门禁、env 超参链、平行 loss 实现或假工具/假 verified 数据。
4. 仓库为**单仓库**：`https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git`（public）；仓库根是项目代码，`verl/` 是内置固定的 verl 源码（baseline `verl@9cd40aa` + 5 文件插件 hooks，随项目一起 commit/push）。拉取一次 `git clone https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git` 即可；训练 `--verl-dir ./verl`；不再有 patch 文件或第二个 verl 仓库。三隔离 venv、模型/数据存储路径、Google Drive 上传/下载见 `README.md`。
5. 验证/进度事实：已完成 M1（文档/矩阵）、M2（config 单源/seed/投影/init_model/manifest）、M3（命名映射，改名暂缓）、M4（runner 拆分）、M5（p0 契约拆分 + lazy init）、M6（`rsc_tis` 归一化/指标聚合/topk/gbi fail-closed）、M7a（agent loop response 预算/截断）、M9a（Arm0 SFT assistant-only label fail-closed）。`verl/` 是在真实干净 `verl@9cd40aa` checkout 上通过 preimage + `git apply --check` 后固化的源码快照。
6. 仍未验证：真实 GPU 1-step/80-step、真实 OpenEnv/vLLM 评测、真实 Qwen3 tokenizer 的 M9a 检查；M6 的 vLLM rank-64 `-inf` 与 `global_batch_info` 四键真实填充待 1-step 验证。待用户拍板：Arm1 `rollout_is/threshold` 语义、评测 `r_task` 0/1 与训练 ±1/±0.5 口径统一。后续队列：M7b、M8、M9b、M10（M3a/b/c 改名暂缓）。
