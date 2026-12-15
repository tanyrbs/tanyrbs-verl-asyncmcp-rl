# Handoff

1. 读 `PROTOCOL.md`（目标与核心约束）、`DESIGN_v1.md`（verl 修改 / RL 算法 / 工程实现与版本记录）、`DECISIONS.md`。
2. 训练配置按 `configs/base.yaml <- hardware <- arms` 分层组合；主入口 `scripts/train_verl.py`，每次运行写入 `runs/<run_id>/manifest.json`。
3. 旧的门禁、Stage A/B、测试与历史文档已删除；不要重新引入静态门禁、env 超参链、平行 loss 实现或假工具/假 verified 数据。
4. 待用户拍板项见 `DECISIONS.md`。
