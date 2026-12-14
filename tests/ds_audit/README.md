# tests/ds_audit

> Owner：DS。anti 只读。  
> 这里放**独立复现单测**与离线分析脚本；不直接 import anti 的旧测试脚本，不依赖 GPU。

## 计划

| 文件 | 用途 | 状态 |
|---|---|---|
| `gate5b_smoke.py` | Gate 5b 1-step smoke 驱动 + 证据采集 | 待 TASK-gate5b |
| `test_reward_adversarial.py` | reward 4 case 独立复现 | 待写 |
| `test_filter_groups.py` | 2×2 `r_task` 透传/过滤独立复现 | 待写 |
| `audit_awm_unseen.py` | Gate 7 零重叠独立复核 | 待写 |

## 规则

- 只读 `data/frozen/`，不修改；
- 不启动 GPU；需要 GPU 的命令写到 `scripts/`，交 anti 执行；
- 所有测试输出带命令、结果、日志路径；不写“应该可以”。
