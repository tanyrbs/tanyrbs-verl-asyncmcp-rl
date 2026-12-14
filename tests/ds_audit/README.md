# tests/ds_audit

> Owner: DS. anti read-only.
> Independent reproduction unit tests and offline checks; no GPU required.

## 运行

```powershell
# Repo-root pytest.ini collects BOTH gate5b_smoke.py and test_*.py automatically:
python -m pytest tests/ds_audit/ -v
# or from repo root:
python -m pytest -q
```

`pytest.ini` sets `python_files = test_*.py gate5b_smoke.py` and `testpaths = tests/ds_audit`
so `gate5b_smoke.py` is included in default directory collection.

## 文件 / 计划

| 文件 | 用途 | 状态 |
|---|---|---|
| `gate5b_smoke.py` | Gate 5b 0 GPU-h smoke：配置红线/SHA256/GVPO-TACA/RSC+TIS/P0 契约/反假绿/AWM loop/Drive wrapper | active |
| `test_bf16_merge_ulp.py` | bf16 vs fp32 LoRA merge ULP 回归 | active |
| `test_reward_adversarial.py` | reward 4 case 独立复现 | 待写 |
| `test_filter_groups.py` | 2×2 `r_task` 透传/过滤独立复现 | 待写 |
| `audit_awm_unseen.py` | Gate 7 零重叠独立复现 | 待写 |

## 规则

- 只读 `data/frozen/`，不修改；
- 不启动 GPU；需要 GPU 的命令写进 `scripts/`，交 anti 执行；
- 所有测试输出带命令、结果、日志路径；不写“应该可以”。
