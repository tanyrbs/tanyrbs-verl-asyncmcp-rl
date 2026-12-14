# CHANGESET-<id>

> 由 DS 填写；anti 只读这份清单 + 关键 diff/证据做决策。要求 ≤2 页、完整、可核验、不夸大。

## 0. 一句话

<这个改动做了什么，为什么>

## 1. 任务契约

- TASK: `docs/tasks/TASK-<id>.md`
- 验收标准：
  - [ ] ...
  - [ ] ...

## 2. 改动清单（完整）

| Path | Status | +/- | Purpose | Risk |
|---|---|---|---|---|
| `src/...` | added / modified / deleted | +N / -M | ... | low / med / high |

## 3. 关键 diff（只放 review 相关 hunk）

```diff
...
```

> 不超过 200 行；完整 diff 通过 `git diff` 或补丁文件路径给出。

## 4. 测试与证据

- 命令：
- 结果：
- 覆盖的边界：
- 日志/文件路径：
- sha256 / 指标：

## 5. 未改动 / 越界检查

- 未改动的目录：
- 是否触碰 anti lane：no
- 是否触碰 frozen data：no
- 是否改动 `environment.lock` 锁定项：no

## 6. 风险与回滚

- 已知风险：
- 未覆盖：
- 回滚步骤：

## 7. 待决问题

- ...

## 8. 复现步骤

1. ...
2. ...
