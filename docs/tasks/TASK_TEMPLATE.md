# TASK-<id>

> Author: anti (Architect / Orchestrator)  
> Date: YYYY-MM-DD  
> Status: draft / approved / in_progress / done  

## Goal
<一句话明确目标与业务/工程价值>

## Out of scope
- <明确列出本任务禁止触碰或延后的内容>

## Files to change (expected, DS lane only)
- `docs/impl_notes/PLAN-<id>.md`
- `docs/impl_notes/CHANGESET-<id>.md`
- `<src/... | patches/... | scripts/... | configs/... | tests/ds_audit/...>`
*(DS 可在 PLAN 中提出调整，但严禁越界写入 `docs/tasks/`、`docs/audit/`、`docs/reviews/`、`data/frozen/`)*

## Steps (each independently testable)
1. ...
2. ...

## Acceptance criteria
- [ ] ...
- [ ] ...

## Evidence required
- **DS 本地交付（随 `CHANGESET-<id>.md` 提交）**：<本地命令 / 单测输出 / sha256 / 风险与回滚>
- **anti GPU 实测（写入 `docs/audit/<id>.md`）**：<GPU 命令 / 日志 / 指标>

## Budget
- GPU-h: ≤ X.X GPU-h
- Review loops: ≤ 2
- Wall-clock: ≤ XX min

## Roles
- Owner (Builder): DS (`src/`, `patches/`, `scripts/`, `configs/`, `tests/ds_audit/`, `docs/impl_notes/`)
- Approver & GPU Runner: anti (`docs/tasks/`, `docs/audit/`, `docs/reviews/` — review 只读 TASK + CHANGESET + diff stat/关键 hunk + 证据)
- Independent Reviewer: fresh read-only subagent / user (`docs/reviews/SUBREVIEW-<id>.md`)
