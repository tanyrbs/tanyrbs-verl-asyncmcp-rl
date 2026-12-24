# Agent rules (AsyncMCP-RL-v2)

- Read `HANDOFF.md`, `PROTOCOL.md`, `DECISIONS.md`, and `DESIGN_v2.md` for current context.
- Keep a clean first-class `verl` plugin architecture (`@register_policy_loss` + `@register_adv_est` + cleanly scoped `verl/` integration); `environment.lock` serves as a reproducible snapshot record, not a rigid file-count or config lock.
- Do not add static gates, Stage A/B frameworks, permanent `tests/` archives, static YAML contracts, env-var hyperparameter chains, or synthetic data.
- Hyperparameters are flexible config/CLI overrides recorded in `runs/<run_id>/manifest.json`.
- Experiment routing (model scale, step budgets, arm ordering, hardware/memory settings, and algorithmic extensions) is evidence-driven from real probe/pilot data rather than rigid doc defaults.
- Do not claim GPU results from CPU mocks/static checks.
- Keep `data/frozen/` read-only so evaluation splits stay clean.
