# Agent rules (AsyncMCP-RL-v2)

- Read `HANDOFF.md`, `PROTOCOL.md`, `DECISIONS.md`, and `DESIGN_v2.md` first.
- Keep only the core ideas and clean first-class `verl` plugin architecture
  (`@register_policy_loss` + `@register_adv_est` + SHA256-locked `verl/` files
  in `environment.lock`). Do not add static gates, Stage A/B frameworks,
  permanent `tests/` archives, static YAML contracts, env-var hyperparameter
  chains, ad-hoc unvalidated loss forks, or synthetic data.
- Hyperparameters are config/CLI overrides recorded in
  `runs/<run_id>/manifest.json`.
- Experiment routing (step budgets, arm ordering, hardware/memory settings, and
  optional engineering work) is evidence-driven from real Step 0 / pilot data;
  do not treat doc defaults as rigid route locks when data says otherwise.
- Do not claim GPU results from CPU mocks/static checks.
- `data/frozen/` is read-only.
