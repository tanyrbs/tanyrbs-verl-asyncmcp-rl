# Agent rules (AsyncMCP-RL-v2)

- Read `PROTOCOL.md`, `DESIGN_v1.md`, `DECISIONS.md` first.
- Keep only the core ideas and verl mainline + engineering implementation.
  Do not add gates, Stage A/B, test archives, static YAML contracts, env-var
  hyperparameter chains, parallel loss implementations, or synthetic data.
- Hyperparameters are config/CLI overrides recorded in
  `runs/<run_id>/manifest.json`.
- Do not claim GPU results from CPU mocks/static checks.
- `data/frozen/` is read-only.
