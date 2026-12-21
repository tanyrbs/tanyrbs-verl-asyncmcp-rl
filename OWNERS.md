# Ownership

- Code/config/scripts: `src/`, `scripts/`, `configs/`; verl pinned source: `verl/` (in-repo; baseline and 6-file hashes locked in `environment.lock`)
- Core docs: `PROTOCOL.md`, `README.md`, `HANDOFF.md`, `DESIGN_v2.md`, `DECISIONS.md`, `TUNING_AND_PITFALLS.md`, `STRUCTURE.md` (historical snapshots and full pre-Round-5 originals live under `docs/archive/`, indexed by `docs/archive/INDEX.md`)
- `data/frozen/` and `environment.lock`: pinned inputs; do not rewrite frozen CSVs.
- One fact in one place: run config/SHA/metrics live in `runs/<run_id>/manifest.json`.
