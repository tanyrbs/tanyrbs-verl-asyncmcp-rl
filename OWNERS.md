# Ownership

- Code/config/scripts: `src/`, `scripts/`, `configs/`; verl pinned repo: `https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git` (pin in `environment.lock`)
- Core docs: `PROTOCOL.md`, `README.md`, `DECISIONS.md`, `HANDOFF.md`, `DESIGN_v1.md` (each new topic revision creates `DESIGN_v2.md`, ... preserving older versions)
- `data/frozen/` and `environment.lock`: pinned inputs; do not rewrite frozen CSVs.
- One fact in one place: run config/SHA/metrics live in `runs/<run_id>/manifest.json`.
