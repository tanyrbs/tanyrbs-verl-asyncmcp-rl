#!/usr/bin/env python3
"""Merge POOL-PROD-2000 screening candidates with K=4 rollout outcomes.

Produces the ``outcomes.jsonl`` consumed by
``gate5b.pool_builder.build_from_outcomes``.  Supports either:

- per-rollout rows: ``{"prompt_id": ..., "run_idx": 0..3, "r_task": 1.0,
  "is_infra_5xx": false}`` (four rows per prompt), or
- aggregate rows: ``{"prompt_id": ..., "pass_count": 2, "k_rollouts": 4}``
  (also accepts ``candidate_class``/``is_infra_5xx``).

Every candidate metadata field is joined from ``candidates.jsonl`` so the
frozen pool carries complete task/schema/boundary provenance.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no} is not a JSON object")
            rows.append(obj)
    return rows


def merge_candidates_and_rollouts(
    candidates: list[dict[str, Any]],
    rollouts: list[dict[str, Any]],
    *,
    k_rollouts: int = 4,
) -> list[dict[str, Any]]:
    by_prompt = {str(row["prompt_id"]): row for row in candidates}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    aggregates: dict[str, dict[str, Any]] = {}
    for row in rollouts:
        pid = str(row.get("prompt_id", "") or "")
        if not pid:
            raise ValueError("rollout row missing prompt_id")
        if pid not in by_prompt:
            raise ValueError(f"rollout prompt_id not in candidates: {pid}")
        if "run_idx" in row or ("r_task" in row and "pass_count" not in row):
            grouped[pid].append(row)
        else:
            aggregates[pid] = row
    prompt_ids = sorted(set(grouped) | set(aggregates))
    if not prompt_ids:
        raise ValueError("no rollout outcomes supplied")
    outcomes: list[dict[str, Any]] = []
    for pid in prompt_ids:
        cand = by_prompt[pid]
        base = {
            "prompt_id": pid,
            "scenario": cand.get("scenario"),
            "task_idx": cand.get("task_idx"),
            "task": cand.get("task"),
            "schema_sig": cand.get("schema_sig"),
            "num_tables": cand.get("num_tables"),
            "num_tools": cand.get("num_tools"),
            "boundary_mode": cand.get("boundary_mode", "normal"),
            "boundary_subclass": cand.get("boundary_subclass"),
            "boundary_spec": cand.get("boundary_spec") or {},
            "bucket": cand.get("bucket"),
            "extra_info": cand.get("extra_info") or {},
            "k_rollouts": int(k_rollouts),
        }
        if pid in aggregates:
            agg = aggregates[pid]
            merged = {**base, **agg}
            merged["k_rollouts"] = int(agg.get("k_rollouts", k_rollouts))
            if merged["k_rollouts"] != k_rollouts:
                raise ValueError(f"{pid}: k_rollouts={merged['k_rollouts']} != locked {k_rollouts}")
            outcomes.append(merged)
            continue
        rows = sorted(grouped[pid], key=lambda r: int(r.get("run_idx", 0) or 0))
        if len(rows) != k_rollouts:
            raise ValueError(f"{pid}: got {len(rows)} rollout rows, expected K={k_rollouts}")
        infra = any(bool(r.get("is_infra_5xx", False)) for r in rows)
        if infra:
            outcomes.append({**base, "candidate_class": "dropped_5xx", "is_infra_5xx": True, "pass_count": None})
            continue
        pass_count = 0
        for r in rows:
            raw = r.get("r_task")
            if raw is None or isinstance(raw, bool):
                raise ValueError(f"{pid}: rollout missing numeric r_task")
            try:
                val = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{pid}: invalid r_task={raw!r}") from exc
            if val > 0.0:
                pass_count += 1
        cls = "all_pass" if pass_count == k_rollouts else ("all_fail" if pass_count == 0 else "mixed")
        outcomes.append({**base, "pass_count": pass_count, "candidate_class": cls})
    return outcomes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k-rollouts", type=int, default=4)
    args = ap.parse_args(argv)
    candidates = _read_jsonl(args.candidates)
    rollouts = _read_jsonl(args.rollouts)
    outcomes = merge_candidates_and_rollouts(candidates, rollouts, k_rollouts=int(args.k_rollouts))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for row in outcomes:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"ok": True, "candidates": len(candidates), "rollout_rows": len(rollouts), "outcomes": len(outcomes), "out": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
