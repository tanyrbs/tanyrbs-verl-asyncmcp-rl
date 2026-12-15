#!/usr/bin/env python3
"""Merge POOL-PROD-2000 screening candidates with K=4 rollout outcomes.

Produces the ``outcomes.jsonl`` consumed by
``gate5b.pool_builder.build_from_outcomes``.  Supports either:

- per-rollout rows: ``{"prompt_id": ..., "run_idx": 0..3, "r_task": 1.0,
  "is_infra_5xx": false}`` (four rows per prompt), or
- aggregate rows: ``{"prompt_id": ..., "pass_count": 2, "k_rollouts": 4}``
  (also accepts ``candidate_class``/``is_infra_5xx``/``infra_5xx``).

Every candidate metadata field is preserved from ``candidates.jsonl`` so the
frozen pool carries complete task/schema/boundary provenance.  Candidate
identity fields are authoritative and outcome rows may not overwrite them.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

_IDENTITY_KEYS = (
    "prompt_id",
    "scenario",
    "task_idx",
    "task",
    "original_task",
    "schema_sig",
    "num_tables",
    "num_tools",
    "boundary_mode",
    "boundary_subclass",
    "boundary_spec",
    "bucket",
    "extra_info",
    "generation_seed",
    "base_scenario",
    "base_task_idx",
    "original_num_tools",
    "track",
    "source_csv_sha256",
)
_K_KEYS = ("k_rollouts", "k4_total", "screen_valid", "total_rollouts")
_PASS_KEYS = ("pass_count", "k4_pass", "screen_pass")
_INFRA_KEYS = ("is_infra_5xx", "infra_5xx")
_FROZEN_DIR = (REPO_ROOT / "data" / "frozen").resolve()


def _strict_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text and (text.isdigit() or (text[0] in "+-" and text[1:].isdigit())):
            return int(text)
    return None


def _assert_not_frozen_output(path: Path) -> None:
    try:
        path.resolve().relative_to(_FROZEN_DIR)
    except ValueError:
        return
    raise ValueError(f"refusing to write output inside frozen data directory: {path.resolve()}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no} is not a JSON object")
            rows.append(obj)
    return rows


def _check_identity(pid: str, cand: dict[str, Any], row: dict[str, Any], where: str) -> None:
    for key in _IDENTITY_KEYS:
        if key not in row or row.get(key) is None:
            continue
        val = row.get(key)
        cand_val = cand.get(key)
        if key == "task_idx":
            val_i = _strict_int(val)
            cand_i = _strict_int(cand_val)
            if val_i is None or cand_i is None or val_i != cand_i:
                raise ValueError(
                    f"{pid}: {where} task_idx={val!r} conflicts with candidate {cand_val!r}"
                )
        elif val != cand_val:
            raise ValueError(
                f"{pid}: {where} {key}={val!r} conflicts with candidate {cand_val!r}"
            )


def _validate_k(row: dict[str, Any], k_rollouts: int, pid: str, where: str) -> None:
    for key in _K_KEYS:
        if key not in row or row.get(key) is None:
            continue
        val = _strict_int(row.get(key))
        if val is None:
            raise ValueError(f"{pid}: {where} invalid {key}={row.get(key)!r}")
        if val != k_rollouts:
            raise ValueError(f"{pid}: {where} {key}={val} != locked K={k_rollouts}")


def _validate_pass_aliases(row: dict[str, Any], k_rollouts: int, pid: str, where: str) -> int | None:
    values: list[int] = []
    for key in _PASS_KEYS:
        if key not in row or row.get(key) is None:
            continue
        val = _strict_int(row.get(key))
        if val is None or not (0 <= val <= k_rollouts):
            raise ValueError(f"{pid}: {where} invalid {key}={row.get(key)!r}")
        values.append(val)
    if len(set(values)) > 1:
        raise ValueError(f"{pid}: {where} conflicting pass_count aliases: {values!r}")
    return values[0] if values else None


def _row_is_infra(row: dict[str, Any], pid: str, where: str) -> bool:
    infra = False
    for key in _INFRA_KEYS:
        if key not in row:
            continue
        val = row.get(key)
        if not isinstance(val, bool):
            raise ValueError(f"{pid}: {where} {key} must be bool, got {val!r}")
        infra = infra or val
    return infra


def merge_candidates_and_rollouts(
    candidates: list[dict[str, Any]],
    rollouts: list[dict[str, Any]],
    *,
    k_rollouts: int = 4,
) -> list[dict[str, Any]]:
    k = _strict_int(k_rollouts)
    if k is None or k <= 0:
        raise ValueError(f"k_rollouts must be a positive integer, got {k_rollouts!r}")
    by_prompt: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(candidates):
        if not isinstance(row, dict):
            raise ValueError(f"candidate[{idx}] must be a JSON object")
        pid = str(row.get("prompt_id", "") or "")
        if not pid:
            raise ValueError(f"candidate[{idx}] missing prompt_id")
        if pid in by_prompt:
            raise ValueError(f"duplicate candidate prompt_id: {pid}")
        by_prompt[pid] = row
    if not by_prompt:
        raise ValueError("no candidates supplied")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    aggregates: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(rollouts):
        if not isinstance(row, dict):
            raise ValueError(f"rollout[{idx}] must be a JSON object")
        pid = str(row.get("prompt_id", "") or "")
        if not pid:
            raise ValueError(f"rollout[{idx}] missing prompt_id")
        if pid not in by_prompt:
            raise ValueError(f"rollout prompt_id not in candidates: {pid}")
        if "run_idx" in row:
            if "pass_count" in row or "candidate_class" in row:
                raise ValueError(f"{pid}: rollout row mixes per-rollout and aggregate fields")
            grouped[pid].append(row)
        elif "r_task" in row and "pass_count" not in row and "candidate_class" not in row:
            grouped[pid].append(row)
        else:
            if pid in aggregates:
                raise ValueError(f"{pid}: duplicate aggregate outcome row")
            if not any(
                key in row
                for key in (*_PASS_KEYS, "candidate_class", "candidate_status", "outcome", "status", *_INFRA_KEYS)
            ):
                raise ValueError(f"{pid}: aggregate outcome row has no classification/pass_count/infra fields")
            aggregates[pid] = row
    if not grouped and not aggregates:
        raise ValueError("no rollout outcomes supplied")
    both = sorted(set(grouped) & set(aggregates))
    if both:
        raise ValueError(f"prompt has both aggregate and per-rollout outcomes: {both[:5]}")
    missing = sorted(pid for pid in by_prompt if pid not in grouped and pid not in aggregates)
    if missing:
        raise ValueError(
            f"missing K={k} outcomes for {len(missing)} candidates: {missing[:5]}"
        )

    outcomes_by_pid: dict[str, dict[str, Any]] = {}
    for pid in sorted(by_prompt):
        cand = by_prompt[pid]
        if pid in aggregates:
            agg = aggregates[pid]
            _check_identity(pid, cand, agg, "aggregate")
            if not any(key in agg and agg.get(key) is not None for key in _K_KEYS):
                raise ValueError(f"{pid}: aggregate outcome missing k_rollouts")
            _validate_k(agg, k, pid, "aggregate")
            _validate_pass_aliases(agg, k, pid, "aggregate")
            _row_is_infra(agg, pid, "aggregate")
            outcome = copy.deepcopy(cand)
            for key, val in agg.items():
                if key in _IDENTITY_KEYS:
                    continue
                outcome[key] = copy.deepcopy(val)
            outcome["prompt_id"] = pid
            outcome["k_rollouts"] = k
            outcomes_by_pid[pid] = outcome
            continue

        rows = grouped[pid]
        if len(rows) != k:
            raise ValueError(f"{pid}: got {len(rows)} rollout rows, expected K={k}")
        seen_run_idx: set[int] = set()
        for r in rows:
            _check_identity(pid, cand, r, "rollout")
            _validate_k(r, k, pid, "rollout")
            if "run_idx" not in r:
                raise ValueError(f"{pid}: rollout row missing run_idx")
            run_idx = _strict_int(r.get("run_idx"))
            if run_idx is None or not (0 <= run_idx < k):
                raise ValueError(f"{pid}: invalid run_idx={r.get('run_idx')!r} (expected 0..{k - 1})")
            if run_idx in seen_run_idx:
                raise ValueError(f"{pid}: duplicate run_idx={run_idx}")
            seen_run_idx.add(run_idx)
        if seen_run_idx != set(range(k)):
            raise ValueError(f"{pid}: run_idx set={sorted(seen_run_idx)} != {list(range(k))}")
        infra = any(_row_is_infra(r, pid, "rollout") for r in rows)
        outcome = copy.deepcopy(cand)
        outcome["prompt_id"] = pid
        outcome["k_rollouts"] = k
        if infra:
            outcome.update(
                {"candidate_class": "dropped_5xx", "is_infra_5xx": True, "pass_count": None}
            )
        else:
            pass_count = 0
            for r in rows:
                raw = r.get("r_task")
                if raw is None or isinstance(raw, bool):
                    raise ValueError(f"{pid}: rollout missing numeric r_task")
                try:
                    val = float(raw)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{pid}: invalid r_task={raw!r}") from exc
                if not math.isfinite(val):
                    raise ValueError(f"{pid}: non-finite r_task={raw!r}")
                if val > 0.0:
                    pass_count += 1
            cls = "all_pass" if pass_count == k else ("all_fail" if pass_count == 0 else "mixed")
            outcome.update({"pass_count": pass_count, "candidate_class": cls})
        outcomes_by_pid[pid] = outcome
    return [outcomes_by_pid[pid] for pid in sorted(outcomes_by_pid)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k-rollouts", type=int, default=4)
    args = ap.parse_args(argv)
    candidates = _read_jsonl(args.candidates)
    rollouts = _read_jsonl(args.rollouts)
    _assert_not_frozen_output(args.out)
    outcomes = merge_candidates_and_rollouts(candidates, rollouts, k_rollouts=int(args.k_rollouts))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for row in outcomes:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"ok": True, "candidates": len(candidates), "rollout_rows": len(rollouts), "outcomes": len(outcomes), "out": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
