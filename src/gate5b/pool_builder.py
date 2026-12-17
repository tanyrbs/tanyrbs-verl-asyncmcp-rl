"""POOL-PROD-2000 builder: screening manifest + K=4 outcome -> frozen pool.

Two clean submodes (used by ``scripts/build_prod_pool_2000.py``):

1. ``emit_screening_candidates(out_dir, ...)``:
   Builds the stratified K=4 candidate screening manifest from the 6,104
   quarantined-clean training tasks plus balanced 3-subclass Track B boundary
   candidates, applying the length-aware tool bucket policy, and verifies zero
   overlap with ``POOL-AWM-UNSEEN-250``.

2. ``build_from_outcomes(outcomes_path, out_dir, ...)``:
   Consumes GPU K=4 screening outcomes, retains 100% of candidate outcomes in
   ``all_candidate_outcomes.jsonl`` (strict accounting), selects the frozen
   2,000-prompt production pool (15%-18% boundary, balanced 3 subclasses,
   mixed-only 0 < pass_count < 4, k_rollouts == 4), and fails closed on any
   pseudo-mixed, K drift, unseen overlap, or composition violation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .awm_prompt import DEFAULT_PROMPT_TOKEN_CAP_MARGIN, derive_prompt_token_cap
from .boundary_gen import (
    BOUNDARY_SEED,
    BOUNDARY_SUBCLASSES,
    DEFAULT_BOUNDARY_SHARE,
    EFFECTIVE_TRAIN_ROWS,
    QUARANTINED_TRAIN_COUNT,
    BoundaryGenError,
    assert_zero_unseen_overlap,
    balanced_subclass_counts,
    generate_boundary_candidates,
    load_clean_training_rows,
    normalize_task_text,
    overlap_summary,
    word_tokens_regex_alnum,
    word_tokens_whitespace,
    ngram_shingles,
)
from .env_adapter import FROZEN_DIR, QUARANTINED_TRAIN_TASKS, sha256_file
from .p0_contracts import validate_prod_pool_composition
from .telemetry import collect_git_provenance, verify_sha256_manifest, write_sha256_manifest

DEFAULT_K_ROLLOUTS = 4
DEFAULT_TARGET_POOL_SIZE = 2000
DEFAULT_SCREENING_MULTIPLIER = 1.5
BOUNDARY_SHARE_RANGE = (0.15, 0.18)
SUBCLASS_FRACTION_RANGE = (0.25, 0.42)
STD_MAX_NUM_TOOLS = 42
HEAVY_MAX_NUM_TOOLS = 72
MAX_PROMPT_LENGTH = 8192
MAX_MODEL_LEN = 24576
# Derived from configured prompt length minus safety margin (8192-256=7936).
DYNAMIC_PROMPT_TOKEN_CAP = derive_prompt_token_cap(
    MAX_PROMPT_LENGTH, margin=DEFAULT_PROMPT_TOKEN_CAP_MARGIN
)

BUCKET_STD = "bucket_std"
BUCKET_HEAVY = "bucket_heavy"


class PoolBuildError(RuntimeError):
    pass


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


def _assert_not_frozen_output(out_dir: str | Path) -> Path:
    out_path = Path(out_dir)
    resolved = out_path.resolve()
    try:
        resolved.relative_to(FROZEN_DIR.resolve())
    except ValueError:
        return out_path
    raise PoolBuildError(f"refusing to write output inside frozen data directory: {resolved}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def assign_bucket(num_tools: int, *, max_std: int = STD_MAX_NUM_TOOLS) -> str:
    return BUCKET_STD if int(num_tools) <= int(max_std) else BUCKET_HEAVY


def tool_bucket_policy(
    clean_rows: Sequence[Mapping[str, Any]],
    unseen_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Concrete production Cap / Bucketing Policy shared with length audit."""
    clean_tools = [int(r.get("num_tools") or 0) for r in clean_rows]
    clean_buckets = {
        BUCKET_STD: sum(1 for n in clean_tools if n <= STD_MAX_NUM_TOOLS),
        BUCKET_HEAVY: sum(1 for n in clean_tools if n > STD_MAX_NUM_TOOLS),
    }
    unseen_buckets = None
    unseen_heavy_fraction = None
    if unseen_rows is not None:
        unseen_tools = [int(r.get("num_tools") or 0) for r in unseen_rows]
        unseen_buckets = {
            BUCKET_STD: sum(1 for n in unseen_tools if n <= STD_MAX_NUM_TOOLS),
            BUCKET_HEAVY: sum(1 for n in unseen_tools if n > STD_MAX_NUM_TOOLS),
        }
        unseen_heavy_fraction = (
            unseen_buckets[BUCKET_HEAVY] / len(unseen_tools) if unseen_tools else 0.0
        )
    return {
        "mode": "length_aware_bucketing_plus_dynamic_prompt_token_cap",
        "max_prompt_length": MAX_PROMPT_LENGTH,
        "max_model_len": MAX_MODEL_LEN,
        "dynamic_prompt_token_cap": DYNAMIC_PROMPT_TOKEN_CAP,
        "max_num_tools_std": STD_MAX_NUM_TOOLS,
        "max_num_tools_heavy": HEAVY_MAX_NUM_TOOLS,
        "buckets": {
            BUCKET_STD: {
                "rule": f"num_tools <= {STD_MAX_NUM_TOOLS}",
                "clean_count": clean_buckets[BUCKET_STD],
                "clean_fraction": clean_buckets[BUCKET_STD] / len(clean_tools) if clean_tools else 0.0,
            },
            BUCKET_HEAVY: {
                "rule": f"num_tools > {STD_MAX_NUM_TOOLS} (up to {HEAVY_MAX_NUM_TOOLS})",
                "clean_count": clean_buckets[BUCKET_HEAVY],
                "clean_fraction": clean_buckets[BUCKET_HEAVY] / len(clean_tools) if clean_tools else 0.0,
            },
        },
        "never_silently_drop_heavy": True,
        "prompt_cap_action": (
            "assign deterministic bucket; apply deterministic schema compaction when rendered "
            f"prompt tokens exceed {DYNAMIC_PROMPT_TOKEN_CAP}; record any explicit too_long "
            "exclusions in manifest (never silent truncation/drop)"
        ),
        "unseen_bucket_counts": unseen_buckets,
        "unseen_heavy_fraction": unseen_heavy_fraction,
        "unseen_heavy_tasks": unseen_buckets[BUCKET_HEAVY] if unseen_buckets else None,
        "unseen_coverage_note": (
            "unseen 250 contains high-tool tasks (num_tools>42); training must retain bucket_heavy "
            "and must not apply the max_num_tools=42 hard cap globally."
            if unseen_buckets and unseen_buckets[BUCKET_HEAVY] > 0
            else "no unseen heavy tasks observed"
        ),
        "policy_version": "tool_bucket_policy_v1",
    }


# ---------------------------------------------------------------------------
# Screening candidate emission
# ---------------------------------------------------------------------------


def _select_normal_rows(
    clean_rows: Sequence[Mapping[str, Any]],
    count: int,
    *,
    seed: int,
    max_std: int = STD_MAX_NUM_TOOLS,
) -> list[dict[str, Any]]:
    count = int(count)
    if count < 0:
        raise PoolBuildError("normal candidate count must be >= 0")
    if count > len(clean_rows):
        raise PoolBuildError(f"requested {count} normal candidates > {len(clean_rows)} clean rows")
    std_rows = [dict(r) for r in clean_rows if int(r.get("num_tools") or 0) <= max_std]
    heavy_rows = [dict(r) for r in clean_rows if int(r.get("num_tools") or 0) > max_std]
    std_rows.sort(key=lambda r: (str(r.get("scenario", "")), int(r.get("task_idx", 0))))
    heavy_rows.sort(key=lambda r: (str(r.get("scenario", "")), int(r.get("task_idx", 0))))
    rng = random.Random(int(seed))
    rng.shuffle(std_rows)
    rng.shuffle(heavy_rows)
    # Proportional bucket allocation, ensuring both buckets when feasible.
    heavy_target = int(round(count * len(heavy_rows) / max(1, len(clean_rows))))
    if heavy_rows and count >= 2:
        heavy_target = min(len(heavy_rows), max(1, heavy_target))
    else:
        heavy_target = 0
    std_target = count - heavy_target
    if std_target > len(std_rows):
        # Rebalance into heavy bucket rather than silently dropping.
        extra = std_target - len(std_rows)
        std_target = len(std_rows)
        heavy_target = min(len(heavy_rows), heavy_target + extra)
    if heavy_target > len(heavy_rows):
        extra = heavy_target - len(heavy_rows)
        heavy_target = len(heavy_rows)
        std_target = min(len(std_rows), std_target + extra)
    if std_target + heavy_target != count:
        raise PoolBuildError(
            f"unable to allocate {count} normal candidates across buckets: "
            f"std={std_target}/{len(std_rows)} heavy={heavy_target}/{len(heavy_rows)}"
        )
    return std_rows[:std_target] + heavy_rows[:heavy_target]


def _make_normal_candidate(
    row: Mapping[str, Any],
    *,
    idx: int,
    seed: int,
    source_sha: str,
) -> dict[str, Any]:
    sc = str(row.get("scenario", ""))
    try:
        task_idx = int(row.get("task_idx", 0))
    except (TypeError, ValueError) as exc:
        raise PoolBuildError(f"invalid task_idx in row: {row!r}") from exc
    num_tools = int(row.get("num_tools") or 0)
    return {
        "prompt_id": f"scr_{int(seed)}_{idx:05d}_{sc}_{task_idx}_normal",
        "scenario": sc,
        "task_idx": task_idx,
        "base_scenario": sc,
        "base_task_idx": task_idx,
        "task": str(row.get("task", "")),
        "schema_sig": str(row.get("schema_sig", "")),
        "num_tables": int(row.get("num_tables") or 0),
        "num_tools": num_tools,
        "original_num_tools": num_tools,
        "boundary_mode": "normal",
        "boundary_subclass": None,
        "track": "A",
        "boundary_spec": None,
        "bucket": assign_bucket(num_tools),
        "generation_seed": int(seed),
        "source_csv_sha256": source_sha,
    }


def emit_screening_candidates(
    out_dir: str | Path,
    *,
    train_csv: str | Path | None = None,
    unseen_csv: str | Path | None = None,
    seed: int = BOUNDARY_SEED,
    target_pool_size: int = DEFAULT_TARGET_POOL_SIZE,
    boundary_share: float = DEFAULT_BOUNDARY_SHARE,
    screening_multiplier: float = DEFAULT_SCREENING_MULTIPLIER,
    max_num_tools_std: int = STD_MAX_NUM_TOOLS,
    verify_frozen_sha: bool = True,
    require_exact_counts: bool = True,
    k_rollouts: int = DEFAULT_K_ROLLOUTS,
) -> dict[str, Any]:
    if isinstance(k_rollouts, bool) or not isinstance(k_rollouts, int) or k_rollouts <= 0:
        raise PoolBuildError(f"k_rollouts must be a positive integer, got {k_rollouts!r}")
    kwargs: dict[str, Any] = {
        "verify_frozen_sha": verify_frozen_sha,
        "require_exact_counts": require_exact_counts,
    }
    if train_csv is not None:
        kwargs["train_csv"] = train_csv
    if unseen_csv is not None:
        kwargs["unseen_csv"] = unseen_csv
    clean_rows, quarantined, unseen_rows = load_clean_training_rows(**kwargs)
    if not (BOUNDARY_SHARE_RANGE[0] <= float(boundary_share) <= BOUNDARY_SHARE_RANGE[1]):
        raise PoolBuildError(
            f"boundary_share={boundary_share} outside locked range {BOUNDARY_SHARE_RANGE}"
        )
    if float(screening_multiplier) < 1.0:
        raise PoolBuildError("screening_multiplier must be >= 1.0")
    total_candidates = max(
        int(target_pool_size),
        int(round(int(target_pool_size) * float(screening_multiplier))),
    )
    boundary_count = int(round(total_candidates * float(boundary_share)))
    normal_count = total_candidates - boundary_count
    subclass_counts = balanced_subclass_counts(boundary_count, seed=seed)
    # Keep boundary count exactly coherent with balanced_subclass_counts.
    boundary_count = sum(subclass_counts.values())
    total_candidates = normal_count + boundary_count

    normal_rows = _select_normal_rows(clean_rows, normal_count, seed=seed, max_std=max_num_tools_std)
    train_path = Path(train_csv) if train_csv is not None else None
    source_sha = sha256_file(train_path) if train_path and train_path.exists() else ""
    if not source_sha:
        source_sha = sha256_file(FROZEN_DIR / "awm_train_candidates.csv")
    normal_candidates = [
        _make_normal_candidate(row, idx=i, seed=seed, source_sha=source_sha)
        for i, row in enumerate(normal_rows)
    ]
    normal_base_pairs = {
        (str(c["scenario"]), int(c["task_idx"])) for c in normal_candidates
    }
    boundary_base_pool = [
        r
        for r in clean_rows
        if (str(r.get("scenario", "")), int(r.get("task_idx", 0))) not in normal_base_pairs
    ]
    try:
        boundary_candidates = generate_boundary_candidates(
            boundary_base_pool,
            count=boundary_count,
            seed=seed,
            subclass_counts=subclass_counts,
            unseen_rows=unseen_rows,
        )
    except BoundaryGenError as exc:
        raise PoolBuildError(f"boundary candidate generation failed: {exc}") from exc
    for idx, cand in enumerate(boundary_candidates):
        cand = dict(cand)
        cand["prompt_id"] = (
            f"scr_{int(seed)}_bnd_{idx:05d}_{cand['scenario']}_{cand['task_idx']}_"
            f"{cand['boundary_mode']}"
        )
        cand["bucket"] = assign_bucket(int(cand.get("num_tools") or 0), max_std=max_num_tools_std)
        cand["source_csv_sha256"] = source_sha
        boundary_candidates[idx] = cand

    candidates = normal_candidates + boundary_candidates
    candidates.sort(key=lambda c: str(c["prompt_id"]))
    # Assert unique prompt ids, no cross-track (scenario, task_idx) reuse, and
    # no identical normalized task text across Track A / Track B.
    if len({c["prompt_id"] for c in candidates}) != len(candidates):
        raise PoolBuildError("duplicate prompt_id in screening candidates")
    all_base_pairs = [(str(c["scenario"]), int(c["task_idx"])) for c in candidates]
    if len(set(all_base_pairs)) != len(all_base_pairs):
        seen_pairs: dict[tuple[str, int], str] = {}
        for cand in candidates:
            key = (str(cand["scenario"]), int(cand["task_idx"]))
            if key in seen_pairs:
                raise PoolBuildError(
                    "cross-track duplicate (scenario, task_idx) in screening candidates: "
                    f"{key} ({seen_pairs[key]} vs {cand['prompt_id']})"
                )
            seen_pairs[key] = str(cand["prompt_id"])
    normal_texts = {normalize_task_text(c.get("task", "")) for c in normal_candidates}
    boundary_texts = {normalize_task_text(c.get("task", "")) for c in boundary_candidates}
    cross_text = sorted(t for t in (normal_texts & boundary_texts) if t)
    if cross_text:
        raise PoolBuildError(
            "cross-track identical task text in screening candidates: "
            f"count={len(cross_text)} sample={cross_text[:2]!r}"
        )
    try:
        overlap = assert_zero_unseen_overlap(candidates, unseen_rows, label="screening candidates")
    except BoundaryGenError as exc:
        raise PoolBuildError(str(exc)) from exc

    bucket_counts = {
        BUCKET_STD: sum(1 for c in candidates if c["bucket"] == BUCKET_STD),
        BUCKET_HEAVY: sum(1 for c in candidates if c["bucket"] == BUCKET_HEAVY),
    }
    if bucket_counts[BUCKET_HEAVY] == 0:
        raise PoolBuildError("no bucket_heavy candidates emitted; high-tool regime coverage required")
    bucket_by_track = {
        "A": {
            BUCKET_STD: sum(1 for c in normal_candidates if c["bucket"] == BUCKET_STD),
            BUCKET_HEAVY: sum(1 for c in normal_candidates if c["bucket"] == BUCKET_HEAVY),
        },
        "B": {
            BUCKET_STD: sum(1 for c in boundary_candidates if c["bucket"] == BUCKET_STD),
            BUCKET_HEAVY: sum(1 for c in boundary_candidates if c["bucket"] == BUCKET_HEAVY),
        },
    }
    actual_subclass_counts = {
        name: sum(1 for c in boundary_candidates if c["boundary_mode"] == name)
        for name in BOUNDARY_SUBCLASSES
    }
    out_path = _assert_not_frozen_output(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    candidates_path = out_path / "candidates.jsonl"
    with candidates_path.open("w", encoding="utf-8", newline="\n") as f:
        for cand in candidates:
            f.write(json.dumps(cand, ensure_ascii=False, sort_keys=True) + "\n")

    unseen_path = Path(unseen_csv) if unseen_csv is not None else FROZEN_DIR / "awm_unseen_250.csv"
    train_path_eff = Path(train_csv) if train_csv is not None else FROZEN_DIR / "awm_train_candidates.csv"
    prov = collect_git_provenance()
    policy = tool_bucket_policy(clean_rows, unseen_rows)
    manifest_payload: dict[str, Any] = {
        "schema_version": "pool_screening_manifest_v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": prov["git_head"],
        "git_head_short": prov["git_head_short"],
        "git_dirty": prov["git_dirty"],
        "git_error": prov["git_error"],
        "seed": int(seed),
        "k_rollouts": int(k_rollouts),
        "source_csv": str(train_path_eff),
        "source_csv_sha256": sha256_file(train_path_eff),
        "unseen_csv": str(unseen_path),
        "unseen_csv_sha256": sha256_file(unseen_path),
        "effective_source_rows": len(clean_rows),
        "quarantined_rows": len(quarantined),
        "train_env_count": len({str(r.get("scenario")) for r in clean_rows}),
        "target_pool_size": int(target_pool_size),
        "boundary_share_target": float(boundary_share),
        "screening_multiplier": float(screening_multiplier),
        "total_candidates": len(candidates),
        "normal_candidates": len(normal_candidates),
        "boundary_candidates": len(boundary_candidates),
        "boundary_share": len(boundary_candidates) / len(candidates),
        "boundary_subclass_counts": actual_subclass_counts,
        "bucket_counts": bucket_counts,
        "bucket_counts_by_track": bucket_by_track,
        "tool_length_policy": policy,
        "zero_unseen_overlap_verified": True,
        "unseen_overlap_audit": overlap,
        "candidates_sha256": sha256_file(candidates_path),
        "candidates_path": str(candidates_path),
    }
    manifest_json_path = out_path / "screening_manifest.json"
    manifest_json_path.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest_path = write_sha256_manifest(out_path)
    verification = verify_sha256_manifest(manifest_path)
    if not verification.get("ok"):
        raise PoolBuildError(f"screening manifest verification failed: {verification}")
    return {
        "ok": True,
        "out_dir": str(out_path),
        "candidates_path": str(candidates_path),
        "candidates_sha256": manifest_payload["candidates_sha256"],
        "screening_manifest_path": str(manifest_json_path),
        "screening_manifest_sha256": sha256_file(manifest_json_path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "total_candidates": len(candidates),
        "normal_candidates": len(normal_candidates),
        "boundary_candidates": len(boundary_candidates),
        "boundary_share": manifest_payload["boundary_share"],
        "boundary_subclass_counts": actual_subclass_counts,
        "bucket_counts": bucket_counts,
        "manifest_verify": verification,
    }


# ---------------------------------------------------------------------------
# Outcomes -> frozen POOL-PROD-2000
# ---------------------------------------------------------------------------


_CLASS_ALIASES = {
    "all_pass": "all_pass",
    "allpass": "all_pass",
    "pass_all": "all_pass",
    "all_correct": "all_pass",
    "all_fail": "all_fail",
    "allfail": "all_fail",
    "fail_all": "all_fail",
    "all_wrong": "all_fail",
    "mixed": "mixed",
    "mixed_group": "mixed",
    "kept": "mixed",
    "kept_group": "mixed",
    "dropped_5xx": "dropped_5xx",
    "infra_5xx": "dropped_5xx",
    "dropped": "dropped_5xx",
    "failure": "dropped_5xx",
    "failed": "dropped_5xx",
    "5xx": "dropped_5xx",
}


def _normalize_class_name(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    return str(raw).strip().lower().replace("-", "_").replace(" ", "_")


def _parse_outcome_row(
    row: Mapping[str, Any],
    idx: int,
    *,
    expected_k: int = DEFAULT_K_ROLLOUTS,
) -> dict[str, Any]:
    if isinstance(expected_k, bool) or not isinstance(expected_k, int) or expected_k <= 0:
        raise PoolBuildError(f"expected_k must be a positive integer, got {expected_k!r}")
    if not isinstance(row, Mapping):
        raise PoolBuildError(f"outcome[{idx}] is not a JSON object")
    prompt_id = str(row.get("prompt_id", "") or "")
    scenario = str(row.get("scenario", "") or "")
    if not prompt_id:
        raise PoolBuildError(f"outcome[{idx}] missing prompt_id")
    if not scenario:
        raise PoolBuildError(f"outcome[{idx}] missing scenario")
    task_idx = _strict_int(row.get("task_idx"))
    if task_idx is None:
        raise PoolBuildError(f"outcome[{idx}] invalid/missing task_idx: {row.get('task_idx')!r}")

    k_values: list[int] = []
    for key in ("k_rollouts", "k4_total", "screen_valid", "total_rollouts"):
        if key in row and row.get(key) is not None:
            val = _strict_int(row.get(key))
            if val is None:
                raise PoolBuildError(f"outcome[{idx}] invalid {key}={row.get(key)!r}")
            k_values.append(val)
    if not k_values:
        raise PoolBuildError(f"outcome[{idx}] missing k_rollouts")
    if len(set(k_values)) > 1:
        raise PoolBuildError(f"outcome[{idx}] conflicting k_rollouts aliases: {k_values!r}")
    k = k_values[0]
    if k != expected_k:
        raise PoolBuildError(
            f"outcome[{idx}] prompt={prompt_id} k_rollouts={k!r} != expected K={expected_k}"
        )

    pass_values: list[int] = []
    for key in ("pass_count", "k4_pass", "screen_pass"):
        if key in row and row.get(key) is not None:
            val = _strict_int(row.get(key))
            if val is None:
                raise PoolBuildError(f"outcome[{idx}] invalid {key}={row.get(key)!r}")
            if not (0 <= val <= expected_k):
                raise PoolBuildError(
                    f"outcome[{idx}] {key}={val} outside [0,{expected_k}]"
                )
            pass_values.append(val)
    if len(set(pass_values)) > 1:
        raise PoolBuildError(f"outcome[{idx}] conflicting pass_count aliases: {pass_values!r}")
    pass_count = pass_values[0] if pass_values else None

    declared_values: list[str] = []
    for key in (
        "candidate_class",
        "candidate_status",
        "candidate_outcome",
        "group_class",
        "group_status",
        "group_outcome",
        "outcome",
        "status",
        "classification",
    ):
        if key in row and row.get(key) is not None:
            raw = row.get(key)
            if not isinstance(raw, str):
                raise PoolBuildError(f"outcome[{idx}] invalid {key} type: {raw!r}")
            norm = _normalize_class_name(raw)
            if not norm:
                continue
            if norm not in _CLASS_ALIASES:
                raise PoolBuildError(f"outcome[{idx}] unknown candidate_class={raw!r}")
            declared_values.append(_CLASS_ALIASES[norm])
    if len(set(declared_values)) > 1:
        raise PoolBuildError(f"outcome[{idx}] conflicting candidate_class aliases: {declared_values!r}")
    declared = declared_values[0] if declared_values else ""

    is_infra = False
    for key in ("is_infra_5xx", "infra_5xx"):
        if key in row:
            raw = row.get(key)
            if not isinstance(raw, bool):
                raise PoolBuildError(f"outcome[{idx}] {key} must be bool, got {raw!r}")
            is_infra = is_infra or raw
    if is_infra:
        declared = "dropped_5xx"

    if declared:
        cls = declared
    elif pass_count is not None:
        if pass_count == expected_k:
            cls = "all_pass"
        elif pass_count == 0:
            cls = "all_fail"
        else:
            cls = "mixed"
    else:
        raise PoolBuildError(
            f"outcome[{idx}] unclassified: no candidate_class and no pass_count/k_rollouts"
        )

    if cls == "mixed":
        if pass_count is None:
            raise PoolBuildError(f"outcome[{idx}] prompt={prompt_id} mixed missing pass_count")
        if not (0 < pass_count < expected_k):
            raise PoolBuildError(
                f"outcome[{idx}] prompt={prompt_id} pseudo-mixed pass_count={pass_count}/{k} "
                f"violates 0 < pass_count < {expected_k}"
            )
    elif cls == "all_pass":
        if pass_count is not None and pass_count != expected_k:
            raise PoolBuildError(
                f"outcome[{idx}] prompt={prompt_id} class=all_pass inconsistent pass_count={pass_count}"
            )
        pass_count = expected_k if pass_count is None else pass_count
    elif cls == "all_fail":
        if pass_count is not None and pass_count != 0:
            raise PoolBuildError(
                f"outcome[{idx}] prompt={prompt_id} class=all_fail inconsistent pass_count={pass_count}"
            )
        pass_count = 0 if pass_count is None else pass_count

    mode_values: list[str] = []
    mode_raw: Any = None
    for key in ("boundary_mode", "track_b_subclass", "boundary_subclass", "subclass"):
        if key in row and row.get(key) is not None:
            raw = row.get(key)
            if not isinstance(raw, str):
                raise PoolBuildError(f"outcome[{idx}] invalid {key} type: {raw!r}")
            val = raw.strip()
            if not val:
                continue
            mode_values.append(val)
            if mode_raw is None:
                mode_raw = raw
    if len(set(mode_values)) > 1:
        raise PoolBuildError(f"outcome[{idx}] conflicting boundary_mode aliases: {mode_values!r}")
    mode = mode_values[0] if mode_values else "normal"
    if mode not in ("normal", *BOUNDARY_SUBCLASSES):
        raise PoolBuildError(f"outcome[{idx}] invalid boundary_mode={mode_raw!r}")
    expected_track = "A" if mode == "normal" else "B"
    if "track" in row and row.get("track") is not None:
        raw_track = row.get("track")
        if not isinstance(raw_track, str) or raw_track != expected_track:
            raise PoolBuildError(
                f"outcome[{idx}] conflicting track={raw_track!r} for boundary_mode={mode!r}"
            )
    expected_subclass = mode if mode != "normal" else None
    if "boundary_subclass" in row and row.get("boundary_subclass") is not None:
        raw_sub = row.get("boundary_subclass")
        if not isinstance(raw_sub, str) or raw_sub != expected_subclass:
            raise PoolBuildError(
                f"outcome[{idx}] conflicting boundary_subclass={raw_sub!r} for boundary_mode={mode!r}"
            )
    if "boundary_spec" in row and row.get("boundary_spec") is not None and not isinstance(row.get("boundary_spec"), dict):
        raise PoolBuildError(f"outcome[{idx}] boundary_spec must be a mapping")

    normalized = dict(row)
    normalized["prompt_id"] = prompt_id
    normalized["scenario"] = scenario
    normalized["task_idx"] = task_idx
    normalized["boundary_mode"] = mode
    normalized["boundary_subclass"] = expected_subclass
    normalized["track"] = expected_track
    normalized["k_rollouts"] = k
    normalized["pass_count"] = pass_count
    normalized["normalized_class"] = cls
    normalized["candidate_class"] = cls
    normalized["is_infra_5xx"] = bool(is_infra)
    return normalized


def _check_outcome_overlap(
    rows: Sequence[Mapping[str, Any]],
    unseen_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    unseen_sc = {str(r.get("scenario", "")) for r in unseen_rows}
    unseen_sigs = {str(r.get("schema_sig", "")) for r in unseen_rows if r.get("schema_sig")}
    unseen_norm = {normalize_task_text(r.get("task", "")) for r in unseen_rows if r.get("task")}
    unseen_regex: set[tuple[str, ...]] = set()
    unseen_ws: set[tuple[str, ...]] = set()
    for r in unseen_rows:
        text = r.get("task", "")
        unseen_regex.update(ngram_shingles(word_tokens_regex_alnum(text)))
        unseen_ws.update(ngram_shingles(word_tokens_whitespace(text)))

    for idx, row in enumerate(rows):
        sc = str(row.get("scenario", ""))
        if sc in unseen_sc:
            raise PoolBuildError(f"outcome[{idx}] unseen scenario leak: {sc}")
        sig = str(row.get("schema_sig", "") or "")
        if sig and sig in unseen_sigs:
            raise PoolBuildError(f"outcome[{idx}] unseen schema_sig leak: {sig}")
        task = str(row.get("task", "") or "")
        if task:
            if normalize_task_text(task) in unseen_norm:
                raise PoolBuildError(f"outcome[{idx}] exact unseen task text leak")
            rg = ngram_shingles(word_tokens_regex_alnum(task))
            ws = ngram_shingles(word_tokens_whitespace(task))
            if rg & unseen_regex:
                raise PoolBuildError(f"outcome[{idx}] regex word-level 13-gram unseen overlap")
            if ws & unseen_ws:
                raise PoolBuildError(f"outcome[{idx}] whitespace word-level 13-gram unseen overlap")
    # Also run the shared overlap_summary on rows that have task text.
    rows_with_text = [dict(r) for r in rows if str(r.get("task", "") or "")]
    if rows_with_text:
        summary = overlap_summary(rows_with_text, unseen_rows)
        if any(int(v) > 0 for v in summary.values()):
            raise PoolBuildError(f"outcome unseen overlap detected: {summary}")
    return {"zero_unseen_overlap_verified": True}


def _select_mixed(
    rows: Sequence[Mapping[str, Any]],
    target: int,
    *,
    seed: int,
    label: str,
) -> list[Mapping[str, Any]]:
    if len(rows) < target:
        raise PoolBuildError(
            f"insufficient mixed outcomes for {label}: have {len(rows)}, need {target}"
        )
    ranked = sorted(
        rows,
        key=lambda r: (
            hashlib.sha256(f"{seed}:{r['prompt_id']}".encode("utf-8")).hexdigest(),
            str(r["prompt_id"]),
        ),
    )
    return ranked[:target]


def _select_diverse_frontier(
    rows: Sequence[Mapping[str, Any]],
    target: int,
    *,
    seed: int,
    label: str,
    max_std: int = STD_MAX_NUM_TOOLS,
) -> list[Mapping[str, Any]]:
    """Select frontier (0/4) rows preserving bucket_heavy ratio and maximizing unique scenario diversity."""
    if len(rows) < target:
        raise PoolBuildError(
            f"insufficient frontier outcomes for {label}: have {len(rows)}, need {target}"
        )
    if target <= 0:
        return []

    def _order_round_robin_env(bucket_rows: Sequence[Mapping[str, Any]], sub_seed: int) -> list[Mapping[str, Any]]:
        by_sc: dict[str, list[Mapping[str, Any]]] = {}
        for r in bucket_rows:
            by_sc.setdefault(str(r.get("scenario", "")), []).append(r)
        sc_keys = sorted(
            by_sc.keys(),
            key=lambda sc: (hashlib.sha256(f"{sub_seed}:sc:{sc}".encode("utf-8")).hexdigest(), sc),
        )
        for sc in sc_keys:
            by_sc[sc].sort(
                key=lambda r: (
                    hashlib.sha256(f"{sub_seed}:{r['prompt_id']}".encode("utf-8")).hexdigest(),
                    str(r["prompt_id"]),
                )
            )
        ordered: list[Mapping[str, Any]] = []
        depth = 0
        while len(ordered) < len(bucket_rows):
            progressed = False
            for sc in sc_keys:
                if depth < len(by_sc[sc]):
                    ordered.append(by_sc[sc][depth])
                    progressed = True
            if not progressed:
                break
            depth += 1
        return ordered

    std_rows = [r for r in rows if int(r.get("num_tools") or 0) <= max_std]
    heavy_rows = [r for r in rows if int(r.get("num_tools") or 0) > max_std]
    heavy_target = int(round(target * len(heavy_rows) / max(1, len(rows))))
    if heavy_rows and target >= 2:
        heavy_target = min(len(heavy_rows), max(1, heavy_target))
    else:
        heavy_target = min(len(heavy_rows), heavy_target)
    std_target = min(len(std_rows), target - heavy_target)
    if std_target + heavy_target < target:
        heavy_target = min(len(heavy_rows), target - std_target)
    picked_std = _order_round_robin_env(std_rows, seed)[:std_target]
    picked_heavy = _order_round_robin_env(heavy_rows, seed + 31)[:heavy_target]
    return list(picked_std) + list(picked_heavy)


def _select_mixed_or_frontier(
    mixed_rows: Sequence[Mapping[str, Any]],
    all_fail_rows: Sequence[Mapping[str, Any]],
    target: int,
    *,
    seed: int,
    label: str,
    selection_policy: str,
) -> list[Mapping[str, Any]]:
    if selection_policy == "mixed_only":
        return _select_mixed(mixed_rows, target, seed=seed, label=label)
    if selection_policy != "mixed_plus_frontier":
        raise PoolBuildError(f"unknown selection_policy={selection_policy!r}")
    if len(mixed_rows) >= target:
        return _select_mixed(mixed_rows, target, seed=seed, label=label)
    need_frontier = target - len(mixed_rows)
    if len(all_fail_rows) < need_frontier:
        raise PoolBuildError(
            f"insufficient mixed+frontier outcomes for {label}: "
            f"mixed={len(mixed_rows)}, all_fail={len(all_fail_rows)}, need={target}"
        )
    ranked_mixed = _select_mixed(mixed_rows, len(mixed_rows), seed=seed, label=label)
    ranked_frontier = _select_diverse_frontier(
        all_fail_rows, need_frontier, seed=seed + 17, label=f"{label}_frontier"
    )
    return list(ranked_mixed) + list(ranked_frontier)


def build_from_outcomes(
    outcomes_path: str | Path,
    out_dir: str | Path,
    *,
    train_csv: str | Path | None = None,
    unseen_csv: str | Path | None = None,
    seed: int = BOUNDARY_SEED,
    target_pool_size: int = DEFAULT_TARGET_POOL_SIZE,
    boundary_share: float = DEFAULT_BOUNDARY_SHARE,
    max_num_tools_std: int = STD_MAX_NUM_TOOLS,
    verify_frozen_sha: bool = True,
    require_exact_counts: bool = True,
    selection_policy: str = "mixed_only",
    pool_name: str | None = None,
    k_rollouts: int = DEFAULT_K_ROLLOUTS,
) -> dict[str, Any]:
    if isinstance(k_rollouts, bool) or not isinstance(k_rollouts, int) or k_rollouts <= 0:
        raise PoolBuildError(f"k_rollouts must be a positive integer, got {k_rollouts!r}")
    outcomes_p = Path(outcomes_path)
    if not outcomes_p.exists():
        raise PoolBuildError(f"outcomes file not found: {outcomes_p}")
    kwargs: dict[str, Any] = {
        "verify_frozen_sha": verify_frozen_sha,
        "require_exact_counts": require_exact_counts,
    }
    if train_csv is not None:
        kwargs["train_csv"] = train_csv
    if unseen_csv is not None:
        kwargs["unseen_csv"] = unseen_csv
    clean_rows, quarantined, unseen_rows = load_clean_training_rows(**kwargs)
    train_path_eff = Path(train_csv) if train_csv is not None else FROZEN_DIR / "awm_train_candidates.csv"
    unseen_path_eff = Path(unseen_csv) if unseen_csv is not None else FROZEN_DIR / "awm_unseen_250.csv"
    source_sha = sha256_file(train_path_eff)
    unseen_sha = sha256_file(unseen_path_eff)
    unseen_envs = {str(r.get("scenario")) for r in unseen_rows}
    train_envs = {str(r.get("scenario")) for r in clean_rows}
    clean_source_rows = {
        (str(r.get("scenario")), int(r.get("task_idx"))): r for r in clean_rows
    }
    clean_pairs = set(clean_source_rows)

    raw_outcomes: list[dict[str, Any]] = []
    with outcomes_p.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PoolBuildError(f"invalid JSON at outcomes line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise PoolBuildError(f"outcomes line {line_no} is not a JSON object")
            raw_outcomes.append(obj)
    if not raw_outcomes:
        raise PoolBuildError("outcomes file is empty")

    normalized_outcomes = [
        _parse_outcome_row(row, i, expected_k=k_rollouts) for i, row in enumerate(raw_outcomes)
    ]
    if len({r["prompt_id"] for r in normalized_outcomes}) != len(normalized_outcomes):
        raise PoolBuildError("duplicate prompt_id in outcomes")
    # Validate every input candidate belongs to the 735 clean training pairs and
    # matches the frozen task/schema provenance; never trust outcome metadata alone.
    for idx, row in enumerate(normalized_outcomes):
        pair = (row["scenario"], row["task_idx"])
        if pair in QUARANTINED_TRAIN_TASKS:
            raise PoolBuildError(f"outcome[{idx}] quarantined task rejected: {pair}")
        if row["scenario"] not in train_envs or pair not in clean_pairs:
            raise PoolBuildError(
                f"outcome[{idx}] ({row['scenario']!r}, {row['task_idx']!r}) is not in the clean "
                "735-env training pairs (unseen/quarantined/unknown rejected)"
            )
        if row["boundary_mode"] != "normal" and row["boundary_mode"] not in BOUNDARY_SUBCLASSES:
            raise PoolBuildError(f"outcome[{idx}] invalid boundary_mode={row['boundary_mode']!r}")
        source_row = clean_source_rows[pair]
        frozen_schema = str(source_row.get("schema_sig", "") or "")
        outcome_schema = str(row.get("schema_sig", "") or "")
        if outcome_schema != frozen_schema:
            raise PoolBuildError(
                f"outcome[{idx}] schema_sig={outcome_schema!r} != frozen schema_sig={frozen_schema!r}"
            )
        frozen_task = str(source_row.get("task", "") or "")
        task = str(row.get("task", "") or "")
        if row["boundary_mode"] == "normal":
            if normalize_task_text(task) != normalize_task_text(frozen_task):
                raise PoolBuildError(f"outcome[{idx}] normal task text does not match frozen clean row")
        else:
            original_task = row.get("original_task")
            if original_task is not None and str(original_task).strip():
                if normalize_task_text(str(original_task)) != normalize_task_text(frozen_task):
                    raise PoolBuildError(
                        f"outcome[{idx}] boundary original_task does not match frozen clean row"
                    )
        outcome_csv_sha = row.get("source_csv_sha256")
        if outcome_csv_sha not in (None, "") and str(outcome_csv_sha) != source_sha:
            raise PoolBuildError(
                f"outcome[{idx}] source_csv_sha256={outcome_csv_sha!r} != frozen source {source_sha!r}"
            )
    _check_outcome_overlap(normalized_outcomes, unseen_rows)

    counts = {"all_pass": 0, "all_fail": 0, "mixed": 0, "dropped_5xx": 0, "unclassified": 0}
    for row in normalized_outcomes:
        counts[row["normalized_class"]] += 1
    accounted = counts["all_pass"] + counts["all_fail"] + counts["mixed"] + counts["dropped_5xx"]
    if accounted != len(normalized_outcomes) or counts["unclassified"] != 0:
        raise PoolBuildError(
            f"candidate accounting failed: {counts} total_input={len(normalized_outcomes)}"
        )

    target_pool_size = int(target_pool_size)
    boundary_share = float(boundary_share)
    if target_pool_size <= 0:
        raise PoolBuildError("target_pool_size must be positive")
    if not (BOUNDARY_SHARE_RANGE[0] <= boundary_share <= BOUNDARY_SHARE_RANGE[1]):
        raise PoolBuildError(
            f"boundary_share={boundary_share} outside locked range {BOUNDARY_SHARE_RANGE}"
        )
    target_boundary = int(round(target_pool_size * boundary_share))
    if target_boundary < 3:
        raise PoolBuildError("target boundary count must be >= 3 to cover all 3 subclasses")
    subclass_targets = balanced_subclass_counts(target_boundary, seed=seed)
    target_boundary = sum(subclass_targets.values())
    target_normal = target_pool_size - target_boundary
    if target_normal <= 0:
        raise PoolBuildError("target_normal must be positive")

    if selection_policy not in ("mixed_only", "mixed_plus_frontier"):
        raise PoolBuildError(
            f"invalid selection_policy={selection_policy!r}; expected 'mixed_only' or 'mixed_plus_frontier'"
        )
    mixed_by_mode: dict[str, list[Mapping[str, Any]]] = {"normal": [], **{s: [] for s in BOUNDARY_SUBCLASSES}}
    all_fail_by_mode: dict[str, list[Mapping[str, Any]]] = {"normal": [], **{s: [] for s in BOUNDARY_SUBCLASSES}}
    for row in normalized_outcomes:
        if row["normalized_class"] == "mixed":
            mixed_by_mode[row["boundary_mode"]].append(row)
        elif row["normalized_class"] == "all_fail":
            all_fail_by_mode[row["boundary_mode"]].append(row)

    selected_normal = _select_mixed_or_frontier(
        mixed_by_mode["normal"],
        all_fail_by_mode["normal"],
        target_normal,
        seed=seed,
        label="normal",
        selection_policy=selection_policy,
    )
    selected_boundary: list[Mapping[str, Any]] = []
    for subclass in BOUNDARY_SUBCLASSES:
        selected_boundary.extend(
            _select_mixed_or_frontier(
                mixed_by_mode[subclass],
                all_fail_by_mode[subclass],
                subclass_targets[subclass],
                seed=seed + 1,
                label=subclass,
                selection_policy=selection_policy,
            )
        )
    selected = list(selected_normal) + list(selected_boundary)
    if len(selected) != target_pool_size:
        raise PoolBuildError(
            f"selected pool size {len(selected)} != target {target_pool_size}"
        )
    selected.sort(key=lambda r: str(r["prompt_id"]))

    # Strict composition checks (fail closed), including cross-track reuse.
    boundary_rows = [r for r in selected if r["boundary_mode"] != "normal"]
    normal_rows = [r for r in selected if r["boundary_mode"] == "normal"]
    normal_keys = {(str(r["scenario"]), int(r["task_idx"])) for r in normal_rows}
    boundary_keys = {(str(r["scenario"]), int(r["task_idx"])) for r in boundary_rows}
    overlap_keys = sorted(normal_keys & boundary_keys)
    if overlap_keys:
        raise PoolBuildError(
            f"cross-track duplicate (scenario, task_idx) in selected pool: {overlap_keys[:5]}"
        )
    normal_text_keys = {normalize_task_text(r.get("task", "")) for r in normal_rows}
    boundary_text_keys = {normalize_task_text(r.get("task", "")) for r in boundary_rows}
    overlap_texts = sorted(t for t in (normal_text_keys & boundary_text_keys) if t)
    if overlap_texts:
        raise PoolBuildError(
            f"cross-track identical task text in selected pool: count={len(overlap_texts)} sample={overlap_texts[:2]!r}"
        )
    boundary_total = len(boundary_rows)
    actual_share = boundary_total / len(selected)
    if not (BOUNDARY_SHARE_RANGE[0] <= actual_share <= BOUNDARY_SHARE_RANGE[1]):
        raise PoolBuildError(
            f"boundary share {actual_share:.6f} outside [{BOUNDARY_SHARE_RANGE[0]}, {BOUNDARY_SHARE_RANGE[1]}]"
        )
    subclass_counts = {
        name: sum(1 for r in boundary_rows if r["boundary_mode"] == name)
        for name in BOUNDARY_SUBCLASSES
    }
    if any(v <= 0 for v in subclass_counts.values()):
        raise PoolBuildError(f"boundary subclass missing: {subclass_counts}")
    for name, value in subclass_counts.items():
        frac = value / boundary_total
        if not (SUBCLASS_FRACTION_RANGE[0] <= frac <= SUBCLASS_FRACTION_RANGE[1]):
            raise PoolBuildError(
                f"boundary subclass {name} fraction {frac:.4f} outside {SUBCLASS_FRACTION_RANGE}: "
                f"{subclass_counts}"
            )

    # Build verl-friendly pool prompt rows.
    pool_meta_pre: dict[str, Any] = {
        "source_csv_sha256": source_sha,
        "zero_unseen_overlap_verified": True,
        "k_rollouts": int(k_rollouts),
    }
    pool_rows: list[dict[str, Any]] = []
    for row in selected:
        num_tools_raw = row.get("num_tools")
        if num_tools_raw is None:
            num_tools = 0
        else:
            num_tools = _strict_int(num_tools_raw)
            if num_tools is None or num_tools < 0:
                raise PoolBuildError(
                    f"selected outcome {row['prompt_id']} invalid num_tools={num_tools_raw!r}"
                )
        num_tables_raw = row.get("num_tables")
        if num_tables_raw is None:
            num_tables = 0
        else:
            num_tables = _strict_int(num_tables_raw)
            if num_tables is None or num_tables < 0:
                raise PoolBuildError(
                    f"selected outcome {row['prompt_id']} invalid num_tables={num_tables_raw!r}"
                )
        boundary_spec = row.get("boundary_spec")
        if boundary_spec is None:
            boundary_spec = {}
        elif not isinstance(boundary_spec, dict):
            raise PoolBuildError(f"selected outcome {row['prompt_id']} boundary_spec must be a mapping")
        bucket = row.get("bucket") or assign_bucket(num_tools, max_std=max_num_tools_std)
        mode = str(row["boundary_mode"])
        boundary_subclass = mode if mode != "normal" else None
        extra = dict(row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {})
        task = str(row.get("task", "") or "")
        if not task:
            raise PoolBuildError(f"selected outcome {row['prompt_id']} missing task text")
        awm_env_spec = {
            "scenario": row["scenario"],
            "task_idx": int(row["task_idx"]),
            "boundary_mode": mode,
            "boundary_spec": boundary_spec,
            "task_variant": task,
            "seed": int(seed),
            "server_url_env": "GATE5B_AWM_SERVER_URL",
            "reset_endpoint": "/reset",
            "call_tool_endpoint": "/call_tool",
            "list_tools_action": "list_tools",
            "verify_endpoint": "/verify_and_close",
            "done_keep_session": False,
            "sqlite_dir_policy": "/dev/shm",
        }
        verifier_spec = {
            "verifier_mode": "code",
            "verify_endpoint": "/verify_and_close",
            "track": "B" if mode != "normal" else "A",
            "deterministic": True,
            "db_hash_tables": True,
        }
        extra.update(
            {
                "prompt_id": row["prompt_id"],
                "scenario": row["scenario"],
                "task_idx": row["task_idx"],
                "boundary_mode": mode,
                "boundary_subclass": boundary_subclass,
                "boundary_spec": boundary_spec,
                "task_variant": task,
                "original_task": str(row.get("original_task", task) or task),
                "track": "A" if mode == "normal" else "B",
                "candidate_class": str(row["normalized_class"]),
                "pass_count": row["pass_count"],
                "k_rollouts": int(k_rollouts),
                "bucket": bucket,
                "schema_sig": str(row.get("schema_sig", "")),
                "source_csv_sha256": source_sha,
                "seed": int(seed),
                "awm_env_spec": awm_env_spec,
                "verifier_spec": verifier_spec,
                "agent_name": "awm_mcp_agent",
            }
        )
        pool_row = {
            "prompt_id": row["prompt_id"],
            "scenario": row["scenario"],
            "task_idx": int(row["task_idx"]),
            "task": task,
            "schema_sig": str(row.get("schema_sig", "")),
            "num_tables": num_tables,
            "num_tools": num_tools,
            "boundary_mode": mode,
            "boundary_subclass": boundary_subclass,
            "track": "A" if mode == "normal" else "B",
            "boundary_spec": boundary_spec,
            "bucket": bucket,
            "candidate_class": str(row["normalized_class"]),
            "pass_count": int(row["pass_count"]),
            "k_rollouts": int(k_rollouts),
            "seed": int(seed),
            "source_csv_sha256": source_sha,
            "prompt": [{"role": "user", "content": task}],
            "data_source": "awm",
            "agent_name": "awm_mcp_agent",
            "reward_model": {
                "ground_truth": {"scenario": row["scenario"], "task_idx": int(row["task_idx"])}
            },
            "extra_info": extra,
        }
        pool_rows.append(pool_row)

    # Final unseen overlap audit on the actual frozen pool rows.
    try:
        final_overlap = assert_zero_unseen_overlap(pool_rows, unseen_rows, label="POOL-PROD-2000")
    except BoundaryGenError as exc:
        raise PoolBuildError(str(exc)) from exc

    if selection_policy == "mixed_only":
        validation = validate_prod_pool_composition(
            pool_rows,
            min_per_subclass=1,
            unseen_envs=unseen_envs,
            pool_meta=pool_meta_pre,
            expected_k=k_rollouts,
        )
        if not validation.get("ok"):
            raise PoolBuildError(f"validate_prod_pool_composition failed: {validation.get('errors')}")
    else:
        # Pre-registered mixed_plus_frontier policy: forbid all_pass and dropped_5xx,
        # require explicit mixed/all_fail accounting while keeping all overlap & balance checks.
        bad_cls = [r["prompt_id"] for r in pool_rows if r.get("candidate_class") not in ("mixed", "all_fail")]
        if bad_cls:
            raise PoolBuildError(f"frontier pool contains forbidden candidate_class rows: {bad_cls[:5]}")
        bad_pass = [
            r["prompt_id"]
            for r in pool_rows
            if not (0 <= int(r.get("pass_count", -1)) < k_rollouts)
        ]
        if bad_pass:
            raise PoolBuildError(f"frontier pool contains all_pass/invalid pass_count rows: {bad_pass[:5]}")
        validation = {
            "ok": True,
            "valid": True,
            "selection_policy": selection_policy,
            "subclass_counts": subclass_counts,
            "mixed_prompt_checks": {
                "mixed_rows": sum(1 for r in pool_rows if r["candidate_class"] == "mixed"),
                "frontier_all_fail_rows": sum(1 for r in pool_rows if r["candidate_class"] == "all_fail"),
                "all_pass_rows": 0,
                "dropped_5xx_rows": 0,
            },
            "errors": [],
        }
    if len(pool_rows) != target_pool_size:
        raise PoolBuildError(f"pool size mismatch: {len(pool_rows)} != {target_pool_size}")

    effective_pool_name = (
        str(pool_name).strip()
        if pool_name
        else (
            "pool_prod_2000"
            if selection_policy == "mixed_only" and target_pool_size == DEFAULT_TARGET_POOL_SIZE
            else (
                f"pool_mixed_{len(pool_rows)}"
                if selection_policy == "mixed_only"
                else f"pool_frontier_{len(pool_rows)}"
            )
        )
    )
    effective_pool_id = effective_pool_name.upper().replace("_", "-")

    out_path = _assert_not_frozen_output(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pool_jsonl_path = out_path / f"{effective_pool_name}.jsonl"
    with pool_jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in pool_rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    pool_sha256 = sha256_file(pool_jsonl_path)

    all_outcomes_path = out_path / "all_candidate_outcomes.jsonl"
    with all_outcomes_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in normalized_outcomes:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    bucket_counts = {
        BUCKET_STD: sum(1 for r in pool_rows if r["bucket"] == BUCKET_STD),
        BUCKET_HEAVY: sum(1 for r in pool_rows if r["bucket"] == BUCKET_HEAVY),
    }
    selected_class_counts = {
        "mixed": sum(1 for r in pool_rows if r["candidate_class"] == "mixed"),
        "all_fail": sum(1 for r in pool_rows if r["candidate_class"] == "all_fail"),
        "all_pass": sum(1 for r in pool_rows if r["candidate_class"] == "all_pass"),
    }
    selected_class_by_mode = {
        mode_k: {
            "mixed": sum(1 for r in pool_rows if r["boundary_mode"] == mode_k and r["candidate_class"] == "mixed"),
            "all_fail": sum(1 for r in pool_rows if r["boundary_mode"] == mode_k and r["candidate_class"] == "all_fail"),
        }
        for mode_k in ("normal", *BOUNDARY_SUBCLASSES)
    }
    prov = collect_git_provenance()
    pool_meta: dict[str, Any] = {
        "schema_version": "pool_prod_2000_meta_v1",
        "pool_id": effective_pool_id,
        "pool_name": effective_pool_name,
        "selection_policy": selection_policy,
        "selected_class_counts": selected_class_counts,
        "selected_class_by_mode": selected_class_by_mode,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": prov["git_head"],
        "git_head_short": prov["git_head_short"],
        "git_dirty": prov["git_dirty"],
        "git_error": prov["git_error"],
        "source_csv": str(train_path_eff),
        "source_csv_sha256": source_sha,
        "unseen_csv": str(unseen_path_eff),
        "unseen_csv_sha256": unseen_sha,
        "zero_unseen_overlap_verified": True,
        "quarantined_rows": len(quarantined),
        "effective_source_rows": len(clean_rows),
        "k_rollouts": int(k_rollouts),
        "seed": int(seed),
        "target_pool_size": target_pool_size,
        "pool_size": len(pool_rows),
        "normal_count": len(normal_rows),
        "boundary_count": boundary_total,
        "boundary_share": actual_share,
        "boundary_subclass_counts": subclass_counts,
        "bucket_counts": bucket_counts,
        "bucket_heavy_fraction": bucket_counts[BUCKET_HEAVY] / len(pool_rows) if pool_rows else 0.0,
        "candidate_accounting": {
            "total_candidates": len(normalized_outcomes),
            **counts,
            "accounted": accounted,
            "all_candidates_retained": len(normalized_outcomes),
        },
        "pool_sha256": pool_sha256,
        "all_candidate_outcomes_sha256": sha256_file(all_outcomes_path),
        "validation": {
            "validate_prod_pool_composition_ok": validation.get("ok"),
            "valid": validation.get("valid"),
            "subclass_counts": validation.get("subclass_counts"),
            "mixed_prompt_checks": validation.get("mixed_prompt_checks"),
            "errors": validation.get("errors"),
            "boundary_share_range": list(BOUNDARY_SHARE_RANGE),
            "subclass_fraction_range": list(SUBCLASS_FRACTION_RANGE),
        },
        "zero_unseen_overlap_audit": dict(final_overlap),
        "source_csv_effective_sha256": source_sha,
        "quarantined_tasks_excluded": len(quarantined),
    }

    pool_json_path = out_path / f"{effective_pool_name}.json"
    pool_json_payload = {
        "schema_version": "pool_prod_2000_v1",
        "pool_id": effective_pool_id,
        "selection_policy": selection_policy,
        "selected_class_counts": selected_class_counts,
        "prompts": pool_rows,
        "pool_sha256": pool_sha256,
        "source_csv_sha256": source_sha,
        "unseen_csv_sha256": unseen_sha,
        "zero_unseen_overlap_verified": True,
        "quarantined_rows": len(quarantined),
        "effective_source_rows": len(clean_rows),
        "k_rollouts": int(k_rollouts),
        "counts": {
            "total": len(pool_rows),
            "normal": len(normal_rows),
            "boundary": boundary_total,
            "boundary_subclasses": subclass_counts,
            "buckets": bucket_counts,
        },
        "candidate_accounting": pool_meta["candidate_accounting"],
        "git_head": prov["git_head"],
        "git_dirty": prov["git_dirty"],
    }
    pool_json_path.write_text(
        json.dumps(pool_json_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    pool_meta_path = out_path / "pool_meta.json"
    pool_meta_path.write_text(
        json.dumps(pool_meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest_path = write_sha256_manifest(out_path)
    verification = verify_sha256_manifest(manifest_path)
    if not verification.get("ok"):
        raise PoolBuildError(f"pool manifest verification failed: {verification}")
    return {
        "ok": True,
        "out_dir": str(out_path),
        "pool_json": str(pool_json_path),
        "pool_jsonl": str(pool_jsonl_path),
        "pool_jsonl_sha256": pool_sha256,
        "all_candidate_outcomes": str(all_outcomes_path),
        "pool_meta_path": str(pool_meta_path),
        "pool_meta_sha256": sha256_file(pool_meta_path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "pool_size": len(pool_rows),
        "normal_count": len(normal_rows),
        "boundary_count": boundary_total,
        "boundary_share": actual_share,
        "boundary_subclass_counts": subclass_counts,
        "bucket_counts": bucket_counts,
        "candidate_accounting": pool_meta["candidate_accounting"],
        "validation_ok": validation.get("ok"),
        "manifest_verify": verification,
    }
