"""Production pool composition validation for gate5b."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .contract_core import BOUNDARY_SUBCLASSES


def _nested_mapping(prompt: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    val = prompt.get(key)
    return val if isinstance(val, Mapping) else {}


def validate_prod_pool_composition(
    prompts: Sequence[Mapping[str, Any]],
    *,
    min_per_subclass: int = 1,
    unseen_envs: set[str] | None = None,
    pool_meta: Mapping[str, Any] | None = None,
    expected_k: int | None = 4,
) -> dict[str, Any]:
    """Validate production pool Track B subclass coverage, overlap and accounting.

    Hardened (DEC-009 follow-up): retained ``mixed`` prompts carrying
    pass/total counts must satisfy ``0 < pass_count < total`` and
    ``total == expected_k`` (default 4). Optional ``pool_meta`` requires
    provenance fields ``source_csv_sha256`` (non-empty hex),
    ``zero_unseen_overlap_verified is True`` and ``k_rollouts == expected_k``.
    """
    total = len(prompts)
    counts = {"all_pass": 0, "all_fail": 0, "mixed": 0, "dropped_5xx": 0, "unclassified": 0}
    subclass_counts = {name: 0 for name in BOUNDARY_SUBCLASSES}
    unseen = {str(x) for x in (unseen_envs or set())}
    overlap: set[str] = set()
    errors: list[str] = []
    mixed_prompt_checks: list[dict[str, Any]] = []
    pool_meta_ok = True

    def _normalize_class(raw: Any) -> str | None:
        if not isinstance(raw, str):
            return None
        val = raw.strip().lower().replace("-", "_").replace(" ", "_")
        if val in {"all_pass", "allpass", "pass_all", "all_correct"}:
            return "all_pass"
        if val in {"all_fail", "allfail", "fail_all", "all_wrong"}:
            return "all_fail"
        if val in {"mixed", "mixed_group", "kept", "kept_group"}:
            return "mixed"
        if val in {"dropped_5xx", "infra_5xx", "failure", "failed", "dropped", "5xx"}:
            return "dropped_5xx"
        return None

    for idx, prompt in enumerate(prompts):
        extra = _nested_mapping(prompt, "extra_info")
        sources = (prompt, extra)
        # Track B subclass coverage
        subclass = None
        for src in sources:
            for key in ("boundary_mode", "track_b_subclass", "subclass", "boundary_subclass"):
                val = src.get(key)
                if val in BOUNDARY_SUBCLASSES:
                    subclass = val
                    break
            if subclass:
                break
        if subclass:
            subclass_counts[subclass] += 1
        # Unseen environment overlap (structured identifiers only)
        for src in sources:
            for key in (
                "env_id",
                "env",
                "environment",
                "environment_id",
                "env_name",
                "scenario",
                "unseen_env",
            ):
                val = src.get(key)
                if val is not None and str(val) in unseen:
                    overlap.add(str(val))
        # Candidate group classification
        cls = None
        for src in sources:
            for key in (
                "candidate_class",
                "candidate_status",
                "candidate_outcome",
                "group_class",
                "group_status",
                "group_outcome",
                "outcome",
                "status",
                "partition",
                "classification",
                "result_class",
            ):
                cls = _normalize_class(src.get(key))
                if cls:
                    break
            if cls:
                break
        if cls is None and bool(prompt.get("is_infra_5xx", extra.get("is_infra_5xx", False))):
            cls = "dropped_5xx"
        if cls is None:
            for key in ("r_tasks", "rewards", "group_rewards"):
                vals = prompt.get(key, extra.get(key))
                if isinstance(vals, (list, tuple)) and vals:
                    try:
                        nums = [float(v) for v in vals]
                    except (TypeError, ValueError):
                        continue
                    if all(v > 0 for v in nums):
                        cls = "all_pass"
                    elif all(v < 0 for v in nums):
                        cls = "all_fail"
                    elif any(v > 0 for v in nums) and any(v < 0 for v in nums):
                        cls = "mixed"
                    if cls:
                        break
        if cls is None:
            counts["unclassified"] += 1
        else:
            counts[cls] += 1
        # Hardened pseudo-mixed / K-drift checks for retained mixed prompts.
        if cls == "mixed":
            pass_count = None
            total_k = None
            for src in sources:
                for pkey, tkey in (
                    ("pass_count", "k_rollouts"),
                    ("k4_pass", "k4_total"),
                    ("screen_pass", "screen_valid"),
                ):
                    if src.get(pkey) is not None and src.get(tkey) is not None:
                        pass_count, total_k = src.get(pkey), src.get(tkey)
                        break
                if pass_count is not None and total_k is not None:
                    break
            # Cross-source fallback for split metadata (pass in one mapping, total in another).
            if pass_count is None or total_k is None:
                for src in sources:
                    for pkey in ("pass_count", "k4_pass", "screen_pass"):
                        if pass_count is None and src.get(pkey) is not None:
                            pass_count = src.get(pkey)
                    for tkey in ("k_rollouts", "k4_total", "screen_valid", "total_rollouts"):
                        if total_k is None and src.get(tkey) is not None:
                            total_k = src.get(tkey)
            if pass_count is not None or total_k is not None:
                try:
                    pass_i = int(pass_count) if pass_count is not None else None
                    total_i = int(total_k) if total_k is not None else None
                except (TypeError, ValueError):
                    errors.append(
                        f"prompt[{idx}] invalid mixed pass/total counts: "
                        f"pass_count={pass_count!r} total={total_k!r}"
                    )
                else:
                    mixed_prompt_checks.append(
                        {"prompt_id": str(prompt.get("prompt_id", idx)), "pass_count": pass_i, "total": total_i}
                    )
                    if total_i is not None and expected_k is not None and total_i != int(expected_k):
                        errors.append(
                            f"prompt[{idx}] mixed prompt total={total_i} != expected_k={expected_k}"
                        )
                    if pass_i is not None and total_i is not None:
                        if not (0 < pass_i < total_i):
                            errors.append(
                                f"prompt[{idx}] pseudo-mixed prompt pass_count={pass_i}/{total_i} "
                                "must satisfy 0 < pass_count < total"
                            )
                    elif pass_i is None or total_i is None:
                        errors.append(
                            f"prompt[{idx}] mixed prompt missing pass_count or total "
                            f"(pass_count={pass_i}, total={total_i})"
                        )

    if pool_meta is not None:
        if not isinstance(pool_meta, Mapping):
            errors.append("pool_meta must be a mapping")
            pool_meta_ok = False
        else:
            sha = pool_meta.get("source_csv_sha256")
            hexchars = set("0123456789abcdefABCDEF")
            if not isinstance(sha, str) or not sha.strip() or any(c not in hexchars for c in sha.strip()):
                errors.append("pool_meta.source_csv_sha256 must be a non-empty hex string")
                pool_meta_ok = False
            if pool_meta.get("zero_unseen_overlap_verified") is not True:
                errors.append("pool_meta.zero_unseen_overlap_verified must be True")
                pool_meta_ok = False
            meta_k_raw = pool_meta.get("k_rollouts", None)
            try:
                meta_k = int(meta_k_raw) if meta_k_raw is not None else None
            except (TypeError, ValueError):
                meta_k = None
            if expected_k is not None and (meta_k is None or meta_k != int(expected_k)):
                errors.append(f"pool_meta.k_rollouts={meta_k_raw!r} != expected_k={expected_k}")
                pool_meta_ok = False

    accounted = counts["all_pass"] + counts["all_fail"] + counts["mixed"] + counts["dropped_5xx"]
    accounting_ok = accounted == total and counts["unclassified"] == 0
    if not accounting_ok:
        errors.append(
            f"candidate accounting mismatch: all_pass+all_fail+mixed+dropped_5xx={accounted} "
            f"!= total_candidates={total} (unclassified={counts['unclassified']})"
        )
    missing_subclasses = [
        name for name in BOUNDARY_SUBCLASSES if subclass_counts[name] < int(min_per_subclass)
    ]
    if missing_subclasses:
        errors.append(
            f"Track B subclass coverage below min_per_subclass={min_per_subclass}: "
            f"missing={missing_subclasses} counts={subclass_counts}"
        )
    if overlap:
        errors.append(f"unseen environment overlap: {sorted(overlap)}")
    return {
        "ok": not errors,
        "valid": not errors,
        "total_candidates": total,
        "counts": counts,
        **counts,
        "accounting_ok": accounting_ok,
        "subclass_counts": subclass_counts,
        "boundary_subclass_counts": dict(subclass_counts),
        "missing_subclasses": missing_subclasses,
        "missing_boundary_subclasses": list(missing_subclasses),
        "unseen_overlap": sorted(overlap),
        "min_per_subclass": int(min_per_subclass),
        "mixed_prompt_checks": mixed_prompt_checks,
        "pool_meta_ok": pool_meta_ok,
        "expected_k": int(expected_k) if expected_k is not None else None,
        "errors": errors,
    }
