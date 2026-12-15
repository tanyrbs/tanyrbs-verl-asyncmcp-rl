"""Shared cluster-bootstrap statistics for AWM-Unseen evaluation.

The frozen AWM-Unseen pool has unequal cluster sizes: 4 envs x 10 tasks +
70 envs x 3 tasks = 250 tasks.  The headline Avg@4 is therefore task-weighted
``sum(r_task) / sum(rows)`` and its paired cluster bootstrap must use the
cluster ratio estimator (resample environments with replacement, then compute
``(sum r_A - sum r_B) / sum n`` per draw), NOT an equal-weighted mean of
per-env means.  The env-equal-weighted estimator remains available as a
secondary diagnostic only.
"""

from __future__ import annotations

import math
import numbers
import random
from typing import Any, Mapping


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("empty bootstrap draws")
    idx = max(0, min(len(sorted_vals) - 1, int(q * len(sorted_vals))))
    return sorted_vals[idx]


def _validate_n_boot(n_boot: Any) -> int:
    if isinstance(n_boot, bool) or not isinstance(n_boot, numbers.Integral):
        raise ValueError(f"n_boot must be a positive integer, got {n_boot!r}")
    n_boot_i = int(n_boot)
    if n_boot_i <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot_i}")
    return n_boot_i


def _finite_sum(raw: Any, key: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, numbers.Real):
        raise ValueError(f"env_stats[{key!r}].sum must be a finite number, got {raw!r}")
    total = float(raw)
    if not math.isfinite(total):
        raise ValueError(f"env_stats[{key!r}].sum must be finite, got {raw!r}")
    return total


def _count_int(raw: Any, key: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, numbers.Integral):
        raise ValueError(f"env_stats[{key!r}].count must be an integer, got {raw!r}")
    count = int(raw)
    if count < 0:
        raise ValueError(f"env_stats[{key!r}].count must be non-negative, got {count}")
    return count


def _normalize_env_stats(
    env_stats: Mapping[str, Any],
) -> dict[str, tuple[float, int]]:
    if not isinstance(env_stats, Mapping):
        raise ValueError(f"env_stats must be a mapping, got {type(env_stats).__name__}")
    out: dict[str, tuple[float, int]] = {}
    for key, value in env_stats.items():
        if isinstance(value, Mapping):
            if "sum" not in value or "count" not in value:
                raise ValueError(
                    f"env_stats[{key!r}] mapping must contain both 'sum' and 'count'"
                )
            total = _finite_sum(value["sum"], key)
            count = _count_int(value["count"], key)
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            total = _finite_sum(value[0], key)
            count = _count_int(value[1], key)
        else:
            raise ValueError(
                f"env_stats[{key!r}] must be a mapping with sum/count or a (sum, count) pair"
            )
        out[str(key)] = (total, count)
    return out


def _coerce_seed(seed: Any) -> int:
    if isinstance(seed, bool):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    try:
        return int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"seed must be an integer, got {seed!r}") from exc


def cluster_ratio_bootstrap(
    env_stats: Mapping[str, Any],
    *,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any] | None:
    """Task-weighted cluster ratio bootstrap over environment clusters."""
    n_boot_i = _validate_n_boot(n_boot)
    seed_i = _coerce_seed(seed)
    stats = _normalize_env_stats(env_stats)
    if not stats:
        return None
    keys = sorted(stats)
    sums = [stats[k][0] for k in keys]
    counts = [stats[k][1] for k in keys]
    total_r = sum(sums)
    total_n = sum(counts)
    if total_n <= 0:
        raise ValueError("cluster_ratio_bootstrap requires total count > 0")
    n = len(keys)
    rng = random.Random(seed_i)
    draws: list[float] = []
    for _ in range(n_boot_i):
        s = 0.0
        c = 0
        for _ in range(n):
            i = rng.randrange(n)
            s += sums[i]
            c += counts[i]
        draws.append(s / c if c else 0.0)
    draws.sort()
    return {
        "estimator": "cluster ratio (task-weighted sum(r)/sum(n))",
        "n_envs": n,
        "n_rows": total_n,
        "point": total_r / total_n,
        "ci95_low": _quantile(draws, 0.025),
        "ci95_high": _quantile(draws, 0.975),
        "n_boot": n_boot_i,
        "seed": seed_i,
    }


def paired_cluster_ratio_bootstrap(
    arm_a_by_env: Mapping[str, Any],
    arm_b_by_env: Mapping[str, Any],
    *,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any] | None:
    """Paired 80-env cluster ratio bootstrap for task-weighted Avg@4 difference.

    Inputs map env id -> ``{"sum": total_reward, "count": n_rows}`` (or a
    ``(sum, count)`` pair).  Both arms must cover exactly the same environments
    with identical per-environment row counts; missing/extra environments or
    count mismatches fail closed.  Point estimate and every draw are
    ``(sum_A - sum_B) / sum_n`` using the same resampled cluster indices for
    both arms (paired cluster ratio).
    """
    n_boot_i = _validate_n_boot(n_boot)
    seed_i = _coerce_seed(seed)
    a = _normalize_env_stats(arm_a_by_env)
    b = _normalize_env_stats(arm_b_by_env)
    if not a and not b:
        return None
    keys_a = set(a)
    keys_b = set(b)
    missing_in_b = sorted(keys_a - keys_b)
    missing_in_a = sorted(keys_b - keys_a)
    if missing_in_b or missing_in_a:
        raise ValueError(
            "paired_cluster_ratio_bootstrap requires identical env key sets: "
            f"missing_in_b={missing_in_b}, missing_in_a={missing_in_a}"
        )
    keys = sorted(a)
    mismatched = [
        (k, a[k][1], b[k][1]) for k in keys if a[k][1] != b[k][1]
    ]
    if mismatched:
        raise ValueError(
            "paired_cluster_ratio_bootstrap requires identical per-env counts: "
            f"{mismatched[:10]}"
        )
    n = len(keys)
    a_sum = [a[k][0] for k in keys]
    a_cnt = [a[k][1] for k in keys]
    b_sum = [b[k][0] for k in keys]
    total_a_n = sum(a_cnt)
    if total_a_n <= 0:
        raise ValueError("paired_cluster_ratio_bootstrap requires total count > 0")
    rng = random.Random(seed_i)
    draws: list[float] = []
    for _ in range(n_boot_i):
        sa = 0.0
        sb = 0.0
        c = 0
        for _ in range(n):
            i = rng.randrange(n)
            sa += a_sum[i]
            sb += b_sum[i]
            c += a_cnt[i]
        draws.append((sa - sb) / c if c else 0.0)
    draws.sort()
    total_a_r = sum(a_sum)
    total_b_r = sum(b_sum)
    point_a = total_a_r / total_a_n
    point_b = total_b_r / total_a_n
    point_diff = (total_a_r - total_b_r) / total_a_n
    return {
        "estimator": "paired cluster ratio bootstrap (task-weighted (sum r_A - sum r_B)/sum n)",
        "n_envs": n,
        "n_rows": total_a_n,
        "arm_a_point": point_a,
        "arm_b_point": point_b,
        "point_diff": point_diff,
        "ci95_low": _quantile(draws, 0.025),
        "ci95_high": _quantile(draws, 0.975),
        "n_boot": n_boot_i,
        "seed": seed_i,
    }


__all__ = [
    "cluster_ratio_bootstrap",
    "paired_cluster_ratio_bootstrap",
]
