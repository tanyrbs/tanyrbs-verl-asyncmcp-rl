"""Shared cluster-bootstrap statistics for AWM-Unseen evaluation.

The frozen AWM-Unseen pool has unequal cluster sizes: 10 envs x 4 tasks +
70 envs x 3 tasks = 250 tasks.  The headline Avg@4 is therefore task-weighted
``sum(r_task) / sum(rows)`` and its paired cluster bootstrap must use the
cluster ratio estimator (resample environments with replacement, then compute
``(sum r_A - sum r_B) / sum n`` per draw), NOT an equal-weighted mean of
per-env means.  The env-equal-weighted estimator remains available as a
secondary diagnostic only.
"""

from __future__ import annotations

import random
from typing import Any, Mapping


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("empty bootstrap draws")
    idx = max(0, min(len(sorted_vals) - 1, int(q * len(sorted_vals))))
    return sorted_vals[idx]


def _normalize_env_stats(
    env_stats: Mapping[str, Any],
) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    for key, value in env_stats.items():
        if isinstance(value, Mapping):
            total = float(value.get("sum", 0.0) or 0.0)
            count = int(value.get("count", 0) or 0)
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            total = float(value[0] or 0.0)
            count = int(value[1] or 0)
        else:
            raise ValueError(
                f"env_stats[{key!r}] must be a mapping with sum/count or a (sum, count) pair"
            )
        if count < 0:
            raise ValueError(f"env_stats[{key!r}].count must be non-negative, got {count}")
        out[str(key)] = (total, count)
    return out


def cluster_ratio_bootstrap(
    env_stats: Mapping[str, Any],
    *,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any] | None:
    """Task-weighted cluster ratio bootstrap over environment clusters."""
    stats = _normalize_env_stats(env_stats)
    if not stats:
        return None
    keys = sorted(stats)
    sums = [stats[k][0] for k in keys]
    counts = [stats[k][1] for k in keys]
    n = len(keys)
    rng = random.Random(int(seed))
    draws: list[float] = []
    for _ in range(int(n_boot)):
        s = 0.0
        c = 0
        for _ in range(n):
            i = rng.randrange(n)
            s += sums[i]
            c += counts[i]
        draws.append(s / c if c else 0.0)
    draws.sort()
    total_r = sum(sums)
    total_n = sum(counts)
    return {
        "estimator": "cluster ratio (task-weighted sum(r)/sum(n))",
        "n_envs": n,
        "point": total_r / total_n if total_n else None,
        "ci95_low": _quantile(draws, 0.025),
        "ci95_high": _quantile(draws, 0.975),
        "n_boot": int(n_boot),
        "seed": int(seed),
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
    ``(sum, count)`` pair).  Only environments present in both arms are paired.
    Point estimate and every draw are ``(sum_A - sum_B) / sum_n`` using the same
    resampled cluster indices for both arms (paired cluster ratio).
    """
    a = _normalize_env_stats(arm_a_by_env)
    b = _normalize_env_stats(arm_b_by_env)
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    n = len(keys)
    a_sum = [a[k][0] for k in keys]
    a_cnt = [a[k][1] for k in keys]
    b_sum = [b[k][0] for k in keys]
    b_cnt = [b[k][1] for k in keys]
    rng = random.Random(int(seed))
    draws: list[float] = []
    for _ in range(int(n_boot)):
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
    total_a_r, total_a_n = sum(a_sum), sum(a_cnt)
    total_b_r, total_b_n = sum(b_sum), sum(b_cnt)
    point_a = total_a_r / total_a_n if total_a_n else None
    point_b = total_b_r / total_b_n if total_b_n else None
    point_diff = (
        (total_a_r / total_a_n - total_b_r / total_b_n)
        if total_a_n and total_b_n
        else None
    )
    return {
        "estimator": "paired cluster ratio bootstrap (task-weighted (sum r_A - sum r_B)/sum n)",
        "n_envs": n,
        "arm_a_point": point_a,
        "arm_b_point": point_b,
        "point_diff": point_diff,
        "ci95_low": _quantile(draws, 0.025),
        "ci95_high": _quantile(draws, 0.975),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


__all__ = [
    "cluster_ratio_bootstrap",
    "paired_cluster_ratio_bootstrap",
]
