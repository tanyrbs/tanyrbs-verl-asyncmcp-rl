"""Trajectory finished/failure partition routing contracts for gate5b."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from .contract_core import Gate5bContractError


def _rollout_evidence_key(rec: Mapping[str, Any], result: Mapping[str, Any], idx: int) -> str:
    """Resolve a rollout-unique evidence key (prompt_id + traj_id).

    Prompt-level ``uid`` values are reused across n rollouts of one prompt and
    must never collapse distinct reward records in the finished partition.
    Explicit ``evidence_uid`` / TQ trajectory keys are preferred; otherwise
    ``prompt_id::traj_id`` is derived when available.
    """
    traj = result.get("gate5b_traj") if isinstance(result.get("gate5b_traj"), Mapping) else {}
    for src in (rec, result, traj):
        for key in ("evidence_uid", "trajectory_key"):
            val = src.get(key)
            if val not in (None, ""):
                return str(val)
    pid = None
    tid = None
    for src in (rec, result, traj):
        if pid is None:
            pid = src.get("prompt_id")
        if tid is None:
            tid = src.get("traj_id")
    if pid not in (None, "") and tid not in (None, ""):
        return f"{pid}::{tid}"
    for src in (rec, result):
        for key in ("key", "uid"):
            val = src.get(key)
            if val not in (None, ""):
                return str(val)
    if pid not in (None, ""):
        return str(pid)
    return f"record_{idx}"


def route_trajectory_partitions(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Route trajectories to finished vs failure_keys, never leaking 5xx into finished.

    Keys are rollout-unique: duplicate prompt-level uids are disambiguated via
    prompt_id::traj_id (or an ordinal suffix as last resort) so n rollouts of a
    prompt never overwrite each other in ``finished``.
    """
    finished: dict[str, dict[str, Any]] = {}
    failure_keys: set[str] = set()
    seen_keys: set[str] = set()
    for idx, rec in enumerate(records):
        result = rec.get("result", rec.get("reward_extra_info", rec)) or {}
        if not isinstance(result, Mapping):
            result = {}
        raw_key = rec.get("key")
        key = str(raw_key) if raw_key not in (None, "") else _rollout_evidence_key(rec, result, idx)
        if key in seen_keys:
            alt = _rollout_evidence_key(rec, result, idx)
            if alt != key and alt not in seen_keys:
                key = alt
            elif alt in seen_keys or alt == key:
                base = key
                suffix = 2
                while f"{base}__{suffix}" in seen_keys:
                    suffix += 1
                key = f"{base}__{suffix}"
        seen_keys.add(key)
        infra_5xx = bool(
            rec.get("infra_5xx", False)
            or result.get("infra_5xx", False)
            or str(result.get("failure_reason", "")).lower() in {"http_5xx", "5xx", "infra_5xx"}
        )
        r_task = result.get("r_task", rec.get("r_task", None))
        r_task_ok = isinstance(r_task, (int, float)) and not isinstance(r_task, bool) and math.isfinite(float(r_task))
        if infra_5xx:
            failure_keys.add(key)
            continue
        if not r_task_ok:
            # Missing/None/NaN metric must also fail closed, never enter finished partition.
            failure_keys.add(key)
            continue
        info = dict(result)
        info["r_task"] = float(r_task)
        info.setdefault("infra_5xx", False)
        finished[key] = info
    return {"finished": finished, "failure_keys": failure_keys}


def assert_finished_partition_clean(finished: Mapping[str, Mapping[str, Any]]) -> None:
    for key, info in finished.items():
        if info.get("infra_5xx", False):
            raise Gate5bContractError(f"infra_5xx trajectory leaked into finished partition: {key}")
        r_task = info.get("r_task", None)
        if not isinstance(r_task, (int, float)) or isinstance(r_task, bool) or not math.isfinite(float(r_task)):
            raise Gate5bContractError(f"finished trajectory {key} has invalid r_task={r_task!r}")
