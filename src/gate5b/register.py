"""Plugin registration for verl@9cd40aa v1 (driver + actor workers).

Loaded by the 4-file patch under ``GATE5B_ENABLE_PLUGIN=1`` (NO sitecustomize):
- ``verl/trainer/ppo/v1/trainer_base.py`` imports this module on driver/worker
  startup and calls ``v1_advantage_hook`` from ``_compute_advantage``;
- ``verl/trainer/ppo/score_centering.py`` imports this module in actor workers.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

from .gvpo_taca import (
    compute_group_centered_advantages,
    compute_gvpo_taca_advantages,
    gate5b_adv_est,
    trajectory_from_dict,
)

logger = logging.getLogger(__name__)

GATE5B_ADV_NAME = "gvpo_turn_drgrpo"
FAIL_CLOSED_MSG = (
    "gate5b fail-closed: gvpo_turn_drgrpo requires gate5b_traj in extra_fields; "
    "refusing silent fallback to vanilla verl advantage"
)
_REGISTERED = False
_LAST_ERROR: str | None = None
_ADV_HOOK_STATS: dict[str, Any] = {
    "call_count": 0,
    "success_count": 0,
    "fallback_count": 0,
    "failure_count": 0,
    "gvpo_taca_invoked": False,
    "last_metrics": None,
    "last_error": None,
}


def get_advantage_hook_stats() -> dict[str, Any]:
    """Return runtime telemetry for v1_advantage_hook (anti-false-green checks)."""
    import copy

    return copy.deepcopy(_ADV_HOOK_STATS)


def reset_advantage_hook_stats() -> None:
    _ADV_HOOK_STATS.update(
        {
            "call_count": 0,
            "success_count": 0,
            "fallback_count": 0,
            "failure_count": 0,
            "gvpo_taca_invoked": False,
            "last_metrics": None,
            "last_error": None,
        }
    )


def _extract_adv_estimator(config: Any, kwargs: dict[str, Any]) -> str | None:
    explicit = kwargs.get("adv_estimator")
    if explicit:
        return str(explicit)
    if config is None:
        return None
    if isinstance(config, dict):
        if config.get("adv_estimator"):
            return str(config["adv_estimator"])
        algo = config.get("algorithm")
        if isinstance(algo, dict) and algo.get("adv_estimator"):
            return str(algo["adv_estimator"])
        return None
    algo = getattr(config, "algorithm", None)
    if algo is not None:
        val = None
        if hasattr(algo, "get"):
            try:
                val = algo.get("adv_estimator", None)
            except Exception:  # noqa: BLE001
                val = None
        if val is None:
            val = getattr(algo, "adv_estimator", None)
        if val:
            return str(val)
    try:
        val = config.get("adv_estimator", None)
    except Exception:  # noqa: BLE001
        val = None
    if val is None:
        val = getattr(config, "adv_estimator", None)
    return str(val) if val else None


def _extract_records_from_extra_items(extras: Any) -> list[Any]:
    if extras is None:
        return []
    if isinstance(extras, dict):
        extras_list = [extras]
    elif hasattr(extras, "tolist") and not isinstance(extras, list):
        try:
            extras_list = extras.tolist()
        except Exception:  # noqa: BLE001
            extras_list = list(extras)
    else:
        extras_list = list(extras)
    raw_records: list[Any] = []
    for extra in extras_list:
        item = getattr(extra, "data", extra)
        if not isinstance(item, dict):
            continue
        # reward_extra_info["gate5b_traj"] is the post-reward authoritative
        # trajectory (Track B +0.5/-1.0, had_hallucinated_tool override).
        # The top-level agent-loop copy predates reward sync and must only be
        # used when the reward copy is absent.
        rinfo = item.get("reward_extra_info", {})
        if isinstance(rinfo, dict) and isinstance(rinfo.get("gate5b_traj"), dict):
            raw_records.append(rinfo["gate5b_traj"])
        elif isinstance(item.get("gate5b_traj"), dict):
            raw_records.append(item["gate5b_traj"])
    return raw_records


def register_plugin(*, raise_on_error: bool = False) -> bool:
    """Register ``gvpo_turn_drgrpo`` in verl's ADV_ESTIMATOR_REGISTRY."""
    global _REGISTERED, _LAST_ERROR
    try:
        from verl.trainer.ppo import core_algos

        registry = getattr(core_algos, "ADV_ESTIMATOR_REGISTRY", None)
        if registry is None:
            raise RuntimeError("verl core_algos.ADV_ESTIMATOR_REGISTRY missing")
        if GATE5B_ADV_NAME not in registry:
            core_algos.register_adv_est(GATE5B_ADV_NAME)(gate5b_adv_est)
        _REGISTERED = True
        _LAST_ERROR = None
        return True
    except Exception as exc:  # noqa: BLE001
        _LAST_ERROR = f"{type(exc).__name__}: {exc}"
        if raise_on_error:
            raise
        logger.debug("gate5b plugin registration skipped: %s", _LAST_ERROR)
        return False


def is_registered() -> bool:
    return _REGISTERED


def last_registration_error() -> str | None:
    return _LAST_ERROR


def v1_advantage_hook(
    *,
    data: Any = None,
    batch_keys: list[str] | None = None,
    response_mask: torch.Tensor | None = None,
    config: Any = None,
    records: list[Any] | None = None,
    extra_fields: Any = None,
    strict: bool | None = None,
    allow_fallback: bool = False,
    adv_estimator: str | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fail-closed hook used by patched trainer_base._compute_advantage.

    Under ``GATE5B_ENABLE_PLUGIN=1`` and ``adv_estimator ==
    "gvpo_turn_drgrpo"`` (or explicit ``strict=True``), missing
    ``gate5b_traj`` / TransferQueue failure raises ``RuntimeError`` instead of
    silently returning ``None``. ``allow_fallback=True`` is honored only for
    non-``gvpo_turn_drgrpo`` configs or explicit unit-test fallback calls.
    """
    _ADV_HOOK_STATS["call_count"] += 1
    env_enabled = os.environ.get("GATE5B_ENABLE_PLUGIN") == "1"
    estimator = _extract_adv_estimator(config, {"adv_estimator": adv_estimator})
    if estimator is None and env_enabled:
        estimator = GATE5B_ADV_NAME
    is_gvpo = estimator == GATE5B_ADV_NAME
    strict_effective = env_enabled if strict is None else bool(strict)
    fail_closed = is_gvpo or (strict_effective and not (allow_fallback and not is_gvpo))

    def _fail(detail: str | None = None) -> None:
        _ADV_HOOK_STATS["failure_count"] += 1
        _ADV_HOOK_STATS["last_error"] = detail or FAIL_CLOSED_MSG
        raise RuntimeError(FAIL_CLOSED_MSG)

    raw_records: list[Any] = []
    if records is not None:
        raw_records = list(records)
    elif extra_fields is not None:
        raw_records = _extract_records_from_extra_items(extra_fields)
    elif batch_keys is not None and data is not None:
        try:
            import transfer_queue as tq

            partition_id = getattr(data, "partition_id", None) or kwargs.get("partition_id", "train")
            fields = tq.kv_batch_get(keys=batch_keys, partition_id=partition_id, select_fields=["extra_fields"])
            raw_records = _extract_records_from_extra_items(fields["extra_fields"])
        except Exception as exc:  # noqa: BLE001
            if fail_closed:
                _fail(f"transfer_queue retrieval failed: {exc}")
            _ADV_HOOK_STATS["fallback_count"] += 1
            _ADV_HOOK_STATS["last_error"] = f"transfer_queue retrieval failed: {exc}"
            return None
    if not raw_records:
        if fail_closed:
            _fail("gate5b_traj missing from extra_fields/reward_extra_info")
        _ADV_HOOK_STATS["fallback_count"] += 1
        _ADV_HOOK_STATS["last_error"] = "gate5b_traj missing (fallback allowed for non-gvpo)"
        return None
    trajs = [trajectory_from_dict(r) if isinstance(r, dict) else r for r in raw_records]
    cfg = getattr(config, "gate5b", None) if config is not None else None
    if cfg is None and isinstance(config, dict):
        cfg = config.get("gate5b", {})

    def _cfg(name: str, default: Any) -> Any:
        if cfg is None:
            return default
        try:
            return cfg.get(name, default)
        except Exception:  # noqa: BLE001
            return getattr(cfg, name, default)

    if response_mask is None:
        if data is not None and hasattr(data, "batch") and "response_mask" in data.batch:
            response_mask = data.batch["response_mask"]
        elif data is not None and isinstance(data, dict) and "response_mask" in data:
            response_mask = data["response_mask"]
        else:
            if fail_closed:
                _fail("response_mask missing")
            _ADV_HOOK_STATS["fallback_count"] += 1
            return None
    advantage_mode = str(_cfg("advantage_mode", "group_centered") or "group_centered").strip().lower()
    if advantage_mode == "gvpo_taca":
        kept, adv_list, metrics = compute_gvpo_taca_advantages(
            trajs,
            b_exec=float(_cfg("b_exec", 0.20)),
            b_exec_enabled=bool(_cfg("b_exec_enabled", False)),
            c_hard=float(_cfg("c_hard", 0.25)),
            b_max=float(_cfg("b_max", 0.20)),
            a_clip=float(_cfg("a_clip", 2.5)),
        )
    elif advantage_mode == "group_centered":
        kept, adv_list, metrics = compute_group_centered_advantages(trajs)
    else:
        if fail_closed:
            _fail(f"unknown advantage_mode={advantage_mode!r}")
        _ADV_HOOK_STATS["fallback_count"] += 1
        return None
    taca_invoked = advantage_mode == "gvpo_taca"
    _ADV_HOOK_STATS["gvpo_taca_invoked"] = taca_invoked
    _ADV_HOOK_STATS["success_count"] += 1
    _ADV_HOOK_STATS["last_metrics"] = dict(metrics)
    _ADV_HOOK_STATS["last_error"] = None
    advantages_finite = bool(all(torch.isfinite(a).all().item() for a in adv_list))
    advantages_abs_sum = float(sum(float(a.abs().sum().item()) for a in adv_list))
    r_tasks = [float(t.r_task) for t in trajs]
    degenerate_all_equal = bool(r_tasks) and len(set(r_tasks)) == 1
    try:
        from .evidence_collector import append_adv_hook_evidence

        append_adv_hook_evidence(
            {
                "gvpo_taca_invoked": taca_invoked,
                "advantage_mode": advantage_mode,
                "metrics": dict(metrics),
                "num_records": len(trajs),
                "kept_records": len(kept),
                "kept_groups": float(metrics.get("kept_groups", 0.0) or 0.0),
                "advantages_finite": advantages_finite,
                "advantages_abs_sum": advantages_abs_sum,
                "degenerate_all_equal": degenerate_all_equal,
            }
        )
    except Exception:  # noqa: BLE001
        pass
    mask = response_mask.bool()
    adv = torch.zeros(mask.shape, dtype=torch.float32, device=mask.device)
    kept_map = {(t.prompt_id, t.traj_id): a for t, a in zip(kept, adv_list, strict=True)}
    n = min(mask.shape[0], len(trajs))
    for row in range(n):
        tr = trajs[row]
        a = kept_map.get((tr.prompt_id, tr.traj_id))
        if a is None:
            continue
        m = min(int(a.numel()), mask.shape[1])
        adv[row, :m] = a[:m].to(adv.device)
    adv = adv * mask.float()
    return adv, adv.clone()


def maybe_register_from_env() -> bool:
    """Register only when explicitly enabled by runtime_env."""
    if os.environ.get("GATE5B_ENABLE_PLUGIN") != "1":
        return False
    return register_plugin()


if os.environ.get("GATE5B_ENABLE_PLUGIN") == "1":
    maybe_register_from_env()

__all__ = [
    "FAIL_CLOSED_MSG",
    "GATE5B_ADV_NAME",
    "gate5b_adv_est",
    "get_advantage_hook_stats",
    "is_registered",
    "last_registration_error",
    "maybe_register_from_env",
    "register_plugin",
    "reset_advantage_hook_stats",
    "v1_advantage_hook",
]
