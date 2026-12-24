"""Plugin registration for verl@9cd40aa v1 (driver + actor workers).

Loaded by the formal 9-file verl plugin integration under ``GATE5B_ENABLE_PLUGIN=1`` (NO sitecustomize):
- ``verl/trainer/ppo/v1/trainer_base.py`` imports this module on driver/worker
  startup and calls ``v1_advantage_hook`` from ``_compute_advantage``;
- ``verl/workers/engine_workers.py`` & ``verl/trainer/ppo/score_centering.py``
  register ``gvpo_turn_drgrpo`` and the 5 first-class ``async_*`` policy losses.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any

import torch

from .gvpo_taca import (
    classify_turns,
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
_FILTER_GROUPS_R_TASK_WARNED = False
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


def _lookup_config_path(config: Any, dotted: str, default: Any = None) -> Any:
    node = config
    for part in dotted.split("."):
        if node is None:
            return default
        if isinstance(node, dict):
            if part not in node:
                return default
            node = node[part]
            continue
        try:
            if hasattr(node, "__contains__") and part in node:
                node = node[part]
            elif hasattr(node, part):
                node = getattr(node, part)
            else:
                return default
        except Exception:  # noqa: BLE001
            return default
    return default if node is None else node


def _normalize_extra_items(extra_fields: Any) -> list[Any]:
    """Normalize extra_fields into a row-ordered list of per-row items.

    Missing/non-dict entries are preserved as ``None`` so row alignment is
    never silently compacted.
    """
    if extra_fields is None:
        return []
    if isinstance(extra_fields, dict):
        extras_list: Any = [extra_fields]
    elif hasattr(extra_fields, "tolist") and not isinstance(extra_fields, list):
        try:
            extras_list = extra_fields.tolist()
        except Exception:  # noqa: BLE001
            extras_list = list(extra_fields)
    else:
        extras_list = list(extra_fields)
    if not isinstance(extras_list, (list, tuple)):
        extras_list = [extras_list]
    items: list[Any] = []
    for extra in extras_list:
        items.append(getattr(extra, "data", extra))
    return items


def _extract_rows_from_items(
    items: list[Any],
    *,
    allow_legacy_top_level_traj: bool = False,
) -> list[Any]:
    rows: list[Any] = []
    for item in items:
        if not isinstance(item, dict):
            rows.append(None)
            continue
        rinfo = item.get("reward_extra_info")
        traj = None
        if isinstance(rinfo, dict) and isinstance(rinfo.get("gate5b_traj"), dict):
            traj = rinfo["gate5b_traj"]
        elif allow_legacy_top_level_traj and isinstance(item.get("gate5b_traj"), dict):
            traj = item["gate5b_traj"]
        rows.append(traj)
    return rows


def _extract_extra_rows(
    extra_fields: Any,
    *,
    allow_legacy_top_level_traj: bool = False,
) -> list[Any]:
    """Strict row-aligned gate5b_traj extraction.

    Preserves row count (never drops missing entries), reads only
    ``item["reward_extra_info"]["gate5b_traj"]``, and forbids silent fallback
    to top-level ``item["gate5b_traj"]`` unless explicitly allowed.
    """
    return _extract_rows_from_items(
        _normalize_extra_items(extra_fields),
        allow_legacy_top_level_traj=allow_legacy_top_level_traj,
    )


def _extract_records_from_extra_items(
    extras: Any,
    *,
    allow_legacy_top_level_traj: bool = False,
) -> list[Any]:
    """Backward-compatible helper returning only present dict records."""
    return [
        r
        for r in _extract_extra_rows(
            extras, allow_legacy_top_level_traj=allow_legacy_top_level_traj
        )
        if isinstance(r, dict)
    ]


def _parse_trajectory_key(key: Any) -> tuple[str, int, int] | None:
    """Parse a TransferQueue trajectory key into ``(uid, sid, idx)``."""
    text = str(key)
    parsed = None
    try:
        from verl.trainer.ppo.v1 import tq_schema

        parsed = tq_schema.parse_trajectory_key(text)
    except Exception:  # noqa: BLE001
        parsed = None
    if parsed is not None:
        try:
            return str(parsed[0]), int(parsed[1]), int(parsed[2])
        except Exception:  # noqa: BLE001
            parsed = None
    parts = text.rsplit("_", 2)
    if len(parts) == 3:
        try:
            return str(parts[0]), int(parts[1]), int(parts[2])
        except (TypeError, ValueError):
            pass
    if text.startswith("pad"):
        return text, 0, 0
    return None


def register_plugin(*, raise_on_error: bool = False) -> bool:
    """Register ``gvpo_turn_drgrpo`` and AsyncMCP policy losses in verl registries."""
    global _REGISTERED, _LAST_ERROR
    try:
        from verl.trainer.ppo import core_algos

        registry = getattr(core_algos, "ADV_ESTIMATOR_REGISTRY", None)
        if registry is None:
            raise RuntimeError("verl core_algos.ADV_ESTIMATOR_REGISTRY missing")
        if GATE5B_ADV_NAME not in registry:
            core_algos.register_adv_est(GATE5B_ADV_NAME)(gate5b_adv_est)
        from .losses.policy_losses import register_asyncmcp_policy_losses

        register_asyncmcp_policy_losses(overwrite=False, registry=getattr(core_algos, "POLICY_LOSS_REGISTRY", None))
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
    metrics_out: dict[str, Any] | None = None,
    allow_legacy_top_level_traj: bool = False,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fail-closed hook used by patched trainer_base._compute_advantage.

    Under ``GATE5B_ENABLE_PLUGIN=1`` and ``adv_estimator ==
    "gvpo_turn_drgrpo"`` (or explicit ``strict=True``), alignment/validation
    failures raise ``RuntimeError`` instead of silently returning ``None``.
    ``allow_fallback=True`` is honored only for non-``gvpo_turn_drgrpo``
    configs or explicit unit-test fallback calls.
    """
    global _FILTER_GROUPS_R_TASK_WARNED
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
        raise RuntimeError(f"{FAIL_CLOSED_MSG}: {detail}" if detail else FAIL_CLOSED_MSG)

    class _HookFallback(Exception):
        pass

    def _abort(detail: str) -> None:
        if fail_closed:
            _fail(detail)
        _ADV_HOOK_STATS["fallback_count"] += 1
        _ADV_HOOK_STATS["last_error"] = detail
        raise _HookFallback()

    try:
        # --- resolve row source (preserve row order/count) ---
        direct_records = records is not None
        raw_records_list: list[Any] | None = None
        extra_items: list[Any] | None = None
        extra_rows: list[Any] | None = None
        if direct_records:
            raw_records_list = list(records)  # type: ignore[arg-type]
            if not raw_records_list:
                _abort("gate5b_traj missing from records")
        elif extra_fields is not None:
            extra_items = _normalize_extra_items(extra_fields)
            extra_rows = _extract_rows_from_items(
                extra_items, allow_legacy_top_level_traj=allow_legacy_top_level_traj
            )
        elif batch_keys is not None and data is not None:
            try:
                import transfer_queue as tq

                partition_id = getattr(data, "partition_id", None) or kwargs.get("partition_id", "train")
                fields = tq.kv_batch_get(keys=batch_keys, partition_id=partition_id, select_fields=["extra_fields"])
                raw_extra = fields["extra_fields"]
            except Exception as exc:  # noqa: BLE001
                _abort(f"transfer_queue retrieval failed: {exc}")
            extra_items = _normalize_extra_items(raw_extra)
            extra_rows = _extract_rows_from_items(
                extra_items, allow_legacy_top_level_traj=allow_legacy_top_level_traj
            )
        else:
            _abort("gate5b_traj missing from extra_fields/reward_extra_info")

        # --- resolve/validate response_mask ---
        if response_mask is None:
            if data is not None and hasattr(data, "batch") and "response_mask" in data.batch:
                response_mask = data.batch["response_mask"]
            elif data is not None and isinstance(data, dict) and "response_mask" in data:
                response_mask = data["response_mask"]
            else:
                _abort("response_mask missing")
        if not isinstance(response_mask, torch.Tensor):
            try:
                response_mask = torch.as_tensor(response_mask)
            except Exception as exc:  # noqa: BLE001
                _abort(f"response_mask invalid: {exc}")
        if response_mask.ndim != 2:
            _abort(f"response_mask must be 2D, got shape={tuple(response_mask.shape)}")
        bsz = int(response_mask.shape[0])
        tlen = int(response_mask.shape[1])
        mask_bool = response_mask.bool()

        batch_keys_list: list[Any] | None = None
        if batch_keys is not None:
            batch_keys_list = list(batch_keys)
            if len(batch_keys_list) != bsz:
                _abort(f"batch_keys length {len(batch_keys_list)} != batch size {bsz}")

        if direct_records:
            assert raw_records_list is not None
            if len(raw_records_list) != bsz:
                _abort(f"records length {len(raw_records_list)} != batch size {bsz}")
        else:
            assert extra_rows is not None
            if len(extra_rows) != bsz:
                _abort(f"extra_fields rows {len(extra_rows)} != batch size {bsz}")

        # --- per-row padding / alignment / identity validation ---
        row_infos: list[dict[str, Any]] = []
        trajs: list[Any] = []
        canonical_seen: dict[tuple[str, str], int] = {}
        num_padding_rows = 0

        for row in range(bsz):
            parsed_key: tuple[str, int, int] | None = None
            if batch_keys_list is not None:
                parsed_key = _parse_trajectory_key(batch_keys_list[row])
                if parsed_key is None:
                    _abort(f"row {row}: unparseable batch_key={batch_keys_list[row]!r}")

            mask_empty = not bool(mask_bool[row].any().item())
            if batch_keys_list is not None:
                assert parsed_key is not None
                uid, sid, idx = parsed_key
                if str(uid).startswith("pad"):
                    num_padding_rows += 1
                    continue
                if mask_empty:
                    _abort(f"row {row}: non-padding row has all-zero response_mask (key={batch_keys_list[row]!r})")
            else:
                uid = sid = idx = None
                if mask_empty:
                    num_padding_rows += 1
                    continue

            raw_traj = raw_records_list[row] if direct_records else extra_rows[row]  # type: ignore[index]
            if isinstance(raw_traj, dict):
                try:
                    rec = trajectory_from_dict(raw_traj)
                except Exception as exc:  # noqa: BLE001
                    _abort(f"row {row}: invalid gate5b_traj dict: {exc}")
            elif (
                hasattr(raw_traj, "response_mask")
                and hasattr(raw_traj, "turns")
                and not isinstance(raw_traj, (str, bytes))
            ):
                rec = raw_traj
            else:
                _abort(f"row {row}: missing/invalid reward_extra_info.gate5b_traj")

            # mask consistency / span validation
            if not (0 < int(rec.response_len) <= tlen):
                _abort(f"row {row}: response_len={rec.response_len} out of range 1..{tlen}")
            if len(rec.response_mask) != int(rec.response_len):
                _abort(
                    f"row {row}: response_mask length {len(rec.response_mask)} != response_len {rec.response_len}"
                )
            mask_row_list = [int(x) for x in response_mask[row, : rec.response_len].tolist()]
            rec_mask_list = [int(x) for x in rec.response_mask]
            if mask_row_list != rec_mask_list:
                _abort(f"row {row}: response_mask prefix mismatch for {rec.prompt_id}/{rec.traj_id}")
            if bool(mask_bool[row, rec.response_len :].any().item()):
                _abort(f"row {row}: response_mask has 1s beyond response_len={rec.response_len}")
            if not any(x != 0 for x in rec_mask_list):
                _abort(f"row {row}: response_mask is all zero")

            span_idxs: set[int] = set()
            prev_turn_idx: int | None = None
            for sp in rec.turns:
                if prev_turn_idx is not None and sp.turn_idx <= prev_turn_idx:
                    _abort(
                        f"row {row}: turn_idx not strictly increasing/unique "
                        f"({prev_turn_idx} -> {sp.turn_idx})"
                    )
                prev_turn_idx = sp.turn_idx
                span_idxs.add(sp.turn_idx)
                if not (0 <= sp.start_tok <= sp.end_tok <= rec.response_len):
                    _abort(
                        f"row {row}: invalid span [{sp.start_tok}, {sp.end_tok}) for response_len={rec.response_len}"
                    )
                for t in range(sp.start_tok, sp.end_tok):
                    if int(rec.response_mask[t]) != 1:
                        _abort(f"row {row}: span turn {sp.turn_idx} covers response_mask==0 token {t}")
            for sp in rec.turns:
                for tool_rec in sp.tool_records:
                    if tool_rec.turn_idx not in span_idxs:
                        _abort(f"row {row}: tool_record turn_idx={tool_rec.turn_idx} has no matching TurnSpan")

            raw_prompt_id = str(rec.prompt_id)
            raw_traj_id = str(rec.traj_id)
            if batch_keys_list is not None:
                assert uid is not None and sid is not None and idx is not None
                rec.prompt_id = str(uid)
                rec.traj_id = f"{sid}:{idx}"
            canon_key = (rec.prompt_id, rec.traj_id)
            if canon_key in canonical_seen:
                _abort(
                    f"row {row}: duplicate canonical identity {canon_key!r} "
                    f"(first at row {canonical_seen[canon_key]})"
                )
            canonical_seen[canon_key] = row
            trajs.append(rec)
            row_infos.append(
                {
                    "row": row,
                    "rec": rec,
                    "raw_prompt_id": raw_prompt_id,
                    "raw_traj_id": raw_traj_id,
                    "uid": uid if batch_keys_list is not None else rec.prompt_id,
                    "sid": sid,
                    "idx": idx,
                    "item": (
                        extra_items[row]
                        if extra_items is not None and row < len(extra_items)
                        else None
                    ),
                }
            )

        # --- resolve config ---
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

        advantage_mode = str(_cfg("advantage_mode", "gvpo_taca") or "gvpo_taca").strip().lower()
        include_first_404 = bool(_cfg("include_first_404", False))
        b_exec = float(_cfg("b_exec", 0.20))
        b_exec_enabled = bool(_cfg("b_exec_enabled", True))
        c_hard = float(_cfg("c_hard", 0.25))
        b_max = float(_cfg("b_max", 0.0))
        a_clip = float(_cfg("a_clip", 2.5))
        match_protect_alpha = float(_cfg("match_protect_alpha", 0.0))
        match_protect_redistrib_cap = float(_cfg("match_protect_redistrib_cap", 0.0))
        raw_match_protect_min_k = _cfg("match_protect_min_k", 2)
        match_protect_min_k = (
            2
            if isinstance(raw_match_protect_min_k, bool)
            else int(raw_match_protect_min_k)
        )
        boundary_adv_weight = float(_cfg("boundary_adv_weight", 1.0))

        def _cfg_taca_v3(name: str, default: float, lo: float, hi: float) -> float:
            raw = _cfg(name, default)
            if raw is None or isinstance(raw, bool):
                _abort(
                    f"gate5b fail-closed: gate5b.{name} must be a finite number in [{lo}, {hi}], "
                    f"got {raw!r}"
                )
            try:
                val = float(raw)
            except (TypeError, ValueError):
                _abort(f"gate5b fail-closed: gate5b.{name} must be numeric, got {raw!r}")
                raise AssertionError("unreachable")
            if not math.isfinite(val) or val < lo or val > hi:
                _abort(
                    f"gate5b fail-closed: gate5b.{name} must be finite and in [{lo}, {hi}], "
                    f"got {raw!r}"
                )
            return val

        taca_v3_strength = _cfg_taca_v3("taca_v3_strength", 0.0, 0.0, 3.0)
        taca_v3_text_weight = _cfg_taca_v3("taca_v3_text_weight", 1.0, 0.1, 1.0)
        zv_fault_budget_ratio = _cfg_taca_v3("zv_fault_budget_ratio", 0.0, 0.0, 0.20)
        zv_fault_c_zv = _cfg_taca_v3("zv_fault_c_zv", 0.15, 0.0, 0.50)
        if zv_fault_budget_ratio > 0.0 and zv_fault_c_zv <= 0.0:
            _abort(
                "gate5b fail-closed: zv_fault_budget_ratio>0 requires zv_fault_c_zv>0 "
                f"(got ratio={zv_fault_budget_ratio}, zv_fault_c_zv={zv_fault_c_zv})"
            )

        filter_groups_enable = _lookup_config_path(
            config, "algorithm.filter_groups.enable", None
        )
        filter_groups_metric = _lookup_config_path(
            config, "algorithm.filter_groups.metric", None
        )
        if taca_v3_strength > 0.0 or zv_fault_budget_ratio > 0.0:
            if advantage_mode != "gvpo_taca":
                _abort(
                    "gate5b fail-closed: taca_v3_strength>0 or zv_fault_budget_ratio>0 "
                    f"requires advantage_mode='gvpo_taca', got {advantage_mode!r}"
                )
            if match_protect_redistrib_cap > 0.0:
                _abort(
                    "gate5b fail-closed: match_protect_redistrib_cap>0 conflicts with "
                    "taca_v3_strength/zv_fault_budget_ratio"
                )
        if taca_v3_strength > 0.0 and (
            match_protect_alpha > 0.0
            or c_hard > 0.0
            or b_exec_enabled
            or b_max > 0.0
        ):
            _abort(
                "gate5b fail-closed: taca_v3_strength>0 requires legacy TACA-v1/v2 switches "
                "disabled: match_protect_alpha=0.0, c_hard=0.0, b_exec_enabled=false, b_max=0.0; "
                f"got alpha={match_protect_alpha}, c_hard={c_hard}, "
                f"b_exec_enabled={b_exec_enabled}, b_max={b_max}"
            )
        if zv_fault_budget_ratio > 0.0:
            if c_hard > 0.0 or b_exec_enabled:
                _abort(
                    "gate5b fail-closed: zv_fault_budget_ratio>0 requires c_hard=0.0 and "
                    f"b_exec_enabled=false; got c_hard={c_hard}, b_exec_enabled={b_exec_enabled}"
                )
            if (
                filter_groups_enable is True
                and str(filter_groups_metric or "").strip().lower() == "r_task"
            ):
                _abort(
                    "gate5b fail-closed: zv_fault_budget_ratio>0 conflicts with "
                    "algorithm.filter_groups.enable=true & metric='r_task'"
                )
        zero_var_groups_filtered_by_r_task = bool(
            filter_groups_enable is True
            and filter_groups_metric == "r_task"
        )
        if zero_var_groups_filtered_by_r_task and not _FILTER_GROUPS_R_TASK_WARNED:
            _FILTER_GROUPS_R_TASK_WARNED = True
            logger.warning(
                "gate5b filter_groups guard: algorithm.filter_groups.enable=true with "
                "metric='r_task' filters zero-variance (0/8 all-fail and 8/8 all-pass) "
                "groups before advantage computation (advantage_mode=%r). Proceeding "
                "(Scheme B r_task ablation); manifest records "
                "zero_var_groups_filtered_by_r_task=true.",
                advantage_mode,
            )

        rollout_n_raw = _lookup_config_path(config, "actor_rollout_ref.rollout.n", None)
        rollout_n: int | None = None
        if rollout_n_raw is not None and not isinstance(rollout_n_raw, bool):
            try:
                rollout_n = int(rollout_n_raw)
            except (TypeError, ValueError):
                rollout_n = None
        if rollout_n is not None and rollout_n <= 0:
            rollout_n = None

        taca_v3_diag: dict[Any, Any] = {}
        if advantage_mode == "gvpo_taca":
            try:
                kept, adv_list, metrics = compute_gvpo_taca_advantages(
                    trajs,
                    b_exec=b_exec,
                    b_exec_enabled=b_exec_enabled,
                    c_hard=c_hard,
                    b_max=b_max,
                    a_clip=a_clip,
                    include_first_404=include_first_404,
                    dedup_by_uid_traj=True,
                    match_protect_alpha=match_protect_alpha,
                    match_protect_min_k=match_protect_min_k,
                    match_protect_redistrib_cap=match_protect_redistrib_cap,
                    boundary_adv_weight=boundary_adv_weight,
                    taca_v3_strength=float(taca_v3_strength),
                    taca_v3_text_weight=float(taca_v3_text_weight),
                    zv_fault_budget_ratio=float(zv_fault_budget_ratio),
                    zv_fault_c_zv=float(zv_fault_c_zv),
                    diag_out=taca_v3_diag,
                )
            except Exception as exc:  # noqa: BLE001
                _ADV_HOOK_STATS["failure_count"] += 1
                _ADV_HOOK_STATS["last_error"] = f"advantage computation failed: {exc}"
                raise
        elif advantage_mode in ("group_centered", "grpo_std"):
            try:
                kept, adv_list, metrics = compute_group_centered_advantages(
                    trajs,
                    boundary_adv_weight=boundary_adv_weight,
                    normalize_by_std=(advantage_mode == "grpo_std"),
                )
            except Exception as exc:  # noqa: BLE001
                _ADV_HOOK_STATS["failure_count"] += 1
                _ADV_HOOK_STATS["last_error"] = f"advantage computation failed: {exc}"
                raise
        else:
            _abort(f"unknown advantage_mode={advantage_mode!r}")

        group_counts: dict[str, int] = {}
        for rec in trajs:
            if rec.is_infra_5xx:
                continue
            group_counts[rec.prompt_id] = group_counts.get(rec.prompt_id, 0) + 1
        group_sizes = sorted(group_counts.values())
        if rollout_n is not None and rollout_n > 0:
            partial_groups = sum(1 for s in group_sizes if s < rollout_n)
        else:
            partial_groups = 0

        # --- write back canonical-keyed advantages ---
        mask = mask_bool
        adv = torch.zeros(mask.shape, dtype=torch.float32, device=mask.device)
        kept_map = {(t.prompt_id, t.traj_id): a for t, a in zip(kept, adv_list, strict=True)}
        for info in row_infos:
            rec = info["rec"]
            a = kept_map.get((rec.prompt_id, rec.traj_id))
            if a is None:
                continue
            adv[info["row"], : rec.response_len] = a[: rec.response_len].to(
                device=adv.device, dtype=torch.float32
            )
        adv = adv * mask.float()
        advantages_abs_sum = float(adv.abs().sum().item())
        # Populate per-token turn_ids for Turn-Level GSPO / Turn-Level CISPO policy losses.
        # Assistant tokens receive turn_idx >= 0; observation/padding tokens receive -1.
        if hasattr(data, "batch") and data.batch is not None:
            try:
                turn_ids = torch.full(mask.shape, -1, dtype=torch.int64, device=mask.device)
                for info in row_infos:
                    rec = info["rec"]
                    row_idx = int(info["row"])
                    seq_lim = int(mask.shape[-1])
                    for sp in rec.turns:
                        s = max(0, int(sp.start_tok))
                        e = min(seq_lim, int(sp.end_tok))
                        if e > s:
                            turn_ids[row_idx, s:e] = int(sp.turn_idx)
                    # Fallback for any valid assistant token outside declared TurnSpan bounds.
                    row_valid = mask[row_idx]
                    unassigned = row_valid & (turn_ids[row_idx] < 0)
                    if bool(unassigned.any().item()):
                        turn_ids[row_idx, unassigned] = 0
                turn_ids = torch.where(mask, turn_ids, torch.full_like(turn_ids, -1))
                data.batch["turn_ids"] = turn_ids
            except Exception as exc:  # noqa: BLE001
                _fail(f"turn_ids construction failed: {exc}")
        if tuple(adv.shape) != tuple(mask.shape) or adv.dtype != torch.float32:
            _fail(f"internal advantage shape/dtype mismatch: shape={tuple(adv.shape)} dtype={adv.dtype}")
        if adv.device != mask.device:
            _fail("internal advantage device mismatch")
        if not bool(torch.isfinite(adv).all().item()):
            _fail("non-finite advantages after mask application")

        taca_invoked = advantage_mode == "gvpo_taca"
        hook_level_metrics = dict(metrics)
        hook_level_metrics["num_padding_rows"] = float(num_padding_rows)
        hook_level_metrics["partial_groups"] = float(partial_groups)
        _ADV_HOOK_STATS["gvpo_taca_invoked"] = taca_invoked
        _ADV_HOOK_STATS["success_count"] += 1
        _ADV_HOOK_STATS["last_metrics"] = dict(hook_level_metrics)
        _ADV_HOOK_STATS["last_error"] = None

        # --- metrics_out passthrough to trainer ---
        # Only emit metrics actually computed by the active advantage mode.
        # Missing fields are N/A (omitted) instead of silently defaulting to 0,
        # so group_centered never reports fake zero nonzero-fraction/mass.
        if metrics_out is not None:
            out_metrics: dict[str, float] = {
                "num_padding_rows": float(num_padding_rows),
                "partial_groups": float(partial_groups),
            }
            for key, value in metrics.items():
                if key == "advantage_mode":
                    continue
                if isinstance(value, bool):
                    out_metrics[key] = 1.0 if value else 0.0
                elif isinstance(value, (int, float)):
                    fval = float(value)
                    if math.isfinite(fval):
                        out_metrics[key] = fval
            out_metrics["num_padding_rows"] = float(num_padding_rows)
            out_metrics["partial_groups"] = float(partial_groups)
            out_metrics["advantage_mode_gvpo_taca"] = 1.0 if advantage_mode == "gvpo_taca" else 0.0
            out_metrics["advantage_mode_group_centered"] = 1.0 if advantage_mode == "group_centered" else 0.0
            out_metrics["advantage_mode_grpo_std"] = 1.0 if advantage_mode == "grpo_std" else 0.0
            # P0-6 common exit across gvpo_taca and group_centered: a strict-zero
            # advantage batch is signalled by adv.abs().sum() == 0 so the trainer
            # can skip only _update_actor while keeping on_step_end intact.
            out_metrics["is_strict_zero_batch"] = 1.0 if advantages_abs_sum == 0.0 else 0.0
            out_metrics["advantages_abs_sum"] = advantages_abs_sum
            for key, value in out_metrics.items():
                if math.isfinite(float(value)):
                    metrics_out[f"adv/{key}"] = float(value)

        # --- evidence (best-effort; never affects training) ---
        try:
            from .evidence_collector import append_adv_hook_evidence

            r_tasks = [float(info["rec"].r_task) for info in row_infos]
            degenerate_all_equal = bool(r_tasks) and len(set(r_tasks)) == 1
            params = {
                "advantage_mode": advantage_mode,
                "b_exec_enabled": bool(b_exec_enabled),
                "b_exec": float(b_exec),
                "c_hard": float(c_hard),
                "b_max": float(b_max),
                "a_clip": float(a_clip),
                "include_first_404": bool(include_first_404),
                "match_protect_alpha": float(match_protect_alpha),
                "match_protect_min_k": int(match_protect_min_k),
                "match_protect_redistrib_cap": float(match_protect_redistrib_cap),
                "boundary_adv_weight": float(boundary_adv_weight),
                "taca_v3_strength": float(taca_v3_strength),
                "taca_v3_text_weight": float(taca_v3_text_weight),
                "zv_fault_budget_ratio": float(zv_fault_budget_ratio),
                "zv_fault_c_zv": float(zv_fault_c_zv),
                "gamma": _lookup_config_path(config, "algorithm.gamma", None),
                "lam": _lookup_config_path(config, "algorithm.lam", None),
                "norm_adv_by_std_in_grpo": _lookup_config_path(
                    config, "algorithm.norm_adv_by_std_in_grpo", None
                ),
                "filter_groups_metric": filter_groups_metric,
                "filter_groups_enable": filter_groups_enable,
                "zero_var_groups_filtered_by_r_task": zero_var_groups_filtered_by_r_task,
                "rollout_n": rollout_n,
            }
            turn_diag = None
            try:
                turn_diag = []
                for info in row_infos:
                    rec = info["rec"]
                    adv_tensor = kept_map.get((rec.prompt_id, rec.traj_id))
                    label_map = classify_turns(rec, include_first_404_as_exec_bad=include_first_404)
                    item = info["item"] if isinstance(info["item"], dict) else None
                    min_gs = item.get("min_global_steps") if item is not None else None
                    max_gs = item.get("max_global_steps") if item is not None else None
                    if (min_gs is None or max_gs is None) and item is not None:
                        rinfo = item.get("reward_extra_info")
                        if isinstance(rinfo, dict):
                            if min_gs is None:
                                min_gs = rinfo.get("min_global_steps")
                            if max_gs is None:
                                max_gs = rinfo.get("max_global_steps")
                    resp_mask_bool = torch.tensor(rec.response_mask, dtype=torch.bool)
                    taca_v3_turn_map: dict[int, dict[str, Any]] = {}
                    v3_entries = taca_v3_diag.get((rec.prompt_id, rec.traj_id))
                    if isinstance(v3_entries, list):
                        for entry in v3_entries:
                            if isinstance(entry, dict) and "turn_idx" in entry:
                                try:
                                    taca_v3_turn_map[int(entry["turn_idx"])] = entry
                                except (TypeError, ValueError):
                                    pass
                    turns_diag = []
                    for sp in rec.turns:
                        s = max(0, int(sp.start_tok))
                        e = min(rec.response_len, int(sp.end_tok))
                        span_m = torch.zeros(rec.response_len, dtype=torch.bool)
                        if e > s:
                            span_m[s:e] = True
                        span_m &= resp_mask_bool
                        tokens = int(span_m.sum().item())
                        if adv_tensor is not None and tokens > 0:
                            mean_adv = float(adv_tensor[span_m].mean().item())
                        else:
                            mean_adv = 0.0
                        label = label_map.get(sp.turn_idx, "good")
                        v3_td = taca_v3_turn_map.get(int(sp.turn_idx))
                        role = str(v3_td.get("role", label)) if v3_td is not None else label
                        if v3_td is not None and v3_td.get("w") is not None:
                            w_val = float(v3_td["w"])
                        else:
                            w_val = 1.0
                        turns_diag.append(
                            {
                                "idx": int(sp.turn_idx),
                                "label": label,
                                "tokens": tokens,
                                "mean_adv": mean_adv,
                                "role": role,
                                "w": w_val,
                            }
                        )
                    turn_diag.append(
                        {
                            "pid": rec.prompt_id,
                            "traj_id": rec.traj_id,
                            "uid": info["uid"],
                            "sid": info["sid"],
                            "idx": info["idx"],
                            "raw_prompt_id": info["raw_prompt_id"],
                            "raw_traj_id": info["raw_traj_id"],
                            "r_task": float(rec.r_task),
                            "boundary_mode": rec.boundary_mode,
                            "min_global_steps": min_gs,
                            "max_global_steps": max_gs,
                            "turns": turns_diag,
                        }
                    )
            except Exception:  # noqa: BLE001
                turn_diag = None
            append_adv_hook_evidence(
                {
                    "gvpo_taca_invoked": taca_invoked,
                    "advantage_mode": advantage_mode,
                    "metrics": dict(metrics),
                    "num_records": len(trajs),
                    "kept_records": len(kept),
                    "kept_groups": float(metrics.get("kept_groups", 0.0) or 0.0),
                    "advantages_finite": True,
                    "advantages_abs_sum": advantages_abs_sum,
                    "degenerate_all_equal": degenerate_all_equal,
                    "params": params,
                    "alignment_checked": True,
                    "num_padding_rows": int(num_padding_rows),
                    "partial_groups": int(partial_groups),
                    "group_sizes": group_sizes,
                    "turn_diag": turn_diag,
                }
            )
        except Exception:  # noqa: BLE001
            pass

        return adv, adv.clone()
    except _HookFallback:
        return None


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
