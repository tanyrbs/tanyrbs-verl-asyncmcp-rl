"""Trainer/rollout resource topology preflight contracts for gate5b."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .contract_core import Gate5bContractError


_MISSING = object()


def _cfg_lookup(mapping: Mapping[str, Any], dotted: str) -> Any:
    node: Any = mapping
    for part in dotted.split("."):
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        else:
            return _MISSING
    return node


def validate_gate5b_topology(
    cfg: Mapping[str, Any],
    *,
    context: str = "gate5b_config",
    max_gpus: int | None = None,
) -> dict[str, Any]:
    """Fail-closed trainer/rollout resource topology preflight (verl v1 semantics).

    - ``sync`` / ``colocate_async``: single trainer pool; colocate_async must not
      request a standalone rollout pool (``rollout.nnodes`` 0/absent).
    - ``separate_async``: requires an independent rollout pool
      (``rollout.nnodes > 0``, ``rollout.n_gpus_per_node > 0``) and a non-IPC
      checkpoint backend (not ``naive``/``vllm_ipc``).  When ``max_gpus`` is
      supplied, trainer + standalone rollout GPUs must fit the budget.
    """
    errors: list[str] = []

    def _lookup(path: str, default: Any = None) -> Any:
        val = _cfg_lookup(cfg, path)
        return default if val is _MISSING else val

    def _as_int(value: Any, name: str) -> int | None:
        if value is None or isinstance(value, bool):
            errors.append(f"{context}: {name} must be an integer, got {value!r}")
            return None
        try:
            out = int(value)
        except (TypeError, ValueError):
            errors.append(f"{context}: {name} must be an integer, got {value!r}")
            return None
        return out

    trainer_mode_raw = _lookup("trainer.v1.trainer_mode", "sync")
    trainer_mode = str(trainer_mode_raw or "sync").strip().lower()
    if trainer_mode not in {"sync", "colocate_async", "separate_async"}:
        errors.append(f"{context}: unsupported trainer.v1.trainer_mode={trainer_mode_raw!r}")

    nnodes = _as_int(_lookup("trainer.nnodes", None), "trainer.nnodes")
    npg = _as_int(_lookup("trainer.n_gpus_per_node", None), "trainer.n_gpus_per_node")
    if nnodes is not None and nnodes <= 0:
        errors.append(f"{context}: trainer.nnodes must be > 0, got {nnodes}")
    if npg is not None and npg <= 0:
        errors.append(f"{context}: trainer.n_gpus_per_node must be > 0, got {npg}")
    trainer_gpus = (nnodes * npg) if (nnodes is not None and npg is not None) else None

    rollout_nnodes_raw = _cfg_lookup(cfg, "actor_rollout_ref.rollout.nnodes")
    rollout_nnodes = (
        _as_int(rollout_nnodes_raw, "actor_rollout_ref.rollout.nnodes")
        if rollout_nnodes_raw is not _MISSING and rollout_nnodes_raw is not None
        else None
    )
    rollout_npg_raw = _cfg_lookup(cfg, "actor_rollout_ref.rollout.n_gpus_per_node")
    rollout_npg = (
        _as_int(rollout_npg_raw, "actor_rollout_ref.rollout.n_gpus_per_node")
        if rollout_npg_raw is not _MISSING and rollout_npg_raw is not None
        else None
    )

    if trainer_mode == "separate_async":
        if rollout_nnodes is None or rollout_nnodes <= 0:
            errors.append(
                f"{context}: separate_async requires actor_rollout_ref.rollout.nnodes > 0 "
                f"(got {rollout_nnodes_raw!r})"
            )
        if rollout_npg is None or rollout_npg <= 0:
            errors.append(
                f"{context}: separate_async requires actor_rollout_ref.rollout.n_gpus_per_node > 0 "
                f"(got {rollout_npg_raw!r})"
            )
        backend_raw = _lookup("actor_rollout_ref.rollout.checkpoint_engine.backend", None)
        backend = str(backend_raw or "").strip().lower()
        if not backend or backend in {"naive", "vllm_ipc"}:
            errors.append(
                f"{context}: separate_async requires a non-IPC checkpoint_engine.backend "
                f"(not naive/vllm_ipc), got {backend_raw!r}"
            )
        train_bs = _as_int(_lookup("data.train_batch_size", None), "data.train_batch_size")
        mini_bs = _as_int(
            _lookup("actor_rollout_ref.actor.ppo_mini_batch_size", None),
            "actor_rollout_ref.actor.ppo_mini_batch_size",
        )
        sync_step = _as_int(
            _lookup("trainer.v1.separate_async.parameter_sync_step", 1),
            "trainer.v1.separate_async.parameter_sync_step",
        )
        if sync_step is not None and sync_step <= 0:
            errors.append(
                f"{context}: trainer.v1.separate_async.parameter_sync_step must be > 0, got {sync_step}"
            )
        if (
            train_bs is not None
            and mini_bs is not None
            and sync_step is not None
            and sync_step > 0
            and train_bs != sync_step * mini_bs
        ):
            errors.append(
                f"{context}: separate_async requires data.train_batch_size ({train_bs}) == "
                f"parameter_sync_step ({sync_step}) * ppo_mini_batch_size ({mini_bs})"
            )
        total_gpus = (
            trainer_gpus + (rollout_nnodes * rollout_npg)
            if trainer_gpus is not None and rollout_nnodes and rollout_npg
            else None
        )
        if max_gpus is not None and total_gpus is not None and total_gpus > int(max_gpus):
            errors.append(
                f"{context}: separate_async requires trainer+standalone rollout GPUs="
                f"{total_gpus} > hardware budget {max_gpus} "
                "(single 4x4090 node cannot host two pools; use colocate_async)"
            )
    elif trainer_mode == "colocate_async":
        if rollout_nnodes is not None and rollout_nnodes > 0:
            errors.append(
                f"{context}: colocate_async must not request a standalone rollout pool "
                f"(rollout.nnodes={rollout_nnodes})"
            )
        if rollout_npg is not None and rollout_npg <= 0:
            errors.append(
                f"{context}: colocate_async rollout.n_gpus_per_node must be > 0, got {rollout_npg}"
            )
        if max_gpus is not None and trainer_gpus is not None and trainer_gpus > int(max_gpus):
            errors.append(
                f"{context}: colocate_async trainer GPUs={trainer_gpus} > hardware budget {max_gpus}"
            )
    else:  # sync
        if max_gpus is not None and trainer_gpus is not None and trainer_gpus > int(max_gpus):
            errors.append(f"{context}: sync trainer GPUs={trainer_gpus} > hardware budget {max_gpus}")

    if errors:
        raise Gate5bContractError("; ".join(errors))
    return {
        "ok": True,
        "context": context,
        "trainer_mode": trainer_mode,
        "trainer_gpus": trainer_gpus,
        "rollout_nnodes": rollout_nnodes,
        "rollout_n_gpus_per_node": rollout_npg,
        "max_gpus": max_gpus,
    }
