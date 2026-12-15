"""Compatibility facade for split gate5b runtime contract modules.

Active implementations live in ``contract_core``, ``topk_validation``,
``topology_contracts``, ``shm_contracts``, ``trajectory_contracts``, and
``pool_validation``.
"""

from __future__ import annotations

from .contract_core import (
    BOUNDARY_SUBCLASSES,
    ERROR_CLASSIFIER_VERSION,
    Gate5bContractError,
    LOCKED_TOPK_LOG_PROBS,
    ShmLeakError,
)
from .pool_validation import _nested_mapping, validate_prod_pool_composition
from .shm_contracts import (
    SHM_SESSION_PREFIXES,
    assert_shm_clean,
    get_shm_root,
    list_shm_entries,
    make_shm_session_dir,
    remove_shm_session_dir,
)
from .topology_contracts import _MISSING, _cfg_lookup, validate_gate5b_topology
from .trajectory_contracts import (
    _rollout_evidence_key,
    assert_finished_partition_clean,
    route_trajectory_partitions,
)

__all__ = [
    "ERROR_CLASSIFIER_VERSION",
    "BOUNDARY_SUBCLASSES",
    "LOCKED_TOPK_LOG_PROBS",
    "Gate5bContractError",
    "ShmLeakError",
    "SHM_SESSION_PREFIXES",
    "validate_topk_rows",
    "validate_gate5b_topology",
    "route_trajectory_partitions",
    "assert_finished_partition_clean",
    "get_shm_root",
    "list_shm_entries",
    "make_shm_session_dir",
    "remove_shm_session_dir",
    "assert_shm_clean",
    "validate_prod_pool_composition",
]


def __getattr__(name: str):
    if name == "validate_topk_rows":
        from .topk_validation import validate_topk_rows

        globals()[name] = validate_topk_rows
        return validate_topk_rows
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"validate_topk_rows"})
