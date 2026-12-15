"""Gate 5b plugin public API with lazy imports."""

from __future__ import annotations

import importlib

__all__ = [
    "collect_git_provenance",
    "write_sha256_manifest",
    "verify_sha256_manifest",
    "MIN_TASK_TEXT_CHARS",
    "QUARANTINED_TRAIN_TASKS",
    "filter_quarantined_train_rows",
    "ERROR_CLASSIFIER_VERSION",
    "BOUNDARY_SUBCLASSES",
    "Gate5bContractError",
    "ShmLeakError",
    "LOCKED_TOPK_LOG_PROBS",
    "LOCKED_L_NORM",
    "classify_tool_error",
    "validate_prod_pool_composition",
]

_LAZY_EXPORTS = {
    "collect_git_provenance": (".telemetry", "collect_git_provenance"),
    "write_sha256_manifest": (".telemetry", "write_sha256_manifest"),
    "verify_sha256_manifest": (".telemetry", "verify_sha256_manifest"),
    "MIN_TASK_TEXT_CHARS": (".env_adapter", "MIN_TASK_TEXT_CHARS"),
    "QUARANTINED_TRAIN_TASKS": (".env_adapter", "QUARANTINED_TRAIN_TASKS"),
    "filter_quarantined_train_rows": (".env_adapter", "filter_quarantined_train_rows"),
    "ERROR_CLASSIFIER_VERSION": (".contract_core", "ERROR_CLASSIFIER_VERSION"),
    "BOUNDARY_SUBCLASSES": (".contract_core", "BOUNDARY_SUBCLASSES"),
    "Gate5bContractError": (".contract_core", "Gate5bContractError"),
    "ShmLeakError": (".contract_core", "ShmLeakError"),
    "LOCKED_TOPK_LOG_PROBS": (".contract_core", "LOCKED_TOPK_LOG_PROBS"),
    "LOCKED_L_NORM": (".rsc_tis", "LOCKED_L_NORM"),
    "classify_tool_error": (".reward", "classify_tool_error"),
    "validate_prod_pool_composition": (".pool_validation", "validate_prod_pool_composition"),
}

_LAZY_SUBMODULES = frozenset(
    {
        "arm0_sft",
        "awm_agent_loop",
        "awm_prompt",
        "boundary_gen",
        "contract_core",
        "env_adapter",
        "evidence_collector",
        "gvpo_taca",
        "p0_contracts",
        "pool_builder",
        "pool_validation",
        "register",
        "reward",
        "rsc_tis",
        "runner",
        "runner_config",
        "runner_manifest",
        "runner_pool_export",
        "runner_runtime",
        "shm_contracts",
        "stats",
        "telemetry",
        "topk_validation",
        "topology_contracts",
        "trajectory_contracts",
    }
)


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))
