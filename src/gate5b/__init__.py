"""Gate 5b skeleton plugin for verl@9cd40aa v1 + Ray + TransferQueue."""

from .p0_contracts import (  # noqa: F401
    BOUNDARY_SUBCLASSES,
    ERROR_CLASSIFIER_VERSION,
    Gate5bContractError,
    LOCKED_LORA_ALPHA,
    LOCKED_LORA_RANK,
    LOCKED_LR,
    LOCKED_MAX_LOGPROBS,
    LOCKED_TOP_K,
    LOCKED_TOPK_LOG_PROBS,
    LOCKED_TOP_P,
    LoraAlphaViolation,
    ShmLeakError,
    evaluate_training_circuit_breaker,
    summarize_error_rates_dual_denominator,
    summarize_kl0_calibration,
    validate_adapter_weight_files,
    validate_prod_pool_composition,
    validate_staleness_distribution,
    write_t0_trajectory_jsonl,
)
from .env_adapter import (  # noqa: E402,F401
    MIN_TASK_TEXT_CHARS,
    QUARANTINED_TRAIN_TASKS,
    filter_quarantined_train_rows,
)
from .rsc_tis import LOCKED_L_NORM  # noqa: E402,F401
from .reward import classify_tool_error  # noqa: E402,F401
from .telemetry import (  # noqa: E402,F401
    collect_git_provenance,
    verify_sha256_manifest,
    write_sha256_manifest,
)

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
    "LoraAlphaViolation",
    "ShmLeakError",
    "LOCKED_TOP_K",
    "LOCKED_TOP_P",
    "LOCKED_TOPK_LOG_PROBS",
    "LOCKED_MAX_LOGPROBS",
    "LOCKED_LORA_RANK",
    "LOCKED_LORA_ALPHA",
    "LOCKED_LR",
    "LOCKED_L_NORM",
    "classify_tool_error",
    "summarize_error_rates_dual_denominator",
    "summarize_kl0_calibration",
    "evaluate_training_circuit_breaker",
    "validate_adapter_weight_files",
    "validate_prod_pool_composition",
    "validate_staleness_distribution",
    "write_t0_trajectory_jsonl",
]
