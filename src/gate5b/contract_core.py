"""Shared runtime contract constants and exception types for gate5b."""

from __future__ import annotations


ERROR_CLASSIFIER_VERSION = "gate5b_errcls_v1"


BOUNDARY_SUBCLASSES = ("tool_missing", "state_deficient", "param_missing")


LOCKED_TOPK_LOG_PROBS = 64


class Gate5bContractError(RuntimeError):
    """Raised when a Gate 5b hard contract is violated."""


class ShmLeakError(Gate5bContractError):
    """Raised when a /dev/shm session directory leaks."""
