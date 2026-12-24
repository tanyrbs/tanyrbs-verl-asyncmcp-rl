"""Clean standalone RL advantage & credit-assignment algorithms for AsyncMCP-RL-v2.

Currently exposes TACA v3 (M1-M6 causal write-history DAG, hierarchical Bayesian
edge contrast, fp64 box-constrained water-filling, fp32 +/-1 ULP conserved
painting, D-01 pass recovered-error guard, and M5 zero-variance fault budget)
with zero coupling to legacy TACA-v1/v2 penalties.
"""

from __future__ import annotations

from .taca_v3 import (
    TACA_V3_FAULT_BONUS,
    TACA_V3_KAPPA,
    TACA_V3_R_MAX,
    TACA_V3_W_MIN,
    TACA_V3_ZV_C_ZV,
    TacaV3Config,
    ToolCallRecord,
    TrajectoryRecord,
    TurnSpan,
    classify_turns,
    compute_taca_v3_advantages,
    compute_taca_v3_group,
    extract_causal_turn_features,
    is_valid_db_hash,
    is_valid_mutated_record,
    paint_fp32_conserved_exact,
    solve_conserved_multipliers,
    trajectory_from_dict,
    trajectory_to_dict,
    zv_fault_token_mask,
)

__all__ = [
    "TACA_V3_KAPPA",
    "TACA_V3_W_MIN",
    "TACA_V3_R_MAX",
    "TACA_V3_FAULT_BONUS",
    "TACA_V3_ZV_C_ZV",
    "TacaV3Config",
    "ToolCallRecord",
    "TurnSpan",
    "TrajectoryRecord",
    "trajectory_to_dict",
    "trajectory_from_dict",
    "is_valid_db_hash",
    "is_valid_mutated_record",
    "classify_turns",
    "extract_causal_turn_features",
    "solve_conserved_multipliers",
    "paint_fp32_conserved_exact",
    "compute_taca_v3_group",
    "zv_fault_token_mask",
    "compute_taca_v3_advantages",
]
