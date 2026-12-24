"""First-class support-aligned RL policy losses for AsyncMCP-RL-v2.

Provides pure-fp32 closed-form support KL utilities, turn-level geometric-mean
log-ratio aggregation (inclusive & exact zero-drift leave-one-out), and five
``verl.trainer.ppo.core_algos.register_policy_loss``-compatible policy losses:

- ``async_rsc_tis``: Token-level Support-Aligned RSC + TIS + reverse KL + leak barrier
- ``async_rsc_gspo``: Turn/Sequence-level Support-Aligned GSPO + active-masked SC + optional KL
- ``async_rsc_cispo``: Turn/Sequence/Token-level Support-Aligned CISPO + SC + optional KL
- ``async_sfc_kl``: Support-Aligned Forward KL + leak barrier
- ``async_ppo_clip``: Support-Aligned Score-Centered DAPO Clip-Higher (zero extra KL)

No import-time registry side effects; call ``register_asyncmcp_policy_losses()``
explicitly to register into ``verl.trainer.ppo.core_algos.POLICY_LOSS_REGISTRY``.
"""

from __future__ import annotations

from .policy_losses import (
    ASYNCMCP_POLICY_LOSS_NAMES,
    agg_loss_compat,
    compute_policy_loss_async_ppo_clip,
    compute_policy_loss_async_rsc_cispo,
    compute_policy_loss_async_rsc_gspo,
    compute_policy_loss_async_rsc_tis,
    compute_policy_loss_async_sfc_kl,
    register_asyncmcp_policy_losses,
)
from .support_kl import (
    CISPO_LOG_RATIO_CLAMP,
    GSPO_LOG_RATIO_MAX,
    Q_MASS_TOL,
    SUPPORT_ALIGN_TOL,
    TIS_LOG_RATIO_CLAMP,
    TURN_RATIO_MODES,
    _logprobs_at_ids,
    auto_score_centering_correction,
    chunked_logprobs_at_ids,
    compute_turn_log_ratios,
    normalize_turn_ids,
    parse_is_threshold,
    score_centering_cispo_weight_fn,
    score_centering_ppo_clip_weight_fn,
    score_centering_tis_weight_fn,
    score_centering_unit_weight_fn,
    support_kl_in,
    support_score_centering_correction,
)

__all__ = [
    "TIS_LOG_RATIO_CLAMP",
    "GSPO_LOG_RATIO_MAX",
    "CISPO_LOG_RATIO_CLAMP",
    "Q_MASS_TOL",
    "SUPPORT_ALIGN_TOL",
    "TURN_RATIO_MODES",
    "support_kl_in",
    "_logprobs_at_ids",
    "chunked_logprobs_at_ids",
    "parse_is_threshold",
    "score_centering_unit_weight_fn",
    "score_centering_tis_weight_fn",
    "score_centering_cispo_weight_fn",
    "score_centering_ppo_clip_weight_fn",
    "support_score_centering_correction",
    "auto_score_centering_correction",
    "normalize_turn_ids",
    "compute_turn_log_ratios",
    "ASYNCMCP_POLICY_LOSS_NAMES",
    "agg_loss_compat",
    "compute_policy_loss_async_rsc_tis",
    "compute_policy_loss_async_rsc_gspo",
    "compute_policy_loss_async_rsc_cispo",
    "compute_policy_loss_async_sfc_kl",
    "compute_policy_loss_async_ppo_clip",
    "register_asyncmcp_policy_losses",
]
