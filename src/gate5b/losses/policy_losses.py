"""First-class verl-compatible support-aligned policy losses for AsyncMCP-RL-v2.

Implements five policy losses designed to plug directly into
``verl.trainer.ppo.core_algos.POLICY_LOSS_REGISTRY`` and ``verl/workers/utils/losses.py``:

1. ``async_rsc_tis``   : Token-level Support-Aligned TIS + Score Centering + closed-form
                         support reverse KL + support leak barrier.
2. ``async_rsc_gspo``  : Turn/Sequence-level Support-Aligned GSPO + exact active-masked
                         Score Centering + optional support reverse KL + leak barrier.
3. ``async_rsc_cispo`` : Turn/Sequence/Token-level Support-Aligned CISPO + exact zero-drift
                         Score Centering + optional support reverse KL + leak barrier.
4. ``async_sfc_kl``    : Support-Aligned REINFORCE + Score Centering + exact forward KL
                         ``D_KL(q || p^S) + (-log p_theta(S)) = D_KL(q || p_theta)``.
5. ``async_ppo_clip``  : Support-Aligned Score-Centered DAPO Clip-Higher (zero extra KL).

All functions follow a unified ``PolicyLossFn``-compatible signature and strict
fail-closed validation (no silent fallbacks on missing support tensors, NaN/Inf,
or illegal hyperparameters). Call ``register_asyncmcp_policy_losses()`` explicitly
to register with ``verl`` (no import-time side effects).
"""

from __future__ import annotations

import math
import sys
from typing import Any, Optional

import torch

from .support_kl import (
    CISPO_LOG_RATIO_CLAMP,
    GSPO_LOG_RATIO_MAX,
    SUPPORT_ALIGN_TOL,
    TIS_LOG_RATIO_CLAMP,
    TURN_RATIO_MODES,
    compute_turn_log_ratios,
    parse_is_threshold,
)

ASYNCMCP_POLICY_LOSS_NAMES: tuple[str, ...] = (
    "async_rsc_tis",
    "async_rsc_gspo",
    "async_rsc_cispo",
    "async_sfc_kl",
    "async_ppo_clip",
)

_MISSING = object()
_VALID_LOSS_AGG_MODES = frozenset(
    {
        "token-mean",
        "token-sum",
        "seq-mean-token-sum",
        "seq-mean-token-sum-norm",
        "seq-mean-token-mean",
    }
)
_VALID_CISPO_GRANULARITIES = frozenset({"auto", "turn", "token"})


def _cfg_get(obj: Any, name: str, default: Any = _MISSING) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    try:
        val = obj.get(name, _MISSING)
        if val is not _MISSING:
            return val
    except Exception:  # noqa: BLE001
        pass
    try:
        return obj[name]
    except Exception:  # noqa: BLE001
        pass
    return getattr(obj, name, default)


def _extract_rc_block(config: Any) -> Any:
    """Resolve ``rollout_correction`` block from ActorConfig, full config, or flat dict."""
    if config is None:
        return None
    actor = _cfg_get(_cfg_get(config, "actor_rollout_ref", None), "actor", None)
    base = actor if actor is not None else config
    policy_loss = _cfg_get(base, "policy_loss", None)
    if policy_loss is not None:
        rc = _cfg_get(policy_loss, "rollout_correction", None)
        if rc is not None:
            return rc
    rc_direct = _cfg_get(base, "rollout_correction", None)
    if rc_direct is not None:
        return rc_direct
    return base


def _actor_cfg_view(config: Any) -> Any:
    if config is None:
        return None
    actor = _cfg_get(_cfg_get(config, "actor_rollout_ref", None), "actor", None)
    return actor if actor is not None else config


def _validate_nonneg_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"asyncmcp fail-closed: {name} must be a finite non-negative number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"asyncmcp fail-closed: {name} must be a finite non-negative number, got {value!r}")
    return out


def _resolve_clip_bounds(config: Any) -> tuple[float, float]:
    actor = _actor_cfg_view(config)
    clip_ratio = _cfg_get(actor, "clip_ratio", _MISSING)
    low_raw = _cfg_get(actor, "clip_ratio_low", _MISSING)
    high_raw = _cfg_get(actor, "clip_ratio_high", _MISSING)
    if low_raw is _MISSING or low_raw is None:
        low_raw = clip_ratio
    if high_raw is _MISSING or high_raw is None:
        high_raw = clip_ratio
    if low_raw is _MISSING or low_raw is None or high_raw is _MISSING or high_raw is None:
        raise ValueError(
            "asyncmcp fail-closed: clip_ratio (or clip_ratio_low & clip_ratio_high) is required in config"
        )
    clip_low = _validate_nonneg_float("clip_ratio_low", low_raw)
    clip_high = _validate_nonneg_float("clip_ratio_high", high_raw)
    if 1.0 - clip_low < 0.0 or (1.0 - clip_low) > (1.0 + clip_high):
        raise ValueError(
            f"asyncmcp fail-closed: invalid clip range [1 - {clip_low}, 1 + {clip_high}]"
        )
    return clip_low, clip_high


def _resolve_global_batch_info(config: Any) -> dict[str, Any]:
    actor = _actor_cfg_view(config)
    gbi = _cfg_get(actor, "global_batch_info", None)
    out: dict[str, Any] = dict(gbi) if isinstance(gbi, dict) else {}
    if "loss_scale_factor" not in out:
        lsf = _cfg_get(actor, "loss_scale_factor", _MISSING)
        if lsf is not _MISSING and lsf is not None:
            out["loss_scale_factor"] = lsf
    return out


def _masked_mean(values: torch.Tensor, mask_b: torch.Tensor) -> torch.Tensor:
    denom = mask_b.sum().clamp(min=1)
    return (values.float() * mask_b.float()).sum() / denom


def _masked_max(values: torch.Tensor, mask_b: torch.Tensor) -> torch.Tensor:
    if not bool(mask_b.any().item()):
        return values.new_zeros((), dtype=torch.float32)
    return values.float()[mask_b].max()


def agg_loss_compat(
    loss_mat: torch.Tensor,
    loss_mask: torch.Tensor,
    loss_agg_mode: str,
    dp_size: int = 1,
    batch_num_tokens: Optional[int | torch.Tensor] = None,
    global_batch_size: Optional[int | torch.Tensor] = None,
    loss_scale_factor: Optional[int | float] = None,
) -> torch.Tensor:
    """Exact mirror of ``verl.trainer.ppo.core_algos.agg_loss`` with empty-mask safety.

    When ``verl.trainer.ppo.core_algos`` is already imported and ``loss_mask`` has
    at least one valid token, delegates to upstream ``verl`` ``agg_loss`` to
    guarantee identical runtime aggregation.
    """
    if loss_agg_mode not in _VALID_LOSS_AGG_MODES:
        raise ValueError(f"Invalid loss_agg_mode: {loss_agg_mode!r}")
    if isinstance(dp_size, bool) or not isinstance(dp_size, int) or dp_size < 1:
        raise ValueError(f"dp_size must be a positive int, got {dp_size!r}")
    mask_b = loss_mask.to(torch.bool)
    mask_f = mask_b.to(dtype=loss_mat.dtype)

    if not bool(mask_b.any().item()):
        return (loss_mat * 0.0).sum()

    # Delegate to live verl agg_loss when already loaded (zero ray import overhead).
    verl_ca = sys.modules.get("verl.trainer.ppo.core_algos")
    if verl_ca is not None and hasattr(verl_ca, "agg_loss"):
        return verl_ca.agg_loss(
            loss_mat=loss_mat,
            loss_mask=mask_f,
            loss_agg_mode=loss_agg_mode,
            dp_size=dp_size,
            batch_num_tokens=batch_num_tokens,
            global_batch_size=global_batch_size,
            loss_scale_factor=loss_scale_factor,
        )

    if loss_agg_mode == "token-mean":
        if batch_num_tokens is None:
            if dp_size > 1:
                raise ValueError("(global) batch_num_tokens is required when dp_size > 1")
            batch_num_tokens = mask_f.sum()
        if isinstance(batch_num_tokens, torch.Tensor):
            denom = batch_num_tokens.clamp(min=1)
        else:
            denom = max(batch_num_tokens, 1)
        return (loss_mat * mask_f).sum() / denom * dp_size

    if loss_agg_mode == "token-sum":
        return (loss_mat * mask_f).sum() * dp_size

    if loss_agg_mode in ("seq-mean-token-sum", "seq-mean-token-sum-norm"):
        seq_losses = torch.sum(loss_mat * mask_f, dim=-1)
        seq_mask = (torch.sum(mask_f, dim=-1) > 0).to(dtype=loss_mat.dtype)
        if global_batch_size is None:
            if dp_size > 1:
                raise ValueError("global_batch_size is required when dp_size > 1")
            global_batch_size = seq_mask.sum().clamp(min=1)
        loss = (seq_losses * seq_mask).sum() / global_batch_size * dp_size
        if loss_agg_mode == "seq-mean-token-sum-norm":
            scale = loss_mask.shape[-1] if loss_scale_factor is None else loss_scale_factor
            if isinstance(scale, bool) or float(scale) <= 0.0 or not math.isfinite(float(scale)):
                raise ValueError(f"loss_scale_factor must be finite and positive, got {scale!r}")
            loss = loss / float(scale)
        return loss

    # seq-mean-token-mean
    seq_counts = torch.sum(mask_f, dim=-1)
    seq_losses = torch.sum(loss_mat * mask_f, dim=-1) / (seq_counts + 1e-8)
    seq_mask = (seq_counts > 0).to(dtype=loss_mat.dtype)
    if global_batch_size is None:
        if dp_size > 1:
            raise ValueError("global_batch_size is required when dp_size > 1")
        global_batch_size = seq_mask.sum().clamp(min=1)
    return (seq_losses * seq_mask).sum() / global_batch_size * dp_size


def _validate_core_inputs(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    config: Any,
    rollout_is_weights: Optional[torch.Tensor],
    sc_correction: Optional[torch.Tensor],
    loss_name: str,
) -> tuple[torch.Tensor, bool]:
    if config is None:
        raise ValueError(f"{loss_name} fail-closed: config must not be None")
    mask_b = response_mask.to(torch.bool)
    if mask_b.ndim != 2:
        raise ValueError(f"{loss_name} fail-closed: response_mask must be 2D (B, T), got {tuple(mask_b.shape)}")
    shape = mask_b.shape
    for name, tensor in (
        ("old_log_prob", old_log_prob),
        ("log_prob", log_prob),
        ("advantages", advantages),
    ):
        if not isinstance(tensor, torch.Tensor) or tensor.shape != shape:
            got = tuple(tensor.shape) if isinstance(tensor, torch.Tensor) else type(tensor).__name__
            raise ValueError(f"{loss_name} fail-closed: {name} shape {got} != response_mask {shape}")

    if rollout_is_weights is not None:
        if not isinstance(rollout_is_weights, torch.Tensor) or rollout_is_weights.shape != shape:
            got = (
                tuple(rollout_is_weights.shape)
                if isinstance(rollout_is_weights, torch.Tensor)
                else type(rollout_is_weights).__name__
            )
            raise ValueError(
                f"{loss_name} fail-closed: rollout_is_weights shape {got} != response_mask {shape}"
            )
    if sc_correction is not None:
        if not isinstance(sc_correction, torch.Tensor) or sc_correction.shape != shape:
            got = (
                tuple(sc_correction.shape)
                if isinstance(sc_correction, torch.Tensor)
                else type(sc_correction).__name__
            )
            raise ValueError(
                f"{loss_name} fail-closed: sc_correction shape {got} != response_mask {shape}"
            )

    rc = _extract_rc_block(config)
    sc_requested = bool(_cfg_get(rc, "score_centering", False))
    if sc_requested and sc_correction is None:
        raise ValueError(
            f"{loss_name} fail-closed: score_centering=True but sc_correction is None"
        )

    has_valid = bool(mask_b.any().item())
    if has_valid:
        for name, tensor in (
            ("old_log_prob", old_log_prob),
            ("log_prob", log_prob),
            ("advantages", advantages),
            ("rollout_is_weights", rollout_is_weights),
            ("sc_correction", sc_correction),
        ):
            if tensor is not None and not bool(torch.isfinite(tensor[mask_b]).all().item()):
                raise ValueError(f"{loss_name} fail-closed: non-finite values in {name} on response_mask")
    return mask_b, has_valid


def _validate_support_kl_extras(
    sc_extras: Optional[dict[str, torch.Tensor]],
    mask_b: torch.Tensor,
    has_valid: bool,
    *,
    kl_key: str,
    loss_name: str,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Fail-closed extraction of support KL and log_support_mass tensors from sc_extras."""
    if not isinstance(sc_extras, dict):
        raise ValueError(
            f"{loss_name} fail-closed: sc_extras dict with {kl_key!r} and 'sc_log_support_mass' "
            "is required when KL beta > 0"
        )
    missing = [k for k in (kl_key, "sc_log_support_mass") if k not in sc_extras or sc_extras[k] is None]
    if missing:
        raise ValueError(
            f"{loss_name} fail-closed: sc_extras missing required support tensor(s): {', '.join(missing)}"
        )
    d_kl = sc_extras[kl_key]
    log_support = sc_extras["sc_log_support_mass"]
    for name, tensor in ((kl_key, d_kl), ("sc_log_support_mass", log_support)):
        if not isinstance(tensor, torch.Tensor) or tensor.shape != mask_b.shape:
            got = tuple(tensor.shape) if isinstance(tensor, torch.Tensor) else type(tensor).__name__
            raise ValueError(f"{loss_name} fail-closed: sc_extras[{name!r}] shape {got} != {tuple(mask_b.shape)}")
        if has_valid and not bool(torch.isfinite(tensor[mask_b]).all().item()):
            raise ValueError(f"{loss_name} fail-closed: non-finite values in sc_extras[{name!r}] on response_mask")

    aligned = sc_extras.get("sc_support_aligned")
    if aligned is not None:
        if not isinstance(aligned, torch.Tensor) or aligned.shape != mask_b.shape:
            raise ValueError(f"{loss_name} fail-closed: sc_extras['sc_support_aligned'] shape mismatch")
        if has_valid and not bool((aligned.float()[mask_b] >= 1.0 - SUPPORT_ALIGN_TOL).all().item()):
            raise ValueError(
                f"{loss_name} fail-closed: incomplete sampler support (sc_support_aligned < 1) "
                "cannot be used with support-guarded KL (beta > 0)"
            )
    unknown = sc_extras.get("sc_support_unknown")
    if unknown is not None:
        if not isinstance(unknown, torch.Tensor) or unknown.shape != mask_b.shape:
            raise ValueError(f"{loss_name} fail-closed: sc_extras['sc_support_unknown'] shape mismatch")
        if has_valid and not bool((unknown.float()[mask_b].abs() <= SUPPORT_ALIGN_TOL).all().item()):
            raise ValueError(
                f"{loss_name} fail-closed: sc_support_unknown must be 0 on valid tokens when beta > 0"
            )

    train_head_mass = sc_extras.get("sc_train_head_mass")
    if train_head_mass is not None:
        if not isinstance(train_head_mass, torch.Tensor) or train_head_mass.shape != mask_b.shape:
            raise ValueError(f"{loss_name} fail-closed: sc_extras['sc_train_head_mass'] shape mismatch")
    return d_kl.float(), log_support.float(), (train_head_mass.float() if train_head_mass is not None else None)


def _graph_connected_zero(
    log_prob: torch.Tensor,
    sc_correction: Optional[torch.Tensor] = None,
    sc_extras: Optional[dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    z = (log_prob * 0.0).sum()
    if sc_correction is not None:
        z = z + (sc_correction * 0.0).sum()
    if isinstance(sc_extras, dict):
        for key in ("sc_d_kl_rev_in", "sc_d_kl_fwd_in", "sc_log_support_mass"):
            t = sc_extras.get(key)
            if isinstance(t, torch.Tensor) and t.requires_grad:
                z = z + (t * 0.0).sum()
    return z


def _compute_kish_ess(weights: torch.Tensor, mask_b: torch.Tensor) -> float:
    if not bool(mask_b.any().item()):
        return 1.0
    w = weights.detach().double()[mask_b]
    n = float(w.numel())
    w_sum = float(w.sum().item())
    w_sq_sum = float(w.square().sum().item())
    if w_sum <= 0.0 or w_sq_sum <= 0.0:
        return 0.0
    return float((w_sum * w_sum) / (n * w_sq_sum))


def compute_policy_loss_async_rsc_tis(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "seq-mean-token-sum-norm",
    config: Any = None,
    rollout_is_weights: Optional[torch.Tensor] = None,
    sc_correction: Optional[torch.Tensor] = None,
    sc_extras: Optional[dict[str, torch.Tensor]] = None,
    turn_ids: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Support-aligned Token-TIS + Weight-then-Center SC + exact reverse support KL.

    Exact first-class equivalent of ``rsc_tis`` (bypass REINFORCE + Token-TIS +
    support-aligned Score Centering + ``beta * (D_KL(p^S || q) + lambda_leak * (-log p_theta(S)))``).
    Expects ``sc_correction`` computed with ``score_centering_weight_fn("token", threshold)``.
    """
    mask_b, has_valid = _validate_core_inputs(
        old_log_prob,
        log_prob,
        advantages,
        response_mask,
        config=config,
        rollout_is_weights=rollout_is_weights,
        sc_correction=sc_correction,
        loss_name="async_rsc_tis",
    )
    rc = _extract_rc_block(config)
    beta_raw = _cfg_get(rc, "rsc_beta", _MISSING)
    lambda_raw = _cfg_get(rc, "rsc_lambda_leak", _MISSING)
    thresh_raw = _cfg_get(rc, "rollout_is_threshold", _MISSING)
    if beta_raw is _MISSING or beta_raw is None:
        raise ValueError("async_rsc_tis fail-closed: rsc_beta is required in rollout_correction config")
    if lambda_raw is _MISSING or lambda_raw is None:
        raise ValueError("async_rsc_tis fail-closed: rsc_lambda_leak is required in rollout_correction config")
    if rollout_is_weights is None and (thresh_raw is _MISSING or thresh_raw is None):
        raise ValueError(
            "async_rsc_tis fail-closed: rollout_is_threshold is required when rollout_is_weights is None"
        )
    beta = _validate_nonneg_float("rsc_beta", beta_raw)
    lambda_leak = _validate_nonneg_float("rsc_lambda_leak", lambda_raw)
    upper: Optional[float] = None
    lower: Optional[float] = None
    if thresh_raw is not _MISSING and thresh_raw is not None:
        upper, lower = parse_is_threshold(thresh_raw)

    d_kl_rev: Optional[torch.Tensor] = None
    log_support: Optional[torch.Tensor] = None
    train_head_mass: Optional[torch.Tensor] = None
    if beta > 0.0:
        d_kl_rev, log_support, train_head_mass = _validate_support_kl_extras(
            sc_extras, mask_b, has_valid, kl_key="sc_d_kl_rev_in", loss_name="async_rsc_tis"
        )
    elif isinstance(sc_extras, dict):
        if sc_extras.get("sc_d_kl_rev_in") is not None:
            d_kl_rev = sc_extras["sc_d_kl_rev_in"].float()
        if sc_extras.get("sc_log_support_mass") is not None:
            log_support = sc_extras["sc_log_support_mass"].float()
        if sc_extras.get("sc_train_head_mass") is not None:
            train_head_mass = sc_extras["sc_train_head_mass"].float()

    gbi = _resolve_global_batch_info(config)
    if not has_valid:
        zero = _graph_connected_zero(log_prob, sc_correction, sc_extras)
        return zero, {
            "actor/pg_clipfrac": 0.0,
            "actor/pg_clipfrac_lower": 0.0,
            "actor/ppo_kl": 0.0,
            "pg_loss": 0.0,
            "kl_loss": 0.0,
            "d_kl_rev_in": 0.0,
            "leak_barrier": 0.0,
            "pg_clipfrac": 0.0,
            "turn_ratio_mean": 1.0,
            "turn_ratio_max": 1.0,
            "tis_ess": 1.0,
            "effective_sc_active_frac": 0.0,
        }

    neg_approx_kl = log_prob - old_log_prob
    with torch.no_grad():
        raw_ratio = torch.exp(torch.clamp(neg_approx_kl.detach(), min=-TIS_LOG_RATIO_CLAMP, max=TIS_LOG_RATIO_CLAMP))
        if rollout_is_weights is not None:
            is_weights = rollout_is_weights.detach()
        else:
            assert upper is not None
            if lower is None:
                is_weights = raw_ratio.clamp(max=upper)
            else:
                kept = (raw_ratio >= lower) & (raw_ratio <= upper)
                is_weights = torch.where(kept, raw_ratio, torch.zeros_like(raw_ratio))
            is_weights = torch.where(mask_b, is_weights, torch.zeros_like(is_weights))
        if upper is not None:
            clipped_mask = (raw_ratio > upper) if lower is None else ((raw_ratio < lower) | (raw_ratio > upper))
        else:
            clipped_mask = raw_ratio != is_weights

    pg_losses = -advantages * log_prob * is_weights
    if sc_correction is not None:
        pg_losses = pg_losses + advantages * sc_correction

    pg_loss = agg_loss_compat(loss_mat=pg_losses, loss_mask=mask_b, loss_agg_mode=loss_agg_mode, **gbi)

    if beta > 0.0:
        assert d_kl_rev is not None and log_support is not None
        kl_tok = d_kl_rev + lambda_leak * (-log_support)
        kl_loss = agg_loss_compat(loss_mat=kl_tok, loss_mask=mask_b, loss_agg_mode=loss_agg_mode, **gbi)
        total_loss = pg_loss + beta * kl_loss
    else:
        kl_loss = pg_loss.new_zeros(())
        total_loss = pg_loss

    ppo_kl = _masked_mean(-neg_approx_kl.detach(), mask_b)
    clipfrac = _masked_mean(clipped_mask.float(), mask_b)
    ratio_mean = _masked_mean(raw_ratio, mask_b)
    ratio_max = _masked_max(raw_ratio, mask_b)
    d_kl_val = float(_masked_mean(d_kl_rev.detach(), mask_b).item()) if d_kl_rev is not None else 0.0
    leak_val = float(_masked_mean((-log_support).detach(), mask_b).item()) if log_support is not None else 0.0
    eff_sc_frac = 1.0 if sc_correction is not None else 0.0

    metrics: dict[str, Any] = {
        "actor/pg_clipfrac": float(clipfrac.item()),
        "actor/pg_clipfrac_lower": 0.0,
        "actor/ppo_kl": float(ppo_kl.item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "d_kl_rev_in": d_kl_val,
        "leak_barrier": leak_val,
        "pg_clipfrac": float(clipfrac.item()),
        "turn_ratio_mean": float(ratio_mean.item()),
        "turn_ratio_max": float(ratio_max.item()),
        "tis_ess": _compute_kish_ess(is_weights, mask_b),
        "effective_sc_active_frac": eff_sc_frac,
    }
    if sc_correction is not None:
        metrics["actor/sc_correction"] = float(_masked_mean(sc_correction.detach(), mask_b).item())
    if train_head_mass is not None:
        metrics["sc_train_head_mass"] = float(_masked_mean(train_head_mass.detach(), mask_b).item())
    return total_loss, metrics


def compute_policy_loss_async_rsc_gspo(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "seq-mean-token-sum-norm",
    config: Any = None,
    rollout_is_weights: Optional[torch.Tensor] = None,
    sc_correction: Optional[torch.Tensor] = None,
    sc_extras: Optional[dict[str, torch.Tensor]] = None,
    turn_ids: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Support-Aligned Turn/Sequence-Level GSPO + exact active-masked Score Centering.

    - When ``turn_ids`` is provided: computes support-aligned per-turn geometric-mean
      importance ratios ``s_{i,m}^S`` (either ``"inclusive"`` or exact zero-drift
      ``"loo"`` leave-one-out via ``rollout_correction.turn_ratio_mode``).
    - When ``turn_ids is None``, ``sc_correction is None``, ``rsc_beta == 0``, and
      ``turn_ratio_mode == "inclusive"``: degrades identically to native ``verl``
      ``compute_policy_loss_gspo``.
    - Score Centering expects unit-weighted ``c_t^(1)`` (``weight_fn = 1``) from
      ``score_centering_logits_processor`` and multiplies it by the exact active
      GSPO weight ``I[active_{i,m}] * sg[s_{i,m}^S]`` so clipped/clamped turns
      receive identically zero gradient (preventing anti-clipping divergence).
    """
    mask_b, has_valid = _validate_core_inputs(
        old_log_prob,
        log_prob,
        advantages,
        response_mask,
        config=config,
        rollout_is_weights=rollout_is_weights,
        sc_correction=sc_correction,
        loss_name="async_rsc_gspo",
    )
    clip_low, clip_high = _resolve_clip_bounds(config)
    rc = _extract_rc_block(config)
    beta_raw = _cfg_get(rc, "rsc_beta", 0.0)
    lambda_raw = _cfg_get(rc, "rsc_lambda_leak", 0.5)
    beta = _validate_nonneg_float("rsc_beta", 0.0 if beta_raw is None else beta_raw)
    lambda_leak = _validate_nonneg_float("rsc_lambda_leak", 0.5 if lambda_raw is None else lambda_raw)

    turn_ratio_mode = str(_cfg_get(rc, "turn_ratio_mode", "inclusive") or "inclusive").strip().lower()
    if turn_ratio_mode not in TURN_RATIO_MODES:
        raise ValueError(
            f"async_rsc_gspo fail-closed: unsupported turn_ratio_mode={turn_ratio_mode!r}; "
            f"expected one of {TURN_RATIO_MODES}"
        )

    d_kl_rev: Optional[torch.Tensor] = None
    log_support: Optional[torch.Tensor] = None
    train_head_mass: Optional[torch.Tensor] = None
    if beta > 0.0:
        d_kl_rev, log_support, train_head_mass = _validate_support_kl_extras(
            sc_extras, mask_b, has_valid, kl_key="sc_d_kl_rev_in", loss_name="async_rsc_gspo"
        )
    elif isinstance(sc_extras, dict):
        if sc_extras.get("sc_d_kl_rev_in") is not None:
            d_kl_rev = sc_extras["sc_d_kl_rev_in"].float()
        if sc_extras.get("sc_log_support_mass") is not None:
            log_support = sc_extras["sc_log_support_mass"].float()
        if sc_extras.get("sc_train_head_mass") is not None:
            train_head_mass = sc_extras["sc_train_head_mass"].float()

    gbi = _resolve_global_batch_info(config)
    if not has_valid:
        zero = _graph_connected_zero(log_prob, sc_correction, sc_extras)
        return zero, {
            "actor/pg_clipfrac": 0.0,
            "actor/pg_clipfrac_lower": 0.0,
            "actor/ppo_kl": 0.0,
            "pg_loss": 0.0,
            "kl_loss": 0.0,
            "d_kl_rev_in": 0.0,
            "leak_barrier": 0.0,
            "pg_clipfrac": 0.0,
            "turn_ratio_mean": 1.0,
            "turn_ratio_max": 1.0,
            "effective_sc_active_frac": 0.0,
        }

    turn_log_ratio, _turn_counts = compute_turn_log_ratios(
        log_prob=log_prob,
        old_log_prob=old_log_prob,
        response_mask=mask_b,
        turn_ids=turn_ids,
        turn_ratio_mode=turn_ratio_mode,
    )
    turn_log_ratio_det = turn_log_ratio.detach().to(dtype=log_prob.dtype)

    # Straight-through turn/sequence importance ratio (matches verl native gspo):
    # log s_{i,t} = (log p - sg[log p]) + sg[log s_{i,m}]
    log_turn_ratio_st = (log_prob - log_prob.detach()) + turn_log_ratio_det
    log_turn_ratio_clamped = torch.clamp(log_turn_ratio_st, max=GSPO_LOG_RATIO_MAX)
    turn_ratio = torch.exp(log_turn_ratio_clamped)

    pg_losses1 = -advantages * turn_ratio
    pg_losses2 = -advantages * torch.clamp(turn_ratio, 1.0 - clip_low, 1.0 + clip_high)
    pg_losses = torch.maximum(pg_losses1, pg_losses2)

    # Exact active mask matching PyTorch autograd of maximum(pg_losses1, pg_losses2)
    # and clamp(..., max=GSPO_LOG_RATIO_MAX): strictly zero on clipped or log-clamped turns.
    clipped_mask = torch.gt(pg_losses2, pg_losses1)
    log_clamped_mask = turn_log_ratio_det > GSPO_LOG_RATIO_MAX
    active_mask = (~clipped_mask) & (~log_clamped_mask)

    if sc_correction is not None:
        w_active = active_mask.to(dtype=turn_ratio.dtype) * turn_ratio.detach()
        pg_losses = pg_losses + advantages * w_active * sc_correction

    if rollout_is_weights is not None:
        pg_losses = pg_losses * rollout_is_weights

    pg_loss = agg_loss_compat(loss_mat=pg_losses, loss_mask=mask_b, loss_agg_mode=loss_agg_mode, **gbi)

    if beta > 0.0:
        assert d_kl_rev is not None and log_support is not None
        kl_tok = d_kl_rev + lambda_leak * (-log_support)
        kl_loss = agg_loss_compat(loss_mat=kl_tok, loss_mask=mask_b, loss_agg_mode=loss_agg_mode, **gbi)
        total_loss = pg_loss + beta * kl_loss
    else:
        kl_loss = pg_loss.new_zeros(())
        total_loss = pg_loss

    neg_approx_kl = log_prob - old_log_prob
    pg_clipfrac = _masked_mean(clipped_mask.float(), mask_b)
    ppo_kl = _masked_mean(-neg_approx_kl.detach(), mask_b)
    ratio_det = turn_ratio.detach()
    ratio_mean = _masked_mean(ratio_det, mask_b)
    ratio_max = _masked_max(ratio_det, mask_b)
    eff_sc_active_frac = float(_masked_mean(active_mask.float(), mask_b).item()) if sc_correction is not None else 0.0
    d_kl_val = float(_masked_mean(d_kl_rev.detach(), mask_b).item()) if d_kl_rev is not None else 0.0
    leak_val = float(_masked_mean((-log_support).detach(), mask_b).item()) if log_support is not None else 0.0

    metrics: dict[str, Any] = {
        "actor/pg_clipfrac": float(pg_clipfrac.item()),
        "actor/pg_clipfrac_lower": 0.0,
        "actor/ppo_kl": float(ppo_kl.item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "d_kl_rev_in": d_kl_val,
        "leak_barrier": leak_val,
        "pg_clipfrac": float(pg_clipfrac.item()),
        "turn_ratio_mean": float(ratio_mean.item()),
        "turn_ratio_max": float(ratio_max.item()),
        "effective_sc_active_frac": eff_sc_active_frac,
    }
    if sc_correction is not None:
        metrics["actor/sc_correction"] = float(_masked_mean(sc_correction.detach(), mask_b).item())
    if train_head_mass is not None:
        metrics["sc_train_head_mass"] = float(_masked_mean(train_head_mass.detach(), mask_b).item())
    return total_loss, metrics


def compute_policy_loss_async_rsc_cispo(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "seq-mean-token-sum-norm",
    config: Any = None,
    rollout_is_weights: Optional[torch.Tensor] = None,
    sc_correction: Optional[torch.Tensor] = None,
    sc_extras: Optional[dict[str, torch.Tensor]] = None,
    turn_ids: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Support-Aligned Turn/Sequence/Token-Level CISPO + exact zero-drift Score Centering.

    Granularity (``rollout_correction.cispo_granularity``, default ``"auto"``):
    - ``"auto"``: ``"turn"`` when ``turn_ids is not None``, else ``"token"`` (so
      ``turn_ids=None, sc_correction=None, rsc_beta=0`` degrades identically to
      native ``verl`` ``compute_policy_loss_cispo``).
    - ``"turn"``: turn-level geometric-mean ratio (sequence-level if ``turn_ids is None``),
      supporting ``turn_ratio_mode`` in ``{"inclusive", "loo"}``.
    - ``"token"``: token-level ratio ``exp(clamp(log_prob - old_log_prob, -20, 20))``.

    Score Centering contract:
    - In ``"turn"`` mode: ``sc_correction`` is unit-weighted ``c_t^(1)`` and is
      multiplied by ``clipped_ratio_sg`` (``-w_bar * A * (log_p^S - c_t^(1))``).
    - In ``"token"`` mode: ``sc_correction`` is pre-weighted via
      ``score_centering_cispo_weight_fn(clip_low, clip_high)`` and added directly
      as ``+ advantages * sc_correction`` (unless ``sc_extras["sc_unit_weighted"]``
      is explicitly ``True``).
    """
    mask_b, has_valid = _validate_core_inputs(
        old_log_prob,
        log_prob,
        advantages,
        response_mask,
        config=config,
        rollout_is_weights=rollout_is_weights,
        sc_correction=sc_correction,
        loss_name="async_rsc_cispo",
    )
    clip_low, clip_high = _resolve_clip_bounds(config)
    rc = _extract_rc_block(config)
    beta_raw = _cfg_get(rc, "rsc_beta", 0.0)
    lambda_raw = _cfg_get(rc, "rsc_lambda_leak", 0.5)
    beta = _validate_nonneg_float("rsc_beta", 0.0 if beta_raw is None else beta_raw)
    lambda_leak = _validate_nonneg_float("rsc_lambda_leak", 0.5 if lambda_raw is None else lambda_raw)

    granularity = str(_cfg_get(rc, "cispo_granularity", "auto") or "auto").strip().lower()
    if granularity not in _VALID_CISPO_GRANULARITIES:
        raise ValueError(
            f"async_rsc_cispo fail-closed: unsupported cispo_granularity={granularity!r}; "
            f"expected one of {sorted(_VALID_CISPO_GRANULARITIES)}"
        )
    turn_ratio_mode = str(_cfg_get(rc, "turn_ratio_mode", "inclusive") or "inclusive").strip().lower()
    if turn_ratio_mode not in TURN_RATIO_MODES:
        raise ValueError(
            f"async_rsc_cispo fail-closed: unsupported turn_ratio_mode={turn_ratio_mode!r}; "
            f"expected one of {TURN_RATIO_MODES}"
        )

    effective_mode = ("turn" if turn_ids is not None else "token") if granularity == "auto" else granularity

    d_kl_rev: Optional[torch.Tensor] = None
    log_support: Optional[torch.Tensor] = None
    train_head_mass: Optional[torch.Tensor] = None
    if beta > 0.0:
        d_kl_rev, log_support, train_head_mass = _validate_support_kl_extras(
            sc_extras, mask_b, has_valid, kl_key="sc_d_kl_rev_in", loss_name="async_rsc_cispo"
        )
    elif isinstance(sc_extras, dict):
        if sc_extras.get("sc_d_kl_rev_in") is not None:
            d_kl_rev = sc_extras["sc_d_kl_rev_in"].float()
        if sc_extras.get("sc_log_support_mass") is not None:
            log_support = sc_extras["sc_log_support_mass"].float()
        if sc_extras.get("sc_train_head_mass") is not None:
            train_head_mass = sc_extras["sc_train_head_mass"].float()

    gbi = _resolve_global_batch_info(config)
    if not has_valid:
        zero = _graph_connected_zero(log_prob, sc_correction, sc_extras)
        return zero, {
            "actor/pg_clipfrac": 0.0,
            "actor/pg_clipfrac_lower": 0.0,
            "actor/ppo_kl": 0.0,
            "pg_loss": 0.0,
            "kl_loss": 0.0,
            "d_kl_rev_in": 0.0,
            "leak_barrier": 0.0,
            "pg_clipfrac": 0.0,
            "turn_ratio_mean": 1.0,
            "turn_ratio_max": 1.0,
            "effective_sc_active_frac": 0.0,
        }

    neg_approx_kl = log_prob - old_log_prob
    if effective_mode == "turn":
        base_log_ratio, _turn_counts = compute_turn_log_ratios(
            log_prob=log_prob,
            old_log_prob=old_log_prob,
            response_mask=mask_b,
            turn_ids=turn_ids,
            turn_ratio_mode=turn_ratio_mode,
        )
        base_log_ratio = base_log_ratio.to(dtype=log_prob.dtype)
    else:
        base_log_ratio = neg_approx_kl

    clamped_log_ratio = torch.clamp(base_log_ratio.detach(), min=-CISPO_LOG_RATIO_CLAMP, max=CISPO_LOG_RATIO_CLAMP)
    ratio = torch.exp(clamped_log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    clipped_ratio_sg = clipped_ratio.detach()

    pg_losses = -clipped_ratio_sg * advantages * log_prob
    if sc_correction is not None:
        sc_unit_weighted = (
            bool(sc_extras.get("sc_unit_weighted", effective_mode == "turn"))
            if isinstance(sc_extras, dict)
            else (effective_mode == "turn")
        )
        if sc_unit_weighted:
            pg_losses = pg_losses + clipped_ratio_sg * advantages * sc_correction
        else:
            pg_losses = pg_losses + advantages * sc_correction

    if rollout_is_weights is not None:
        pg_losses = pg_losses * rollout_is_weights

    pg_loss = agg_loss_compat(loss_mat=pg_losses, loss_mask=mask_b, loss_agg_mode=loss_agg_mode, **gbi)

    if beta > 0.0:
        assert d_kl_rev is not None and log_support is not None
        kl_tok = d_kl_rev + lambda_leak * (-log_support)
        kl_loss = agg_loss_compat(loss_mat=kl_tok, loss_mask=mask_b, loss_agg_mode=loss_agg_mode, **gbi)
        total_loss = pg_loss + beta * kl_loss
    else:
        kl_loss = pg_loss.new_zeros(())
        total_loss = pg_loss

    pg_clipfrac = _masked_mean((ratio != clipped_ratio).float(), mask_b)
    # Note: match verl native cispo ppo_kl which uses clamped token log-ratio for token mode.
    ppo_kl_src = -torch.clamp(neg_approx_kl.detach(), min=-CISPO_LOG_RATIO_CLAMP, max=CISPO_LOG_RATIO_CLAMP)
    ppo_kl = _masked_mean(ppo_kl_src, mask_b)
    ratio_mean = _masked_mean(ratio, mask_b)
    ratio_max = _masked_max(ratio, mask_b)
    d_kl_val = float(_masked_mean(d_kl_rev.detach(), mask_b).item()) if d_kl_rev is not None else 0.0
    leak_val = float(_masked_mean((-log_support).detach(), mask_b).item()) if log_support is not None else 0.0
    eff_sc_frac = 1.0 if sc_correction is not None else 0.0

    metrics: dict[str, Any] = {
        "actor/pg_clipfrac": float(pg_clipfrac.item()),
        "actor/pg_clipfrac_lower": 0.0,
        "actor/ppo_kl": float(ppo_kl.item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "d_kl_rev_in": d_kl_val,
        "leak_barrier": leak_val,
        "pg_clipfrac": float(pg_clipfrac.item()),
        "turn_ratio_mean": float(ratio_mean.item()),
        "turn_ratio_max": float(ratio_max.item()),
        "effective_sc_active_frac": eff_sc_frac,
    }
    if sc_correction is not None:
        metrics["actor/sc_correction"] = float(_masked_mean(sc_correction.detach(), mask_b).item())
    if train_head_mass is not None:
        metrics["sc_train_head_mass"] = float(_masked_mean(train_head_mass.detach(), mask_b).item())
    return total_loss, metrics


def compute_policy_loss_async_sfc_kl(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "seq-mean-token-sum-norm",
    config: Any = None,
    rollout_is_weights: Optional[torch.Tensor] = None,
    sc_correction: Optional[torch.Tensor] = None,
    sc_extras: Optional[dict[str, torch.Tensor]] = None,
    turn_ids: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Support-aligned Forward KL + Leak Barrier (Arm 2a: ``sfc_kl``).

    PG loss is unit-weighted REINFORCE with unit-weighted Score Centering ``c_t^(1)``;
    KL loss is exact support-guarded forward KL:
        ``D_KL(q || p^S) + (-log p_theta(S)) == D_KL(q || p_theta)``
    scaled by ``sfc_beta_0``.
    """
    mask_b, has_valid = _validate_core_inputs(
        old_log_prob,
        log_prob,
        advantages,
        response_mask,
        config=config,
        rollout_is_weights=rollout_is_weights,
        sc_correction=sc_correction,
        loss_name="async_sfc_kl",
    )
    if rollout_is_weights is not None:
        raise ValueError(
            "async_sfc_kl fail-closed: rollout_is_weights must be None (sfc_kl uses unit PG weight)"
        )
    rc = _extract_rc_block(config)
    beta_0_raw = _cfg_get(rc, "sfc_beta_0", _MISSING)
    if beta_0_raw is _MISSING or beta_0_raw is None:
        raise ValueError("async_sfc_kl fail-closed: sfc_beta_0 is required in rollout_correction config")
    beta_0 = _validate_nonneg_float("sfc_beta_0", beta_0_raw)

    d_kl_fwd: Optional[torch.Tensor] = None
    log_support: Optional[torch.Tensor] = None
    train_head_mass: Optional[torch.Tensor] = None
    if beta_0 > 0.0:
        d_kl_fwd, log_support, train_head_mass = _validate_support_kl_extras(
            sc_extras, mask_b, has_valid, kl_key="sc_d_kl_fwd_in", loss_name="async_sfc_kl"
        )
    elif isinstance(sc_extras, dict):
        if sc_extras.get("sc_d_kl_fwd_in") is not None:
            d_kl_fwd = sc_extras["sc_d_kl_fwd_in"].float()
        if sc_extras.get("sc_log_support_mass") is not None:
            log_support = sc_extras["sc_log_support_mass"].float()
        if sc_extras.get("sc_train_head_mass") is not None:
            train_head_mass = sc_extras["sc_train_head_mass"].float()

    gbi = _resolve_global_batch_info(config)
    if not has_valid:
        zero = _graph_connected_zero(log_prob, sc_correction, sc_extras)
        return zero, {
            "actor/pg_clipfrac": 0.0,
            "actor/pg_clipfrac_lower": 0.0,
            "actor/ppo_kl": 0.0,
            "pg_loss": 0.0,
            "kl_loss": 0.0,
            "d_kl_fwd_in": 0.0,
            "d_kl_fwd_total": 0.0,
            "leak_barrier": 0.0,
            "pg_clipfrac": 0.0,
            "turn_ratio_mean": 1.0,
            "turn_ratio_max": 1.0,
            "effective_sc_active_frac": 0.0,
        }

    pg_losses = -advantages * log_prob
    if sc_correction is not None:
        pg_losses = pg_losses + advantages * sc_correction
    pg_loss = agg_loss_compat(loss_mat=pg_losses, loss_mask=mask_b, loss_agg_mode=loss_agg_mode, **gbi)

    if beta_0 > 0.0:
        assert d_kl_fwd is not None and log_support is not None
        kl_tok = d_kl_fwd + (-log_support)
        kl_loss = agg_loss_compat(loss_mat=kl_tok, loss_mask=mask_b, loss_agg_mode=loss_agg_mode, **gbi)
        total_loss = pg_loss + beta_0 * kl_loss
        d_fwd_total_val = float(_masked_mean(kl_tok.detach(), mask_b).item())
    else:
        kl_loss = pg_loss.new_zeros(())
        total_loss = pg_loss
        d_fwd_total_val = (
            float(_masked_mean((d_kl_fwd - log_support).detach(), mask_b).item())
            if (d_kl_fwd is not None and log_support is not None)
            else 0.0
        )

    neg_approx_kl = log_prob - old_log_prob
    ppo_kl = _masked_mean(-neg_approx_kl.detach(), mask_b)
    raw_ratio = torch.exp(torch.clamp(neg_approx_kl.detach(), min=-TIS_LOG_RATIO_CLAMP, max=TIS_LOG_RATIO_CLAMP))
    d_fwd_val = float(_masked_mean(d_kl_fwd.detach(), mask_b).item()) if d_kl_fwd is not None else 0.0
    leak_val = float(_masked_mean((-log_support).detach(), mask_b).item()) if log_support is not None else 0.0

    metrics: dict[str, Any] = {
        "actor/pg_clipfrac": 0.0,
        "actor/pg_clipfrac_lower": 0.0,
        "actor/ppo_kl": float(ppo_kl.item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "d_kl_fwd_in": d_fwd_val,
        "d_kl_fwd_total": d_fwd_total_val,
        "leak_barrier": leak_val,
        "pg_clipfrac": 0.0,
        "turn_ratio_mean": float(_masked_mean(raw_ratio, mask_b).item()),
        "turn_ratio_max": float(_masked_max(raw_ratio, mask_b).item()),
        "effective_sc_active_frac": 1.0 if sc_correction is not None else 0.0,
    }
    if sc_correction is not None:
        metrics["actor/sc_correction"] = float(_masked_mean(sc_correction.detach(), mask_b).item())
    if train_head_mass is not None:
        metrics["sc_train_head_mass"] = float(_masked_mean(train_head_mass.detach(), mask_b).item())
    return total_loss, metrics


def compute_policy_loss_async_ppo_clip(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "seq-mean-token-sum-norm",
    config: Any = None,
    rollout_is_weights: Optional[torch.Tensor] = None,
    sc_correction: Optional[torch.Tensor] = None,
    sc_extras: Optional[dict[str, torch.Tensor]] = None,
    turn_ids: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Support-aligned Score-Centered DAPO Clip-Higher (Arm 1: zero extra KL).

    Exact dual-clip PPO surrogate with Clip-Higher ``[clip_ratio_low, clip_ratio_high]``
    and pre-weighted ``score_centering_ppo_clip_weight_fn`` centering term
    ``+ advantages * sc_correction``. Refuses extra KL switches fail-closed.
    """
    mask_b, has_valid = _validate_core_inputs(
        old_log_prob,
        log_prob,
        advantages,
        response_mask,
        config=config,
        rollout_is_weights=rollout_is_weights,
        sc_correction=sc_correction,
        loss_name="async_ppo_clip",
    )
    if rollout_is_weights is not None:
        raise ValueError(
            "async_ppo_clip fail-closed: rollout_is_weights must be None to avoid double-counting IS"
        )
    actor = _actor_cfg_view(config)
    if bool(_cfg_get(actor, "use_kl_loss", False)):
        raise ValueError("async_ppo_clip fail-closed: refuses actor.use_kl_loss=True (must be zero extra KL)")
    algorithm = _cfg_get(config, "algorithm", None)
    if bool(_cfg_get(algorithm, "use_kl_in_reward", False)):
        raise ValueError(
            "async_ppo_clip fail-closed: refuses algorithm.use_kl_in_reward=True (must be zero extra KL)"
        )

    clip_low, clip_high = _resolve_clip_bounds(config)
    clip_c_raw = _cfg_get(actor, "clip_ratio_c", 3.0)
    if clip_c_raw is None:
        clip_c_raw = 3.0
    if isinstance(clip_c_raw, bool) or not isinstance(clip_c_raw, (int, float)):
        raise ValueError(f"async_ppo_clip fail-closed: invalid clip_ratio_c={clip_c_raw!r}")
    clip_ratio_c = float(clip_c_raw)
    if not math.isfinite(clip_ratio_c) or clip_ratio_c <= 1.0:
        raise ValueError(f"async_ppo_clip fail-closed: clip_ratio_c must be > 1.0, got {clip_ratio_c!r}")

    gbi = _resolve_global_batch_info(config)
    if not has_valid:
        zero = _graph_connected_zero(log_prob, sc_correction, sc_extras)
        return zero, {
            "actor/pg_clipfrac": 0.0,
            "actor/pg_clipfrac_lower": 0.0,
            "actor/ppo_kl": 0.0,
            "pg_loss": 0.0,
            "kl_loss": 0.0,
            "leak_barrier": 0.0,
            "pg_clipfrac": 0.0,
            "turn_ratio_mean": 1.0,
            "turn_ratio_max": 1.0,
            "effective_sc_active_frac": 0.0,
        }

    neg_approx_kl = torch.clamp(log_prob - old_log_prob, min=-20.0, max=20.0)
    ratio = torch.exp(neg_approx_kl)
    ppo_kl = _masked_mean(-neg_approx_kl.detach(), mask_b)

    pg_losses1 = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    pg_clipfrac = _masked_mean(torch.gt(pg_losses2, pg_losses1).float(), mask_b)

    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.minimum(pg_losses3, clip_pg_losses1)
    lower_clipped = torch.gt(clip_pg_losses1, pg_losses3) & (advantages < 0)
    pg_clipfrac_lower = _masked_mean(lower_clipped.float(), mask_b)

    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    pg_loss = agg_loss_compat(loss_mat=pg_losses, loss_mask=mask_b, loss_agg_mode=loss_agg_mode, **gbi)
    if sc_correction is not None:
        pg_loss = pg_loss + agg_loss_compat(
            loss_mat=advantages * sc_correction,
            loss_mask=mask_b,
            loss_agg_mode=loss_agg_mode,
            **gbi,
        )
    active_mask = (~torch.gt(pg_losses2, pg_losses1)) & (~lower_clipped)
    eff_sc_active_frac = float(_masked_mean(active_mask.float(), mask_b).item()) if sc_correction is not None else 0.0

    train_head_mass = None
    leak_val = 0.0
    if isinstance(sc_extras, dict):
        if sc_extras.get("sc_log_support_mass") is not None:
            leak_val = float(_masked_mean((-sc_extras["sc_log_support_mass"]).detach(), mask_b).item())
        if sc_extras.get("sc_train_head_mass") is not None:
            train_head_mass = sc_extras["sc_train_head_mass"].float()

    metrics: dict[str, Any] = {
        "actor/pg_clipfrac": float(pg_clipfrac.item()),
        "actor/pg_clipfrac_lower": float(pg_clipfrac_lower.item()),
        "actor/ppo_kl": float(ppo_kl.item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": 0.0,
        "leak_barrier": leak_val,
        "pg_clipfrac": float(pg_clipfrac.item()),
        "turn_ratio_mean": float(_masked_mean(ratio.detach(), mask_b).item()),
        "turn_ratio_max": float(_masked_max(ratio.detach(), mask_b).item()),
        "effective_sc_active_frac": eff_sc_active_frac,
    }
    if sc_correction is not None:
        metrics["actor/sc_correction"] = float(_masked_mean(sc_correction.detach(), mask_b).item())
    if train_head_mass is not None:
        metrics["sc_train_head_mass"] = float(_masked_mean(train_head_mass.detach(), mask_b).item())
    return pg_loss, metrics


_LOSS_MAP = {
    "async_rsc_tis": compute_policy_loss_async_rsc_tis,
    "async_rsc_gspo": compute_policy_loss_async_rsc_gspo,
    "async_rsc_cispo": compute_policy_loss_async_rsc_cispo,
    "async_sfc_kl": compute_policy_loss_async_sfc_kl,
    "async_ppo_clip": compute_policy_loss_async_ppo_clip,
}


def register_asyncmcp_policy_losses(
    *,
    overwrite: bool = False,
    registry: Optional[dict[str, Any]] = None,
) -> list[str]:
    """Explicitly register all five AsyncMCP policy losses in verl's POLICY_LOSS_REGISTRY.

    Does NOT execute on module import. Pass an explicit ``registry`` dict in
    lightweight CPU environments where ``verl`` / ``ray`` is not installed.
    """
    registered: list[str] = []
    if registry is not None:
        for name, fn in _LOSS_MAP.items():
            if not overwrite and name in registry and registry[name] is not fn:
                raise ValueError(f"Policy loss {name!r} is already registered; pass overwrite=True to replace")
            registry[name] = fn
            registered.append(name)
        return registered

    from verl.trainer.ppo import core_algos

    target_registry = core_algos.POLICY_LOSS_REGISTRY
    for name, fn in _LOSS_MAP.items():
        if not overwrite and name in target_registry and target_registry[name] is not fn:
            raise ValueError(f"Policy loss {name!r} is already registered in verl; pass overwrite=True to replace")
        core_algos.register_policy_loss(name)(fn)
        registered.append(name)
    return registered
