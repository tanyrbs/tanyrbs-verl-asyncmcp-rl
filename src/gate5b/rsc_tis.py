"""Support-aligned RSC+TIS loss components and closed-form support KL hooks.

RSC (Support-aligned Reward/Score Centering):
- top-k support S (top_k=63, 64 slots with rank-64 -inf, processed_logprobs),
  Weight-then-Center + Token-TIS (rollout_correction.rollout_is_threshold) +
  exact fp32 support KL:
      rsc_tis: D_KL(p^S || q) + lambda_leak * (-log p_theta(S))
      sfc_kl:  D_KL(q || p^S) + (-log p_theta(S))
- ``ppo_clip`` is the Arm 1 selector tag.  Production Arm 1 PG loss is NOT a
  custom parallel implementation: it uses verl@9cd40aa's native
  ``policy_loss.loss_mode=bypass_mode`` +
  ``rollout_correction.loss_type="ppo_clip"`` path (Clip-Higher [0.2, 0.28],
  score_centering=True), where TIS semantics come from the clipped ratio
  itself (no extra IS weight multiplication / double counting).  This module
  only enforces zero extra KL for Arm 1; ``compute_rsc_tis_loss`` supports
  only ``rsc_tis`` and ``sfc_kl`` (no parallel DAPO loss implementation).

Runtime configuration is read exclusively from the typed
``policy_loss.rollout_correction`` block (pre-modified in the in-repo ``verl/``
source, baseline verl@9cd40aa): ``gate5b_loss_mode``,
``rsc_beta``, ``rsc_lambda_leak``, ``sfc_beta_0``; TIS cap is the native
``rollout_is_threshold``.  Missing, non-finite, or arm-mismatched fields fail
closed.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import torch

logger = logging.getLogger(__name__)

DEFAULT_BETA = 0.01
DEFAULT_LAMBDA_LEAK = 0.5
DEFAULT_TIS_CAP = 2.0
LOCKED_L_NORM: float = 512.0
SUPPORTED_LOSS_MODES = (
    "rsc_tis",
    "rsc_gspo",
    "rsc_cispo",
    "sfc_kl",
    "ppo_clip",
    "no_rsc",
    "gspo",
    "cispo",
)
_REGISTERED_POLICY_LOSS_BY_GATE5B_MODE = {
    "rsc_tis": ("bypass_mode", "async_rsc_tis"),
    "rsc_gspo": ("async_rsc_gspo",),
    "rsc_cispo": ("async_rsc_cispo",),
    "sfc_kl": ("bypass_mode", "async_sfc_kl"),
    "ppo_clip": ("bypass_mode", "async_ppo_clip"),
    "no_rsc": ("bypass_mode", "vanilla"),
    "gspo": ("gspo", "async_rsc_gspo"),
    "cispo": ("cispo", "async_rsc_cispo"),
}
TIS_LOG_RATIO_CLAMP = 20.0
Q_MASS_TOL = 1e-3
SUPPORT_ALIGN_TOL = 1e-6
_MISSING = object()


def _validate_l_norm(l_norm: float) -> float:
    """Fail-closed validation for the locked sequence loss normalizer (l_norm=512)."""
    if isinstance(l_norm, bool) or not isinstance(l_norm, (int, float)):
        raise ValueError(f"l_norm must be a positive finite number, got {l_norm!r}")
    value = float(l_norm)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"l_norm must be a positive finite number, got {l_norm!r}")
    return value


def _validate_nonneg(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return out


def _validate_positive(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return out


def _validate_global_batch_info(global_batch_info: Any, l_norm_val: float) -> dict[str, Any]:
    """Fail-closed validation of the four pinned verl agg_loss fields."""
    if not isinstance(global_batch_info, dict):
        raise ValueError(
            "gate5b fail-closed: config.global_batch_info missing; ppo_loss must populate "
            "global_batch_info before the KL hook"
        )
    for field in ("dp_size", "global_batch_size"):
        val = global_batch_info.get(field, None)
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(
                f"gate5b fail-closed: global_batch_info.{field} must be a positive int, got {val!r}"
            )
    batch_num_tokens = global_batch_info.get("batch_num_tokens", None)
    if isinstance(batch_num_tokens, bool):
        raise ValueError(
            "gate5b fail-closed: global_batch_info.batch_num_tokens must be a positive int "
            f"or scalar tensor, got {batch_num_tokens!r}"
        )
    if isinstance(batch_num_tokens, int):
        if batch_num_tokens < 1:
            raise ValueError(
                "gate5b fail-closed: global_batch_info.batch_num_tokens must be >= 1, "
                f"got {batch_num_tokens!r}"
            )
    elif isinstance(batch_num_tokens, torch.Tensor):
        if batch_num_tokens.numel() != 1 or batch_num_tokens.dtype == torch.bool:
            raise ValueError(
                "gate5b fail-closed: global_batch_info.batch_num_tokens must be a positive scalar tensor, "
                f"got shape={tuple(batch_num_tokens.shape)} dtype={batch_num_tokens.dtype}"
            )
        value = float(batch_num_tokens.detach().float().item())
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                "gate5b fail-closed: global_batch_info.batch_num_tokens must be positive, "
                f"got {value!r}"
            )
    else:
        raise ValueError(
            "gate5b fail-closed: global_batch_info.batch_num_tokens must be a positive int "
            f"or scalar tensor, got {batch_num_tokens!r}"
        )
    gbi_lsf = global_batch_info.get("loss_scale_factor", None)
    if gbi_lsf is None:
        raise ValueError(
            "gate5b fail-closed: global_batch_info.loss_scale_factor missing; "
            "KL/PG denominator mismatch"
        )
    if isinstance(gbi_lsf, bool):
        raise ValueError(f"gate5b fail-closed: invalid global_batch_info.loss_scale_factor={gbi_lsf!r}")
    try:
        gbi_lsf_val = float(gbi_lsf)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"gate5b fail-closed: invalid global_batch_info.loss_scale_factor={gbi_lsf!r}") from exc
    if not math.isfinite(gbi_lsf_val) or abs(gbi_lsf_val - l_norm_val) > 1e-9:
        raise ValueError(
            "gate5b fail-closed: global_batch_info.loss_scale_factor="
            f"{gbi_lsf_val} != actor loss_scale_factor={l_norm_val}"
        )
    return global_batch_info


def support_kl_in(
    train_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Exact in-support fp32 reverse/forward KL components over sampler support S.

    ``q`` is the rollout support distribution normalized over finite support
    slots in fp32; ``p^S = log_softmax(train_head_log_probs over S)`` is the
    exact renormalized model support distribution (differentiable w.r.t. theta).
    No log-ratio clamp is applied to KL terms.

    Returns ``d_kl_rev_in = D_KL(p^S || q)``, ``d_kl_fwd_in = D_KL(q || p^S)``,
    ``log_support_mass = log p_theta(S)``, ``log_p_s``, normalized ``q``/``p_s``,
    raw sampler head mass and detached entropy / support-mass diagnostics.
    """
    if train_head_log_probs.shape != sampler_head_log_probs.shape:
        raise ValueError(
            "support_kl_in shape mismatch: "
            f"{tuple(train_head_log_probs.shape)} vs {tuple(sampler_head_log_probs.shape)}"
        )
    train_head = train_head_log_probs.float()
    sampler_head = sampler_head_log_probs.float()
    if bool(torch.isnan(sampler_head).any().item()) or bool(torch.isposinf(sampler_head).any().item()):
        raise ValueError("support_kl_in: sampler head log-probs must be finite or -inf")
    in_support = sampler_head.isfinite()
    if not bool(in_support.any(dim=-1).all().item()):
        raise ValueError("support_kl_in: every row must have at least one finite sampler support slot")
    masked_train = train_head.masked_fill(~in_support, float("-inf"))
    log_support_mass = torch.logsumexp(masked_train, dim=-1)
    if not bool(torch.isfinite(log_support_mass).all().item()):
        raise ValueError("support_kl_in: non-finite trainer log support mass")
    log_p_s = torch.log_softmax(masked_train, dim=-1).masked_fill(~in_support, 0.0)
    sampler_unnorm = sampler_head.masked_fill(~in_support, float("-inf"))
    log_q = torch.log_softmax(sampler_unnorm, dim=-1).masked_fill(~in_support, 0.0)
    q = torch.where(in_support, log_q.exp(), torch.zeros_like(log_p_s))
    p_s = torch.where(in_support, log_p_s.exp(), torch.zeros_like(log_p_s))
    log_ratio = torch.where(in_support, log_p_s - log_q, torch.zeros_like(log_p_s))
    d_kl_rev_in = (p_s * log_ratio).sum(dim=-1)
    d_kl_fwd_in = (q * (log_q - log_p_s)).sum(dim=-1)
    with torch.no_grad():
        raw_q_mass = torch.where(in_support, sampler_head.exp(), torch.zeros_like(sampler_head)).sum(dim=-1)
        train_mass = log_support_mass.exp().clamp(0.0, 1.0)
        entropy_s = -(p_s.detach() * torch.where(in_support, log_p_s.detach(), torch.zeros_like(log_p_s))).sum(
            dim=-1
        )
    return {
        "in_support": in_support,
        "log_support_mass": log_support_mass,
        "log_p_s": log_p_s,
        "log_q": log_q,
        "q": q,
        "p_s": p_s,
        "d_kl_rev_in": d_kl_rev_in,
        "d_kl_fwd_in": d_kl_fwd_in,
        "raw_q_mass": raw_q_mass,
        "train_mass": train_mass,
        "entropy_s": entropy_s,
    }


def _logprobs_at_ids(logits: torch.Tensor, ids: torch.Tensor, chunk_size: int = 1024) -> torch.Tensor:
    """Chunked fp32 log-softmax(logits).gather(ids) with fp32 logsumexp and autograd."""
    n = logits.shape[0]
    chunks: list[torch.Tensor] = []
    chunk_size = max(int(chunk_size), 1)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        lf = logits[start:end].float()
        log_z = torch.logsumexp(lf, dim=-1, keepdim=True)
        gathered = lf.gather(-1, ids[start:end].long())
        chunks.append(gathered - log_z)
    if not chunks:
        return logits.new_zeros((0, ids.shape[-1] if ids.ndim > 1 else 1), dtype=torch.float32)
    return torch.cat(chunks, dim=0)


def _support_correction(
    train_head_lp: torch.Tensor,
    sampler_head_lp: torch.Tensor,
    weight_fn,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-torch equivalent of verl score_centering_support_correction."""
    sampler_head_lp = sampler_head_lp.float()
    in_support = sampler_head_lp.isfinite()
    masked = train_head_lp.float().masked_fill(~in_support, float("-inf"))
    log_support_mass = torch.logsumexp(masked, dim=-1)
    train_support_lp = (masked - log_support_mass.unsqueeze(-1)).masked_fill(~in_support, 0.0)
    with torch.no_grad():
        q = sampler_head_lp.exp()
        ratio = torch.where(
            in_support,
            (train_support_lp - sampler_head_lp).exp(),
            torch.ones_like(q),
        )
        weighted = q * weight_fn(ratio)
        p_s = train_support_lp.exp() * in_support
        residual = weighted - weighted.sum(dim=-1, keepdim=True) * p_s
    correction = (residual * train_support_lp).sum(dim=-1)
    return correction, log_support_mass, q.sum(dim=-1)


def _tis_weight_from_log_ratio(log_ratio: torch.Tensor, tis_cap: float) -> torch.Tensor:
    """Detached TIS weight with the verl numerical safety clamp (not for KL terms)."""
    clamped = log_ratio.clamp(-float(TIS_LOG_RATIO_CLAMP), float(TIS_LOG_RATIO_CLAMP))
    return clamped.exp().clamp(max=float(tis_cap)).detach()


def compute_rsc_tis_loss(
    logits: torch.Tensor | None,
    sampled_ids: torch.Tensor,
    sampler_sampled_lp: torch.Tensor,
    sampler_head_ids: torch.Tensor,
    sampler_head_lp: torch.Tensor,
    support_complete: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
    *,
    mode: str = "rsc_tis",
    beta: float = DEFAULT_BETA,
    tis_cap: float = DEFAULT_TIS_CAP,
    lambda_leak: float = DEFAULT_LAMBDA_LEAK,
    chunk_size: int = 1024,
    l_norm: float = LOCKED_L_NORM,
    global_batch_size: int | None = None,
    train_head_lp: torch.Tensor | None = None,
    train_y_lp: torch.Tensor | None = None,
    return_components: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Reference implementation for ``rsc_tis`` / ``sfc_kl`` with runtime semantics.

    ``l_norm`` follows verl ``loss_scale_factor`` (locked 512.0) and pinned
    verl ``agg_loss`` ``seq-mean-token-sum-norm`` aggregation: summed per-token
    losses are divided by ``global_batch_size * l_norm``.  Fully masked
    sequences contribute zero to the numerator but remain counted by
    ``global_batch_size``.  When ``global_batch_size`` is omitted it defaults
    to the total input mask row count B (2D mask rows; 1D mask counts as 1),
    including all-zero rows; pass it explicitly when modeling a larger global
    batch.  ``ppo_clip`` is rejected: Arm 1 uses verl's native bypass ppo_clip
    loss.
    """
    if mode not in ("rsc_tis", "sfc_kl"):
        raise ValueError(
            f"Unknown/unsupported offline loss mode: {mode!r}; expected 'rsc_tis' or 'sfc_kl' "
            "(Arm 1 uses verl native bypass ppo_clip)"
        )
    l_norm_val = _validate_l_norm(l_norm)
    beta_val = _validate_nonneg("beta", beta)
    lambda_val = _validate_nonneg("lambda_leak", lambda_leak)
    tis_cap_val = _validate_positive("tis_cap", tis_cap)
    if logits is not None and logits.ndim == 3 and logits.shape[0] == 1:
        logits = logits[0]
    mask_bool = response_mask.bool()
    if mask_bool.ndim == 1:
        seq_valid = mask_bool.any().reshape(1)
        mask_rows = 1
    elif mask_bool.ndim == 2:
        seq_valid = mask_bool.any(dim=-1)
        mask_rows = int(mask_bool.shape[0])
    else:
        raise ValueError(f"response_mask must be 1D or 2D, got shape {tuple(mask_bool.shape)}")
    if global_batch_size is None:
        gbs_val = mask_rows
    else:
        if isinstance(global_batch_size, bool) or not isinstance(global_batch_size, int):
            raise ValueError(
                f"global_batch_size must be a positive int, got {global_batch_size!r}"
            )
        gbs_val = int(global_batch_size)
    if gbs_val <= 0:
        raise ValueError(
            f"gate5b fail-closed: seq-mean-token-sum-norm global_batch_size must be positive, got {gbs_val}"
        )
    valid = mask_bool.flatten()
    n_valid = int(valid.sum().item())
    n_valid_sequences = int(seq_valid.sum().item())
    denom = float(gbs_val) * float(l_norm_val)
    if denom <= 0.0:
        raise ValueError("gate5b fail-closed: seq-mean-token-sum-norm denominator must be positive")
    if n_valid == 0:
        zero = logits.sum() * 0.0 if logits is not None else torch.zeros((), dtype=torch.float32)
        return zero, {  # type: ignore[return-value]
            "mode": mode,
            "n_valid": 0.0,
            "n_valid_sequences": 0.0,
            "global_batch_size": float(gbs_val),
            "loss": 0.0,
            "pg_loss": 0.0,
            "kl_loss": 0.0,
            "k3_kl": 0.0,
            "k3_kl_p95": 0.0,
            "k3_kl_max": 0.0,
            "ratio_max": 0.0,
            "ratio_p95": 0.0,
            "tis_ess": 1.0,
            "k3_kl_full": 0.0,
            "d_kl_rev_in": 0.0,
            "d_kl_ps_q": 0.0,
            "d_kl_fwd_in": 0.0,
            "d_kl_fwd_total": 0.0,
            "leak_barrier": 0.0,
            "sc_support_aligned": 0.0,
            "sc_support_unknown": 0.0,
            "sc_train_head_mass": 1.0,
            "tis_clip_rate": 0.0,
            "tis_clip_frac": 0.0,
            "entropy_s": 0.0,
            "q_mass_mean": 1.0,
            "beta": float(beta_val),
            "lambda_leak": float(lambda_val),
            "tis_cap": float(tis_cap_val),
            "l_norm": float(l_norm_val),
        }

    v_y = sampled_ids.flatten().long()[valid]
    v_q_y = sampler_sampled_lp.flatten().float()[valid]
    v_head_ids = sampler_head_ids.reshape(-1, sampler_head_ids.shape[-1]).long()[valid]
    v_head_lp = sampler_head_lp.reshape(-1, sampler_head_lp.shape[-1]).float()[valid]
    v_complete = support_complete.flatten().bool()[valid]
    v_adv = advantages.flatten().float().detach()[valid]

    if not bool(v_complete.all().item()):
        raise ValueError(
            "gate5b fail-closed: support_complete must be True for all valid response tokens"
        )

    if logits is not None:
        v_logits = logits[valid]
        all_ids = torch.cat([v_head_ids, v_y.unsqueeze(-1)], dim=-1)
        all_train_lp = _logprobs_at_ids(v_logits, all_ids, chunk_size=chunk_size)
        v_train_head_lp = all_train_lp[:, :-1]
        v_train_y_lp = all_train_lp[:, -1]
    else:
        if train_head_lp is None or train_y_lp is None:
            raise ValueError("provide logits or both train_head_lp and train_y_lp")
        v_train_head_lp = train_head_lp.reshape(-1, train_head_lp.shape[-1]).float()[valid]
        v_train_y_lp = train_y_lp.flatten().float()[valid]

    kl_in = support_kl_in(v_train_head_lp, v_head_lp)
    in_support = kl_in["in_support"]
    raw_q_mass = kl_in["raw_q_mass"]
    if not bool(torch.isfinite(raw_q_mass).all().item()) or not bool(
        ((raw_q_mass - 1.0).abs() <= Q_MASS_TOL).all().item()
    ):
        raise ValueError(
            "gate5b fail-closed: sampler head mass q(S) must be within "
            f"{Q_MASS_TOL} of 1.0 (got {raw_q_mass.detach().min().item()}..{raw_q_mass.detach().max().item()})"
        )
    y_in_support = ((v_head_ids == v_y.unsqueeze(-1)) & in_support).any(dim=-1)
    if not bool(y_in_support.all().item()):
        raise ValueError("gate5b fail-closed: sampled token must lie inside the finite sampler support S")
    if not bool(torch.isfinite(v_q_y).all().item()):
        raise ValueError("gate5b fail-closed: sampler_sampled_lp must be finite for valid tokens")

    log_support_mass = kl_in["log_support_mass"]  # fp32 logsumexp
    log_p_s_y = v_train_y_lp - log_support_mass  # support-projected log p^S(y)
    d_kl_rev_in = kl_in["d_kl_rev_in"]
    d_kl_fwd_in = kl_in["d_kl_fwd_in"]
    d_kl_fwd_total = d_kl_fwd_in + (-log_support_mass)

    # Detached diagnostics (exact telemetry contract keys)
    with torch.no_grad():
        neg_lr_s = (v_q_y - log_p_s_y.detach()).clamp(-20.0, 20.0)
        k3_kl = torch.exp(neg_lr_s) - 1.0 - neg_lr_s
        neg_lr_full = (v_q_y - v_train_y_lp.detach()).clamp(-20.0, 20.0)
        k3_kl_full = torch.exp(neg_lr_full) - 1.0 - neg_lr_full
        p_theta_s = kl_in["train_mass"]
        entropy_s = kl_in["entropy_s"]
        raw_ratio_s = (log_p_s_y.detach() - v_q_y).clamp(-20.0, 20.0).exp()

    if mode == "rsc_tis":
        sc_corr, _lsm, _q_mass = _support_correction(
            v_train_head_lp, v_head_lp, lambda ratio: ratio.clamp(max=tis_cap_val)
        )
        # Weight-then-Center: detached TIS weight applied before the centering term.
        u_y = _tis_weight_from_log_ratio(log_p_s_y.detach() - v_q_y, tis_cap_val)
        pg_tok = -v_adv * u_y * log_p_s_y + v_adv * sc_corr
        kl_tok = beta_val * (d_kl_rev_in + lambda_val * (-log_support_mass))
        total_tok = pg_tok + kl_tok
        ess_weights = u_y
    else:  # sfc_kl
        sc_corr, _lsm, _q_mass = _support_correction(
            v_train_head_lp, v_head_lp, lambda ratio: torch.ones_like(ratio)
        )
        pg_tok = -v_adv * log_p_s_y + v_adv * sc_corr
        # Arm 2a exact support-guarded forward KL: D_KL(q || p^S) - log p_theta(S).
        kl_tok = beta_val * d_kl_fwd_total
        total_tok = pg_tok + kl_tok
        ess_weights = torch.ones_like(raw_ratio_s)
    tis_clipped = (raw_ratio_s > tis_cap_val).float()

    loss = total_tok.sum() / denom
    k3_p95 = float(torch.quantile(k3_kl.float(), 0.95).item()) if n_valid > 0 else 0.0
    ratio_p95 = float(torch.quantile(raw_ratio_s.float(), 0.95).item()) if n_valid > 0 else 0.0
    ess_den = ess_weights.numel() * (ess_weights**2).sum()
    tis_ess = (
        float(((ess_weights.sum() ** 2) / ess_den.clamp_min(1e-12)).item()) if n_valid > 0 else 1.0
    )
    stats: dict[str, float] = {
        "mode": mode,  # type: ignore[dict-item]
        "n_valid": float(n_valid),
        "n_valid_sequences": float(n_valid_sequences),
        "global_batch_size": float(gbs_val),
        "loss": float(loss.detach().item()),
        "pg_loss": float((pg_tok.sum() / denom).detach().item()),
        "kl_loss": float((kl_tok.sum() / denom).detach().item()),
        "k3_kl": float(k3_kl.mean().item()),
        "k3_kl_p95": k3_p95,
        "k3_kl_max": float(k3_kl.max().item()),
        "ratio_max": float(raw_ratio_s.max().item()),
        "ratio_p95": ratio_p95,
        "tis_ess": tis_ess,
        "k3_kl_full": float(k3_kl_full.mean().item()),
        "d_kl_rev_in": float(d_kl_rev_in.mean().item()),
        "d_kl_ps_q": float(d_kl_rev_in.mean().item()),
        "d_kl_fwd_in": float(d_kl_fwd_in.mean().item()),
        "d_kl_fwd_total": float(d_kl_fwd_total.mean().item()),
        "leak_barrier": float((-log_support_mass).mean().item()),
        "sc_support_aligned": float(v_complete.float().mean().item()),
        "sc_support_unknown": float((~v_complete).float().mean().item()),
        "sc_train_head_mass": float(p_theta_s.mean().item()),
        "tis_clip_rate": float(tis_clipped.mean().item()),
        "tis_clip_frac": float(tis_clipped.mean().item()),
        "entropy_s": float(entropy_s.mean().item()),
        "q_mass_mean": float(raw_q_mass.mean().item()),
        "beta": float(beta_val),
        "lambda_leak": float(lambda_val),
        "tis_cap": float(tis_cap_val),
        "l_norm": float(l_norm_val),
    }
    if return_components:
        return (pg_tok.sum() / denom, kl_tok.sum() / denom), stats
    return loss, stats


def _cfg_get(obj: Any, name: str, default: Any = None) -> Any:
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


def _actor_view(config: Any) -> tuple[Any, Any]:
    """Return (actor_cfg, policy_loss_cfg) from full or actor config."""
    actor = _cfg_get(_cfg_get(config, "actor_rollout_ref", None), "actor", None)
    if actor is not None:
        return actor, _cfg_get(actor, "policy_loss", None)
    return config, _cfg_get(config, "policy_loss", None)


def _rollout_correction_block(config: Any) -> Any:
    if config is None:
        return None
    _, policy_loss = _actor_view(config)
    if policy_loss is None:
        return None
    rc = _cfg_get(policy_loss, "rollout_correction", None)
    return rc if rc is not None else None


def _require_rollout_correction_block(config: Any) -> Any:
    rc = _rollout_correction_block(config)
    if rc is None:
        raise ValueError(
            "gate5b fail-closed: policy_loss.rollout_correction config missing; "
            "cannot resolve RSC/Arm settings"
        )
    return rc


def _rc_get_present(config: Any, field: str) -> Any:
    rc = _require_rollout_correction_block(config)
    val = _cfg_get(rc, field, _MISSING)
    if val is _MISSING:
        raise ValueError(f"gate5b fail-closed: policy_loss.rollout_correction.{field} missing")
    return val


def _rc_get_required(config: Any, field: str) -> Any:
    val = _rc_get_present(config, field)
    if val is None:
        raise ValueError(f"gate5b fail-closed: policy_loss.rollout_correction.{field} must not be None")
    return val


def resolve_sfc_beta_0(config: Any = None, beta_0: float | None = None) -> float:
    """Resolve Arm 2a beta_0 from typed rollout_correction.sfc_beta_0 (override must match)."""
    if config is not None:
        typed = _validate_nonneg("sfc_beta_0", _rc_get_required(config, "sfc_beta_0"))
        if beta_0 is not None:
            override = _validate_nonneg("sfc_beta_0", beta_0)
            if abs(override - typed) > 1e-12:
                raise ValueError(
                    f"gate5b fail-closed: sfc_beta_0 override {override!r} conflicts with "
                    f"typed rollout_correction.sfc_beta_0={typed!r}"
                )
        return typed
    if beta_0 is None:
        raise ValueError("sfc_beta_0 requires an explicit value or typed rollout_correction config")
    return _validate_nonneg("sfc_beta_0", beta_0)


def resolve_loss_mode(config: Any, loss_mode: str | None = None) -> str:
    """Resolve arm loss mode from typed rollout_correction.gate5b_loss_mode (override must match)."""
    if config is None:
        raise ValueError(
            "gate5b fail-closed: loss mode requires typed "
            "policy_loss.rollout_correction.gate5b_loss_mode config"
        )
    typed_raw = _rc_get_required(config, "gate5b_loss_mode")
    resolved = str(typed_raw).strip().lower()
    if resolved not in SUPPORTED_LOSS_MODES:
        raise ValueError(f"Unsupported gate5b loss_mode={resolved!r}; expected one of {SUPPORTED_LOSS_MODES}")
    if loss_mode is not None and str(loss_mode).strip() != "":
        override = str(loss_mode).strip().lower()
        if override not in SUPPORTED_LOSS_MODES:
            raise ValueError(
                f"Unsupported gate5b loss_mode={override!r}; expected one of {SUPPORTED_LOSS_MODES}"
            )
        if override != resolved:
            raise ValueError(
                f"gate5b fail-closed: loss_mode override {override!r} conflicts with typed "
                f"rollout_correction.gate5b_loss_mode={resolved!r}"
            )
    return resolved


def _assert_no_forced_reverse_kl(config: Any) -> None:
    """Fail closed if external KL switches would force reverse KL in Arm 1."""
    actor, _ = _actor_view(config)
    algorithm = _cfg_get(config, "algorithm", None)
    checks = (
        ("actor.use_kl_loss", _cfg_get(actor, "use_kl_loss", False)),
        ("algorithm.use_kl_in_reward", _cfg_get(algorithm, "use_kl_in_reward", False)),
    )
    forced = [name for name, val in checks if bool(val)]
    if forced:
        raise RuntimeError(
            "ppo_clip arm refuses forced reverse-KL switches: " + ", ".join(f"{n}=True" for n in forced)
        )


def _assert_native_ppo_clip_config(config: Any) -> None:
    """Arm 1 must use verl native bypass_mode or first-class async_ppo_clip."""
    _, policy_loss_cfg = _actor_view(config)
    if policy_loss_cfg is None:
        raise RuntimeError("gate5b fail-closed: Arm 1 requires policy_loss config")
    rollout_corr = _cfg_get(policy_loss_cfg, "rollout_correction", None)
    if rollout_corr is None:
        raise RuntimeError("gate5b fail-closed: Arm 1 requires rollout_correction config")
    loss_mode = str(_cfg_get(policy_loss_cfg, "loss_mode", "") or "").strip().lower()
    if loss_mode not in ("bypass_mode", "async_ppo_clip"):
        raise RuntimeError(
            "gate5b fail-closed: Arm 1 requires policy_loss.loss_mode in ('bypass_mode', 'async_ppo_clip'), "
            f"got {loss_mode!r}"
        )
    loss_type = str(_cfg_get(rollout_corr, "loss_type", "") or "").strip().lower()
    if loss_type != "ppo_clip":
        raise RuntimeError(
            "gate5b fail-closed: Arm 1 ppo_clip selector requires "
            f"rollout_correction.loss_type='ppo_clip', got {loss_type!r}"
        )


def _assert_arm_matches_rollout_correction(config: Any, mode: str) -> None:
    """Fail closed unless typed rollout_correction matches the selected arm exactly."""
    _, policy_loss_cfg = _actor_view(config)
    if policy_loss_cfg is None:
        raise RuntimeError("gate5b fail-closed: policy_loss config missing")
    pl_loss_mode = str(_cfg_get(policy_loss_cfg, "loss_mode", "") or "").strip().lower()
    allowed_pl = _REGISTERED_POLICY_LOSS_BY_GATE5B_MODE.get(mode)
    if allowed_pl is None:
        raise ValueError(f"Unsupported gate5b loss_mode={mode!r}")
    if pl_loss_mode not in allowed_pl:
        raise RuntimeError(
            f"gate5b fail-closed: loss_mode={mode!r} requires actor.policy_loss.loss_mode in "
            f"{allowed_pl}, got {pl_loss_mode!r}"
        )
    loss_type = str(_rc_get_required(config, "loss_type")).strip().lower()
    bypass_mode = _rc_get_present(config, "bypass_mode")
    rollout_is = _rc_get_present(config, "rollout_is")
    rollout_is_threshold = _rc_get_present(config, "rollout_is_threshold")
    batch_normalize = bool(_rc_get_present(config, "rollout_is_batch_normalize"))
    rollout_rs = _rc_get_present(config, "rollout_rs")
    score_centering = bool(_rc_get_present(config, "score_centering"))
    if mode in ("gspo", "cispo"):
        if score_centering:
            raise RuntimeError(
                f"gate5b fail-closed: {mode} baseline requires score_centering=false "
                f"(use 'rsc_{mode}' for support-aligned Score-Centered {mode.upper()})"
            )
        if rollout_is is not None:
            raise RuntimeError(f"gate5b fail-closed: {mode} requires rollout_is=None, got {rollout_is!r}")
        if rollout_rs is not None:
            raise RuntimeError(f"gate5b fail-closed: {mode} requires rollout_rs=None, got {rollout_rs!r}")
        if batch_normalize:
            raise RuntimeError(f"gate5b fail-closed: {mode} requires rollout_is_batch_normalize=False")
        return
    if mode == "no_rsc":
        if not bool(bypass_mode):
            raise RuntimeError(
                "gate5b fail-closed: rollout_correction.bypass_mode must be True for no_rsc; "
                f"got {bypass_mode!r}"
            )
        if score_centering:
            raise RuntimeError(
                "gate5b fail-closed: no_rsc requires score_centering=false "
                "(explicit opt-in for the true No-RSC ablation)"
            )
        if loss_type not in ("reinforce", "ppo_clip"):
            raise RuntimeError(
                "gate5b fail-closed: no_rsc requires rollout_correction.loss_type in "
                f"('reinforce', 'ppo_clip'), got {loss_type!r}"
            )
        if rollout_is not in (None, "token"):
            raise RuntimeError(
                "gate5b fail-closed: no_rsc requires rollout_correction.rollout_is=None or 'token', "
                f"got {rollout_is!r}"
            )
        if rollout_rs is not None:
            raise RuntimeError(
                "gate5b fail-closed: no_rsc requires rollout_correction.rollout_rs=None, "
                f"got {rollout_rs!r}"
            )
        if batch_normalize:
            raise RuntimeError("gate5b fail-closed: no_rsc requires rollout_is_batch_normalize=False")
        if rollout_is == "token" and rollout_is_threshold is not None:
            _validate_positive("rollout_is_threshold", rollout_is_threshold)
        return
    if mode in ("rsc_gspo", "rsc_cispo"):
        if score_centering and not bool(bypass_mode):
            raise RuntimeError(
                f"gate5b fail-closed: {mode} with score_centering=true requires bypass_mode=True"
            )
        if rollout_is is not None:
            raise RuntimeError(
                f"gate5b fail-closed: {mode} requires rollout_is=None "
                f"(turn/sequence ratios are handled natively), got {rollout_is!r}"
            )
        if rollout_rs is not None:
            raise RuntimeError(f"gate5b fail-closed: {mode} requires rollout_rs=None, got {rollout_rs!r}")
        if batch_normalize:
            raise RuntimeError(f"gate5b fail-closed: {mode} requires rollout_is_batch_normalize=False")
        rc_block = _require_rollout_correction_block(config)
        tr_mode = str(_cfg_get(rc_block, "turn_ratio_mode", "inclusive") or "inclusive").strip().lower()
        if tr_mode not in ("inclusive", "loo"):
            raise RuntimeError(
                f"gate5b fail-closed: {mode} requires turn_ratio_mode in ('inclusive', 'loo'), got {tr_mode!r}"
            )
        if mode == "rsc_cispo":
            c_gran = str(_cfg_get(rc_block, "cispo_granularity", "auto") or "auto").strip().lower()
            if c_gran not in ("auto", "turn", "token"):
                raise RuntimeError(
                    "gate5b fail-closed: rsc_cispo requires cispo_granularity in ('auto', 'turn', 'token'), "
                    f"got {c_gran!r}"
                )
        beta_raw = _cfg_get(rc_block, "rsc_beta", 0.0)
        beta_val = _validate_nonneg("rsc_beta", 0.0 if beta_raw is None else beta_raw)
        if beta_val > 0.0 and not score_centering:
            raise RuntimeError(
                f"gate5b fail-closed: {mode} with rsc_beta={beta_val}>0 requires score_centering=true "
                "(support KL tensors are produced by the score-centering logits processor)"
            )
        return
    if not bool(bypass_mode):
        raise RuntimeError(
            "gate5b fail-closed: rollout_correction.bypass_mode must be True for Arm 1/2a/2b; "
            f"got {bypass_mode!r}"
        )
    if not score_centering:
        raise RuntimeError(
            "gate5b fail-closed: score_centering=true is required for Arm 1/2a/2b "
            f"(mode={mode!r}); score_centering=false requires gate5b_loss_mode in "
            "('no_rsc', 'gspo', 'cispo', 'rsc_gspo', 'rsc_cispo')"
        )
    if rollout_rs is not None:
        raise RuntimeError(
            "gate5b fail-closed: rollout_rs must be None with score centering; "
            f"got {rollout_rs!r}"
        )
    if batch_normalize:
        raise RuntimeError("gate5b fail-closed: rollout_is_batch_normalize must be False with score centering")
    if mode == "rsc_tis":
        if loss_type != "reinforce":
            raise RuntimeError(
                "gate5b fail-closed: rsc_tis requires rollout_correction.loss_type='reinforce', "
                f"got {loss_type!r}"
            )
        if rollout_is != "token":
            raise RuntimeError(
                "gate5b fail-closed: rsc_tis requires rollout_correction.rollout_is='token', "
                f"got {rollout_is!r}"
            )
        _validate_positive("rollout_is_threshold", rollout_is_threshold)
    elif mode == "sfc_kl":
        if loss_type != "reinforce":
            raise RuntimeError(
                "gate5b fail-closed: sfc_kl requires rollout_correction.loss_type='reinforce', "
                f"got {loss_type!r}"
            )
        if rollout_is is not None:
            raise RuntimeError(
                "gate5b fail-closed: sfc_kl requires rollout_correction.rollout_is=None, "
                f"got {rollout_is!r}"
            )
        if rollout_is_threshold is not None:
            raise RuntimeError(
                "gate5b fail-closed: sfc_kl requires rollout_correction.rollout_is_threshold=None, "
                f"got {rollout_is_threshold!r}"
            )
    elif mode == "ppo_clip":
        if loss_type != "ppo_clip":
            raise RuntimeError(
                "gate5b fail-closed: Arm 1 ppo_clip selector requires "
                f"rollout_correction.loss_type='ppo_clip', got {loss_type!r}"
            )
        if rollout_is not in (None, "token"):
            raise RuntimeError(
                "gate5b fail-closed: Arm 1 requires rollout_is in (None, 'token'), "
                f"got {rollout_is!r}"
            )
        _assert_no_forced_reverse_kl(config)
        _assert_native_ppo_clip_config(config)
    else:
        raise ValueError(f"Unsupported gate5b loss_mode={mode!r}")


def _tensor_scalar_mean(value: Any, default: float | None) -> float:
    if value is None:
        return float(default) if default is not None else 0.0
    try:
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return float(default) if default is not None else 0.0
            return float(value.detach().float().mean().item())
        if isinstance(value, (list, tuple)):
            vals = [float(v) for v in value]
            return sum(vals) / len(vals) if vals else (float(default) if default is not None else 0.0)
        return float(value)
    except Exception:  # noqa: BLE001
        return float(default) if default is not None else 0.0


def _peak_vram_gib() -> float:
    try:
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024.0**3))
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def _emit_actor_metrics(
    *,
    mode: str,
    model_output: dict[str, Any],
    d_kl_ps_q: float,
    kl_loss_value: float | None,
    step_wall_sec: float,
    fallback: bool = False,
    extra: dict[str, Any] | None = None,
    masked_support_scalars: dict[str, float] | None = None,
    sc_enabled: bool = True,
) -> None:
    try:
        from .evidence_collector import append_actor_metrics_evidence

        if not sc_enabled:
            sc_aligned: float | None = None
            sc_unknown: float | None = None
            q_mass: float | None = None
            sc_train_head_mass: float | None = None
        else:
            sc_aligned = _tensor_scalar_mean(model_output.get("sc_support_aligned"), 1.0)
            sc_unknown = _tensor_scalar_mean(model_output.get("sc_support_unknown"), 0.0)
            q_mass = _tensor_scalar_mean(
                model_output.get("sc_sampler_head_mass", model_output.get("sc_sampler_tail_mass")), 1.0
            )
            if model_output.get("sc_sampler_head_mass") is None and model_output.get("sc_sampler_tail_mass") is not None:
                q_mass = 1.0 - _tensor_scalar_mean(model_output.get("sc_sampler_tail_mass"), 0.0)
            sc_train_head_mass = _tensor_scalar_mean(model_output.get("sc_train_head_mass"), None)
            if masked_support_scalars:
                if masked_support_scalars.get("sc_support_aligned") is not None:
                    sc_aligned = float(masked_support_scalars["sc_support_aligned"])
                if masked_support_scalars.get("sc_support_unknown") is not None:
                    sc_unknown = float(masked_support_scalars["sc_support_unknown"])
                if masked_support_scalars.get("sc_sampler_head_mass") is not None:
                    q_mass = float(masked_support_scalars["sc_sampler_head_mass"])
                if masked_support_scalars.get("sc_train_head_mass") is not None:
                    sc_train_head_mass = float(masked_support_scalars["sc_train_head_mass"])
        record: dict[str, Any] = {
            "sc_support_aligned": float(sc_aligned) if sc_aligned is not None else None,
            "sc_support_unknown": float(sc_unknown) if sc_unknown is not None else None,
            "q_mass_mean": float(q_mass) if q_mass is not None else None,
            "d_kl_ps_q": float(d_kl_ps_q),
            "loss_mode": str(mode),
            "actor/gate5b_loss_mode": str(mode),
            "step_wall_sec": float(step_wall_sec),
            "peak_vram_gib": float(_peak_vram_gib()),
            "fallback": bool(fallback),
            "kl_loss": float(kl_loss_value) if kl_loss_value is not None else 0.0,
        }
        if sc_train_head_mass is not None:
            record["sc_train_head_mass"] = float(sc_train_head_mass)
        if extra:
            record.update(extra)
        append_actor_metrics_evidence(record)
    except Exception:  # noqa: BLE001
        pass


def _data_get_field(data: Any, key: str) -> Any:
    if data is None:
        return _MISSING
    try:
        if hasattr(data, "keys") and key in set(data.keys()):
            return data[key]
    except Exception:  # noqa: BLE001
        pass
    if isinstance(data, dict) and key in data:
        return data[key]
    try:
        val = data.get(key, _MISSING)
        if val is not _MISSING and val is not None:
            return val
    except Exception:  # noqa: BLE001
        pass
    return _MISSING


def _to_padded_response_field(
    raw: Any,
    data: Any,
    key: str,
    target_shape: tuple[int, int],
    *,
    allow_row_broadcast: bool = False,
) -> Any:
    """Convert a nested / padded / per-row TensorDict field to padded (B, T)."""
    if not isinstance(raw, torch.Tensor):
        return None
    if raw.is_nested:
        padded = None
        try:
            if hasattr(data, "select"):
                sel = data.select(key)
                if hasattr(sel, "to_padded_tensor"):
                    got = sel.to_padded_tensor()
                    if hasattr(got, "get"):
                        padded = got.get(key)
                    if padded is None:
                        padded = got[key]
        except Exception:  # noqa: BLE001
            padded = None
        if padded is None:
            try:
                padded = raw.to_padded_tensor(0)
            except Exception:  # noqa: BLE001
                return None
    else:
        padded = raw
    if not isinstance(padded, torch.Tensor):
        return None
    b, t = int(target_shape[0]), int(target_shape[1])
    if padded.ndim == 2:
        if int(padded.shape[0]) != b:
            return None
        width = int(padded.shape[1])
        if width < t:
            pad = padded.new_zeros((b, t - width))
            padded = torch.cat([padded, pad], dim=1)
        elif width > t:
            padded = padded[:, :t]
        return padded
    if padded.ndim == 1 and int(padded.shape[0]) == b and allow_row_broadcast:
        return padded.unsqueeze(1).expand(b, t).contiguous()
    return None


def _unwrap_non_tensor_scalar(val: Any) -> int | None:
    """Unwrap NonTensorData / 0-D Tensor / numpy scalar into an int (reject bool)."""
    cur = val
    for _ in range(4):
        if cur is None or cur is _MISSING:
            return None
        if isinstance(cur, bool):
            return None
        # verl.utils.tensor.tensordict_utils.NonTensorData stores payload on .data
        if type(cur).__name__ == "NonTensorData" and hasattr(cur, "data"):
            cur = cur.data
            continue
        if isinstance(cur, torch.Tensor):
            if cur.dtype == torch.bool or cur.numel() != 1:
                return None
            cur = cur.detach().item()
            continue
        if hasattr(cur, "item") and callable(cur.item):
            try:
                if hasattr(cur, "size") and not callable(cur.size) and int(cur.size) != 1:
                    return None
                if hasattr(cur, "numel") and callable(cur.numel) and int(cur.numel()) != 1:
                    return None
                cur = cur.item()
                continue
            except Exception:  # noqa: BLE001
                return None
        break
    if isinstance(cur, bool) or cur is None or cur is _MISSING:
        return None
    if isinstance(cur, int):
        return int(cur)
    if isinstance(cur, float):
        if math.isfinite(cur) and cur.is_integer():
            return int(cur)
        return None
    if isinstance(cur, str):
        txt = cur.strip()
        if not txt:
            return None
        try:
            return int(txt)
        except ValueError:
            return None
    return None


def _version_span_bucket_metrics(
    *,
    data: Any,
    response_mask: torch.Tensor,
    m_out: dict[str, Any],
    log_support: torch.Tensor,
    train_head_mass: torch.Tensor | None,
    mode: str,
    rollout_is_threshold: Any,
) -> dict[str, Any]:
    """Support-normalized per-version_span / traj_staleness bucket diagnostics.

    M4: IS ratio uses the support-normalized trainer log-prob
    ``(log_probs - log_support) - old_log_probs`` (NOT full-vocab
    ``log_probs - old_log_probs``).  Buckets are span=0 / span=1 / span>=2 for
    both ``version_span`` and ``traj_staleness``; padding rows have tag -1 and
    all statistics are masked by ``response_mask``.

    TIS-only fields (``ess``, ``is_clip_frac``, ``is_clip_count``,
    ``weight_sum``, ``weight_sq_sum``) are emitted ONLY for ``mode == "rsc_tis"``
    with a validated positive ``rollout_is_threshold``; non-TIS modes
    (``sfc_kl``, ``ppo_clip``) never silently fall back to ``cap=2.0`` and emit
    ``None`` for those fields with ``tis_active=False``.
    """
    if not isinstance(response_mask, torch.Tensor):
        return {}
    response_mask = response_mask.to(torch.bool)
    if response_mask.ndim != 2:
        return {}
    b, t = int(response_mask.shape[0]), int(response_mask.shape[1])
    raw_vs = _data_get_field(data, "version_span")
    raw_st = _data_get_field(data, "traj_staleness")
    if raw_vs is _MISSING and raw_st is _MISSING:
        return {}
    if not isinstance(m_out, dict):
        return {}

    tis_active = mode == "rsc_tis"
    cap: float | None = None
    raw_is: torch.Tensor | None = None
    is_weights: torch.Tensor | None = None
    non_tis_reason: str | None = None if tis_active else f"non_tis_mode:{mode}"

    def _to_padded_2d(raw_tensor: Any) -> torch.Tensor | None:
        if raw_tensor is None:
            return None
        if (
            isinstance(raw_tensor, torch.Tensor)
            and not raw_tensor.is_nested
            and tuple(raw_tensor.shape) == (b, t)
        ):
            return raw_tensor.float()
        from verl.utils.tensor.padding import no_padding_2_padding

        padded = no_padding_2_padding(raw_tensor, data).float()
        if tuple(padded.shape) != (b, t):
            return None
        return padded

    if tis_active:
        parsed_cap: float | None = None
        if rollout_is_threshold is not None and not isinstance(rollout_is_threshold, bool):
            if isinstance(rollout_is_threshold, (int, float)):
                fv = float(rollout_is_threshold)
                if math.isfinite(fv) and fv > 0.0:
                    parsed_cap = fv
            elif isinstance(rollout_is_threshold, str):
                txt = rollout_is_threshold.strip()
                try:
                    fv = float(txt.rsplit("_", 1)[-1]) if "_" in txt else float(txt)
                    if math.isfinite(fv) and fv > 0.0:
                        parsed_cap = fv
                except ValueError:
                    parsed_cap = None
        if parsed_cap is None:
            raise ValueError(
                "gate5b fail-closed: rsc_tis bucket metrics require a positive finite "
                f"rollout_is_threshold, got {rollout_is_threshold!r}"
            )
        cap = parsed_cap
        raw_lp = m_out.get("log_probs")
        if raw_lp is None:
            raise ValueError("gate5b: rsc_tis bucket metrics missing model_output['log_probs']")
        log_probs = _to_padded_2d(raw_lp)
        if log_probs is None:
            raise ValueError(
                f"gate5b: rsc_tis bucket metrics log_probs shape mismatch (expected {(b, t)})"
            )
        raw_old = _data_get_field(data, "old_log_probs")
        if raw_old is _MISSING:
            raise ValueError("gate5b: rsc_tis bucket metrics missing data['old_log_probs']")
        old_lp = _to_padded_response_field(
            raw_old, data, "old_log_probs", (b, t), allow_row_broadcast=False
        )
        if old_lp is None:
            raise ValueError(
                f"gate5b: rsc_tis bucket metrics old_log_probs shape mismatch (expected {(b, t)})"
            )
        old_lp = old_lp.float()
        if not isinstance(log_support, torch.Tensor) or tuple(log_support.shape) != (b, t):
            raise ValueError(
                f"gate5b: rsc_tis bucket metrics log_support shape mismatch (expected {(b, t)})"
            )
        # Support-normalized IS log ratio (M4 Finding-3 fix).
        log_ratio = (log_probs - log_support.float()) - old_lp
        if not bool(torch.isfinite(log_ratio[response_mask]).all().item()):
            raise ValueError("gate5b: non-finite support-normalized log_ratio on response_mask")
        raw_is = torch.exp(
            torch.clamp(log_ratio, min=-float(TIS_LOG_RATIO_CLAMP), max=float(TIS_LOG_RATIO_CLAMP))
        )
        is_weights = torch.clamp(raw_is, max=cap)

    dkl_key = "sc_d_kl_fwd_in" if mode == "sfc_kl" else "sc_d_kl_rev_in"
    dkl_padded = None
    if dkl_key in m_out:
        dkl_padded = _to_padded_2d(m_out.get(dkl_key))
    thm = None
    if isinstance(train_head_mass, torch.Tensor) and tuple(train_head_mass.shape) == (b, t):
        thm = train_head_mass.float()

    valid_row = response_mask.any(dim=1)
    first_idx = response_mask.to(torch.int64).argmax(dim=1)

    def _tag_pair(raw: Any, key: str) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if raw is _MISSING:
            return None, None
        padded = _to_padded_response_field(raw, data, key, (b, t), allow_row_broadcast=True)
        if padded is None:
            return None, None
        token_tags = padded.to(torch.int64)
        row_tags = token_tags.gather(1, first_idx.unsqueeze(1)).squeeze(1)
        row_tags = torch.where(valid_row, row_tags, torch.full_like(row_tags, -1))
        return token_tags, row_tags

    def _empty_bucket(seqs: int) -> dict[str, Any]:
        return {
            "seqs": seqs,
            "resp_tokens": 0,
            "tis_active": tis_active,
            "tis_cap": cap,
            "non_tis_reason": non_tis_reason,
            "ess": 0.0 if tis_active else None,
            "is_clip_frac": 0.0 if tis_active else None,
            "is_clip_count": 0 if tis_active else None,
            "weight_sum": 0.0 if tis_active else None,
            "weight_sq_sum": 0.0 if tis_active else None,
            "d_kl": 0.0 if dkl_padded is not None else None,
            "d_kl_sum": 0.0 if dkl_padded is not None else None,
            "d_kl_tokens": 0,
            "sc_train_head_mass": 0.0 if thm is not None else None,
            "sc_train_head_mass_sum": 0.0 if thm is not None else None,
            "sc_train_head_mass_tokens": 0,
        }

    def _bucket_stats(
        token_tags: torch.Tensor | None, row_tags: torch.Tensor | None, label: str
    ) -> dict[str, Any]:
        if row_tags is None or token_tags is None:
            return _empty_bucket(0)
        if label == "0":
            row_cond = row_tags == 0
            tok_cond = token_tags == 0
        elif label == "1":
            row_cond = row_tags == 1
            tok_cond = token_tags == 1
        else:
            row_cond = row_tags >= 2
            tok_cond = token_tags >= 2
        row_in = valid_row & row_cond & (row_tags >= 0)
        tok_in = response_mask & row_in.unsqueeze(1) & tok_cond
        seqs = int(row_in.sum().item())
        ntok = int(tok_in.sum().item())
        if ntok <= 0:
            return _empty_bucket(seqs)

        if tis_active and is_weights is not None and raw_is is not None and cap is not None:
            w = is_weights[tok_in].double()
            weight_sum = float(w.sum().item())
            weight_sq_sum = float(w.square().sum().item())
            ess = (
                float((weight_sum * weight_sum) / (float(ntok) * weight_sq_sum))
                if weight_sum > 0.0 and weight_sq_sum > 0.0
                else 0.0
            )
            clip_count = int((raw_is[tok_in] > cap).sum().item())
            clip_frac = float(clip_count) / float(ntok)
        else:
            weight_sum = None
            weight_sq_sum = None
            ess = None
            clip_count = None
            clip_frac = None

        if dkl_padded is not None:
            dkl_vals = dkl_padded[tok_in].double()
            dkl_sum = float(dkl_vals.sum().item())
            dkl_tokens = ntok
            dkl = dkl_sum / float(ntok)
        else:
            dkl_sum = None
            dkl_tokens = 0
            dkl = None

        if thm is not None:
            thm_vals = thm[tok_in].double()
            thm_sum = float(thm_vals.sum().item())
            thm_tokens = ntok
            head_mass = thm_sum / float(ntok)
        else:
            thm_sum = None
            thm_tokens = 0
            head_mass = None

        return {
            "seqs": seqs,
            "resp_tokens": ntok,
            "tis_active": tis_active,
            "tis_cap": cap,
            "non_tis_reason": non_tis_reason,
            "ess": ess,
            "is_clip_frac": clip_frac,
            "is_clip_count": clip_count,
            "weight_sum": weight_sum,
            "weight_sq_sum": weight_sq_sum,
            "d_kl": dkl,
            "d_kl_sum": dkl_sum,
            "d_kl_tokens": dkl_tokens,
            "sc_train_head_mass": head_mass,
            "sc_train_head_mass_sum": thm_sum,
            "sc_train_head_mass_tokens": thm_tokens,
        }

    vs_tok, vs_row = _tag_pair(raw_vs, "version_span")
    st_tok, st_row = _tag_pair(raw_st, "traj_staleness")
    return {
        "by_version_span": {
            label: _bucket_stats(vs_tok, vs_row, label) for label in ("0", "1", "2+")
        },
        "by_staleness": {
            label: _bucket_stats(st_tok, st_row, label) for label in ("0", "1", "2+")
        },
    }


def _validate_runtime_topk_rows(data: Any, response_mask: torch.Tensor, no_padding_2_padding) -> None:
    """Fail-closed runtime check of raw top-k rows on valid assistant tokens."""
    from .contract_core import LOCKED_TOPK_LOG_PROBS
    from .topk_validation import validate_topk_rows

    ids_raw = _cfg_get(data, "rollout_topk_ids", _MISSING)
    lp_raw = _cfg_get(data, "rollout_topk_log_probs", _MISSING)
    missing = [
        name
        for name, val in (("rollout_topk_ids", ids_raw), ("rollout_topk_log_probs", lp_raw))
        if val is _MISSING
    ]
    if missing:
        raise ValueError(
            "gate5b fail-closed: mount requires " + ", ".join(missing) + " in data for top-k contract validation"
        )
    try:
        ids_padded = no_padding_2_padding(ids_raw, data)
        lp_padded = no_padding_2_padding(lp_raw, data)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            "gate5b fail-closed: failed to pad rollout top-k tensors for contract validation "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    if not isinstance(ids_padded, torch.Tensor) or not isinstance(lp_padded, torch.Tensor):
        raise ValueError("gate5b fail-closed: padded rollout top-k values must be tensors")
    if ids_padded.ndim != 3 or lp_padded.ndim != 3:
        raise ValueError(
            "gate5b fail-closed: padded rollout top-k tensors must be 3D (B, T, K); "
            f"got ids={tuple(ids_padded.shape)} log_probs={tuple(lp_padded.shape)}"
        )
    if ids_padded.shape != lp_padded.shape:
        raise ValueError(
            "gate5b fail-closed: rollout top-k ids/log-probs shape mismatch: "
            f"{tuple(ids_padded.shape)} vs {tuple(lp_padded.shape)}"
        )
    if ids_padded.shape[:2] != response_mask.shape:
        raise ValueError(
            "gate5b fail-closed: padded rollout top-k shape "
            f"{tuple(ids_padded.shape)} does not match response_mask {tuple(response_mask.shape)}"
        )
    if ids_padded.shape[-1] != LOCKED_TOPK_LOG_PROBS:
        raise ValueError(
            f"gate5b fail-closed: rollout top-k width {ids_padded.shape[-1]} != {LOCKED_TOPK_LOG_PROBS}"
        )
    complete_valid = None
    complete_raw = _cfg_get(data, "rollout_support_complete", _MISSING)
    if complete_raw is not _MISSING and complete_raw is not None:
        try:
            complete_padded = no_padding_2_padding(complete_raw, data)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                "gate5b fail-closed: failed to pad rollout_support_complete for top-k validation "
                f"({type(exc).__name__}: {exc})"
            ) from exc
        if not isinstance(complete_padded, torch.Tensor) or complete_padded.shape != response_mask.shape:
            shape = tuple(complete_padded.shape) if isinstance(complete_padded, torch.Tensor) else type(complete_padded).__name__
            raise ValueError(
                f"gate5b fail-closed: rollout_support_complete shape {shape} != response_mask "
                f"{tuple(response_mask.shape)}"
            )
        complete_valid = complete_padded.bool()[response_mask]
    valid_ids = ids_padded[response_mask]
    valid_lp = lp_padded[response_mask]
    try:
        stats = validate_topk_rows(valid_ids, valid_lp, support_complete=complete_valid)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"gate5b fail-closed: top-k contract validation failed: {exc}") from exc
    if float(stats["dup_slot_rows"]) != 0.0:
        raise ValueError(
            "gate5b fail-closed: duplicate top-k token ids on valid response tokens "
            f"(dup_slot_rows={stats['dup_slot_rows']}, num_rows={stats['num_rows']})"
        )
    if float(stats["num_rows"]) > 0.0 and float(stats["rank64_neginf_frac"]) != 1.0:
        raise ValueError(
            "gate5b fail-closed: rank-64 top-k slot must be -inf on valid response tokens "
            f"(rank64_neginf_frac={stats['rank64_neginf_frac']}, num_rows={stats['num_rows']})"
        )
    q_min = float(stats["q_mass_min"])
    q_max = float(stats["q_mass_max"])
    if (
        not math.isfinite(q_min)
        or not math.isfinite(q_max)
        or abs(q_min - 1.0) > Q_MASS_TOL
        or abs(q_max - 1.0) > Q_MASS_TOL
    ):
        raise ValueError(
            f"gate5b fail-closed: raw top-k sampler q mass must be within {Q_MASS_TOL} of 1.0 "
            f"on valid response tokens (min={q_min}, max={q_max})"
        )


def mount_support_guarded_kl(
    config: Any,
    model_output: dict[str, Any],
    data: Any,
    pg_loss: torch.Tensor,
    metrics: dict[str, Any],
    *,
    beta: float | None = None,
    lambda_leak: float | None = None,
    loss_mode: str | None = None,
    sfc_beta_0: float | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Support/KL hook called by ``score_centering_ppo_loss`` from the in-repo
    ``verl/`` source (baseline verl@9cd40aa).

    Parameters come exclusively from the typed
    ``policy_loss.rollout_correction`` block (mirrored by the runner):
    - ``rsc_tis`` (Arm 2b): closed-form reverse KL
      ``rsc_beta * (D_KL(p^S||q) + rsc_lambda_leak * (-log p_theta(S)))``;
    - ``sfc_kl`` (Arm 2a): exact support-guarded forward KL with constant
      ``beta_t = sfc_beta_0``;
    - ``ppo_clip`` (Arm 1): zero extra KL; policy loss is verl's native
      ``bypass_mode`` + ``rollout_correction.loss_type="ppo_clip"`` path.

    Missing/illegal/mismatched config fields and incomplete support receipts
    fail closed.
    """
    t0 = time.perf_counter()
    actor_cfg, _ = _actor_view(config)
    actor_lsf = _cfg_get(actor_cfg, "loss_scale_factor", None)
    if actor_lsf is None:
        actor_lsf = _cfg_get(config, "loss_scale_factor", None)
    if actor_lsf is None:
        raise ValueError(
            "gate5b fail-closed: actor loss_scale_factor missing; "
            "set actor_rollout_ref.actor.loss_scale_factor=512"
        )
    if isinstance(actor_lsf, bool):
        raise ValueError(f"gate5b fail-closed: invalid actor loss_scale_factor={actor_lsf!r}")
    try:
        actor_lsf_val = float(actor_lsf)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"gate5b fail-closed: invalid actor loss_scale_factor={actor_lsf!r}") from exc
    l_norm_val = _validate_l_norm(actor_lsf_val)
    if abs(l_norm_val - float(LOCKED_L_NORM)) > 1e-9:
        raise ValueError(
            "gate5b fail-closed: actor loss_scale_factor="
            f"{actor_lsf_val} != {LOCKED_L_NORM}; seq-mean-token-sum-norm denominator mismatch"
        )
    mode = resolve_loss_mode(config, loss_mode)
    _assert_arm_matches_rollout_correction(config, mode)
    if mode == "no_rsc":
        raise ValueError(
            "gate5b fail-closed: no_rsc uses verl native ppo_loss with score_centering=false; "
            "mount_support_guarded_kl is not applicable"
        )

    beta_val: float | None = None
    lambda_leak_val: float | None = None
    tis_cap_val: float | None = None
    beta_0_val: float | None = None
    if mode == "rsc_tis":
        typed_beta = _validate_nonneg("rsc_beta", _rc_get_required(config, "rsc_beta"))
        typed_lambda = _validate_nonneg(
            "rsc_lambda_leak", _rc_get_required(config, "rsc_lambda_leak")
        )
        if beta is not None:
            override_beta = _validate_nonneg("rsc_beta", beta)
            if abs(override_beta - typed_beta) > 1e-12:
                raise ValueError(
                    f"gate5b fail-closed: rsc_beta override {override_beta!r} conflicts with "
                    f"typed rollout_correction.rsc_beta={typed_beta!r}"
                )
        if lambda_leak is not None:
            override_lambda = _validate_nonneg("rsc_lambda_leak", lambda_leak)
            if abs(override_lambda - typed_lambda) > 1e-12:
                raise ValueError(
                    f"gate5b fail-closed: rsc_lambda_leak override {override_lambda!r} conflicts with "
                    f"typed rollout_correction.rsc_lambda_leak={typed_lambda!r}"
                )
        beta_val = typed_beta
        lambda_leak_val = typed_lambda
        tis_cap_val = _validate_positive(
            "rollout_is_threshold",
            _rc_get_required(config, "rollout_is_threshold"),
        )
    elif mode == "sfc_kl":
        beta_0_val = resolve_sfc_beta_0(config, sfc_beta_0)

    metrics = dict(metrics or {})
    m_out = model_output or {}

    def _metric_agg() -> Any:
        try:
            from verl.utils.logger.metric import AggregationType

            if data is None:
                return AggregationType.MEAN
            dp_size = data["dp_size"] if "dp_size" in data else 1
            batch_tokens = data["batch_num_tokens"] if "batch_num_tokens" in data else None
            global_bsz = data["global_batch_size"] if "global_batch_size" in data else None
            if (
                dp_size > 1
                or batch_tokens is not None
                or global_bsz is not None
                or _cfg_get(actor_cfg, "loss_scale_factor", None) is not None
            ):
                return AggregationType.SUM
            return AggregationType.MEAN
        except Exception:  # noqa: BLE001
            return None

    metric_aggregation = _metric_agg()

    if mode == "rsc_tis":
        if "sc_d_kl_rev_in" not in m_out:
            raise ValueError("gate5b fail-closed: rsc_tis requires exact sc_d_kl_rev_in in model_output")
    elif mode == "sfc_kl":
        if "sc_d_kl_fwd_in" not in m_out:
            raise ValueError(
                "gate5b fail-closed: sfc_kl requires exact sc_d_kl_fwd_in in model_output; "
                "refusing silent fallback to -log_support"
            )
    if "sc_log_support_mass" not in m_out:
        raise ValueError(f"gate5b fail-closed: {mode} requires sc_log_support_mass in model_output")
    try:
        from verl.utils.tensor.padding import no_padding_2_padding
        from verl.trainer.ppo.core_algos import agg_loss
        from verl.utils.logger.metric import AggregationType, Metric
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "gate5b fail-closed: mount_support_guarded_kl cannot import verl internals "
            f"({type(exc).__name__}: {exc}); refusing to silently skip KL"
        ) from exc

    response_mask = data.select("response_mask").to_padded_tensor()["response_mask"].to(bool)
    log_support = no_padding_2_padding(m_out["sc_log_support_mass"], data)
    if log_support.shape != response_mask.shape:
        raise ValueError(
            "gate5b fail-closed: sc_log_support_mass shape "
            f"{tuple(log_support.shape)} != response_mask {tuple(response_mask.shape)}"
        )
    for key in ("sc_support_aligned", "sc_support_unknown", "sc_sampler_head_mass"):
        if key not in m_out:
            raise ValueError(f"gate5b fail-closed: {mode} requires {key} in model_output")
    aligned = no_padding_2_padding(m_out["sc_support_aligned"], data).float()
    unknown = no_padding_2_padding(m_out["sc_support_unknown"], data).float()
    sampler_mass = no_padding_2_padding(m_out["sc_sampler_head_mass"], data).float()
    raw_train_head_mass = m_out.get("sc_train_head_mass")
    train_head_mass = None
    if raw_train_head_mass is not None:
        train_head_mass = no_padding_2_padding(raw_train_head_mass, data).float()
    for key, arr in (
        ("sc_support_aligned", aligned),
        ("sc_support_unknown", unknown),
        ("sc_sampler_head_mass", sampler_mass),
        ("sc_train_head_mass", train_head_mass),
    ):
        if arr is not None and arr.shape != response_mask.shape:
            raise ValueError(
                f"gate5b fail-closed: {key} shape {tuple(arr.shape)} != response_mask "
                f"{tuple(response_mask.shape)}"
            )
    if bool(response_mask.any().item()):
        if not bool((aligned[response_mask] >= 1.0 - SUPPORT_ALIGN_TOL).all().item()):
            raise ValueError(
                "gate5b fail-closed: incomplete sampler support on valid response tokens "
                "(sc_support_aligned)"
            )
        if not bool((unknown[response_mask].abs() <= SUPPORT_ALIGN_TOL).all().item()):
            raise ValueError(
                "gate5b fail-closed: sc_support_unknown must be 0 on valid response tokens"
            )
        if not bool(torch.isfinite(sampler_mass[response_mask]).all().item()) or not bool(
            ((sampler_mass[response_mask] - 1.0).abs() <= Q_MASS_TOL).all().item()
        ):
            raise ValueError(
                "gate5b fail-closed: sampler head mass q(S) must be within "
                f"{Q_MASS_TOL} of 1.0 on valid response tokens"
            )
        if not bool(torch.isfinite(log_support[response_mask]).all().item()):
            raise ValueError("gate5b fail-closed: sc_log_support_mass must be finite on valid response tokens")

    # P0-3: response-masked support scalars (all 3 loss modes) with empty-mask guard.
    resp_tokens = int(response_mask.sum().item())
    masked_support_scalars: dict[str, float]
    if resp_tokens > 0 and bool(response_mask.any().item()):
        masked_support_scalars = {
            "sc_support_aligned": float(aligned[response_mask].float().mean().item()),
            "sc_support_unknown": float(unknown[response_mask].float().mean().item()),
            "sc_sampler_head_mass": float(sampler_mass[response_mask].float().mean().item()),
        }
        if train_head_mass is not None:
            masked_support_scalars["sc_train_head_mass"] = float(
                train_head_mass[response_mask].float().mean().item()
            )
    else:
        masked_support_scalars = {
            "sc_support_aligned": 1.0,
            "sc_support_unknown": 0.0,
            "sc_sampler_head_mass": 1.0,
        }
        if train_head_mass is not None:
            if train_head_mass.numel() > 0 and bool(torch.isfinite(train_head_mass).all().item()):
                masked_support_scalars["sc_train_head_mass"] = float(
                    train_head_mass.float().mean().item()
                )
            else:
                masked_support_scalars["sc_train_head_mass"] = 0.0

    bucket_cap = tis_cap_val if mode == "rsc_tis" else None
    bucket_extra: dict[str, Any] = {}
    try:
        bucket_extra = _version_span_bucket_metrics(
            data=data,
            response_mask=response_mask,
            m_out=m_out,
            log_support=log_support,
            train_head_mass=train_head_mass,
            mode=mode,
            rollout_is_threshold=bucket_cap,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "gate5b version_span bucket metrics failed (mode=%s, %s: %s); "
            "recording bucket_metrics_error instead of silent drop",
            mode,
            type(exc).__name__,
            exc,
        )
        bucket_extra = {
            "bucket_metrics_error": f"{type(exc).__name__}: {exc}",
        }

    global_step_val: int | None = None
    local_trigger_step_val: int | None = None
    _ntb = getattr(data, "non_tensor_batch", None)
    _gs_sources = [data]
    if isinstance(_ntb, dict):
        _gs_sources.append(_ntb)
    _gs_sources.append(config)
    for _source in _gs_sources:
        for _key in ("global_step", "global_steps"):
            try:
                _raw_gs = _cfg_get(_source, _key, _MISSING)
            except Exception:  # noqa: BLE001
                _raw_gs = _MISSING
            _parsed_gs = _unwrap_non_tensor_scalar(_raw_gs)
            if _parsed_gs is not None:
                global_step_val = _parsed_gs
                break
        if global_step_val is not None:
            break
    for _source in _gs_sources:
        try:
            _raw_lts = _cfg_get(_source, "local_trigger_step", _MISSING)
        except Exception:  # noqa: BLE001
            _raw_lts = _MISSING
        _parsed_lts = _unwrap_non_tensor_scalar(_raw_lts)
        if _parsed_lts is not None:
            local_trigger_step_val = _parsed_lts
            break

    _validate_runtime_topk_rows(data, response_mask, no_padding_2_padding)

    global_batch_info = _validate_global_batch_info(
        _cfg_get(config, "global_batch_info", None), l_norm_val
    )
    dp_size_val = int(global_batch_info["dp_size"])

    def _with_actor_extra_ctx(extra_fields: dict[str, Any]) -> dict[str, Any]:
        out_extra = dict(extra_fields)
        out_extra["resp_tokens"] = int(resp_tokens)
        out_extra["dp_size"] = dp_size_val
        if global_step_val is not None:
            out_extra["global_step"] = int(global_step_val)
        if local_trigger_step_val is not None:
            out_extra["local_trigger_step"] = int(local_trigger_step_val)
        return out_extra
    loss_agg_mode = str(_cfg_get(actor_cfg, "loss_agg_mode", "") or "").strip()
    if loss_agg_mode != "seq-mean-token-sum-norm":
        raise ValueError(
            "gate5b fail-closed: loss_agg_mode must be 'seq-mean-token-sum-norm' to honor "
            f"loss_scale_factor={l_norm_val}; got {loss_agg_mode!r}"
        )
    if metric_aggregation is None:
        metric_aggregation = (
            AggregationType.SUM
            if (
                (data["dp_size"] if "dp_size" in data else 1) > 1
                or (data["batch_num_tokens"] if "batch_num_tokens" in data else None) is not None
                or (data["global_batch_size"] if "global_batch_size" in data else None) is not None
                or _cfg_get(actor_cfg, "loss_scale_factor", None) is not None
            )
            else AggregationType.MEAN
        )
    if mode == "ppo_clip":
        zero_kl = float(0.0)
        metrics["actor/gate5b_kl_loss"] = Metric(value=0.0, aggregation=metric_aggregation)
        metrics["actor/gate5b_kl_loss_zero"] = Metric(value=1.0, aggregation=AggregationType.MEAN)
        metrics["actor/gate5b_loss_mode_ppo_clip"] = Metric(value=1.0, aggregation=AggregationType.MEAN)
        _emit_actor_metrics(
            mode=mode,
            model_output=m_out,
            d_kl_ps_q=0.0,
            kl_loss_value=zero_kl,
            step_wall_sec=time.perf_counter() - t0,
            fallback=False,
            extra=_with_actor_extra_ctx(
                {
                    "reverse_kl_zero": True,
                    "l_norm": l_norm_val,
                    "native_ppo_clip_loss": True,
                    "loss_type": "ppo_clip",
                    **bucket_extra,
                }
            ),
            masked_support_scalars=masked_support_scalars,
        )
        return pg_loss, metrics

    leak_mean = agg_loss(
        loss_mat=-log_support, loss_mask=response_mask, loss_agg_mode="token-mean", **global_batch_info
    )
    leak_value = float(leak_mean.detach().item()) if isinstance(leak_mean, torch.Tensor) else float(leak_mean)
    metrics = dict(metrics)
    if mode == "rsc_tis":
        d_kl = no_padding_2_padding(m_out["sc_d_kl_rev_in"], data)
        if d_kl.shape != response_mask.shape:
            raise ValueError(
                "gate5b fail-closed: sc_d_kl_rev_in shape "
                f"{tuple(d_kl.shape)} != response_mask {tuple(response_mask.shape)}"
            )
        if not bool(torch.isfinite(d_kl[response_mask]).all().item()):
            raise ValueError("gate5b fail-closed: sc_d_kl_rev_in must be finite on valid response tokens")
        kl_tok = d_kl + float(lambda_leak_val) * (-log_support)
        kl_loss = agg_loss(
            loss_mat=kl_tok,
            loss_mask=response_mask,
            loss_agg_mode=loss_agg_mode,
            **global_batch_info,
        )
        loss = pg_loss + float(beta_val) * kl_loss
        d_kl_mean = agg_loss(
            loss_mat=d_kl, loss_mask=response_mask, loss_agg_mode="token-mean", **global_batch_info
        )
        d_kl_value = float(d_kl_mean.detach().item()) if isinstance(d_kl_mean, torch.Tensor) else float(d_kl_mean)
        kl_loss_value = float(kl_loss.detach().item()) if isinstance(kl_loss, torch.Tensor) else float(kl_loss)
        metrics["actor/gate5b_kl_loss"] = Metric(value=kl_loss, aggregation=metric_aggregation)
        metrics["actor/gate5b_d_kl_rev_in"] = Metric(value=d_kl_mean, aggregation=metric_aggregation)
        metrics["actor/gate5b_d_kl_ps_q"] = Metric(value=d_kl_mean, aggregation=metric_aggregation)
        metrics["actor/gate5b_leak_barrier"] = Metric(value=leak_mean, aggregation=metric_aggregation)
        metrics["actor/gate5b_l_norm"] = Metric(value=l_norm_val, aggregation=AggregationType.MEAN)
        metrics["actor/gate5b_loss_mode_rsc_tis"] = Metric(value=1.0, aggregation=AggregationType.MEAN)
        _emit_actor_metrics(
            mode=mode,
            model_output=m_out,
            d_kl_ps_q=d_kl_value,
            kl_loss_value=kl_loss_value,
            step_wall_sec=time.perf_counter() - t0,
            fallback=False,
            extra=_with_actor_extra_ctx(
                {
                    "d_kl_rev_in": d_kl_value,
                    "leak_barrier": leak_value,
                    "rsc_beta": float(beta_val),
                    "rsc_lambda_leak": float(lambda_leak_val),
                    "tis_cap": float(tis_cap_val),
                    "l_norm": l_norm_val,
                    **bucket_extra,
                }
            ),
            masked_support_scalars=masked_support_scalars,
        )
        return loss, metrics

    # sfc_kl (Arm 2a): exact forward KL beta_t * (D_KL(q || p^S) + (-log p_theta(S))).
    # Fail-closed: sc_d_kl_fwd_in presence validated above; no silent -log_support fallback.
    d_kl_fwd = no_padding_2_padding(m_out["sc_d_kl_fwd_in"], data)
    if d_kl_fwd.shape != response_mask.shape:
        raise ValueError(
            "gate5b fail-closed: sc_d_kl_fwd_in shape "
            f"{tuple(d_kl_fwd.shape)} != response_mask {tuple(response_mask.shape)}"
        )
    if not bool(torch.isfinite(d_kl_fwd[response_mask]).all().item()):
        raise ValueError("gate5b fail-closed: sc_d_kl_fwd_in must be finite on valid response tokens")
    kl_tok = d_kl_fwd + (-log_support)
    kl_loss = agg_loss(
        loss_mat=kl_tok,
        loss_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        **global_batch_info,
    )
    d_fwd_mean = agg_loss(
        loss_mat=d_kl_fwd, loss_mask=response_mask, loss_agg_mode="token-mean", **global_batch_info
    )
    d_fwd_total_mean = agg_loss(
        loss_mat=kl_tok, loss_mask=response_mask, loss_agg_mode="token-mean", **global_batch_info
    )
    beta_0 = float(beta_0_val)
    beta_t = beta_0  # constant beta schedule
    loss = pg_loss + beta_t * kl_loss
    d_fwd_value = float(d_fwd_mean.detach().item()) if isinstance(d_fwd_mean, torch.Tensor) else float(d_fwd_mean)
    d_fwd_total_value = (
        float(d_fwd_total_mean.detach().item())
        if isinstance(d_fwd_total_mean, torch.Tensor)
        else float(d_fwd_total_mean)
    )
    kl_loss_value = float(kl_loss.detach().item()) if isinstance(kl_loss, torch.Tensor) else float(kl_loss)
    metrics["actor/gate5b_kl_loss"] = Metric(value=kl_loss, aggregation=metric_aggregation)
    metrics["actor/gate5b_d_kl_fwd_in"] = Metric(value=d_fwd_mean, aggregation=metric_aggregation)
    metrics["actor/gate5b_d_kl_fwd_total"] = Metric(value=d_fwd_total_mean, aggregation=metric_aggregation)
    metrics["actor/gate5b_d_kl_q_ps"] = Metric(value=d_fwd_mean, aggregation=metric_aggregation)
    metrics["actor/gate5b_leak_barrier"] = Metric(value=leak_mean, aggregation=metric_aggregation)
    metrics["actor/gate5b_sfc_beta_0"] = Metric(value=beta_0, aggregation=AggregationType.MEAN)
    metrics["actor/gate5b_sfc_beta_t"] = Metric(value=beta_t, aggregation=AggregationType.MEAN)
    metrics["actor/gate5b_l_norm"] = Metric(value=l_norm_val, aggregation=AggregationType.MEAN)
    metrics["actor/gate5b_loss_mode_sfc_kl"] = Metric(value=1.0, aggregation=AggregationType.MEAN)
    _emit_actor_metrics(
        mode=mode,
        model_output=m_out,
        d_kl_ps_q=d_fwd_value,
        kl_loss_value=kl_loss_value,
        step_wall_sec=time.perf_counter() - t0,
        fallback=False,
        extra=_with_actor_extra_ctx(
            {
                "d_kl_fwd_in": d_fwd_value,
                "d_kl_fwd_total": d_fwd_total_value,
                "leak_barrier": leak_value,
                "sfc_beta_0": beta_0,
                "sfc_beta_t": beta_t,
                "l_norm": l_norm_val,
                **bucket_extra,
            }
        ),
        masked_support_scalars=masked_support_scalars,
    )
    return loss, metrics


def emit_unified_actor_telemetry(
    *,
    config: Any,
    loss_mode: str,
    model_output: dict[str, Any],
    data: Any,
    response_mask: torch.Tensor,
    log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    pg_metrics: dict[str, Any],
    sc_extras: dict[str, Any] | None = None,
    step_wall_sec: float = 0.0,
) -> None:
    """Unified actor_metrics.jsonl telemetry for ALL policy losses (solves D-04).

    Emits dp_size, global_step, resp_tokens, loss/KL scalars, and version_span /
    traj_staleness buckets for first-class registered async_* losses as well as
    off-SC baselines (no_rsc, gspo, cispo, vanilla).
    """
    try:
        resp_mask_b = response_mask.to(torch.bool)
        resp_tokens = int(resp_mask_b.sum().item())
        actor_cfg, _ = _actor_view(config)
        gbi = _cfg_get(actor_cfg, "global_batch_info", None) or _cfg_get(config, "global_batch_info", None)
        dp_size_val = 1
        raw_dp = gbi.get("dp_size", None) if isinstance(gbi, dict) else None
        if raw_dp is None:
            raw_dp = _cfg_get(data, "dp_size", None)
        if isinstance(raw_dp, int) and not isinstance(raw_dp, bool) and raw_dp >= 1:
            dp_size_val = int(raw_dp)

        global_step_val: int | None = None
        local_trigger_step_val: int | None = None
        _ntb = getattr(data, "non_tensor_batch", None)
        _gs_sources = [data]
        if isinstance(_ntb, dict):
            _gs_sources.append(_ntb)
        _gs_sources.append(config)
        for _source in _gs_sources:
            for _key in ("global_step", "global_steps"):
                try:
                    _raw_gs = _cfg_get(_source, _key, _MISSING)
                except Exception:  # noqa: BLE001
                    _raw_gs = _MISSING
                _parsed_gs = _unwrap_non_tensor_scalar(_raw_gs)
                if _parsed_gs is not None:
                    global_step_val = _parsed_gs
                    break
            if global_step_val is not None:
                break
        for _source in _gs_sources:
            try:
                _raw_lts = _cfg_get(_source, "local_trigger_step", _MISSING)
            except Exception:  # noqa: BLE001
                _raw_lts = _MISSING
            _parsed_lts = _unwrap_non_tensor_scalar(_raw_lts)
            if _parsed_lts is not None:
                local_trigger_step_val = _parsed_lts
                break

        rc_block = _rollout_correction_block(config) or {}
        g5_mode = str(_cfg_get(rc_block, "gate5b_loss_mode", loss_mode) or loss_mode).strip().lower()
        sc_ex = sc_extras if isinstance(sc_extras, dict) else {}
        log_support = sc_ex.get("sc_log_support_mass")
        if log_support is None:
            log_support = torch.zeros_like(log_prob, dtype=torch.float32)
        train_head_mass = sc_ex.get("sc_train_head_mass")
        tis_cap_val: float | None = None
        bucket_mode = g5_mode
        if g5_mode == "rsc_tis" or loss_mode == "async_rsc_tis":
            bucket_mode = "rsc_tis"
            raw_thresh = _cfg_get(rc_block, "rollout_is_threshold", None)
            if raw_thresh is not None and not isinstance(raw_thresh, bool):
                try:
                    tis_cap_val = float(raw_thresh)
                except (TypeError, ValueError):
                    tis_cap_val = None
        elif g5_mode == "sfc_kl" or loss_mode == "async_sfc_kl":
            bucket_mode = "sfc_kl"

        # Prepare bucket m_out: log_prob passed into ppo_loss is already shifted by
        # -log_support when score_centering=True, so reconstruct raw log_probs for
        # _version_span_bucket_metrics which applies (log_probs - log_support) - old_lp.
        bucket_m_out: dict[str, Any] = dict(model_output or {})
        bucket_m_out["log_probs"] = log_prob.detach() + log_support.detach()
        for k in ("sc_d_kl_rev_in", "sc_d_kl_fwd_in"):
            if k in sc_ex and sc_ex[k] is not None:
                bucket_m_out[k] = sc_ex[k].detach()
        bucket_data: dict[str, Any] = {"old_log_probs": old_log_prob.detach()}
        for tag_key in ("version_span", "traj_staleness"):
            raw_tag = _cfg_get(data, tag_key, _MISSING)
            if raw_tag is not _MISSING:
                bucket_data[tag_key] = raw_tag
            elif isinstance(_ntb, dict) and tag_key in _ntb:
                bucket_data[tag_key] = _ntb[tag_key]

        bucket_extra: dict[str, Any] = {}
        try:
            bucket_extra = _version_span_bucket_metrics(
                data=bucket_data,
                response_mask=resp_mask_b,
                m_out=bucket_m_out,
                log_support=log_support.detach(),
                train_head_mass=train_head_mass.detach() if isinstance(train_head_mass, torch.Tensor) else None,
                mode=bucket_mode,
                rollout_is_threshold=tis_cap_val if bucket_mode == "rsc_tis" else None,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "gate5b unified telemetry bucket metrics failed (loss_mode=%s, %s: %s)",
                loss_mode,
                type(exc).__name__,
                exc,
            )
            bucket_extra = {"bucket_metrics_error": f"{type(exc).__name__}: {exc}"}

        sc_enabled = bool(_cfg_get(rc_block, "score_centering", False))
        masked_support_scalars: dict[str, float] | None = None
        if sc_enabled:
            if resp_tokens > 0:
                masked_support_scalars = {}
                for sk in (
                    "sc_support_aligned",
                    "sc_support_unknown",
                    "sc_sampler_head_mass",
                    "sc_train_head_mass",
                ):
                    t_val = sc_ex.get(sk)
                    if isinstance(t_val, torch.Tensor) and t_val.shape == resp_mask_b.shape:
                        masked_support_scalars[sk] = float(t_val.detach().float()[resp_mask_b].mean().item())
            else:
                masked_support_scalars = {
                    "sc_support_aligned": 1.0,
                    "sc_support_unknown": 0.0,
                    "sc_sampler_head_mass": 1.0,
                }

        # P1-1 (D-02 contract alignment): summarize_run.py sums per-step actor_metrics rows
        # and divides by dp_size, expecting global token partial sums scaled by dp_size
        # (matching mount_support_guarded_kl agg_loss(..., "token-mean")).
        raw_global_tokens = gbi.get("batch_num_tokens", None) if isinstance(gbi, dict) else None
        if raw_global_tokens is None:
            raw_global_tokens = _cfg_get(data, "batch_num_tokens", None)
        global_tokens = _unwrap_non_tensor_scalar(raw_global_tokens)
        kl_loss_val = float(pg_metrics.get("kl_loss", 0.0) or 0.0)
        dkl_key = "sc_d_kl_fwd_in" if bucket_mode == "sfc_kl" else "sc_d_kl_rev_in"
        dkl_tensor = sc_ex.get(dkl_key)
        if (
            sc_enabled
            and isinstance(dkl_tensor, torch.Tensor)
            and dkl_tensor.shape == resp_mask_b.shape
            and global_tokens is not None
            and global_tokens > 0
        ):
            d_kl_step_part = (
                float(dkl_tensor.detach().float()[resp_mask_b].sum().item()) / float(global_tokens) * float(dp_size_val)
                if resp_tokens > 0
                else 0.0
            )
        else:
            d_kl_step_part = float(pg_metrics.get("d_kl_rev_in", pg_metrics.get("d_kl_fwd_in", 0.0)) or 0.0)
        ls_tensor = sc_ex.get("sc_log_support_mass")
        if (
            sc_enabled
            and isinstance(ls_tensor, torch.Tensor)
            and ls_tensor.shape == resp_mask_b.shape
            and global_tokens is not None
            and global_tokens > 0
        ):
            leak_step_part = (
                float((-ls_tensor.detach().float())[resp_mask_b].sum().item()) / float(global_tokens) * float(dp_size_val)
                if resp_tokens > 0
                else 0.0
            )
        else:
            leak_step_part = float(pg_metrics.get("leak_barrier", 0.0) or 0.0)

        d_kl_ps_q = d_kl_step_part
        l_norm_raw = gbi.get("loss_scale_factor", None) if isinstance(gbi, dict) else None
        if l_norm_raw is None:
            l_norm_raw = _cfg_get(actor_cfg, "loss_scale_factor", None)
        extra_payload: dict[str, Any] = {
            "policy_loss_mode": str(loss_mode),
            "resp_tokens": resp_tokens,
            "dp_size": dp_size_val,
            "pg_loss": float(pg_metrics.get("pg_loss", 0.0) or 0.0),
            "d_kl_rev_in": d_kl_step_part if bucket_mode != "sfc_kl" else 0.0,
            "leak_barrier": leak_step_part,
            "pg_clipfrac": float(pg_metrics.get("actor/pg_clipfrac", pg_metrics.get("pg_clipfrac", 0.0)) or 0.0),
            "turn_ratio_mean": pg_metrics.get("turn_ratio_mean"),
            "turn_ratio_max": pg_metrics.get("turn_ratio_max"),
            "effective_sc_active_frac": pg_metrics.get("effective_sc_active_frac"),
            **bucket_extra,
        }
        if l_norm_raw is not None and not isinstance(l_norm_raw, bool):
            extra_payload["l_norm"] = float(l_norm_raw)
        for rc_k in ("rsc_beta", "rsc_lambda_leak", "sfc_beta_0"):
            rc_v = _cfg_get(rc_block, rc_k, _MISSING)
            if rc_v is not _MISSING and rc_v is not None and not isinstance(rc_v, bool):
                extra_payload[rc_k] = float(rc_v)
        if tis_cap_val is not None:
            extra_payload["tis_cap"] = float(tis_cap_val)
        if global_step_val is not None:
            extra_payload["global_step"] = int(global_step_val)
        if local_trigger_step_val is not None:
            extra_payload["local_trigger_step"] = int(local_trigger_step_val)
        _emit_actor_metrics(
            mode=g5_mode,
            model_output=model_output or {},
            d_kl_ps_q=d_kl_ps_q,
            kl_loss_value=kl_loss_val,
            step_wall_sec=float(step_wall_sec),
            fallback=False,
            extra=extra_payload,
            masked_support_scalars=masked_support_scalars,
            sc_enabled=sc_enabled,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("gate5b unified actor telemetry failed (%s: %s)", type(exc).__name__, exc)
