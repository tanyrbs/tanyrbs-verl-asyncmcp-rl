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
``policy_loss.rollout_correction`` block (modified in verl@9cd40aa by the
minimal patch): ``gate5b_loss_mode``, ``rsc_beta``, ``rsc_lambda_leak``,
``sfc_beta_0``; TIS cap is the native ``rollout_is_threshold``.  Missing,
non-finite, or arm-mismatched fields fail closed.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch

DEFAULT_BETA = 0.01
DEFAULT_LAMBDA_LEAK = 0.5
DEFAULT_TIS_CAP = 2.0
LOCKED_L_NORM: float = 512.0
DEFAULT_SFC_BETA_0 = 0.08
SUPPORTED_LOSS_MODES = ("rsc_tis", "sfc_kl", "ppo_clip")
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


def closed_form_support_rev_kl(
    train_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    *,
    beta: float = DEFAULT_BETA,
    lambda_leak: float = DEFAULT_LAMBDA_LEAK,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Closed-form support-guarded reverse KL per token using exact support_kl_in."""
    beta_val = _validate_nonneg("beta", beta)
    lambda_val = _validate_nonneg("lambda_leak", lambda_leak)
    kl_in = support_kl_in(train_head_log_probs, sampler_head_log_probs)
    log_support_mass = kl_in["log_support_mass"]
    kl_tok = beta_val * (kl_in["d_kl_rev_in"] + lambda_val * (-log_support_mass))
    with torch.no_grad():
        d_kl_ps_q = kl_in["d_kl_rev_in"].detach()
        leak_barrier = -log_support_mass.detach()
        train_mass = kl_in["train_mass"]
        sampler_mass = kl_in["raw_q_mass"]
        entropy_s = kl_in["entropy_s"]
        if mask is not None:
            m = mask.bool()
            if m.numel() == kl_tok.numel() and m.shape != kl_tok.shape:
                m = m.reshape(kl_tok.shape)
            stats = {
                "d_kl_ps_q": float(d_kl_ps_q[m].mean().item()) if m.any() else 0.0,
                "d_kl_rev_in": float(d_kl_ps_q[m].mean().item()) if m.any() else 0.0,
                "leak_barrier": float(leak_barrier[m].mean().item()) if m.any() else 0.0,
                "sc_train_head_mass": float(train_mass[m].mean().item()) if m.any() else 1.0,
                "sc_sampler_head_mass": float(sampler_mass[m].mean().item()) if m.any() else 1.0,
                "entropy_s": float(entropy_s[m].mean().item()) if m.any() else 0.0,
            }
        else:
            stats = {
                "d_kl_ps_q": float(d_kl_ps_q.mean().item()),
                "d_kl_rev_in": float(d_kl_ps_q.mean().item()),
                "leak_barrier": float(leak_barrier.mean().item()),
                "sc_train_head_mass": float(train_mass.mean().item()),
                "sc_sampler_head_mass": float(sampler_mass.mean().item()),
                "entropy_s": float(entropy_s.mean().item()),
            }
    return kl_tok, stats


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
    train_head_lp: torch.Tensor | None = None,
    train_y_lp: torch.Tensor | None = None,
    return_components: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Reference implementation for ``rsc_tis`` / ``sfc_kl`` with runtime semantics.

    ``l_norm`` follows verl ``loss_scale_factor`` (locked 512.0) and
    ``seq-mean-token-sum-norm`` aggregation (sum over valid tokens divided by
    the number of valid sequences and ``l_norm``).  ``ppo_clip`` is rejected:
    Arm 1 uses verl's native bypass ppo_clip loss.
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
    elif mask_bool.ndim == 2:
        seq_valid = mask_bool.any(dim=-1)
    else:
        raise ValueError(f"response_mask must be 1D or 2D, got shape {tuple(mask_bool.shape)}")
    valid = mask_bool.flatten()
    n_valid = int(valid.sum().item())
    n_valid_sequences = int(seq_valid.sum().item())
    if n_valid == 0:
        zero = logits.sum() * 0.0 if logits is not None else torch.zeros((), dtype=torch.float32)
        return zero, {  # type: ignore[return-value]
            "n_valid": 0.0,
            "n_valid_sequences": 0.0,
            "mode": mode,
            "k3_kl": 0.0,
            "k3_kl_p95": 0.0,
            "k3_kl_max": 0.0,
            "ratio_max": 0.0,
            "ratio_p95": 0.0,
            "tis_ess": 1.0,
            "d_kl_ps_q": 0.0,
            "d_kl_rev_in": 0.0,
            "d_kl_fwd_in": 0.0,
            "d_kl_fwd_total": 0.0,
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
    log_p_s = kl_in["log_p_s"]
    log_p_s_y = v_train_y_lp - log_support_mass  # support-projected log p^S(y)
    d_kl_rev_in = kl_in["d_kl_rev_in"]
    d_kl_fwd_in = kl_in["d_kl_fwd_in"]
    d_kl_fwd_total = d_kl_fwd_in + (-log_support_mass)

    # Detached diagnostics (exact telemetry contract keys)
    with torch.no_grad():
        p_s_det = kl_in["p_s"].detach()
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

    denom = float(n_valid_sequences) * float(l_norm_val)
    if denom <= 0.0:
        raise ValueError("gate5b fail-closed: seq-mean-token-sum-norm denominator must be positive")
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
    """Arm 1 must use verl native bypass_mode + loss_type='ppo_clip' (no custom loss)."""
    _, policy_loss_cfg = _actor_view(config)
    if policy_loss_cfg is None:
        raise RuntimeError("gate5b fail-closed: Arm 1 requires policy_loss config")
    rollout_corr = _cfg_get(policy_loss_cfg, "rollout_correction", None)
    if rollout_corr is None:
        raise RuntimeError("gate5b fail-closed: Arm 1 requires rollout_correction config")
    loss_type = str(_cfg_get(rollout_corr, "loss_type", "") or "").strip().lower()
    if loss_type != "ppo_clip":
        raise RuntimeError(
            "gate5b fail-closed: Arm 1 ppo_clip selector requires verl native "
            f"bypass_mode rollout_correction.loss_type='ppo_clip', got {loss_type!r}"
        )
    loss_mode = str(_cfg_get(policy_loss_cfg, "loss_mode", "") or "").strip().lower()
    if loss_mode != "bypass_mode":
        raise RuntimeError(
            "gate5b fail-closed: Arm 1 requires policy_loss.loss_mode='bypass_mode', "
            f"got {loss_mode!r}"
        )


def _assert_arm_matches_rollout_correction(config: Any, mode: str) -> None:
    """Fail closed unless typed rollout_correction matches the selected arm exactly."""
    _, policy_loss_cfg = _actor_view(config)
    if policy_loss_cfg is None:
        raise RuntimeError("gate5b fail-closed: policy_loss config missing")
    pl_loss_mode = str(_cfg_get(policy_loss_cfg, "loss_mode", "") or "").strip().lower()
    if pl_loss_mode != "bypass_mode":
        raise RuntimeError(
            "gate5b fail-closed: all arms require verl native policy_loss.loss_mode='bypass_mode', "
            f"got {pl_loss_mode!r}"
        )
    loss_type = str(_rc_get_required(config, "loss_type")).strip().lower()
    bypass_mode = _rc_get_present(config, "bypass_mode")
    if not bool(bypass_mode):
        raise RuntimeError(
            "gate5b fail-closed: rollout_correction.bypass_mode must be True for Arm 1/2a/2b; "
            f"got {bypass_mode!r}"
        )
    rollout_is = _rc_get_present(config, "rollout_is")
    rollout_is_threshold = _rc_get_present(config, "rollout_is_threshold")
    batch_normalize = bool(_rc_get_present(config, "rollout_is_batch_normalize"))
    rollout_rs = _rc_get_present(config, "rollout_rs")
    score_centering = bool(_rc_get_present(config, "score_centering"))
    if not score_centering:
        raise RuntimeError(
            "gate5b fail-closed: score_centering=true is required for Arm 1/2a/2b "
            f"(mode={mode!r})"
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
                "gate5b fail-closed: Arm 1 ppo_clip selector requires verl native "
                f"bypass_mode rollout_correction.loss_type='ppo_clip', got {loss_type!r}"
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
) -> None:
    try:
        from .evidence_collector import append_actor_metrics_evidence

        sc_aligned = _tensor_scalar_mean(model_output.get("sc_support_aligned"), 1.0)
        sc_unknown = _tensor_scalar_mean(model_output.get("sc_support_unknown"), 0.0)
        q_mass = _tensor_scalar_mean(
            model_output.get("sc_sampler_head_mass", model_output.get("sc_sampler_tail_mass")), 1.0
        )
        if model_output.get("sc_sampler_head_mass") is None and model_output.get("sc_sampler_tail_mass") is not None:
            q_mass = 1.0 - _tensor_scalar_mean(model_output.get("sc_sampler_tail_mass"), 0.0)
        sc_train_head_mass = _tensor_scalar_mean(model_output.get("sc_train_head_mass"), None)
        record: dict[str, Any] = {
            "sc_support_aligned": float(sc_aligned),
            "sc_support_unknown": float(sc_unknown),
            "q_mass_mean": float(q_mass),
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


def _make_loss_mode_metric(MetricCls: Any, AggregationTypeCls: Any, mode: str, aggregation: Any) -> Any:
    """Metric object whose aggregate() preserves the explicit string arm tag."""

    class _LossModeMetric(MetricCls):
        def __init__(self, label: str, agg: Any) -> None:
            super().__init__(aggregation=agg)
            self._label = label
            self.values = [1.0]

        def init_list(self) -> "_LossModeMetric":
            return _LossModeMetric(self._label, self.aggregation)

        def append(self, value: Any) -> None:
            if isinstance(value, _LossModeMetric):
                self._label = value._label

        def extend(self, values: Any) -> None:
            return

        def aggregate(self) -> Any:
            return self._label

        def __str__(self) -> str:
            return self._label

        def __repr__(self) -> str:
            return self._label

        def __eq__(self, other: Any) -> bool:
            if isinstance(other, str):
                return self._label == other
            return super().__eq__(other)

    return _LossModeMetric(mode, aggregation)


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
    """Support/KL hook called by patched ``score_centering_ppo_loss``.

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

    if mode == "ppo_clip":
        zero_kl = float(0.0)
        try:
            from verl.utils.logger.metric import Metric

            if metric_aggregation is not None:
                metrics["actor/gate5b_kl_loss"] = Metric(value=0.0, aggregation=metric_aggregation)
                metrics["actor/gate5b_loss_mode"] = _make_loss_mode_metric(
                    Metric, type(metric_aggregation), mode, metric_aggregation
                )
            else:
                metrics["actor/gate5b_kl_loss"] = 0.0
                metrics["actor/gate5b_loss_mode"] = mode
        except Exception:  # noqa: BLE001
            metrics["actor/gate5b_kl_loss"] = 0.0
            metrics["actor/gate5b_loss_mode"] = mode
        metrics["actor/gate5b_kl_loss_zero"] = 1.0
        _emit_actor_metrics(
            mode=mode,
            model_output=m_out,
            d_kl_ps_q=0.0,
            kl_loss_value=zero_kl,
            step_wall_sec=time.perf_counter() - t0,
            fallback=False,
            extra={
                "reverse_kl_zero": True,
                "l_norm": l_norm_val,
                "native_ppo_clip_loss": True,
                "loss_type": "ppo_clip",
            },
        )
        return pg_loss, metrics

    if mode == "rsc_tis":
        if "sc_d_kl_rev_in" not in m_out:
            raise ValueError("gate5b fail-closed: rsc_tis requires exact sc_d_kl_rev_in in model_output")
        if "sc_log_support_mass" not in m_out:
            raise ValueError("gate5b fail-closed: rsc_tis requires sc_log_support_mass in model_output")
    else:  # sfc_kl
        if "sc_d_kl_fwd_in" not in m_out:
            raise ValueError(
                "gate5b fail-closed: sfc_kl requires exact sc_d_kl_fwd_in in model_output; "
                "refusing silent fallback to -log_support"
            )
        if "sc_log_support_mass" not in m_out:
            raise ValueError("gate5b fail-closed: sfc_kl requires sc_log_support_mass in model_output")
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
    for key, arr in (
        ("sc_support_aligned", aligned),
        ("sc_support_unknown", unknown),
        ("sc_sampler_head_mass", sampler_mass),
    ):
        if arr.shape != response_mask.shape:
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

    global_batch_info = _cfg_get(config, "global_batch_info", None)
    if not isinstance(global_batch_info, dict):
        raise ValueError(
            "gate5b fail-closed: config.global_batch_info missing; ppo_loss must populate "
            "global_batch_info before the KL hook"
        )
    gbi_lsf = global_batch_info.get("loss_scale_factor", None)
    if gbi_lsf is None:
        raise ValueError(
            "gate5b fail-closed: global_batch_info.loss_scale_factor missing; "
            "KL/PG denominator mismatch"
        )
    try:
        gbi_lsf_val = float(gbi_lsf)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"gate5b fail-closed: invalid global_batch_info.loss_scale_factor={gbi_lsf!r}") from exc
    if abs(gbi_lsf_val - l_norm_val) > 1e-9:
        raise ValueError(
            "gate5b fail-closed: global_batch_info.loss_scale_factor="
            f"{gbi_lsf_val} != actor loss_scale_factor={l_norm_val}"
        )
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
        metrics["actor/gate5b_l_norm"] = Metric(value=l_norm_val, aggregation=metric_aggregation)
        metrics["actor/gate5b_loss_mode"] = _make_loss_mode_metric(
            Metric, AggregationType, mode, metric_aggregation
        )
        metrics["actor/gate5b_loss_mode_rsc_tis"] = Metric(value=1.0, aggregation=metric_aggregation)
        _emit_actor_metrics(
            mode=mode,
            model_output=m_out,
            d_kl_ps_q=d_kl_value,
            kl_loss_value=kl_loss_value,
            step_wall_sec=time.perf_counter() - t0,
            fallback=False,
            extra={
                "d_kl_rev_in": d_kl_value,
                "leak_barrier": leak_value,
                "rsc_beta": float(beta_val),
                "rsc_lambda_leak": float(lambda_leak_val),
                "tis_cap": float(tis_cap_val),
                "l_norm": l_norm_val,
            },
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
    metrics["actor/gate5b_sfc_beta_0"] = Metric(value=beta_0, aggregation=metric_aggregation)
    metrics["actor/gate5b_sfc_beta_t"] = Metric(value=beta_t, aggregation=metric_aggregation)
    metrics["actor/gate5b_l_norm"] = Metric(value=l_norm_val, aggregation=metric_aggregation)
    metrics["actor/gate5b_loss_mode"] = _make_loss_mode_metric(
        Metric, AggregationType, mode, metric_aggregation
    )
    metrics["actor/gate5b_loss_mode_sfc_kl"] = Metric(value=1.0, aggregation=metric_aggregation)
    _emit_actor_metrics(
        mode=mode,
        model_output=m_out,
        d_kl_ps_q=d_fwd_value,
        kl_loss_value=kl_loss_value,
        step_wall_sec=time.perf_counter() - t0,
        fallback=False,
        extra={
            "d_kl_fwd_in": d_fwd_value,
            "d_kl_fwd_total": d_fwd_total_value,
            "leak_barrier": leak_value,
            "sfc_beta_0": beta_0,
            "sfc_beta_t": beta_t,
            "l_norm": l_norm_val,
        },
    )
    return loss, metrics


def score_centering_ppo_loss(
    config: Any,
    model_output: dict[str, Any] | None = None,
    data: Any = None,
    dp_group: Any = None,
    student_logits: torch.Tensor | None = None,
    student_topk_log_probs: torch.Tensor | None = None,
    data_format: str = "thd",
    **kwargs: Any,
) -> Any:
    """verl-compatible entry shim; real runtime delegates to verl internals."""
    try:
        from verl.trainer.ppo.score_centering import (
            ppo_loss,
            score_centering_logits_processor,
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "score_centering_ppo_loss requires the patched verl@9cd40aa runtime (verl not importable here)"
        ) from exc
    if student_logits is not None or student_topk_log_probs is not None:
        return score_centering_logits_processor(
            student_logits,
            data,
            config,
            data_format,
            student_topk_log_probs=student_topk_log_probs,
            **kwargs,
        )
    loss, metrics = ppo_loss(config, model_output, data, dp_group)
    if model_output is not None and not isinstance(model_output, dict):
        model_output = dict(model_output)
    if model_output:
        loss, metrics = mount_support_guarded_kl(config, model_output, data, loss, metrics)
    return loss, metrics
