"""Closed-form fp32 support KL, Score Centering primitives, and turn log-ratios.

Self-contained PyTorch primitives (no ``ray`` dependency) used by the
first-class AsyncMCP-RL-v2 policy losses and offline/online verification.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Optional

import torch

TIS_LOG_RATIO_CLAMP: float = 20.0
GSPO_LOG_RATIO_MAX: float = 10.0
CISPO_LOG_RATIO_CLAMP: float = 20.0
Q_MASS_TOL: float = 1e-3
SUPPORT_ALIGN_TOL: float = 1e-6
TURN_RATIO_MODES: tuple[str, ...] = ("inclusive", "loo")


def support_kl_in(
    train_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Exact in-support fp32 reverse/forward KL components over finite support S.

    ``q`` is the rollout support distribution normalized over finite support
    slots in fp32; ``p^S = log_softmax(train_head_log_probs over S)`` is the
    exact renormalized model support distribution (differentiable w.r.t. theta).
    No log-ratio clamp is applied to KL terms.

    Returns ``d_kl_rev_in = D_KL(p^S || q)``, ``d_kl_fwd_in = D_KL(q || p^S)``,
    ``log_support_mass = log p_theta(S)``, ``log_p_s``, ``log_q``, normalized
    ``q``/``p_s``, raw sampler head mass, and detached diagnostics.
    """
    if train_head_log_probs.shape != sampler_head_log_probs.shape:
        raise ValueError(
            "support_kl_in shape mismatch: "
            f"{tuple(train_head_log_probs.shape)} vs {tuple(sampler_head_log_probs.shape)}"
        )
    if train_head_log_probs.ndim < 1 or train_head_log_probs.shape[-1] == 0:
        raise ValueError(
            f"support_kl_in requires non-empty support dimension, got shape {tuple(train_head_log_probs.shape)}"
        )
    train_head = train_head_log_probs.float()
    sampler_head = sampler_head_log_probs.float()
    if bool(torch.isnan(sampler_head).any().item()) or bool(torch.isposinf(sampler_head).any().item()):
        raise ValueError("support_kl_in: sampler head log-probs must be finite or -inf")
    if bool(torch.isnan(train_head).any().item()) or bool(torch.isposinf(train_head).any().item()):
        raise ValueError("support_kl_in: trainer head log-probs must not contain NaN or +inf")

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
        entropy_s = -(
            p_s.detach() * torch.where(in_support, log_p_s.detach(), torch.zeros_like(log_p_s))
        ).sum(dim=-1)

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


def _logprobs_at_ids(
    logits: torch.Tensor,
    ids: torch.Tensor,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Chunked fp32 ``log_softmax(logits, dim=-1).gather(-1, ids)`` with autograd.

    Accepts 2D ``logits (N, V)`` with 2D ``ids (N, K)`` (or 1D ``ids (N,)``),
    and 3D ``logits (B, T, V)`` with 3D ``ids (B, T, K)`` (or 2D ``ids (B, T)``).
    """
    if logits.ndim not in (2, 3):
        raise ValueError(f"_logprobs_at_ids expects 2D or 3D logits, got shape {tuple(logits.shape)}")
    lead_shape = logits.shape[:-1]
    vocab_size = logits.shape[-1]
    squeeze_last = False
    if ids.shape == lead_shape:
        ids_full = ids.unsqueeze(-1)
        squeeze_last = True
    elif ids.ndim == logits.ndim and ids.shape[:-1] == lead_shape:
        ids_full = ids
    else:
        raise ValueError(
            f"_logprobs_at_ids shape mismatch: logits={tuple(logits.shape)} vs ids={tuple(ids.shape)}"
        )

    k = ids_full.shape[-1]
    flat_logits = logits.reshape(-1, vocab_size)
    flat_ids = ids_full.reshape(-1, k).long()
    n = flat_logits.shape[0]
    if n == 0:
        out = logits.new_zeros((*lead_shape, k), dtype=torch.float32)
        return out.squeeze(-1) if squeeze_last else out
    if bool((flat_ids < 0).any().item()) or bool((flat_ids >= vocab_size).any().item()):
        raise ValueError(
            f"_logprobs_at_ids token ids out of range [0, {vocab_size - 1}]"
        )

    chunk_size = max(int(chunk_size), 1)
    chunks: list[torch.Tensor] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        lf = flat_logits[start:end].float()
        log_z = torch.logsumexp(lf, dim=-1, keepdim=True)
        gathered = lf.gather(-1, flat_ids[start:end])
        chunks.append(gathered - log_z)
    out = torch.cat(chunks, dim=0).reshape(*lead_shape, k)
    return out.squeeze(-1) if squeeze_last else out


chunked_logprobs_at_ids = _logprobs_at_ids


def parse_is_threshold(threshold_spec: str | float) -> tuple[float, Optional[float]]:
    """Parse TIS (single float/str) or IcePop (``'lower_upper'``) IS threshold.

    Mirrors ``verl.trainer.ppo.rollout_corr_helper._parse_rollout_is_threshold``
    with strict fail-closed validation on booleans, NaNs, and non-positive bounds.
    """
    if isinstance(threshold_spec, bool):
        raise ValueError("rollout_is_threshold must be a float or string, not bool")
    if isinstance(threshold_spec, (int, float)):
        upper = float(threshold_spec)
        lower = None
    elif isinstance(threshold_spec, str):
        spec = threshold_spec.strip()
        if not spec:
            raise ValueError("rollout_is_threshold must not be an empty string")
        if "_" in spec:
            lower_str, upper_str = spec.split("_", 1)
            try:
                lower = float(lower_str)
                upper = float(upper_str)
            except ValueError as exc:
                raise ValueError(f"Invalid rollout_is_threshold {threshold_spec!r}") from exc
        else:
            try:
                upper = float(spec)
            except ValueError as exc:
                raise ValueError(f"Invalid rollout_is_threshold {threshold_spec!r}") from exc
            lower = None
    else:
        raise ValueError(f"rollout_is_threshold must be float or str, got {type(threshold_spec).__name__}")

    if not math.isfinite(upper) or upper <= 0.0:
        raise ValueError(f"rollout_is_threshold upper bound must be finite and positive, got {upper!r}")
    if lower is not None:
        if not math.isfinite(lower) or lower <= 0.0:
            raise ValueError(f"rollout_is_threshold lower bound must be finite and positive, got {lower!r}")
        if lower > upper:
            raise ValueError(f"rollout_is_threshold lower ({lower}) must be <= upper ({upper})")
    return upper, lower


def score_centering_unit_weight_fn(
    ratio: torch.Tensor,
    advantage: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unit weight rule ``w(r) = 1`` producing pure expectation centering ``c_t^(1)``."""
    return torch.ones_like(ratio)


def score_centering_tis_weight_fn(
    rollout_is_threshold: str | float,
) -> Callable[..., torch.Tensor]:
    """Token-level TIS or IcePop weight rule matching verl score_centering_weight_fn."""
    upper, lower = parse_is_threshold(rollout_is_threshold)
    if lower is None:
        return lambda ratio, advantage=None: ratio.clamp(max=upper)
    return lambda ratio, advantage=None: torch.where(
        (ratio >= lower) & (ratio <= upper), ratio, torch.zeros_like(ratio)
    )


def score_centering_cispo_weight_fn(
    clip_ratio_low: float,
    clip_ratio_high: float,
) -> Callable[..., torch.Tensor]:
    """Token-level CISPO weight rule ``clip(r, 1 - eps_low, 1 + eps_high)``."""
    lo = 1.0 - float(clip_ratio_low)
    hi = 1.0 + float(clip_ratio_high)
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or lo > hi:
        raise ValueError(
            f"Invalid CISPO clip bounds: clip_ratio_low={clip_ratio_low}, clip_ratio_high={clip_ratio_high}"
        )
    return lambda ratio, advantage=None: ratio.clamp(min=lo, max=hi)


def score_centering_ppo_clip_weight_fn(
    clip_ratio_low: float,
    clip_ratio_high: float,
    clip_ratio_c: float = 3.0,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Exact mirror of ``verl.trainer.ppo.score_centering.score_centering_ppo_clip_weight_fn``."""
    clamp_lower, clamp_upper = math.exp(-20.0), math.exp(20.0)
    upper = min(1.0 + float(clip_ratio_high), clamp_upper)
    negative_lower = max(1.0 - float(clip_ratio_low), clamp_lower)
    negative_upper = min(float(clip_ratio_c), clamp_upper)

    def weight_fn(ratio: torch.Tensor, advantage: torch.Tensor) -> torch.Tensor:
        negative = advantage < 0
        kept = torch.where(
            negative,
            (ratio >= negative_lower) & (ratio <= negative_upper),
            (ratio >= clamp_lower) & (ratio <= upper),
        )
        weight = torch.where(kept, ratio, torch.zeros_like(ratio))
        return torch.where(negative & (ratio == clip_ratio_c), weight / 2, weight)

    return weight_fn


def support_score_centering_correction(
    train_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    weight_fn: Optional[Callable[..., torch.Tensor]] = None,
    *,
    advantages: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact support-aligned fp32 Score Centering term over finite support S.

    With ``weight_fn=None`` (defaults to ``score_centering_unit_weight_fn``),
    computes ``c_t^(1) = sum_{a in S} sg[q(a) - p^S(a)] log p^S(a)``, whose
    gradient w.r.t. theta is identically ``E_{a ~ q}[grad log p^S(a)]``.
    Matches ``verl.trainer.ppo.score_centering.score_centering_support_correction``.
    """
    if weight_fn is None:
        weight_fn = score_centering_unit_weight_fn
    sampler_lp = sampler_head_log_probs.float()
    in_support = sampler_lp.isfinite()
    if not bool(in_support.any(dim=-1).all().item()):
        raise ValueError("support_score_centering_correction: empty support row")
    masked_train = train_head_log_probs.float().masked_fill(~in_support, float("-inf"))
    log_support_mass = torch.logsumexp(masked_train, dim=-1)
    train_support_lp = (masked_train - log_support_mass.unsqueeze(-1)).masked_fill(~in_support, 0.0)
    with torch.no_grad():
        q = torch.where(in_support, sampler_lp.exp(), torch.zeros_like(sampler_lp))
        ratio = torch.where(
            in_support,
            (train_support_lp - sampler_lp).clamp(-20.0, 20.0).exp(),
            torch.ones_like(q),
        )
        adv_bcast = None if advantages is None else advantages.unsqueeze(-1)
        weighted = q * weight_fn(ratio, adv_bcast)
        p_s = train_support_lp.exp() * in_support
        residual = weighted - weighted.sum(dim=-1, keepdim=True) * p_s
    correction = (residual * train_support_lp).sum(dim=-1)
    return correction, log_support_mass, q.sum(dim=-1)


def _tail_proxy_score_centering_correction(
    train_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    weight_fn: Callable[..., torch.Tensor],
    *,
    advantages: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact mirror of ``verl.trainer.ppo.score_centering.score_centering_correction``."""
    train_lp = train_head_log_probs.float()
    sampler_lp = sampler_head_log_probs.float()
    with torch.no_grad():
        p = train_lp.exp()
        q = sampler_lp.exp()
        p_mass, q_mass = p.sum(dim=-1), q.sum(dim=-1)
        rho = (1.0 - q_mass).clamp_min(eps) / (1.0 - p_mass).clamp_min(eps)
        alpha = rho * weight_fn(1.0 / rho, advantages)
        head_weights = weight_fn(
            (train_lp - sampler_lp).clamp(-20.0, 20.0).exp(),
            None if advantages is None else advantages.unsqueeze(-1),
        )
        residual = q * head_weights - alpha.unsqueeze(-1) * p
    correction = (residual * train_lp).sum(dim=-1)
    return correction, q_mass, p_mass


def auto_score_centering_correction(
    train_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    support_complete: torch.Tensor,
    weight_fn: Optional[Callable[..., torch.Tensor]] = None,
    *,
    advantages: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align to verified support per token, else use trainer-tail proxy.

    Exact mirror of ``verl.trainer.ppo.score_centering.score_centering_auto_correction``.
    Returns ``(correction, log_support_mass_shift, sampler_head_mass, train_head_mass)``.
    For incomplete-support rows (``support_complete == False``), ``log_support_mass_shift``
    is identically 0 so the sampled token stays scored under full-vocab ``log p_theta``.
    """
    if weight_fn is None:
        weight_fn = score_centering_unit_weight_fn
    complete = support_complete.bool()
    if complete.shape != train_head_log_probs.shape[:-1]:
        raise ValueError(
            f"support_complete shape {tuple(complete.shape)} != head batch shape "
            f"{tuple(train_head_log_probs.shape[:-1])}"
        )
    k = sampler_head_log_probs.shape[-1]
    safe_approx_sampler = torch.where(
        sampler_head_log_probs.isfinite(),
        sampler_head_log_probs.float(),
        torch.full_like(sampler_head_log_probs.float(), -math.log(k)),
    )
    approx_corr, sampler_mass_approx, train_mass = _tail_proxy_score_centering_correction(
        train_head_log_probs, safe_approx_sampler, weight_fn, advantages=advantages, eps=eps
    )
    safe_support_sampler = torch.where(
        complete.unsqueeze(-1),
        sampler_head_log_probs.float(),
        torch.full_like(sampler_head_log_probs.float(), -math.log(k)),
    )
    support_corr, log_support_mass, sampler_mass_sup = support_score_centering_correction(
        train_head_log_probs, safe_support_sampler, weight_fn, advantages=advantages
    )
    return (
        torch.where(complete, support_corr, approx_corr),
        torch.where(complete, log_support_mass, torch.zeros_like(log_support_mass)),
        torch.where(complete, sampler_mass_sup, sampler_mass_approx),
        torch.where(complete, log_support_mass.detach().exp(), train_mass),
    )


def normalize_turn_ids(
    turn_ids: Optional[torch.Tensor],
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Validate and normalize 2D padded ``turn_ids`` aligned with ``response_mask``.

    - ``turn_ids=None`` degrades cleanly to a single turn (all zeros on valid
      tokens), matching sequence-level GSPO / sequence-level CISPO.
    - ``response_mask == 0`` (observation/padding) tokens are mapped to ``-1``
      regardless of input value.
    - Any negative ``turn_ids`` on a valid token (``response_mask == 1``), or
      any non-integer/bool dtype or shape mismatch, fails closed with ValueError.
    """
    mask_b = response_mask.to(torch.bool)
    if mask_b.ndim != 2:
        raise ValueError(f"response_mask must be 2D (B, T), got shape {tuple(mask_b.shape)}")
    if turn_ids is None:
        return torch.where(
            mask_b,
            torch.zeros_like(mask_b, dtype=torch.long),
            torch.full_like(mask_b, -1, dtype=torch.long),
        )
    if not isinstance(turn_ids, torch.Tensor):
        raise ValueError(f"turn_ids must be a torch.Tensor or None, got {type(turn_ids).__name__}")
    if turn_ids.ndim != 2 or turn_ids.shape != mask_b.shape:
        raise ValueError(
            f"turn_ids shape {tuple(turn_ids.shape)} does not match response_mask {tuple(mask_b.shape)}"
        )
    if turn_ids.dtype == torch.bool or turn_ids.is_floating_point() or turn_ids.is_complex():
        raise ValueError(f"turn_ids must have an integer dtype, got {turn_ids.dtype}")
    t_long = turn_ids.to(device=mask_b.device, dtype=torch.long)
    if bool(mask_b.any().item()) and bool((t_long[mask_b] < 0).any().item()):
        min_bad = int(t_long[mask_b].min().item())
        raise ValueError(
            f"turn_ids must be >= 0 on all valid response_mask tokens (found min={min_bad})"
        )
    return torch.where(mask_b, t_long, torch.full_like(t_long, -1))


def compute_turn_log_ratios(
    log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    response_mask: torch.Tensor,
    turn_ids: Optional[torch.Tensor] = None,
    *,
    turn_ratio_mode: str = "inclusive",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute vectorized fp32 turn-level geometric-mean log-ratios on 2D ``(B, T)``.

    Args:
        log_prob: Trainer log-probs ``log p_theta^S(y_{i,t})``, shape ``(B, T)``.
        old_log_prob: Sampler/old log-probs ``log q(y_{i,t})``, shape ``(B, T)``.
        response_mask: Valid assistant token mask (0 for observations/padding), shape ``(B, T)``.
        turn_ids: Optional per-token turn index ``(B, T)``. When ``None``, all
            valid tokens in a sequence belong to a single turn (exact sequence-level).
        turn_ratio_mode:
            - ``"inclusive"``: ``(1/|T_{i,m}|) * sum_{t in T_{i,m}} (log_prob - old_log_prob)``.
            - ``"loo"``: leave-one-out ``(1/(|T_{i,m}|-1)) * sum_{tau != t} (log_prob - old_log_prob)``
              for ``|T_{i,m}| >= 2``, and ``0.0`` (unit ratio) for ``|T_{i,m}| == 1``.

    Returns:
        Tuple ``(turn_log_ratio, turn_token_counts)``, both fp32 of shape ``(B, T)``,
        strictly zero on masked-out positions (``response_mask == 0``).
    """
    if turn_ratio_mode not in TURN_RATIO_MODES:
        raise ValueError(
            f"Unsupported turn_ratio_mode={turn_ratio_mode!r}; expected one of {TURN_RATIO_MODES}"
        )
    mask_b = response_mask.to(torch.bool)
    if mask_b.ndim != 2:
        raise ValueError(f"response_mask must be 2D (B, T), got shape {tuple(mask_b.shape)}")
    if log_prob.shape != mask_b.shape or old_log_prob.shape != mask_b.shape:
        raise ValueError(
            "log_prob, old_log_prob, and response_mask must share 2D shape (B, T); "
            f"got {tuple(log_prob.shape)}, {tuple(old_log_prob.shape)}, {tuple(mask_b.shape)}"
        )

    bsz, seq_len = mask_b.shape
    device = log_prob.device
    if not bool(mask_b.any().item()):
        zeros = torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)
        return zeros, zeros.clone()

    mask_f = mask_b.to(dtype=torch.float32)
    token_lr = torch.where(mask_b, (log_prob - old_log_prob).float(), torch.zeros((bsz, seq_len), device=device, dtype=torch.float32))
    if not bool(torch.isfinite(token_lr[mask_b]).all().item()):
        raise ValueError("compute_turn_log_ratios: non-finite log_prob - old_log_prob on valid tokens")

    if turn_ids is None:
        counts = mask_f.sum(dim=-1, keepdim=True)  # (B, 1)
        sums = token_lr.sum(dim=-1, keepdim=True)  # (B, 1)
        if turn_ratio_mode == "inclusive":
            turn_lr = (sums / counts.clamp(min=1.0)).expand(bsz, seq_len)
        else:
            loo_counts = counts - 1.0
            turn_lr = torch.where(
                mask_b & (loo_counts >= 1.0),
                (sums - token_lr) / loo_counts.clamp(min=1.0),
                torch.zeros_like(token_lr),
            )
        turn_lr = torch.where(mask_b, turn_lr, torch.zeros_like(turn_lr))
        turn_counts = torch.where(mask_b, counts.expand(bsz, seq_len), torch.zeros_like(token_lr))
        return turn_lr, turn_counts

    norm_turns = normalize_turn_ids(turn_ids, mask_b)
    row_ids = torch.arange(bsz, device=device, dtype=torch.long).unsqueeze(1).expand(bsz, seq_len)
    valid_rows = row_ids[mask_b]
    valid_turns = norm_turns[mask_b]
    valid_lr = token_lr[mask_b]

    max_turn = int(valid_turns.max().item())
    if max_turn <= 1024:
        stride = max_turn + 1
        flat_seg = valid_rows * stride + valid_turns
        num_segs = bsz * stride
    else:
        pairs = torch.stack([valid_rows, valid_turns], dim=-1)
        _, flat_seg = torch.unique(pairs, dim=0, return_inverse=True)
        num_segs = int(flat_seg.max().item()) + 1

    seg_sums = torch.zeros(num_segs, device=device, dtype=torch.float32)
    seg_counts = torch.zeros(num_segs, device=device, dtype=torch.float32)
    seg_sums.scatter_add_(0, flat_seg, valid_lr)
    seg_counts.scatter_add_(0, flat_seg, torch.ones_like(valid_lr))

    tok_sums = seg_sums[flat_seg]
    tok_counts = seg_counts[flat_seg]
    if turn_ratio_mode == "inclusive":
        valid_out = tok_sums / tok_counts.clamp(min=1.0)
    else:
        loo_counts = tok_counts - 1.0
        valid_out = torch.where(
            loo_counts >= 1.0,
            (tok_sums - valid_lr) / loo_counts.clamp(min=1.0),
            torch.zeros_like(valid_lr),
        )

    turn_lr = torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)
    turn_counts = torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)
    turn_lr[mask_b] = valid_out
    turn_counts[mask_b] = tok_counts
    return turn_lr, turn_counts
