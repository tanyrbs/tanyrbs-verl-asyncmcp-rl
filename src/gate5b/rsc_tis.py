"""RSC+TIS loss components and closed-form support-guarded reverse KL.

Ruling 4 (locked):
- ``rsc_tis`` keeps top-k support S (top_k=63, 64 slots with rank-64 -inf),
  Weight-then-Center + Token-TIS(cap=2.0) + unclipped closed-form
  out-of-support reverse KL:
      D_KL(p^S || q) + 0.5 * (-log p_theta(S))
  computed with fp32 logsumexp, beta=0.01, lambda_leak=0.5.
- ``dapo_tis`` uses full-vocab ``train_y_lp`` single-ratio Clip-Higher
  [0.2, 0.28] + Token-TIS(cap=2.0) (matching rsc_tis_loss_r2.py).
"""

from __future__ import annotations

import math
import os
import time
from typing import Any

import torch

DEFAULT_BETA = 0.01
DEFAULT_LAMBDA_LEAK = 0.5
DEFAULT_TIS_CAP = 2.0
DEFAULT_CLIP_LOW = 0.20
DEFAULT_CLIP_HIGH = 0.28
LOCKED_L_NORM: float = 512.0
DEFAULT_SFC_BETA_0 = 0.08
DEFAULT_EFFECTIVE_LAG = 1.0
SUPPORTED_LOSS_MODES = ("rsc_tis", "sfc_kl", "dapo_tis")


def _validate_l_norm(l_norm: float) -> float:
    """Fail-closed validation for the locked sequence loss normalizer (l_norm=512)."""
    if isinstance(l_norm, bool) or not isinstance(l_norm, (int, float)):
        raise ValueError(f"l_norm must be a positive finite number, got {l_norm!r}")
    value = float(l_norm)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"l_norm must be a positive finite number, got {l_norm!r}")
    return value


def support_kl_in(
    train_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    *,
    clamp_rev_log_ratio: float | None = 20.0,
) -> dict[str, torch.Tensor]:
    """Exact in-support fp32 reverse/forward KL components over sampler support S.

    ``q`` is the rollout support distribution normalized over finite support
    slots in fp32; ``p^S = log_softmax(train_head_log_probs over S)`` is the
    exact renormalized model support distribution (differentiable w.r.t. theta).

    Returns ``d_kl_rev_in = D_KL(p^S || q)``, ``d_kl_fwd_in = D_KL(q || p^S)``,
    ``log_support_mass = log p_theta(S)``, ``log_p_s`` and detached-safe ``q``/``p_s``.
    """
    train_head = train_head_log_probs.float()
    sampler_head = sampler_head_log_probs.float()
    in_support = sampler_head.isfinite()
    masked_train = train_head.masked_fill(~in_support, float("-inf"))
    log_support_mass = torch.logsumexp(masked_train, dim=-1)
    log_p_s = torch.log_softmax(masked_train, dim=-1).masked_fill(~in_support, 0.0)
    sampler_unnorm = sampler_head.masked_fill(~in_support, float("-inf"))
    log_q = torch.log_softmax(sampler_unnorm, dim=-1).masked_fill(~in_support, 0.0)
    q = torch.where(in_support, log_q.exp(), torch.zeros_like(log_p_s))
    p_s = torch.where(in_support, log_p_s.exp(), torch.zeros_like(log_p_s))
    log_ratio = torch.where(in_support, log_p_s - log_q, torch.zeros_like(log_p_s))
    if clamp_rev_log_ratio is not None:
        rev_log_ratio = log_ratio.clamp(-float(clamp_rev_log_ratio), float(clamp_rev_log_ratio))
    else:
        rev_log_ratio = log_ratio
    d_kl_rev_in = (p_s * rev_log_ratio).sum(dim=-1)
    d_kl_fwd_in = (q * (log_q - log_p_s)).sum(dim=-1)
    return {
        "in_support": in_support,
        "log_support_mass": log_support_mass,
        "log_p_s": log_p_s,
        "log_q": log_q,
        "q": q,
        "p_s": p_s,
        "d_kl_rev_in": d_kl_rev_in,
        "d_kl_fwd_in": d_kl_fwd_in,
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


def closed_form_support_rev_kl(
    train_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    *,
    beta: float = DEFAULT_BETA,
    lambda_leak: float = DEFAULT_LAMBDA_LEAK,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Closed-form support-guarded reverse KL per token.

    ``train_head_log_probs`` are trainer full-vocab log-probs at the sampler
    head slots; ``sampler_head_log_probs`` are sampler log-probs (``-inf``
    outside support S). Returns per-row ``beta * (D_KL(p^S || q) + lambda_leak *
    (-log p_theta(S)))`` (fp32 logsumexp) and detached diagnostics.
    """
    train_head = train_head_log_probs.float()
    sampler_head = sampler_head_log_probs.float()
    in_support = sampler_head.isfinite()
    masked_train = train_head.masked_fill(~in_support, float("-inf"))
    log_support_mass = torch.logsumexp(masked_train, dim=-1)  # fp32 logsumexp
    log_p_s = (masked_train - log_support_mass.unsqueeze(-1)).masked_fill(~in_support, 0.0)
    p_s = torch.where(in_support, log_p_s.exp(), torch.zeros_like(log_p_s))
    log_ratio = torch.where(
        in_support,
        (log_p_s - sampler_head.masked_fill(~in_support, 0.0)).clamp(-20.0, 20.0),
        torch.zeros_like(log_p_s),
    )
    with torch.no_grad():
        p_s_det = torch.where(in_support, log_p_s.exp(), torch.zeros_like(log_p_s))
        log_ratio_det = torch.where(
            in_support,
            (log_p_s - sampler_head.masked_fill(~in_support, 0.0)).clamp(-20.0, 20.0),
            torch.zeros_like(log_p_s),
        )
        d_kl_ps_q = (p_s_det * log_ratio_det).sum(dim=-1)
        leak_barrier = -log_support_mass
        train_mass = log_support_mass.exp().clamp(0.0, 1.0)
        sampler_mass = torch.where(in_support, sampler_head.exp(), torch.zeros_like(sampler_head)).sum(dim=-1)
        entropy_s = -(p_s_det * torch.where(in_support, log_p_s.detach(), torch.zeros_like(log_p_s))).sum(dim=-1)
    kl_tok = beta * ((p_s * log_ratio).sum(dim=-1) + lambda_leak * (-log_support_mass))
    if mask is not None:
        m = mask.bool()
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
    clip_low: float = DEFAULT_CLIP_LOW,
    clip_high: float = DEFAULT_CLIP_HIGH,
    train_head_lp: torch.Tensor | None = None,
    train_y_lp: torch.Tensor | None = None,
    return_components: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact per-sequence loss for rsc_tis / sfc_kl / dapo_tis modes.

    ``logits`` is (T, V); alternatively pass precomputed ``train_head_lp``
    (T, K) and ``train_y_lp`` (T,). ``l_norm`` defaults to the locked contract
    constant ``512.0`` and is validated fail-closed (must be positive finite).
    """
    if mode not in ("rsc_tis", "sfc_kl", "dapo_tis"):
        raise ValueError(f"Unknown loss mode: {mode}")
    l_norm_val = _validate_l_norm(l_norm)
    if logits is not None and logits.ndim == 3 and logits.shape[0] == 1:
        logits = logits[0]
    valid = response_mask.bool().flatten()
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        zero = logits.sum() * 0.0 if logits is not None else torch.zeros((), dtype=torch.float32)
        return zero, {  # type: ignore[return-value]
            "n_valid": 0.0,
            "mode": mode,
            "k3_kl": 0.0,
            "k3_kl_p95": 0.0,
            "k3_kl_max": 0.0,
            "ratio_max": 0.0,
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

    kl_in = support_kl_in(v_train_head_lp, v_head_lp, clamp_rev_log_ratio=20.0)
    in_support = kl_in["in_support"]
    log_support_mass = kl_in["log_support_mass"]  # fp32 logsumexp
    log_p_s = kl_in["log_p_s"]
    log_p_s_y = v_train_y_lp - log_support_mass  # support-projected log p^S(y)
    d_kl_rev_in = kl_in["d_kl_rev_in"]
    d_kl_fwd_in = kl_in["d_kl_fwd_in"]
    d_kl_fwd_total = d_kl_fwd_in + (-log_support_mass)

    # Detached diagnostics (exact telemetry contract keys)
    with torch.no_grad():
        p_s_det = kl_in["p_s"].detach()
        q_det = kl_in["q"].detach()
        sampler_safe = v_head_lp.masked_fill(~in_support, 0.0)
        neg_lr_s = (v_q_y - log_p_s_y.detach()).clamp(-20.0, 20.0)
        k3_kl = torch.exp(neg_lr_s) - 1.0 - neg_lr_s
        neg_lr_full = (v_q_y - v_train_y_lp.detach()).clamp(-20.0, 20.0)
        k3_kl_full = torch.exp(neg_lr_full) - 1.0 - neg_lr_full
        p_theta_s = log_support_mass.exp().clamp(0.0, 1.0)
        entropy_s = -(p_s_det * torch.where(in_support, log_p_s.detach(), torch.zeros_like(log_p_s))).sum(dim=-1)
        raw_ratio_s = (log_p_s_y.detach() - v_q_y).clamp(-20.0, 20.0).exp()
        raw_ratio_full = (v_train_y_lp.detach() - v_q_y).clamp(-20.0, 20.0).exp()

    dapo_extra: dict[str, float] = {}
    if mode == "rsc_tis":
        sc_corr, _lsm, _q_mass = _support_correction(
            v_train_head_lp, v_head_lp, lambda ratio: ratio.clamp(max=tis_cap)
        )
        # Weight-then-Center: weight (detached u_y) applied before the centering term.
        u_y = (log_p_s_y.detach() - v_q_y).clamp(-20.0, 20.0).exp().clamp(max=tis_cap)
        pg_tok = -v_adv * u_y * log_p_s_y + v_adv * sc_corr
        kl_tok = beta * (d_kl_rev_in + lambda_leak * (-log_support_mass))
        total_tok = pg_tok + kl_tok
        tis_clipped = (raw_ratio_s > tis_cap).float()
    elif mode == "sfc_kl":
        sc_corr, _lsm, _q_mass = _support_correction(
            v_train_head_lp, v_head_lp, lambda ratio: torch.ones_like(ratio)
        )
        pg_tok = -v_adv * log_p_s_y + v_adv * sc_corr
        # Arm 2a exact support-guarded forward KL: D_KL(q || p^S) - log p_theta(S).
        kl_tok = beta * d_kl_fwd_total
        total_tok = pg_tok + kl_tok
        tis_clipped = (raw_ratio_s > tis_cap).float()
    else:  # dapo_tis (Ruling 4: full-vocab train_y_lp single-ratio Clip-Higher + Token-TIS)
        ratio = (v_train_y_lp - v_q_y).clamp(-20.0, 20.0).exp()
        clipped_ratio = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
        surr1 = ratio * v_adv
        surr2 = clipped_ratio * v_adv
        r_det = ratio.detach()
        tis_factor = torch.where(r_det > tis_cap, tis_cap / r_det.clamp_min(1e-8), torch.ones_like(r_det))
        pg_tok = -(tis_factor * torch.minimum(surr1, surr2))
        kl_tok = torch.zeros_like(pg_tok)
        total_tok = pg_tok
        tis_clipped = (raw_ratio_full > tis_cap).float()
        with torch.no_grad():
            dapo_extra = {
                "dapo_clip_frac": float((surr2 < surr1).float().mean().item()),
                "dapo_clip_high_frac": float((raw_ratio_full > (1.0 + clip_high)).float().mean().item()),
                "dapo_clip_low_frac": float((raw_ratio_full < (1.0 - clip_low)).float().mean().item()),
                "ratio_p95": float(torch.quantile(raw_ratio_full.float(), 0.95).item()),
                "ratio_mean": float(raw_ratio_full.float().mean().item()),
            }

    loss = total_tok.sum() / float(l_norm_val)
    ratio_for_telemetry = raw_ratio_full if mode == "dapo_tis" else raw_ratio_s
    k3_p95 = float(torch.quantile(k3_kl.float(), 0.95).item()) if n_valid > 0 else 0.0
    stats: dict[str, float] = {
        "mode": mode,  # type: ignore[dict-item]
        "n_valid": float(n_valid),
        "loss": float(loss.detach().item()),
        "pg_loss": float((pg_tok.sum() / float(l_norm_val)).detach().item()),
        "kl_loss": float((kl_tok.sum() / float(l_norm_val)).detach().item()),
        "k3_kl": float(k3_kl.mean().item()),
        "k3_kl_p95": k3_p95,
        "k3_kl_max": float(k3_kl.max().item()),
        "ratio_max": float(ratio_for_telemetry.max().item()),
        "k3_kl_full": float(k3_kl_full.mean().item()),
        "d_kl_rev_in": float(d_kl_rev_in.mean().item()),
        "d_kl_ps_q": float(d_kl_rev_in.mean().item()),
        "d_kl_fwd_in": float(d_kl_fwd_in.mean().item()),
        "d_kl_fwd_total": float(d_kl_fwd_total.mean().item()),
        "sc_support_aligned": float(v_complete.float().mean().item()),
        "sc_support_unknown": float((~v_complete).float().mean().item()),
        "sc_train_head_mass": float(p_theta_s.mean().item()),
        "tis_clip_rate": float(tis_clipped.mean().item()),
        "tis_clip_frac": float(tis_clipped.mean().item()),
        "entropy_s": float(entropy_s.mean().item()),
        "q_mass_mean": float(q_det.sum(dim=-1).mean().item()),
        "beta": float(beta),
        "lambda_leak": float(lambda_leak),
        "tis_cap": float(tis_cap),
        "l_norm": float(l_norm_val),
    }
    stats.update(dapo_extra)
    if return_components:
        return (pg_tok.sum() / float(l_norm_val), kl_tok.sum() / float(l_norm_val)), stats
    return loss, stats


def _cfg_get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    try:
        val = obj.get(name, default)
        if val is not None:
            return val
    except Exception:  # noqa: BLE001
        pass
    return getattr(obj, name, default)


def resolve_sfc_beta_0(config: Any = None, beta_0: float | None = None) -> float:
    """Resolve Arm 2a beta_0: explicit arg -> config.gate5b.sfc_beta_0 -> env -> 0.08."""
    val: Any = beta_0
    if val is None and config is not None:
        gate5b = _cfg_get(config, "gate5b", None)
        if gate5b is not None:
            val = _cfg_get(gate5b, "sfc_beta_0", None)
    if val is None or str(val).strip() == "":
        env_val = os.environ.get("GATE5B_SFC_BETA_0")
        if env_val not in (None, ""):
            val = env_val
    if val is None or str(val).strip() == "":
        val = DEFAULT_SFC_BETA_0
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"sfc_beta_0 must be a finite non-negative number, got {val!r}") from exc
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"sfc_beta_0 must be a finite non-negative number, got {val!r}")
    return out


def resolve_effective_lag(config: Any = None, effective_lag: float | int | None = None) -> float:
    """Resolve effective lag e_t: explicit arg -> config.gate5b.effective_lag -> env -> 1.0."""
    val: Any = effective_lag
    if val is None and config is not None:
        gate5b = _cfg_get(config, "gate5b", None)
        if gate5b is not None:
            val = _cfg_get(gate5b, "effective_lag", None)
    if val is None or str(val).strip() == "":
        env_val = os.environ.get("GATE5B_EFFECTIVE_LAG")
        if env_val not in (None, ""):
            val = env_val
    if val is None or str(val).strip() == "":
        val = DEFAULT_EFFECTIVE_LAG
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"effective_lag must be a finite non-negative number, got {val!r}") from exc
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"effective_lag must be a finite non-negative number, got {val!r}")
    return out


def sfc_effective_beta(
    effective_lag: float | int | None = None,
    beta_0: float | None = None,
    *,
    config: Any = None,
) -> float:
    """Exact Arm 2a schedule: beta_t = 1[e_t >= 1] * beta_0 / sqrt(e_t)."""
    b0 = resolve_sfc_beta_0(config, beta_0)
    lag = resolve_effective_lag(config, effective_lag)
    if lag < 1.0:
        return 0.0
    return b0 / math.sqrt(lag)


def resolve_loss_mode(config: Any, loss_mode: str | None = None) -> str:
    """Resolve multi-arm loss mode: arg -> config.gate5b.loss_mode -> env -> rsc_tis."""
    mode: Any = loss_mode
    if mode is None or str(mode).strip() == "":
        gate5b = _cfg_get(config, "gate5b", None)
        mode = _cfg_get(gate5b, "loss_mode", None) if gate5b is not None else None
    if mode is None or str(mode).strip() == "":
        mode = os.environ.get("GATE5B_LOSS_MODE", "rsc_tis")
    resolved = str(mode).strip().lower()
    if resolved not in SUPPORTED_LOSS_MODES:
        raise ValueError(f"Unsupported gate5b loss_mode={resolved!r}; expected one of {SUPPORTED_LOSS_MODES}")
    return resolved


def _assert_dapo_no_forced_reverse_kl(config: Any) -> None:
    """Fail closed if external KL switches would force reverse KL in dapo_tis arm."""
    actor = _cfg_get(_cfg_get(config, "actor_rollout_ref", None), "actor", None)
    algorithm = _cfg_get(config, "algorithm", None)
    gate5b = _cfg_get(config, "gate5b", None)
    checks = (
        ("actor_rollout_ref.actor.use_kl_loss", _cfg_get(actor, "use_kl_loss", False)),
        ("algorithm.use_kl_in_reward", _cfg_get(algorithm, "use_kl_in_reward", False)),
        ("gate5b.actor_use_kl_loss", _cfg_get(gate5b, "actor_use_kl_loss", False)),
    )
    forced = [name for name, val in checks if bool(val)]
    if forced:
        raise RuntimeError(
            "dapo_tis arm refuses forced reverse-KL switches: " + ", ".join(f"{n}=True" for n in forced)
        )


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
    env_v = os.environ.get("GATE5B_PEAK_VRAM_GIB")
    if env_v not in (None, ""):
        try:
            return float(env_v)
        except ValueError:
            pass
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
    beta: float = DEFAULT_BETA,
    lambda_leak: float = DEFAULT_LAMBDA_LEAK,
    loss_mode: str | None = None,
    l_norm: float = LOCKED_L_NORM,
    effective_lag: float | int | None = None,
    sfc_beta_0: float | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Multi-arm support/KL hook called by patched ``score_centering_ppo_loss``.

    Supports all 3 locked arms:
    - ``rsc_tis`` (Arm 2b, default): closed-form reverse KL
      ``beta * (D_KL(p^S||q) + lambda_leak * (-log p_theta(S)))`` using exact
      ``sc_d_kl_rev_in`` (required fail-closed);
    - ``sfc_kl`` (Arm 2a): exact support-guarded forward KL
      ``beta_t * (D_KL(q||p^S) + (-log p_theta(S)))`` using exact
      ``sc_d_kl_fwd_in`` (required fail-closed; NO silent fallback), with
      effective-lag schedule ``beta_t = 1[e_t >= 1] * beta_0 / sqrt(e_t)``;
    - ``dapo_tis`` (Arm 1): zero extra KL (``kl_loss = 0.0``), with assertion
      that no forced reverse-KL switches are enabled.

    ``l_norm`` defaults to the locked contract value 512.0 and is validated
    fail-closed.
    """
    t0 = time.perf_counter()
    l_norm_val = _validate_l_norm(l_norm)
    mode = resolve_loss_mode(config, loss_mode)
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
                or _cfg_get(config, "loss_scale_factor", None) is not None
            ):
                return AggregationType.SUM
            return AggregationType.MEAN
        except Exception:  # noqa: BLE001
            return None

    metric_aggregation = _metric_agg()

    if mode == "dapo_tis":
        _assert_dapo_no_forced_reverse_kl(config)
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
        metrics["actor/gate5b_loss_mode_dapo_tis"] = 1.0
        metrics["actor/gate5b_kl_loss_zero"] = 1.0
        _emit_actor_metrics(
            mode=mode,
            model_output=m_out,
            d_kl_ps_q=0.0,
            kl_loss_value=zero_kl,
            step_wall_sec=time.perf_counter() - t0,
            fallback=False,
            extra={"reverse_kl_zero": True, "l_norm": l_norm_val},
        )
        return pg_loss, metrics

    if mode == "rsc_tis":
        if "sc_d_kl_rev_in" not in m_out:
            raise ValueError(
                "gate5b fail-closed: rsc_tis requires exact sc_d_kl_rev_in in model_output"
            )
        if "sc_log_support_mass" not in m_out:
            raise ValueError(
                "gate5b fail-closed: rsc_tis requires sc_log_support_mass in model_output"
            )
    else:  # sfc_kl
        if "sc_d_kl_fwd_in" not in m_out:
            raise ValueError(
                "gate5b fail-closed: sfc_kl requires exact sc_d_kl_fwd_in in model_output; "
                "refusing silent fallback to -log_support"
            )
        if "sc_log_support_mass" not in m_out:
            raise ValueError(
                "gate5b fail-closed: sfc_kl requires sc_log_support_mass in model_output"
            )
    try:
        from verl.utils.tensor.padding import no_padding_2_padding
        from verl.trainer.ppo.core_algos import agg_loss
        from verl.utils.logger.metric import AggregationType, Metric
    except Exception as exc:  # noqa: BLE001
        # Never silently disable the KL term in production.  Only an explicit
        # test-only switch may use the tag-only fallback.
        if os.environ.get("GATE5B_ALLOW_TEST_FALLBACK") != "1":
            raise RuntimeError(
                "gate5b fail-closed: mount_support_guarded_kl cannot import verl internals "
                f"({type(exc).__name__}: {exc}); refusing to silently skip KL"
            ) from exc
        metrics["actor/gate5b_loss_mode"] = mode
        metrics["actor/gate5b_l_norm"] = l_norm_val
        metrics["actor/gate5b_loss_skipped_test_fallback"] = 1.0
        return pg_loss, metrics

    response_mask = data.select("response_mask").to_padded_tensor()["response_mask"].to(bool)
    log_support = no_padding_2_padding(m_out["sc_log_support_mass"], data)
    global_batch_info = getattr(config, "global_batch_info", {}) or {}
    if metric_aggregation is None:
        metric_aggregation = (
            AggregationType.SUM
            if (
                (data["dp_size"] if "dp_size" in data else 1) > 1
                or (data["batch_num_tokens"] if "batch_num_tokens" in data else None) is not None
                or (data["global_batch_size"] if "global_batch_size" in data else None) is not None
                or getattr(config, "loss_scale_factor", None) is not None
            )
            else AggregationType.MEAN
        )
    leak_mean = agg_loss(
        loss_mat=-log_support, loss_mask=response_mask, loss_agg_mode="token-mean", **global_batch_info
    )
    metrics = dict(metrics)
    if mode == "rsc_tis":
        d_kl = no_padding_2_padding(m_out["sc_d_kl_rev_in"], data)
        kl_tok = d_kl + lambda_leak * (-log_support)
        kl_loss = agg_loss(
            loss_mat=kl_tok,
            loss_mask=response_mask,
            loss_agg_mode=getattr(config, "loss_agg_mode", "seq-mean-token-sum-norm"),
            **global_batch_info,
        )
        loss = pg_loss + beta * kl_loss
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
            extra={"d_kl_rev_in": d_kl_value, "l_norm": l_norm_val},
        )
        return loss, metrics

    # sfc_kl (Arm 2a): exact forward KL beta_t * (D_KL(q || p^S) + (-log p_theta(S))).
    # Fail-closed: sc_d_kl_fwd_in presence validated above; no silent -log_support fallback.
    d_kl_fwd = no_padding_2_padding(m_out["sc_d_kl_fwd_in"], data)
    kl_tok = d_kl_fwd + (-log_support)
    kl_loss = agg_loss(
        loss_mat=kl_tok,
        loss_mask=response_mask,
        loss_agg_mode=getattr(config, "loss_agg_mode", "seq-mean-token-sum-norm"),
        **global_batch_info,
    )
    d_fwd_mean = agg_loss(
        loss_mat=d_kl_fwd, loss_mask=response_mask, loss_agg_mode="token-mean", **global_batch_info
    )
    d_fwd_total_mean = agg_loss(
        loss_mat=kl_tok, loss_mask=response_mask, loss_agg_mode="token-mean", **global_batch_info
    )
    beta_0 = resolve_sfc_beta_0(config, sfc_beta_0)
    lag = resolve_effective_lag(config, effective_lag)
    beta_t = sfc_effective_beta(lag, beta_0, config=config)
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
    metrics["actor/gate5b_sfc_effective_lag"] = Metric(value=lag, aggregation=metric_aggregation)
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
            "sfc_beta_0": beta_0,
            "effective_lag": lag,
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
