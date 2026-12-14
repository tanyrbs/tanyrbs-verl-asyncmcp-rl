
import math
from typing import Dict, Tuple, Optional
import torch
from verl.trainer.ppo.score_centering import (
    topk_log_probs_from_logits,
    score_centering_support_correction,
    score_centering_weight_fn,
)


def compute_rsc_or_sfc_loss_for_sequence(
    logits: torch.Tensor,                # (T, V) trainer logits predicting response tokens (already temperature-scaled)
    sampled_ids: torch.Tensor,           # (T,) int64 sampled token ids
    sampler_sampled_lp: torch.Tensor,    # (T,) float32 processed log q(y_t)
    sampler_head_ids: torch.Tensor,      # (T, K) int32 top-K token ids
    sampler_head_lp: torch.Tensor,       # (T, K) float32 processed log q(a) (-inf outside S)
    support_complete: torch.Tensor,      # (T,) bool
    response_mask: torch.Tensor,         # (T,) bool (1=assistant, 0=tool obs/pad)
    advantages: torch.Tensor,            # (T,) float32
    mode: str = "rsc_tis",               # 'rsc_tis' | 'sfc_kl' | 'dapo_tis'
    beta: float = 0.01,                  # RSC constant beta OR SFC effective beta_t
    tis_cap: float = 2.0,
    lambda_leak: float = 0.5,
    chunk_size: int = 1024,
    l_norm: float = 2048.0,              # Dr.GRPO seq-mean-token-sum-norm constant denominator
    return_components: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes exact per-sequence loss compatible with verl@9cd40aa score_centering_support_correction.
    Uses fp32 logsumexp for log_support_mass, strict Weight-then-Center, and seq-mean-token-sum-norm.
    """
    device = logits.device
    valid = response_mask.bool()
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        zero = logits.sum() * 0.0
        return zero, {"n_valid": 0.0}

    # Filter only assistant response rows for memory efficiency (obs tokens have mask=0 & 0 gradient)
    v_logits = logits[valid]                                  # (N, V)
    v_y = sampled_ids[valid].long()                           # (N,)
    v_q_y = sampler_sampled_lp[valid].float()                 # (N,)
    v_head_ids = sampler_head_ids[valid].long()               # (N, K)
    v_head_lp = sampler_head_lp[valid].float()                # (N, K)
    v_complete = support_complete[valid].bool()               # (N,)
    v_adv = advantages[valid].float().detach()                # (N,)

    # Chunked full-vocab-normalized log-probs at head_ids + sampled token (bounded fp32 workspace!)
    all_ids = torch.cat([v_head_ids, v_y.unsqueeze(-1)], dim=-1)  # (N, K+1)
    all_train_lp = topk_log_probs_from_logits(v_logits, all_ids, chunk_size=chunk_size)  # (N, K+1) fp32 w/ grad
    train_head_lp = all_train_lp[:, :-1]                      # (N, K)
    train_y_lp = all_train_lp[:, -1]                          # (N,)

    in_support = v_head_lp.isfinite()                         # (N, K)
    # Exact fp32 log_support_mass = log p_theta(S)
    masked_train_head = train_head_lp.masked_fill(~in_support, float("-inf"))
    log_support_mass = torch.logsumexp(masked_train_head, dim=-1)  # (N,) fp32 w/ grad
    log_p_s = (masked_train_head - log_support_mass.unsqueeze(-1)).masked_fill(~in_support, 0.0)
    log_p_s_y = train_y_lp - log_support_mass                 # (N,) log p^S(y)

    # Diagnostics (detached)
    with torch.no_grad():
        p_s_det = torch.where(in_support, log_p_s.exp(), torch.zeros_like(log_p_s))
        q_det = torch.where(in_support, v_head_lp.exp(), torch.zeros_like(v_head_lp))
        log_ratio_s = torch.where(in_support, (log_p_s - v_head_lp).clamp(-20.0, 20.0), torch.zeros_like(log_p_s))
        d_kl_rev_in = (p_s_det * log_ratio_s).sum(-1)         # D_KL(p^S || q) >= 0
        d_kl_fwd_in = (q_det * (-log_ratio_s)).sum(-1)        # D_KL(q || p^S) >= 0
        # k3 unbiased non-negative KL estimator on sampled token: exp(log_q - log_p^S) - 1 - (log_q - log_p^S)
        neg_lr_y = (v_q_y - log_p_s_y).clamp(-20.0, 20.0)
        k3_kl = torch.exp(neg_lr_y) - 1.0 - neg_lr_y
        p_theta_s = log_support_mass.exp().clamp(0.0, 1.0)
        entropy_s = -(p_s_det * torch.where(in_support, log_p_s, torch.zeros_like(log_p_s))).sum(-1)
        raw_ratio_y = (log_p_s_y - v_q_y).clamp(-20.0, 20.0).exp()
        tis_clipped = (raw_ratio_y > tis_cap).float()

    if mode == "rsc_tis":
        weight_fn = score_centering_weight_fn("token", tis_cap)
        sc_corr, lsm_verl, q_mass = score_centering_support_correction(
            train_head_lp, v_head_lp, weight_fn
        )
        # Strict Weight-then-Center (rollout_is_batch_normalize=False)
        u_y = (log_p_s_y.detach() - v_q_y).clamp(-20.0, 20.0).exp().clamp(max=tis_cap)
        pg_tok = -v_adv * u_y * log_p_s_y + v_adv * sc_corr

        # Closed-form Support-Guarded Reverse KL: D_KL(p^S || q) + lambda_leak * (-log p_theta(S))
        # Differentiable directly in fp32 with ~in_support zero-masked (exact gradient, zero NaN)
        p_s = torch.where(in_support, log_p_s.exp(), torch.zeros_like(log_p_s))
        lr_safe = torch.where(in_support, (log_p_s - v_head_lp).clamp(-20.0, 20.0), torch.zeros_like(log_p_s))
        rkl_in = (p_s * lr_safe).sum(-1)
        leak_barrier = -log_support_mass
        kl_tok = beta * (rkl_in + lambda_leak * leak_barrier)
        total_tok = pg_tok + kl_tok

    elif mode == "sfc_kl":
        weight_fn = score_centering_weight_fn(None, tis_cap)
        sc_corr, lsm_verl, q_mass = score_centering_support_correction(
            train_head_lp, v_head_lp, weight_fn
        )
        pg_tok = -v_adv * log_p_s_y + v_adv * sc_corr
        # Exact full-vocab Forward KL: D_KL(q || p_theta) = -sum_S q(a) log p_theta(a) + const
        q_s = torch.where(in_support, v_head_lp.exp(), torch.zeros_like(v_head_lp)).detach()
        ce_q_p = -(q_s * torch.where(in_support, train_head_lp, torch.zeros_like(train_head_lp))).sum(-1)
        kl_tok = beta * ce_q_p
        total_tok = pg_tok + kl_tok

    elif mode == "dapo_tis":
        # DAPO Clip-Higher [0.2, 0.28] + Token-TIS(2.0) on support-aligned log_p_s_y
        ratio = (log_p_s_y - v_q_y).clamp(-20.0, 20.0).exp()
        clipped_ratio = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.28)
        surr1 = ratio * v_adv
        surr2 = clipped_ratio * v_adv
        tis_w = ratio.detach().clamp(max=tis_cap)
        pg_tok = -torch.minimum(surr1, surr2) * (tis_w / ratio.detach().clamp_min(1e-6)).clamp(max=1.0)
        kl_tok = torch.zeros_like(pg_tok)
        total_tok = pg_tok
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Dr.GRPO seq-mean-token-sum-norm: divide by fixed constant l_norm (NOT per-seq length!)
    loss = total_tok.sum() / float(l_norm)

    stats = {
        "n_valid": float(n_valid),
        "loss": float(loss.detach().item()),
        "pg_loss": float((pg_tok.sum() / float(l_norm)).detach().item()),
        "kl_loss": float((kl_tok.sum() / float(l_norm)).detach().item()),
        "k3_kl": float(k3_kl.mean().item()),
        "d_kl_rev_in": float(d_kl_rev_in.mean().item()),
        "d_kl_fwd_in": float(d_kl_fwd_in.mean().item()),
        "sc_support_aligned": float(v_complete.float().mean().item()),
        "sc_support_unknown": float((~v_complete).float().mean().item()),
        "sc_train_head_mass": float(p_theta_s.mean().item()),
        "tis_clip_rate": float(tis_clipped.mean().item()),
        "entropy_s": float(entropy_s.mean().item()),
        "q_mass_mean": float(q_det.sum(-1).mean().item()),
    }
    if return_components:
        return (pg_tok.sum() / float(l_norm), kl_tok.sum() / float(l_norm)), stats
    return loss, stats
