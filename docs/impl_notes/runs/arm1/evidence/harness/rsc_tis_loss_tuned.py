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
    l_norm: float = 512.0,               # Dr.GRPO seq-mean-token-sum-norm constant denominator (Plan A: 512.0)
    clip_low: float = 0.20,              # DAPO Clip-Higher lower eps
    clip_high: float = 0.28,             # DAPO Clip-Higher upper eps
    return_components: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes exact per-sequence loss compatible with verl@9cd40aa score_centering_support_correction.
    - rsc_tis / sfc_kl: support-projected log_p_s_y with Weight-then-Center + fp32 logsumexp support guard.
    - dapo_tis (P0-1 & P0-2 FIXED): canonical full-vocabulary log_p_y (train_y_lp) + single-ratio
      DAPO Clip-Higher [clip_low, clip_high] + Token-TIS(tis_cap) with zero r^2 distortion and
      exact non-zero gradients on tail vocabulary V \\ S.
    """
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
    train_y_lp = all_train_lp[:, -1]                          # (N,) full-vocab log p_theta(y)

    in_support = v_head_lp.isfinite()                         # (N, K)
    # Exact fp32 log_support_mass = log p_theta(S)
    masked_train_head = train_head_lp.masked_fill(~in_support, float("-inf"))
    log_support_mass = torch.logsumexp(masked_train_head, dim=-1)  # (N,) fp32 w/ grad
    log_p_s = (masked_train_head - log_support_mass.unsqueeze(-1)).masked_fill(~in_support, 0.0)
    log_p_s_y = train_y_lp - log_support_mass                 # (N,) support-renormalized log p^S(y)

    # Diagnostics (detached)
    with torch.no_grad():
        p_s_det = torch.where(in_support, log_p_s.exp(), torch.zeros_like(log_p_s))
        q_det = torch.where(in_support, v_head_lp.exp(), torch.zeros_like(v_head_lp))
        log_ratio_s = torch.where(in_support, (log_p_s - v_head_lp).clamp(-20.0, 20.0), torch.zeros_like(log_p_s))
        d_kl_rev_in = (p_s_det * log_ratio_s).sum(-1)         # D_KL(p^S || q) >= 0
        d_kl_fwd_in = (q_det * (-log_ratio_s)).sum(-1)        # D_KL(q || p^S) >= 0
        # k3 KL on support-projected log_p_s_y (Arm 2b parity) AND full-vocab train_y_lp
        neg_lr_y_s = (v_q_y - log_p_s_y).clamp(-20.0, 20.0)
        k3_kl = torch.exp(neg_lr_y_s) - 1.0 - neg_lr_y_s
        neg_lr_y_full = (v_q_y - train_y_lp).clamp(-20.0, 20.0)
        k3_kl_full = torch.exp(neg_lr_y_full) - 1.0 - neg_lr_y_full
        p_theta_s = log_support_mass.exp().clamp(0.0, 1.0)
        entropy_s = -(p_s_det * torch.where(in_support, log_p_s, torch.zeros_like(log_p_s))).sum(-1)
        raw_ratio_s = (log_p_s_y - v_q_y).clamp(-20.0, 20.0).exp()
        raw_ratio_full = (train_y_lp - v_q_y).clamp(-20.0, 20.0).exp()

    if mode == "rsc_tis":
        weight_fn = score_centering_weight_fn("token", tis_cap)
        sc_corr, lsm_verl, q_mass = score_centering_support_correction(
            train_head_lp, v_head_lp, weight_fn
        )
        # Strict Weight-then-Center (rollout_is_batch_normalize=False)
        u_y = (log_p_s_y.detach() - v_q_y).clamp(-20.0, 20.0).exp().clamp(max=tis_cap)
        pg_tok = -v_adv * u_y * log_p_s_y + v_adv * sc_corr

        p_s = torch.where(in_support, log_p_s.exp(), torch.zeros_like(log_p_s))
        lr_safe = torch.where(in_support, (log_p_s - v_head_lp).clamp(-20.0, 20.0), torch.zeros_like(log_p_s))
        rkl_in = (p_s * lr_safe).sum(-1)
        leak_barrier = -log_support_mass
        kl_tok = beta * (rkl_in + lambda_leak * leak_barrier)
        total_tok = pg_tok + kl_tok
        tis_clipped = (raw_ratio_s > tis_cap).float()

    elif mode == "sfc_kl":
        weight_fn = score_centering_weight_fn(None, tis_cap)
        sc_corr, lsm_verl, q_mass = score_centering_support_correction(
            train_head_lp, v_head_lp, weight_fn
        )
        pg_tok = -v_adv * log_p_s_y + v_adv * sc_corr
        q_s = torch.where(in_support, v_head_lp.exp(), torch.zeros_like(v_head_lp)).detach()
        ce_q_p = -(q_s * torch.where(in_support, train_head_lp, torch.zeros_like(train_head_lp))).sum(-1)
        kl_tok = beta * ce_q_p
        total_tok = pg_tok + kl_tok
        tis_clipped = (raw_ratio_s > tis_cap).float()

    elif mode == "dapo_tis":
        # P0-1 FIXED: Full-vocabulary log_p_y = train_y_lp (NOT support-renormalized log_p_s_y)
        # P0-2 FIXED: Canonical single-ratio DAPO Clip-Higher [clip_low, clip_high] + Token-TIS(tis_cap)
        # Exact analytical d(loss)/d(log_p_y):
        #   A>0, r<=1+clip_high -> -r*A;  A>0, r>1+clip_high -> 0
        #   A<0, r<1-clip_low   -> 0;     A<0, 1-clip_low<=r<=tis_cap -> -r*A;  A<0, r>tis_cap -> -tis_cap*A
        ratio = (train_y_lp - v_q_y).clamp(-20.0, 20.0).exp()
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
        "k3_kl_full": float(k3_kl_full.mean().item()),
        "d_kl_rev_in": float(d_kl_rev_in.mean().item()),
        "d_kl_fwd_in": float(d_kl_fwd_in.mean().item()),
        "sc_support_aligned": float(v_complete.float().mean().item()),
        "sc_support_unknown": float((~v_complete).float().mean().item()),
        "sc_train_head_mass": float(p_theta_s.mean().item()),
        "tis_clip_rate": float(tis_clipped.mean().item()),
        "entropy_s": float(entropy_s.mean().item()),
        "q_mass_mean": float(q_det.sum(-1).mean().item()),
    }
    if mode == "dapo_tis":
        stats.update(dapo_extra)
    if return_components:
        return (pg_tok.sum() / float(l_norm), kl_tok.sum() / float(l_norm)), stats
    return loss, stats
