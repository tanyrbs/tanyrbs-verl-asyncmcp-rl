import math
from typing import Any, Dict, Tuple
import torch
from verl.trainer.ppo.score_centering import (
    topk_log_probs_from_logits,
    score_centering_support_correction,
    score_centering_weight_fn,
)

def compute_rsc_or_sfc_loss_for_sequence(
    logits: torch.Tensor,
    sampled_ids: torch.Tensor,
    sampler_sampled_lp: torch.Tensor,
    sampler_head_ids: torch.Tensor,
    sampler_head_lp: torch.Tensor,
    support_complete: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
    mode: str = "rsc_tis",
    beta: float = 0.01,
    tis_cap: float = 2.0,
    lambda_leak: float = 0.5,
    chunk_size: int = 512,
    l_norm: float = 512.0,
    return_components: bool = False,
    asst_only_logits: bool = False,
) -> Tuple[Any, Dict[str, float]]:
    valid = response_mask.bool()
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        zero = logits.sum() * 0.0
        return ((zero, zero), {"n_valid": 0.0}) if return_components else (zero, {"n_valid": 0.0})

    v_logits = logits if asst_only_logits else logits[valid]
    assert v_logits.shape[0] == n_valid, f"Expected {n_valid} logit rows, got {v_logits.shape[0]}"
    v_y = sampled_ids[valid].long()
    v_q_y = sampler_sampled_lp[valid].float()
    v_head_ids = sampler_head_ids[valid].long()
    v_head_lp = sampler_head_lp[valid].float()
    v_complete = support_complete[valid].bool()
    v_adv = advantages[valid].float().detach()

    all_ids = torch.cat([v_head_ids, v_y.unsqueeze(-1)], dim=-1)
    all_train_lp = topk_log_probs_from_logits(v_logits, all_ids, chunk_size=chunk_size)
    train_head_lp = all_train_lp[:, :-1]
    train_y_lp = all_train_lp[:, -1]

    in_support = v_head_lp.isfinite()
    masked_train_head = train_head_lp.masked_fill(~in_support, float("-inf"))
    log_support_mass = torch.logsumexp(masked_train_head, dim=-1)
    log_p_s = (masked_train_head - log_support_mass.unsqueeze(-1)).masked_fill(~in_support, 0.0)
    log_p_s_y = train_y_lp - log_support_mass

    with torch.no_grad():
        p_s_det = torch.where(in_support, log_p_s.exp(), torch.zeros_like(log_p_s))
        q_det = torch.where(in_support, v_head_lp.exp(), torch.zeros_like(v_head_lp))
        log_ratio_s = torch.where(in_support, (log_p_s - v_head_lp).clamp(-20.0, 20.0), torch.zeros_like(log_p_s))
        d_kl_rev_in = (p_s_det * log_ratio_s).sum(-1)
        d_kl_fwd_in = (q_det * (-log_ratio_s)).sum(-1)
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
        u_y = (log_p_s_y.detach() - v_q_y).clamp(-20.0, 20.0).exp().clamp(max=tis_cap)
        pg_tok = -v_adv * u_y * log_p_s_y + v_adv * sc_corr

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
        q_s = torch.where(in_support, v_head_lp.exp(), torch.zeros_like(v_head_lp)).detach()
        ce_q_p = -(q_s * torch.where(in_support, train_head_lp, torch.zeros_like(train_head_lp))).sum(-1)
        kl_tok = beta * ce_q_p
        total_tok = pg_tok + kl_tok

    elif mode == "dapo_tis":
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

    pg_loss = pg_tok.sum() / float(l_norm)
    kl_loss = kl_tok.sum() / float(l_norm)
    loss = total_tok.sum() / float(l_norm)

    stats = {
        "n_valid": float(n_valid),
        "loss": float(loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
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
        return (pg_loss, kl_loss), stats
    return loss, stats
