"""Single runtime top-k validation contract for gate5b."""

from __future__ import annotations

from typing import Any

import torch

from .contract_core import Gate5bContractError, LOCKED_TOPK_LOG_PROBS


def validate_topk_rows(
    ids: Any,
    log_probs: Any,
    support_complete: Any = None,
    k: int = LOCKED_TOPK_LOG_PROBS,
    mass_tol: float = 1e-3,
) -> dict[str, float]:
    """Validate 64-slot uniqueness, rank-64 -inf, q mass and support stats."""
    ids_t = torch.as_tensor(ids, dtype=torch.int64)
    lp_t = torch.as_tensor(log_probs, dtype=torch.float32)
    if ids_t.ndim != 2 or lp_t.ndim != 2 or ids_t.shape != lp_t.shape:
        raise Gate5bContractError(f"top-k shape mismatch: ids={tuple(ids_t.shape)} lp={tuple(lp_t.shape)}")
    if ids_t.shape[1] != k:
        raise Gate5bContractError(f"expected {k} slots, got {ids_t.shape[1]}")
    n = int(ids_t.shape[0])
    if n == 0:
        return {
            "num_rows": 0.0,
            "dup_slot_rows": 0.0,
            "rank64_neginf_frac": 1.0,
            "q_mass_min": 1.0,
            "q_mass_mean": 1.0,
            "q_mass_max": 1.0,
            "sc_support_aligned": 1.0,
            "sc_support_unknown": 0.0,
        }
    sorted_ids = torch.sort(ids_t, dim=-1).values
    dup_rows = int((sorted_ids[:, 1:] == sorted_ids[:, :-1]).any(dim=-1).sum().item())
    rank_last = lp_t[:, -1]
    rank64_neginf_rows = int(torch.isneginf(rank_last).sum().item())
    finite_lp = torch.where(torch.isfinite(lp_t), lp_t, torch.zeros_like(lp_t))
    q_mass = torch.where(torch.isfinite(lp_t), finite_lp.exp(), torch.zeros_like(lp_t)).sum(dim=-1)
    if support_complete is None:
        complete = torch.isneginf(rank_last)
    else:
        complete = torch.as_tensor(support_complete, dtype=torch.bool).flatten()
        if tuple(complete.shape) != (n,):
            raise Gate5bContractError("support_complete shape mismatch")
    return {
        "num_rows": float(n),
        "dup_slot_rows": float(dup_rows),
        "rank64_neginf_frac": float(rank64_neginf_rows) / n,
        "q_mass_min": float(q_mass.min().item()),
        "q_mass_mean": float(q_mass.mean().item()),
        "q_mass_max": float(q_mass.max().item()),
        "sc_support_aligned": float(complete.float().mean().item()),
        "sc_support_unknown": float((~complete).float().mean().item()),
    }
