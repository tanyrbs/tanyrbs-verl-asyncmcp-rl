#!/usr/bin/env python3
"""bf16 vs fp32 LoRA-merge ULP probe (synthetic, CPU-friendly).

Purpose
-------
The current flagship run shows `max|W-W0| ~ 1.6e-5..2.4e-5` and
`k3_adj=0.0000`.  That is consistent with the LoRA delta being rounded
away when the adapter is merged into a bf16 base model.  This script
quantifies the effect with synthetic low-rank deltas so the C1 movement
probe has a fast, reproducible weight-level reference.

It answers:
  * At a given `max|delta|`, what fraction of weights actually changes
    when merging in bf16 vs fp32?
  * What fraction of weights has `|delta| > 0.5 ULP` (the half-ULP
    threshold needed to tip a bf16 rounding)?
  * How many elements are lost entirely (`merged == W0` but delta != 0)?

This is NOT a substitute for the model-level C1 probe in
`scripts/merge_movement_probe.py`; it only removes the model/GPU from
the ULP question.

Usage
-----
    python scripts/bf16_merge_ulp_probe.py \
        --out docs/audit/bf16_merge_ulp_2026-12-14.json

    python scripts/bf16_merge_ulp_probe.py --table
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any

import torch


def bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    """Absolute ULP of each element after casting to bf16."""
    xb = x.to(torch.bfloat16)
    inf = torch.tensor(float("inf"), dtype=torch.bfloat16)
    nxt = torch.nextafter(xb, inf)
    return (nxt.float() - xb.float()).abs()


def make_delta(n: int, rank: int, target_max: float, seed: int) -> torch.Tensor:
    """Low-rank delta with a controlled max absolute value."""
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(rank, n, generator=g)
    b = torch.randn(n, rank, generator=g)
    delta = b @ a / math.sqrt(rank)
    max_abs = delta.abs().max()
    if max_abs == 0:
        return delta
    return delta / max_abs * target_max


def merge_once(w0: torch.Tensor, delta: torch.Tensor, mode: str) -> dict[str, Any]:
    """Merge one weight matrix and return weight-level metrics."""
    w0_bf = w0.to(torch.bfloat16)
    if mode == "bf16":
        merged = (w0_bf + delta.to(torch.bfloat16)).to(torch.bfloat16)
    elif mode == "fp32":
        merged = (w0.float() + delta.float()).to(torch.bfloat16)
    elif mode == "fp32_export":
        # Reference: keep the merged weights in fp32 (what an fp32 export sees).
        merged = w0.float() + delta.float()
    else:
        raise ValueError(f"unknown mode: {mode}")

    ulp = bf16_ulp(w0_bf)
    diff = (merged.float() - w0_bf.float()).abs()
    delta_abs = delta.abs()

    changed = (merged.to(torch.bfloat16) != w0_bf).float().mean().item()
    lost = ((diff == 0) & (delta_abs > 0)).float().mean().item()
    gt_half_ulp = (delta_abs > 0.5 * ulp).float().mean().item()
    gt_ulp = (diff > ulp).float().mean().item()

    return {
        "mode": mode,
        "delta_max": delta_abs.max().item(),
        "delta_p99": torch.quantile(delta_abs.float(), 0.99).item(),
        "delta_mean": delta_abs.mean().item(),
        "diff_max": diff.max().item(),
        "diff_p99": torch.quantile(diff.float(), 0.99).item(),
        "diff_mean": diff.mean().item(),
        "changed_frac": changed,
        "lost_frac": lost,
        "gt_half_ulp_frac": gt_half_ulp,
        "gt_ulp_frac": gt_ulp,
        "ulp_median": ulp.median().item(),
        "ulp_p99": torch.quantile(ulp.float(), 0.99).item(),
        "n": w0.numel(),
    }


def run_grid(
    n: int = 1024,
    rank: int = 32,
    sigma_list: tuple[float, ...] = (0.01, 0.02, 0.05, 0.1),
    delta_max_list: tuple[float, ...] = (2.4e-5, 6e-5, 1e-4, 1.6e-4, 2.4e-4),
    seeds: tuple[int, ...] = (0, 1, 2),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sigma in sigma_list:
        for delta_max in delta_max_list:
            for seed in seeds:
                g = torch.Generator().manual_seed(10_000 + seed)
                w0 = torch.randn(n, n, generator=g) * sigma
                delta = make_delta(n, rank, delta_max, seed)
                for mode in ("bf16", "fp32"):
                    m = merge_once(w0, delta, mode)
                    m.update({"sigma": sigma, "seed": seed})
                    rows.append(m)
    return rows


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average metrics over seeds for each (sigma, delta_max, mode)."""
    groups: dict[tuple[float, float, str], list[dict[str, Any]]] = {}
    for r in rows:
        key = (r["sigma"], r["delta_max"], r["mode"])
        groups.setdefault(key, []).append(r)

    keys = (
        "changed_frac",
        "lost_frac",
        "gt_half_ulp_frac",
        "gt_ulp_frac",
        "diff_max",
        "diff_p99",
        "diff_mean",
        "delta_p99",
        "delta_mean",
        "ulp_median",
        "ulp_p99",
    )
    out: list[dict[str, Any]] = []
    for (sigma, delta_max, mode), items in sorted(groups.items()):
        row: dict[str, Any] = {
            "sigma": sigma,
            "delta_max_target": delta_max,
            "mode": mode,
            "seeds": len(items),
        }
        for k in keys:
            row[k] = sum(i[k] for i in items) / len(items)
        out.append(row)
    return out


def print_table(agg: list[dict[str, Any]]) -> None:
    header = (
        f"{'sigma':>6} {'delta':>9} {'mode':>5} "
        f"{'changed':>8} {'lost':>8} {'>0.5ULP':>8} {'>ULP':>8} "
        f"{'dmax':>10} {'dp99':>10} {'ulpMed':>10}"
    )
    print(header)
    print("-" * len(header))
    for r in agg:
        print(
            f"{r['sigma']:>6.3f} {r['delta_max_target']:>9.1e} {r['mode']:>5} "
            f"{r['changed_frac']:>8.4f} {r['lost_frac']:>8.4f} "
            f"{r['gt_half_ulp_frac']:>8.4f} {r['gt_ulp_frac']:>8.4f} "
            f"{r['diff_max']:>10.2e} {r['diff_p99']:>10.2e} "
            f"{r['ulp_median']:>10.2e}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="docs/audit/bf16_merge_ulp_2026-12-14.json")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--table", action="store_true", help="print a compact table")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    rows = run_grid(n=args.n, rank=args.rank)
    agg = aggregate(rows)

    payload = {
        "meta": {
            "script": "scripts/bf16_merge_ulp_probe.py",
            "n": args.n,
            "rank": args.rank,
            "seeds": 3,
            "torch": torch.__version__,
            "note": (
                "synthetic low-rank deltas; weight-level only; not a model-level "
                "C1 substitute. `changed_frac` is the fraction of elements whose "
                "bf16 value differs after merge; `lost_frac` is the fraction where "
                "the delta is non-zero but the merged bf16 equals W0."
            ),
        },
        "rows": agg,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"wrote {args.out}")
    if args.table:
        print_table(agg)


if __name__ == "__main__":
    main()
