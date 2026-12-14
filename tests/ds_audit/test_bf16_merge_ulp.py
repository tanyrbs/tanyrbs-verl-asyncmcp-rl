"""Local regression for the bf16 vs fp32 LoRA-merge ULP probe.

Run:
    python -m pytest tests/ds_audit/test_bf16_merge_ulp.py -q

No GPU and no model weights are required; this is a weight-level synthetic
check that the half-ULP threshold explains the observed merge freeze.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import bf16_merge_ulp_probe as probe  # noqa: E402


def _case(delta_max: float, sigma: float = 0.02, n: int = 512) -> dict:
    g = torch.Generator().manual_seed(2026)
    w0 = torch.randn(n, n, generator=g) * sigma
    delta = probe.make_delta(n, rank=32, target_max=delta_max, seed=2026)
    bf16 = probe.merge_once(w0, delta, "bf16")
    fp32 = probe.merge_once(w0, delta, "fp32")
    return {"bf16": bf16, "fp32": fp32}


def test_ulp_is_positive() -> None:
    x = torch.tensor([0.0, 0.01, 0.02, 0.1, -0.05], dtype=torch.float32)
    ulp = probe.bf16_ulp(x)
    assert torch.all(ulp > 0)
    assert torch.all(torch.isfinite(ulp))


def test_small_delta_is_mostly_lost_in_bf16() -> None:
    m = _case(2.4e-5)["bf16"]
    # At typical Qwen3 weight scales, >80% of a 2.4e-5 delta is below
    # half a bf16 ULP and should not change the merged weight.
    assert m["changed_frac"] < 0.20
    assert m["lost_frac"] > 0.75
    assert m["gt_half_ulp_frac"] == pytest.approx(m["changed_frac"], abs=0.02)


def test_fp32_merge_is_not_sufficient_at_2_4e_5() -> None:
    m = _case(2.4e-5)
    # fp32 merge helps a little (correct rounding of the sum), but it
    # cannot make a delta below half-ULP visible in a bf16 export.
    assert m["fp32"]["changed_frac"] >= m["bf16"]["changed_frac"]
    assert m["fp32"]["changed_frac"] < 0.25
    assert m["fp32"]["lost_frac"] > 0.70


def test_large_delta_is_visible() -> None:
    m = _case(2.4e-4)["bf16"]
    assert m["changed_frac"] > 0.30
    assert m["lost_frac"] < 0.70


def test_positive_control_100x() -> None:
    """10x/100x scaling must make the probe detect a clear change."""
    m10 = _case(2.4e-4)["bf16"]
    m100 = _case(2.4e-3)["bf16"]
    assert m10["changed_frac"] > 0.30
    assert m100["changed_frac"] > 0.80
    assert m100["gt_ulp_frac"] > 0.50


def test_max_is_not_enough() -> None:
    """max|bf16 delta| can be large while most elements stay frozen."""
    m = _case(2.4e-5)["fp32"]
    # A few elements can round up a full ULP, so max is much larger than
    # the target delta; changed_frac stays low. This is why C1 must report
    # both max and changed fraction.
    assert m["diff_max"] > 5 * 2.4e-5
    assert m["changed_frac"] < 0.25


def test_all_metrics_finite() -> None:
    m = _case(1.0e-4)["bf16"]
    for key in (
        "delta_max",
        "delta_p99",
        "delta_mean",
        "diff_max",
        "diff_p99",
        "diff_mean",
        "changed_frac",
        "lost_frac",
        "gt_half_ulp_frac",
        "gt_ulp_frac",
        "ulp_median",
        "ulp_p99",
    ):
        assert math.isfinite(m[key]), key
