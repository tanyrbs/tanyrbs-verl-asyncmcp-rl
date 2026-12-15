"""P0 contract helpers for Gate 5b (CPU-only, no verl/vllm imports).

Covers:
1. multi-turn ``topk_log_probs`` observation-span ``dummy_rollout_topk`` padding;
2. ``v1/trainer_base.py`` rollout sampling anti-overwrite guard;
3. vllm#42259/#72138 flat base64 token-ID codec + 64-slot validator;
4. verl#6380 merged-HF LoRA alpha/rank validator (fail-closed);
5. ``r_task`` / 5xx ``failure_keys`` isolation + ``/dev/shm`` zero-leak check.
"""

from __future__ import annotations

import base64
import json
import math
import os
import shutil
import tempfile
import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

ERROR_CLASSIFIER_VERSION = "gate5b_errcls_v1"
BOUNDARY_SUBCLASSES = ("tool_missing", "state_deficient", "param_missing")

LOCKED_TOP_K = 63
LOCKED_TOP_P = 1.0
LOCKED_TOPK_LOG_PROBS = 64
LOCKED_MAX_LOGPROBS = 64
LOCKED_LOGPROBS_MODE = "processed_logprobs"
LOCKED_LORA_RANK = 32
LOCKED_LORA_ALPHA = 32
LOCKED_LR = 1.0e-5


class Gate5bContractError(RuntimeError):
    """Raised when a Gate 5b hard contract is violated."""


class LoraAlphaViolation(Gate5bContractError):
    """Raised when merged HF export metadata fails lora_alpha==32 (verl#6380)."""


class ShmLeakError(Gate5bContractError):
    """Raised when a /dev/shm session directory leaks."""


# ---------------------------------------------------------------------------
# 1. Multi-turn top-k pass-through + observation-span dummy padding
# ---------------------------------------------------------------------------


def dummy_rollout_topk(
    num_rows: int, k: int = LOCKED_TOPK_LOG_PROBS, device: Any = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniform dummy top-k head for prompt/observation/padding rows.

    ids are unique per row (0..k-1), log_probs = -log(k) so sum(exp(lp)) == 1.
    """
    if num_rows < 0 or k <= 0:
        raise ValueError(f"invalid dummy_rollout_topk shape num_rows={num_rows}, k={k}")
    ids = torch.arange(k, dtype=torch.int32, device=device).expand(num_rows, k).clone()
    log_probs = torch.full((num_rows, k), -math.log(k), dtype=torch.float32, device=device)
    return ids, log_probs


def pad_multiturn_rollout_topk(
    response_topk_ids: Any,
    response_topk_log_probs: Any,
    response_mask: Any,
    prompt_length: int,
    response_support_complete: Any = None,
    k: int = LOCKED_TOPK_LOG_PROBS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lay sampler heads over prompt+response rows for multi-turn trajectories.

    ``response_topk_*`` may either cover every response token (R rows, with
    observation rows forced to dummy uniform) or only assistant tokens
    (``response_mask.sum()`` rows). Observation rows (``response_mask == 0``)
    are ALWAYS filled with valid ``dummy_rollout_topk`` rows and marked
    ``support_complete=True``. Prompt rows are dummy + complete. Real assistant
    rows keep the provided ``response_support_complete`` flag.

    Returns ``(rollout_topk_ids, rollout_topk_log_probs, rollout_support_complete)``
    with shapes ``(P+R, k)``, ``(P+R, k)``, ``(P+R,)``.
    """
    if prompt_length <= 0:
        raise ValueError(f"prompt_length must be positive, got {prompt_length}")
    ids = torch.as_tensor(response_topk_ids, dtype=torch.int32)
    lps = torch.as_tensor(response_topk_log_probs, dtype=torch.float32)
    if ids.ndim != 2 or lps.ndim != 2 or ids.shape != lps.shape:
        raise Gate5bContractError(
            f"response_topk ids/lp shape mismatch: ids={tuple(ids.shape)} lp={tuple(lps.shape)}"
        )
    if ids.shape[1] != k:
        raise Gate5bContractError(f"expected k={k} slots, got {ids.shape[1]}")
    mask = torch.as_tensor(response_mask, dtype=torch.bool).flatten()
    response_len = int(mask.numel())
    assistant_count = int(mask.sum().item())
    if ids.shape[0] == response_len:
        source_mode = "full_response"
    elif ids.shape[0] == assistant_count:
        source_mode = "assistant_only"
    else:
        raise Gate5bContractError(
            f"sampler top-k heads cover {ids.shape[0]} tokens; expected response_len={response_len} "
            f"or assistant_count={assistant_count}"
        )

    if response_support_complete is None:
        complete_in = torch.zeros(ids.shape[0], dtype=torch.bool)
    else:
        complete_in = torch.as_tensor(response_support_complete)
        if complete_in.dtype != torch.bool or tuple(complete_in.shape) != (ids.shape[0],):
            raise Gate5bContractError(
                "response_support_complete must be bool with one entry per response_topk row"
            )

    # Validate that assistant rows have unique slots before overlay.
    if ids.shape[0] > 0:
        row_sorted = torch.sort(ids, dim=-1).values
        dup_rows = int((row_sorted[:, 1:] == row_sorted[:, :-1]).any(dim=-1).sum().item())
        if dup_rows:
            raise Gate5bContractError(f"duplicate top-k token ids detected in {dup_rows} assistant rows")

    full_ids, full_lps = dummy_rollout_topk(prompt_length + response_len, k)
    full_complete = torch.ones(prompt_length + response_len, dtype=torch.bool)
    start = prompt_length - 1
    assistant_cursor = 0
    for r in range(response_len):
        row_idx = start + r
        if bool(mask[r].item()):
            src_idx = r if source_mode == "full_response" else assistant_cursor
            assistant_cursor += 1
            full_ids[row_idx] = ids[src_idx]
            full_lps[row_idx] = lps[src_idx]
            full_complete[row_idx] = bool(complete_in[src_idx].item())
        else:
            # Observation token row: dummy uniform head, support complete True.
            full_ids[row_idx], full_lps[row_idx] = dummy_rollout_topk(1, k)
            full_complete[row_idx] = True
    return full_ids, full_lps, full_complete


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


def assert_topk_contract(
    ids: Any,
    log_probs: Any,
    support_complete: Any = None,
    k: int = LOCKED_TOPK_LOG_PROBS,
    require_complete: bool = True,
) -> dict[str, float]:
    """Fail-closed runtime assertion for vllm#42259/#72138 and support alignment."""
    stats = validate_topk_rows(ids, log_probs, support_complete, k)
    if stats["dup_slot_rows"] > 0:
        raise Gate5bContractError(
            f"vllm#42259 duplicate slot rows={int(stats['dup_slot_rows'])} / {int(stats['num_rows'])}"
        )
    if stats["num_rows"] > 0 and stats["rank64_neginf_frac"] != 1.0:
        raise Gate5bContractError(
            f"rank-64 slot is not -inf for all rows: frac={stats['rank64_neginf_frac']}"
        )
    if abs(stats["q_mass_mean"] - 1.0) > 1e-3 or stats["q_mass_min"] < 0.99 or stats["q_mass_max"] > 1.01:
        raise Gate5bContractError(
            f"top-k q mass out of range: min={stats['q_mass_min']} mean={stats['q_mass_mean']} max={stats['q_mass_max']}"
        )
    if require_complete and stats["num_rows"] > 0:
        # float32 mean over many tokens can be 1-1ULP (0.99999994); use the
        # same 1e-6 tolerance as the 1-step evaluator so contract/runtime agree.
        if (
            abs(float(stats["sc_support_aligned"]) - 1.0) > 1e-6
            or abs(float(stats["sc_support_unknown"])) > 1e-6
        ):
            raise Gate5bContractError(
                f"support alignment failure: aligned={stats['sc_support_aligned']} unknown={stats['sc_support_unknown']}"
            )
    return stats


# ---------------------------------------------------------------------------
# 2. Rollout sampling anti-overwrite guard
# ---------------------------------------------------------------------------


def assert_rollout_sampling_contract(params: Mapping[str, Any], context: str = "rollout") -> dict[str, Any]:
    """Assert locked sampling contract; raise on any overwrite/mismatch."""
    required: dict[str, Any] = {
        "top_k": LOCKED_TOP_K,
        "top_p": LOCKED_TOP_P,
        "topk_log_probs": LOCKED_TOPK_LOG_PROBS,
        "max_logprobs": LOCKED_MAX_LOGPROBS,
        "logprobs_mode": LOCKED_LOGPROBS_MODE,
    }
    if "vllm" in params and isinstance(params["vllm"], Mapping):
        params = {**params, **params["vllm"]}
    actual: dict[str, Any] = {}
    errors: list[str] = []
    for key, expected in required.items():
        if key not in params:
            errors.append(f"{context}.{key} missing (expected {expected!r})")
            continue
        val = params[key]
        actual[key] = val
        if isinstance(expected, float):
            if not isinstance(val, (int, float)) or abs(float(val) - expected) > 1e-12:
                errors.append(f"{context}.{key}={val!r} != {expected!r}")
        elif val != expected:
            errors.append(f"{context}.{key}={val!r} != {expected!r}")
    if errors:
        raise Gate5bContractError("; ".join(errors))
    return {**actual, "verified": True}


def guard_greedy_sampling_params(params: Mapping[str, Any], *, allow_greedy: bool = False) -> dict[str, Any]:
    """Prevent accidental overwrite of gate5b rollout params.

    Greedy REMAX override is permitted only when ``allow_greedy=True``.
    """
    out = dict(params)
    if not allow_greedy:
        if out.get("top_k") == -1 or out.get("temperature") == 0:
            raise Gate5bContractError(
                "refusing greedy overwrite of locked gate5b rollout sampling params "
                f"(top_k={out.get('top_k')}, temperature={out.get('temperature')}); "
                "greedy override allowed only for REMAX baseline"
            )
        return out
    out.pop("topk_log_probs", None)
    out["top_p"] = 1.0
    out["top_k"] = -1
    out["temperature"] = 0
    return out


_MISSING = object()


def _cfg_lookup(mapping: Mapping[str, Any], dotted: str) -> Any:
    node: Any = mapping
    for part in dotted.split("."):
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        else:
            return _MISSING
    return node


def validate_gate5b_locked_config(
    cfg: Mapping[str, Any],
    *,
    context: str = "gate5b_config",
) -> dict[str, Any]:
    """Fail-closed structural validator for locked 01_CONTRACT §2 invariants.

    Verifies sampling support, LoRA merge export metadata, fused-kernel/loss
    aggregation switches, rollout correction, GVPO-TACA/plugin parameters,
    seed/prompt/model length, optimizer lr contract, l_norm=512 and JSONL-only
    data paths for any Gate 5b overlay (Stage A / AutoDL / async production /
    colocate_async probe).
    """
    from .rsc_tis import LOCKED_L_NORM, SUPPORTED_LOSS_MODES

    expected_l_norm = float(LOCKED_L_NORM)
    if not isinstance(cfg, Mapping):
        raise Gate5bContractError(f"{context}: config must be a mapping")
    errors: list[str] = []

    def _value_matches(actual: Any, expected: Any, tol: float = 1e-12) -> bool:
        if expected is None:
            return actual is None
        if isinstance(expected, bool):
            return isinstance(actual, bool) and actual is expected
        if isinstance(expected, (int, float)):
            if isinstance(actual, bool) or not isinstance(actual, (int, float)):
                return False
            return abs(float(actual) - float(expected)) <= tol
        return actual == expected

    checks: list[tuple[str, Any, float]] = [
        # LoRA spec + merged export metadata (verl#6380)
        ("actor_rollout_ref.model.lora_rank", 32, 1e-12),
        ("actor_rollout_ref.model.lora_alpha", 32, 1e-12),
        ("actor_rollout_ref.model.target_modules", "all-linear", 1e-12),
        ("actor_rollout_ref.model.lora.merge", True, 1e-12),
        ("actor_rollout_ref.model.lora.rank", 32, 1e-12),
        ("actor_rollout_ref.model.lora.alpha", 32, 1e-12),
        ("actor_rollout_ref.model.use_fused_kernels", True, 1e-12),
        ("actor_rollout_ref.model.use_remove_padding", True, 1e-12),
        # Rollout sampling support / logprobs mode
        ("actor_rollout_ref.rollout.name", "vllm", 1e-12),
        ("actor_rollout_ref.rollout.mode", "async", 1e-12),
        ("actor_rollout_ref.rollout.temperature", 1.0, 1e-12),
        ("actor_rollout_ref.rollout.top_k", LOCKED_TOP_K, 1e-12),
        ("actor_rollout_ref.rollout.top_p", LOCKED_TOP_P, 1e-12),
        ("actor_rollout_ref.rollout.topk_log_probs", LOCKED_TOPK_LOG_PROBS, 1e-12),
        ("actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs", LOCKED_MAX_LOGPROBS, 1e-12),
        ("actor_rollout_ref.rollout.logprobs_mode", LOCKED_LOGPROBS_MODE, 1e-12),
        ("actor_rollout_ref.rollout.seed", 2026, 1e-12),
        ("actor_rollout_ref.rollout.n", 8, 1e-12),
        ("actor_rollout_ref.rollout.max_model_len", 8192, 1e-12),
        ("actor_rollout_ref.rollout.calculate_log_probs", True, 1e-12),
        ("actor_rollout_ref.rollout.val_kwargs.do_sample", False, 1e-12),
        ("actor_rollout_ref.rollout.val_kwargs.temperature", 0.0, 1e-12),
        ("actor_rollout_ref.rollout.val_kwargs.top_k", -1, 1e-12),
        ("actor_rollout_ref.rollout.val_kwargs.top_p", 1.0, 1e-12),
        # Fused kernel / remove padding / loss aggregation / KL switches
        ("actor_rollout_ref.actor.use_rollout_log_probs", True, 1e-12),
        ("actor_rollout_ref.actor.use_fused_kernels", True, 1e-12),
        ("actor_rollout_ref.actor.use_remove_padding", True, 1e-12),
        ("actor_rollout_ref.actor.pad_to_length", False, 1e-12),
        ("actor_rollout_ref.actor.loss_agg_mode", "seq-mean-token-sum-norm", 1e-12),
        ("actor_rollout_ref.actor.ppo_epochs", 1, 1e-12),
        ("actor_rollout_ref.actor.use_kl_loss", False, 1e-12),
        ("actor_rollout_ref.actor.policy_loss.loss_mode", "bypass_mode", 1e-12),
        ("actor_rollout_ref.actor.clip_ratio_low", 0.20, 1e-12),
        ("actor_rollout_ref.actor.clip_ratio_high", 0.28, 1e-12),
        ("actor_rollout_ref.actor.optim.lr", LOCKED_LR, 1e-12),
        ("actor_rollout_ref.actor.optim.lr_warmup_steps", 5, 1e-12),
        ("actor_rollout_ref.actor.optim.lr_scheduler_type", "cosine", 1e-12),
        ("actor_rollout_ref.actor.optim.min_lr_ratio", 0.5, 1e-12),
        # Rollout correction (Arm 2b flagship locked contract)
        ("algorithm.adv_estimator", "gvpo_turn_drgrpo", 1e-12),
        ("algorithm.gamma", 1.0, 1e-12),
        ("algorithm.lam", 1.0, 1e-12),
        ("algorithm.norm_adv_by_std_in_grpo", False, 1e-12),
        ("algorithm.use_kl_in_reward", False, 1e-12),
        ("algorithm.use_pf_ppo", False, 1e-12),
        ("algorithm.filter_groups.enable", True, 1e-12),
        ("algorithm.filter_groups.metric", "r_task", 1e-12),
        ("algorithm.filter_groups.max_num_gen_batches", 0, 1e-12),
        # Gate5b plugin + advantage parameters
        ("gate5b.adv_estimator", "gvpo_turn_drgrpo", 1e-12),
        ("gate5b.reward_metric", "r_task", 1e-12),
        ("gate5b.plugin_module", "gate5b.register", 1e-12),
        ("gate5b.shm_dir", "/dev/shm", 1e-12),
        ("gate5b.b_exec", 0.20, 1e-12),
        ("gate5b.b_exec_enabled", False, 1e-12),
        ("gate5b.c_hard", 0.25, 1e-12),
        ("gate5b.b_max", 0.20, 1e-12),
        ("gate5b.a_clip", 2.5, 1e-12),
        ("gate5b.gamma", 1.0, 1e-12),
        ("gate5b.beta", 0.01, 1e-12),
        ("gate5b.lambda_leak", 0.5, 1e-12),
        ("gate5b.tis_cap", 2.0, 1e-12),
        ("gate5b.lr", LOCKED_LR, 1e-12),
        ("gate5b.top_k", LOCKED_TOP_K, 1e-12),
        ("gate5b.top_p", LOCKED_TOP_P, 1e-12),
        ("gate5b.topk_log_probs", LOCKED_TOPK_LOG_PROBS, 1e-12),
        ("gate5b.max_logprobs", LOCKED_MAX_LOGPROBS, 1e-12),
        ("gate5b.logprobs_mode", LOCKED_LOGPROBS_MODE, 1e-12),
        ("gate5b.lora_rank", LOCKED_LORA_RANK, 1e-12),
        ("gate5b.lora_alpha", LOCKED_LORA_ALPHA, 1e-12),
        ("gate5b.lora_merge", True, 1e-12),
        ("gate5b.use_fused_kernels", True, 1e-12),
        ("gate5b.loss_agg_mode", "seq-mean-token-sum-norm", 1e-12),
        ("gate5b.l_norm", expected_l_norm, 1e-12),
        ("gate5b.rollout_is_batch_normalize", False, 1e-12),
        ("gate5b.rollout_rs", None, 1e-12),
        ("gate5b.actor_use_kl_loss", False, 1e-12),
        # Data / trainer locks (DEC-010)
        ("data.seed", 2026, 1e-12),
        ("data.max_prompt_length", 4096, 1e-12),
        ("data.return_raw_chat", True, 1e-12),
        ("data.truncation", "error", 1e-12),
        ("trainer.use_v1", True, 1e-12),
        ("trainer.project_name", "AsyncMCP-RL-v2", 1e-12),
        ("trainer.val_before_train", False, 1e-12),
        ("transfer_queue.enable", True, 1e-12),
    ]
    # Both rollout_correction scopes must carry the locked RSC+TIS flags.
    for scope in ("actor_rollout_ref.actor.policy_loss.rollout_correction", "algorithm.rollout_correction"):
        checks.extend(
            [
                (f"{scope}.bypass_mode", True, 1e-12),
                (f"{scope}.loss_type", "reinforce", 1e-12),
                (f"{scope}.rollout_is", "token", 1e-12),
                (f"{scope}.rollout_is_threshold", 2.0, 1e-12),
                (f"{scope}.rollout_is_batch_normalize", False, 1e-12),
                (f"{scope}.rollout_rs", None, 1e-12),
                (f"{scope}.score_centering", True, 1e-12),
            ]
        )
    for path, expected, tol in checks:
        actual = _cfg_lookup(cfg, path)
        if actual is _MISSING:
            errors.append(f"missing {path} (expected {expected!r})")
        elif not _value_matches(actual, expected, tol):
            errors.append(f"{path}={actual!r} != {expected!r}")

    # Optional loss_mode (if declared) must be a supported branch.
    loss_mode = _cfg_lookup(cfg, "gate5b.loss_mode")
    if loss_mode is not _MISSING and str(loss_mode).strip().lower() not in SUPPORTED_LOSS_MODES:
        errors.append(f"gate5b.loss_mode={loss_mode!r} not in {SUPPORTED_LOSS_MODES}")

    # Sampling contract assertion (same source of truth as runtime guard).
    try:
        assert_rollout_sampling_contract(
            {
                "top_k": _cfg_lookup(cfg, "actor_rollout_ref.rollout.top_k"),
                "top_p": _cfg_lookup(cfg, "actor_rollout_ref.rollout.top_p"),
                "topk_log_probs": _cfg_lookup(cfg, "actor_rollout_ref.rollout.topk_log_probs"),
                "max_logprobs": _cfg_lookup(cfg, "actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs"),
                "logprobs_mode": _cfg_lookup(cfg, "actor_rollout_ref.rollout.logprobs_mode"),
            },
            context=f"{context}.rollout",
        )
    except Gate5bContractError as exc:
        errors.append(str(exc))

    # Data files must be converted JSONL/parquet (never raw frozen CSV).
    for key in ("train_files", "val_files"):
        raw = _cfg_lookup(cfg, f"data.{key}")
        values = list(raw) if isinstance(raw, (list, tuple)) else [raw]
        if raw is _MISSING or not values:
            errors.append(f"data.{key} missing/empty")
            continue
        for val in values:
            if not isinstance(val, str) or not val.strip():
                errors.append(f"data.{key} has non-string/empty entry: {val!r}")
                continue
            suffix = Path(val).suffix.lower()
            if suffix == ".csv":
                errors.append(f"data.{key} must not be raw .csv: {val}")
            elif suffix not in (".jsonl", ".parquet"):
                errors.append(f"data.{key} must be .jsonl/.parquet, got {val}")

    if errors:
        raise Gate5bContractError(f"{context}: locked contract violations: " + "; ".join(errors))
    return {
        "ok": True,
        "verified": True,
        "context": context,
        "num_checks": len(checks),
        "locked_l_norm": expected_l_norm,
    }


# ---------------------------------------------------------------------------
# 3. vllm#42259/#72138 flat base64 token-ID codec + validator
# ---------------------------------------------------------------------------


def encode_flat_base64_ids(ids: Any) -> str:
    arr = np.asarray(ids, dtype="<i4")
    if arr.ndim != 2:
        raise ValueError(f"ids must be 2D, got shape={arr.shape}")
    return base64.b64encode(arr.tobytes(order="C")).decode("ascii")


def encode_flat_base64_logprobs(log_probs: Any) -> str:
    arr = np.asarray(log_probs, dtype="<f4")
    if arr.ndim != 2:
        raise ValueError(f"log_probs must be 2D, got shape={arr.shape}")
    return base64.b64encode(arr.tobytes(order="C")).decode("ascii")


def _decode_flat_base64(payload: str, dtype: str, width: int, name: str) -> np.ndarray:
    if not isinstance(payload, str) or not payload.strip():
        raise Gate5bContractError(f"empty/non-string flat base64 {name} payload")
    if payload.lstrip().startswith(("{", "[")):
        raise Gate5bContractError(
            f"vllm#72138 guard: {name} arrived as JSON text keys, not flat base64"
        )
    try:
        raw = base64.b64decode(payload.encode("ascii"), validate=True)
    except Exception as exc:  # noqa: BLE001
        raise Gate5bContractError(f"invalid base64 {name} payload: {exc}") from exc
    item_size = np.dtype(dtype).itemsize
    if raw and len(raw) % (width * item_size) != 0:
        raise Gate5bContractError(
            f"flat base64 {name} byte length {len(raw)} not divisible by width={width}*itemsize={item_size}"
        )
    arr = np.frombuffer(raw, dtype=dtype)
    return arr.reshape(-1, width).copy()


def decode_flat_base64_ids(payload: str, width: int = LOCKED_TOPK_LOG_PROBS) -> np.ndarray:
    arr = _decode_flat_base64(payload, "<i4", width, "token_ids")
    if arr.shape[0] > 0:
        sorted_ids = np.sort(arr, axis=-1)
        if np.any(sorted_ids[:, 1:] == sorted_ids[:, :-1]):
            dup_rows = int(np.sum(np.any(sorted_ids[:, 1:] == sorted_ids[:, :-1], axis=-1)))
            raise Gate5bContractError(f"duplicate 64-slot token IDs in {dup_rows} rows")
    return arr


def decode_flat_base64_logprobs(payload: str, width: int = LOCKED_TOPK_LOG_PROBS) -> np.ndarray:
    return _decode_flat_base64(payload, "<f4", width, "head_log_probs")


def validate_flat_base64_payload(
    ids_payload: str,
    logprobs_payload: str,
    support_complete: Any = None,
    width: int = LOCKED_TOPK_LOG_PROBS,
    require_complete: bool = True,
) -> dict[str, float]:
    ids = decode_flat_base64_ids(ids_payload, width)
    lps = decode_flat_base64_logprobs(logprobs_payload, width)
    if ids.shape != lps.shape:
        raise Gate5bContractError(f"flat payload shape mismatch: ids={ids.shape} lp={lps.shape}")
    complete = True if support_complete is None else support_complete
    if support_complete is None:
        complete = np.isneginf(lps[:, -1])
    return assert_topk_contract(ids, lps, support_complete=complete, k=width, require_complete=require_complete)


# ---------------------------------------------------------------------------
# 4. verl#6380 merged HF export validator
# ---------------------------------------------------------------------------


def validate_lora_alpha_metadata(
    meta_or_path: Mapping[str, Any] | str | os.PathLike[str],
    expected_alpha: int = LOCKED_LORA_ALPHA,
    expected_rank: int = LOCKED_LORA_RANK,
) -> dict[str, int]:
    """Fail-closed check for merged HF export metadata (verl#6380)."""
    if isinstance(meta_or_path, (str, os.PathLike)):
        path = Path(meta_or_path)
        if not path.exists():
            raise LoraAlphaViolation(f"LoRA metadata path does not exist: {path}")
        if path.is_dir():
            for name in ("adapter_config.json", "gate5b_merge_meta.json", "config.json"):
                candidate = path / name
                if candidate.exists():
                    path = candidate
                    break
            else:
                raise LoraAlphaViolation(f"no LoRA/merged metadata found in {path}")
        meta = json.loads(path.read_text(encoding="utf-8"))
    elif isinstance(meta_or_path, Mapping):
        meta = dict(meta_or_path)
    else:
        raise LoraAlphaViolation(f"unsupported metadata type: {type(meta_or_path)!r}")

    raw_alpha = meta.get("lora_alpha", meta.get("alpha", None))
    raw_rank = meta.get("r", meta.get("rank", None))
    if raw_alpha is None or raw_rank is None:
        raise LoraAlphaViolation(
            f"missing LoRA metadata: r={raw_rank!r} lora_alpha={raw_alpha!r} (verl#6380 requires explicit alpha=32)"
        )
    try:
        alpha = int(raw_alpha)
        rank = int(raw_rank)
    except (TypeError, ValueError) as exc:
        raise LoraAlphaViolation(f"non-integer LoRA metadata: r={raw_rank!r} lora_alpha={raw_alpha!r}") from exc
    if alpha != expected_alpha or alpha <= 0:
        raise LoraAlphaViolation(f"verl#6380 violation: lora_alpha={alpha} != {expected_alpha}")
    if rank != expected_rank or rank <= 0:
        raise LoraAlphaViolation(f"LoRA rank mismatch: r={rank} != {expected_rank}")
    if "merged" in meta and not bool(meta["merged"]):
        raise LoraAlphaViolation("merged HF export metadata has merged=false")
    return {"r": rank, "lora_alpha": alpha}


def validate_adapter_weight_files(
    adapter_dir: str | os.PathLike[str],
    *,
    require: bool = True,
) -> dict[str, Any]:
    """Fail-closed check that a PEFT adapter config has real weight files.

    Accepts unsharded ``adapter_model.safetensors`` / ``adapter_model.bin`` or
    a ``adapter_model.safetensors.index.json`` whose shard files all exist.
    ``adapter_config.json`` alone is never accepted as a completed export.
    """
    root = Path(adapter_dir)
    if not root.is_dir():
        raise LoraAlphaViolation(f"adapter directory does not exist: {root}")
    direct = [
        p
        for p in root.iterdir()
        if p.is_file()
        and p.name.startswith("adapter_model")
        and p.suffix.lower() in {".safetensors", ".bin", ".pt", ".pth"}
    ]
    index_path = root / "adapter_model.safetensors.index.json"
    shard_files: list[Path] = []
    index_weight_map: dict[str, str] = {}
    if index_path.exists():
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise LoraAlphaViolation(f"invalid adapter shard index {index_path}: {exc}") from exc
        weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise LoraAlphaViolation(f"adapter shard index lacks weight_map: {index_path}")
        index_weight_map = {str(k): str(v) for k, v in weight_map.items()}
        for rel in sorted(set(index_weight_map.values())):
            shard = root / rel
            if not shard.is_file():
                raise LoraAlphaViolation(f"adapter shard missing: {shard} (index {index_path})")
            shard_files.append(shard)
    weights = sorted({*direct, *shard_files})
    if not weights and require:
        raise LoraAlphaViolation(
            f"adapter weights missing in {root}: expected adapter_model.safetensors/.bin "
            "or a complete adapter_model.safetensors.index.json shard set"
        )
    return {
        "ok": bool(weights),
        "adapter_dir": str(root),
        "weight_files": [str(p) for p in weights],
        "shard_index": str(index_path) if index_path.exists() else None,
        "shard_count": len(shard_files),
        "weight_map_entries": len(index_weight_map),
    }


# ---------------------------------------------------------------------------
# 5. r_task / 5xx failure_keys isolation + /dev/shm zero-leak
# ---------------------------------------------------------------------------


def _rollout_evidence_key(rec: Mapping[str, Any], result: Mapping[str, Any], idx: int) -> str:
    """Resolve a rollout-unique evidence key (prompt_id + traj_id).

    Prompt-level ``uid`` values are reused across n rollouts of one prompt and
    must never collapse distinct reward records in the finished partition.
    Explicit ``evidence_uid`` / TQ trajectory keys are preferred; otherwise
    ``prompt_id::traj_id`` is derived when available.
    """
    traj = result.get("gate5b_traj") if isinstance(result.get("gate5b_traj"), Mapping) else {}
    for src in (rec, result, traj):
        for key in ("evidence_uid", "trajectory_key"):
            val = src.get(key)
            if val not in (None, ""):
                return str(val)
    pid = None
    tid = None
    for src in (rec, result, traj):
        if pid is None:
            pid = src.get("prompt_id")
        if tid is None:
            tid = src.get("traj_id")
    if pid not in (None, "") and tid not in (None, ""):
        return f"{pid}::{tid}"
    for src in (rec, result):
        for key in ("key", "uid"):
            val = src.get(key)
            if val not in (None, ""):
                return str(val)
    if pid not in (None, ""):
        return str(pid)
    return f"record_{idx}"


def route_trajectory_partitions(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Route trajectories to finished vs failure_keys, never leaking 5xx into finished.

    Keys are rollout-unique: duplicate prompt-level uids are disambiguated via
    prompt_id::traj_id (or an ordinal suffix as last resort) so n rollouts of a
    prompt never overwrite each other in ``finished``.
    """
    finished: dict[str, dict[str, Any]] = {}
    failure_keys: set[str] = set()
    seen_keys: set[str] = set()
    for idx, rec in enumerate(records):
        result = rec.get("result", rec.get("reward_extra_info", rec)) or {}
        if not isinstance(result, Mapping):
            result = {}
        raw_key = rec.get("key")
        key = str(raw_key) if raw_key not in (None, "") else _rollout_evidence_key(rec, result, idx)
        if key in seen_keys:
            alt = _rollout_evidence_key(rec, result, idx)
            if alt != key and alt not in seen_keys:
                key = alt
            elif alt in seen_keys or alt == key:
                base = key
                suffix = 2
                while f"{base}__{suffix}" in seen_keys:
                    suffix += 1
                key = f"{base}__{suffix}"
        seen_keys.add(key)
        infra_5xx = bool(
            rec.get("infra_5xx", False)
            or result.get("infra_5xx", False)
            or str(result.get("failure_reason", "")).lower() in {"http_5xx", "5xx", "infra_5xx"}
        )
        r_task = result.get("r_task", rec.get("r_task", None))
        r_task_ok = isinstance(r_task, (int, float)) and not isinstance(r_task, bool) and math.isfinite(float(r_task))
        if infra_5xx:
            failure_keys.add(key)
            continue
        if not r_task_ok:
            # Missing/None/NaN metric must also fail closed, never enter finished partition.
            failure_keys.add(key)
            continue
        info = dict(result)
        info["r_task"] = float(r_task)
        info.setdefault("infra_5xx", False)
        finished[key] = info
    return {"finished": finished, "failure_keys": failure_keys}


def assert_finished_partition_clean(finished: Mapping[str, Mapping[str, Any]]) -> None:
    for key, info in finished.items():
        if info.get("infra_5xx", False):
            raise Gate5bContractError(f"infra_5xx trajectory leaked into finished partition: {key}")
        r_task = info.get("r_task", None)
        if not isinstance(r_task, (int, float)) or isinstance(r_task, bool) or not math.isfinite(float(r_task)):
            raise Gate5bContractError(f"finished trajectory {key} has invalid r_task={r_task!r}")


def get_shm_root(shm_root: str | os.PathLike[str] | None = None) -> Path:
    if shm_root is not None:
        return Path(shm_root)
    env = os.environ.get("GATE5B_SHM_DIR")
    return Path(env) if env else Path("/dev/shm")


SHM_SESSION_PREFIXES = ("gate5b_", "openenv_awm_")


def list_shm_entries(shm_root: str | os.PathLike[str] | None = None) -> set[str]:
    """List tracked runtime session directories under shm root.

    Covers both gate5b client-owned dirs and official AWMEnvironment temp dirs
    (``openenv_awm_*``) so crashes/watchdogs cannot leak silently.
    """
    root = get_shm_root(shm_root)
    if not root.exists():
        return set()
    return {
        p.name
        for p in root.iterdir()
        if p.is_dir() and p.name.startswith(SHM_SESSION_PREFIXES)
    }


def make_shm_session_dir(prefix: str = "gate5b_env_", shm_root: str | os.PathLike[str] | None = None) -> Path:
    root = get_shm_root(shm_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{prefix}{uuid.uuid4().hex[:12]}"
    path.mkdir(parents=False, exist_ok=False)
    return path


def remove_shm_session_dir(path: str | os.PathLike[str]) -> None:
    p = Path(path)
    if p.exists():
        shutil.rmtree(p, ignore_errors=False)


def assert_shm_clean(
    before: Iterable[str],
    after: Iterable[str],
    shm_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Assert no new/leaked gate5b/openenv_awm session dirs remain under shm root."""
    residual = sorted({str(x) for x in after} - {str(x) for x in before})
    if residual:
        root = get_shm_root(shm_root)
        raise ShmLeakError(f"/dev/shm leak: residual session dirs under {root}: {residual}")
    return {"clean": True, "residual": []}


# ---------------------------------------------------------------------------
# 6. Baseline calibration, two-tier circuit breaker, pool/T0/staleness gates
# ---------------------------------------------------------------------------


def summarize_kl0_calibration(
    all_valid_k3: Sequence[float],
    kept_k3: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Summarize cold-start ``kl_0`` calibration with a robust median.

    ``kl_0`` is strictly the median of ``kept_k3`` when provided/non-empty,
    otherwise the median of ``all_valid_k3``; the selected population is
    recorded in ``kl_0_population`` ("kept" or "all_valid").
    """
    all_vals = [float(x) for x in (all_valid_k3 or [])]
    kept_vals = [float(x) for x in (kept_k3 or [])]
    if not all_vals and not kept_vals:
        raise ValueError("summarize_kl0_calibration requires at least one finite k3 value")
    if not all_vals:
        all_vals = list(kept_vals)
    population = "kept" if kept_vals else "all_valid"
    primary = kept_vals if kept_vals else all_vals
    return {
        "kl_0": float(np.median(primary)),
        "kl_0_population": population,
        "kl_0_all_median": float(np.median(all_vals)),
        "kl_0_all_mean": float(np.mean(all_vals)),
        "kl_0_kept_median": float(np.median(primary)),
        "kl_0_kept_mean": float(np.mean(primary)),
        "kl_0_p95": float(np.percentile(all_vals, 95)),
        "kl_0_all_p95": float(np.percentile(all_vals, 95)),
        "kl_0_kept_p95": float(np.percentile(primary, 95)),
        "n_all_valid": float(len(all_vals)),
        "n_kept": float(len(kept_vals)),
    }


def evaluate_training_circuit_breaker(
    step: int,
    metrics: Mapping[str, float],
    kl_0: float = 0.0,
    *,
    k3_raw_limit: float = 1.0,
    head_mass_min: float = 0.80,
    k3_adj_limit: float = 0.25,
    d_kl_ps_q_limit: float = 0.20,
    tis_clip_rate_limit: float = 0.35,
) -> dict[str, Any]:
    """Two-tier training circuit breaker.

    Tier 1 (active from ``step >= 1``): immediate hard kill on NaN/Inf,
    ``k3_kl_raw > 1.0``, or ``sc_train_head_mass < 0.80``.
    Tier 2 (active from ``step >= 10``): steady-state drift kill on
    ``k3_kl_adj > 0.25``, ``d_kl_ps_q > 0.20``, or ``tis_clip_rate > 0.35``.
    ``k3_kl_adj`` falls back to ``k3_kl_raw - kl_0`` when not supplied.
    """
    tier1_active = int(step) >= 1
    tier2_active = int(step) >= 10

    non_finite: list[str] = []
    for key, value in (metrics or {}).items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(float(value)):
                non_finite.append(str(key))

    def _num(key: str, default: float = 0.0) -> float:
        val = metrics.get(key, default) if metrics is not None else default
        if val is None:
            return default
        try:
            return float(val)
        except (TypeError, ValueError):
            return float("nan")

    k3_raw = _num("k3_kl_raw", _num("k3_kl", 0.0))
    if "k3_kl_adj" in (metrics or {}):
        k3_adj = _num("k3_kl_adj")
    else:
        k3_adj = k3_raw - float(kl_0) if math.isfinite(k3_raw) else float("nan")
    head_mass = _num("sc_train_head_mass", 1.0)
    d_kl_ps_q = _num("d_kl_ps_q", _num("d_kl_rev_in", 0.0))
    tis_clip_rate = _num("tis_clip_rate", _num("tis_clip_frac", 0.0))

    tier1_reasons: list[str] = []
    tier2_reasons: list[str] = []
    if tier1_active:
        if non_finite:
            tier1_reasons.append(f"non_finite_metrics:{','.join(sorted(non_finite))}")
        if math.isfinite(k3_raw) and k3_raw > k3_raw_limit:
            tier1_reasons.append(f"k3_kl_raw>{k3_raw_limit}:{k3_raw:.4f}")
        if math.isfinite(head_mass) and head_mass < head_mass_min:
            tier1_reasons.append(f"sc_train_head_mass<{head_mass_min}:{head_mass:.4f}")
    if tier2_active:
        if math.isfinite(k3_adj) and k3_adj > k3_adj_limit:
            tier2_reasons.append(f"k3_kl_adj>{k3_adj_limit}:{k3_adj:.4f}")
        if math.isfinite(d_kl_ps_q) and d_kl_ps_q > d_kl_ps_q_limit:
            tier2_reasons.append(f"d_kl_ps_q>{d_kl_ps_q_limit}:{d_kl_ps_q:.4f}")
        if math.isfinite(tis_clip_rate) and tis_clip_rate > tis_clip_rate_limit:
            tier2_reasons.append(f"tis_clip_rate>{tis_clip_rate_limit}:{tis_clip_rate:.4f}")

    reasons = tier1_reasons + tier2_reasons
    triggered = bool(reasons)
    tier = 1 if tier1_reasons else (2 if tier2_reasons else None)
    return {
        "step": int(step),
        "tier1_active": tier1_active,
        "tier2_active": tier2_active,
        "tier1_reasons": tier1_reasons,
        "tier2_reasons": tier2_reasons,
        "reasons": reasons,
        "triggered": triggered,
        "hard_kill": triggered,
        "kill": triggered,
        "should_kill": triggered,
        "circuit_breaker_triggered": triggered,
        "tier1_triggered": bool(tier1_reasons),
        "tier2_triggered": bool(tier2_reasons),
        "tier": tier,
        "action": "HARD_KILL" if triggered else "CONTINUE",
        "k3_kl_raw": k3_raw,
        "k3_kl_adj": k3_adj,
        "kl_0": float(kl_0),
        "sc_train_head_mass": head_mass,
        "d_kl_ps_q": d_kl_ps_q,
        "tis_clip_rate": tis_clip_rate,
        "non_finite_metrics": sorted(non_finite),
    }


def _nested_mapping(prompt: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    val = prompt.get(key)
    return val if isinstance(val, Mapping) else {}


def validate_prod_pool_composition(
    prompts: Sequence[Mapping[str, Any]],
    *,
    min_per_subclass: int = 1,
    unseen_envs: set[str] | None = None,
    pool_meta: Mapping[str, Any] | None = None,
    expected_k: int | None = 4,
) -> dict[str, Any]:
    """Validate production pool Track B subclass coverage, overlap and accounting.

    Hardened (DEC-009 follow-up): retained ``mixed`` prompts carrying
    pass/total counts must satisfy ``0 < pass_count < total`` and
    ``total == expected_k`` (default 4). Optional ``pool_meta`` requires
    provenance fields ``source_csv_sha256`` (non-empty hex),
    ``zero_unseen_overlap_verified is True`` and ``k_rollouts == expected_k``.
    """
    total = len(prompts)
    counts = {"all_pass": 0, "all_fail": 0, "mixed": 0, "dropped_5xx": 0, "unclassified": 0}
    subclass_counts = {name: 0 for name in BOUNDARY_SUBCLASSES}
    unseen = {str(x) for x in (unseen_envs or set())}
    overlap: set[str] = set()
    errors: list[str] = []
    mixed_prompt_checks: list[dict[str, Any]] = []
    pool_meta_ok = True

    def _normalize_class(raw: Any) -> str | None:
        if not isinstance(raw, str):
            return None
        val = raw.strip().lower().replace("-", "_").replace(" ", "_")
        if val in {"all_pass", "allpass", "pass_all", "all_correct"}:
            return "all_pass"
        if val in {"all_fail", "allfail", "fail_all", "all_wrong"}:
            return "all_fail"
        if val in {"mixed", "mixed_group", "kept", "kept_group"}:
            return "mixed"
        if val in {"dropped_5xx", "infra_5xx", "failure", "failed", "dropped", "5xx"}:
            return "dropped_5xx"
        return None

    for idx, prompt in enumerate(prompts):
        extra = _nested_mapping(prompt, "extra_info")
        sources = (prompt, extra)
        # Track B subclass coverage
        subclass = None
        for src in sources:
            for key in ("boundary_mode", "track_b_subclass", "subclass", "boundary_subclass"):
                val = src.get(key)
                if val in BOUNDARY_SUBCLASSES:
                    subclass = val
                    break
            if subclass:
                break
        if subclass:
            subclass_counts[subclass] += 1
        # Unseen environment overlap (structured identifiers only)
        for src in sources:
            for key in (
                "env_id",
                "env",
                "environment",
                "environment_id",
                "env_name",
                "scenario",
                "unseen_env",
            ):
                val = src.get(key)
                if val is not None and str(val) in unseen:
                    overlap.add(str(val))
        # Candidate group classification
        cls = None
        for src in sources:
            for key in (
                "candidate_class",
                "candidate_status",
                "candidate_outcome",
                "group_class",
                "group_status",
                "group_outcome",
                "outcome",
                "status",
                "partition",
                "classification",
                "result_class",
            ):
                cls = _normalize_class(src.get(key))
                if cls:
                    break
            if cls:
                break
        if cls is None and bool(prompt.get("is_infra_5xx", extra.get("is_infra_5xx", False))):
            cls = "dropped_5xx"
        if cls is None:
            for key in ("r_tasks", "rewards", "group_rewards"):
                vals = prompt.get(key, extra.get(key))
                if isinstance(vals, (list, tuple)) and vals:
                    try:
                        nums = [float(v) for v in vals]
                    except (TypeError, ValueError):
                        continue
                    if all(v > 0 for v in nums):
                        cls = "all_pass"
                    elif all(v < 0 for v in nums):
                        cls = "all_fail"
                    elif any(v > 0 for v in nums) and any(v < 0 for v in nums):
                        cls = "mixed"
                    if cls:
                        break
        if cls is None:
            counts["unclassified"] += 1
        else:
            counts[cls] += 1
        # Hardened pseudo-mixed / K-drift checks for retained mixed prompts.
        if cls == "mixed":
            pass_count = None
            total_k = None
            for src in sources:
                for pkey, tkey in (
                    ("pass_count", "k_rollouts"),
                    ("k4_pass", "k4_total"),
                    ("screen_pass", "screen_valid"),
                ):
                    if src.get(pkey) is not None and src.get(tkey) is not None:
                        pass_count, total_k = src.get(pkey), src.get(tkey)
                        break
                if pass_count is not None and total_k is not None:
                    break
            # Cross-source fallback for split metadata (pass in one mapping, total in another).
            if pass_count is None or total_k is None:
                for src in sources:
                    for pkey in ("pass_count", "k4_pass", "screen_pass"):
                        if pass_count is None and src.get(pkey) is not None:
                            pass_count = src.get(pkey)
                    for tkey in ("k_rollouts", "k4_total", "screen_valid", "total_rollouts"):
                        if total_k is None and src.get(tkey) is not None:
                            total_k = src.get(tkey)
            if pass_count is not None or total_k is not None:
                try:
                    pass_i = int(pass_count) if pass_count is not None else None
                    total_i = int(total_k) if total_k is not None else None
                except (TypeError, ValueError):
                    errors.append(
                        f"prompt[{idx}] invalid mixed pass/total counts: "
                        f"pass_count={pass_count!r} total={total_k!r}"
                    )
                else:
                    mixed_prompt_checks.append(
                        {"prompt_id": str(prompt.get("prompt_id", idx)), "pass_count": pass_i, "total": total_i}
                    )
                    if total_i is not None and expected_k is not None and total_i != int(expected_k):
                        errors.append(
                            f"prompt[{idx}] mixed prompt total={total_i} != expected_k={expected_k}"
                        )
                    if pass_i is not None and total_i is not None:
                        if not (0 < pass_i < total_i):
                            errors.append(
                                f"prompt[{idx}] pseudo-mixed prompt pass_count={pass_i}/{total_i} "
                                "must satisfy 0 < pass_count < total"
                            )
                    elif pass_i is None or total_i is None:
                        errors.append(
                            f"prompt[{idx}] mixed prompt missing pass_count or total "
                            f"(pass_count={pass_i}, total={total_i})"
                        )

    if pool_meta is not None:
        if not isinstance(pool_meta, Mapping):
            errors.append("pool_meta must be a mapping")
            pool_meta_ok = False
        else:
            sha = pool_meta.get("source_csv_sha256")
            hexchars = set("0123456789abcdefABCDEF")
            if not isinstance(sha, str) or not sha.strip() or any(c not in hexchars for c in sha.strip()):
                errors.append("pool_meta.source_csv_sha256 must be a non-empty hex string")
                pool_meta_ok = False
            if pool_meta.get("zero_unseen_overlap_verified") is not True:
                errors.append("pool_meta.zero_unseen_overlap_verified must be True")
                pool_meta_ok = False
            meta_k_raw = pool_meta.get("k_rollouts", None)
            try:
                meta_k = int(meta_k_raw) if meta_k_raw is not None else None
            except (TypeError, ValueError):
                meta_k = None
            if expected_k is not None and (meta_k is None or meta_k != int(expected_k)):
                errors.append(f"pool_meta.k_rollouts={meta_k_raw!r} != expected_k={expected_k}")
                pool_meta_ok = False

    accounted = counts["all_pass"] + counts["all_fail"] + counts["mixed"] + counts["dropped_5xx"]
    accounting_ok = accounted == total and counts["unclassified"] == 0
    if not accounting_ok:
        errors.append(
            f"candidate accounting mismatch: all_pass+all_fail+mixed+dropped_5xx={accounted} "
            f"!= total_candidates={total} (unclassified={counts['unclassified']})"
        )
    missing_subclasses = [
        name for name in BOUNDARY_SUBCLASSES if subclass_counts[name] < int(min_per_subclass)
    ]
    if missing_subclasses:
        errors.append(
            f"Track B subclass coverage below min_per_subclass={min_per_subclass}: "
            f"missing={missing_subclasses} counts={subclass_counts}"
        )
    if overlap:
        errors.append(f"unseen environment overlap: {sorted(overlap)}")
    return {
        "ok": not errors,
        "valid": not errors,
        "total_candidates": total,
        "counts": counts,
        **counts,
        "accounting_ok": accounting_ok,
        "subclass_counts": subclass_counts,
        "boundary_subclass_counts": dict(subclass_counts),
        "missing_subclasses": missing_subclasses,
        "missing_boundary_subclasses": list(missing_subclasses),
        "unseen_overlap": sorted(overlap),
        "min_per_subclass": int(min_per_subclass),
        "mixed_prompt_checks": mixed_prompt_checks,
        "pool_meta_ok": pool_meta_ok,
        "expected_k": int(expected_k) if expected_k is not None else None,
        "errors": errors,
    }


def summarize_error_rates_dual_denominator(
    trajs: Sequence[Any],
    *,
    n_steps_covered: int | None = None,
) -> dict[str, Any]:
    """Separate call-level (per_call) and trajectory-level (per_traj) error rates.

    ``per_call`` uses denominator ``tool_calls``; ``per_traj`` uses
    ``valid_trajs`` (at most one count per valid non-infra trajectory).
    T0 metrics (per_traj) and training metrics (per_call) must never be
    conflated; explicit ``denominators`` and ``error_classifier_version``
    are always recorded.
    """

    def _get(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    def _records_of(traj: Any) -> list[Any]:
        raw = _get(traj, "tool_records", None)
        if raw is not None:
            return list(raw)
        records: list[Any] = []
        for sp in _get(traj, "turns", []) or []:
            records.extend(list(_get(sp, "tool_records", []) or []))
        return records

    def _as_int(value: Any) -> int | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    valid_trajs = [t for t in (trajs or []) if not bool(_get(t, "is_infra_5xx", False))]
    n_valid_trajs = len(valid_trajs)
    total_tool_calls = 0
    call_counts = {"hard_4xx": 0, "dup_noop": 0, "http_500_app": 0}
    traj_counts = {"hard_4xx": 0, "dup_noop": 0, "http_500_app": 0}

    for traj in valid_trajs:
        flags = {"hard_4xx": False, "dup_noop": False, "http_500_app": False}
        for rec in _records_of(traj):
            total_tool_calls += 1
            status = _as_int(_get(rec, "http_status", None))
            rtype = str(_get(rec, "reward_type", "") or "").strip().lower()
            is_explicit_infra = bool(
                _get(rec, "is_infra_exception", False)
                or _get(rec, "is_infra_5xx", False)
                or rtype in {"infra_5xx", "http_5xx_infra", "transport_timeout", "server_crash"}
            )
            if not is_explicit_infra and (rtype == "http_500_app" or status == 500):
                call_counts["http_500_app"] += 1
                flags["http_500_app"] = True
            if rtype in {"invalid_args", "http_4xx", "http_404", "tool_not_found", "hard_4xx"} or (
                status is not None and 400 <= status <= 499
            ):
                call_counts["hard_4xx"] += 1
                flags["hard_4xx"] = True
            if bool(_get(rec, "is_dup_noop", False)) or rtype == "dup_noop":
                call_counts["dup_noop"] += 1
                flags["dup_noop"] = True
        for key, seen in flags.items():
            if seen:
                traj_counts[key] += 1

    def _rate(count: int, denom: int) -> float:
        return float(count) / float(denom) if denom > 0 else 0.0

    per_call: dict[str, Any] = {
        "denominator_kind": "tool_calls",
        "total_tool_calls": total_tool_calls,
        "hard_4xx_count": call_counts["hard_4xx"],
        "dup_noop_count": call_counts["dup_noop"],
        "http_500_app_count": call_counts["http_500_app"],
        "hard_4xx_per_call_rate": _rate(call_counts["hard_4xx"], total_tool_calls),
        "dup_noop_per_call_rate": _rate(call_counts["dup_noop"], total_tool_calls),
        "http_500_app_per_call_rate": _rate(call_counts["http_500_app"], total_tool_calls),
    }
    per_traj: dict[str, Any] = {
        "denominator_kind": "valid_trajs",
        "n_valid_trajs": n_valid_trajs,
        "hard_4xx_trajs": traj_counts["hard_4xx"],
        "dup_noop_trajs": traj_counts["dup_noop"],
        "http_500_app_trajs": traj_counts["http_500_app"],
        "hard_4xx_per_traj_rate": _rate(traj_counts["hard_4xx"], n_valid_trajs),
        "dup_noop_per_traj_rate": _rate(traj_counts["dup_noop"], n_valid_trajs),
        "http_500_app_per_traj_rate": _rate(traj_counts["http_500_app"], n_valid_trajs),
    }
    flat = {k: v for k, v in {**per_call, **per_traj}.items() if k != "denominator_kind"}
    return {
        "error_classifier_version": ERROR_CLASSIFIER_VERSION,
        "n_steps_covered": n_steps_covered,
        "denominator_kind": "dual",
        "call_level_denominator_kind": "tool_calls",
        "traj_level_denominator_kind": "valid_trajs",
        "denominator_kinds": {"per_call": "tool_calls", "per_traj": "valid_trajs"},
        "per_call": per_call,
        "per_traj": per_traj,
        "call_level": per_call,
        "trajectory_level": per_traj,
        "denominators": {"tool_calls": total_tool_calls, "valid_trajs": n_valid_trajs},
        **flat,
    }


def validate_staleness_distribution(
    ages: Sequence[float],
    *,
    target_min: float = 8.0,
    target_max: float = 14.0,
) -> dict[str, Any]:
    """Report staleness quantiles and whether median lies in [target_min, target_max]."""
    vals = [float(x) for x in (ages or [])]
    if not vals:
        return {
            "n": 0,
            "median": None,
            "p90": None,
            "min": None,
            "max": None,
            "target_min": float(target_min),
            "target_max": float(target_max),
            "median_in_target": False,
            "within_target": False,
            "ok": False,
        }
    median = float(np.median(vals))
    p90 = float(np.percentile(vals, 90))
    lo, hi = float(min(vals)), float(max(vals))
    in_target = bool(float(target_min) <= median <= float(target_max))
    return {
        "n": len(vals),
        "median": median,
        "p90": p90,
        "min": lo,
        "max": hi,
        "target_min": float(target_min),
        "target_max": float(target_max),
        "median_in_target": in_target,
        "within_target": in_target,
        "ok": in_target,
    }


def write_t0_trajectory_jsonl(
    path: str | os.PathLike[str],
    trajs: Sequence[Any],
    *,
    error_classifier_version: str = ERROR_CLASSIFIER_VERSION,
) -> dict[str, Any]:
    """Persist compact trajectory-level JSONL for T0/DEC-006 recomputation."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tool_keys = (
        "turn_idx",
        "tool_name",
        "args_hash",
        "reward_type",
        "http_status",
        "db_hash_before",
        "db_hash_after",
        "is_dup_noop",
        "error_msg",
    )

    def _get(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    def _tool_record(obj: Any) -> dict[str, Any]:
        rec = {k: _get(obj, k, None) for k in tool_keys}
        rec["is_dup_noop"] = bool(rec.get("is_dup_noop", False))
        rec["error_msg"] = str(rec.get("error_msg") or "")
        return rec

    rows: list[dict[str, Any]] = []
    for traj in trajs:
        tool_records_raw = _get(traj, "tool_records", None)
        tool_records: list[dict[str, Any]] = []
        if tool_records_raw is not None:
            tool_records = [_tool_record(r) for r in tool_records_raw]
        else:
            turns = _get(traj, "turns", []) or []
            for sp in turns:
                recs = _get(sp, "tool_records", []) or []
                tool_records.extend(_tool_record(r) for r in recs)
        rows.append(
            {
                "prompt_id": str(_get(traj, "prompt_id", "")),
                "traj_id": str(_get(traj, "traj_id", "")),
                "boundary_mode": str(_get(traj, "boundary_mode", "normal")),
                "r_task": _get(traj, "r_task", None),
                "is_infra_5xx": bool(_get(traj, "is_infra_5xx", False)),
                "tool_records": tool_records,
                "error_classifier_version": str(error_classifier_version),
            }
        )
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n")
    from .telemetry import sha256_file

    digest = sha256_file(out_path)
    return {
        "path": str(out_path),
        "sha256": digest,
        "num_trajectories": len(rows),
        "error_classifier_version": str(error_classifier_version),
        "bytes": out_path.stat().st_size,
    }


def classify_tool_error(
    http_status: int | None = None,
    reward_type: str = "",
    is_infra_exception: bool = False,
    error_msg: str = "",
) -> tuple[str, bool]:
    """Re-export lazy wrapper; canonical implementation lives in ``gate5b.reward``."""
    from .reward import classify_tool_error as _classify_tool_error

    return _classify_tool_error(
        http_status=http_status,
        reward_type=reward_type,
        is_infra_exception=is_infra_exception,
        error_msg=error_msg,
    )
