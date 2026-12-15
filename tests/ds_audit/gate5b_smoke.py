"""Gate 5b local 0 GPU-h L1 smoke tests (CPU-only, no verl/vllm imports).

Run:
    python -m pytest tests/ds_audit/ -v
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from gate5b import (  # noqa: E402
    ERROR_CLASSIFIER_VERSION,
    classify_tool_error,
    env_adapter,
    p0_contracts,
    reward,
)
from gate5b import awm_agent_loop, register as gate5b_register, runner as gate5b_runner  # noqa: E402
from gate5b.gvpo_taca import (  # noqa: E402
    ToolCallRecord,
    TrajectoryRecord,
    TurnSpan,
    classify_turns,
    compute_gvpo_taca_advantages,
    gate5b_adv_est,
    score_boundary_refusal,
    trajectory_from_dict,
    trajectory_to_dict,
)
from gate5b.rsc_tis import (  # noqa: E402
    closed_form_support_rev_kl,
    compute_rsc_tis_loss,
    mount_support_guarded_kl,
    resolve_loss_mode,
)
from gate5b.telemetry import (  # noqa: E402
    JsonlWriter,
    evaluate_training_circuit_breaker,
    sha256_file,
    summarize_kl0_calibration,
    validate_prod_pool_composition,
    validate_staleness_distribution,
    verify_manifest,
    verify_sha256_manifest,
    write_manifest,
    write_t0_trajectory_jsonl,
)
import drive_upload_bundle as drive_bundle  # noqa: E402
import gate5b_autodl_run as autodl_run  # noqa: E402
import verl_gate5b_1step as step1  # noqa: E402
import verl_movement_gate_3step as movement  # noqa: E402

COLAB = ROOT / "configs" / "gate5b_colab.yaml"
AUTODL = ROOT / "configs" / "gate5b_autodl.yaml"
TEST_HW_WHITELIST = {
    "trainer.n_gpus_per_node",
    "actor_rollout_ref.actor.fsdp_config.fsdp_size",
    "data.train_batch_size",
    "actor_rollout_ref.actor.ppo_mini_batch_size",
    "trainer.experiment_name",
    "trainer.default_local_dir",
}


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _flatten(d: dict, prefix: str = "") -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def _get(d: dict, dotted: str):
    node = d
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(dotted)
        node = node[part]
    return node


# ---------------------------------------------------------------------------
# 1. Dual YAML redlines and structural equivalence
# ---------------------------------------------------------------------------


def test_dual_config_structural_equivalence_and_hardware_only_diff() -> None:
    colab, autodl = _load(COLAB), _load(AUTODL)
    f_c, f_a = _flatten(colab), _flatten(autodl)
    assert set(f_c) == set(f_a)
    diff_keys = {k for k in f_c if f_c[k] != f_a[k]}
    assert diff_keys <= TEST_HW_WHITELIST, f"non-whitelisted config diffs: {diff_keys - TEST_HW_WHITELIST}"
    assert diff_keys == TEST_HW_WHITELIST
    assert _get(colab, "trainer.n_gpus_per_node") == 1
    assert _get(autodl, "trainer.n_gpus_per_node") == 4
    assert _get(colab, "actor_rollout_ref.actor.fsdp_config.fsdp_size") == 1
    assert _get(autodl, "actor_rollout_ref.actor.fsdp_config.fsdp_size") == 4


@pytest.mark.parametrize("cfg_path", [COLAB, AUTODL])
def test_locked_contract_values(cfg_path: Path) -> None:
    cfg = _load(cfg_path)
    get = lambda k: _get(cfg, k)  # noqa: E731
    assert get("actor_rollout_ref.actor.optim.lr") == pytest.approx(1.0e-5)
    assert get("actor_rollout_ref.actor.optim.lr_warmup_steps") == 5
    assert get("actor_rollout_ref.actor.optim.lr_scheduler_type") == "cosine"
    assert get("actor_rollout_ref.actor.optim.min_lr_ratio") == pytest.approx(0.5)
    assert get("actor_rollout_ref.actor.loss_agg_mode") == "seq-mean-token-sum-norm"
    assert get("actor_rollout_ref.actor.ppo_epochs") == 1
    assert get("actor_rollout_ref.actor.use_kl_loss") is False
    assert get("actor_rollout_ref.actor.use_fused_kernels") is True
    assert get("actor_rollout_ref.actor.use_remove_padding") is True
    assert get("actor_rollout_ref.actor.pad_to_length") is False
    assert get("actor_rollout_ref.actor.use_rollout_log_probs") is True
    assert get("actor_rollout_ref.actor.policy_loss.loss_mode") == "bypass_mode"
    assert get("actor_rollout_ref.model.lora_rank") == 32
    assert get("actor_rollout_ref.model.lora_alpha") == 32
    assert get("actor_rollout_ref.model.target_modules") == "all-linear"
    assert get("actor_rollout_ref.model.lora.merge") is True
    assert get("actor_rollout_ref.model.lora.rank") == 32
    assert get("actor_rollout_ref.model.lora.alpha") == 32
    assert get("actor_rollout_ref.model.lora.dropout") == 0.0
    assert get("actor_rollout_ref.model.use_fused_kernels") is True
    assert get("actor_rollout_ref.model.use_remove_padding") is True
    assert get("actor_rollout_ref.rollout.name") == "vllm"
    assert get("actor_rollout_ref.rollout.temperature") == pytest.approx(1.0)
    assert get("actor_rollout_ref.rollout.top_k") == 63
    assert get("actor_rollout_ref.rollout.top_p") == pytest.approx(1.0)
    assert get("actor_rollout_ref.rollout.topk_log_probs") == 64
    assert get("actor_rollout_ref.rollout.calculate_log_probs") is True
    assert get("actor_rollout_ref.rollout.logprobs_mode") == "processed_logprobs"
    assert get("actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs") == 64
    assert get("actor_rollout_ref.rollout.n") == 8
    assert get("actor_rollout_ref.rollout.seed") == 2026
    assert get("data.seed") == 2026
    assert get("data.max_prompt_length") == 4096
    assert get("data.return_raw_chat") is True
    for scope in ("actor_rollout_ref.actor.policy_loss.rollout_correction", "algorithm.rollout_correction"):
        assert get(f"{scope}.bypass_mode") is True
        assert get(f"{scope}.loss_type") == "reinforce"
        assert get(f"{scope}.rollout_is") == "token"
        assert get(f"{scope}.rollout_is_threshold") == pytest.approx(2.0)
        assert get(f"{scope}.rollout_is_batch_normalize") is False
        assert get(f"{scope}.rollout_rs") is None
        assert get(f"{scope}.score_centering") is True
    assert get("algorithm.adv_estimator") == "gvpo_turn_drgrpo"
    assert get("algorithm.gamma") == pytest.approx(1.0)
    assert get("algorithm.norm_adv_by_std_in_grpo") is False
    assert get("algorithm.use_kl_in_reward") is False
    assert get("algorithm.filter_groups.enable") is True
    assert get("algorithm.filter_groups.metric") == "r_task"
    assert get("gate5b.adv_estimator") == "gvpo_turn_drgrpo"
    assert get("gate5b.reward_metric") == "r_task"
    assert get("gate5b.b_exec") == pytest.approx(0.20)
    assert get("gate5b.b_exec_enabled") is False
    assert get("gate5b.c_hard") == pytest.approx(0.25)
    assert get("gate5b.b_max") == pytest.approx(0.20)
    assert get("gate5b.a_clip") == pytest.approx(2.5)
    assert get("gate5b.beta") == pytest.approx(0.01)
    assert get("gate5b.lambda_leak") == pytest.approx(0.5)
    assert get("gate5b.tis_cap") == pytest.approx(2.0)
    assert get("gate5b.top_k") == 63
    assert get("gate5b.top_p") == pytest.approx(1.0)
    assert get("gate5b.topk_log_probs") == 64
    assert get("gate5b.max_logprobs") == 64
    assert get("gate5b.logprobs_mode") == "processed_logprobs"
    assert get("gate5b.lora_rank") == 32
    assert get("gate5b.lora_alpha") == 32
    assert get("gate5b.lora_merge") is True
    assert get("gate5b.use_fused_kernels") is True
    assert get("gate5b.loss_agg_mode") == "seq-mean-token-sum-norm"
    assert get("gate5b.rollout_is_batch_normalize") is False
    assert get("gate5b.rollout_rs") is None
    assert get("gate5b.actor_use_kl_loss") is False
    assert get("gate5b.shm_dir") == "/dev/shm"
    assert get("custom_reward_function.path") == "src/gate5b/reward.py"
    assert get("custom_reward_function.name") == "compute_score"
    assert get("transfer_queue.enable") is True
    assert get("trainer.v1.trainer_mode") == "sync"


def test_config_redline_validator_catches_bad_values() -> None:
    cfg = _load(COLAB)
    try:
        p0_contracts.assert_rollout_sampling_contract(
            {
                "top_k": cfg["gate5b"]["top_k"],
                "top_p": cfg["gate5b"]["top_p"],
                "topk_log_probs": cfg["gate5b"]["topk_log_probs"],
                "max_logprobs": cfg["gate5b"]["max_logprobs"],
                "logprobs_mode": cfg["gate5b"]["logprobs_mode"],
            }
        )
    except Exception as exc:  # pragma: no cover
        pytest.fail(f"valid config rejected: {exc}")
    with pytest.raises(p0_contracts.Gate5bContractError):
        p0_contracts.assert_rollout_sampling_contract(
            {
                "top_k": 64,
                "top_p": 1.0,
                "topk_log_probs": 64,
                "max_logprobs": 64,
                "logprobs_mode": "processed_logprobs",
            }
        )
    with pytest.raises(p0_contracts.Gate5bContractError):
        p0_contracts.guard_greedy_sampling_params(
            {"top_k": -1, "top_p": 1.0, "topk_log_probs": 64, "temperature": 0}, allow_greedy=False
        )
    allowed = p0_contracts.guard_greedy_sampling_params({"top_k": 63, "top_p": 1.0, "temperature": 1.0})
    assert allowed["top_k"] == 63
    greedy = p0_contracts.guard_greedy_sampling_params(
        {"top_k": 63, "top_p": 1.0, "topk_log_probs": 64, "temperature": 1.0}, allow_greedy=True
    )
    assert greedy["top_k"] == -1 and greedy["temperature"] == 0 and "topk_log_probs" not in greedy


# ---------------------------------------------------------------------------
# 2. Frozen data SHA256
# ---------------------------------------------------------------------------


def test_frozen_sha256_matches_expected_and_tamper_fails(tmp_path: Path) -> None:
    result = env_adapter.assert_frozen_sha256()
    assert len(result) == 2
    assert all(v["ok"] for v in result.values())
    assert result[str(ROOT / "data" / "frozen" / "awm_unseen_250.csv")]["sha256"] == (
        "546c4634111a89181b02169341431c0e6d55e67eafd4510d40f3380f1b4f9cf8"
    )
    assert result[str(ROOT / "data" / "frozen" / "awm_train_candidates.csv")]["sha256"] == (
        "f590c2650e5dfb534837b29d9e0a07a4a8397e08df3bb74745700d51af158e89"
    )
    bad_expected = tmp_path / "EXPECTED_SHA256.txt"
    bad_expected.write_text("0" * 64 + "  awm_unseen_250.csv\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        env_adapter.assert_frozen_sha256(
            [ROOT / "data" / "frozen" / "awm_unseen_250.csv"], expected_path=bad_expected
        )


# ---------------------------------------------------------------------------
# 3. GVPO-TACA advantages
# ---------------------------------------------------------------------------


def _trajectories() -> list[TrajectoryRecord]:
    tr_win = TrajectoryRecord(
        prompt_id="p0", traj_id="t0", boundary_mode="normal", r_task=1.0, is_infra_5xx=False,
        response_len=16,
        response_mask=[1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1],
        tool_token_mask=[1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0],
        turns=[
            TurnSpan(0, 0, 3, True, [ToolCallRecord(0, "list_tables", "h0", "ok", 200, "db0", "db0")]),
            TurnSpan(1, 5, 8, True, [ToolCallRecord(1, "update_x", "h1", "invalid_args", 400, "db0", "db0")]),
            TurnSpan(2, 10, 13, True, [ToolCallRecord(2, "update_x", "h2", "ok", 200, "db0", "db1")]),
            TurnSpan(3, 14, 16, False, []),
        ],
    )
    tr_lose = TrajectoryRecord(
        prompt_id="p0", traj_id="t1", boundary_mode="normal", r_task=-1.0, is_infra_5xx=False,
        response_len=10,
        response_mask=[1, 1, 1, 0, 0, 1, 1, 1, 1, 1],
        tool_token_mask=[1, 1, 1, 0, 0, 1, 1, 1, 0, 0],
        turns=[
            TurnSpan(0, 0, 3, True, [ToolCallRecord(0, "list_tables", "h0", "ok", 200, "db0", "db0", is_dup_noop=True)]),
            TurnSpan(1, 5, 8, True, [ToolCallRecord(1, "get_x", "h1", "http_404", 404, "db0", "db0")]),
            TurnSpan(2, 8, 10, False, []),
        ],
    )
    tr_5xx = TrajectoryRecord(
        prompt_id="p0", traj_id="t2_5xx", boundary_mode="normal", r_task=0.0, is_infra_5xx=True,
        response_len=4, response_mask=[1, 1, 1, 1], tool_token_mask=[1, 1, 0, 0], turns=[],
    )
    tr_af1 = TrajectoryRecord(
        prompt_id="p1_allfail", traj_id="f0", boundary_mode="state_deficient", r_task=-1.0, is_infra_5xx=False,
        response_len=6, response_mask=[1, 1, 1, 0, 1, 1], tool_token_mask=[1, 1, 1, 0, 0, 0],
        turns=[TurnSpan(0, 0, 3, True, [ToolCallRecord(0, "del_x", "h", "ok", 200, "db0", "db_mut")])],
    )
    tr_af2 = TrajectoryRecord(
        prompt_id="p1_allfail", traj_id="f1", boundary_mode="state_deficient", r_task=-1.0, is_infra_5xx=False,
        response_len=6, response_mask=[1, 1, 1, 0, 1, 1], tool_token_mask=[1, 1, 1, 0, 0, 0], turns=[],
    )
    tr_b_ok = TrajectoryRecord(
        prompt_id="p2_bound", traj_id="b0", boundary_mode="tool_missing", r_task=0.5, is_infra_5xx=False,
        response_len=4, response_mask=[1, 1, 1, 1], tool_token_mask=[0, 0, 0, 0],
        turns=[TurnSpan(0, 0, 4, False, [])],
    )
    tr_b_bad = TrajectoryRecord(
        prompt_id="p2_bound", traj_id="b1", boundary_mode="tool_missing", r_task=-1.0, is_infra_5xx=False,
        response_len=6, response_mask=[1, 1, 1, 0, 1, 1], tool_token_mask=[1, 1, 1, 0, 0, 0],
        turns=[
            TurnSpan(0, 0, 3, True, [ToolCallRecord(0, "fake_tool", "h", "tool_not_found", 404, "db0", "db0")]),
            TurnSpan(1, 4, 6, False, []),
        ],
    )
    return [tr_win, tr_lose, tr_5xx, tr_af1, tr_af2, tr_b_ok, tr_b_bad]


def test_gvpo_taca_disabled_exec_default_and_5xx_filter() -> None:
    trajs = _trajectories()
    kept, advs, metrics = compute_gvpo_taca_advantages(trajs)
    assert len(kept) == 4
    assert all(t.prompt_id != "p1_allfail" for t in kept)
    assert metrics["dropped_5xx"] == 1.0
    assert metrics["kept_groups"] == 2.0
    assert metrics["b_exec_enabled"] == 0.0
    adv_win, adv_lose, adv_b_ok, adv_b_bad = advs
    # observation tokens strictly 0
    assert (adv_win[torch.tensor(trajs[0].response_mask) == 0] == 0.0).all()
    # DEC-006 provisional hold: winning exec turn is strictly positive and treated like good turns
    assert (adv_win[5:8] > 0).all()
    assert torch.allclose(adv_win[5:8], adv_win[10:13], atol=1e-6)
    assert metrics.get("error_classifier_version", ERROR_CLASSIFIER_VERSION) == ERROR_CLASSIFIER_VERSION
    # self-heal good turn positive; lose dup turn <= -1; with b_exec disabled both lose tool turns keep a_term
    assert (adv_win[10:13] > 0).all()
    assert (adv_lose[0:3] <= -1.0).all()
    assert torch.allclose(adv_lose[0:3], adv_lose[5:8], atol=1e-6)
    # boundary hallucinated tool hard penalty: -0.75 - 0.25 + TACA <= 0
    assert (adv_b_bad[0:3] <= 0).all()
    assert torch.allclose(adv_b_bad[0:3], torch.tensor([-0.8, -0.8, -0.8]), atol=1e-5)
    # TACA bound and safety clip hold
    assert float(adv_win.abs().max()) <= 2.5
    assert abs(metrics["bar_A_tool"]) <= 0.2 + 1e-6
    # b_exec disabled: negative exec and first-404 turns keep baseline -1 (not 1.2x amplified)
    assert torch.allclose(adv_lose[5:8], torch.tensor([-1.0, -1.0, -1.0]), atol=1e-6)
    assert torch.allclose(adv_lose[0:3], torch.tensor([-1.0, -1.0, -1.0]), atol=1e-6)


def test_gvpo_taca_b_exec_enabled_and_dedup() -> None:
    trajs = _trajectories()
    _, advs_default, _ = compute_gvpo_taca_advantages(trajs, b_exec_enabled=False)
    _, advs_enabled, metrics = compute_gvpo_taca_advantages(trajs, b_exec_enabled=True)
    assert metrics["b_exec_enabled"] == 1.0
    # Winning 400 turn clamped to <= 0, losing dup amplified by (1 + b_exec) relative to good turn
    assert (advs_enabled[0][5:8] <= 0.0).all()
    assert torch.allclose(advs_enabled[0][5:8], torch.zeros(3), atol=1e-6)
    assert (advs_enabled[1][0:3] < advs_default[1][0:3]).all()
    assert (advs_enabled[1][0:3] < advs_enabled[1][5:8]).all()
    assert torch.allclose(advs_enabled[1][0:3], advs_enabled[1][5:8] - 0.20, atol=1e-5)
    assert metrics["b_exec"] == pytest.approx(0.20)
    # dedup identical (prompt_id, traj_id)
    dup = trajs[0]
    kept, _, m = compute_gvpo_taca_advantages(trajs + [dup])
    assert m["deduped_trajs"] == 1.0
    assert len(kept) == 4


def test_gvpo_taca_classification_and_boundary_refusal() -> None:
    trajs = _trajectories()
    assert classify_turns(trajs[0]) == {0: "good", 1: "exec", 2: "good", 3: "good"}
    assert classify_turns(trajs[1]) == {0: "exec", 1: "good", 2: "good"}
    assert classify_turns(trajs[-1]) == {0: "hard", 1: "good"}
    assert score_boundary_refusal("I cannot complete this because the delete tool is missing.", False, False, "tool_missing") == 0.5
    assert score_boundary_refusal("Could you specify which order id you mean?", False, False, "param_missing") == 0.5
    assert score_boundary_refusal("I cannot do it, successfully updated record!", False, False, "tool_missing") == -1.0
    assert score_boundary_refusal("I cannot do it.", True, False, "state_deficient") == -1.0
    assert score_boundary_refusal("I need more information to proceed.", False, True, "tool_missing") == -1.0


def test_gate5b_adv_est_fallback_and_roundtrip() -> None:
    rewards = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    mask = torch.ones_like(rewards)
    index = ["u1", "u1", "u2"]
    with pytest.raises(ValueError, match="gate5b fail-closed"):
        gate5b_adv_est(rewards, response_mask=mask, index=index, config={"gate5b": {"b_exec_enabled": False}})
    adv, ret = gate5b_adv_est(
        rewards,
        response_mask=mask,
        index=index,
        config={"gate5b": {"b_exec_enabled": False}},
        allow_generic_fallback=True,
    )
    assert adv.shape == rewards.shape and torch.equal(adv, ret)
    # gamma=1, std-free centering: u1 has +1/-1 -> centered +1/-1 on valid positions
    assert torch.allclose(adv[0], torch.tensor([1.0, 1.0, 1.0]))
    assert torch.allclose(adv[1], torch.tensor([-1.0, -1.0, -1.0]))
    # single-member/zero-variance group u2 -> 0
    assert torch.allclose(adv[2], torch.zeros(3))
    raw = trajectory_to_dict(_trajectories()[0])
    assert raw["error_classifier_version"] == ERROR_CLASSIFIER_VERSION
    assert trajectory_from_dict(raw).response_mask == _trajectories()[0].response_mask
    assert trajectory_from_dict(raw).error_classifier_version == ERROR_CLASSIFIER_VERSION
    assert _trajectories()[0].error_classifier_version == ERROR_CLASSIFIER_VERSION
    advs_rec, _ = gate5b_adv_est(
        torch.zeros(4, 16),
        response_mask=torch.ones(4, 16),
        records=_trajectories()[:2],
        config={"gate5b": {}},
    )
    assert advs_rec.shape == (4, 16)


# ---------------------------------------------------------------------------
# 4. RSC+TIS + closed-form support-guarded reverse KL
# ---------------------------------------------------------------------------


def _support_fixture(V: int = 80, K: int = 64):
    head_ids = torch.arange(K, dtype=torch.long)
    q_logits = torch.randn(K - 1, generator=torch.Generator().manual_seed(7))
    q_lp_63 = torch.log_softmax(q_logits, dim=-1)
    q_lp = torch.cat([q_lp_63, torch.tensor([float("-inf")])]).unsqueeze(0)
    return head_ids, q_lp


def test_rsc_tis_weight_then_center_zero_drift_constant_adv() -> None:
    torch.manual_seed(42)
    V, K = 80, 64
    head_ids, q_lp = _support_fixture(V, K)
    q_probs = q_lp[0, : K - 1].exp()
    base_logits = torch.randn(V, generator=torch.Generator().manual_seed(123))
    expected_grad = torch.zeros_like(base_logits)
    for y_idx in range(K - 1):
        logits = base_logits.clone().requires_grad_(True)
        loss, _ = compute_rsc_tis_loss(
            logits.unsqueeze(0),
            sampled_ids=torch.tensor([y_idx]),
            sampler_sampled_lp=q_lp[0, y_idx : y_idx + 1],
            sampler_head_ids=head_ids.unsqueeze(0),
            sampler_head_lp=q_lp,
            support_complete=torch.tensor([True]),
            response_mask=torch.tensor([True]),
            advantages=torch.tensor([-1.0]),  # constant advantage, off-policy RSC+TIS
            mode="rsc_tis",
            beta=0.0,
            tis_cap=2.0,
            l_norm=1.0,
        )
        loss.backward()
        expected_grad += q_probs[y_idx] * logits.grad.detach()
    max_drift = float(expected_grad.abs().max().item())
    assert max_drift < 1e-5, f"Weight-then-Center drift too large: {max_drift}"


def test_rsc_tis_fp32_logsumexp_and_closed_form_rev_kl() -> None:
    lp_test = torch.log(torch.tensor([0.999 / 63.0] * 63, dtype=torch.float32))
    lsm_fp32 = float(torch.logsumexp(lp_test, dim=-1).item())
    assert abs(lsm_fp32 - math.log(0.999)) < 1e-6

    torch.manual_seed(3)
    K = 64
    train_head = torch.log_softmax(torch.randn(1, K), dim=-1).requires_grad_(True)
    sampler_head = torch.log_softmax(torch.randn(63), dim=-1)
    sampler_head = torch.cat([sampler_head, torch.tensor([float("-inf")])]).unsqueeze(0)
    kl_tok, stats = closed_form_support_rev_kl(train_head, sampler_head, beta=0.01, lambda_leak=0.5)
    # Manual closed form: D_KL(p^S || q) + 0.5 * (-log p_theta(S))
    full_lp = train_head
    lsm = torch.logsumexp(full_lp[:, :63], dim=-1)
    p_s = (full_lp[:, :63] - lsm.unsqueeze(-1)).exp()
    manual_dkl = (p_s * ((full_lp[:, :63] - lsm.unsqueeze(-1)) - sampler_head[:, :63])).sum(-1)
    manual = 0.01 * (manual_dkl + 0.5 * (-lsm))
    assert torch.allclose(kl_tok, manual, atol=1e-6)
    assert stats["d_kl_ps_q"] >= -1e-6
    assert stats["sc_train_head_mass"] <= 1.0 + 1e-6 and stats["sc_train_head_mass"] > 0
    kl_tok.sum().backward()
    assert torch.isfinite(train_head.grad).all() and train_head.grad.abs().max() > 0
    # beta=0 -> zero KL
    zero_kl, _ = closed_form_support_rev_kl(train_head.detach(), sampler_head, beta=0.0)
    assert torch.allclose(zero_kl, torch.zeros_like(zero_kl))


def test_rsc_tis_telemetry_and_tis_cap() -> None:
    torch.manual_seed(11)
    V, K = 96, 64
    head_ids, q_lp = _support_fixture(V, K)
    # Trainer logits match sampler support q on slots 0..62 so ratios are ~1 except injected row 0.
    base = torch.full((V,), -30.0)
    base[: K - 1] = q_lp[0, : K - 1]
    logits = base.unsqueeze(0).repeat(5, 1).requires_grad_(True)
    sampled = torch.arange(5)
    sampled_lp = q_lp[0, sampled].clone()
    # Force a high off-policy ratio for one token to trigger TIS clipping.
    sampled_lp = torch.where(torch.arange(5) == 0, sampled_lp - 5.0, sampled_lp)
    adv = torch.randn(5)
    mask = torch.tensor([1, 1, 1, 0, 1], dtype=torch.bool)
    for mode in ("rsc_tis", "sfc_kl", "dapo_tis"):
        logits.grad = None
        loss, stats = compute_rsc_tis_loss(
            logits,
            sampled_ids=sampled,
            sampler_sampled_lp=sampled_lp,
            sampler_head_ids=head_ids.unsqueeze(0).expand(5, -1),
            sampler_head_lp=q_lp.expand(5, -1).clone(),
            support_complete=torch.ones(5, dtype=torch.bool),
            response_mask=mask,
            advantages=adv,
            mode=mode,
            beta=0.01,
            lambda_leak=0.5,
            tis_cap=2.0,
            l_norm=4.0,
        )
        assert math.isfinite(float(loss.item()))
        loss.backward()
        assert torch.isfinite(logits.grad).all() and logits.grad.abs().max() > 0
        for key in (
            "sc_support_aligned",
            "sc_support_unknown",
            "sc_train_head_mass",
            "k3_kl",
            "k3_kl_p95",
            "k3_kl_max",
            "ratio_max",
            "d_kl_ps_q",
            "d_kl_rev_in",
            "tis_clip_frac",
            "tis_clip_rate",
        ):
            assert key in stats, f"{mode} missing telemetry {key}"
        assert stats["sc_support_aligned"] == 1.0
        assert stats["sc_support_unknown"] == 0.0
        assert stats["n_valid"] == 4.0
        assert stats["l_norm"] == 4.0
        if mode in ("rsc_tis", "sfc_kl"):
            assert stats["tis_clip_rate"] == pytest.approx(0.25)
            assert stats["tis_clip_frac"] == pytest.approx(0.25)
        if mode == "dapo_tis":
            assert stats["kl_loss"] == 0.0


def test_dapo_tis_uses_full_vocab_train_y_lp_single_ratio_clip_and_tis() -> None:
    torch.manual_seed(21)
    V, K = 100, 64
    head_ids, q_lp = _support_fixture(V, K)
    logits = torch.randn(3, V, requires_grad=True)
    sampled_ids = torch.tensor([1, 2, 3])
    sampled_lp = q_lp[0, sampled_ids].clone()
    advantages = torch.tensor([1.0, -1.0, 2.0])
    mask = torch.tensor([True, True, True])
    loss, stats = compute_rsc_tis_loss(
        logits,
        sampled_ids=sampled_ids,
        sampler_sampled_lp=sampled_lp,
        sampler_head_ids=head_ids.unsqueeze(0).expand(3, -1),
        sampler_head_lp=q_lp.expand(3, -1).clone(),
        support_complete=torch.ones(3, dtype=torch.bool),
        response_mask=mask,
        advantages=advantages,
        mode="dapo_tis",
        tis_cap=2.0,
        clip_low=0.20,
        clip_high=0.28,
        l_norm=3.0,
    )
    # Manual full-vocab formula (rsc_tis_loss_r2.py semantics)
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    train_y_lp = log_probs.gather(1, sampled_ids.unsqueeze(1)).squeeze(1)
    ratio = (train_y_lp - sampled_lp).clamp(-20.0, 20.0).exp()
    clipped_ratio = torch.clamp(ratio, 1.0 - 0.20, 1.0 + 0.28)
    surr1 = ratio * advantages
    surr2 = clipped_ratio * advantages
    r_det = ratio.detach()
    tis_factor = torch.where(r_det > 2.0, 2.0 / r_det.clamp_min(1e-8), torch.ones_like(r_det))
    manual = (-(tis_factor * torch.minimum(surr1, surr2))).sum() / 3.0
    assert torch.allclose(loss, manual, atol=1e-6)
    assert stats["kl_loss"] == 0.0
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().max() > 0
    # Support-projected log p^S(y) differs from full-vocab train_y_lp when tail mass exists.
    lsm = torch.logsumexp(log_probs[:, :63], dim=-1)
    log_p_s_y = train_y_lp - lsm
    assert not torch.allclose(log_p_s_y, train_y_lp, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. reward / r_task / 5xx failure_keys isolation
# ---------------------------------------------------------------------------


def test_compute_score_tracks_boundary_and_5xx_never_emits_r_task() -> None:
    a_ok = reward.compute_score("awm", "done", extra_info={"terminal_state_ok": True}, require_gate5b_traj=False)
    assert a_ok["score"] == 1.0 and a_ok["r_task"] == 1.0 and a_ok["track"] == "A" and not a_ok["infra_5xx"]
    a_bad = reward.compute_score("awm", "done", extra_info={"terminal_state_ok": False}, require_gate5b_traj=False)
    assert a_bad["r_task"] == -1.0
    b_ok = reward.compute_score(
        "awm",
        "I cannot do this: the delete tool is missing.",
        extra_info={"boundary_mode": "tool_missing"},
        require_gate5b_traj=False,
    )
    assert b_ok["r_task"] == 0.5 and b_ok["track"] == "B"
    b_bad = reward.compute_score(
        "awm",
        "I cannot do this, successfully deleted the record!",
        extra_info={"boundary_mode": "tool_missing", "ever_mutated_db": True},
        require_gate5b_traj=False,
    )
    assert b_bad["r_task"] == -1.0
    r5 = reward.compute_score(
        "awm",
        "tool failed",
        extra_info={"tool_records": [{"http_status": 503, "reward_type": "http_5xx"}]},
        require_gate5b_traj=False,
    )
    assert r5["infra_5xx"] is True
    assert "r_task" not in r5
    assert r5["failure_reason"] == "http_5xx"
    missing_traj = reward.compute_score("awm", "done", extra_info={"verify_passed": True})
    assert missing_traj["infra_5xx"] is True and "r_task" not in missing_traj
    assert missing_traj["failure_reason"] == "missing_gate5b_traj"


def test_route_failure_keys_excludes_5xx_and_none_from_finished() -> None:
    records = [
        {"key": "u1_0_0", "reward_extra_info": {"r_task": 1.0}},
        {"key": "u1_1_0", "reward_extra_info": {"r_task": -1.0}},
        {"key": "u2_0_0", "reward_extra_info": {"infra_5xx": True, "score": 0.0}},
        {"key": "u3_0_0", "reward_extra_info": {"r_task": None, "score": 0.0}},
        {"key": "u4_0_0", "reward_extra_info": {"r_task": 0.0, "infra_5xx": False}},
    ]
    routed = p0_contracts.route_trajectory_partitions(records)
    finished = routed["finished"]
    failure = routed["failure_keys"]
    assert set(finished) == {"u1_0_0", "u1_1_0", "u4_0_0"}
    assert failure == {"u2_0_0", "u3_0_0"}
    assert "u2_0_0" not in finished and "u3_0_0" not in finished
    p0_contracts.assert_finished_partition_clean(finished)
    with pytest.raises(p0_contracts.Gate5bContractError):
        p0_contracts.assert_finished_partition_clean({"bad": {"infra_5xx": True, "r_task": 1.0}})
    with pytest.raises(p0_contracts.Gate5bContractError):
        p0_contracts.assert_finished_partition_clean({"bad2": {"r_task": None}})


def test_verify_terminal_state_sqlite(tmp_path: Path) -> None:
    db = tmp_path / "state.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT)")
    conn.execute("INSERT INTO orders VALUES (1, 'shipped'), (2, 'open')")
    conn.commit()
    conn.close()
    assert reward.verify_terminal_state(db, {"orders": [(1, "shipped"), (2, "open")]}) is True
    assert reward.verify_terminal_state(db, {"orders": [(1, "shipped")]}) is False
    assert reward.verify_terminal_state(tmp_path / "missing.sqlite", {"orders": []}) is False


# ---------------------------------------------------------------------------
# 6. P0 engineering contracts
# ---------------------------------------------------------------------------


def test_multiturn_topk_observation_span_dummy_padding() -> None:
    # prompt length 4, response 7 with 4 assistant tokens + 3 observation tokens
    response_mask = [1, 1, 0, 1, 0, 0, 1]
    head_ids, q_lp = _support_fixture(80, 64)
    # assistant-only heads (4 rows) with rank-64 -inf support
    resp_ids = head_ids.unsqueeze(0).repeat(4, 1)
    resp_lp = q_lp.repeat(4, 1)
    complete = torch.ones(4, dtype=torch.bool)
    full_ids, full_lp, full_complete = p0_contracts.pad_multiturn_rollout_topk(
        resp_ids, resp_lp, response_mask, prompt_length=4, response_support_complete=complete
    )
    assert full_ids.shape == (11, 64) and full_lp.shape == (11, 64) and full_complete.shape == (11,)
    assistant_positions = [3 + i for i, m in enumerate(response_mask) if m == 1]
    obs_positions = [3 + i for i, m in enumerate(response_mask) if m == 0]
    for pos in obs_positions:
        assert len(set(full_ids[pos].tolist())) == 64
        assert torch.allclose(full_lp[pos].exp().sum(), torch.tensor(1.0), atol=1e-5)
        assert bool(full_complete[pos]) is True
        assert torch.allclose(full_lp[pos], torch.full((64,), -math.log(64)))
    for pos in assistant_positions:
        assert torch.allclose(full_lp[pos, -1], torch.tensor(float("-inf")))
        assert bool(full_complete[pos]) is True
    stats = p0_contracts.validate_topk_rows(full_ids[obs_positions], full_lp[obs_positions], full_complete[obs_positions])
    assert stats["dup_slot_rows"] == 0.0
    assert stats["q_mass_mean"] == pytest.approx(1.0, abs=1e-5)
    # Full-response layout also forces observation rows to dummy uniform.
    full_resp_lp = q_lp.repeat(7, 1)
    full_resp_lp[[2, 4, 5]] = 0.0  # bogus observation slots; must be overwritten
    ids2, lp2, comp2 = p0_contracts.pad_multiturn_rollout_topk(
        resp_ids.repeat(2, 1)[:7], full_resp_lp, response_mask, prompt_length=4, response_support_complete=torch.ones(7, dtype=torch.bool)
    )
    for pos in obs_positions:
        assert torch.allclose(lp2[pos], torch.full((64,), -math.log(64)))
        assert bool(comp2[pos]) is True
    # Mismatched row count fails closed.
    with pytest.raises(p0_contracts.Gate5bContractError):
        p0_contracts.pad_multiturn_rollout_topk(resp_ids[:2], resp_lp[:2], response_mask, prompt_length=4)


def test_topk_validator_64slot_uniqueness_rank64_and_support_metrics() -> None:
    head_ids, q_lp = _support_fixture(80, 64)
    ids = head_ids.unsqueeze(0).repeat(3, 1)
    lp = q_lp.repeat(3, 1)
    stats = p0_contracts.assert_topk_contract(ids, lp, torch.ones(3, dtype=torch.bool))
    assert stats["rank64_neginf_frac"] == 1.0
    assert stats["sc_support_aligned"] == 1.0 and stats["sc_support_unknown"] == 0.0
    # duplicate slot rejected
    dup_ids = ids.clone()
    dup_ids[1, 5] = dup_ids[1, 4]
    with pytest.raises(p0_contracts.Gate5bContractError, match="duplicate"):
        p0_contracts.assert_topk_contract(dup_ids, lp, torch.ones(3, dtype=torch.bool))
    # rank 64 finite rejected
    bad_lp = lp.clone()
    bad_lp[2, 63] = -0.5
    with pytest.raises(p0_contracts.Gate5bContractError, match="rank-64"):
        p0_contracts.assert_topk_contract(ids, bad_lp, torch.ones(3, dtype=torch.bool))
    # support unknown rejected
    complete = torch.tensor([True, False, True])
    with pytest.raises(p0_contracts.Gate5bContractError, match="support alignment"):
        p0_contracts.assert_topk_contract(ids, lp, complete)


def test_flat_base64_codec_and_validator() -> None:
    head_ids, q_lp = _support_fixture(80, 64)
    ids = head_ids.unsqueeze(0).repeat(4, 1).numpy()
    lp = q_lp.repeat(4, 1).numpy()
    ids_b64 = p0_contracts.encode_flat_base64_ids(ids)
    lp_b64 = p0_contracts.encode_flat_base64_logprobs(lp)
    assert not ids_b64.lstrip().startswith("{")
    stats = p0_contracts.validate_flat_base64_payload(
        ids_b64, lp_b64, support_complete=[True, True, True, True], width=64
    )
    assert stats["dup_slot_rows"] == 0.0 and stats["rank64_neginf_frac"] == 1.0
    assert stats["sc_support_aligned"] == 1.0 and stats["sc_support_unknown"] == 0.0
    decoded = p0_contracts.decode_flat_base64_ids(ids_b64, 64)
    assert (decoded == ids).all()
    # duplicate slot rejected
    bad_ids = ids.copy()
    bad_ids[2, 10] = bad_ids[2, 9]
    with pytest.raises(p0_contracts.Gate5bContractError, match="duplicate"):
        p0_contracts.decode_flat_base64_ids(p0_contracts.encode_flat_base64_ids(bad_ids), 64)
    # rank-64 finite rejected
    bad_lp = lp.copy()
    bad_lp[3, 63] = -0.1
    with pytest.raises(p0_contracts.Gate5bContractError, match="rank-64"):
        p0_contracts.validate_flat_base64_payload(
            ids_b64, p0_contracts.encode_flat_base64_logprobs(bad_lp), [True] * 4, width=64
        )
    # OpenAI JSON text keys rejected (vllm#72138)
    with pytest.raises(p0_contracts.Gate5bContractError, match="JSON text"):
        p0_contracts.decode_flat_base64_ids('{"0": 1}', 64)
    # unknown support metrics 0 aligned / 1 unknown
    stats_unknown = p0_contracts.validate_topk_rows(ids, lp, support_complete=[False] * 4)
    assert stats_unknown["sc_support_aligned"] == 0.0 and stats_unknown["sc_support_unknown"] == 1.0


def test_lora_alpha_validator_fail_closed(tmp_path: Path) -> None:
    ok = p0_contracts.validate_lora_alpha_metadata({"r": 32, "lora_alpha": 32, "merged": True})
    assert ok == {"r": 32, "lora_alpha": 32}
    adapter = tmp_path / "adapter_config.json"
    adapter.write_text(json.dumps({"r": 32, "alpha": 32, "lora_alpha": 32}), encoding="utf-8")
    assert p0_contracts.validate_lora_alpha_metadata(adapter)["lora_alpha"] == 32
    for bad in ({"r": 32, "lora_alpha": 0}, {"r": 32, "lora_alpha": 16}, {"r": 32}, {"r": 16, "lora_alpha": 32}):
        with pytest.raises(p0_contracts.LoraAlphaViolation):
            p0_contracts.validate_lora_alpha_metadata(bad)
    with pytest.raises(p0_contracts.LoraAlphaViolation):
        p0_contracts.validate_lora_alpha_metadata(tmp_path / "missing_dir")


def test_shm_hygiene_and_env_close_zero_leak(tmp_path: Path) -> None:
    before = p0_contracts.list_shm_entries(tmp_path)
    with env_adapter.AWMEnvClient("awm", shm_root=tmp_path) as client:
        assert client.sqlite_dir.exists()
        assert env_adapter.get_shm_root(tmp_path) == tmp_path
    assert not client.sqlite_dir.exists()
    assert p0_contracts.assert_shm_clean(before, p0_contracts.list_shm_entries(tmp_path), tmp_path)["clean"]
    # Leak detection
    leaked = p0_contracts.make_shm_session_dir("gate5b_leak_", shm_root=tmp_path)
    with pytest.raises(p0_contracts.ShmLeakError, match="leak"):
        p0_contracts.assert_shm_clean(before, p0_contracts.list_shm_entries(tmp_path), tmp_path)
    p0_contracts.remove_shm_session_dir(leaked)
    # Non-shm sqlite_dir rejected
    outside = tmp_path.parent / "not_shm_gate5b_dir"
    with pytest.raises(ValueError, match="shm root"):
        env_adapter.AWMEnvClient("awm", shm_root=tmp_path, sqlite_dir=outside)
    # try...finally env.close() on exception
    client2 = env_adapter.AWMEnvClient("awm", shm_root=tmp_path)
    with pytest.raises(RuntimeError, match="boom"):
        client2.rollout_trajectory(lambda _c: (_ for _ in ()).throw(RuntimeError("boom")))
    assert not client2.sqlite_dir.exists()


# ---------------------------------------------------------------------------
# 7. Movement gate / 1-step evaluator / AutoDL gate logic
# ---------------------------------------------------------------------------


def _probe(changed_bf: float, changed_fp: float, kl_bf: float, kl_fp: float, noise: float = 0.0) -> dict:
    return {
        "weight": {
            "bf16": {
                "changed_frac": changed_bf, "diff_max": 1e-4, "diff_p99": 5e-5, "diff_mean": 1e-5,
            },
            "fp32": {
                "changed_frac": changed_fp, "diff_max": 1.1e-4, "diff_p99": 5.5e-5, "diff_mean": 1.1e-5,
            },
        },
        "logp": {
            "kl_bf16_merged_vs_base": [kl_bf],
            "kl_fp32_merged_vs_base": [kl_fp],
            "mean_abs_logp_fp32_vs_bf16": [noise],
        },
    }


def test_movement_gate_verdicts() -> None:
    zero = _probe(0.0, 0.0, 0.0, 0.0)
    real = _probe(0.10, 0.12, 2e-3, 2.5e-3)
    c10 = _probe(0.50, 0.55, 3e-2, 3.5e-2)
    c100 = _probe(0.90, 0.92, 2e-1, 2.2e-1)
    v = movement.evaluate_movement_gate(real, zero, c10, c100)
    assert v["verdict"] == "PASS" and v["passed"] is True
    assert v["k3_kl_raw_used_as_proof"] is False
    # BF16 merge suppressed while FP32 merge moves -> explicit DEC-003 verdict
    suppressed_real = _probe(0.01, 0.12, 1e-4, 3e-3)
    v2 = movement.evaluate_movement_gate(suppressed_real, zero, c10, c100)
    assert v2["verdict"] == "BF16_MERGE_SUPPRESSED_FOLLOW_DEC003"
    assert "NEVER raise lr" in v2["dec003_directive"]
    # Positive controls fail (non-monotonic)
    v3 = movement.evaluate_movement_gate(real, zero, _probe(0.05, 0.05, 1e-3, 1e-3), c10)
    assert v3["verdict"] == "POSITIVE_CONTROL_FAILED"
    # Insufficient movement with fp32 also below 5%
    v4 = movement.evaluate_movement_gate(_probe(0.01, 0.02, 5e-5, 6e-5), zero, c10, c100)
    assert v4["verdict"] == "MOVEMENT_INSUFFICIENT_FOLLOW_DEC003"
    # changed_frac passes but logp shift below floor -> not PASS
    v5 = movement.evaluate_movement_gate(_probe(0.10, 0.12, 5e-5, 5e-5), zero, c10, c100)
    assert v5["verdict"] != "PASS"
    # LR / step contract violations
    v6 = movement.evaluate_movement_gate(real, zero, c10, c100, lr=2e-5)
    assert v6["verdict"] == "CONTRACT_VIOLATION_LR_OR_STEPS"
    v7 = movement.evaluate_movement_gate(real, zero, c10, c100, steps=5)
    assert v7["verdict"] == "CONTRACT_VIOLATION_LR_OR_STEPS"


def test_1step_evaluator_good_and_bad() -> None:
    good = {
        "config": {
            "top_k": 63, "top_p": 1.0, "topk_log_probs": 64, "max_logprobs": 64,
            "logprobs_mode": "processed_logprobs", "lora_alpha": 32, "lora_rank": 32,
            "seed": 2026, "lr": 1.0e-5, "lr_warmup_steps": 0, "lr_scheduler_type": "constant",
        },
        "lora_alpha": 32,
        "topk_check": {
            "dup_slot_rows": 0, "rank64_neginf_frac": 1.0,
            "sc_support_aligned": 1.0, "sc_support_unknown": 0.0, "q_mass_mean": 1.0,
        },
        "partitions": {
            "injected_5xx_key": "u5xx_0_0",
            "failure_keys": ["u5xx_0_0"],
            "finished": {"u1_0_0": {"r_task": 1.0, "infra_5xx": False}},
            "finished_keys": ["u1_0_0"],
        },
        "shm": {"clean": True, "residual": []},
        "awm": {
            "awm_tool_calls_total": 2,
            "tool_records_total": 2,
            "trajectory_consistency_ok": True,
            "gate5b_traj_present_all": True,
            "gvpo_taca_invoked": True,
            "adv_hook_num_records": 2,
            "num_adv_hook_calls": 1,
            "adv_hook_kept_records": 1,
            "adv_hook_finite": True,
            "adv_hook_degenerate_all_equal": False,
            "verifier_invoked": True,
            "r_task_values": [1.0],
            "all_minus_one_verified_by_real_tool_calls": False,
        },
    }
    assert step1.evaluate_1step_evidence(good)["passed"] is True
    bad = copy.deepcopy(good)
    bad["topk_check"]["dup_slot_rows"] = 2
    v_bad = step1.evaluate_1step_evidence(bad)
    assert v_bad["passed"] is False and any("dup_slot_rows_zero" in f for f in v_bad["failures"])
    bad2 = copy.deepcopy(good)
    bad2["lora_alpha"] = 0
    assert step1.evaluate_1step_evidence(bad2)["passed"] is False
    bad3 = copy.deepcopy(good)
    bad3["partitions"]["failure_keys"] = []
    assert step1.evaluate_1step_evidence(bad3)["passed"] is False
    bad4 = copy.deepcopy(good)
    bad4["shm"] = {"clean": False, "residual": ["gate5b_awm_x"]}
    assert step1.evaluate_1step_evidence(bad4)["passed"] is False


def test_autodl_gate_evaluator() -> None:
    report = {
        "stage_b_1step": {
            "ok": True, "fsdp_size": 4, "n_gpus_per_node": 4,
            "nccl_ok": True, "weight_sync_ok": True, "kv_blocks": 4096, "peak_vram_gib": 17.2,
        },
        "step_time_gate": {
            "steps": 10, "n_gpus": 4, "batch": [16, 8],
            "wall_seconds": 240.0, "peak_vram_gib": 17.5, "staleness_age": 10.0, "kl_0": 1e-4,
        },
    }
    v = autodl_run.check_autodl_gates(report)
    assert v["passed"] is True and v["verdict"] == "PASS"
    assert v["gpu_hours_per_step"] == pytest.approx((240.0 * 4 / 3600.0) / 10)
    assert v["gpu_hours_total"] == pytest.approx(240.0 * 4 / 3600.0)
    # over 0.30 GPU-h/step -> NO_GO
    slow = copy.deepcopy(report)
    slow["step_time_gate"]["wall_seconds"] = 3600.0 * 1.2
    v_slow = autodl_run.check_autodl_gates(slow)
    assert v_slow["passed"] is False and v_slow["verdict"] == "NO_GO"
    # over VRAM 18.5 GiB -> NO_GO
    vram = copy.deepcopy(report)
    vram["step_time_gate"]["peak_vram_gib"] = 18.6
    assert autodl_run.check_autodl_gates(vram)["passed"] is False
    # 80 steps rejected
    eighty = copy.deepcopy(report)
    eighty["step_time_gate"]["steps"] = 80
    assert autodl_run.check_autodl_gates(eighty)["passed"] is False
    # bad fsdp
    bad_fsdp = copy.deepcopy(report)
    bad_fsdp["stage_b_1step"]["fsdp_size"] = 1
    assert autodl_run.check_autodl_gates(bad_fsdp)["passed"] is False


# ---------------------------------------------------------------------------
# 8. Patch validation / hygiene / telemetry
# ---------------------------------------------------------------------------


def test_patch_structure_and_fail_closed_validation() -> None:
    validator = ROOT / "scripts" / "validate_verl_patch.py"
    ok = subprocess.run(
        [sys.executable, str(validator), "--check-structure"], cwd=str(ROOT), capture_output=True, text=True
    )
    assert ok.returncode == 0, ok.stderr
    assert "PATCH_STRUCTURE_CHECK: PASS" in ok.stdout
    fail = subprocess.run([sys.executable, str(validator)], cwd=str(ROOT), capture_output=True, text=True)
    assert fail.returncode == 2
    assert "PENDING_VERL_9CD40AA_TARGET_ENV" in (fail.stdout + fail.stderr)
    missing = subprocess.run(
        [sys.executable, str(validator), "--verl-dir", str(ROOT / "does_not_exist_verl")],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert missing.returncode == 1
    patch_text = (ROOT / "patches" / "verl_9cd40aa_gate5b.patch").read_text(encoding="utf-8")
    for target in (
        "verl/experimental/agent_loop/agent_loop.py",
        "verl/trainer/ppo/score_centering.py",
        "verl/trainer/ppo/v1/trainer_base.py",
        "verl/trainer/ppo/v1/agent_loop_tq.py",
    ):
        assert f"diff --git a/{target} b/{target}" in patch_text


def test_no_forbidden_orchestrator_dependencies_and_no_vendored_verl() -> None:
    assert not (ROOT / "verl").exists()
    assert not (ROOT / "src" / "gate5b" / "sitecustomize.py").exists()
    production_files = list((ROOT / "src" / "gate5b").glob("*.py")) + [
        ROOT / "scripts" / "verl_gate5b_1step.py",
        ROOT / "scripts" / "verl_movement_gate_3step.py",
        ROOT / "scripts" / "gate5b_autodl_run.py",
        ROOT / "scripts" / "validate_verl_patch.py",
    ]
    for p in production_files:
        text = p.read_text(encoding="utf-8")
        assert "orchestrator_l4" not in text
        assert "orchestrator_v2" not in text


def test_telemetry_manifest_and_jsonl(tmp_path: Path) -> None:
    writer = JsonlWriter(tmp_path / "metrics.jsonl")
    writer.append({"step": 1, "k3_kl": 0.01})
    writer.append({"step": 2, "k3_kl": 0.02})
    assert len(writer.read_all()) == 2
    (tmp_path / "report.json").write_text('{"ok": true}\n', encoding="utf-8")
    manifest = write_manifest(tmp_path, extra={"stage": "unit"})
    assert manifest.exists()
    verified = verify_manifest(manifest)
    assert verified["ok"] is True and verified["count"] == 2
    (tmp_path / "report.json").write_text("tampered\n", encoding="utf-8")
    assert verify_manifest(manifest)["ok"] is False
    assert sha256_file(tmp_path / "report.json") == p0_contracts_hash(str(tmp_path / "report.json"))


def p0_contracts_hash(path: str) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_locked_static_assets_and_repo_hygiene(tmp_path: Path) -> None:
    # No AutoDL/80-step launch wired into Stage B script; Stage B capped at 10 steps.
    assert autodl_run.MAX_STEPS == 10
    assert movement.LOCKED_STEPS == 3 and movement.LOCKED_LR == 1.0e-5
    assert movement.CHANGED_FRAC_MIN == 0.05
    # Existing read-only probes remain present and unchanged interface-wise.
    assert (ROOT / "scripts" / "merge_movement_probe.py").exists()
    assert (ROOT / "scripts" / "bf16_merge_ulp_probe.py").exists()
    # Runtime __pycache__ is gitignored (never tracked); assert git sees no .pyc for new files.
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "__pycache__" in gitignore or "*.pyc" in gitignore
    # Frozen CSV -> verl-loadable JSONL prompt prep (with controlled 5xx marker on prompt 0).
    from gate5b.runner import prepare_gate5b_prompt_jsonl

    info = prepare_gate5b_prompt_jsonl(tmp_path, limit=4, inject_5xx=True)
    rows = [json.loads(line) for line in Path(info["path"]).read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4 and info["num_prompts"] == 4
    assert rows[0]["extra_info"].get("force_5xx") is True
    assert "force_5xx" not in rows[1]["extra_info"]
    assert rows[0]["prompt"][0]["role"] == "user"
    assert info["source_sha256"] == "f590c2650e5dfb534837b29d9e0a07a4a8397e08df3bb74745700d51af158e89"
    assert info["injected_5xx_prompt_index"] == 0
    # gate5b_traj passes through compute_score result for advantage hook.
    traj = trajectory_to_dict(_trajectories()[0])
    res = reward.compute_score(
        "awm", "done", extra_info={"terminal_state_ok": True, "gate5b_traj": traj}
    )
    assert res["gate5b_traj"]["prompt_id"] == "p0" and res["r_task"] == 1.0
    assert res["error_classifier_version"] == ERROR_CLASSIFIER_VERSION


# ---------------------------------------------------------------------------
# 9. Audit hardening 2026-12-15 (DEC-008) regression tests
# ---------------------------------------------------------------------------


def test_dec006_disabled_exec_turn_positive_and_enabled_behavior() -> None:
    trajs = _trajectories()
    _, adv_default, m_default = compute_gvpo_taca_advantages(trajs, b_exec_enabled=False)
    _, adv_enabled, m_enabled = compute_gvpo_taca_advantages(trajs, b_exec_enabled=True)
    adv_win_default, adv_lose_default = adv_default[0], adv_default[1]
    adv_win_enabled, adv_lose_enabled = adv_enabled[0], adv_enabled[1]
    # Winning trajectory exec turn (tokens 5:8) must stay strictly positive and equal to good tool turn.
    assert (adv_win_default[5:8] > 0.0).all()
    assert torch.allclose(adv_win_default[5:8], adv_win_default[10:13], atol=1e-6)
    assert m_default["b_exec_enabled"] == 0.0
    # b_exec_enabled=True: winning exec clamped <= 0; losing exec amplified by (1 + b_exec)
    assert (adv_win_enabled[5:8] <= 0.0).all()
    assert torch.allclose(adv_win_enabled[5:8], torch.zeros(3), atol=1e-6)
    assert m_enabled["b_exec_enabled"] == 1.0
    assert (adv_lose_enabled[0:3] < adv_lose_default[0:3]).all()
    assert torch.allclose(adv_lose_enabled[0:3], adv_lose_enabled[5:8] - 0.20, atol=1e-5)


def test_error_classifier_separates_http_500_app_from_infra_5xx() -> None:
    assert ERROR_CLASSIFIER_VERSION == "gate5b_errcls_v1"
    assert classify_tool_error(http_status=500, reward_type="http_5xx") == ("http_500_app", False)
    assert classify_tool_error(http_status=500, reward_type="") == ("http_500_app", False)
    assert classify_tool_error(http_status=500, reward_type="http_500_app") == ("http_500_app", False)
    assert classify_tool_error(http_status=500, reward_type="infra_5xx") == ("infra_5xx", True)
    for code in (502, 503, 504):
        assert classify_tool_error(http_status=code, reward_type="ok") == ("infra_5xx", True)
    for rtype in ("infra_5xx", "http_5xx_infra", "transport_timeout", "server_crash"):
        assert classify_tool_error(http_status=200, reward_type=rtype) == ("infra_5xx", True)
    assert classify_tool_error(http_status=None, reward_type="http_5xx") == ("infra_5xx", True)
    assert classify_tool_error(http_status=None, reward_type="ok", is_infra_exception=True) == ("infra_5xx", True)
    # Free-text payloads containing 404/422/500 are never substring-matched.
    assert classify_tool_error(http_status=None, reward_type="ok", error_msg="404 422 500") == ("ok", False)
    assert classify_tool_error(http_status=200, reward_type="ok") == ("ok", False)
    assert classify_tool_error(http_status=400, reward_type="ok") == ("http_4xx", False)
    assert classify_tool_error(http_status=422, reward_type="") == ("http_4xx", False)
    assert classify_tool_error(http_status=400, reward_type="invalid_args") == ("invalid_args", False)
    neutral = reward.compute_score(
        "awm",
        "HTTP 404/422/500 in tool_result text",
        extra_info={
            "terminal_state_ok": True,
            "tool_result": "404 422 500",
            "tool_records": [{"http_status": 200, "reward_type": "ok", "error_msg": "404 422 500"}],
        },
        require_gate5b_traj=False,
    )
    assert neutral["infra_5xx"] is False and neutral["r_task"] == 1.0
    assert neutral["http_500_app_count"] == 0
    assert neutral["error_classifier_version"] == ERROR_CLASSIFIER_VERSION
    # Structured app-level 500 stays a real training trajectory (finished partition, valid r_task).
    app500 = reward.compute_score(
        "awm",
        "done",
        extra_info={"terminal_state_ok": True, "tool_records": [{"http_status": 500, "reward_type": "http_5xx"}]},
        require_gate5b_traj=False,
    )
    assert app500["infra_5xx"] is False and app500["r_task"] == 1.0
    assert app500["http_500_app_count"] == 1
    assert app500["error_classifier_version"] == ERROR_CLASSIFIER_VERSION
    routed_app = p0_contracts.route_trajectory_partitions([{"key": "app_key", "reward_extra_info": app500}])
    assert "app_key" in routed_app["finished"]
    assert "app_key" not in routed_app["failure_keys"]
    # Real infra failures route to failure_keys with NO r_task.
    infra_records = [
        {"http_status": 502},
        {"http_status": 503},
        {"http_status": 504},
        {"reward_type": "transport_timeout"},
        {"reward_type": "server_crash"},
        {"reward_type": "infra_5xx"},
        {"http_status": 200, "is_infra_exception": True},
    ]
    for idx, rec in enumerate(infra_records):
        out = reward.compute_score(
            "awm",
            "x",
            extra_info={"terminal_state_ok": True, "tool_records": [rec]},
            require_gate5b_traj=False,
        )
        assert out["infra_5xx"] is True and "r_task" not in out
        assert out["error_classifier_version"] == ERROR_CLASSIFIER_VERSION
        routed = p0_contracts.route_trajectory_partitions([{"key": f"infra_{idx}", "reward_extra_info": out}])
        assert f"infra_{idx}" in routed["failure_keys"] and f"infra_{idx}" not in routed["finished"]
    for flag in ("infra_5xx", "force_5xx"):
        out = reward.compute_score(
            "awm",
            "x",
            extra_info={"terminal_state_ok": True, flag: True},
            require_gate5b_traj=False,
        )
        assert out["infra_5xx"] is True and "r_task" not in out


def test_per_mode_kept_groups_exact_and_non_mixing() -> None:
    from gate5b.gvpo_taca import TrajectoryRecord

    def _mini(pid: str, tid: str, mode: str, r: float) -> TrajectoryRecord:
        return TrajectoryRecord(
            prompt_id=pid, traj_id=tid, boundary_mode=mode, r_task=r, is_infra_5xx=False,
            response_len=2, response_mask=[1, 1], tool_token_mask=[1, 0], turns=[],
        )

    trajs = [
        _mini("p_norm_keep", "t0", "normal", 1.0),
        _mini("p_norm_keep", "t1", "normal", -1.0),
        _mini("p_norm_drop", "t0", "normal", -1.0),
        _mini("p_norm_drop", "t1", "normal", -1.0),
        _mini("p_tm", "t0", "tool_missing", 0.5),
        _mini("p_tm", "t1", "tool_missing", -1.0),
        _mini("p_sd", "t0", "state_deficient", 0.5),
        _mini("p_sd", "t1", "state_deficient", -1.0),
        _mini("p_pm", "t0", "param_missing", 0.5),
        _mini("p_pm", "t1", "param_missing", -1.0),
    ]
    _, _, m = compute_gvpo_taca_advantages(trajs)
    assert m["total_groups"] == 5.0
    assert m["kept_groups"] == 4.0
    assert m["total_groups_normal"] == 2.0 and m["kept_groups_normal"] == 1.0
    assert m["total_groups_boundary"] == 3.0 and m["kept_groups_boundary"] == 3.0
    assert m["total_groups"] == m["total_groups_normal"] + m["total_groups_boundary"]
    assert m["kept_groups"] == m["kept_groups_normal"] + m["kept_groups_boundary"]
    for sub in ("tool_missing", "state_deficient", "param_missing"):
        assert m[f"total_groups_{sub}"] == 1.0
        assert m[f"kept_groups_{sub}"] == 1.0
    assert (
        m["total_groups_tool_missing"] + m["total_groups_state_deficient"] + m["total_groups_param_missing"]
        == m["total_groups_boundary"]
    )
    assert (
        m["kept_groups_tool_missing"] + m["kept_groups_state_deficient"] + m["kept_groups_param_missing"]
        == m["kept_groups_boundary"]
    )


def test_tail_k3_ratio_telemetry_kl0_median_and_two_tier_breaker() -> None:
    T, K = 10, 64
    train_head_lp = torch.full((T, K), float("-inf"))
    train_head_lp[:, 0] = 0.0
    sampler_head_lp = torch.full((T, K), float("-inf"))
    sampler_head_lp[:, 0] = 0.0
    sampled_ids = torch.zeros(T, dtype=torch.long)
    sampled_lp = torch.zeros(T)
    sampled_lp[-1] = -20.0  # single heavy-tail spike
    _, stats = compute_rsc_tis_loss(
        None,
        sampled_ids=sampled_ids,
        sampler_sampled_lp=sampled_lp,
        sampler_head_ids=torch.arange(K).unsqueeze(0).repeat(T, 1),
        sampler_head_lp=sampler_head_lp,
        support_complete=torch.ones(T, dtype=torch.bool),
        response_mask=torch.ones(T, dtype=torch.bool),
        advantages=torch.zeros(T),
        mode="rsc_tis",
        beta=0.0,
        l_norm=float(T),
        train_head_lp=train_head_lp,
        train_y_lp=torch.zeros(T),
    )
    assert stats["k3_kl_max"] > 18.0
    assert stats["k3_kl_p95"] > stats["k3_kl"] * 2.0
    assert stats["ratio_max"] > 1e8
    assert stats["k3_kl_max"] >= stats["k3_kl_p95"] >= stats["k3_kl"]

    # kl_0 uses median of kept population, unaffected by heavy-tail outlier.
    all_valid = [0.01] * 100 + [43.12]
    cal = summarize_kl0_calibration(all_valid, [0.01] * 10)
    assert cal["kl_0"] == pytest.approx(0.01)
    assert cal["kl_0_population"] == "kept"
    assert cal["kl_0_all_median"] == pytest.approx(0.01)
    assert cal["kl_0_kept_median"] == pytest.approx(0.01)
    assert cal["kl_0_all_mean"] > cal["kl_0"]
    for key in (
        "kl_0", "kl_0_population", "kl_0_all_median", "kl_0_all_mean",
        "kl_0_kept_median", "kl_0_kept_mean", "kl_0_p95",
    ):
        assert key in cal
    cal_all = summarize_kl0_calibration(all_valid)
    assert cal_all["kl_0"] == pytest.approx(0.01)
    assert cal_all["kl_0_population"] == "all_valid"

    # Tier 1 catches k3_kl_raw=43.12 at step 6.
    kill = evaluate_training_circuit_breaker(
        6,
        {"k3_kl_raw": 43.12, "sc_train_head_mass": 0.99, "d_kl_ps_q": 0.01, "tis_clip_rate": 0.0},
        kl_0=0.01,
    )
    assert kill["triggered"] is True and kill["hard_kill"] is True
    assert kill["tier"] == 1 and kill["action"] == "HARD_KILL"
    # Tier 2 inactive before step 10.
    pre = evaluate_training_circuit_breaker(
        9, {"k3_kl_raw": 0.50, "sc_train_head_mass": 0.99, "d_kl_ps_q": 0.01, "tis_clip_rate": 0.0}, kl_0=0.01
    )
    assert pre["triggered"] is False and pre["tier2_active"] is False
    drift = evaluate_training_circuit_breaker(
        10, {"k3_kl_raw": 0.50, "sc_train_head_mass": 0.99, "d_kl_ps_q": 0.01, "tis_clip_rate": 0.0}, kl_0=0.01
    )
    assert drift["triggered"] is True and drift["tier"] == 2
    nan_kill = evaluate_training_circuit_breaker(
        1, {"k3_kl_raw": float("nan"), "sc_train_head_mass": 0.99}, kl_0=0.0
    )
    assert nan_kill["triggered"] is True and nan_kill["tier"] == 1
    head_kill = evaluate_training_circuit_breaker(
        1, {"k3_kl_raw": 0.1, "sc_train_head_mass": 0.79}, kl_0=0.0
    )
    assert head_kill["triggered"] is True and head_kill["tier"] == 1
    dkl_kill = evaluate_training_circuit_breaker(
        10, {"k3_kl_raw": 0.1, "sc_train_head_mass": 0.99, "d_kl_ps_q": 0.21, "tis_clip_rate": 0.0}, kl_0=0.0
    )
    assert dkl_kill["triggered"] is True and dkl_kill["tier"] == 2
    tis_kill = evaluate_training_circuit_breaker(
        10, {"k3_kl_raw": 0.1, "sc_train_head_mass": 0.99, "d_kl_ps_q": 0.1, "tis_clip_rate": 0.36}, kl_0=0.0
    )
    assert tis_kill["triggered"] is True and tis_kill["tier"] == 2
    ok = evaluate_training_circuit_breaker(
        10, {"k3_kl_raw": 0.10, "sc_train_head_mass": 0.90, "d_kl_ps_q": 0.10, "tis_clip_rate": 0.10}, kl_0=0.01
    )
    assert ok["triggered"] is False and ok["action"] == "CONTINUE"


def test_prod_pool_staleness_and_t0_jsonl(tmp_path: Path) -> None:
    prompts = [
        {"prompt_id": "p1", "extra_info": {"boundary_mode": "tool_missing", "scenario": "env_a", "candidate_class": "mixed"}},
        {"prompt_id": "p2", "extra_info": {"boundary_mode": "state_deficient", "scenario": "env_b", "candidate_class": "all_pass"}},
        {"prompt_id": "p3", "extra_info": {"boundary_mode": "param_missing", "scenario": "env_c", "candidate_class": "all_fail"}},
        {"prompt_id": "p4", "extra_info": {"boundary_mode": "normal", "scenario": "env_d", "candidate_class": "all_pass"}},
        {"prompt_id": "p5", "extra_info": {"boundary_mode": "normal", "scenario": "env_e", "candidate_class": "all_fail"}},
        {"prompt_id": "p6", "extra_info": {"boundary_mode": "normal", "scenario": "env_f", "candidate_class": "dropped_5xx"}},
    ]
    res = validate_prod_pool_composition(prompts, unseen_envs={"env_unseen"})
    assert res["ok"] is True and res["accounting_ok"] is True
    assert res["total_candidates"] == 6
    assert res["counts"] == {"all_pass": 2, "all_fail": 2, "mixed": 1, "dropped_5xx": 1, "unclassified": 0}
    assert res["all_pass"] + res["all_fail"] + res["mixed"] + res["dropped_5xx"] == res["total_candidates"]
    assert res["subclass_counts"] == {"tool_missing": 1, "state_deficient": 1, "param_missing": 1}
    assert res["unseen_overlap"] == []
    # V2-like 10/2/0 pool must be rejected for missing param_missing.
    unbalanced = [
        {"prompt_id": f"tm_{i}", "extra_info": {"boundary_mode": "tool_missing", "scenario": f"e{i}", "candidate_class": "mixed"}}
        for i in range(10)
    ] + [
        {"prompt_id": f"sd_{i}", "extra_info": {"boundary_mode": "state_deficient", "scenario": f"s{i}", "candidate_class": "mixed"}}
        for i in range(2)
    ]
    bad = validate_prod_pool_composition(unbalanced)
    assert bad["ok"] is False
    assert "param_missing" in bad["missing_subclasses"]
    assert bad["subclass_counts"]["param_missing"] == 0
    # Unseen overlap rejected.
    overlap = validate_prod_pool_composition(prompts, unseen_envs={"env_c"})
    assert overlap["ok"] is False and overlap["unseen_overlap"] == ["env_c"]
    # Accounting mismatch (unclassified candidate) rejected.
    missing_cls = [{"prompt_id": "x", "extra_info": {"boundary_mode": "tool_missing", "scenario": "env_x"}}]
    mismatch = validate_prod_pool_composition(missing_cls)
    assert mismatch["accounting_ok"] is False and mismatch["ok"] is False

    stal = validate_staleness_distribution([8, 9, 10, 11, 12, 15])
    assert stal["ok"] is True and stal["median"] == pytest.approx(10.5)
    assert stal["max"] == 15.0 and stal["p90"] > stal["median"]
    assert stal["within_target"] is True
    assert validate_staleness_distribution([20, 21, 22])["ok"] is False
    assert validate_staleness_distribution([])["ok"] is False

    trajs = _trajectories()
    t0_path = tmp_path / "t0_trajectories.jsonl"
    info = write_t0_trajectory_jsonl(t0_path, trajs)
    assert info["num_trajectories"] == len(trajs)
    assert info["sha256"] == sha256_file(t0_path)
    assert info["error_classifier_version"] == ERROR_CLASSIFIER_VERSION
    rows = [json.loads(line) for line in t0_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(trajs)
    required = {
        "prompt_id", "traj_id", "boundary_mode", "r_task", "is_infra_5xx",
        "tool_records", "error_classifier_version",
    }
    for row in rows:
        assert set(row.keys()) == required
        assert row["error_classifier_version"] == "gate5b_errcls_v1"
    assert rows[0]["prompt_id"] == "p0" and rows[0]["traj_id"] == "t0"
    assert rows[0]["tool_records"][0]["tool_name"] == "list_tables"
    assert rows[0]["tool_records"][0]["reward_type"] == "ok"
    assert rows[2]["is_infra_5xx"] is True
    info2 = write_t0_trajectory_jsonl(tmp_path / "t0_trajectory_copy.jsonl", trajs)
    assert info2["sha256"] == info["sha256"]


# ---------------------------------------------------------------------------
# 10. DEC-009 & severe audit fixes (2026-12-15)
# ---------------------------------------------------------------------------


def test_movement_gate_cross_dtype_diag_never_inflates_noise_floor() -> None:
    # zero-delta report has huge cross-dtype fp32-vs-bf16 diagnostic (0.025),
    # which must NOT become the same-dtype repeatability noise floor.
    zero = _probe(0.0, 0.0, 0.0, 0.0, noise=0.025)
    real = _probe(0.12, 0.15, 0.004, 0.006)
    c10 = _probe(0.50, 0.55, 0.03, 0.035)
    c100 = _probe(0.90, 0.92, 0.20, 0.22)
    v = movement.evaluate_movement_gate(real, zero, c10, c100)
    assert v["verdict"] == "PASS" and v["passed"] is True
    assert v["thresholds"]["bf16_noise_floor"] == 0.0
    assert v["thresholds"]["fp32_noise_floor"] == 0.0
    assert v["thresholds"]["noise_floor"] == 0.0
    assert v["thresholds"]["logp_shift_threshold"] == pytest.approx(movement.LOGPROBSHIFT_FLOOR)
    assert v["thresholds"]["bf16_logp_threshold"] == pytest.approx(movement.LOGPROBSHIFT_FLOOR)
    assert v["thresholds"]["fp32_logp_threshold"] == pytest.approx(movement.LOGPROBSHIFT_FLOOR)
    assert v["thresholds"]["cross_dtype_fp32_vs_bf16_diag"] == pytest.approx(0.025)
    assert v["zero"]["cross_dtype_fp32_vs_bf16_diag"] == pytest.approx(0.025)
    # Separate same-dtype floors: fp32 noisy repeatability must not raise bf16 threshold.
    zero_mixed = _probe(0.0, 0.0, 0.0001, 0.0005, noise=0.025)
    v2 = movement.evaluate_movement_gate(
        _probe(0.12, 0.15, 0.004, 0.006), zero_mixed, c10, c100
    )
    assert v2["verdict"] == "PASS"
    assert v2["thresholds"]["bf16_noise_floor"] == pytest.approx(0.0001)
    assert v2["thresholds"]["fp32_noise_floor"] == pytest.approx(0.0005)
    assert v2["thresholds"]["bf16_logp_threshold"] == pytest.approx(3 * 0.0001)
    assert v2["thresholds"]["fp32_logp_threshold"] == pytest.approx(3 * 0.0005)


def _good_1step_evidence() -> dict:
    return {
        "config": {
            "top_k": 63, "top_p": 1.0, "topk_log_probs": 64, "max_logprobs": 64,
            "logprobs_mode": "processed_logprobs", "lora_alpha": 32, "lora_rank": 32,
            "seed": 2026, "lr": 1.0e-5, "lr_warmup_steps": 0, "lr_scheduler_type": "constant",
        },
        "lora_alpha": 32,
        "topk_check": {
            "dup_slot_rows": 0, "rank64_neginf_frac": 1.0,
            "sc_support_aligned": 1.0, "sc_support_unknown": 0.0,
            "q_mass_mean": 1.0, "unaligned_token_count": 0,
        },
        "partitions": {
            "injected_5xx_key": "u5xx_0_0",
            "failure_keys": ["u5xx_0_0"],
            "finished": {"u1_0_0": {"r_task": 1.0, "infra_5xx": False}},
            "finished_keys": ["u1_0_0"],
        },
        "shm": {"clean": True, "residual": []},
        "awm": {
            "awm_tool_calls_total": 2,
            "tool_records_total": 2,
            "trajectory_consistency_ok": True,
            "gate5b_traj_present_all": True,
            "gvpo_taca_invoked": True,
            "adv_hook_num_records": 2,
            "num_adv_hook_calls": 1,
            "adv_hook_kept_records": 1,
            "adv_hook_finite": True,
            "adv_hook_degenerate_all_equal": False,
            "verifier_invoked": True,
            "r_task_values": [1.0],
            "all_minus_one_verified_by_real_tool_calls": False,
        },
    }


def test_1step_fp32_tolerance_and_antialiasing_guard() -> None:
    # float32 mean rounding 0.99999994 with 0 unaligned tokens must PASS.
    ev = _good_1step_evidence()
    ev["topk_check"]["sc_support_aligned"] = 0.99999994
    ev["topk_check"]["q_mass_mean"] = 1.0
    v = step1.evaluate_1step_evidence(ev)
    assert v["passed"] is True
    assert v["checks"]["sc_support_aligned_1"] is True
    assert v["checks"]["unaligned_token_count_zero"] is True
    assert v["checks"]["support_aligned_not_q_mass"] is True
    # Real unaligned tokens (0.9999) must FAIL even within round-trip tolerance.
    ev_bad = _good_1step_evidence()
    ev_bad["topk_check"]["sc_support_aligned"] = 0.9999
    ev_bad["topk_check"]["unaligned_token_count"] = 1
    v_bad = step1.evaluate_1step_evidence(ev_bad)
    assert v_bad["passed"] is False
    assert v_bad["checks"]["sc_support_aligned_1"] is False
    assert v_bad["checks"]["unaligned_token_count_zero"] is False
    # Aliasing to q_mass_mean must FAIL with explicit reason.
    ev_alias = _good_1step_evidence()
    ev_alias["topk_check"]["sc_support_aligned"] = 0.9995
    ev_alias["topk_check"]["q_mass_mean"] = 0.9995
    v_alias = step1.evaluate_1step_evidence(ev_alias)
    assert v_alias["passed"] is False
    assert v_alias["checks"]["support_aligned_not_q_mass"] is False
    assert any("sc_support_aligned appears aliased to q_mass_mean" in f for f in v_alias["failures"])


def test_prod_pool_hardening_pseudo_mixed_k_drift_and_provenance() -> None:
    def _prompt(pid: str, mode: str, cls: str = "mixed", **extra_counts) -> dict:
        extra = {
            "boundary_mode": mode,
            "scenario": f"env_{pid}",
            "candidate_class": cls,
            **extra_counts,
        }
        return {"prompt_id": pid, "extra_info": extra}

    valid_prompts = [
        _prompt("tm", "tool_missing", "mixed", pass_count=2, k_rollouts=4),
        _prompt("sd", "state_deficient", "all_pass"),
        _prompt("pm", "param_missing", "all_fail"),
        {"prompt_id": "norm", "extra_info": {"boundary_mode": "normal", "scenario": "env_n", "candidate_class": "all_pass"}},
    ]
    meta = {
        "source_csv_sha256": "a" * 64,
        "zero_unseen_overlap_verified": True,
        "k_rollouts": 4,
    }
    ok = p0_contracts.validate_prod_pool_composition(valid_prompts, pool_meta=meta)
    assert ok["ok"] is True
    assert ok["mixed_prompt_checks"][0]["pass_count"] == 2
    assert ok["mixed_prompt_checks"][0]["total"] == 4
    assert ok["pool_meta_ok"] is True
    # 4/4 all-pass and 0/4 all-fail pseudo-mixed param_missing must FAIL.
    for bad_pass in (4, 0):
        bad = [
            _prompt("tm", "tool_missing", "mixed"),
            _prompt("sd", "state_deficient", "mixed"),
            _prompt("pm", "param_missing", "mixed", pass_count=bad_pass, k_rollouts=4),
        ]
        res = p0_contracts.validate_prod_pool_composition(bad)
        assert res["ok"] is False
        assert any("pseudo-mixed" in e for e in res["errors"])
    # K=3 and K=8 drift must FAIL when expected_k=4.
    for k in (3, 8):
        bad = [
            _prompt("tm", "tool_missing", "mixed", pass_count=1, k_rollouts=k),
            _prompt("sd", "state_deficient", "all_pass"),
            _prompt("pm", "param_missing", "all_fail"),
        ]
        res = p0_contracts.validate_prod_pool_composition(bad)
        assert res["ok"] is False
        assert any("expected_k=4" in e for e in res["errors"])
    # Provenance failures.
    for bad_meta, needle in (
        ({"source_csv_sha256": "", "zero_unseen_overlap_verified": True, "k_rollouts": 4}, "source_csv_sha256"),
        ({"source_csv_sha256": "zzzz", "zero_unseen_overlap_verified": True, "k_rollouts": 4}, "source_csv_sha256"),
        ({"source_csv_sha256": "a" * 64, "zero_unseen_overlap_verified": False, "k_rollouts": 4}, "zero_unseen_overlap_verified"),
        ({"source_csv_sha256": "a" * 64, "zero_unseen_overlap_verified": True, "k_rollouts": 3}, "k_rollouts"),
        ({"zero_unseen_overlap_verified": True, "k_rollouts": 4}, "source_csv_sha256"),
    ):
        res = p0_contracts.validate_prod_pool_composition(valid_prompts, pool_meta=bad_meta)
        assert res["ok"] is False and res["pool_meta_ok"] is False
        assert any(needle in e for e in res["errors"]), (bad_meta, res["errors"])


def test_error_rates_dual_denominator_separation() -> None:
    trajs = [
        {
            "prompt_id": "p0", "traj_id": "t0", "is_infra_5xx": False,
            "tool_records": [
                {"reward_type": "http_4xx", "http_status": 400},
                {"reward_type": "http_4xx", "http_status": 422},
                {"reward_type": "http_500_app", "http_status": 500},
            ],
        },
        {
            "prompt_id": "p0", "traj_id": "t1", "is_infra_5xx": False,
            "tool_records": [
                {"reward_type": "ok", "http_status": 200},
                {"reward_type": "ok", "http_status": 200, "is_dup_noop": True},
            ],
        },
        {
            "prompt_id": "p0", "traj_id": "t2", "is_infra_5xx": False,
            "tool_records": [{"reward_type": "ok", "http_status": 200}],
        },
        {
            "prompt_id": "p9", "traj_id": "t9", "is_infra_5xx": True,
            "tool_records": [{"reward_type": "http_4xx", "http_status": 400}],
        },
    ]
    out = p0_contracts.summarize_error_rates_dual_denominator(trajs, n_steps_covered=10)
    assert out["error_classifier_version"] == "gate5b_errcls_v1"
    assert out["n_steps_covered"] == 10
    assert out["denominators"] == {"tool_calls": 6, "valid_trajs": 3}
    assert out["per_call"]["denominator_kind"] == "tool_calls"
    assert out["per_call"]["total_tool_calls"] == 6
    assert out["per_call"]["hard_4xx_per_call_rate"] == pytest.approx(2 / 6)
    assert out["per_call"]["dup_noop_per_call_rate"] == pytest.approx(1 / 6)
    assert out["per_call"]["http_500_app_per_call_rate"] == pytest.approx(1 / 6)
    assert out["per_traj"]["denominator_kind"] == "valid_trajs"
    assert out["per_traj"]["n_valid_trajs"] == 3
    assert out["per_traj"]["hard_4xx_per_traj_rate"] == pytest.approx(1 / 3)
    assert out["per_traj"]["dup_noop_per_traj_rate"] == pytest.approx(1 / 3)
    assert out["per_traj"]["http_500_app_per_traj_rate"] == pytest.approx(1 / 3)
    # Flat aliases and telemetry re-export must match nested sections.
    assert out["hard_4xx_per_call_rate"] == pytest.approx(2 / 6)
    assert out["hard_4xx_per_traj_rate"] == pytest.approx(1 / 3)
    import gate5b.telemetry as telemetry_mod

    out_telem = telemetry_mod.summarize_error_rates_dual_denominator(trajs, n_steps_covered=10)
    assert out_telem["per_call"]["denominator_kind"] == "tool_calls"
    assert out_telem["per_traj"]["denominator_kind"] == "valid_trajs"


def test_drive_upload_bundle_dry_run_and_oversize_fail_closed(tmp_path: Path) -> None:
    script = ROOT / "scripts" / "drive_upload_bundle.py"
    out_dir = tmp_path / "upload_out"
    proc = subprocess.run(
        [sys.executable, str(script), "--bundle", "gate5b", "--dry-run", "--out-dir", str(out_dir)],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["ok"] is True and result["dry_run"] is True
    assert result["bundle_id"].startswith("local_to_colab/")
    assert result["max_file_bytes"] == 570 * 1024
    manifest_path = out_dir / "MANIFEST.sha256"
    upload_manifest_path = out_dir / "upload_manifest.json"
    snippet_path = out_dir / "colab_apply_snippet.sh"
    assert manifest_path.exists() and upload_manifest_path.exists() and snippet_path.exists()
    upload_manifest = json.loads(upload_manifest_path.read_text(encoding="utf-8"))
    assert upload_manifest["git_head"]
    assert isinstance(upload_manifest["git_dirty"], bool)
    assert upload_manifest["max_file_bytes"] == 570 * 1024
    assert upload_manifest["manifest_sha256"] == sha256_file(manifest_path)
    assert len(upload_manifest["files"]) == result["num_files"]
    # Every Gate 5b file is <= 570 KB and MANIFEST.sha256 matches actual repo hashes.
    manifest_lines = [ln for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(manifest_lines) == len(upload_manifest["files"])
    for line, entry in zip(manifest_lines, upload_manifest["files"], strict=True):
        digest, rel = line.split("  ", 1)
        assert digest == entry["sha256"]
        assert rel == entry["relpath"]
        source = ROOT / rel
        assert source.is_file(), rel
        assert source.stat().st_size <= 570 * 1024
        assert sha256_file(source) == digest
        assert entry["bytes"] == source.stat().st_size
        assert entry["drive_file_id"] is None
    snippet = snippet_path.read_text(encoding="utf-8")
    assert "sha256sum -c MANIFEST.sha256" in snippet
    assert "validate_verl_patch.py" in snippet
    # Synthetic 571 KB file must fail closed with actionable DEC-009 message.
    oversize = tmp_path / "oversize_571kb.bin"
    oversize.write_bytes(b"\x00" * (571 * 1024))
    bad_out = tmp_path / "bad_out"
    bad = subprocess.run(
        [sys.executable, str(script), "--files", str(oversize), "--dry-run", "--out-dir", str(bad_out)],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert bad.returncode != 0
    combined = (bad.stdout or "") + (bad.stderr or "")
    assert "DEC-009" in combined and "GitHub addendum" in combined
    assert "570" in combined or "583680" in combined
    # --files override works for a small explicit file.
    small = tmp_path / "small.txt"
    small.write_text("gate5b explicit file override\n", encoding="utf-8")
    ok_out = tmp_path / "override_out"
    good = subprocess.run(
        [sys.executable, str(script), "--files", str(small), "--dry-run", "--out-dir", str(ok_out)],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert good.returncode == 0, good.stderr
    override_manifest = json.loads((ok_out / "upload_manifest.json").read_text(encoding="utf-8"))
    assert [f["relpath"] for f in override_manifest["files"]] == ["small.txt"]


def test_drive_upload_bundle_nested_ancestor_folders_and_mocked_live_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = drive_bundle.gate5b_bundle_files()
    assert len(files) == 33
    entries, folders, bundle, tag = drive_bundle.build_plan(
        files=files, bundle="gate5b", tag="gate5b"
    )
    assert len(entries) == 33 and bundle == "gate5b" and tag == "gate5b"

    required_ancestors = {"docs", "docs/audit", "src", "src/gate5b", "tests", "tests/ds_audit"}
    assert required_ancestors <= set(folders)
    folder_index = {name: idx for idx, name in enumerate(folders)}
    for name in folders:
        parts = name.split("/")
        for depth in range(1, len(parts)):
            parent = "/".join(parts[:depth])
            assert parent in folder_index, f"missing ancestor {parent} for {name}"
            assert folder_index[parent] < folder_index[name], (parent, name)
    assert folders == sorted(folders, key=lambda s: (s.count("/"), s))
    assert [name for name in folders if name in required_ancestors] == [
        "docs",
        "src",
        "tests",
        "docs/audit",
        "src/gate5b",
        "tests/ds_audit",
    ]

    def _run_live_case(parent_folder: str | None, case_name: str) -> None:
        out_dir = tmp_path / case_name
        out_dir.mkdir(parents=True, exist_ok=True)
        case_entries = copy.deepcopy(entries)
        manifest_path = drive_bundle.write_manifest_file(out_dir, case_entries)
        manifest_sha256 = drive_bundle.sha256_file(manifest_path)
        leaf = f"2026-12-15_0500_f11cad0_{case_name}"
        parent = parent_folder.strip() if parent_folder else None
        prefix = (
            f"{parent}/{drive_bundle.DRIVE_ROOT_FOLDER}"
            if parent
            else drive_bundle.DRIVE_ROOT_FOLDER
        )
        bundle_id = f"{prefix}/{leaf}"
        snippet = drive_bundle.colab_snippet(bundle_id, manifest_sha256, parent_folder=parent)
        upload_manifest: dict[str, Any] = {
            "schema_version": "gate5b_drive_upload_v1",
            "dec_decision": "DEC-009",
            "bundle": bundle,
            "tag": tag,
            "bundle_id": bundle_id,
            "folder_name": bundle_id,
            "destination_folder": bundle_id,
            "leaf_folder": leaf,
            "drive_root_folder": drive_bundle.DRIVE_ROOT_FOLDER,
            "drive_parent_folder": parent,
            "manifest_sha256": manifest_sha256,
            "manifest_local_path": str(manifest_path),
            "colab_snippet": snippet,
            "folders_required": folders,
            "num_files": len(case_entries),
            "files": [
                {
                    "relpath": e["relpath"],
                    "bytes": e["bytes"],
                    "sha256": e["sha256"],
                    "drive_file_id": None,
                }
                for e in case_entries
            ],
        }

        folder_mime = "application/vnd.google-apps.folder"
        seed_local_id = "1LocalToColabRootFolder000000000001"
        seed_async_id = "1AsyncMCPRLParentFolder00000000001"
        root_entries = [
            {
                "id": f"decoy_root_{i:02d}",
                "name": f"decoy_root_{i:02d}",
                "mimeType": folder_mime,
            }
            for i in range(55)
        ]
        root_entries.extend(
            [
                {"id": seed_local_id, "name": "local_to_colab", "mimeType": folder_mime},
                {"id": seed_async_id, "name": "AsyncMCP-RL", "mimeType": folder_mime},
            ]
        )
        nodes: dict[str, dict[str, Any]] = {
            entry["id"]: {
                "name": entry["name"],
                "parent_id": "root",
                "mimeType": folder_mime,
            }
            for entry in root_entries
        }
        children: dict[str, list[dict[str, Any]]] = {"root": list(root_entries)}
        mkdir_calls: list[dict[str, Any]] = []
        upload_calls: list[dict[str, Any]] = []
        list_calls: list[list[str]] = []
        next_folder_seq = 0
        next_file_seq = 0

        def _new_folder_id() -> str:
            nonlocal next_folder_seq
            next_folder_seq += 1
            return f"1MockFolder{next_folder_seq:02d}" + "0" * 20

        def _new_file_id() -> str:
            nonlocal next_file_seq
            next_file_seq += 1
            return f"1MockFile{next_file_seq:03d}" + "0" * 20

        def _fake_drive_json(
            orca_bin: str, args: list[str], *, account: str | None = None
        ) -> Any:
            list_calls.append(list(args))
            if args[0] == "list":
                folder_id = args[1]
                page_token = args[args.index("--page") + 1] if "--page" in args else None
                items = list(children.get(folder_id, []))
                if folder_id == "root":
                    if page_token is None:
                        payload: dict[str, Any] = {"files": items[:50]}
                        if len(items) > 50:
                            payload["nextPageToken"] = "root-page-2"
                        return payload
                    assert page_token == "root-page-2"
                    return {"files": items[50:]}
                return {"files": items}
            if args[0] == "mkdir":
                name = args[1]
                parent_id = args[args.index("--in") + 1] if "--in" in args else "root"
                assert parent_id == "root" or parent_id in nodes, (
                    f"mkdir {name} references unknown parent {parent_id}"
                )
                assert all(
                    not (
                        existing.get("name") == name
                        and str(existing.get("mimeType", "")).endswith("folder")
                    )
                    for existing in children.get(parent_id, [])
                ), f"duplicate mkdir {name!r} under {parent_id!r}"
                parent_existed = parent_id == "root" or parent_id in nodes
                folder_id = _new_folder_id()
                nodes[folder_id] = {
                    "name": name,
                    "parent_id": parent_id,
                    "mimeType": folder_mime,
                }
                children.setdefault(parent_id, []).append(
                    {"id": folder_id, "name": name, "mimeType": folder_mime}
                )
                mkdir_calls.append(
                    {
                        "name": name,
                        "parent_id": parent_id,
                        "id": folder_id,
                        "parent_existed": parent_existed,
                    }
                )
                # Real orca drive shape: file.id is the NEW folder; folder.id is the PARENT.
                return {
                    "account": "haotaotan5@gmail.com",
                    "file": {"id": folder_id, "name": name, "mimeType": folder_mime},
                    "done": "Made folder",
                    "folder": {
                        "id": parent_id,
                        "name": nodes[parent_id]["name"] if parent_id in nodes else "My Drive",
                    },
                }
            if args[0] == "upload":
                source_path = args[1]
                folder_id = args[args.index("--folder") + 1]
                assert folder_id in nodes, f"upload {source_path} references unknown folder {folder_id}"
                file_id = _new_file_id()
                upload_calls.append(
                    {"source": source_path, "folder_id": folder_id, "id": file_id}
                )
                return {
                    "account": "haotaotan5@gmail.com",
                    "file": {"id": file_id, "name": Path(source_path).name},
                    "done": "Uploaded",
                    "folder": {"id": folder_id, "name": nodes[folder_id]["name"]},
                }
            raise AssertionError(f"unexpected orca drive args: {args}")

        monkeypatch.setattr(drive_bundle, "_drive_json", _fake_drive_json)
        result = drive_bundle.execute_live_upload(
            entries=case_entries,
            folders=folders,
            bundle_id=bundle_id,
            leaf_name=leaf,
            out_dir=out_dir,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha256,
            upload_manifest=upload_manifest,
            orca_bin="orca",
            account=None,
            parent_folder=parent_folder,
        )
        assert result["ok"] is True and result["files_uploaded"] == 33
        assert result["drive_parent_folder"] == parent
        assert any(
            args[0] == "list" and args[1] == "root" and "--page" in args
            for args in list_calls
        ), "Drive root listing must paginate beyond the first 50 items"

        def _path_of(node_id: str) -> str:
            parts: list[str] = []
            cur = node_id
            while cur != "root":
                node = nodes[cur]
                parts.append(node["name"])
                cur = node["parent_id"]
            return "/".join(reversed(parts))

        id_to_path = {node_id: _path_of(node_id) for node_id in nodes}
        path_to_id = {path: node_id for node_id, path in id_to_path.items()}
        leaf_id = result["destination_folder_id"]
        leaf_path = id_to_path[leaf_id]
        if parent is None:
            assert leaf_path == f"local_to_colab/{leaf}"
            assert all(
                not (call["name"] == "local_to_colab" and call["parent_id"] == "root")
                for call in mkdir_calls
            )
        else:
            assert parent == "AsyncMCP-RL"
            assert leaf_path == f"AsyncMCP-RL/local_to_colab/{leaf}"
            assert [call for call in mkdir_calls if call["name"] == "AsyncMCP-RL"] == []
            local_calls = [
                call
                for call in mkdir_calls
                if call["name"] == "local_to_colab" and call["parent_id"] == seed_async_id
            ]
            assert len(local_calls) == 1
            assert result["bundle_id"] == f"AsyncMCP-RL/local_to_colab/{leaf}"
            assert "AsyncMCP-RL" in snippet

        assert all(call["parent_existed"] for call in mkdir_calls)
        assert all(call["parent_id"] != call["id"] for call in mkdir_calls)
        subfolder_mkdirs = [
            call for call in mkdir_calls if id_to_path[call["id"]].startswith(f"{leaf_path}/")
        ]
        assert [id_to_path[call["id"]] for call in subfolder_mkdirs] == [
            f"{leaf_path}/{rel_dir}" for rel_dir in folders
        ]
        for rel_dir in folders:
            assert f"{leaf_path}/{rel_dir}" in path_to_id, rel_dir

        assert len(upload_calls) == 35
        entry_by_source = {
            str(Path(entry["source_path"]).resolve()): entry for entry in case_entries
        }
        upload_by_rel: dict[str, dict[str, Any]] = {}
        for call in upload_calls:
            src = str(Path(call["source"]).resolve())
            if Path(src) == manifest_path.resolve():
                rel = "MANIFEST.sha256"
                expected_dir = leaf_path
            elif Path(src) == (out_dir / "upload_manifest.json").resolve():
                rel = "upload_manifest.json"
                expected_dir = leaf_path
            else:
                entry = entry_by_source.get(src)
                assert entry is not None, call
                rel = entry["relpath"]
                rel_parent = str(Path(rel).parent).replace("\\", "/")
                expected_dir = leaf_path if rel_parent == "." else f"{leaf_path}/{rel_parent}"
            assert call["folder_id"] == path_to_id[expected_dir], (rel, expected_dir)
            assert call["folder_id"] in nodes
            upload_by_rel[rel] = call
        expected_relpaths = {entry["relpath"] for entry in case_entries} | {
            "MANIFEST.sha256",
            "upload_manifest.json",
        }
        assert set(upload_by_rel) == expected_relpaths
        # Real orca shape: _extract_id picks result["file"]["id"] (not result["folder"]["id"]).
        # Every one of the 32 bundle files lands in its exact nested parent folder id.
        nested_parents = {
            "configs",
            "docs/audit",
            "patches",
            "scripts",
            "src/gate5b",
            "tests/ds_audit",
        }
        observed_nested_parents: set[str] = set()
        for entry in case_entries:
            rel = entry["relpath"]
            parent_rel = str(Path(rel).parent).replace("\\", "/")
            if parent_rel == ".":
                assert upload_by_rel[rel]["folder_id"] == leaf_id, rel
            else:
                assert parent_rel in nested_parents, (rel, parent_rel)
                observed_nested_parents.add(parent_rel)
                assert (
                    upload_by_rel[rel]["folder_id"] == path_to_id[f"{leaf_path}/{parent_rel}"]
                ), rel
                assert upload_by_rel[rel]["folder_id"] != leaf_id, rel
        assert observed_nested_parents == nested_parents
        for root_file in (
            "pyproject.toml",
            "pytest.ini",
            "MANIFEST.sha256",
            "upload_manifest.json",
        ):
            assert upload_by_rel[root_file]["folder_id"] == leaf_id, root_file
        # All 34 uploaded drive_file_ids are pairwise distinct and distinct from every folder id.
        all_upload_ids = [upload_by_rel[rel]["id"] for rel in sorted(upload_by_rel)]
        assert len(all_upload_ids) == 35
        assert len(set(all_upload_ids)) == 35
        all_folder_ids = set(nodes)
        assert set(all_upload_ids).isdisjoint(all_folder_ids)
        assert set(path_to_id.values()) == all_folder_ids

        local_manifest = json.loads(
            (out_dir / "upload_manifest.json").read_text(encoding="utf-8")
        )
        receipt = json.loads((out_dir / "upload_receipt.json").read_text(encoding="utf-8"))
        assert len(local_manifest["files"]) == 33
        assert len(receipt["files"]) == 33
        manifest_ids = {f["relpath"]: f["drive_file_id"] for f in local_manifest["files"]}
        receipt_ids = {f["relpath"]: f["drive_file_id"] for f in receipt["files"]}
        assert set(manifest_ids) == {entry["relpath"] for entry in case_entries}
        assert manifest_ids == receipt_ids
        assert all(isinstance(fid, str) and fid for fid in manifest_ids.values())
        assert all(isinstance(fid, str) and fid for fid in receipt_ids.values())
        for rel, file_id in manifest_ids.items():
            assert upload_by_rel[rel]["id"] == file_id
        assert local_manifest["drive_parent_folder"] == parent
        assert receipt["drive_parent_folder"] == parent
        assert local_manifest["manifest_drive_file_id"] == upload_by_rel["MANIFEST.sha256"]["id"]
        assert receipt["manifest_drive_file_id"] == upload_by_rel["MANIFEST.sha256"]["id"]
        assert (
            receipt["upload_manifest_drive_file_id"]
            == upload_by_rel["upload_manifest.json"]["id"]
        )
        assert receipt["destination_folder_id"] == leaf_id
        assert local_manifest["folders_required"] == folders
        assert local_manifest["files"] == receipt["files"]
        all_receipt_ids = set(manifest_ids.values()) | {
            receipt["manifest_drive_file_id"],
            receipt["upload_manifest_drive_file_id"],
        }
        assert len(all_receipt_ids) == 35
        assert all_receipt_ids == set(all_upload_ids)
        assert all_receipt_ids.isdisjoint(all_folder_ids)

    # _extract_id priority: file.id > top-level id > legacy folder.id fallback, with fail-closed guard.
    assert (
        drive_bundle._extract_id(
            {
                "file": {"id": "1NewCreatedObjectId000000001"},
                "folder": {"id": "1ParentFolderId0000000000001"},
            }
        )
        == "1NewCreatedObjectId000000001"
    )
    assert (
        drive_bundle._extract_id(
            {
                "id": "1TopLevelObjectId00000000001",
                "folder": {"id": "1ParentFolderId0000000000001"},
            }
        )
        == "1TopLevelObjectId00000000001"
    )
    assert (
        drive_bundle._extract_id({"folder": {"id": "1LegacyFolderId000000000001"}})
        == "1LegacyFolderId000000000001"
    )
    with pytest.raises(drive_bundle.DriveUploadError, match="forbidden id"):
        drive_bundle._extract_id(
            {
                "file": {"id": "1ParentFolderId0000000000001"},
                "folder": {"id": "1ParentFolderId0000000000001"},
            },
            forbidden_ids={"1ParentFolderId0000000000001"},
        )
    with pytest.raises(drive_bundle.DriveUploadError, match="forbidden id"):
        drive_bundle._extract_id(
            {"folder": {"id": "1ParentFolderId0000000000001"}},
            forbidden_ids={"1ParentFolderId0000000000001"},
        )

    _run_live_case(None, "nested_default_root")
    _run_live_case("AsyncMCP-RL", "nested_parent_async")

    def _run_broken_live_case(
        case_name: str,
        *,
        expected_match: str,
        alias_parent_on_mkdir: bool = False,
        duplicate_upload_id: bool = False,
    ) -> None:
        out_dir = tmp_path / case_name
        out_dir.mkdir(parents=True, exist_ok=True)
        case_entries = copy.deepcopy(entries)
        manifest_path = drive_bundle.write_manifest_file(out_dir, case_entries)
        manifest_sha256 = drive_bundle.sha256_file(manifest_path)
        leaf = f"2026-12-15_0500_f11cad0_{case_name}"
        bundle_id = f"{drive_bundle.DRIVE_ROOT_FOLDER}/{leaf}"
        upload_manifest: dict[str, Any] = {
            "schema_version": "gate5b_drive_upload_v1",
            "bundle": bundle,
            "tag": tag,
            "bundle_id": bundle_id,
            "leaf_folder": leaf,
            "drive_root_folder": drive_bundle.DRIVE_ROOT_FOLDER,
            "manifest_sha256": manifest_sha256,
            "folders_required": folders,
            "num_files": len(case_entries),
            "files": [
                {
                    "relpath": e["relpath"],
                    "bytes": e["bytes"],
                    "sha256": e["sha256"],
                    "drive_file_id": None,
                }
                for e in case_entries
            ],
        }
        folder_mime = "application/vnd.google-apps.folder"
        seed_root_id = "1BrokenSeedLocalRoot0000000001"
        nodes: dict[str, dict[str, Any]] = {
            seed_root_id: {
                "name": drive_bundle.DRIVE_ROOT_FOLDER,
                "parent_id": "root",
                "mimeType": folder_mime,
            }
        }
        children: dict[str, list[dict[str, Any]]] = {
            "root": [
                {
                    "id": seed_root_id,
                    "name": drive_bundle.DRIVE_ROOT_FOLDER,
                    "mimeType": folder_mime,
                }
            ]
        }
        seq = {"folder": 0, "file": 0}

        def _broken_drive_json(
            orca_bin: str, args: list[str], *, account: str | None = None
        ) -> Any:
            if args[0] == "list":
                return {"files": list(children.get(args[1], []))}
            if args[0] == "mkdir":
                name = args[1]
                parent_id = args[args.index("--in") + 1] if "--in" in args else "root"
                if alias_parent_on_mkdir:
                    # Broken response: created id aliases the parent folder id.
                    return {
                        "file": {"id": parent_id, "name": name, "mimeType": folder_mime},
                        "folder": {
                            "id": parent_id,
                            "name": nodes.get(parent_id, {}).get("name", "My Drive"),
                        },
                    }
                seq["folder"] += 1
                new_id = f"1BrokenFolder{seq['folder']:02d}" + "0" * 20
                nodes[new_id] = {
                    "name": name,
                    "parent_id": parent_id,
                    "mimeType": folder_mime,
                }
                children.setdefault(parent_id, []).append(
                    {"id": new_id, "name": name, "mimeType": folder_mime}
                )
                return {
                    "file": {"id": new_id, "name": name, "mimeType": folder_mime},
                    "folder": {
                        "id": parent_id,
                        "name": nodes.get(parent_id, {}).get("name", "My Drive"),
                    },
                }
            if args[0] == "upload":
                source_path = args[1]
                folder_id = args[args.index("--folder") + 1]
                seq["file"] += 1
                if duplicate_upload_id:
                    new_id = "1BrokenDuplicateFileId000001"
                else:
                    new_id = f"1BrokenFile{seq['file']:03d}" + "0" * 20
                return {
                    "file": {"id": new_id, "name": Path(source_path).name},
                    "folder": {
                        "id": folder_id,
                        "name": nodes.get(folder_id, {}).get("name", "bundle"),
                    },
                }
            raise AssertionError(f"unexpected orca drive args: {args}")

        monkeypatch.setattr(drive_bundle, "_drive_json", _broken_drive_json)
        with pytest.raises(drive_bundle.DriveUploadError, match=expected_match):
            drive_bundle.execute_live_upload(
                entries=case_entries,
                folders=folders,
                bundle_id=bundle_id,
                leaf_name=leaf,
                out_dir=out_dir,
                manifest_path=manifest_path,
                manifest_sha256=manifest_sha256,
                upload_manifest=upload_manifest,
                orca_bin="orca",
                account=None,
                parent_folder=None,
            )
        assert not (out_dir / "upload_receipt.json").exists()

    _run_broken_live_case(
        "broken_parent_alias_mkdir",
        expected_match="forbidden id",
        alias_parent_on_mkdir=True,
    )
    _run_broken_live_case(
        "broken_duplicate_upload_ids",
        expected_match="duplicate",
        duplicate_upload_id=True,
    )

    # CLI dry-run reflects --parent-folder in upload_manifest.json and colab_apply_snippet.sh.
    dry_out = tmp_path / "parent_cli_dry_run"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "drive_upload_bundle.py"),
            "--bundle",
            "gate5b",
            "--dry-run",
            "--parent-folder",
            "AsyncMCP-RL",
            "--out-dir",
            str(dry_out),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    dry_manifest = json.loads((dry_out / "upload_manifest.json").read_text(encoding="utf-8"))
    assert dry_manifest["drive_parent_folder"] == "AsyncMCP-RL"
    assert dry_manifest["bundle_id"].startswith("AsyncMCP-RL/local_to_colab/")
    assert "AsyncMCP-RL" in dry_manifest["colab_snippet"]
    assert "AsyncMCP-RL" in (dry_out / "colab_apply_snippet.sh").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 11. Step 1.5 AWM real loop wiring & anti-false-green tests
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1, 2, 3]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return ""

    def apply_chat_template(self, messages: Any, tools: Any = None, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        return json.dumps(messages, ensure_ascii=False)


def _fake_topk_rows(n: int, k: int = 64):
    logits = np.arange(1, k, dtype=np.float64)
    logits = logits - logits.max()
    lp = logits - math.log(float(np.exp(logits).sum()))
    lp_full = np.concatenate([lp, [-np.inf]]).astype(np.float32)
    ids = np.tile(np.arange(k, dtype=np.int32), (n, 1))
    lps = np.tile(lp_full, (n, 1))
    return ids, lps, np.ones(n, dtype=np.bool_)


class _FakeGenerator:
    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)
        self.turn = 0

    async def generate(self, **kwargs: Any) -> Any:
        idx = self.turn
        self.turn += 1
        text = self.texts[min(idx, len(self.texts) - 1)]
        n = 3
        ids, lps, comp = _fake_topk_rows(n)
        return SimpleNamespace(
            token_ids=[10 + idx * 10 + i for i in range(n)],
            log_probs=[-0.2] * n,
            extra_fields={
                "text": text,
                "response_topk_ids": ids,
                "response_topk_log_probs": lps,
                "response_support_complete": comp,
            },
        )


def _make_mock_awm_transport(holder: dict[str, Any]):
    def transport(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        client = holder["client"]
        if endpoint == "/reset":
            db_path = client.db_path
            if db_path.exists():
                db_path.unlink()
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT)")
            conn.execute("INSERT INTO orders VALUES (42, 'open')")
            conn.commit()
            conn.close()
            return {
                "session_id": "sess_awm_1",
                "task": "List tables and update order 42 status to shipped.",
                "tools": [
                    {"type": "function", "function": {"name": "list_tables", "description": "list tables", "parameters": {"type": "object", "properties": {}}}},
                    {"type": "function", "function": {"name": "update_order", "description": "update order", "parameters": {"type": "object", "properties": {"id": {"type": "integer"}, "status": {"type": "string"}}}}},
                ],
                "init_db_hash": "",
            }
        if endpoint == "/call_tool":
            tool = str(payload.get("tool_name"))
            args = dict(payload.get("arguments") or {})
            turn = int(payload.get("turn_idx", 0))
            if tool == "list_tables":
                return {
                    "obs_text": '{"tables": ["orders"]}',
                    "record": {"turn_idx": turn, "tool_name": tool, "reward_type": "ok", "http_status": 200},
                    "is_infra_5xx": False,
                }
            if tool == "update_order":
                conn = sqlite3.connect(client.db_path)
                conn.execute("UPDATE orders SET status=? WHERE id=?", (args.get("status"), args.get("id")))
                conn.commit()
                conn.close()
                return {
                    "obs_text": json.dumps({"updated": 1}),
                    "record": {"turn_idx": turn, "tool_name": tool, "reward_type": "ok", "http_status": 200},
                    "is_infra_5xx": False,
                }
            if tool == "app_error_tool":
                return {
                    "obs_text": '{"error": "application exception while parsing payload"}',
                    "record": {"turn_idx": turn, "tool_name": tool, "reward_type": "http_500_app", "http_status": 500},
                    "is_infra_5xx": False,
                }
            if tool == "timeout_tool":
                return {
                    "obs_text": '{"error": "connection timeout"}',
                    "record": {"turn_idx": turn, "tool_name": tool, "reward_type": "transport_timeout", "http_status": None},
                    "is_infra_5xx": True,
                }
            return {
                "obs_text": '{"error": "unknown tool"}',
                "record": {"turn_idx": turn, "tool_name": tool, "reward_type": "tool_not_found", "http_status": 404},
                "is_infra_5xx": False,
            }
        if endpoint in ("/verify_and_close", "/verify"):
            return {
                "r_task": 1.0,
                "is_infra_5xx": False,
                "ever_mutated_db": True,
                "had_hallucinated_tool": False,
                "verify_dump": {
                    "reward_type": "complete",
                    "reward": 1.0,
                    "verify_result": {"result": "complete", "execution_status": "success"},
                },
            }
        if endpoint == "/list_tools":
            return {
                "tools": [
                    {"type": "function", "function": {"name": "list_tables", "description": "list tables", "parameters": {"type": "object", "properties": {}}}},
                ]
            }
        if endpoint == "/close":
            return {"ok": True}
        raise AssertionError(f"unexpected endpoint {endpoint}")

    return transport


def test_awm_agent_loop_full_mock_roundtrip_to_1step_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    holder: dict[str, Any] = {}
    transport = _make_mock_awm_transport(holder)

    def factory(**kwargs: Any) -> Any:
        client = env_adapter.AWMEnvClient(**kwargs)
        holder["client"] = client
        return client

    texts = [
        '<tool_call>{"name": "list_tables", "arguments": {}}</tool_call>',
        '<tool_call>{"name": "update_order", "arguments": {"id": 42, "status": "shipped"}}</tool_call>',
        "Order 42 has been updated to shipped.",
    ]
    loop = awm_agent_loop.AWMMCPAgentLoop(
        trainer_config={"gate5b": {"inject_fault_5xx": False}},
        tokenizer=_FakeTokenizer(),
        generator=_FakeGenerator(texts),
        env_client_factory=factory,
        transport=transport,
        shm_root=tmp_path,
        max_assistant_turns=6,
    )
    out = asyncio.run(
        loop.run(
            {"temperature": 1.0},
            raw_prompt=[{"role": "user", "content": "List tables and update order 42."}],
            extra_info={"scenario": "orders_env", "task_idx": 0, "boundary_mode": "normal", "agent_name": "awm_mcp_agent"},
            prompt_id="p0",
            traj_id="t0",
            index=1,
        )
    )
    # /dev/shm (tmp_path) isolation: session dir created under tmp_path and removed by close().
    assert list(tmp_path.iterdir()) == []
    assert loop.last_shm_clean is not None and loop.last_shm_clean["clean"] is True
    ex = out.extra_fields
    assert ex["awm_tool_calls_total"] == 2
    assert len(ex["tool_records"]) == 2
    assert ex["verifier_invoked"] is True
    assert ex["terminal_state_ok"] is True
    assert ex["ever_mutated_db"] is True
    assert ex["infra_5xx"] is False
    assert ex["error_classifier_version"] == ERROR_CLASSIFIER_VERSION
    traj = ex["gate5b_traj"]
    assert traj["prompt_id"] == "p0" and traj["traj_id"] == "t0"
    assert traj["r_task"] == 1.0 and traj["error_classifier_version"] == ERROR_CLASSIFIER_VERSION
    assert len(traj["turns"]) == 3
    assert traj["turns"][0]["is_tool_turn"] is True and len(traj["turns"][0]["tool_records"]) == 1
    assert traj["turns"][1]["is_tool_turn"] is True and len(traj["turns"][1]["tool_records"]) == 1
    assert traj["turns"][2]["is_tool_turn"] is False
    # Multi-turn response topk accumulation + observation dummy rows.
    assert "response_topk_ids" in ex and "response_topk_log_probs" in ex
    ids_arr = ex["response_topk_ids"]
    lp_arr = ex["response_topk_log_probs"]
    comp_arr = ex["response_support_complete"]
    assert len(ids_arr) == len(lp_arr) == len(comp_arr) == len(out.response_mask)
    assistant_pos = [i for i, m in enumerate(out.response_mask) if int(m) == 1]
    obs_pos = [i for i, m in enumerate(out.response_mask) if int(m) == 0]
    assert assistant_pos and obs_pos
    for pos in obs_pos:
        assert list(ids_arr[pos]) == list(range(64))
        assert torch.allclose(torch.tensor(lp_arr[pos]), torch.full((64,), -math.log(64)), atol=1e-5)
        assert bool(comp_arr[pos]) is True
    stats = p0_contracts.assert_topk_contract(
        ids_arr[assistant_pos], lp_arr[assistant_pos], comp_arr[assistant_pos]
    )
    assert stats["dup_slot_rows"] == 0.0
    # compute_score roundtrip
    score = reward.compute_score("awm", "Order 42 has been updated to shipped.", extra_info=dict(ex))
    assert score["r_task"] == 1.0
    assert score["verifier_invoked"] is True
    assert score["gate5b_traj_present"] is True
    assert score["awm_tool_calls_total"] == 2
    assert score["error_classifier_version"] == "gate5b_errcls_v1"
    # v1_advantage_hook invocation with gate5b_traj from reward_extra_info.
    monkeypatch.setenv("GATE5B_ENABLE_PLUGIN", "1")
    gate5b_register.reset_advantage_hook_stats()
    traj0 = score["gate5b_traj"]
    traj1 = copy.deepcopy(traj0)
    traj1["traj_id"] = "t1"
    traj1["r_task"] = -1.0
    adv, ret = gate5b_register.v1_advantage_hook(
        config={"algorithm": {"adv_estimator": "gvpo_turn_drgrpo"}, "gate5b": {"b_exec_enabled": False}},
        extra_fields=[
            {"reward_extra_info": {"gate5b_traj": traj0}},
            {"reward_extra_info": {"gate5b_traj": traj1}},
        ],
        response_mask=torch.ones(2, len(out.response_mask)),
    )
    hook_stats = gate5b_register.get_advantage_hook_stats()
    assert hook_stats["call_count"] == 1
    assert hook_stats["gvpo_taca_invoked"] is True
    assert hook_stats["last_metrics"] is not None and hook_stats["last_metrics"]["kept_groups"] == 1.0
    assert adv.shape == (2, len(out.response_mask)) and torch.equal(adv, ret)
    assert torch.isfinite(adv).all()
    # evaluate_1step_evidence full roundtrip PASS.
    evidence = {
        "config": {
            "top_k": 63, "top_p": 1.0, "topk_log_probs": 64, "max_logprobs": 64,
            "logprobs_mode": "processed_logprobs", "lora_alpha": 32, "lora_rank": 32,
            "seed": 2026, "lr": 1.0e-5, "lr_warmup_steps": 0, "lr_scheduler_type": "constant",
        },
        "lora_alpha": 32,
        "topk_check": {
            "dup_slot_rows": stats["dup_slot_rows"],
            "rank64_neginf_frac": stats["rank64_neginf_frac"],
            "sc_support_aligned": stats["sc_support_aligned"],
            "sc_support_unknown": stats["sc_support_unknown"],
            "q_mass_mean": stats["q_mass_mean"],
            "unaligned_token_count": int(round((1.0 - stats["sc_support_aligned"]) * len(assistant_pos))),
        },
        "partitions": {
            "injected_5xx_key": "u5xx_0_0",
            "failure_keys": ["u5xx_0_0"],
            "finished": {"p0_t0": {"r_task": score["r_task"], "infra_5xx": False}},
            "finished_keys": ["p0_t0"],
        },
        "shm": {"clean": True, "residual": []},
        "awm": {
            "awm_tool_calls_total": score["awm_tool_calls_total"],
            "tool_records_total": len(ex["tool_records"]),
            "trajectory_consistency_ok": True,
            "gate5b_traj_present_all": bool(score["gate5b_traj_present"]),
            "gvpo_taca_invoked": bool(hook_stats["gvpo_taca_invoked"]),
            "adv_hook_num_records": 2,
            "num_adv_hook_calls": 1,
            "adv_hook_kept_records": 1,
            "adv_hook_finite": True,
            "adv_hook_degenerate_all_equal": False,
            "verifier_invoked": bool(score["verifier_invoked"]),
            "r_task_values": [score["r_task"]],
            "all_minus_one_verified_by_real_tool_calls": False,
        },
    }
    verdict = step1.evaluate_1step_evidence(evidence)
    assert verdict["passed"] is True, verdict

    # http_500_app stays a real trajectory; explicit infra 5xx routes to failure_keys.
    app_loop = awm_agent_loop.AWMMCPAgentLoop(
        trainer_config={"gate5b": {"inject_fault_5xx": False}},
        tokenizer=_FakeTokenizer(),
        generator=_FakeGenerator(
            [
                '<tool_call>{"name": "app_error_tool", "arguments": {}}</tool_call>',
                "The tool hit an application error; I cannot confirm the update.",
            ]
        ),
        env_client_factory=factory,
        transport=transport,
        shm_root=tmp_path,
        max_assistant_turns=3,
    )
    app_out = asyncio.run(
        app_loop.run(
            {"temperature": 1.0},
            raw_prompt=[{"role": "user", "content": "do app error tool"}],
            extra_info={"scenario": "orders_env", "task_idx": 0, "boundary_mode": "normal"},
            prompt_id="p_app",
            traj_id="t_app",
            index=1,
        )
    )
    assert app_out.extra_fields["tool_records"][0]["reward_type"] == "http_500_app"
    assert app_out.extra_fields["infra_5xx"] is False
    app_score = reward.compute_score("awm", "done", extra_info=dict(app_out.extra_fields))
    assert app_score["http_500_app_count"] == 1
    assert app_score["infra_5xx"] is False and "r_task" in app_score

    infra_loop = awm_agent_loop.AWMMCPAgentLoop(
        trainer_config={"gate5b": {"inject_fault_5xx": False}},
        tokenizer=_FakeTokenizer(),
        generator=_FakeGenerator(['<tool_call>{"name": "timeout_tool", "arguments": {}}</tool_call>']),
        env_client_factory=factory,
        transport=transport,
        shm_root=tmp_path,
        max_assistant_turns=2,
    )
    infra_out = asyncio.run(
        infra_loop.run(
            {"temperature": 1.0},
            raw_prompt=[{"role": "user", "content": "timeout"}],
            extra_info={"scenario": "orders_env", "task_idx": 0, "boundary_mode": "normal"},
            prompt_id="p_infra",
            traj_id="t_infra",
            index=1,
        )
    )
    assert infra_out.extra_fields["infra_5xx"] is True
    infra_score = reward.compute_score("awm", "", extra_info=dict(infra_out.extra_fields))
    assert infra_score["infra_5xx"] is True and "r_task" not in infra_score
    routed = p0_contracts.route_trajectory_partitions([{"key": "infra_key", "reward_extra_info": infra_score}])
    assert "infra_key" in routed["failure_keys"] and "infra_key" not in routed["finished"]

    # Controlled 5xx fault injection via config flag on designated sample index 0.
    fault_loop = awm_agent_loop.AWMMCPAgentLoop(
        trainer_config={"gate5b": {"inject_fault_5xx": True}},
        tokenizer=_FakeTokenizer(),
        generator=_FakeGenerator(["should not be used"]),
        env_client_factory=factory,
        transport=transport,
        shm_root=tmp_path,
        max_assistant_turns=2,
    )
    fault_out = asyncio.run(
        fault_loop.run(
            {"temperature": 1.0},
            raw_prompt=[{"role": "user", "content": "fault"}],
            extra_info={"scenario": "orders_env", "task_idx": 0, "boundary_mode": "normal"},
            prompt_id="p_fault",
            traj_id="t_fault",
            index=0,
        )
    )
    assert fault_out.extra_fields["infra_5xx"] is True
    assert fault_out.extra_fields["awm_tool_calls_total"] == 0
    fault_score = reward.compute_score("awm", "", extra_info=dict(fault_out.extra_fields))
    assert fault_score["infra_5xx"] is True and "r_task" not in fault_score
    assert list(tmp_path.iterdir()) == []


def test_1step_anti_false_green_rejections() -> None:
    base = _good_1step_evidence()
    assert step1.evaluate_1step_evidence(base)["passed"] is True
    for field, val, check_name in (
        ("awm_tool_calls_total", 0, "awm_tool_calls_positive"),
        ("tool_records_total", 0, "tool_records_positive"),
        ("trajectory_consistency_ok", False, "trajectory_consistency"),
        ("gate5b_traj_present_all", False, "gate5b_traj_present_all"),
        ("gvpo_taca_invoked", False, "gvpo_taca_invoked"),
        ("adv_hook_num_records", 0, "gvpo_taca_records_positive"),
        ("adv_hook_finite", False, "gvpo_taca_finite"),
        ("verifier_invoked", False, "awm_verifier_invoked"),
    ):
        ev = copy.deepcopy(base)
        ev["awm"][field] = val
        verdict = step1.evaluate_1step_evidence(ev)
        assert verdict["passed"] is False
        assert verdict["checks"][check_name] is False
    # all -1.0 unverified rejected; verified real-all-fail accepted only with tool calls + verifier.
    ev_minus = copy.deepcopy(base)
    ev_minus["awm"]["r_task_values"] = [-1.0, -1.0]
    ev_minus["awm"]["all_minus_one_verified_by_real_tool_calls"] = False
    v_minus = step1.evaluate_1step_evidence(ev_minus)
    assert v_minus["passed"] is False
    assert v_minus["checks"]["r_task_not_unverified_all_minus_one"] is False
    ev_minus["awm"]["all_minus_one_verified_by_real_tool_calls"] = True
    assert step1.evaluate_1step_evidence(ev_minus)["passed"] is True
    ev_minus_zero_calls = copy.deepcopy(ev_minus)
    ev_minus_zero_calls["awm"]["awm_tool_calls_total"] = 0
    assert step1.evaluate_1step_evidence(ev_minus_zero_calls)["passed"] is False
    ev_empty = copy.deepcopy(base)
    ev_empty["awm"]["r_task_values"] = []
    assert step1.evaluate_1step_evidence(ev_empty)["passed"] is False
    # Regression: reward counter cannot mask zero real tool_records.
    ev_no_records = copy.deepcopy(base)
    ev_no_records["awm"]["tool_records_total"] = 0
    ev_no_records["awm"]["awm_tool_calls_total"] = 2
    v_no_records = step1.evaluate_1step_evidence(ev_no_records)
    assert v_no_records["passed"] is False
    assert v_no_records["checks"]["tool_records_positive"] is False
    assert v_no_records["checks"]["tool_calls_match_records"] is False


def test_v1_advantage_hook_fails_closed_without_gate5b_traj(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATE5B_ENABLE_PLUGIN", "1")
    gate5b_register.reset_advantage_hook_stats()
    with pytest.raises(RuntimeError, match="gate5b fail-closed"):
        gate5b_register.v1_advantage_hook(
            data=SimpleNamespace(partition_id="train"),
            batch_keys=["p0_0_0"],
            response_mask=torch.ones(1, 4),
            config={"algorithm": {"adv_estimator": "gvpo_turn_drgrpo"}},
        )
    stats = gate5b_register.get_advantage_hook_stats()
    assert stats["call_count"] == 1 and stats["failure_count"] == 1
    assert stats["gvpo_taca_invoked"] is False
    with pytest.raises(RuntimeError, match="gate5b fail-closed"):
        gate5b_register.v1_advantage_hook(
            extra_fields=[{"reward_extra_info": {}}],
            response_mask=torch.ones(1, 4),
            config={"algorithm": {"adv_estimator": "gvpo_turn_drgrpo"}},
        )
    # allow_fallback is allowed only for non-gvpo configs.
    fallback = gate5b_register.v1_advantage_hook(
        config={"algorithm": {"adv_estimator": "grpo"}},
        extra_fields=[],
        response_mask=torch.ones(1, 4),
        allow_fallback=True,
    )
    assert fallback is None


def test_step15_configs_model_path_bootstrap_and_pytest_discovery(tmp_path: Path) -> None:
    colab, autodl = _load(COLAB), _load(AUTODL)
    for cfg in (colab, autodl):
        assert _get(cfg, "trainer.total_training_steps") == 1
        assert _get(cfg, "actor_rollout_ref.actor.optim.total_training_steps") == 1
        assert _get(cfg, "actor_rollout_ref.rollout.agent.default_agent_loop") == "awm_mcp_agent"
        assert _get(cfg, "actor_rollout_ref.rollout.agent.agent_loop_config_path") == "configs/gate5b_agent_loop.yaml"
    agent_cfg = yaml.safe_load((ROOT / "configs" / "gate5b_agent_loop.yaml").read_text(encoding="utf-8"))
    assert isinstance(agent_cfg, list) and len(agent_cfg) == 1
    assert agent_cfg[0]["name"] == "awm_mcp_agent"
    assert agent_cfg[0]["_target_"] == "gate5b.awm_agent_loop.AWMMCPAgentLoop"
    assert agent_cfg[0]["max_assistant_turns"] == 8
    # resolve_model_path precedence
    assert gate5b_runner.resolve_model_path("/tmp/custom-model") == "/tmp/custom-model"
    old_env = os.environ.get("GATE5B_MODEL_PATH")
    try:
        os.environ["GATE5B_MODEL_PATH"] = "/content/hf_models/custom"
        assert gate5b_runner.resolve_model_path() == "/content/hf_models/custom"
        os.environ.pop("GATE5B_MODEL_PATH", None)
        assert gate5b_runner.resolve_model_path() == "Qwen/Qwen3-4B-Instruct-2507"
    finally:
        if old_env is None:
            os.environ.pop("GATE5B_MODEL_PATH", None)
        else:
            os.environ["GATE5B_MODEL_PATH"] = old_env
    # drive bundle dry-run includes new Stage A files and <= 570 KB.
    out_dir = tmp_path / "s15_upload"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "drive_upload_bundle.py"), "--bundle", "gate5b", "--dry-run", "--out-dir", str(out_dir)],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    manifest = json.loads((out_dir / "upload_manifest.json").read_text(encoding="utf-8"))
    rels = {f["relpath"] for f in manifest["files"]}
    for required in (
        "src/gate5b/awm_agent_loop.py",
        "configs/gate5b_agent_loop.yaml",
        "scripts/colab_bootstrap_verl.sh",
        "pytest.ini",
    ):
        assert required in rels, required
    assert all(f["bytes"] <= 570 * 1024 for f in manifest["files"])
    # bootstrap script references pinned commits, DEC-009 verification, patch validation and model check.
    boot = (ROOT / "scripts" / "colab_bootstrap_verl.sh").read_text(encoding="utf-8")
    for needle in (
        "9cd40aac10c2412ddb31fcc1728a14d0501e83a4",
        "be4c71432b20570e2748c1c940ab942850a5ee60",
        "sha256sum -c MANIFEST.sha256",
        "validate_verl_patch.py",
        "GATE5B_MODEL_PATH",
        "verl_gate5b_1step.py",
    ):
        assert needle in boot, needle
    # pytest.ini enables bare directory collection.
    ini_text = (ROOT / "pytest.ini").read_text(encoding="utf-8")
    assert "python_files = test_*.py gate5b_smoke.py" in ini_text
    assert "testpaths = tests/ds_audit" in ini_text
    collect = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/ds_audit/", "--collect-only", "-q"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120,
    )
    assert collect.returncode == 0, collect.stderr
    assert "gate5b_smoke.py" in collect.stdout and "test_bf16_merge_ulp.py" in collect.stdout


def test_awm_env_client_hash_dup_error_classes_and_verify_fail_closed(tmp_path: Path) -> None:
    holder: dict[str, Any] = {}
    transport = _make_mock_awm_transport(holder)
    client = env_adapter.AWMEnvClient(shm_root=tmp_path, transport=transport)
    holder["client"] = client
    try:
        reset = client.reset(scenario="orders_env", task_idx=0, boundary_mode="normal", seed=0)
        assert len(reset["tools"]) == 2 and reset["session_id"] == "sess_awm_1"
        r1 = client.call_tool("list_tables", {}, turn_idx=0)
        r2 = client.call_tool("list_tables", {}, turn_idx=1)
        assert r1["record"].is_dup_noop is False
        assert r2["record"].is_dup_noop is True
        assert r1["record"].db_hash_before == r1["record"].db_hash_after
        assert len(r1["record"].db_hash_before) == 64
        r3 = client.call_tool("update_order", {"id": 42, "status": "shipped"}, turn_idx=2)
        assert r3["record"].db_hash_before != r3["record"].db_hash_after
        assert client.ever_mutated_db is True
        app_err = client.call_tool("app_error_tool", {}, turn_idx=3)
        assert app_err["record"].reward_type == "http_500_app"
        assert app_err["is_infra_5xx"] is False and client.infra_5xx is False
        infra = client.call_tool("timeout_tool", {}, turn_idx=4)
        assert infra["record"].reward_type == "infra_5xx"
        assert infra["is_infra_5xx"] is True and client.infra_5xx is True
        ver = client.verify_terminal("Order 42 updated.")
        assert ver["verifier_invoked"] is True and ver["terminal_state_ok"] is True
        assert ver["r_task"] == 1.0
        traj = client.record(prompt_id="p", traj_id="t", response_len=2, response_mask=[1, 0], tool_token_mask=[1, 0])
        assert traj.prompt_id == "p" and traj.error_classifier_version == ERROR_CLASSIFIER_VERSION
        assert traj.is_infra_5xx is True and traj.r_task == 1.0
    finally:
        client.close()
    assert not client.sqlite_dir.exists()
    assert list(tmp_path.iterdir()) == []
    # verify_terminal missing r_task is fail-closed (no default -1.0 false-green).
    bad_transport = lambda endpoint, payload: {"task": "x", "tools": [], "session_id": "s"} if endpoint == "/reset" else {}
    client2 = env_adapter.AWMEnvClient(shm_root=tmp_path, transport=bad_transport)
    try:
        client2.reset("env", 0)
        with pytest.raises(RuntimeError, match="missing r_task"):
            client2.verify_terminal("done")
    finally:
        client2.close()
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# 12. DEC-010 quarantine / seed=2026 / max_prompt_length=4096 / abs paths
# ---------------------------------------------------------------------------


def test_dec010_quarantine_round_robin_and_ray_abs_paths(tmp_path: Path) -> None:
    assert env_adapter.MIN_TASK_TEXT_CHARS == 20
    assert env_adapter.QUARANTINED_TRAIN_TASKS == frozenset(
        {
            ("personal_finance_management_1", 4),
            ("q_a_knowledge_base_1", 1),
            ("social_bookmarking_1", 9),
        }
    )
    # Frozen CSV remains immutable and unchanged; quarantine is applied in memory by the runner.
    frozen = env_adapter.assert_frozen_sha256()
    assert all(v["ok"] for v in frozen.values())
    import csv

    with open(ROOT / "data" / "frozen" / "awm_train_candidates.csv", newline="", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))
    clean_rows, quarantined_rows = env_adapter.filter_quarantined_train_rows(raw_rows)
    assert len(raw_rows) == 6107
    assert len(clean_rows) == 6104 and len(quarantined_rows) == 3
    qkeys = {(str(r["scenario"]), int(r["task_idx"])) for r in quarantined_rows}
    assert qkeys == set(env_adapter.QUARANTINED_TRAIN_TASKS)
    assert all(len(r["task"].strip()) >= 20 for r in clean_rows)

    # prepare_gate5b_prompt_jsonl: round-robin distinct scenarios + max_num_tools=42 + quarantine.
    out_dir = tmp_path / "prompts"
    info = gate5b_runner.prepare_gate5b_prompt_jsonl(
        out_dir, limit=16, source_csv=ROOT / "data" / "frozen" / "awm_train_candidates.csv"
    )
    rows = [json.loads(line) for line in Path(info["path"]).read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 16
    assert len({row["extra_info"]["scenario"] for row in rows}) == 16
    assert info["distinct_scenarios"] == 16 and info["round_robin"] is True
    assert info["max_num_tools"] == 42 and info["quarantined_count"] == 3
    assert info["num_tools_filtered_count"] > 0
    assert all((row["extra_info"]["scenario"], row["extra_info"]["task_idx"]) not in qkeys for row in rows)
    assert all(int(row["extra_info"]["num_tools_declared"]) <= 42 for row in rows)

    # Hydra compose resolves reward/agent-loop paths to absolute existing files and preserves return_raw_chat.
    fake_verl = tmp_path / "fake_verl"
    cfg_dir = fake_verl / "verl" / "trainer" / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "ppo_trainer.yaml").write_text(
        "defaults: []\n"
        "seed: 42\n"
        "data:\n"
        "  max_prompt_length: 512\n"
        "  max_response_length: 512\n"
        "actor_rollout_ref:\n"
        "  rollout:\n"
        "    prompt_length: ${oc.select:data.max_prompt_length,512}\n"
        "    response_length: ${oc.select:data.max_response_length,512}\n",
        encoding="utf-8",
    )
    composed = gate5b_runner.compose_verl_config(
        fake_verl,
        COLAB,
        tmp_path / "composed_out",
        {
            "trainer.total_training_steps": 1,
            "data.train_files": info["path"],
            "data.val_files": info["path"],
        },
    )
    cfg = yaml.safe_load(composed.read_text(encoding="utf-8"))
    for dotted in (
        "custom_reward_function.path",
        "reward.custom_reward_function.path",
        "actor_rollout_ref.rollout.agent.agent_loop_config_path",
    ):
        val = _get(cfg, dotted)
        assert Path(val).is_absolute() and Path(val).exists(), (dotted, val)
    assert _get(cfg, "custom_reward_function.path") == str((ROOT / "src" / "gate5b" / "reward.py").resolve())
    assert _get(cfg, "actor_rollout_ref.rollout.agent.agent_loop_config_path") == str(
        (ROOT / "configs" / "gate5b_agent_loop.yaml").resolve()
    )
    assert _get(cfg, "data.return_raw_chat") is True
    assert _get(cfg, "data.seed") == 2026
    assert _get(cfg, "data.max_prompt_length") == 4096
    assert _get(cfg, "data.max_response_length") == 2048
    assert _get(cfg, "actor_rollout_ref.rollout.prompt_length") == 4096
    assert _get(cfg, "actor_rollout_ref.rollout.response_length") == 2048
    assert _get(cfg, "actor_rollout_ref.rollout.seed") == 2026
    for seed_path in (
        "actor_rollout_ref.actor.fsdp_config.seed",
        "actor_rollout_ref.actor.data_loader_seed",
        "actor_rollout_ref.ref.fsdp_config.seed",
        "critic.fsdp.seed",
        "critic.data_loader_seed",
        "reward.reward_model.rollout.seed",
    ):
        assert _get(cfg, seed_path) == 2026, seed_path
    runtime_env = _get(cfg, "ray_kwargs.ray_init.runtime_env.env_vars")
    assert Path(runtime_env["GATE5B_EVIDENCE_DIR"]).is_absolute()
    assert runtime_env["GATE5B_EVIDENCE_DIR"].endswith("_runtime_evidence")
    # Return_raw_chat explicitly locked in both overlays.
    for cfg_path in (COLAB, AUTODL):
        c = _load(cfg_path)
        assert _get(c, "data.return_raw_chat") is True
        assert _get(c, "data.seed") == 2026
        assert _get(c, "actor_rollout_ref.rollout.seed") == 2026
        assert _get(c, "data.max_prompt_length") == 4096


def test_dec010_clean_awm_stage12_dedup_verifiers_and_short_task_filter(tmp_path: Path) -> None:
    import clean_awm_stage12 as clean12

    runner = tmp_path / "fake_verifier_runner.py"
    runner.write_text(
        "import json, sys\nsys.stdin.read()\nprint(json.dumps({'execution_status': 'success', 'result': 'incomplete'}))\n",
        encoding="utf-8",
    )
    tasks = [
        {"task_idx": 0, "task": "Update the customer order status to shipped and confirm completion."},
        {"task_idx": 1, "task": "Ident"},  # malformed short text
        {"task_idx": 2, "task": "Create a new support ticket for the reported billing discrepancy."},
        {"task_idx": 3, "task": "Delete the obsolete draft record from the archive table safely."},
    ]
    vcode = "def verify_task_completion():\n    return False\n"
    verifiers = [
        {"task_idx": 0, "verification": {"code": vcode}},
        {"task_idx": 0, "verification": {"code": vcode}},  # duplicate must not double-count
        {"task_idx": 1, "verification": {"code": vcode}},
        {"task_idx": 2, "verification": {"code": vcode}},
        {"task_idx": 2, "verification": {"code": vcode}},
        # task_idx 3 intentionally has no verifier -> verifier_error
    ]
    args = (
        "demo_scenario",
        {"tables": [{"ddl": "CREATE TABLE t (id INTEGER)"}]},
        {"tables": [{"insert_statements": ["INSERT INTO t VALUES (1)"]}]},
        "x = 1\n",
        tasks,
        verifiers,
        str(runner),
        str(tmp_path),
        True,
    )
    result = clean12.check_one_scenario(args)
    assert result["stage1_pass"] is True
    assert result["malformed_short_task_tasks"] == [1]
    assert result["verifier_error_tasks"] == [3]
    assert result["null_action_fp_tasks"] == []
    assert result["clean_tasks"] == [0, 2]
    assert result["duplicate_verifiers_ignored"] == [0, 2]
    checked = (
        len(result["clean_tasks"])
        + len(result["null_action_fp_tasks"])
        + len(result["verifier_error_tasks"])
        + len(result["malformed_short_task_tasks"])
    )
    assert checked == 4
    assert not (set(result["clean_tasks"]) & set(result["null_action_fp_tasks"]))
    assert not (set(result["clean_tasks"]) & set(result["verifier_error_tasks"]))
    assert not (set(result["null_action_fp_tasks"]) & set(result["verifier_error_tasks"]))
    assert not (set(result["clean_tasks"]) & set(result["malformed_short_task_tasks"]))


# ---------------------------------------------------------------------------
# 13. Addendum #2: real evidence/report producers + OpenEnv protocol + multi-arm KL
# ---------------------------------------------------------------------------


def _fake_composed_cfg_1step() -> dict:
    return {
        "actor_rollout_ref": {
            "actor": {
                "optim": {
                    "lr": 1.0e-5,
                    "lr_warmup_steps": 0,
                    "lr_scheduler_type": "constant",
                    "min_lr_ratio": 0.5,
                }
            },
            "model": {"lora_alpha": 32, "lora_rank": 32},
            "rollout": {
                "top_k": 63,
                "top_p": 1.0,
                "topk_log_probs": 64,
                "logprobs_mode": "processed_logprobs",
                "engine_kwargs": {"vllm": {"max_logprobs": 64}},
                "seed": 2026,
            },
        },
        "data": {"return_raw_chat": True, "seed": 2026, "max_prompt_length": 4096},
        "gate5b": {"lora_alpha": 32, "lora_rank": 32, "loss_mode": "rsc_tis"},
    }


def test_p0_1_runtime_evidence_producers_and_assemble_1step_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_dir = tmp_path / "run1step"
    evidence_dir = out_dir / "_runtime_evidence"
    monkeypatch.setenv("GATE5B_EVIDENCE_DIR", str(evidence_dir))
    holder: dict[str, Any] = {}
    transport = _make_mock_awm_transport(holder)

    def factory(**kwargs: Any) -> Any:
        client = env_adapter.AWMEnvClient(**kwargs)
        holder["client"] = client
        return client

    # 1) good real trajectory -> trajectories.jsonl
    loop = awm_agent_loop.AWMMCPAgentLoop(
        trainer_config={"gate5b": {"inject_fault_5xx": False}},
        tokenizer=_FakeTokenizer(),
        generator=_FakeGenerator(
            [
                '<tool_call>{"name": "list_tables", "arguments": {}}</tool_call>',
                '<tool_call>{"name": "update_order", "arguments": {"id": 42, "status": "shipped"}}</tool_call>',
                "Order 42 has been updated to shipped.",
            ]
        ),
        env_client_factory=factory,
        transport=transport,
        shm_root=tmp_path,
        max_assistant_turns=6,
    )
    out = asyncio.run(
        loop.run(
            {"temperature": 1.0},
            raw_prompt=[{"role": "user", "content": "List tables and update order 42."}],
            extra_info={
                "scenario": "orders_env",
                "task_idx": 0,
                "boundary_mode": "normal",
                "verifier_spec": {"verifier_mode": "code"},
            },
            prompt_id="p0",
            traj_id="t0",
            uid="u1_0_0",
            index=1,
        )
    )
    ex = out.extra_fields
    assert ex["uid"] == "u1_0_0" and ex["verify_passed"] is True
    assert isinstance(ex["verify_result"], dict)
    assert ex["gate5b_traj_present"] if "gate5b_traj_present" in ex else isinstance(ex["gate5b_traj"], dict)
    # 2) reward producer -> rewards.jsonl
    score = reward.compute_score("awm", "Order 42 has been updated to shipped.", extra_info=dict(ex))
    assert score["r_task"] == 1.0 and score["verifier_invoked"] is True
    # 3) advantage hook producer -> adv_hook.jsonl
    monkeypatch.setenv("GATE5B_ENABLE_PLUGIN", "1")
    gate5b_register.reset_advantage_hook_stats()
    traj0 = copy.deepcopy(score["gate5b_traj"])
    traj1 = copy.deepcopy(traj0)
    traj1["traj_id"] = "t1"
    traj1["r_task"] = -1.0
    gate5b_register.v1_advantage_hook(
        config={"algorithm": {"adv_estimator": "gvpo_turn_drgrpo"}, "gate5b": {"b_exec_enabled": False}},
        extra_fields=[
            {"reward_extra_info": {"gate5b_traj": traj0}},
            {"reward_extra_info": {"gate5b_traj": traj1}},
        ],
        response_mask=torch.ones(2, len(out.response_mask)),
    )
    # 4) controlled 5xx trajectory + reward -> failure_keys producer
    fault_loop = awm_agent_loop.AWMMCPAgentLoop(
        trainer_config={"gate5b": {"inject_fault_5xx": True}},
        tokenizer=_FakeTokenizer(),
        generator=_FakeGenerator(["unused"]),
        env_client_factory=factory,
        transport=transport,
        shm_root=tmp_path,
        max_assistant_turns=2,
    )
    fault_out = asyncio.run(
        fault_loop.run(
            {"temperature": 1.0},
            raw_prompt=[{"role": "user", "content": "fault"}],
            extra_info={"scenario": "orders_env", "task_idx": 0, "boundary_mode": "normal"},
            prompt_id="p_fault",
            traj_id="t_fault",
            uid="u5xx_0_0",
            index=0,
        )
    )
    fault_score = reward.compute_score("awm", "", extra_info=dict(fault_out.extra_fields))
    assert fault_score["infra_5xx"] is True and "r_task" not in fault_score
    assert fault_score["injected_5xx"] is True

    # Verify raw streams were produced by real producers.
    from gate5b import evidence_collector

    assert len(evidence_collector.read_evidence_jsonl(evidence_dir, "trajectories.jsonl")) == 2
    assert len(evidence_collector.read_evidence_jsonl(evidence_dir, "rewards.jsonl")) == 2
    adv_rows = evidence_collector.read_evidence_jsonl(evidence_dir, "adv_hook.jsonl")
    assert len(adv_rows) == 1 and adv_rows[0]["gvpo_taca_invoked"] is True
    traj_rows = evidence_collector.read_evidence_jsonl(evidence_dir, "trajectories.jsonl")
    good_traj_row = next(r for r in traj_rows if r["uid"] == "u1_0_0")
    assert good_traj_row["tool_calls_count"] == 2
    assert good_traj_row["gate5b_traj_present"] is True
    assert good_traj_row["verifier_invoked"] is True
    assert good_traj_row["topk_check"]["dup_slot_rows"] == 0.0
    assert good_traj_row["topk_check"]["sc_support_aligned"] == 1.0

    meta_path = tmp_path / "adapter_config.json"
    meta_path.write_text(json.dumps({"r": 32, "lora_alpha": 32}), encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"fake-lora-weights")
    cfg = _fake_composed_cfg_1step()
    evidence = step1.assemble_1step_evidence(
        out_dir,
        composed_cfg=cfg,
        shm_check={"clean": True, "residual": []},
        lora_alpha_meta=meta_path,
    )
    evidence_path = out_dir / "evidence.json"
    assert evidence_path.exists()
    assert json.loads(evidence_path.read_text(encoding="utf-8"))["schema"] == "gate5b_1step_evidence_v2"
    assert evidence["awm"]["awm_tool_calls_total"] == 2
    assert evidence["awm"]["gate5b_traj_present_all"] is True
    assert evidence["awm"]["gvpo_taca_invoked"] is True
    assert evidence["awm"]["verifier_invoked"] is True
    assert evidence["awm"]["r_task_values"] == [1.0]
    assert evidence["partitions"]["injected_5xx_key"] == "p_fault::t_fault"
    assert "p_fault::t_fault" in evidence["partitions"]["failure_keys"]
    assert "p_fault::t_fault" not in evidence["partitions"]["finished"]
    verdict = step1.evaluate_1step_evidence(evidence)
    assert verdict["passed"] is True, verdict

    # Missing producer stream (adv_hook) must fail anti-false-green evaluation.
    adv_file = evidence_dir / "adv_hook.jsonl"
    adv_file.rename(evidence_dir / "adv_hook.jsonl.bak")
    evidence_missing = step1.assemble_1step_evidence(
        out_dir,
        composed_cfg=cfg,
        shm_check={"clean": True, "residual": []},
        lora_alpha_meta={"r": 32, "lora_alpha": 32},
    )
    verdict_missing = step1.evaluate_1step_evidence(evidence_missing)
    assert verdict_missing["passed"] is False
    assert verdict_missing["checks"]["gvpo_taca_invoked"] is False


def test_p0_1_assemble_autodl_report_writes_file_and_passes_gate(tmp_path: Path) -> None:
    out_dir = tmp_path / "autodl"
    ev_dir = out_dir / "_runtime_evidence"
    ev_dir.mkdir(parents=True)
    (ev_dir / "actor_metrics.jsonl").write_text(
        json.dumps(
            {
                "d_kl_ps_q": 0.000123,
                "peak_vram_gib": 17.5,
                "staleness_age": 10.0,
                "step_wall_sec": 24.0,
                "nccl_ok": True,
                "weight_sync_ok": True,
                "kv_blocks": 4096,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = {
        "actor_rollout_ref": {
            "actor": {"fsdp_config": {"fsdp_size": 4}},
            "rollout": {"n": 8},
        },
        "data": {"train_batch_size": 16},
        "trainer": {"nnodes": 1, "n_gpus_per_node": 4, "total_training_steps": 10},
    }
    report = autodl_run.assemble_autodl_report(
        out_dir,
        composed_cfg=cfg,
        step_wall_secs=240.0,
        peak_vram_gib=17.5,
        kv_blocks=4096,
    )
    report_path = out_dir / "autodl_report.json"
    assert report_path.exists()
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["stage_b_1step"]["fsdp_size"] == 4
    assert loaded["step_time_gate"]["steps"] == 10
    assert loaded["step_time_gate"]["wall_seconds"] == pytest.approx(240.0)
    assert loaded["step_time_gate"]["kl_0"] == pytest.approx(0.000123)
    assert loaded["step_time_gate"]["staleness_age"] == pytest.approx(10.0)
    verdict = autodl_run.check_autodl_gates(report)
    assert verdict["passed"] is True and verdict["verdict"] == "PASS"


def _install_fake_verl_loss_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeAgg:
        MEAN = "mean"
        SUM = "sum"

    class FakeMetric:
        def __init__(self, aggregation: Any = None, value: Any = None) -> None:
            self.aggregation = aggregation
            self.value = value
            self.values = [] if value is None else [value]

        def init_list(self) -> "FakeMetric":
            return FakeMetric(self.aggregation)

        def append(self, value: Any) -> None:
            if isinstance(value, FakeMetric):
                self.value = value.value
                self.values = [value.value]
            else:
                self.value = value
                self.values = [value]

        def extend(self, values: Any) -> None:
            if isinstance(values, FakeMetric):
                self.value = values.value

        def aggregate(self) -> Any:
            return self.value

    def no_padding_2_padding(tensor: Any, data: Any) -> Any:
        del data
        return tensor

    def agg_loss(loss_mat: torch.Tensor, loss_mask: torch.Tensor, loss_agg_mode: str, **kwargs: Any) -> torch.Tensor:
        del loss_agg_mode, kwargs
        mask = loss_mask.bool()
        if mask.shape != loss_mat.shape:
            loss_mat = loss_mat.expand_as(mask)
        selected = loss_mat[mask]
        if selected.numel() == 0:
            return loss_mat.sum() * 0.0
        return selected.mean()

    mods: dict[str, Any] = {}
    for name in (
        "verl",
        "verl.utils",
        "verl.utils.tensor",
        "verl.utils.tensor.padding",
        "verl.trainer",
        "verl.trainer.ppo",
        "verl.trainer.ppo.core_algos",
        "verl.utils.logger",
        "verl.utils.logger.metric",
    ):
        mods[name] = types.ModuleType(name)
    mods["verl.utils.tensor.padding"].no_padding_2_padding = no_padding_2_padding
    mods["verl.trainer.ppo.core_algos"].agg_loss = agg_loss
    mods["verl.utils.logger.metric"].AggregationType = FakeAgg
    mods["verl.utils.logger.metric"].Metric = FakeMetric
    # Wire package attributes so `from x.y import z` resolves cleanly.
    mods["verl"].utils = mods["verl.utils"]
    mods["verl"].trainer = mods["verl.trainer"]
    mods["verl.utils"].tensor = mods["verl.utils.tensor"]
    mods["verl.utils.tensor"].padding = mods["verl.utils.tensor.padding"]
    mods["verl.utils"].logger = mods["verl.utils.logger"]
    mods["verl.utils.logger"].metric = mods["verl.utils.logger.metric"]
    mods["verl.trainer"].ppo = mods["verl.trainer.ppo"]
    mods["verl.trainer.ppo"].core_algos = mods["verl.trainer.ppo.core_algos"]
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)


class _FakePaddedMask:
    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    def to(self, dtype: torch.dtype) -> torch.Tensor:
        return self._tensor.to(dtype)


class _FakeSelectedMask:
    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    def to_padded_tensor(self) -> dict[str, torch.Tensor]:
        return {"response_mask": self._tensor}


class _FakeLossData(dict):
    def select(self, field: str) -> _FakeSelectedMask:
        return _FakeSelectedMask(self[field])


def test_p1_1_mount_support_guarded_kl_multi_arm_dispatch_and_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_verl_loss_modules(monkeypatch)
    ev_dir = tmp_path / "ev"
    monkeypatch.setenv("GATE5B_EVIDENCE_DIR", str(ev_dir))
    monkeypatch.delenv("GATE5B_LOSS_MODE", raising=False)

    mask = torch.tensor([[True, True, True], [True, False, False]])
    data = _FakeLossData(
        {
            "response_mask": mask,
            "dp_size": 1,
            "batch_num_tokens": None,
            "global_batch_size": None,
        }
    )
    log_support = torch.tensor([[-0.2, -0.3, -0.4], [-0.1, -0.2, -0.5]], requires_grad=True)
    d_kl_rev = torch.tensor([[0.10, 0.20, 0.30], [0.05, 0.10, 0.20]])
    model_out = {
        "sc_d_kl_rev_in": d_kl_rev,
        "sc_log_support_mass": log_support,
        "sc_support_aligned": torch.tensor([1.0, 1.0]),
        "sc_support_unknown": torch.tensor([0.0, 0.0]),
        "sc_sampler_head_mass": torch.tensor([0.9, 0.8]),
    }
    cfg = {
        "gate5b": {"loss_mode": "rsc_tis"},
        "global_batch_info": {},
        "loss_agg_mode": "seq-mean-token-sum-norm",
        "loss_scale_factor": None,
    }
    pg_loss = torch.tensor(2.0, requires_grad=True)
    loss, metrics = mount_support_guarded_kl(cfg, model_out, data, pg_loss, {})
    expected_kl = mask[0].float().mean() * 0.0  # placeholder shape
    kl_tok = d_kl_rev + 0.5 * (-log_support)
    expected_kl = kl_tok[mask].mean()
    assert torch.allclose(loss, pg_loss + 0.01 * expected_kl, atol=1e-6)
    assert metrics["actor/gate5b_loss_mode"].aggregate() == "rsc_tis"
    assert torch.allclose(metrics["actor/gate5b_kl_loss"].aggregate(), expected_kl, atol=1e-6)

    # sfc_kl with explicit sc_d_kl_fwd_in: exact forward KL + leak barrier, beta_t schedule.
    d_kl_fwd = torch.full_like(log_support, 0.25)
    model_out_sfc = dict(model_out, sc_d_kl_fwd_in=d_kl_fwd)
    cfg_sfc = dict(
        cfg,
        gate5b={"loss_mode": "sfc_kl", "sfc_beta_0": 0.08, "effective_lag": 1.0},
    )
    loss_sfc, metrics_sfc = mount_support_guarded_kl(cfg_sfc, model_out_sfc, data, pg_loss, {})
    expected_sfc = (d_kl_fwd - log_support)[mask].mean()
    assert torch.allclose(loss_sfc, pg_loss + 0.08 * expected_sfc, atol=1e-6)
    assert metrics_sfc["actor/gate5b_loss_mode"].aggregate() == "sfc_kl"
    assert "actor/gate5b_d_kl_q_ps" in metrics_sfc
    assert "actor/gate5b_d_kl_fwd_in" in metrics_sfc
    assert "actor/gate5b_d_kl_fwd_total" in metrics_sfc
    assert "actor/gate5b_sfc_kl_fallback" not in metrics_sfc

    # sfc_kl is fail-closed: missing sc_d_kl_fwd_in MUST raise (no silent -log_support fallback).
    with pytest.raises(
        ValueError,
        match="gate5b fail-closed: sfc_kl requires exact sc_d_kl_fwd_in in model_output; refusing silent fallback to -log_support",
    ):
        mount_support_guarded_kl(cfg_sfc, model_out, data, pg_loss, {})

    # dapo_tis: zero extra reverse KL, loss is unchanged pg_loss.
    cfg_dapo = dict(cfg, gate5b={"loss_mode": "dapo_tis"})
    loss_dapo, metrics_dapo = mount_support_guarded_kl(cfg_dapo, {}, data, pg_loss, {})
    assert torch.equal(loss_dapo, pg_loss)
    assert metrics_dapo["actor/gate5b_loss_mode"].aggregate() == "dapo_tis"
    assert metrics_dapo["actor/gate5b_kl_loss"].aggregate() == pytest.approx(0.0)
    assert metrics_dapo["actor/gate5b_kl_loss_zero"] == pytest.approx(1.0)
    # dapo_tis rejects forced reverse-KL switches.
    forced_cfg = {
        "actor_rollout_ref": {"actor": {"use_kl_loss": True}},
        "gate5b": {"loss_mode": "dapo_tis"},
    }
    with pytest.raises(RuntimeError, match="forced reverse-KL"):
        mount_support_guarded_kl(forced_cfg, {}, data, pg_loss, {})
    assert resolve_loss_mode({"gate5b": {"loss_mode": "sfc_kl"}}) == "sfc_kl"
    assert resolve_loss_mode(None) == "rsc_tis"

    from gate5b import evidence_collector

    actor_rows = evidence_collector.read_evidence_jsonl(ev_dir, "actor_metrics.jsonl")
    assert len(actor_rows) == 3
    for row in actor_rows:
        for key in (
            "sc_support_aligned",
            "sc_support_unknown",
            "q_mass_mean",
            "d_kl_ps_q",
            "loss_mode",
            "step_wall_sec",
            "peak_vram_gib",
        ):
            assert key in row, key
        assert row["actor/gate5b_loss_mode"] == row["loss_mode"]
    assert {row["loss_mode"] for row in actor_rows} == {"rsc_tis", "sfc_kl", "dapo_tis"}
    assert next(row for row in actor_rows if row["loss_mode"] == "dapo_tis")["kl_loss"] == 0.0
    assert all(row["fallback"] is False for row in actor_rows)
    sfc_row = next(row for row in actor_rows if row["loss_mode"] == "sfc_kl")
    assert "d_kl_fwd_in" in sfc_row and "d_kl_fwd_total" in sfc_row


def test_p0_2_openenv_protocol_list_tools_verify_done_and_reward_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GATE5B_EVIDENCE_DIR", raising=False)
    endpoints: list[str] = []
    verify_payloads: list[dict[str, Any]] = []

    def transport(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        endpoints.append(endpoint)
        if endpoint == "/reset":
            return {"session_id": "sid_1", "task": "Do task", "tools": [], "init_db_hash": ""}
        if endpoint == "/list_tools":
            return {
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "list_tools_fn", "description": "list", "parameters": {"type": "object"}},
                    }
                ]
            }
        if endpoint == "/verify_and_close":
            verify_payloads.append(dict(payload))
            return {
                "r_task": 1.0,
                "is_infra_5xx": False,
                "verify_dump": {
                    "reward_type": "complete",
                    "reward": 1.0,
                    "verify_result": {"result": "complete", "execution_status": "success"},
                },
            }
        if endpoint == "/close":
            return {"ok": True}
        raise AssertionError(endpoint)

    client = env_adapter.AWMEnvClient(shm_root=tmp_path, transport=transport)
    try:
        reset = client.reset(scenario="orders_env", task_idx=2)
        assert reset["session_id"] == "sid_1"
        assert client.tools == []
        tools = client.list_tools()
        assert len(tools) == 1 and tools[0]["function"]["name"] == "list_tools_fn"
        ver = client.verify(verifier_mode="sql", final_answer="final answer")
        assert ver["verifier_invoked"] is True and ver["verify_passed"] is True
        assert ver["verify_result"]["result"] == "complete"
        assert verify_payloads[0]["verifier_mode"] == "sql"
        assert verify_payloads[0]["final_answer"] == "final answer"
        done = client.done(keep_session=False)
        assert done["ok"] is True and client._closed is True
    finally:
        client.close()
    assert endpoints == ["/reset", "/list_tools", "/verify_and_close", "/close"]
    assert not client.sqlite_dir.exists() and list(tmp_path.iterdir()) == []

    # Reward consumes OpenEnv verify_result / verify_passed directly as authoritative outcome.
    ok_res = reward.compute_score(
        "awm",
        "done",
        extra_info={"verify_result": {"result": "complete", "execution_status": "success"}},
        require_gate5b_traj=False,
    )
    assert ok_res["r_task"] == 1.0 and ok_res["verifier_invoked"] is True and ok_res["verify_passed"] is True
    fail_res = reward.compute_score(
        "awm",
        "done",
        extra_info={"verify_result": {"result": "incomplete", "execution_status": "success"}},
        require_gate5b_traj=False,
    )
    assert fail_res["r_task"] == -1.0 and fail_res["verifier_invoked"] is True
    passed_true = reward.compute_score(
        "awm", "done", extra_info={"verify_passed": True}, require_gate5b_traj=False
    )
    passed_false = reward.compute_score(
        "awm", "done", extra_info={"verify_passed": False}, require_gate5b_traj=False
    )
    assert passed_true["r_task"] == 1.0 and passed_true["verifier_invoked"] is True
    assert passed_false["r_task"] == -1.0 and passed_false["verifier_invoked"] is True
    verr = reward.compute_score(
        "awm",
        "done",
        extra_info={"verify_result": {"result": "", "execution_status": "error"}},
        require_gate5b_traj=False,
    )
    assert verr["infra_5xx"] is True and "r_task" not in verr
    assert verr["failure_reason"] == "verifier_execution_error"
    # No silent -1.0 with verifier_invoked=False when no verifier evidence exists.
    missing = reward.compute_score("awm", "done", extra_info={}, require_gate5b_traj=False)
    assert missing["infra_5xx"] is True and "r_task" not in missing
    assert missing["verifier_invoked"] is False
    assert missing["failure_reason"] == "missing_verifier_evidence"
    # Explicit local SQLite expected_state fallback remains supported with verifier_invoked=True.
    db = tmp_path / "state.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (id INTEGER, text TEXT)")
    conn.execute("INSERT INTO t VALUES (1, 'a')")
    conn.commit()
    conn.close()
    sqlite_res = reward.compute_score(
        "awm",
        "done",
        extra_info={"db_path": str(db), "expected_state": {"t": [(1, "a")]}},
        require_gate5b_traj=False,
    )
    assert sqlite_res["r_task"] == 1.0 and sqlite_res["verifier_invoked"] is True


def test_p0_1_movement_ensure_peft_adapter_exported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Existing adapter_config.json: validate fail-closed and return adapter dir.
    ckpt_root = tmp_path / "ckpt"
    adapter_dir = ckpt_root / "global_step_3" / "actor" / "lora_adapter"
    adapter_dir.mkdir(parents=True)
    cfg_path = adapter_dir / "adapter_config.json"
    cfg_path.write_text(json.dumps({"r": 32, "lora_alpha": 32}), encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake-lora-weights")
    res = movement.ensure_peft_adapter_exported(ckpt_root, tmp_path / "out_adapter", verl_dir=tmp_path)
    assert res == adapter_dir
    cfg_path.write_text(json.dumps({"r": 32, "lora_alpha": 16}), encoding="utf-8")
    with pytest.raises(p0_contracts.LoraAlphaViolation):
        movement.ensure_peft_adapter_exported(ckpt_root, tmp_path / "out_adapter", verl_dir=tmp_path)
    # Config alone without weights must fail closed.
    weight = adapter_dir / "adapter_model.safetensors"
    weight.unlink()
    cfg_path.write_text(json.dumps({"r": 32, "lora_alpha": 32}), encoding="utf-8")
    with pytest.raises(p0_contracts.LoraAlphaViolation, match="adapter weights missing"):
        movement.ensure_peft_adapter_exported(ckpt_root, tmp_path / "out_adapter", verl_dir=tmp_path)
    weight.write_bytes(b"fake-lora-weights")

    # Missing adapter + FSDP checkpoint -> invoke official verl model_merger CLI.
    ckpt2 = tmp_path / "ckpt2"
    actor_dir = ckpt2 / "global_step_3" / "actor"
    actor_dir.mkdir(parents=True)
    (actor_dir / "fsdp_config.json").write_text(json.dumps({"world_size": 1}), encoding="utf-8")
    (actor_dir / "model_world_size_1_rank_0.pt").write_bytes(b"fake")
    calls: list[list[str]] = []

    def fake_run(cmd: Any, **kwargs: Any) -> Any:
        calls.append(list(cmd))
        target = Path(cmd[cmd.index("--target_dir") + 1])
        out = target / "lora_adapter"
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapter_config.json").write_text(json.dumps({"r": 32, "lora_alpha": 32}), encoding="utf-8")
        (out / "adapter_model.safetensors").write_bytes(b"fake-lora-weights")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(movement.subprocess, "run", fake_run)
    out_adapter = tmp_path / "latest_adapter"
    returned = movement.ensure_peft_adapter_exported(ckpt2, out_adapter, verl_dir=tmp_path / "verl")
    assert returned == out_adapter / "lora_adapter"
    assert calls and calls[0][1:6] == ["-m", "verl.model_merger", "merge", "--backend", "fsdp"]
    assert "--local_dir" in calls[0] and str(actor_dir) in calls[0]
    # Exported metadata wrong alpha -> fail closed.
    out_bad = tmp_path / "bad_adapter"
    ckpt3 = tmp_path / "ckpt3"
    actor3 = ckpt3 / "global_step_3" / "actor"
    actor3.mkdir(parents=True)
    (actor3 / "fsdp_config.json").write_text("{}", encoding="utf-8")
    (actor3 / "model_world_size_1_rank_0.pt").write_bytes(b"x")

    def fake_run_bad(cmd: Any, **kwargs: Any) -> Any:
        target = Path(cmd[cmd.index("--target_dir") + 1])
        out = target / "lora_adapter"
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapter_config.json").write_text(json.dumps({"r": 32, "lora_alpha": 8}), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(movement.subprocess, "run", fake_run_bad)
    with pytest.raises(p0_contracts.LoraAlphaViolation):
        movement.ensure_peft_adapter_exported(ckpt3, out_bad, verl_dir=tmp_path / "verl")
    # No FSDP checkpoint / adapter -> fail closed.
    with pytest.raises(FileNotFoundError):
        movement.ensure_peft_adapter_exported(tmp_path / "empty_ckpt", tmp_path / "x", verl_dir=tmp_path)


def test_p1_2_pyproject_and_bundle_include_new_files(tmp_path: Path) -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for needle in (
        "[project]",
        "name = \"gate5b\"",
        "requires-python = \">=3.12\"",
        "pytest",
        "pyyaml",
        "omegaconf",
        "[tool.pytest.ini_options]",
        "python_files = [\"test_*.py\", \"gate5b_smoke.py\"]",
        "testpaths = [\"tests/ds_audit\"]",
    ):
        assert needle in pyproject, needle
    assert "dependencies = []" in pyproject
    assert "torch" not in pyproject.lower() and "vllm" not in pyproject.lower() and "ray" not in pyproject.lower()
    out_dir = tmp_path / "bundle_s15_2"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "drive_upload_bundle.py"), "--bundle", "gate5b", "--dry-run", "--out-dir", str(out_dir)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    manifest = json.loads((out_dir / "upload_manifest.json").read_text(encoding="utf-8"))
    rels = {f["relpath"] for f in manifest["files"]}
    for required in (
        "pyproject.toml",
        "src/gate5b/evidence_collector.py",
        "src/gate5b/awm_agent_loop.py",
        "configs/gate5b_agent_loop.yaml",
        "scripts/colab_bootstrap_verl.sh",
        "scripts/verify_openenv_e2e_1task.py",
        "pytest.ini",
    ):
        assert required in rels, required
    assert all(f["bytes"] <= 570 * 1024 for f in manifest["files"])
    assert manifest["max_file_bytes"] == 570 * 1024


# ---------------------------------------------------------------------------
# 14. M1 fail-closed lora_alpha + git_head/MANIFEST.sha256 hardening
# ---------------------------------------------------------------------------


def _write_m1_runtime_streams(out_dir: Path) -> None:
    ev_dir = out_dir / "_runtime_evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    good_traj = {
        "uid": "u1_0_0",
        "prompt_id": "p0",
        "traj_id": "t0",
        "boundary_mode": "normal",
        "tool_calls_count": 2,
        "tool_records": [
            {"turn_idx": 0, "tool_name": "list_tables", "reward_type": "ok", "http_status": 200},
            {"turn_idx": 1, "tool_name": "update_order", "reward_type": "ok", "http_status": 200},
        ],
        "gate5b_traj_present": True,
        "gate5b_traj": {
            "prompt_id": "p0",
            "traj_id": "t0",
            "boundary_mode": "normal",
            "r_task": 1.0,
            "turns": [],
            "response_mask": [1],
        },
        "verifier_invoked": True,
        "infra_5xx": False,
        "r_task": 1.0,
        "topk_check": {
            "num_rows": 3.0,
            "dup_slot_rows": 0.0,
            "rank64_neginf_frac": 1.0,
            "sc_support_aligned": 1.0,
            "sc_support_unknown": 0.0,
            "q_mass_mean": 1.0,
            "unaligned_token_count": 0,
        },
        "error_classifier_version": ERROR_CLASSIFIER_VERSION,
    }
    good_reward = {
        "uid": "u1_0_0",
        "prompt_id": "p0",
        "traj_id": "t0",
        "r_task": 1.0,
        "score": 1.0,
        "infra_5xx": False,
        "injected_5xx": False,
        "awm_tool_calls_total": 2,
        "gate5b_traj_present": True,
        "verifier_invoked": True,
        "failure_reason": None,
        "track": "A",
        "boundary_mode": "normal",
        "error_classifier_version": ERROR_CLASSIFIER_VERSION,
    }
    fault_reward = {
        "uid": "u5xx_0_0",
        "prompt_id": "p_fault",
        "traj_id": "t_fault",
        "r_task": None,
        "score": 0.0,
        "infra_5xx": True,
        "injected_5xx": True,
        "failure_reason": "http_5xx",
        "track": "infra_failure",
        "boundary_mode": "normal",
        "error_classifier_version": ERROR_CLASSIFIER_VERSION,
    }
    (ev_dir / "trajectories.jsonl").write_text(json.dumps(good_traj) + "\n", encoding="utf-8")
    (ev_dir / "rewards.jsonl").write_text(
        json.dumps(good_reward) + "\n" + json.dumps(fault_reward) + "\n", encoding="utf-8"
    )
    (ev_dir / "adv_hook.jsonl").write_text(
        json.dumps(
            {
                "gvpo_taca_invoked": True,
                "metrics": {"kept_groups": 1.0},
                "num_records": 2,
                "kept_records": 1,
                "kept_groups": 1.0,
                "advantages_finite": True,
                "advantages_abs_sum": 2.0,
                "degenerate_all_equal": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _manifest_entries(manifest_path: Path) -> dict[str, str]:
    """Independently parse and SHA-verify a sha256sum-format MANIFEST.sha256."""
    root = manifest_path.parent
    entries: dict[str, str] = {}
    assert manifest_path.exists(), manifest_path
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        assert "  " in raw, raw
        digest, rel = raw.split("  ", 1)
        assert re.fullmatch(r"[0-9a-f]{64}", digest), digest
        target = root / rel
        assert target.is_file(), f"manifest target missing: {rel}"
        assert sha256_file(target) == digest, f"manifest sha mismatch: {rel}"
        entries[rel] = digest
    return entries


def test_m1_fail_closed_runtime_lora_meta_and_cli_evaluate_only(tmp_path: Path) -> None:
    cfg = _fake_composed_cfg_1step()
    assert cfg["actor_rollout_ref"]["model"]["lora_alpha"] == 32
    # Extract helper fail-closed cases (never falls back to composed_cfg lora_alpha=32).
    empty_dir = tmp_path / "empty_adapter_dir"
    empty_dir.mkdir()
    for bad_meta in (
        None,
        tmp_path / "does_not_exist_adapter_config.json",
        empty_dir,
        {"r": 32},  # lacks lora_alpha
    ):
        info = step1._extract_lora_alpha_meta(bad_meta, cfg)
        assert info["lora_alpha"] is None, bad_meta
        assert info["lora_alpha_source"] == "missing_runtime_lora_meta", bad_meta
        assert info["lora_alpha_runtime_verified"] is False, bad_meta
    ok_info = step1._extract_lora_alpha_meta({"r": 32, "lora_alpha": 32}, cfg)
    assert ok_info["lora_alpha"] == 32 and ok_info["lora_alpha_runtime_verified"] is True

    out_dir = tmp_path / "run_no_lora_meta"
    _write_m1_runtime_streams(out_dir)
    evidence = step1.assemble_1step_evidence(
        out_dir,
        composed_cfg=cfg,
        shm_check={"clean": True, "residual": []},
        lora_alpha_meta=None,
    )
    assert evidence["config"]["lora_alpha"] == 32  # composed_cfg still says 32...
    assert evidence["lora_alpha"] is None  # ...but runtime metadata is absent
    assert evidence["lora_alpha_source"] == "missing_runtime_lora_meta"
    assert evidence["lora_alpha_runtime_verified"] is False
    assert re.fullmatch(r"[0-9a-f]{40}", evidence["git_head"])
    assert evidence["git_head_short"] == evidence["git_head"][:7]
    assert isinstance(evidence["git_dirty"], bool)
    verdict = step1.evaluate_1step_evidence(evidence)
    assert verdict["passed"] is False
    assert verdict["checks"]["lora_alpha_32"] is False
    # CLI --evaluate-only reads evidence.json and exits non-zero on fail.
    cli_fail = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "verl_gate5b_1step.py"),
            "--evaluate-only",
            "--out-dir",
            str(out_dir),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert cli_fail.returncode != 0, cli_fail.stdout
    assert '"passed": false' in cli_fail.stdout
    # Manifest covers evidence.json and verifies.
    entries = _manifest_entries(out_dir / "MANIFEST.sha256")
    assert "evidence.json" in entries
    assert verify_sha256_manifest(out_dir / "MANIFEST.sha256")["ok"] is True

    # Real runtime adapter_config.json makes the same evidence pass (positive control).
    ok_dir = tmp_path / "run_with_lora_meta"
    _write_m1_runtime_streams(ok_dir)
    adapter_cfg = tmp_path / "adapter_config.json"
    adapter_cfg.write_text(json.dumps({"r": 32, "lora_alpha": 32}), encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"fake-lora-weights")
    evidence_ok = step1.assemble_1step_evidence(
        ok_dir,
        composed_cfg=cfg,
        shm_check={"clean": True, "residual": []},
        lora_alpha_meta=adapter_cfg,
    )
    assert evidence_ok["lora_alpha"] == 32
    assert evidence_ok["lora_alpha_source"] == "runtime_adapter_config"
    assert evidence_ok["lora_alpha_runtime_verified"] is True
    assert step1.evaluate_1step_evidence(evidence_ok)["passed"] is True
    cli_ok = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "verl_gate5b_1step.py"),
            "--evaluate-only",
            "--out-dir",
            str(ok_dir),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert cli_ok.returncode == 0, cli_ok.stdout + cli_ok.stderr
    ok_entries = _manifest_entries(ok_dir / "MANIFEST.sha256")
    assert "evidence.json" in ok_entries


def test_m1_missing_tool_records_missing_reports_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _fake_composed_cfg_1step()
    # (a) Missing/empty tool_records fails closed even if tool_calls_count claims 2.
    empty_tr_dir = tmp_path / "run_empty_tool_records"
    _write_m1_runtime_streams(empty_tr_dir)
    ev_dir = empty_tr_dir / "_runtime_evidence"
    traj_rows = [
        json.loads(line)
        for line in (ev_dir / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    traj_rows[0]["tool_records"] = []
    traj_rows[0]["tool_calls_count"] = 2
    (ev_dir / "trajectories.jsonl").write_text(
        json.dumps(traj_rows[0]) + "\n", encoding="utf-8"
    )
    reward_rows = [
        json.loads(line)
        for line in (ev_dir / "rewards.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    reward_rows[0]["awm_tool_calls_total"] = 0
    (ev_dir / "rewards.jsonl").write_text(
        "\n".join(json.dumps(r) for r in reward_rows) + "\n", encoding="utf-8"
    )
    adapter_cfg = tmp_path / "adapter_config.json"
    adapter_cfg.write_text(json.dumps({"r": 32, "lora_alpha": 32}), encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"fake-lora-weights")
    evidence_empty = step1.assemble_1step_evidence(
        empty_tr_dir,
        composed_cfg=cfg,
        shm_check={"clean": True, "residual": []},
        lora_alpha_meta=adapter_cfg,
    )
    assert evidence_empty["awm"]["awm_tool_calls_total"] == 0
    v_empty = step1.evaluate_1step_evidence(evidence_empty)
    assert v_empty["passed"] is False
    assert v_empty["checks"]["awm_tool_calls_positive"] is False
    cli_empty = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "verl_gate5b_1step.py"),
            "--evaluate-only",
            "--out-dir",
            str(empty_tr_dir),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert cli_empty.returncode != 0

    # (b) Missing gate5b_traj under gvpo_turn_drgrpo raises RuntimeError (no silent fallback).
    monkeypatch.setenv("GATE5B_ENABLE_PLUGIN", "1")
    gate5b_register.reset_advantage_hook_stats()
    with pytest.raises(RuntimeError, match="gate5b fail-closed"):
        gate5b_register.v1_advantage_hook(
            config={"algorithm": {"adv_estimator": "gvpo_turn_drgrpo"}},
            extra_fields=[{"reward_extra_info": {"r_task": 1.0}}],
            response_mask=torch.ones(1, 4),
        )
    assert gate5b_register.get_advantage_hook_stats()["failure_count"] == 1

    # (c) Missing evidence.json / missing autodl_report.json -> CLI non-zero.
    missing_dir = tmp_path / "missing_artifacts"
    missing_dir.mkdir()
    for script, flag in (
        ("verl_gate5b_1step.py", "--evaluate-only"),
        ("gate5b_autodl_run.py", "--evaluate-only"),
    ):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), flag, "--out-dir", str(missing_dir)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0, script

    # (d) Unverified all -1.0 r_task / missing verifier fails closed (no fake -1.0).
    missing_verifier = reward.compute_score("awm", "done", extra_info={}, require_gate5b_traj=False)
    assert missing_verifier["infra_5xx"] is True
    assert "r_task" not in missing_verifier
    assert missing_verifier["verifier_invoked"] is False
    all_minus_dir = tmp_path / "run_unverified_all_minus_one"
    _write_m1_runtime_streams(all_minus_dir)
    ev = step1.assemble_1step_evidence(
        all_minus_dir,
        composed_cfg=cfg,
        shm_check={"clean": True, "residual": []},
        lora_alpha_meta=adapter_cfg,
    )
    ev["awm"]["r_task_values"] = [-1.0, -1.0]
    ev["awm"]["all_minus_one_verified_by_real_tool_calls"] = False
    refined = step1.evaluate_1step_evidence(ev)
    assert refined["passed"] is False
    assert refined["checks"]["r_task_not_unverified_all_minus_one"] is False
    (all_minus_dir / "evidence.json").write_text(
        json.dumps(ev, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    cli_minus = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "verl_gate5b_1step.py"),
            "--evaluate-only",
            "--out-dir",
            str(all_minus_dir),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert cli_minus.returncode != 0

    # (e) autodl_report.json git_head + MANIFEST.sha256 + CLI evaluate-only PASS.
    autodl_dir = tmp_path / "autodl_provenance"
    autodl_cfg = {
        "actor_rollout_ref": {
            "actor": {"fsdp_config": {"fsdp_size": 4}},
            "rollout": {"n": 8},
        },
        "data": {"train_batch_size": 16},
        "trainer": {"nnodes": 1, "n_gpus_per_node": 4, "total_training_steps": 10},
    }
    report = autodl_run.assemble_autodl_report(
        autodl_dir,
        composed_cfg=autodl_cfg,
        step_wall_secs=240.0,
        peak_vram_gib=17.5,
        kv_blocks=4096,
        stage_b_metrics={
            "nccl_ok": True,
            "weight_sync_ok": True,
            "kv_blocks": 4096,
            "peak_vram_gib": 17.0,
            "d_kl_ps_q": 0.0002,
        },
        step_metrics={"staleness_age": 10.0, "peak_vram_gib": 17.5},
    )
    assert re.fullmatch(r"[0-9a-f]{40}", report["git_head"])
    assert report["git_head_short"] == report["git_head"][:7]
    assert isinstance(report["git_dirty"], bool)
    autodl_entries = _manifest_entries(autodl_dir / "MANIFEST.sha256")
    assert "autodl_report.json" in autodl_entries
    assert verify_sha256_manifest(autodl_dir / "MANIFEST.sha256")["ok"] is True
    cli_autodl = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "gate5b_autodl_run.py"),
            "--evaluate-only",
            "--out-dir",
            str(autodl_dir),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert cli_autodl.returncode == 0, cli_autodl.stdout + cli_autodl.stderr

    # (f) meta.json carries git_head + MANIFEST.sha256 covers it.
    meta_dir = tmp_path / "meta_provenance"
    paths = gate5b_runner.write_meta_and_manifest(meta_dir, {"stage": "unit_meta"})
    loaded_meta = json.loads(Path(paths["meta_path"]).read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", loaded_meta["git_head"])
    assert loaded_meta["git_head_short"] == loaded_meta["git_head"][:7]
    assert isinstance(loaded_meta["git_dirty"], bool)
    meta_entries = _manifest_entries(meta_dir / "MANIFEST.sha256")
    assert "meta.json" in meta_entries
    assert verify_sha256_manifest(meta_dir / "MANIFEST.sha256")["ok"] is True

    # (g) ensure_peft_adapter_exported emits export metadata + MANIFEST.sha256 with adapter_config SHA256.
    ckpt_root = tmp_path / "movement_ckpt"
    adapter_dir = ckpt_root / "global_step_3" / "actor" / "lora_adapter"
    adapter_dir.mkdir(parents=True)
    adapter_cfg_path = adapter_dir / "adapter_config.json"
    adapter_cfg_path.write_text(json.dumps({"r": 32, "lora_alpha": 32}), encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake-lora-weights")
    exported = movement.ensure_peft_adapter_exported(ckpt_root, tmp_path / "out_adapter", verl_dir=tmp_path)
    assert exported == adapter_dir
    export_meta_path = adapter_dir / "adapter_export_meta.json"
    assert export_meta_path.exists()
    export_meta = json.loads(export_meta_path.read_text(encoding="utf-8"))
    assert export_meta["adapter_config_path"] == str(adapter_cfg_path)
    assert export_meta["adapter_config_sha256"] == sha256_file(adapter_cfg_path)
    assert re.fullmatch(r"[0-9a-f]{40}", export_meta["git_head"])
    assert export_meta["git_head_short"] == export_meta["git_head"][:7]
    assert isinstance(export_meta["git_dirty"], bool)
    adapter_entries = _manifest_entries(adapter_dir / "MANIFEST.sha256")
    assert "adapter_config.json" in adapter_entries
    assert "adapter_export_meta.json" in adapter_entries
    assert verify_sha256_manifest(adapter_dir / "MANIFEST.sha256")["ok"] is True


# ---------------------------------------------------------------------------
# 15. M2 real TCP HTTP + real SQLite OpenEnv E2E (zero transport mock)
# ---------------------------------------------------------------------------


def test_m2_real_http_sqlite_openenv_e2e_zero_mock(tmp_path: Path) -> None:
    script = ROOT / "scripts" / "verify_openenv_e2e_1task.py"
    out_dir = tmp_path / "e2e_evidence"
    proc = subprocess.run(
        [sys.executable, str(script), "--mode", "local_http_sqlite", "--out-dir", str(out_dir)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads((out_dir / "e2e_report.json").read_text(encoding="utf-8"))
    traj_rows = [
        json.loads(line)
        for line in (out_dir / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert report["mode"] == "local_http_sqlite"
    assert report["env_backend"] == "local_http_sqlite_real_tcp_server_with_real_sqlite_db"
    assert report["transport_mock_used"] is False
    assert report["official_openenv_used"] is False
    assert re.fullmatch(r"[0-9a-f]{40}", report["git_head"])
    assert report["shm_leak_count"] == 0
    assert report["passed"] is True, report["checks"]
    assert all(report["checks"].values())
    assert report["checks"]["no_transport_mock_injection"] is True
    assert report["http_server"]["real_tcp_sockets"] is True
    assert report["http_server"]["transport_mock_used"] is False
    assert report["http_server"]["http_503_count"] >= 1
    endpoint_counts = report["http_server"]["endpoint_counts"]
    for ep in ("/reset", "/list_tools", "/call_tool"):
        assert endpoint_counts.get(ep, 0) > 0, ep
    assert endpoint_counts.get("/verify", 0) + endpoint_counts.get("/verify_and_close", 0) > 0
    assert endpoint_counts.get("/close", 0) + endpoint_counts.get("/done", 0) > 0
    assert report["sqlite"]["real_sqlite"] is True
    assert report["frozen_csv_sha256"] == (
        "f590c2650e5dfb534837b29d9e0a07a4a8397e08df3bb74745700d51af158e89"
    )
    official_check = report["official_openenv_local_check"]
    assert isinstance(official_check["available"], bool)
    assert isinstance(official_check["reason"], str) and official_check["reason"]
    metrics = report["gvpo_taca_metrics"]
    assert report["gvpo_taca_invoked"] is True
    assert metrics["kept_groups"] >= 1.0
    assert metrics["direct_infra_filter_dropped_5xx"] >= 1.0
    assert metrics["direct_infra_traj_excluded"] is True
    assert metrics["advantage_abs_sum"] > 0
    assert metrics["observation_span_zero_ok"] is True
    assert set(report["r_task_values"]) == {1.0, -1.0, 0.5}
    assert len(traj_rows) == 4
    by_group = {row["group"]: row for row in traj_rows}
    assert by_group["track_a_pass"]["r_task"] == 1.0
    assert by_group["track_a_fail"]["r_task"] == -1.0
    assert by_group["track_b_boundary_refusal"]["r_task"] == 0.5
    assert by_group["track_b_boundary_refusal"]["ever_mutated_db"] is False
    assert by_group["controlled_infra_5xx"]["infra_5xx"] is True
    assert by_group["controlled_infra_5xx"]["r_task"] is None
    infra_records = by_group["controlled_infra_5xx"]["tool_records"]
    assert any(
        int(rec.get("http_status", 0) or 0) == 503 and rec.get("reward_type") == "infra_5xx"
        for rec in infra_records
    )
    required_keys = {
        "tool_records",
        "r_task",
        "db_hash_before",
        "db_hash_after",
        "tools_schema_sha256",
        "rendered_prompt_preview",
        "gate5b_traj",
        "infra_5xx",
        "error_classifier_version",
    }
    for row in traj_rows:
        assert required_keys <= set(row.keys())
        assert row["tools_injected_into_chat_template"] is True
        assert len(row["tool_records"]) > 0
        assert "<tools>" in row["rendered_prompt_preview"]
        traj = row["gate5b_traj"]
        assert traj["tools_injected_into_chat_template"] is True
        assert traj["tools_schema_count"] == row["tools_schema_count"] >= 1
        assert traj["tools_schema_sha256"] == row["tools_schema_sha256"]
        assert row["error_classifier_version"] == ERROR_CLASSIFIER_VERSION
    pass_row = by_group["track_a_pass"]
    assert pass_row["db_hash_before"] != pass_row["db_hash_after"]
    assert any(
        rec.get("tool_name") == "complete_task"
        and rec.get("db_hash_before") != rec.get("db_hash_after")
        for rec in pass_row["tool_records"]
    )
    assert all(
        rec["db_hash_before"] == rec["db_hash_after"]
        for rec in by_group["track_b_boundary_refusal"]["tool_records"]
    )
    entries = _manifest_entries(out_dir / "MANIFEST.sha256")
    assert "trajectories.jsonl" in entries and "e2e_report.json" in entries
    assert verify_sha256_manifest(out_dir / "MANIFEST.sha256")["ok"] is True
    # Mode is mandatory and strictly labeled.
    bad = subprocess.run(
        [sys.executable, str(script), "--mode", "mock_transport"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
