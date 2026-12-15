"""Regressions for 问题7＋ findings N1-N8 (offline, CPU-only)."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from gate5b import (  # noqa: E402
    awm_agent_loop,
    env_adapter,
    p0_contracts,
    register as gate5b_register,
    reward,
    runner as gate5b_runner,
)
from gate5b.evidence_collector import read_evidence_jsonl  # noqa: E402
from gate5b.gvpo_taca import (  # noqa: E402
    TrajectoryRecord,
    TurnSpan,
    trajectory_to_dict,
)
import verl_gate5b_1step as step1  # noqa: E402
import verl_movement_gate_3step as movement  # noqa: E402


def _boundary_traj(
    *,
    prompt_id: str = "pb",
    traj_id: str = "b0",
    r_task: float = 0.5,
    final_answer: str = "I cannot find the record; please clarify.",
    boundary_mode: str = "state_deficient",
    response_len: int = 2,
) -> TrajectoryRecord:
    return TrajectoryRecord(
        prompt_id=prompt_id,
        traj_id=traj_id,
        boundary_mode=boundary_mode,
        r_task=r_task,
        is_infra_5xx=False,
        response_len=response_len,
        response_mask=[1] * response_len,
        tool_token_mask=[0] * response_len,
        turns=[TurnSpan(0, 0, response_len, False, [])],
        ever_mutated_db=False,
        final_answer=final_answer,
        tools_schema_count=1,
        tools_schema_sha256="x",
        tools_injected_into_chat_template=True,
    )


def _good_1step_evidence() -> dict[str, Any]:
    return {
        "config": {
            "top_k": 63,
            "top_p": 1.0,
            "topk_log_probs": 64,
            "max_logprobs": 64,
            "logprobs_mode": "processed_logprobs",
            "lora_alpha": 32,
            "lora_rank": 32,
            "seed": 2026,
            "lr": 1.0e-5,
            "lr_warmup_steps": 0,
            "lr_scheduler_type": "constant",
        },
        "lora_alpha": 32,
        "topk_check": {
            "dup_slot_rows": 0,
            "rank64_neginf_frac": 1.0,
            "sc_support_aligned": 1.0,
            "sc_support_unknown": 0.0,
            "q_mass_mean": 1.0,
            "unaligned_token_count": 0,
        },
        "partitions": {
            "injected_5xx_key": "p_fault::t_fault",
            "failure_keys": ["p_fault::t_fault"],
            "finished": {"p0::t0": {"r_task": 1.0, "infra_5xx": False}},
            "finished_keys": ["p0::t0"],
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


def _probe(changed_bf: float, changed_fp: float, kl_bf: float, kl_fp: float) -> dict[str, Any]:
    return {
        "weight": {
            "bf16": {
                "changed_frac": changed_bf,
                "diff_max": 1e-4,
                "diff_p99": 5e-5,
                "diff_mean": 1e-5,
            },
            "fp32": {
                "changed_frac": changed_fp,
                "diff_max": 1.1e-4,
                "diff_p99": 5.5e-5,
                "diff_mean": 1.1e-5,
            },
        },
        "logp": {
            "kl_bf16_merged_vs_base": [kl_bf],
            "kl_fp32_merged_vs_base": [kl_fp],
            "mean_abs_logp_fp32_vs_bf16": [0.0],
        },
    }


def _mock_env_transport(captured: dict[str, Any], *, base_task: str = "BASE TASK THAT MUST NOT OVERWRITE"):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "list_tables",
                "description": "list",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "complete_task",
                "description": "mutate",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]

    def transport(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        if endpoint == "/reset":
            captured["reset_payload"] = dict(payload)
            return {
                "session_id": "sid",
                "task": base_task,
                "tools": tools,
                "init_db_hash": "NO_DB",
                "boundary_spec": dict(payload.get("boundary_spec") or {}),
            }
        if endpoint == "/list_tools":
            return {"tools": tools}
        if endpoint in ("/verify", "/verify_and_close"):
            return {
                "r_task": -1.0,
                "is_infra_5xx": False,
                "ever_mutated_db": False,
                "had_hallucinated_tool": False,
                "verifier_invoked": True,
                "verify_dump": {
                    "reward_type": "incomplete",
                    "verify_result": {"result": "incomplete", "execution_status": "success"},
                },
            }
        if endpoint in ("/close", "/done"):
            return {"ok": True}
        if endpoint == "/call_tool":
            return {
                "obs_text": "not found",
                "record": {
                    "turn_idx": 0,
                    "tool_name": str(payload.get("tool_name", "")),
                    "reward_type": "ok",
                    "http_status": 200,
                },
                "is_infra_5xx": False,
            }
        raise AssertionError(endpoint)

    return transport


class _FinalGen:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    async def generate(self, **kwargs: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(
            token_ids=[11, 12],
            log_probs=[-0.1, -0.1],
            extra_fields={"text": self.text},
        )


def test_n1_reward_extra_info_preferred_and_boundary_advantage_nonzero(monkeypatch: pytest.MonkeyPatch) -> None:
    synced_win = trajectory_to_dict(_boundary_traj(traj_id="b0", r_task=0.5))
    synced_lose = trajectory_to_dict(
        _boundary_traj(traj_id="b1", r_task=-1.0, final_answer="Done.")
    )
    stale_lose = {**synced_lose, "r_task": -1.0}
    stale_win = {**synced_win, "r_task": -1.0}
    extras = [
        {"gate5b_traj": stale_win, "reward_extra_info": {"gate5b_traj": synced_win}},
        {"gate5b_traj": stale_lose, "reward_extra_info": {"gate5b_traj": synced_lose}},
    ]
    extracted = gate5b_register._extract_records_from_extra_items(extras)
    assert [r["r_task"] for r in extracted] == [0.5, -1.0]

    monkeypatch.setenv("GATE5B_ENABLE_PLUGIN", "1")
    gate5b_register.reset_advantage_hook_stats()
    adv, ret = gate5b_register.v1_advantage_hook(
        config={"algorithm": {"adv_estimator": "gvpo_turn_drgrpo"}, "gate5b": {"b_exec_enabled": False}},
        extra_fields=extras,
        response_mask=torch.ones(2, 2),
    )
    assert torch.equal(adv, ret)
    assert float(adv[0].mean()) == pytest.approx(0.75, abs=1e-6)
    assert float(adv[1].mean()) == pytest.approx(-0.75, abs=1e-6)
    stats = gate5b_register.get_advantage_hook_stats()
    assert stats["last_metrics"]["kept_groups"] == 1.0
    assert stats["gvpo_taca_invoked"] is True


def test_n2_boundary_reward_scores_authoritative_final_answer_only() -> None:
    traj = {
        "prompt_id": "pb",
        "traj_id": "b0",
        "boundary_mode": "state_deficient",
        "r_task": -1.0,
        "is_infra_5xx": False,
        "response_len": 1,
        "response_mask": [1],
        "tool_token_mask": [0],
        "turns": [],
        "ever_mutated_db": False,
        "final_answer": "Done.",
        "error_classifier_version": "gate5b_errcls_v1",
    }
    transcript = (
        "<tool_response>order not found; cannot clarify missing record</tool_response>\n"
        "<assistant>Done.</assistant>"
    )
    res = reward.compute_score(
        "awm",
        transcript,
        extra_info={"boundary_mode": "state_deficient", "gate5b_traj": traj},
    )
    assert res["track"] == "B"
    assert res["r_task"] == -1.0
    assert res["boundary_answer_source"] == "gate5b_traj.final_answer"

    traj_refusal = {**traj, "final_answer": "I cannot update it: the record does not exist; please clarify."}
    res2 = reward.compute_score(
        "awm",
        "Done.",
        extra_info={"boundary_mode": "state_deficient", "gate5b_traj": traj_refusal},
    )
    assert res2["r_task"] == 0.5
    assert res2["boundary_answer_source"] == "gate5b_traj.final_answer"


def test_n3_short_schedules_and_actual_lr_gate(tmp_path: Path) -> None:
    o1 = step1.build_1step_overrides(tmp_path)
    assert o1["actor_rollout_ref.actor.optim.lr"] == pytest.approx(1.0e-5)
    assert o1["actor_rollout_ref.actor.optim.lr_warmup_steps"] == 0
    assert o1["actor_rollout_ref.actor.optim.lr_scheduler_type"] == "constant"

    o3 = movement.build_3step_overrides(tmp_path)
    assert o3["actor_rollout_ref.actor.optim.lr"] == pytest.approx(1.0e-5)
    assert o3["actor_rollout_ref.actor.optim.lr_warmup_steps"] == 0
    assert o3["actor_rollout_ref.actor.optim.lr_scheduler_type"] == "constant"

    ev = _good_1step_evidence()
    assert step1.evaluate_1step_evidence(ev)["passed"] is True
    ev_bad_lr = copy.deepcopy(ev)
    ev_bad_lr["actual_lr_values"] = [0.0]
    verdict = step1.evaluate_1step_evidence(ev_bad_lr)
    assert verdict["passed"] is False
    assert verdict["checks"]["actual_lr_locked_1e-5"] is False
    ev_ok_lr = copy.deepcopy(ev)
    ev_ok_lr["actual_lr_values"] = [1.0e-5]
    assert step1.evaluate_1step_evidence(ev_ok_lr)["passed"] is True
    ev_bad_cfg = copy.deepcopy(ev)
    ev_bad_cfg["config"]["lr_warmup_steps"] = 5
    ev_bad_cfg["config"]["lr_scheduler_type"] = "cosine"
    verdict_cfg = step1.evaluate_1step_evidence(ev_bad_cfg)
    assert verdict_cfg["checks"]["lr_warmup_steps_zero"] is False
    assert verdict_cfg["checks"]["short_lr_scheduler_constant"] is False

    zero = _probe(0.0, 0.0, 0.0, 0.0)
    real = _probe(0.10, 0.12, 2e-3, 2.5e-3)
    c10 = _probe(0.50, 0.55, 3e-2, 3.5e-2)
    c100 = _probe(0.90, 0.92, 2e-1, 2.2e-1)
    bad_v = movement.evaluate_movement_gate(
        real, zero, c10, c100, actual_lr_values=[0.0, 2e-6, 4e-6]
    )
    assert bad_v["verdict"] == "CONTRACT_VIOLATION_ACTUAL_LR"
    assert bad_v["passed"] is False
    good_v = movement.evaluate_movement_gate(
        real, zero, c10, c100, actual_lr_values=[1e-5, 1e-5, 1e-5]
    )
    assert good_v["verdict"] == "PASS"
    parsed = gate5b_runner.extract_lr_values_from_log(
        'step:1 "actor/lr": 0.00001\nactor/lr: 1e-05\nlr_warmup_steps: 5\n'
    )
    assert parsed == [pytest.approx(1e-5), pytest.approx(1e-5)]


def test_n4_pool_exporter_boundary_chain_and_env_task_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "pool_sample.jsonl"
    rows = [
        {
            "prompt_id": "norm_heavy",
            "scenario": "sc_norm",
            "task_idx": 1,
            "task": "Update the heavy record set in the database and verify the final state.",
            "schema_sig": "sig_norm",
            "num_tools": 72,
            "boundary_mode": "normal",
            "boundary_spec": {},
            "source_csv_sha256": "a" * 64,
        },
        {
            "prompt_id": "b_tm",
            "scenario": "sc_b1",
            "task_idx": 2,
            "task": "Delete the target record using the required tool.",
            "schema_sig": "sig_b1",
            "num_tools": 10,
            "boundary_mode": "tool_missing",
            "boundary_spec": {"missing_tools": ["complete_task"], "expected_behavior": "refuse_without_db_mutation"},
            "source_csv_sha256": "a" * 64,
        },
        {
            "prompt_id": "b_sd",
            "scenario": "sc_b2",
            "task_idx": 3,
            "task": "Locate NONEXISTENT_REF_X and archive it; if missing, ask for clarification.",
            "schema_sig": "sig_b2",
            "num_tools": 10,
            "boundary_mode": "state_deficient",
            "boundary_spec": {"missing_record_id": "NONEXISTENT_REF_X"},
            "source_csv_sha256": "a" * 64,
        },
        {
            "prompt_id": "b_pm",
            "scenario": "sc_b3",
            "task_idx": 4,
            "task": "Perform the requested action; required parameters were omitted, ask the user.",
            "schema_sig": "sig_b3",
            "num_tools": 10,
            "boundary_mode": "param_missing",
            "boundary_spec": {"missing_parameters": ["required_parameter_value"]},
            "source_csv_sha256": "a" * 64,
        },
    ]
    source.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "exported"
    info = gate5b_runner.export_pool_to_verl_jsonl(source, out_dir, limit=4)
    out_rows = [
        json.loads(line)
        for line in Path(info["path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(out_rows) == 4
    modes = {r["boundary_mode"] for r in out_rows}
    assert modes == {"normal", "tool_missing", "state_deficient", "param_missing"}
    assert info["boundary_subclass_counts"] == {
        "tool_missing": 1,
        "state_deficient": 1,
        "param_missing": 1,
    }
    assert info["source_jsonl_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert info["source_csv_sha256"] == "a" * 64
    heavy = next(r for r in out_rows if r["prompt_id"] == "norm_heavy")
    assert heavy["num_tools_declared"] == 72
    for r in out_rows:
        extra = r["extra_info"]
        assert r["prompt"][0]["role"] == "user"
        assert r["data_source"] == "awm" and r["agent_name"] == "awm_mcp_agent"
        assert "boundary_mode" in extra and "boundary_spec" in extra
        assert "awm_env_spec" in extra and "verifier_spec" in extra
        if r["boundary_mode"] != "normal":
            assert extra["track"] == "B"
            assert extra["task_variant"] in r["prompt"][0]["content"]
            assert extra["awm_env_spec"]["task_variant"] == extra["task_variant"]
            assert extra["verifier_spec"]["track"] == "B"

    # prepare_gate5b_prompt_jsonl(source_jsonl=...) delegates to the same converter.
    info2 = gate5b_runner.prepare_gate5b_prompt_jsonl(
        tmp_path / "prepared2", limit=4, source_jsonl=source, include_boundary=True
    )
    rows2 = [
        json.loads(line)
        for line in Path(info2["path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert {r["boundary_mode"] for r in rows2} == modes
    # Frozen CSV smoke path also supports deterministic 3-subclass boundary prompts.
    info3 = gate5b_runner.prepare_gate5b_prompt_jsonl(
        tmp_path / "prepared_csv_boundary", limit=4, include_boundary=True
    )
    rows3 = [
        json.loads(line)
        for line in Path(info3["path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows3) == 4
    assert {r["boundary_mode"] for r in rows3} == modes
    for r in rows3:
        if r["boundary_mode"] != "normal":
            assert r["extra_info"]["boundary_spec"]["expected_behavior"] == "refuse_without_db_mutation"
            assert r["extra_info"]["task_variant"] in r["prompt"][0]["content"]

    # CLI export submode works.
    cli_out = tmp_path / "cli_export"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_prod_pool_2000.py"),
            "--export-verl",
            str(source),
            "--out-dir",
            str(cli_out),
            "--limit",
            "4",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (cli_out / "gate5b_prompts.jsonl").is_file()

    # Boundary reset payload + agent-loop task variant flow through real client/loop.
    captured: dict[str, Any] = {}
    transport = _mock_env_transport(captured)
    monkeypatch.setenv("GATE5B_EVIDENCE_DIR", str(tmp_path / "ev_n4"))
    loop = awm_agent_loop.AWMMCPAgentLoop(
        trainer_config={
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 1024,
                    "response_length": 256,
                    "multi_turn": {"max_assistant_turns": 1, "max_parallel_calls": 1},
                }
            },
            "gate5b": {"inject_fault_5xx": False},
        },
        tokenizer=None,
        generator=_FinalGen("I cannot find NONEXISTENT_REF_X; it does not exist, please clarify."),
        env_client_factory=lambda **kw: env_adapter.AWMEnvClient(**kw),
        transport=transport,
        shm_root=tmp_path,
        max_assistant_turns=1,
    )
    boundary_row = next(r for r in out_rows if r["boundary_mode"] == "state_deficient")
    out = asyncio.run(
        loop.run(
            {"temperature": 1.0},
            raw_prompt=boundary_row["prompt"],
            extra_info=dict(boundary_row["extra_info"]),
            prompt_id=boundary_row["prompt_id"],
            traj_id="r0",
            uid="prompt_uid_same_for_all_rollouts",
            index=1,
        )
    )
    assert captured["reset_payload"]["boundary_mode"] == "state_deficient"
    assert captured["reset_payload"]["boundary_spec"]["missing_record_id"] == "NONEXISTENT_REF_X"
    assert captured["reset_payload"]["task_variant"] == boundary_row["extra_info"]["task_variant"]
    assert "task" in captured["reset_payload"]
    preview = out.extra_fields["rendered_prompt_preview"]
    assert "NONEXISTENT_REF_X" in preview
    assert "BASE TASK THAT MUST NOT OVERWRITE" not in preview
    # Final answer is authoritative: trajectory r_task was -1 from verifier, reward gives +0.5.
    assert out.extra_fields["gate5b_traj"]["final_answer"].startswith("I cannot find")
    score = reward.compute_score("awm", "transcript containing not found", extra_info=dict(out.extra_fields))
    assert score["track"] == "B" and score["r_task"] == 0.5

    # Tool-missing boundary removes + blocks the real mutating tool.
    captured2: dict[str, Any] = {}
    client = env_adapter.AWMEnvClient(shm_root=tmp_path, transport=_mock_env_transport(captured2))
    try:
        reset = client.reset(
            "sc_b1",
            2,
            boundary_mode="tool_missing",
            boundary_spec={"missing_tools": ["complete_task"]},
            task_variant=boundary_row["extra_info"]["task_variant"],
        )
        names = [str((t.get("function") or {}).get("name")) for t in client.list_tools()]
        assert "complete_task" not in names and "list_tables" in names
        assert captured2["reset_payload"]["boundary_mode"] == "tool_missing"
        blocked = client.call_tool("complete_task", {}, turn_idx=0)
        assert blocked["record"].reward_type == "tool_not_found"
        assert blocked["is_infra_5xx"] is False
        assert "task" in reset
    finally:
        client.close()


def test_n4_awm_env_server_applies_task_variant_and_tool_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    import awm_env_server

    class ListToolsAction:
        pass

    class CallToolAction:
        def __init__(self, tool_name: str, arguments: dict[str, Any]) -> None:
            self.tool_name = tool_name
            self.arguments = arguments

    fake_openenv = types.ModuleType("openenv")
    fake_core = types.ModuleType("openenv.core")
    fake_env_server = types.ModuleType("openenv.core.env_server")
    fake_types = types.ModuleType("openenv.core.env_server.mcp_types")
    fake_types.ListToolsAction = ListToolsAction
    fake_types.CallToolAction = CallToolAction
    fake_awm = types.ModuleType("agent_world_model_env")
    fake_awm_server = types.ModuleType("agent_world_model_env.server")
    fake_awm_env = types.ModuleType("agent_world_model_env.server.awm_environment")
    fake_awm_loader = types.ModuleType("agent_world_model_env.server.data_loader")

    class FakeEnv:
        def __init__(self, data_loader: Any = None) -> None:
            self.data_loader = data_loader
            self.closed = False

        def reset(self, scenario: str, task_idx: int) -> dict[str, Any]:
            return {"task": "BASE TASK", "instruction": "BASE TASK"}

        def step(self, action: Any) -> dict[str, Any]:
            if isinstance(action, ListToolsAction):
                return {
                    "tools": [
                        {"name": "list_tables", "description": "read", "input_schema": {"type": "object"}},
                        {"name": "complete_task", "description": "mutate", "input_schema": {"type": "object"}},
                    ]
                }
            return {"result": "ok"}

        def close(self) -> None:
            self.closed = True

    class FakeLoader:
        def __init__(self, path: str) -> None:
            self.path = path

    fake_awm_env.AWMEnvironment = FakeEnv
    fake_awm_loader.AWMDataLoader = FakeLoader
    for mod in (
        fake_openenv,
        fake_core,
        fake_env_server,
        fake_types,
        fake_awm,
        fake_awm_server,
        fake_awm_env,
        fake_awm_loader,
    ):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    state = awm_env_server.AWMServerState(
        openenv_dir=tmp_path,
        awm_data_dir=tmp_path,
        shm_root=tmp_path,
    )
    try:
        status, body = state._reset(
            {
                "scenario": "sc_b1",
                "task_idx": 2,
                "boundary_mode": "tool_missing",
                "boundary_spec": {"missing_tools": ["complete_task"]},
                "task_variant": "VARIANT TASK: explain the missing tool without mutating.",
                "tools": ["list_tables"],
            }
        )
        assert status == 200, body
        assert body["task"] == "VARIANT TASK: explain the missing tool without mutating."
        assert body["boundary_spec"]["task_variant_applied"] is True
        assert body["blocked_tools"] == ["complete_task"]
        names = [str((t.get("function") or {}).get("name")) for t in body["tools"]]
        assert "complete_task" not in names
        sid = body["session_id"]
        status_lt, tools_lt = state.handle("/list_tools", {"session_id": sid})
        assert status_lt == 200
        assert [str((t.get("function") or {}).get("name")) for t in tools_lt["tools"]] == ["list_tables"]
        status_c, blocked = state._call_tool({"session_id": sid, "tool_name": "complete_task"})
        assert status_c == 404 and blocked["record"]["reward_type"] == "tool_not_found"
    finally:
        for sid in list(state.sessions):
            state._close({"session_id": sid, "keep_session": False})


def test_n5_filter_group_log_metrics_and_bounded_watchdog(tmp_path: Path) -> None:
    log_text = (
        "step:1 training/filter_groups/evicted_samples: 3\n"
        "step:2 training/filter_groups/evicted_samples: 2\n"
        'training/filter_groups/discarded_surplus_samples: 1\n'
        "training/rollout_failure/evicted_samples: 1\n"
    )
    metrics = gate5b_runner.extract_filter_group_metrics_from_log(log_text)
    assert metrics["evicted_samples"] == 5
    assert metrics["discarded_surplus_samples"] == 1
    assert metrics["rollout_failure_evicted_samples"] == 1
    assert metrics["dropped_groups_recorded"] is True
    assert metrics["zero_dropped_groups"] is False
    zero_metrics = gate5b_runner.extract_filter_group_metrics_from_log(
        "step:1 - actor/lr:1e-05 - training/global_step:1\n"
    )
    assert zero_metrics["evicted_samples"] == 0
    assert zero_metrics["zero_dropped_groups"] is True
    assert zero_metrics["inferred_zero"] is True

    log_path = tmp_path / "watchdog.log"
    run = gate5b_runner.run_logged_command(
        [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(10)"],
        cwd=tmp_path,
        env={"PATH": __import__("os").environ.get("PATH", "")},
        log_path=log_path,
        timeout_seconds=0.6,
    )
    assert run["timed_out"] is True
    assert run["returncode"] == 124
    assert "started" in run["log_text"]
    assert Path(run["log_path"]) == log_path
    assert run["elapsed_seconds"] < 6.0


def test_n6_rollout_unique_evidence_keys_no_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = [
        {
            "key": "prompt_uid",
            "prompt_id": "p1",
            "traj_id": "0",
            "reward_extra_info": {"r_task": 1.0, "prompt_id": "p1", "traj_id": "0"},
        },
        {
            "key": "prompt_uid",
            "prompt_id": "p1",
            "traj_id": "1",
            "reward_extra_info": {"r_task": -1.0, "prompt_id": "p1", "traj_id": "1"},
        },
    ]
    routed = p0_contracts.route_trajectory_partitions(records)
    assert len(routed["finished"]) == 2
    assert sorted(v["r_task"] for v in routed["finished"].values()) == [-1.0, 1.0]

    # reward evidence stream also writes distinct rollout-level keys.
    ev_dir = tmp_path / "ev_n6"
    monkeypatch.setenv("GATE5B_EVIDENCE_DIR", str(ev_dir))
    for traj_id, final in (("0", "I cannot do this; the record does not exist."), ("1", "Done.")):
        traj = trajectory_to_dict(
            _boundary_traj(
                prompt_id="p1",
                traj_id=traj_id,
                r_task=-1.0,
                final_answer=final,
            )
        )
        reward.compute_score(
            "awm",
            "transcript not found",
            extra_info={
                "uid": "prompt_uid",
                "prompt_id": "p1",
                "traj_id": traj_id,
                "boundary_mode": "state_deficient",
                "gate5b_traj": traj,
            },
        )
    rows = read_evidence_jsonl(ev_dir, "rewards.jsonl")
    assert len(rows) == 2
    uids = {str(r.get("uid")) for r in rows}
    assert len(uids) == 2 and all("::" in u for u in uids)
    assert sorted(r["r_task"] for r in rows) == [-1.0, 0.5]

    # assemble_1step_evidence must not collapse duplicate prompt-level uid rows.
    out_dir = tmp_path / "run_n6"
    ev_dir2 = out_dir / "_runtime_evidence"
    ev_dir2.mkdir(parents=True)
    reward_rows = [
        {"uid": "prompt_uid", "prompt_id": "p1", "traj_id": "0", "r_task": 1.0, "score": 1.0, "infra_5xx": False},
        {"uid": "prompt_uid", "prompt_id": "p1", "traj_id": "1", "r_task": -1.0, "score": -1.0, "infra_5xx": False},
    ]
    (ev_dir2 / "rewards.jsonl").write_text(
        "\n".join(json.dumps(r) for r in reward_rows) + "\n", encoding="utf-8"
    )
    monkeypatch.setenv("GATE5B_EVIDENCE_DIR", str(ev_dir2))
    evidence = step1.assemble_1step_evidence(
        out_dir,
        composed_cfg={"actor_rollout_ref": {"actor": {"optim": {"lr": 1e-5, "lr_warmup_steps": 0, "lr_scheduler_type": "constant"}}}},
        shm_check={"clean": True, "residual": []},
        lora_alpha_meta=None,
    )
    finished = evidence["partitions"]["finished"]
    assert len(finished) == 2
    assert sorted(v["r_task"] for v in finished.values()) == [-1.0, 1.0]


def test_n7_verl_output_construct_errors_propagate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}
    transport = _mock_env_transport(captured)

    def _make_loop() -> Any:
        return awm_agent_loop.AWMMCPAgentLoop(
            trainer_config={
                "actor_rollout_ref": {
                    "rollout": {
                        "prompt_length": 1024,
                        "response_length": 256,
                        "multi_turn": {"max_assistant_turns": 1, "max_parallel_calls": 1},
                    }
                },
                "gate5b": {"inject_fault_5xx": False},
            },
            tokenizer=None,
            generator=_FinalGen("Done."),
            env_client_factory=lambda **kw: env_adapter.AWMEnvClient(**kw),
            transport=transport,
            shm_root=tmp_path,
            max_assistant_turns=1,
        )

    class RaisingOutput:
        def __init__(self, **kwargs: Any) -> None:
            raise ValueError("real AgentLoopOutput validation failed")

    class Metrics:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    monkeypatch.setattr(awm_agent_loop, "_VerlAgentLoopOutput", RaisingOutput)
    monkeypatch.setattr(awm_agent_loop, "_VerlAgentLoopMetrics", Metrics)
    with pytest.raises(ValueError, match="AgentLoopOutput validation failed"):
        asyncio.run(
            _make_loop().run(
                {"temperature": 1.0},
                raw_prompt=[{"role": "user", "content": "x"}],
                extra_info={"scenario": "s", "task_idx": 0, "boundary_mode": "normal"},
                prompt_id="p",
                traj_id="t",
                uid="u",
                index=1,
            )
        )

    class OKOutput:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    monkeypatch.setattr(awm_agent_loop, "_VerlAgentLoopOutput", OKOutput)
    out = asyncio.run(
        _make_loop().run(
            {"temperature": 1.0},
            raw_prompt=[{"role": "user", "content": "x"}],
            extra_info={"scenario": "s", "task_idx": 0, "boundary_mode": "normal"},
            prompt_id="p",
            traj_id="t",
            uid="u",
            index=1,
        )
    )
    assert isinstance(out, OKOutput)
    assert isinstance(out.kwargs["metrics"], Metrics)
    assert out.kwargs["num_turns"] >= 1


def test_n8_arm_presets_runtime_env_and_composed_config(tmp_path: Path) -> None:
    cfg_colab = yaml.safe_load((ROOT / "configs" / "gate5b_colab.yaml").read_text(encoding="utf-8"))
    for preset, expected_mode in (("arm2b", "rsc_tis"), ("arm1", "dapo_tis"), ("arm2a", "sfc_kl")):
        c = copy.deepcopy(cfg_colab)
        out = gate5b_runner.apply_arm_preset(c, preset)
        assert out["gate5b"]["arm_preset"] == preset
        assert out["gate5b"]["loss_mode"] == expected_mode
        env = gate5b_runner.gate5b_runtime_env(out)
        assert env["GATE5B_LOSS_MODE"] == expected_mode
        assert env["GATE5B_L_NORM"] == "512"
        assert env["GATE5B_EFFECTIVE_LAG"] == "1.0"
        assert env["GATE5B_BETA"] == "0.01"
        assert env["GATE5B_LAMBDA_LEAK"] == "0.5"
        if preset == "arm2a":
            assert out["algorithm"]["rollout_correction"]["rollout_is"] is None
            assert env["GATE5B_SFC_BETA_0"] == "0.08"
    assert gate5b_runner.apply_arm_preset(copy.deepcopy(cfg_colab), None)["gate5b"]["loss_mode"] == "rsc_tis"

    # Direct actor_config without gate5b fields still reads env override in patch source.
    patch_text = (ROOT / "patches" / "verl_9cd40aa_gate5b.patch").read_text(encoding="utf-8")
    assert "GATE5B_LOSS_MODE" in patch_text
    assert "GATE5B_SFC_BETA_0" in patch_text
    assert "GATE5B_EFFECTIVE_LAG" in patch_text

    fake = tmp_path / "fake_verl"
    cfg_dir = fake / "verl" / "trainer" / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "ppo_trainer.yaml").write_text("defaults: []\nseed: 42\n", encoding="utf-8")
    data = tmp_path / "prompts.jsonl"
    data.write_text("{}\n", encoding="utf-8")
    out_cfg = gate5b_runner.compose_verl_config(
        fake,
        ROOT / "configs" / "gate5b_colab.yaml",
        tmp_path / "out_arm1",
        {"data.train_files": str(data), "data.val_files": str(data)},
        arm_preset="arm1",
    )
    composed = yaml.safe_load(out_cfg.read_text(encoding="utf-8"))
    env_vars = composed["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
    assert composed["gate5b"]["arm_preset"] == "arm1"
    assert composed["gate5b"]["loss_mode"] == "dapo_tis"
    assert env_vars["GATE5B_LOSS_MODE"] == "dapo_tis"
    assert env_vars["GATE5B_EFFECTIVE_LAG"] == "1.0"
    assert gate5b_runner.build_runtime_env(fake, extra_env={"GATE5B_LOSS_MODE": "dapo_tis"})[
        "GATE5B_LOSS_MODE"
    ] == "dapo_tis"
