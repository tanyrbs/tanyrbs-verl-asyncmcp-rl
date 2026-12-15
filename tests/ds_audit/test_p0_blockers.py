"""P0 blocker regressions: official AWM infra classify, boundary reset, shm session, Stage-B telemetry."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from gate5b import env_adapter, p0_contracts, reward, runner  # noqa: E402
import gate5b_autodl_run as autodl_run  # noqa: E402


class ListToolsAction:
    pass


class CallToolAction:
    def __init__(self, tool_name: str, arguments: dict[str, Any] | None = None) -> None:
        self.tool_name = tool_name
        self.arguments = dict(arguments or {})


class FakeOfficialEnv:
    tools = [
        {"name": "list_tables", "description": "read", "input_schema": {"type": "object"}},
        {"name": "create_order", "description": "mutate", "input_schema": {"type": "object"}},
        {"name": "delete_order", "description": "mutate", "input_schema": {"type": "object"}},
    ]
    verify_payload: dict[str, Any] = {}
    tool_payload: dict[str, Any] = {"result": "ok", "reward_type": "ok"}
    next_tool_payload: dict[str, Any] | None = None
    next_verify_payload: dict[str, Any] | None = None
    created_dirs: list[str] = []

    def __init__(self, data_loader: Any = None) -> None:
        self.data_loader = data_loader
        self.session_dir: str | None = None
        self.closed = False

    def reset(self, scenario: str, task_idx: int) -> dict[str, Any]:
        self.session_dir = tempfile.mkdtemp(prefix="openenv_awm_")
        FakeOfficialEnv.created_dirs.append(self.session_dir)
        (Path(self.session_dir) / "awm.sqlite").write_bytes(b"")
        return {"task": f"task {scenario}:{task_idx}", "session_dir": self.session_dir}

    def step(self, action: Any) -> dict[str, Any]:
        if isinstance(action, ListToolsAction):
            return {"tools": self.tools}
        if isinstance(action, CallToolAction) and action.tool_name == "verify":
            if FakeOfficialEnv.next_verify_payload is not None:
                return dict(FakeOfficialEnv.next_verify_payload)
            return dict(FakeOfficialEnv.verify_payload)
        if FakeOfficialEnv.next_tool_payload is not None:
            return dict(FakeOfficialEnv.next_tool_payload)
        return dict(FakeOfficialEnv.tool_payload)

    def close(self) -> None:
        self.closed = True


def _install_fake_official_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_openenv = types.ModuleType("openenv")
    fake_core = types.ModuleType("openenv.core")
    fake_env_server = types.ModuleType("openenv.core.env_server")
    fake_types = types.ModuleType("openenv.core.env_server.mcp_types")
    fake_types.ListToolsAction = ListToolsAction
    fake_types.CallToolAction = CallToolAction
    fake_awm = types.ModuleType("agent_world_model_env")
    fake_awm_server = types.ModuleType("agent_world_model_env.server")
    fake_awm_env = types.ModuleType("agent_world_model_env.server.awm_environment")
    fake_awm_env.AWMEnvironment = FakeOfficialEnv
    fake_awm_loader = types.ModuleType("agent_world_model_env.server.data_loader")

    class FakeLoader:
        def __init__(self, path: str) -> None:
            self.path = path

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


def _server_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    _install_fake_official_modules(monkeypatch)
    import awm_env_server

    FakeOfficialEnv.created_dirs = []
    FakeOfficialEnv.next_verify_payload = None
    FakeOfficialEnv.next_tool_payload = None
    return awm_env_server.AWMServerState(
        openenv_dir=tmp_path,
        awm_data_dir=tmp_path,
        shm_root=tmp_path,
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"reward_type": "no_verifier", "verify_result": {}, "reward": 0.0},
        {"reward_type": "judge_error", "verify_result": {"error": "judge crashed"}, "reward": 0.0},
        {"reward_type": "server_error", "verify_result": {}, "reward": 0.0},
        {"reward_type": "timeout", "verify_result": {}, "reward": 0.0},
        {"reward_type": "judge_error", "verify_result": {"execution_status": "error"}, "reward": 0.0},
    ],
)
def test_p0_1_official_verifier_infra_shapes_never_emit_minus_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]
) -> None:
    state = _server_state(tmp_path, monkeypatch)
    try:
        status, reset = state._reset({"scenario": "s", "task_idx": 0})
        assert status == 200
        sid = reset["session_id"]
        FakeOfficialEnv.next_verify_payload = payload
        status_v, body = state._verify({"session_id": sid, "final_answer": "x"})
        assert status_v == 200
        assert body["is_infra_5xx"] is True
        assert body["r_task"] == 0.0
        assert body["failure_reason"] == "verifier_execution_error"
        # Reward path must route verifier infra to failure_keys, never -1.0 finished.
        scored = reward.compute_score(
            "awm",
            "done",
            extra_info={"verify_result": body["verify_dump"], "gate5b_traj": {}},
            require_gate5b_traj=False,
        )
        assert scored["infra_5xx"] is True and "r_task" not in scored
        assert scored["failure_reason"] == "verifier_execution_error"
        routed = p0_contracts.route_trajectory_partitions(
            [{"key": "k", "reward_extra_info": scored}]
        )
        assert routed["failure_keys"] == {"k"} and not routed["finished"]
    finally:
        for sid in list(state.sessions):
            state._close({"session_id": sid})


def test_p0_1_official_active_outcomes_and_tool_server_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _server_state(tmp_path, monkeypatch)
    try:
        status, reset = state._reset({"scenario": "s", "task_idx": 0})
        assert status == 200
        sid = reset["session_id"]
        FakeOfficialEnv.next_tool_payload = {"reward_type": "server_error", "error": "mcp subprocess died"}
        status_c, tool_body = state._call_tool({"session_id": sid, "tool_name": "list_tables", "turn_idx": 0})
        assert status_c == 503
        assert tool_body["is_infra_5xx"] is True
        assert tool_body["record"]["reward_type"] == "infra_5xx"

        FakeOfficialEnv.next_verify_payload = {
            "reward_type": "incomplete",
            "reward": 0.0,
            "verify_result": {"result": "incomplete", "execution_status": "success"},
        }
        status_v, body = state._verify({"session_id": sid, "final_answer": "x"})
        assert status_v == 200 and body["is_infra_5xx"] is False and body["r_task"] == -1.0
        FakeOfficialEnv.next_verify_payload = {
            "reward_type": "complete",
            "reward": 1.0,
            "verify_result": {"result": "complete", "execution_status": "success"},
        }
        status_v2, body2 = state._verify({"session_id": sid, "final_answer": "x"})
        assert status_v2 == 200 and body2["is_infra_5xx"] is False and body2["r_task"] == 1.0

        # Direct AWMEnvClient(official_env=...) path uses the same classifier.
        env = FakeOfficialEnv()
        client = env_adapter.AWMEnvClient(
            shm_root=tmp_path, official_env=env, close_fn=env.close
        )
        try:
            client.reset("s", 0)
            FakeOfficialEnv.next_tool_payload = {"reward_type": "server_error", "error": "mcp died"}
            call = client.call_tool("list_tables", {}, turn_idx=0)
            assert call["is_infra_5xx"] is True
            assert call["normalized_reward_type"] == "infra_5xx"
            FakeOfficialEnv.next_verify_payload = {
                "reward_type": "no_verifier",
                "verify_result": {},
                "reward": 0.0,
            }
            ver = client.verify(final_answer="x")
            assert ver["is_infra_5xx"] is True and ver["r_task"] == 0.0
            assert ver["verify_passed"] is False
        finally:
            client.close()
    finally:
        for sid in list(state.sessions):
            state._close({"session_id": sid})


def test_p0_2_server_filtered_tool_missing_not_double_filtered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _server_state(tmp_path, monkeypatch)
    try:
        status, reset = state._reset(
            {
                "scenario": "s",
                "task_idx": 0,
                "boundary_mode": "tool_missing",
                "boundary_spec": {"missing_tools": ["create_order"]},
            }
        )
        assert status == 200, reset
        assert reset["blocked_tools"] == ["create_order"]
        assert reset["boundary_spec"]["missing_tools"] == ["create_order"]
        assert reset["boundary_spec"]["runtime_applied_missing_tools"] == ["create_order"]
        assert [t["function"]["name"] for t in reset["tools"]] == ["list_tables", "delete_order"]

        client = env_adapter.AWMEnvClient(
            shm_root=tmp_path,
            transport=lambda endpoint, payload: state.handle(endpoint, payload)[1],
        )
        try:
            client.reset(
                "s",
                0,
                boundary_mode="tool_missing",
                boundary_spec={"missing_tools": ["create_order"]},
            )
            names = [t["function"]["name"] for t in client.list_tools()]
            assert names == ["list_tables", "delete_order"]
            assert client.blocked_tools == {"create_order"}
            assert client.boundary_spec["missing_tools"] == ["create_order"]
            blocked = client.call_tool("create_order", {}, turn_idx=0)
            assert blocked["is_infra_5xx"] is False
            assert blocked["normalized_reward_type"] == "tool_not_found"
        finally:
            client.close()
    finally:
        for sid in list(state.sessions):
            state._close({"session_id": sid})


def test_p0_3_official_sqlite_dir_under_shm_cleanup_and_verify_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside_temp"
    outside.mkdir()
    shm_root = tmp_path / "shm"
    shm_root.mkdir()
    _install_fake_official_modules(monkeypatch)
    import awm_env_server

    FakeOfficialEnv.created_dirs = []
    FakeOfficialEnv.next_verify_payload = None
    FakeOfficialEnv.next_tool_payload = None
    prev_tempdir = tempfile.tempdir
    tempfile.tempdir = str(outside)
    try:
        state = awm_env_server.AWMServerState(
            openenv_dir=tmp_path, awm_data_dir=tmp_path, shm_root=shm_root
        )
        status, reset = state._reset({"scenario": "s", "task_idx": 0})
        assert status == 200, reset
        sqlite_dir = Path(reset["sqlite_dir"])
        assert sqlite_dir.is_dir() and sqlite_dir.parent == shm_root.resolve()
        assert sqlite_dir.name.startswith("openenv_awm_")
        assert sqlite_dir == Path(FakeOfficialEnv.created_dirs[-1]).resolve()
        assert not any(p.name.startswith("gate5b_awm_srv_") for p in shm_root.iterdir())
        assert tempfile.tempdir == str(outside)  # restored after reset
        sid = reset["session_id"]
        assert sid in state.sessions

        FakeOfficialEnv.next_verify_payload = {
            "reward_type": "complete",
            "reward": 1.0,
            "verify_result": {"result": "complete", "execution_status": "success"},
        }
        status_v, body = state.handle(
            "/verify_and_close", {"session_id": sid, "final_answer": "done"}
        )
        assert status_v == 200 and body["r_task"] == 1.0
        assert body["closed"] is True
        assert sid not in state.sessions
        assert not sqlite_dir.exists()
        assert not FakeOfficialEnv.created_dirs or not Path(FakeOfficialEnv.created_dirs[-1]).exists()
        assert p0_contracts.list_shm_entries(shm_root) == set()
    finally:
        tempfile.tempdir = prev_tempdir

    leak = shm_root / "openenv_awm_leaked"
    leak.mkdir()
    assert "openenv_awm_leaked" in p0_contracts.list_shm_entries(shm_root)
    with pytest.raises(p0_contracts.ShmLeakError):
        p0_contracts.assert_shm_clean(set(), p0_contracts.list_shm_entries(shm_root), shm_root)


def test_p0_4_real_log_telemetry_producers_and_no_env_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staleness_log = (
        "step:1 - training/global_step:1 - training/off_policy/trajectory_staleness/mean:0.0\n"
        "step:8 - training/global_step:8 - training/off_policy/trajectory_staleness/mean:10.0\n"
        "step:9 - training/global_step:9 - training/off_policy/trajectory_staleness/mean:11.0\n"
        "step:10 - training/global_step:10 - training/off_policy/trajectory_staleness/mean:12.0\n"
    )
    m = runner.extract_staleness_metrics_from_log(staleness_log)
    assert m["count"] == 4 and m["max"] == 12.0
    assert m["staleness_age"] == pytest.approx(11.0)
    assert runner.extract_staleness_age_from_log(staleness_log) == pytest.approx(11.0)

    vllm_log = (
        "INFO Initializing a V1 LLM engine with config: CacheConfig(block_size=16, ...)\n"
        "INFO GPU KV cache size: 131,072 tokens\n"
        "INFO Maximum concurrency for 8,192 tokens per request: 16.0x\n"
    )
    kv = runner.extract_kv_cache_stats_from_log(vllm_log)
    assert kv["block_size"] == 16 and kv["block_size_source"] == "parsed"
    assert kv["kv_blocks"] == 8192
    assert runner.extract_kv_cache_stats_from_log("num_gpu_blocks=4096\n")["kv_blocks"] == 4096
    default_blk = runner.extract_kv_cache_stats_from_log("GPU KV cache size: 4096 tokens\n")
    assert default_blk["kv_blocks"] == 256 and default_blk["block_size_source"] == "vllm_default_16"
    assert runner.extract_peak_vram_from_log(
        "step:1 - perf/max_memory_allocated_gb:17.25 - x:1\n"
    ) == pytest.approx(17.25)

    run_dir = tmp_path / "10step"
    run_dir.mkdir()
    run_log = run_dir / "verl_run.log"
    run_log.write_text(staleness_log + vllm_log + "perf/max_memory_allocated_gb:17.4\n", encoding="utf-8")
    telemetry = autodl_run.collect_stage_b_telemetry(
        staleness_log_text=staleness_log,
        staleness_log_path=run_log,
        kv_sources=[{"path": str(run_log), "text": run_log.read_text(encoding="utf-8")}],
    )
    assert telemetry["staleness_age"] == pytest.approx(11.0)
    assert telemetry["kv_blocks"] == 8192
    assert telemetry["peak_vram_gib"] == pytest.approx(17.4)
    assert telemetry["staleness_source"]["metric_key"] == "training/off_policy/trajectory_staleness/mean"
    assert len(telemetry["kv_blocks_source"]["sha256"]) == 64

    # Manual env vars must not supply Stage-B telemetry anymore.
    monkeypatch.setenv("GATE5B_STALENESS_AGE", "10.0")
    monkeypatch.setenv("GATE5B_KL_0", "0.1")
    monkeypatch.setenv("GATE5B_KV_BLOCKS", "4096")
    cfg = {
        "actor_rollout_ref": {
            "actor": {"fsdp_config": {"fsdp_size": 4}},
            "rollout": {"n": 8},
        },
        "data": {"train_batch_size": 16},
        "trainer": {"nnodes": 1, "n_gpus_per_node": 4, "total_training_steps": 10},
    }
    env_only = autodl_run.assemble_autodl_report(
        tmp_path / "env_only",
        composed_cfg=cfg,
        step_wall_secs=240.0,
        peak_vram_gib=17.5,
        kv_blocks=0,
    )
    assert env_only["stage_b_1step"]["kv_blocks"] == 0
    assert env_only["step_time_gate"]["staleness_age"] is None
    assert env_only["step_time_gate"]["kl_0"] is None
    assert autodl_run.check_autodl_gates(env_only)["passed"] is False


def test_p0_4_dry_run_uses_async_prod_overlay_for_10step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_verl = tmp_path / "fake_verl"
    cfg_dir = fake_verl / "verl" / "trainer" / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "ppo_trainer.yaml").write_text("defaults: []\nseed: 42\n", encoding="utf-8")
    out_dir = tmp_path / "dry"
    monkeypatch.setattr(
        autodl_run,
        "run_patch_validation",
        lambda verl_dir: {"ok": True, "patch_check": "TEST_STUB"},
    )
    rc = autodl_run.main(
        [
            "--verl-dir",
            str(fake_verl),
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "dry_run"
    assert meta["config_1step_overlay"].endswith("gate5b_autodl.yaml")
    assert meta["config_10step_overlay"].endswith("gate5b_async_prod.yaml")
    cfg10 = yaml.safe_load(Path(meta["config_10step"]).read_text(encoding="utf-8"))
    assert cfg10["trainer"]["v1"]["trainer_mode"] == "separate_async"
    assert cfg10["trainer"]["total_training_steps"] == 10
    assert cfg10["gate5b"]["target_staleness_min"] == 8
    assert cfg10["gate5b"]["target_staleness_max"] == 14
