"""M9 repair regressions: fail-closed evidence, runtime classification, config, data, env."""

from __future__ import annotations

import asyncio
import copy
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

from gate5b import awm_agent_loop, env_adapter, p0_contracts, reward, runner as gate5b_runner  # noqa: E402
from gate5b import telemetry  # noqa: E402
import bootstrap_repro_env as repro_env  # noqa: E402
import export_arm0_messages as arm0_export  # noqa: E402
import gate5b_autodl_run as autodl_run  # noqa: E402
import merge_pool_outcomes as outcome_merge  # noqa: E402
import verl_gate5b_1step as step1  # noqa: E402


def test_reward_standalone_import_and_http_classification() -> None:
    # Standalone file-path loader must not fail on relative imports.
    spec = importlib.util.spec_from_file_location("reward_standalone_m9", ROOT / "src" / "gate5b" / "reward.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    assert mod.classify_tool_error(http_status=400, reward_type="ok") == ("http_4xx", False)
    assert mod.classify_tool_error(http_status=500, reward_type="ok") == ("http_500_app", False)
    assert mod.classify_tool_error(http_status=503, reward_type="ok") == ("infra_5xx", True)
    assert mod.classify_tool_error(http_status=200, reward_type="ok") == ("ok", False)


def test_awm_client_real_http_400_500_classification(tmp_path: Path) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            path = self.path.rstrip("/")
            if path == "/reset":
                self._send(
                    200,
                    {
                        "session_id": "s1",
                        "task": "t",
                        "tools": [
                            {"type": "function", "function": {"name": "bad400", "description": "x", "parameters": {"type": "object"}}},
                            {"type": "function", "function": {"name": "app500", "description": "x", "parameters": {"type": "object"}}},
                            {"type": "function", "function": {"name": "infra503", "description": "x", "parameters": {"type": "object"}}},
                            {"type": "function", "function": {"name": "oktool", "description": "x", "parameters": {"type": "object"}}},
                        ],
                        "init_db_hash": "",
                    },
                )
                return
            if path == "/close":
                self._send(200, {"ok": True})
                return
            tool = payload.get("tool_name")
            if tool == "bad400":
                self._send(400, {"error": "bad request", "record": {"reward_type": "http_4xx", "http_status": 400}})
            elif tool == "app500":
                self._send(500, {"error": "app error", "record": {"reward_type": "http_500_app", "http_status": 500}})
            elif tool == "infra503":
                self._send(503, {"error": "infra", "record": {"reward_type": "infra_5xx", "http_status": 503}})
            else:
                self._send(200, {"obs_text": "ok", "record": {"reward_type": "ok", "http_status": 200}, "is_infra_5xx": False})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        client = env_adapter.AWMEnvClient(base_url=f"http://{host}:{port}", shm_root=tmp_path)
        try:
            client.reset("scenario", 0)
            r400 = client.call_tool("bad400", {}, turn_idx=0)
            assert r400["record"].reward_type == "http_4xx" and r400["is_infra_5xx"] is False
            r500 = client.call_tool("app500", {}, turn_idx=1)
            assert r500["record"].reward_type == "http_500_app" and r500["is_infra_5xx"] is False
            r503 = client.call_tool("infra503", {}, turn_idx=2)
            assert r503["record"].reward_type == "infra_5xx" and r503["is_infra_5xx"] is True
        finally:
            client.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_official_env_db_hash_propagates_and_boundary_removes_real_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Minimal fake openenv mcp_types module for the in-process adapter.
    import types

    fake_openenv = types.ModuleType("openenv")
    fake_core = types.ModuleType("openenv.core")
    fake_env_server = types.ModuleType("openenv.core.env_server")
    fake_types = types.ModuleType("openenv.core.env_server.mcp_types")

    class CallToolAction:
        def __init__(self, tool_name: str, arguments: dict[str, Any]) -> None:
            self.tool_name = tool_name
            self.arguments = arguments

    class ListToolsAction:
        pass

    fake_types.CallToolAction = CallToolAction
    fake_types.ListToolsAction = ListToolsAction
    for mod in (fake_openenv, fake_core, fake_env_server, fake_types):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    db = tmp_path / "official.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (id INTEGER, status TEXT)")
    conn.execute("INSERT INTO t VALUES (1, 'open')")
    conn.commit()
    conn.close()

    class FakeEnv:
        def __init__(self) -> None:
            self.db_path = db
            self.closed = False

        def reset(self, scenario: str, task_idx: int) -> dict[str, Any]:
            return {"task": "update", "session_id": "s"}

        def step(self, action: Any) -> dict[str, Any]:
            if isinstance(action, ListToolsAction):
                return {
                    "tools": [
                        {"name": "list_tables", "description": "read", "input_schema": {"type": "object", "properties": {}}},
                        {"name": "complete_task", "description": "mutate", "input_schema": {"type": "object", "properties": {}}},
                    ]
                }
            if getattr(action, "tool_name", None) == "complete_task":
                c = sqlite3.connect(db)
                c.execute("UPDATE t SET status='done' WHERE id=1")
                c.commit()
                c.close()
                return {"result": "updated", "reward_type": "ok"}
            if getattr(action, "tool_name", None) == "verify":
                return {"verify_result": {"result": "complete", "execution_status": "success"}, "ever_mutated_db": True}
            return {"result": "ok", "reward_type": "ok"}

        def close(self) -> None:
            self.closed = True

    client = env_adapter.AWMEnvClient(shm_root=tmp_path, official_env=FakeEnv())
    try:
        client.reset("scenario", 0, boundary_mode="normal")
        tools = client.list_tools()
        assert len(tools) == 2
        res = client.call_tool("complete_task", {}, turn_idx=0)
        assert res["record"].db_hash_before != res["record"].db_hash_after
        assert client.ever_mutated_db is True
        ver = client.verify()
        assert ver["ever_mutated_db"] is True
    finally:
        client.close()

    # Tool-missing boundary removes a real mutating tool and blocks calls.
    client2 = env_adapter.AWMEnvClient(shm_root=tmp_path, official_env=FakeEnv())
    try:
        reset = client2.reset(
            "scenario",
            0,
            boundary_mode="tool_missing",
            boundary_spec={"missing_tools": ["complete_task"]},
        )
        assert all(
            str((t.get("function") or {}).get("name")) != "complete_task" for t in client2.list_tools()
        )
        blocked = client2.call_tool("complete_task", {}, turn_idx=0)
        assert blocked["record"].reward_type == "tool_not_found"
        assert blocked["is_infra_5xx"] is False
    finally:
        client2.close()


def test_runtime_prompt_cap_compaction_and_overflow_fail_closed() -> None:
    loop = awm_agent_loop.AWMMCPAgentLoop(
        trainer_config={"actor_rollout_ref": {"rollout": {"dynamic_prompt_token_cap": 99999}}},
        tokenizer=None,
        generator=None,
    )
    loop._count_prompt_tokens = lambda text: len(text)  # deterministic local measurement
    messages = [{"role": "user", "content": "do the task"}]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "update_record",
                "description": "x" * 400,
                "parameters": {
                    "type": "object",
                    "description": "y" * 400,
                    "properties": {"record_id": {"type": "string", "description": "z" * 400}},
                },
            },
        }
    ]
    full_text, _, _ = loop._render_once(messages, tools)
    compacted = loop._compact_tool_schemas(tools)
    compact_text, _, _ = loop._render_once(messages, compacted)
    assert len(compact_text) < len(full_text)
    loop.prompt_token_cap = len(compact_text) + 5
    text, injected, renderer = loop._render_messages_text(messages, tools)
    assert injected is True and renderer.endswith("schema_compacted")
    assert len(text) <= loop.prompt_token_cap
    assert loop._last_prompt_compaction["compaction_applied"] is True
    loop.prompt_token_cap = 10
    with pytest.raises(RuntimeError, match="prompt length"):
        loop._render_messages_text(messages, tools)


def test_list_tools_failure_and_empty_tools_fail_closed(tmp_path: Path) -> None:
    class EmptyClient(env_adapter.AWMEnvClient):
        def reset(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"session_id": "s", "task": "task", "tools": []}

        def list_tools(self, *, refresh: bool = False) -> list[dict[str, Any]]:
            raise RuntimeError("list_tools failed")

    class Gen:
        async def generate(self, **kwargs: Any) -> Any:
            raise AssertionError("generator must not be called")

    loop = awm_agent_loop.AWMMCPAgentLoop(
        trainer_config={"gate5b": {"inject_fault_5xx": False}},
        tokenizer=None,
        generator=Gen(),
        env_client_factory=lambda **kwargs: EmptyClient(shm_root=tmp_path),
        shm_root=tmp_path,
    )
    with pytest.raises(RuntimeError, match="zero real AWM tool schemas"):
        asyncio.run(
            loop.run(
                {"temperature": 1.0},
                raw_prompt=[{"role": "user", "content": "x"}],
                extra_info={"scenario": "s", "task_idx": 0, "boundary_mode": "normal"},
                prompt_id="p",
                traj_id="t",
                uid="p_t",
                index=1,
            )
        )


def test_compose_interpolation_seed_arm_preset_and_data_exists(tmp_path: Path) -> None:
    fake = tmp_path / "fake_verl"
    cfg_dir = fake / "verl" / "trainer" / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "ppo_trainer.yaml").write_text(
        "defaults: []\n"
        "seed: 42\n"
        "data:\n  max_prompt_length: 512\n  max_response_length: 512\n"
        "actor_rollout_ref:\n"
        "  actor:\n    fsdp_config:\n      seed: 42\n    data_loader_seed: 42\n"
        "  ref:\n    fsdp_config:\n      seed: 42\n"
        "  rollout:\n"
        "    prompt_length: ${oc.select:data.max_prompt_length,512}\n"
        "    response_length: ${oc.select:data.max_response_length,512}\n"
        "critic:\n  fsdp:\n    seed: 42\n  data_loader_seed: 42\n"
        "reward:\n  reward_model:\n    rollout:\n      seed: 42\n",
        encoding="utf-8",
    )
    data = tmp_path / "prompts.jsonl"
    data.write_text("{}\n", encoding="utf-8")
    out = gate5b_runner.compose_verl_config(
        fake,
        ROOT / "configs" / "gate5b_async_prod.yaml",
        tmp_path / "out",
        {"data.train_files": str(data), "data.val_files": str(data)},
        arm_preset="arm2a",
    )
    cfg = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert cfg["actor_rollout_ref"]["rollout"]["prompt_length"] == 4096
    assert cfg["actor_rollout_ref"]["rollout"]["response_length"] == 2048
    for path in (
        "actor_rollout_ref.actor.fsdp_config.seed",
        "actor_rollout_ref.actor.data_loader_seed",
        "actor_rollout_ref.ref.fsdp_config.seed",
        "critic.fsdp.seed",
        "critic.data_loader_seed",
        "reward.reward_model.rollout.seed",
        "reward_model.rollout.seed",
        "data.seed",
        "actor_rollout_ref.rollout.seed",
    ):
        node: Any = cfg
        for part in path.split("."):
            node = node[part]
        assert node == 2026, path
    assert cfg["gate5b"]["arm_preset"] == "arm2a"
    assert cfg["gate5b"]["loss_mode"] == "sfc_kl"
    assert cfg["algorithm"]["rollout_correction"]["rollout_is"] is None
    assert cfg["actor_rollout_ref"]["actor"]["policy_loss"]["rollout_correction"]["rollout_is"] is None
    env = cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
    assert env["GATE5B_LOSS_MODE"] == "sfc_kl"
    assert env["GATE5B_SFC_BETA_0"] == "0.08"
    assert env["GATE5B_L_NORM"] == "512"

    with pytest.raises(gate5b_runner.RunnerError, match="file does not exist"):
        gate5b_runner.compose_verl_config(
            fake,
            ROOT / "configs" / "gate5b_async_prod.yaml",
            tmp_path / "out_missing",
            {"data.train_files": str(tmp_path / "missing.jsonl"), "data.val_files": str(data)},
        )
    with pytest.raises(gate5b_runner.RunnerError, match="unknown gate5b arm preset"):
        gate5b_runner.compose_verl_config(
            fake,
            ROOT / "configs" / "gate5b_async_prod.yaml",
            tmp_path / "out_preset",
            {"data.train_files": str(data), "data.val_files": str(data)},
            arm_preset="does-not-exist",
        )


def test_autodl_report_fail_closed_telemetry_ranges_and_manifest_weights(tmp_path: Path) -> None:
    cfg = {
        "actor_rollout_ref": {"actor": {"fsdp_config": {"fsdp_size": 4}}, "rollout": {"n": 8}},
        "data": {"train_batch_size": 16},
        "trainer": {"nnodes": 1, "n_gpus_per_node": 4, "total_training_steps": 10},
    }
    no_metrics = autodl_run.assemble_autodl_report(
        tmp_path / "no_metrics", composed_cfg=cfg, step_wall_secs=240.0, peak_vram_gib=17.5, kv_blocks=0
    )
    assert no_metrics["stage_b_1step"]["ok"] is False
    assert no_metrics["stage_b_1step"]["nccl_ok"] is False
    assert no_metrics["stage_b_1step"]["weight_sync_ok"] is False
    assert no_metrics["step_time_gate"]["staleness_age"] is None
    assert no_metrics["step_time_gate"]["kl_0"] is None
    assert autodl_run.check_autodl_gates(no_metrics)["passed"] is False

    good = autodl_run.assemble_autodl_report(
        tmp_path / "good",
        composed_cfg=cfg,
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
    assert autodl_run.check_autodl_gates(good)["passed"] is True
    for bad_staleness, bad_kl in ((5.0, 0.0002), (10.0, 0.0), (10.0, -1.0)):
        bad = copy.deepcopy(good)
        bad["step_time_gate"]["staleness_age"] = bad_staleness
        bad["step_time_gate"]["kl_0"] = bad_kl
        assert autodl_run.check_autodl_gates(bad)["passed"] is False

    # Manifest covers adapter weights, not only JSON.
    d = tmp_path / "adapter_manifest"
    d.mkdir()
    (d / "adapter_config.json").write_text("{}", encoding="utf-8")
    (d / "adapter_model.safetensors").write_bytes(b"weights-data")
    manifest = telemetry.write_sha256_manifest(d)
    entries = {line.split("  ", 1)[1] for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()}
    assert "adapter_model.safetensors" in entries
    assert telemetry.verify_sha256_manifest(manifest)["ok"] is True


def test_bootstrap_flash_attn_local_version_tag_accepted() -> None:
    lock = repro_env.load_repro_env_lock()
    good = dict(lock["profiles"]["verl"]["packages"])
    good["flash-attn"] = "2.8.3+cu130torch2.14"
    report = repro_env.check_current_env(
        "verl",
        lock=lock,
        python_version=lock["profiles"]["verl"]["python"],
        query_fn=lambda name: good.get(name),
    )
    assert report["ok"] is True
    assert report["profiles"]["verl"]["packages"]["flash-attn"]["status"] == "ok_local_version_tag"
    bad = dict(good)
    bad["flash-attn"] = "2.8.4+cu130torch2.14"
    report_bad = repro_env.check_current_env(
        "verl",
        lock=lock,
        python_version=lock["profiles"]["verl"]["python"],
        query_fn=lambda name: bad.get(name),
    )
    assert report_bad["ok"] is False
    assert report_bad["profiles"]["verl"]["packages"]["flash-attn"]["ok"] is False


def test_outcome_merge_and_arm0_message_export(tmp_path: Path) -> None:
    candidates = [
        {
            "prompt_id": "p1",
            "scenario": "s1",
            "task_idx": 0,
            "task": "do one",
            "schema_sig": "sig1",
            "boundary_mode": "normal",
            "boundary_spec": {},
        },
        {
            "prompt_id": "p2",
            "scenario": "s1",
            "task_idx": 1,
            "task": "do two",
            "schema_sig": "sig1",
            "boundary_mode": "tool_missing",
            "boundary_spec": {"missing_tools": ["complete_task"]},
        },
    ]
    rollouts = []
    for pid, vals in (("p1", [1.0, -1.0, 1.0, -1.0]), ("p2", [0.5, 0.5, 0.5, 0.5])):
        for i, val in enumerate(vals):
            rollouts.append({"prompt_id": pid, "run_idx": i, "r_task": val, "is_infra_5xx": False})
    outcomes = outcome_merge.merge_candidates_and_rollouts(candidates, rollouts)
    assert len(outcomes) == 2
    by_id = {o["prompt_id"]: o for o in outcomes}
    assert by_id["p1"]["candidate_class"] == "mixed" and by_id["p1"]["pass_count"] == 2
    assert by_id["p2"]["candidate_class"] == "all_pass"
    assert by_id["p2"]["boundary_spec"]["missing_tools"] == ["complete_task"]

    sample_row = {
        "prompt_id": "p1",
        "traj_id": "t1",
        "scenario": "s1",
        "task_idx": 0,
        "r_task": 1.0,
        "verified": True,
        "arm0_messages": [
            {"role": "user", "content": "do one"},
            {"role": "assistant", "content": '<tool_call>{"name":"list_tables","arguments":{}}</tool_call>'},
            {"role": "tool", "content": "{\"tables\": [\"t\"]}"},
            {"role": "assistant", "content": "done"},
        ],
        "tools": [{"type": "function", "function": {"name": "list_tables", "parameters": {}}}],
    }
    converted = arm0_export.convert_row(sample_row)
    assert converted is not None
    tool_msgs = [m for m in converted["messages"] if m["role"] == "tool"]
    assert tool_msgs and tool_msgs[0]["content"].startswith("<tool_response>")
    out_jsonl = tmp_path / "arm0_input.jsonl"
    out_jsonl.write_text(json.dumps(sample_row) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_arm0_messages.py"), "--trajectories", str(out_jsonl), "--out", str(tmp_path / "converted.jsonl")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (tmp_path / "converted.jsonl").exists()


def test_pool_screening_has_no_cross_track_duplicates() -> None:
    from gate5b import pool_builder

    # Light-weight structural test using the real frozen data candidate generator.
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        result = pool_builder.emit_screening_candidates(Path(td) / "screening")
        assert result["ok"] is True
        rows = [
            json.loads(line)
            for line in (Path(td) / "screening" / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        normal = [(r["scenario"], int(r["task_idx"])) for r in rows if r["boundary_mode"] == "normal"]
        boundary = [(r["scenario"], int(r["task_idx"])) for r in rows if r["boundary_mode"] != "normal"]
        assert not (set(normal) & set(boundary))
        assert len(set(normal + boundary)) == len(rows)


def test_awm_env_server_script_help_and_compile() -> None:
    script = ROOT / "scripts" / "awm_env_server.py"
    proc = subprocess.run([sys.executable, str(script), "--help"], cwd=str(ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "/reset" in proc.stdout or "AWM" in proc.stdout
    py = subprocess.run([sys.executable, "-m", "py_compile", str(script)], cwd=str(ROOT), capture_output=True, text=True)
    assert py.returncode == 0, py.stderr


def test_topk_contract_fp32_tolerance(monkeypatch: pytest.MonkeyPatch) -> None:
    # Build a valid fixture then override the summary to emulate 1-ULP rounding.
    ids = torch.arange(64, dtype=torch.long).unsqueeze(0)
    lp = torch.full((1, 64), -6.238324625, dtype=torch.float32)
    lp[0, -1] = float("-inf")
    monkeypatch.setattr(
        p0_contracts,
        "validate_topk_rows",
        lambda *a, **k: {
            "num_rows": 1000,
            "dup_slot_rows": 0.0,
            "rank64_neginf_rows": 1000,
            "rank64_neginf_frac": 1.0,
            "q_mass_min": 1.0,
            "q_mass_mean": 1.0,
            "q_mass_max": 1.0,
            "sc_support_aligned": 0.99999994,
            "sc_support_unknown": 0.0,
        },
    )
    stats = p0_contracts.assert_topk_contract(ids, lp, torch.ones(1, dtype=torch.bool))
    assert stats["sc_support_aligned"] == 0.99999994
