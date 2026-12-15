"""R1/R3 audit regressions: Stage-B probe producer + CSV boundary smoke summary."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from gate5b import runner as gate5b_runner  # noqa: E402
import gate5b_autodl_run as autodl_run  # noqa: E402


def _probe_artifact(*, nccl_ok: bool = True, weight_sync_ok: bool = True) -> dict[str, Any]:
    ranks = []
    for rank in range(4):
        ranks.append(
            {
                "rank": rank,
                "allreduce_sum": 10.0,
                "broadcast_checksum": 1234.0,
                "allreduce_ok": bool(nccl_ok),
                "broadcast_ok": bool(weight_sync_ok),
            }
        )
    return {
        "schema_version": "gate5b_stageb_probe_v1",
        "probe_kind": "torch_distributed_nccl_allreduce_plus_root_weight_broadcast",
        "backend": "nccl",
        "world_size": 4,
        "rank_count": 4,
        "nccl_ok": bool(nccl_ok),
        "weight_sync_ok": bool(weight_sync_ok),
        "passed": bool(nccl_ok and weight_sync_ok),
        "ranks": ranks,
        "error": None,
    }


def _stageb_cfg() -> dict[str, Any]:
    return {
        "actor_rollout_ref": {
            "actor": {"fsdp_config": {"fsdp_size": 4}},
            "rollout": {"n": 8},
        },
        "data": {"train_batch_size": 16},
        "trainer": {"nnodes": 1, "n_gpus_per_node": 4, "total_training_steps": 10},
    }


def test_r3_csv_boundary_smoke_summary_fields(tmp_path: Path) -> None:
    info = gate5b_runner.prepare_gate5b_prompt_jsonl(
        tmp_path / "boundary_smoke", limit=8, include_boundary=True
    )
    rows = [
        json.loads(line)
        for line in Path(info["path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 8
    assert info["include_boundary"] is True
    assert info["num_normal"] == 5
    assert info["num_boundary"] == 3
    assert info["boundary_subclass_counts"] == {
        "tool_missing": 1,
        "state_deficient": 1,
        "param_missing": 1,
    }
    modes = [r["boundary_mode"] for r in rows]
    assert modes.count("normal") == 5
    assert modes.count("tool_missing") == 1
    assert modes.count("state_deficient") == 1
    assert modes.count("param_missing") == 1

    plain = gate5b_runner.prepare_gate5b_prompt_jsonl(tmp_path / "plain", limit=4)
    assert plain["include_boundary"] is False
    assert plain["num_normal"] == 4
    assert plain["num_boundary"] == 0
    assert plain["boundary_subclass_counts"] == {
        "tool_missing": 0,
        "state_deficient": 0,
        "param_missing": 0,
    }


def test_r1_stageb_probe_artifact_validation_and_report_injection(tmp_path: Path) -> None:
    good = _probe_artifact()
    loaded = autodl_run.load_stage_b_probe_artifact(good, expected_world_size=4)
    assert loaded["nccl_ok"] is True and loaded["weight_sync_ok"] is True
    assert loaded["world_size"] == 4 and loaded["rank_count"] == 4

    for bad in (
        {**good, "backend": "gloo"},
        {**good, "world_size": 2},
        {**good, "rank_count": 2},
        {**good, "nccl_ok": "true"},
        {**good, "ranks": good["ranks"][:3]},
        {**good, "nccl_ok": False},  # disagrees with per-rank allreduce_ok=True
        {**good, "ranks": [], "nccl_ok": True, "weight_sync_ok": False},
    ):
        with pytest.raises(autodl_run.RunnerError):
            autodl_run.load_stage_b_probe_artifact(bad, expected_world_size=4)

    # Auto-discovered artifact in out_dir supplies nccl_ok / weight_sync_ok from a
    # real measured producer (not hand-injected stage_b_metrics).
    out_dir = tmp_path / "pass_probe"
    out_dir.mkdir()
    artifact_path = out_dir / "stage_b_probe.json"
    artifact_path.write_text(json.dumps(good), encoding="utf-8")
    report = autodl_run.assemble_autodl_report(
        out_dir,
        composed_cfg=_stageb_cfg(),
        step_wall_secs=240.0,
        peak_vram_gib=17.5,
        kv_blocks=4096,
        stage_b_metrics={"d_kl_ps_q": 0.0002, "peak_vram_gib": 17.0},
        step_metrics={"staleness_age": 10.0, "peak_vram_gib": 17.5},
    )
    assert report["stage_b_1step"]["nccl_ok"] is True
    assert report["stage_b_1step"]["weight_sync_ok"] is True
    assert report["stage_b_1step"]["probe_verified"] is True
    assert report["stage_b_1step"]["probe"]["artifact_path"] == str(artifact_path)
    assert len(report["stage_b_1step"]["probe"]["artifact_sha256"]) == 64
    assert autodl_run.check_autodl_gates(report)["passed"] is True

    # Explicit independent artifact path also works.
    ext_dir = tmp_path / "external_probe"
    ext_dir.mkdir()
    ext_artifact = ext_dir / "measured_stage_b.json"
    ext_artifact.write_text(json.dumps(good), encoding="utf-8")
    report_ext = autodl_run.assemble_autodl_report(
        tmp_path / "ext_report",
        composed_cfg=_stageb_cfg(),
        step_wall_secs=240.0,
        peak_vram_gib=17.5,
        kv_blocks=4096,
        stage_b_metrics={"d_kl_ps_q": 0.0002, "peak_vram_gib": 17.0},
        step_metrics={"staleness_age": 10.0, "peak_vram_gib": 17.5},
        stage_b_probe_path=ext_artifact,
    )
    assert report_ext["stage_b_1step"]["probe_verified"] is True
    assert autodl_run.check_autodl_gates(report_ext)["passed"] is True

    # A real probe artifact reporting false booleans yields a fail-closed report.
    bad_artifact = _probe_artifact(nccl_ok=False, weight_sync_ok=False)
    bad_dir = tmp_path / "bad_probe"
    bad_dir.mkdir()
    (bad_dir / "stage_b_probe.json").write_text(json.dumps(bad_artifact), encoding="utf-8")
    bad_report = autodl_run.assemble_autodl_report(
        bad_dir,
        composed_cfg=_stageb_cfg(),
        step_wall_secs=240.0,
        peak_vram_gib=17.5,
        kv_blocks=4096,
        stage_b_metrics={"d_kl_ps_q": 0.0002, "peak_vram_gib": 17.0},
        step_metrics={"staleness_age": 10.0, "peak_vram_gib": 17.5},
    )
    assert bad_report["stage_b_1step"]["nccl_ok"] is False
    assert bad_report["stage_b_1step"]["weight_sync_ok"] is False
    assert bad_report["stage_b_1step"]["ok"] is False
    assert autodl_run.check_autodl_gates(bad_report)["passed"] is False


def test_r1_stageb_probe_producer_wiring_and_help(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cmd = autodl_run.build_stageb_probe_cmd(tmp_path / "stage_b_probe.json", nproc=4)
    assert "torch.distributed.run" in cmd
    assert "--probe-worker" in cmd
    assert cmd[cmd.index("--nproc_per_node") + 1] == "4"
    assert str(ROOT / "scripts" / "gate5b_autodl_run.py") in cmd

    # Producer orchestration: monkeypatch only the process launcher; artifact must be
    # produced and validated, otherwise fail closed.
    missing_dir = tmp_path / "probe_missing"
    monkeypatch.setattr(
        autodl_run,
        "run_logged_command",
        lambda *a, **k: {
            "returncode": 0,
            "timed_out": False,
            "elapsed_seconds": 0.1,
            "log_path": str(tmp_path / "missing.log"),
            "log_text": "",
        },
    )
    miss = autodl_run.run_stageb_probe(missing_dir, nproc=4, timeout_seconds=5)
    assert miss["ok"] is False
    assert "no artifact" in str(miss["error"])

    good_dir = tmp_path / "probe_good"

    def _fake_run(cmd: list[str], *, cwd: Any, env: Any, log_path: Any, timeout_seconds: Any) -> dict[str, Any]:
        artifact_path = Path(cmd[cmd.index("--probe-out") + 1])
        artifact_path.write_text(json.dumps(_probe_artifact()), encoding="utf-8")
        return {
            "returncode": 0,
            "timed_out": False,
            "elapsed_seconds": 0.2,
            "log_path": str(log_path),
            "log_text": "probe ok",
        }

    monkeypatch.setattr(autodl_run, "run_logged_command", _fake_run)
    hit = autodl_run.run_stageb_probe(good_dir, nproc=4, timeout_seconds=5)
    assert hit["ok"] is True
    assert Path(hit["artifact_path"]).is_file()
    assert len(hit["artifact_sha256"]) == 64
    assert hit["artifact"]["nccl_ok"] is True

    # CLI help exposes independent artifact injection; worker requires --probe-out.
    script = ROOT / "scripts" / "gate5b_autodl_run.py"
    help_proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--stage-b-probe-json" in help_proc.stdout
    worker_no_out = subprocess.run(
        [sys.executable, str(script), "--probe-worker"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert worker_no_out.returncode == 2
    assert "--probe-out" in (worker_no_out.stdout + worker_no_out.stderr)
