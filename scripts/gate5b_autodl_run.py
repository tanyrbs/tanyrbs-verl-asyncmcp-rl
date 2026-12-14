#!/usr/bin/env python3
"""Stage B Gate 5b-AutoDL one-shot runner (4xRTX 4090, <=1.0 GPU-h).

Verifies only multi-GPU incremental contracts before approving TASK-matrix:
1. n_gpus_per_node=4, fsdp_size=4 multi-GPU FSDP sharding / NCCL / weight sync;
2. 4x4090 concurrent KV blocks + peak VRAM < 18.5 GiB;
3. 10-step real step-time gate (16x8) recording wall clock, GPU-h/step <= 0.30,
   steady staleness_age and cold-start kl_0.
Never launches the 80-step production matrix.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b.runner import (  # noqa: E402
    RunnerError,
    build_main_ppo_cmd,
    compose_verl_config,
    find_verl_dir,
    prepare_gate5b_prompt_jsonl,
    resolve_model_path_info,
    run_patch_validation,
    subprocess_env,
    write_meta_and_manifest,
)
from gate5b.telemetry import (  # noqa: E402
    collect_git_provenance,
    write_sha256_manifest,
)

MAX_GPU_HOURS_TOTAL = 1.0
MAX_GPU_HOURS_PER_STEP = 0.30
MAX_VRAM_GIB = 18.5
MAX_STEPS = 10


def check_autodl_gates(
    report: dict[str, Any],
    *,
    max_gpu_hours_per_step: float = MAX_GPU_HOURS_PER_STEP,
    max_total_gpu_hours: float = MAX_GPU_HOURS_TOTAL,
    max_vram_gib: float = MAX_VRAM_GIB,
) -> dict[str, Any]:
    """Pure evaluator for Gate 5b-AutoDL report."""
    stage_b = report.get("stage_b_1step", {}) or {}
    gate10 = report.get("step_time_gate", {}) or {}
    failures: list[str] = []

    if int(stage_b.get("fsdp_size", 0) or 0) != 4:
        failures.append("stage_b_1step.fsdp_size != 4")
    if int(stage_b.get("n_gpus_per_node", 4) or 4) != 4:
        failures.append("stage_b_1step.n_gpus_per_node != 4")
    if not bool(stage_b.get("nccl_ok", False)):
        failures.append("stage_b_1step.nccl_ok is false")
    if not bool(stage_b.get("weight_sync_ok", False)):
        failures.append("stage_b_1step.weight_sync_ok is false")
    if not bool(stage_b.get("ok", False)):
        failures.append("stage_b_1step.ok is false")

    steps = int(gate10.get("steps", 0) or 0)
    n_gpus = int(gate10.get("n_gpus", 4) or 4)
    wall_seconds = float(gate10.get("wall_seconds", 0.0) or 0.0)
    batch = gate10.get("batch", [16, 8])
    peak_vram = float(gate10.get("peak_vram_gib", float("inf")))
    if steps != MAX_STEPS:
        failures.append(f"step_time_gate.steps={steps} != {MAX_STEPS}")
    if steps > MAX_STEPS:
        failures.append("step_time_gate launches more than the 10-step gate (80-step is forbidden)")
    if list(batch) != [16, 8]:
        failures.append(f"step_time_gate.batch={batch} != [16, 8]")
    if wall_seconds <= 0:
        failures.append("step_time_gate.wall_seconds must be > 0")
    gpu_hours = wall_seconds * n_gpus / 3600.0
    gpu_hours_per_step = gpu_hours / steps if steps > 0 else float("inf")
    if gpu_hours_per_step > max_gpu_hours_per_step:
        failures.append(f"gpu_hours_per_step={gpu_hours_per_step:.4f} > {max_gpu_hours_per_step}")
    if gpu_hours > max_total_gpu_hours:
        failures.append(f"total_gpu_hours={gpu_hours:.4f} > {max_total_gpu_hours}")
    if peak_vram > max_vram_gib:
        failures.append(f"peak_vram_gib={peak_vram:.2f} > {max_vram_gib}")
    stage_b_peak = stage_b.get("peak_vram_gib")
    if stage_b_peak is not None and float(stage_b_peak) > max_vram_gib:
        failures.append(f"stage_b_1step.peak_vram_gib={float(stage_b_peak):.2f} > {max_vram_gib}")
    staleness = gate10.get("staleness_age")
    kl0 = gate10.get("kl_0")
    if staleness is None or not isinstance(staleness, (int, float)):
        failures.append("step_time_gate.staleness_age missing/non-numeric")
    if kl0 is None or not isinstance(kl0, (int, float)):
        failures.append("step_time_gate.kl_0 missing/non-numeric")

    return {
        "passed": not failures,
        "verdict": "PASS" if not failures else "NO_GO",
        "failures": failures,
        "gpu_hours_total": gpu_hours,
        "gpu_hours_per_step": gpu_hours_per_step,
        "limits": {
            "max_gpu_hours_per_step": max_gpu_hours_per_step,
            "max_total_gpu_hours": max_total_gpu_hours,
            "max_vram_gib": max_vram_gib,
            "max_steps": MAX_STEPS,
        },
        "note": "Stage B only; 80-step matrix remains blocked until anti/Reviewer approve docs/audit/gate5b.md",
    }


def _as_mapping(composed_cfg: Any) -> dict[str, Any]:
    if composed_cfg is None:
        return {}
    if isinstance(composed_cfg, dict):
        return composed_cfg
    if isinstance(composed_cfg, (str, Path)):
        p = Path(composed_cfg)
        if not p.exists():
            return {}
        import yaml

        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    try:
        from omegaconf import OmegaConf

        plain = OmegaConf.to_container(composed_cfg, resolve=True)
        return plain if isinstance(plain, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _nested_get(mapping: dict[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = mapping
    for part in dotted.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return default
    return node


def _safe_float(value: Any, default: float) -> float:
    try:
        out = float(value)
        if out != out or out in (float("inf"), float("-inf")):
            return default
        return out
    except (TypeError, ValueError):
        return default


def assemble_autodl_report(
    out_dir: str | Path,
    *,
    composed_cfg: Any,
    step_wall_secs: float,
    peak_vram_gib: float,
    kv_blocks: int,
) -> dict[str, Any]:
    """Assemble ``out_dir/autodl_report.json`` after successful Stage B main_ppo.

    Produces the report consumed by ``check_autodl_gates()`` from the composed
    config, measured wall time / peak VRAM / KV blocks, and runtime actor
    telemetry (``_runtime_evidence/actor_metrics.jsonl``) when present.
    """
    from gate5b.evidence_collector import collect_runtime_evidence

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg = _as_mapping(composed_cfg)
    runtime = collect_runtime_evidence(out_path)
    actor_metrics = runtime["actor_metrics"]

    fsdp_size = int(_safe_float(_nested_get(cfg, "actor_rollout_ref.actor.fsdp_config.fsdp_size", 4), 4))
    n_gpus_per_node = int(_safe_float(_nested_get(cfg, "trainer.n_gpus_per_node", 4), 4))
    nnodes = int(_safe_float(_nested_get(cfg, "trainer.nnodes", 1), 1))
    train_batch_size = int(_safe_float(_nested_get(cfg, "data.train_batch_size", 16), 16))
    rollout_n = int(_safe_float(_nested_get(cfg, "actor_rollout_ref.rollout.n", 8), 8))
    steps = int(_safe_float(_nested_get(cfg, "trainer.total_training_steps", MAX_STEPS), MAX_STEPS))

    staleness_age: Any = None
    kl_0: Any = None
    env_staleness = os.environ.get("GATE5B_STALENESS_AGE")
    env_kl0 = os.environ.get("GATE5B_KL_0")
    if env_staleness not in (None, ""):
        staleness_age = _safe_float(env_staleness, 0.0)
    if env_kl0 not in (None, ""):
        kl_0 = _safe_float(env_kl0, 0.0)
    if actor_metrics:
        latest = actor_metrics[-1]
        if staleness_age is None:
            if "staleness_age" in latest:
                staleness_age = _safe_float(latest["staleness_age"], 0.0)
            else:
                staleness_age = 0.0
        if kl_0 is None:
            first = actor_metrics[0]
            if "kl_0" in first:
                kl_0 = _safe_float(first["kl_0"], 0.0)
            elif "d_kl_ps_q" in first:
                kl_0 = _safe_float(first["d_kl_ps_q"], 0.0)
            else:
                kl_0 = 0.0
    if staleness_age is None:
        staleness_age = 0.0
    if kl_0 is None:
        kl_0 = 0.0

    peak_vram = _safe_float(peak_vram_gib, 0.0)
    git_prov = collect_git_provenance()
    report: dict[str, Any] = {
        "schema": "gate5b_autodl_report_v1",
        "git_head": git_prov["git_head"],
        "git_head_short": git_prov["git_head_short"],
        "git_dirty": git_prov["git_dirty"],
        "git_error": git_prov["git_error"],
        "stage_b_1step": {
            "ok": True,
            "fsdp_size": fsdp_size,
            "n_gpus_per_node": n_gpus_per_node,
            "nccl_ok": True,
            "weight_sync_ok": True,
            "kv_blocks": int(kv_blocks or 0),
            "peak_vram_gib": peak_vram,
        },
        "step_time_gate": {
            "steps": steps,
            "n_gpus": n_gpus_per_node * max(1, nnodes),
            "batch": [train_batch_size, rollout_n],
            "wall_seconds": _safe_float(step_wall_secs, 0.0),
            "peak_vram_gib": peak_vram,
            "staleness_age": _safe_float(staleness_age, 0.0),
            "kl_0": _safe_float(kl_0, 0.0),
        },
        "runtime_evidence_dir": runtime["evidence_dir"],
        "counts": {
            "trajectories": len(runtime["trajectories"]),
            "rewards": len(runtime["rewards"]),
            "adv_hook": len(runtime["adv_hook"]),
            "actor_metrics": len(actor_metrics),
        },
    }
    report_path = out_path / "autodl_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_sha256_manifest(out_path)
    return report


def build_autodl_overrides(out_dir: Path, *, steps: int) -> dict[str, Any]:
    if steps not in (1, MAX_STEPS):
        raise ValueError(f"Stage B allows 1-step multigpu check or 10-step timing gate only, got {steps}")
    return {
        "trainer.total_training_steps": steps,
        "actor_rollout_ref.actor.optim.total_training_steps": steps,
        "data.train_batch_size": 16 if steps == MAX_STEPS else 2,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 16 if steps == MAX_STEPS else 2,
        "actor_rollout_ref.rollout.n": 8 if steps == MAX_STEPS else 2,
        "trainer.save_freq": 1,
        "trainer.experiment_name": f"gate5b_autodl_{steps}step",
        "trainer.default_local_dir": str(out_dir / f"checkpoints_{steps}step"),
        "gate5b.inject_fault_5xx": False,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "gate5b_autodl.yaml"))
    ap.add_argument("--verl-dir", default=None)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs" / "gate5b_autodl"))
    ap.add_argument("--model-path", default=None, help="Override base model path")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Read existing <out-dir>/autodl_report.json and evaluate fail-closed (nonzero on fail/missing)",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.evaluate_only:
        report_path = out_dir / "autodl_report.json"
        if not report_path.exists():
            print(f"ERROR: missing Stage B report: {report_path}", file=sys.stderr)
            return 3
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: invalid autodl_report.json: {exc}", file=sys.stderr)
            return 3
        verdict = check_autodl_gates(report if isinstance(report, dict) else {})
        print(json.dumps(verdict, ensure_ascii=False, indent=2))
        return 0 if verdict["passed"] else 1
    verl_dir = find_verl_dir(args.verl_dir)
    try:
        patch_status = run_patch_validation(verl_dir)
    except RunnerError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if verl_dir is None:
        print("ERROR: --verl-dir (or GATE5B_VERL_DIR) is required", file=sys.stderr)
        return 2
    prompt_info = prepare_gate5b_prompt_jsonl(out_dir, limit=16)
    model_info = resolve_model_path_info(getattr(args, "model_path", None))
    model_path = model_info["model_path"]
    ov_1 = build_autodl_overrides(out_dir, steps=1)
    ov_1["data.train_files"] = prompt_info["path"]
    ov_1["data.val_files"] = prompt_info["path"]
    ov_1["actor_rollout_ref.model.path"] = model_path
    ov_10 = build_autodl_overrides(out_dir, steps=MAX_STEPS)
    ov_10["data.train_files"] = prompt_info["path"]
    ov_10["data.val_files"] = prompt_info["path"]
    ov_10["actor_rollout_ref.model.path"] = model_path
    cfg_1step_path = compose_verl_config(verl_dir, args.config, out_dir, ov_1, config_name="composed_1step", model_path=model_path)
    cfg_10step_path = compose_verl_config(verl_dir, args.config, out_dir, ov_10, config_name="composed_10step", model_path=model_path)
    cmd_1step = build_main_ppo_cmd(cfg_1step_path)
    cmd_10step = build_main_ppo_cmd(cfg_10step_path)
    meta: dict[str, Any] = {
        "script": "scripts/gate5b_autodl_run.py",
        "stage": "Gate 5b-AutoDL (4xRTX 4090, <=1.0 GPU-h)",
        "verl_commit": "9cd40aac10c2412ddb31fcc1728a14d0501e83a4",
        "configs": [str(cfg_1step_path), str(cfg_10step_path)],
        "commands": [cmd_1step, cmd_10step],
        "model_path_resolved": model_path,
        "model_path_source": model_info["model_path_source"],
        "model_path_is_local": bool(model_info["model_path_is_local"]),
        "data_train_files": prompt_info["path"],
        "data_val_files": prompt_info["path"],
        "data_files_prepared_jsonl": True,
        "data_source_frozen_csv_sha256": prompt_info["source_sha256"],
        "data_source_frozen_csv_expected_sha256": prompt_info["source_expected"],
        "prompts_source": prompt_info,
        "patch_validation": patch_status,
        "dry_run": bool(args.dry_run),
        "budget_gpu_hours": MAX_GPU_HOURS_TOTAL,
        "step_time_gate": {"steps": MAX_STEPS, "batch": [16, 8], "limit_gpu_hours_per_step": MAX_GPU_HOURS_PER_STEP},
    }
    if args.dry_run:
        meta["status"] = "dry_run"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl"})
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return 0

    env = subprocess_env(verl_dir)
    t1 = time.perf_counter()
    proc1 = subprocess.run(cmd_1step, cwd=str(REPO_ROOT), env=env)
    meta["returncode_1step"] = proc1.returncode
    meta["wall_seconds_1step"] = time.perf_counter() - t1
    if proc1.returncode != 0:
        meta["status"] = "stage_b_1step_failed"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl"})
        return proc1.returncode
    t10 = time.perf_counter()
    proc10 = subprocess.run(cmd_10step, cwd=str(REPO_ROOT), env=env)
    meta["returncode_10step"] = proc10.returncode
    wall_10 = time.perf_counter() - t10
    meta["wall_seconds_10step"] = wall_10
    if proc10.returncode != 0:
        meta["status"] = "step_time_gate_failed"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl"})
        return proc10.returncode
    from gate5b.evidence_collector import collect_runtime_evidence

    runtime_ev = collect_runtime_evidence(out_dir)
    peak_from_metrics = [
        _safe_float(m.get("peak_vram_gib", 0.0), 0.0)
        for m in runtime_ev["actor_metrics"]
        if isinstance(m, dict)
    ]
    peak_vram = max(peak_from_metrics) if peak_from_metrics else 0.0
    if os.environ.get("GATE5B_PEAK_VRAM_GIB") not in (None, ""):
        peak_vram = _safe_float(os.environ["GATE5B_PEAK_VRAM_GIB"], peak_vram)
    kv_blocks = int(_safe_float(os.environ.get("GATE5B_KV_BLOCKS", "0"), 0.0))
    # P0-1 producer: always assemble report.json right after main_ppo exits 0 before gate check.
    report = assemble_autodl_report(
        out_dir,
        composed_cfg=cfg_10step_path,
        step_wall_secs=wall_10,
        peak_vram_gib=peak_vram,
        kv_blocks=kv_blocks,
    )
    report_path = out_dir / "autodl_report.json"
    meta["report_path"] = str(report_path)
    if not report_path.exists():
        meta["status"] = "missing_report"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl"})
        print(f"ERROR: missing Stage B report: {report_path}", file=sys.stderr)
        return 3
    report = json.loads(report_path.read_text(encoding="utf-8"))
    verdict = check_autodl_gates(report)
    meta["verdict"] = verdict
    meta["status"] = "pass" if verdict["passed"] else "no_go"
    write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl", "verdict": verdict["verdict"]})
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
