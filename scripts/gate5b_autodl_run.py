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
import math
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
    extract_filter_group_metrics_from_log,
    extract_lr_values_from_log,
    find_verl_dir,
    prepare_gate5b_prompt_jsonl,
    resolve_model_path_info,
    run_logged_command,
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
DEFAULT_TIMEOUT_SECONDS = 3600.0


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

    def _finite_num(value: Any) -> float | None:
        if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        out = float(value)
        return out if math.isfinite(out) else None

    if int(stage_b.get("fsdp_size", 0) or 0) != 4:
        failures.append("stage_b_1step.fsdp_size != 4")
    if int(stage_b.get("n_gpus_per_node", 0) or 0) != 4:
        failures.append("stage_b_1step.n_gpus_per_node != 4")
    if not bool(stage_b.get("nccl_ok", False)):
        failures.append("stage_b_1step.nccl_ok is false/missing")
    if not bool(stage_b.get("weight_sync_ok", False)):
        failures.append("stage_b_1step.weight_sync_ok is false/missing")
    if not bool(stage_b.get("ok", False)):
        failures.append("stage_b_1step.ok is false/missing")
    kv_blocks = int(stage_b.get("kv_blocks", 0) or 0)
    if kv_blocks <= 0:
        failures.append("stage_b_1step.kv_blocks missing/non-positive")
    stage_b_peak = _finite_num(stage_b.get("peak_vram_gib"))
    if stage_b_peak is None or stage_b_peak <= 0:
        failures.append("stage_b_1step.peak_vram_gib missing/non-positive")
    elif stage_b_peak > max_vram_gib:
        failures.append(f"stage_b_1step.peak_vram_gib={stage_b_peak:.2f} > {max_vram_gib}")

    steps = int(gate10.get("steps", 0) or 0)
    n_gpus = int(gate10.get("n_gpus", 0) or 0)
    wall_seconds = float(gate10.get("wall_seconds", 0.0) or 0.0)
    batch = gate10.get("batch", [16, 8])
    peak_vram = _finite_num(gate10.get("peak_vram_gib"))
    if steps != MAX_STEPS:
        failures.append(f"step_time_gate.steps={steps} != {MAX_STEPS}")
    if steps > MAX_STEPS:
        failures.append("step_time_gate launches more than the 10-step gate (80-step is forbidden)")
    if n_gpus != 4:
        failures.append(f"step_time_gate.n_gpus={n_gpus} != 4")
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
    if peak_vram is None or peak_vram <= 0:
        failures.append("step_time_gate.peak_vram_gib missing/non-positive")
    elif peak_vram > max_vram_gib:
        failures.append(f"peak_vram_gib={peak_vram:.2f} > {max_vram_gib}")
    staleness = _finite_num(gate10.get("staleness_age"))
    kl0 = _finite_num(gate10.get("kl_0"))
    if staleness is None:
        failures.append("step_time_gate.staleness_age missing/non-numeric")
    elif not (8.0 <= staleness <= 14.0):
        failures.append(f"step_time_gate.staleness_age={staleness:.3f} outside locked [8,14]")
    if kl0 is None:
        failures.append("step_time_gate.kl_0 missing/non-numeric")
    elif kl0 <= 0.0:
        failures.append(f"step_time_gate.kl_0={kl0!r} must be > 0")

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
    stage_b_metrics: dict[str, Any] | None = None,
    step_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble ``out_dir/autodl_report.json`` from measured Stage B evidence.

    Never hardcodes NCCL/weight-sync success and never coerces missing
    staleness/kl_0/kv_blocks to 0.0.  Missing telemetry stays missing (and the
    gate fails closed); ``stage_b_metrics``/``step_metrics`` let the runner use
    separate 1-step and 10-step evidence directories instead of mixing streams.
    """
    from gate5b.evidence_collector import collect_runtime_evidence

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg = _as_mapping(composed_cfg)
    runtime = collect_runtime_evidence(out_path)
    actor_metrics = runtime["actor_metrics"]
    stage_metrics = dict(stage_b_metrics or (actor_metrics[0] if actor_metrics else {}) or {})
    final_metrics = dict(step_metrics or (actor_metrics[-1] if actor_metrics else {}) or {})

    fsdp_size = int(_safe_float(_nested_get(cfg, "actor_rollout_ref.actor.fsdp_config.fsdp_size", 0), 0))
    n_gpus_per_node = int(_safe_float(_nested_get(cfg, "trainer.n_gpus_per_node", 0), 0))
    nnodes = int(_safe_float(_nested_get(cfg, "trainer.nnodes", 1), 1))
    train_batch_size = int(_safe_float(_nested_get(cfg, "data.train_batch_size", 0), 0))
    rollout_n = int(_safe_float(_nested_get(cfg, "actor_rollout_ref.rollout.n", 0), 0))
    steps = int(_safe_float(_nested_get(cfg, "trainer.total_training_steps", 0), 0))

    def _metric_float(source: dict[str, Any], *keys: str) -> float | None:
        for key in keys:
            if key in source and source[key] is not None:
                value = _safe_float(source[key], float("nan"))
                if math.isfinite(value):
                    return value
        return None

    env_staleness = os.environ.get("GATE5B_STALENESS_AGE")
    env_kl0 = os.environ.get("GATE5B_KL_0")
    staleness_age = (
        _safe_float(env_staleness, float("nan"))
        if env_staleness not in (None, "")
        else _metric_float(final_metrics, "staleness_age")
    )
    kl_0 = (
        _safe_float(env_kl0, float("nan"))
        if env_kl0 not in (None, "")
        else _metric_float(stage_metrics, "kl_0", "d_kl_ps_q")
    )
    if staleness_age is not None and not math.isfinite(float(staleness_age)):
        staleness_age = None
    if kl_0 is not None and not math.isfinite(float(kl_0)):
        kl_0 = None

    peak_vram = _safe_float(peak_vram_gib, 0.0)
    if peak_vram <= 0:
        measured_peak = _metric_float(final_metrics, "peak_vram_gib") or _metric_float(stage_metrics, "peak_vram_gib")
        if measured_peak is not None:
            peak_vram = float(measured_peak)
    effective_kv_blocks = int(kv_blocks or 0)
    if effective_kv_blocks <= 0:
        measured_blocks = _metric_float(stage_metrics, "kv_blocks") or _metric_float(final_metrics, "kv_blocks")
        if measured_blocks is not None:
            effective_kv_blocks = int(measured_blocks)
    nccl_ok = bool(stage_metrics.get("nccl_ok", False))
    weight_sync_ok = bool(stage_metrics.get("weight_sync_ok", False))
    stage_b_ok = bool(
        fsdp_size == 4
        and n_gpus_per_node == 4
        and nccl_ok
        and weight_sync_ok
        and effective_kv_blocks > 0
        and peak_vram > 0
        and peak_vram <= MAX_VRAM_GIB
    )

    git_prov = collect_git_provenance()
    report: dict[str, Any] = {
        "schema": "gate5b_autodl_report_v2",
        "git_head": git_prov["git_head"],
        "git_head_short": git_prov["git_head_short"],
        "git_dirty": git_prov["git_dirty"],
        "git_error": git_prov["git_error"],
        "stage_b_1step": {
            "ok": bool(stage_b_ok),
            "fsdp_size": fsdp_size,
            "n_gpus_per_node": n_gpus_per_node,
            "nccl_ok": bool(nccl_ok),
            "weight_sync_ok": bool(weight_sync_ok),
            "kv_blocks": int(effective_kv_blocks),
            "peak_vram_gib": float(peak_vram),
            "telemetry_present": bool(stage_metrics),
        },
        "step_time_gate": {
            "steps": steps,
            "n_gpus": n_gpus_per_node * max(1, nnodes),
            "batch": [train_batch_size, rollout_n],
            "wall_seconds": _safe_float(step_wall_secs, 0.0),
            "peak_vram_gib": float(peak_vram),
            "staleness_age": (float(staleness_age) if staleness_age is not None else None),
            "kl_0": (float(kl_0) if kl_0 is not None else None),
            "telemetry_present": bool(final_metrics),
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
    overrides: dict[str, Any] = {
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
    if steps == 1:
        overrides["actor_rollout_ref.actor.optim.lr_warmup_steps"] = 0
        overrides["actor_rollout_ref.actor.optim.lr_scheduler_type"] = "constant"
    return overrides


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "gate5b_autodl.yaml"))
    ap.add_argument("--verl-dir", default=None)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs" / "gate5b_autodl"))
    ap.add_argument("--model-path", default=None, help="Override base model path")
    ap.add_argument(
        "--pool-jsonl",
        default=None,
        help="Optional pool_prod_2000.jsonl / candidates.jsonl source (preserves boundary metadata + heavy bucket)",
    )
    ap.add_argument("--max-num-tools", type=int, default=None)
    ap.add_argument("--no-boundary", action="store_true")
    ap.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    ap.add_argument(
        "--arm-preset",
        default=None,
        help="Select gate5b.arm_presets entry (arm2b|arm1|arm2a)",
    )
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
    csv_max_tools = args.max_num_tools if args.max_num_tools is not None else (None if args.pool_jsonl else 42)
    prompt_info = prepare_gate5b_prompt_jsonl(
        out_dir,
        limit=16,
        source_jsonl=args.pool_jsonl,
        max_num_tools=csv_max_tools,
        include_boundary=not args.no_boundary,
    )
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
    stage_b_dir = out_dir / "1step"
    step_dir = out_dir / "10step"
    cfg_1step_path = compose_verl_config(
        verl_dir,
        args.config,
        stage_b_dir,
        ov_1,
        config_name="composed_1step",
        model_path=model_path,
        arm_preset=args.arm_preset,
    )
    cfg_10step_path = compose_verl_config(
        verl_dir,
        args.config,
        step_dir,
        ov_10,
        config_name="composed_10step",
        model_path=model_path,
        arm_preset=args.arm_preset,
    )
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
        "data_source_kind": prompt_info.get("source_kind", "frozen_csv"),
        "data_source_path": prompt_info.get("source_jsonl") or prompt_info.get("source_csv"),
        "data_source_sha256": prompt_info.get("source_sha256"),
        "data_source_jsonl_sha256": prompt_info.get("source_jsonl_sha256"),
        "data_source_frozen_csv_sha256": prompt_info.get("source_csv_sha256"),
        "data_source_frozen_csv_expected_sha256": prompt_info.get("source_expected"),
        "data_boundary_subclass_counts": prompt_info.get("boundary_subclass_counts"),
        "prompts_source": prompt_info,
        "timeout_seconds_per_stage": float(args.timeout_seconds),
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

    from gate5b.evidence_collector import collect_runtime_evidence, reset_runtime_evidence

    reset_runtime_evidence(stage_b_dir)
    env1 = subprocess_env(verl_dir, composed_config=cfg_1step_path)
    run1 = run_logged_command(
        cmd_1step,
        cwd=REPO_ROOT,
        env=env1,
        log_path=stage_b_dir / "verl_run.log",
        timeout_seconds=args.timeout_seconds,
    )
    meta["returncode_1step"] = run1["returncode"]
    meta["wall_seconds_1step"] = run1["elapsed_seconds"]
    meta["timed_out_1step"] = bool(run1["timed_out"])
    meta["logs_1step"] = run1["log_path"]
    meta["actual_lr_values_1step"] = extract_lr_values_from_log(run1["log_text"])
    meta["filter_groups_1step"] = extract_filter_group_metrics_from_log(run1["log_text"])
    if run1["returncode"] != 0:
        meta["status"] = "stage_b_1step_timeout" if run1["timed_out"] else "stage_b_1step_failed"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl"})
        return 124 if run1["timed_out"] else run1["returncode"]
    reset_runtime_evidence(step_dir)
    env10 = subprocess_env(verl_dir, composed_config=cfg_10step_path)
    run10 = run_logged_command(
        cmd_10step,
        cwd=REPO_ROOT,
        env=env10,
        log_path=step_dir / "verl_run.log",
        timeout_seconds=args.timeout_seconds,
    )
    meta["returncode_10step"] = run10["returncode"]
    wall_10 = run10["elapsed_seconds"]
    meta["wall_seconds_10step"] = wall_10
    meta["timed_out_10step"] = bool(run10["timed_out"])
    meta["logs_10step"] = run10["log_path"]
    meta["actual_lr_values_10step"] = extract_lr_values_from_log(run10["log_text"])
    meta["filter_groups_10step"] = extract_filter_group_metrics_from_log(run10["log_text"])
    if run10["returncode"] != 0:
        meta["status"] = "step_time_gate_timeout" if run10["timed_out"] else "step_time_gate_failed"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl"})
        return 124 if run10["timed_out"] else run10["returncode"]
    stage_b_ev = collect_runtime_evidence(stage_b_dir)
    step_ev = collect_runtime_evidence(step_dir)
    stage_b_metrics = dict(stage_b_ev["actor_metrics"][0]) if stage_b_ev["actor_metrics"] else {}
    step_metrics = dict(step_ev["actor_metrics"][-1]) if step_ev["actor_metrics"] else {}
    peak_from_metrics = [
        _safe_float(m.get("peak_vram_gib", 0.0), 0.0)
        for m in (stage_b_ev["actor_metrics"] + step_ev["actor_metrics"])
        if isinstance(m, dict)
    ]
    peak_vram = max(peak_from_metrics) if peak_from_metrics else 0.0
    if os.environ.get("GATE5B_PEAK_VRAM_GIB") not in (None, ""):
        peak_vram = _safe_float(os.environ["GATE5B_PEAK_VRAM_GIB"], peak_vram)
    kv_blocks = int(_safe_float(os.environ.get("GATE5B_KV_BLOCKS", "0"), 0.0))
    # P0-1 producer: assemble report from separate 1-step/10-step evidence dirs.
    report = assemble_autodl_report(
        out_dir,
        composed_cfg=cfg_10step_path,
        step_wall_secs=wall_10,
        peak_vram_gib=peak_vram,
        kv_blocks=kv_blocks,
        stage_b_metrics=stage_b_metrics,
        step_metrics=step_metrics,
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
