#!/usr/bin/env python3
"""Stage A true verl@9cd40aa v1 3-step movement gate (DEC-002/003/007).

Contract lock (Ruling 5):
- strictly 3 steps at lr=1.0e-5 (never raise lr first);
- fixed 8-16 prompts (default configs/c1_prompts.jsonl);
- 10x / 100x positive controls MUST pass (monotonically increasing
  changed_frac and fixed-prompt logp shift above zero-delta noise floor);
- real deployed weights: changed_frac >= 0.05 AND fixed-prompt logp shift
  > max(3 * same_dtype_noise_floor, 1e-4), comparing bf16(W0) / fp32(W0+Delta) /
  bf16(W0+Delta); cross-dtype fp32-vs-bf16 difference is diagnostic only;
- k3_kl_raw alone is NEVER accepted as proof;
- if fp32(W0+Delta) passes while bf16(W0+Delta) < 0.05 emit verdict
  BF16_MERGE_SUPPRESSED_FOLLOW_DEC003.
Reuses existing read-only scripts/merge_movement_probe.py and
scripts/bf16_merge_ulp_probe.py without changing their CLI.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b.p0_contracts import validate_adapter_weight_files, validate_lora_alpha_metadata  # noqa: E402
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
    sha256_file,
    write_sha256_manifest,
)

LOCKED_LR = 1.0e-5
LOCKED_STEPS = 3
CHANGED_FRAC_MIN = 0.05
LOGPROBSHIFT_FLOOR = 1.0e-4
NOISE_MULTIPLIER = 3.0


def _mean(values: Any) -> float:
    if isinstance(values, (int, float)):
        return float(values)
    vals = [float(v) for v in (values or []) if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def _extract_probe_metrics(report: dict[str, Any]) -> dict[str, float]:
    weight = report.get("weight", {}) or {}
    bf16 = weight.get("bf16", {}) or {}
    fp32 = weight.get("fp32", {}) or {}
    logp = report.get("logp", {}) or {}
    shift_bf16 = _mean(logp.get("kl_bf16_merged_vs_base", 0.0))
    shift_fp32 = _mean(logp.get("kl_fp32_merged_vs_base", 0.0))
    cross_dtype_diag = _mean(logp.get("mean_abs_logp_fp32_vs_bf16", 0.0))
    return {
        "bf16_changed_frac": float(bf16.get("changed_frac", 0.0)),
        "fp32_changed_frac": float(fp32.get("changed_frac", 0.0)),
        "bf16_diff_max": float(bf16.get("diff_max", 0.0)),
        "bf16_diff_p99": float(bf16.get("diff_p99", 0.0)),
        "bf16_diff_mean": float(bf16.get("diff_mean", 0.0)),
        "fp32_diff_max": float(fp32.get("diff_max", 0.0)),
        "fp32_diff_p99": float(fp32.get("diff_p99", 0.0)),
        "fp32_diff_mean": float(fp32.get("diff_mean", 0.0)),
        "bf16_logp_shift": shift_bf16,
        "fp32_logp_shift": shift_fp32,
        # Cross-dtype difference is diagnostic only; never a repeatability noise floor.
        "cross_dtype_fp32_vs_bf16_diag": cross_dtype_diag,
        "noise_logp_shift": cross_dtype_diag,
    }


def evaluate_movement_gate(
    real_report: dict[str, Any],
    zero_report: dict[str, Any] | None,
    report_10x: dict[str, Any],
    report_100x: dict[str, Any],
    *,
    changed_frac_min: float = CHANGED_FRAC_MIN,
    logp_shift_floor: float = LOGPROBSHIFT_FLOOR,
    noise_multiplier: float = NOISE_MULTIPLIER,
    lr: float = LOCKED_LR,
    steps: int = LOCKED_STEPS,
) -> dict[str, Any]:
    """Evaluate movement gate reports and return verdict (pure, no GPU)."""
    real = _extract_probe_metrics(real_report)
    ten = _extract_probe_metrics(report_10x)
    hundred = _extract_probe_metrics(report_100x)
    zero = _extract_probe_metrics(zero_report or {})

    # Same-dtype repeatability floors ONLY. mean_abs_logp_fp32_vs_bf16 is cross-dtype
    # (~1e-2) diagnostic noise and must never inflate the acceptance threshold.
    bf16_noise_floor = max(0.0, zero["bf16_logp_shift"])
    fp32_noise_floor = max(0.0, zero["fp32_logp_shift"])
    bf16_logp_threshold = max(noise_multiplier * bf16_noise_floor, logp_shift_floor)
    fp32_logp_threshold = max(noise_multiplier * fp32_noise_floor, logp_shift_floor)
    noise_floor = bf16_noise_floor
    logp_threshold = bf16_logp_threshold

    monotonic_changed = (
        ten["bf16_changed_frac"] > real["bf16_changed_frac"]
        and hundred["bf16_changed_frac"] > ten["bf16_changed_frac"]
        and ten["fp32_changed_frac"] > real["fp32_changed_frac"]
        and hundred["fp32_changed_frac"] > ten["fp32_changed_frac"]
    )
    monotonic_shift = (
        ten["bf16_logp_shift"] > real["bf16_logp_shift"]
        and hundred["bf16_logp_shift"] > ten["bf16_logp_shift"]
        and ten["fp32_logp_shift"] > real["fp32_logp_shift"]
        and hundred["fp32_logp_shift"] > ten["fp32_logp_shift"]
    )
    controls_above_floor = (
        ten["bf16_logp_shift"] > bf16_logp_threshold
        and hundred["bf16_logp_shift"] > bf16_logp_threshold
    )
    positive_controls_pass = bool(monotonic_changed and monotonic_shift and controls_above_floor)

    bf16_ok = real["bf16_changed_frac"] >= changed_frac_min and real["bf16_logp_shift"] > bf16_logp_threshold
    fp32_ok = real["fp32_changed_frac"] >= changed_frac_min and real["fp32_logp_shift"] > fp32_logp_threshold

    if lr != LOCKED_LR or steps != LOCKED_STEPS:
        verdict = "CONTRACT_VIOLATION_LR_OR_STEPS"
    elif not positive_controls_pass:
        verdict = "POSITIVE_CONTROL_FAILED"
    elif bf16_ok:
        verdict = "PASS"
    elif fp32_ok and real["bf16_changed_frac"] < changed_frac_min:
        verdict = "BF16_MERGE_SUPPRESSED_FOLLOW_DEC003"
    else:
        verdict = "MOVEMENT_INSUFFICIENT_FOLLOW_DEC003"

    return {
        "verdict": verdict,
        "passed": verdict == "PASS",
        "prompt_kind": "synthetic_weight_movement_probe_not_awm_eval",
        "lr": lr,
        "steps": steps,
        "thresholds": {
            "changed_frac_min": changed_frac_min,
            # Backward-compatible aliases (bf16 same-dtype values)
            "noise_floor": noise_floor,
            "logp_shift_threshold": logp_threshold,
            # Explicit per-dtype same-dtype repeatability floors
            "bf16_noise_floor": bf16_noise_floor,
            "fp32_noise_floor": fp32_noise_floor,
            "bf16_logp_threshold": bf16_logp_threshold,
            "fp32_logp_threshold": fp32_logp_threshold,
            # Diagnostic only (never folded into thresholds)
            "cross_dtype_fp32_vs_bf16_diag": zero["cross_dtype_fp32_vs_bf16_diag"],
            "noise_multiplier": noise_multiplier,
        },
        "real": real,
        "zero": zero,
        "control_10x": ten,
        "control_100x": hundred,
        "positive_controls": {
            "monotonic_changed_frac": monotonic_changed,
            "monotonic_logp_shift": monotonic_shift,
            "above_noise_floor": controls_above_floor,
            "passed": positive_controls_pass,
        },
        "bf16_ok": bf16_ok,
        "fp32_ok": fp32_ok,
        "dec003_directive": (
            "fix precision/deployment merge path first (fp32 merge export / native LoRA merge=false); "
            "NEVER raise lr first"
        ),
        "k3_kl_raw_used_as_proof": False,
    }


def build_3step_overrides(out_dir: Path) -> dict[str, Any]:
    return {
        "trainer.total_training_steps": LOCKED_STEPS,
        "actor_rollout_ref.actor.optim.total_training_steps": LOCKED_STEPS,
        "actor_rollout_ref.actor.optim.lr": LOCKED_LR,
        "data.train_batch_size": 8,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 8,
        "actor_rollout_ref.rollout.n": 8,
        "trainer.save_freq": 1,
        "trainer.experiment_name": "gate5b_movement_3step",
        "trainer.default_local_dir": str(out_dir / "checkpoints"),
        "gate5b.inject_fault_5xx": False,
    }


def build_probe_cmd(
    *,
    base_model: str,
    adapter_dir: str,
    prompts_path: str,
    out_path: Path,
    delta_scale: float = 1.0,
    weight_only: bool = False,
) -> list[str]:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "merge_movement_probe.py"),
        "--base-model",
        base_model,
        "--adapter-dir",
        adapter_dir,
        "--prompts",
        prompts_path,
        "--out",
        str(out_path),
        "--delta-scale",
        str(delta_scale),
        "--w0-label",
        "frozen_base_W0",
    ]
    if weight_only:
        cmd.append("--weight-only")
    return cmd


def _record_adapter_export_metadata(adapter_dir: Path) -> dict[str, Any]:
    """Write adapter export provenance metadata + MANIFEST.sha256 in adapter dir."""
    cfg_path = adapter_dir / "adapter_config.json"
    validated = validate_lora_alpha_metadata(cfg_path)
    weights = validate_adapter_weight_files(adapter_dir, require=True)
    weight_hashes = {Path(p).name: sha256_file(p) for p in weights["weight_files"]}
    prov = collect_git_provenance()
    export_meta: dict[str, Any] = {
        "schema": "gate5b_adapter_export_meta_v2",
        "adapter_dir": str(adapter_dir),
        "adapter_config_path": str(cfg_path),
        "adapter_config_sha256": sha256_file(cfg_path),
        "adapter_weight_files": [str(p) for p in weights["weight_files"]],
        "adapter_weight_sha256": weight_hashes,
        "r": int(validated["r"]),
        "lora_alpha": int(validated["lora_alpha"]),
        "git_head": prov["git_head"],
        "git_head_short": prov["git_head_short"],
        "git_dirty": prov["git_dirty"],
        "git_error": prov["git_error"],
    }
    meta_path = adapter_dir / "adapter_export_meta.json"
    meta_path.write_text(
        json.dumps(export_meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_sha256_manifest(adapter_dir)
    return export_meta


def ensure_peft_adapter_exported(
    ckpt_root: str | Path,
    out_adapter_dir: str | Path,
    *,
    verl_dir: str | Path,
) -> Path:
    """Ensure a real PEFT adapter dir with ``lora_alpha == 32`` exists.

    1. If ``**/adapter_config.json`` already exists under ``ckpt_root`` (or
       under ``out_adapter_dir``), validate each via
       ``validate_lora_alpha_metadata()`` (fail-closed) and return its parent.
    2. Otherwise locate the FSDP actor checkpoint dir (``fsdp_config.json`` +
       ``model_world_size_*_rank_*.pt``) and invoke verl@9cd40aa's official
       merger ``python -m verl.model_merger merge --backend fsdp --local_dir
       <actor_dir> --target_dir <out_adapter_dir>`` (base_model_merger.py
       exports ``<target_dir>/lora_adapter/adapter_config.json`` from
       ``lora_train_meta.json``), then validate ``lora_alpha == 32`` and return
       the adapter directory.
    """
    import os

    ckpt_root_p = Path(ckpt_root)
    out_dir_p = Path(out_adapter_dir)
    existing: list[Path] = []
    if ckpt_root_p.exists():
        existing.extend(sorted(ckpt_root_p.glob("**/adapter_config.json")))
    if not existing and out_dir_p.exists():
        existing.extend(sorted(out_dir_p.glob("**/adapter_config.json")))
    if existing:
        for cfg_path in existing:
            validate_lora_alpha_metadata(cfg_path)
            validate_adapter_weight_files(cfg_path.parent, require=True)
        adapter_dir = existing[-1].parent
        _record_adapter_export_metadata(adapter_dir)
        return adapter_dir

    if not ckpt_root_p.exists():
        raise FileNotFoundError(f"checkpoint root does not exist: {ckpt_root_p}")
    fsdp_dirs = sorted({p.parent for p in ckpt_root_p.glob("**/fsdp_config.json")})
    candidates = [
        d
        for d in fsdp_dirs
        if any(d.glob("model_world_size_*_rank_*.pt")) or any(d.glob("model_world_size_*_rank_*.bin"))
    ]
    if not candidates:
        raise FileNotFoundError(
            f"no FSDP checkpoint (fsdp_config.json + model_world_size_*_rank_*.pt) under {ckpt_root_p}; "
            "cannot export PEFT adapter"
        )
    local_dir = max(candidates, key=lambda p: (p.stat().st_mtime, str(p)))
    out_dir_p.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "verl.model_merger",
        "merge",
        "--backend",
        "fsdp",
        "--local_dir",
        str(local_dir),
        "--target_dir",
        str(out_dir_p),
        "--trust-remote-code",
    ]
    env = os.environ.copy()
    py_paths = [str(Path(verl_dir).resolve())]
    if str(REPO_ROOT / "src") not in py_paths:
        py_paths.append(str((REPO_ROOT / "src").resolve()))
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(py_paths))
    proc = subprocess.run(
        cmd,
        cwd=str(Path(verl_dir).resolve()),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        tail = ((proc.stdout or "") + "\n" + (proc.stderr or ""))[-1200:]
        raise RuntimeError(
            f"verl official model merger failed (rc={proc.returncode}) for local_dir={local_dir}: {tail}"
        )
    exported = sorted(out_dir_p.glob("**/adapter_config.json"))
    if not exported:
        raise RuntimeError(
            f"verl model merger exited 0 but exported no adapter_config.json under {out_dir_p}"
        )
    for cfg_path in exported:
        validate_lora_alpha_metadata(cfg_path)
        validate_adapter_weight_files(cfg_path.parent, require=True)
    adapter_dir = exported[-1].parent
    _record_adapter_export_metadata(adapter_dir)
    return adapter_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "gate5b_colab.yaml"))
    ap.add_argument("--verl-dir", default=None)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs" / "gate5b_colab" / "movement_3step"))
    ap.add_argument("--prompts", default=str(REPO_ROOT / "configs" / "c1_prompts.jsonl"))
    ap.add_argument("--base-model", default=None, help="Override base model path (else resolve_model_path)")
    ap.add_argument("--model-path", default=None, help="Alias for --base-model")
    ap.add_argument("--lr", type=float, default=LOCKED_LR)
    ap.add_argument("--steps", type=int, default=LOCKED_STEPS)
    ap.add_argument(
        "--arm-preset",
        default=None,
        help="Select gate5b.arm_presets entry (arm2b|arm1|arm2a)",
    )
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.lr != LOCKED_LR:
        print(f"ERROR: lr={args.lr} violates DEC-003 contract lr={LOCKED_LR}; never raise lr first", file=sys.stderr)
        return 2
    if args.steps != LOCKED_STEPS:
        print(f"ERROR: movement gate is strictly 3 steps (DEC-007), got {args.steps}", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    verl_dir = find_verl_dir(args.verl_dir)
    try:
        patch_status = run_patch_validation(verl_dir)
    except RunnerError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if verl_dir is None:
        print("ERROR: --verl-dir (or GATE5B_VERL_DIR) is required", file=sys.stderr)
        return 2
    overrides = build_3step_overrides(out_dir)
    prompt_info = prepare_gate5b_prompt_jsonl(out_dir, limit=8)
    overrides["data.train_files"] = prompt_info["path"]
    overrides["data.val_files"] = prompt_info["path"]
    model_info = resolve_model_path_info(args.model_path or args.base_model)
    model_path = model_info["model_path"]
    overrides["actor_rollout_ref.model.path"] = model_path
    config_path = compose_verl_config(
        verl_dir,
        args.config,
        out_dir,
        overrides,
        model_path=model_path,
        arm_preset=args.arm_preset,
    )
    cmd = build_main_ppo_cmd(config_path)
    meta: dict[str, Any] = {
        "script": "scripts/verl_movement_gate_3step.py",
        "stage": "Gate 5b-Colab 3-step movement gate",
        "verl_commit": "9cd40aac10c2412ddb31fcc1728a14d0501e83a4",
        "config": str(config_path),
        "model_path_resolved": model_path,
        "model_path_source": model_info["model_path_source"],
        "model_path_is_local": bool(model_info["model_path_is_local"]),
        "data_train_files": prompt_info["path"],
        "data_val_files": prompt_info["path"],
        "data_files_prepared_jsonl": True,
        "data_source_frozen_csv_sha256": prompt_info["source_sha256"],
        "data_source_frozen_csv_expected_sha256": prompt_info["source_expected"],
        "prompt_kind": "synthetic_weight_movement_probe_not_awm_eval",
        "prompts_source": prompt_info,
        "overrides": overrides,
        "prompts": args.prompts,
        "command": cmd,
        "patch_validation": patch_status,
        "dry_run": bool(args.dry_run),
        "reused_probes": ["scripts/merge_movement_probe.py", "scripts/bf16_merge_ulp_probe.py"],
    }
    if args.dry_run:
        meta["status"] = "dry_run"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_movement_3step"})
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return 0

    from gate5b.evidence_collector import reset_runtime_evidence

    reset_runtime_evidence(out_dir)
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=subprocess_env(verl_dir, composed_config=config_path),
    )
    meta["returncode"] = proc.returncode
    if proc.returncode != 0:
        meta["status"] = "verl_failed"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_movement_3step"})
        return proc.returncode

    try:
        adapter_dir = ensure_peft_adapter_exported(
            out_dir / "checkpoints", out_dir / "latest_adapter", verl_dir=verl_dir
        )
    except Exception as exc:  # noqa: BLE001
        meta["status"] = "missing_adapter"
        meta["adapter_error"] = str(exc)
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_movement_3step"})
        print(f"ERROR: no PEFT adapter exported after 3-step run: {exc}", file=sys.stderr)
        return 3
    adapter_config_path = adapter_dir / "adapter_config.json"
    meta["adapter_dir"] = str(adapter_dir)
    meta["adapter_config_path"] = str(adapter_config_path)
    meta["adapter_config_sha256"] = sha256_file(adapter_config_path)
    adapter_weights = validate_adapter_weight_files(adapter_dir, require=True)
    meta["adapter_weight_files"] = [str(p) for p in adapter_weights["weight_files"]]
    meta["adapter_weight_sha256"] = {
        Path(p).name: sha256_file(p) for p in adapter_weights["weight_files"]
    }
    meta["adapter_export_meta_path"] = str(adapter_dir / "adapter_export_meta.json")
    probe_jobs = {
        "real": (adapter_dir, 1.0),
        "zero": (adapter_dir, 0.0),
        "10x": (adapter_dir, 10.0),
        "100x": (adapter_dir, 100.0),
    }
    reports: dict[str, dict[str, Any]] = {}
    env = subprocess_env(verl_dir)
    for name, (adir, scale) in probe_jobs.items():
        probe_out = out_dir / f"probe_{name}.json"
        probe_cmd = build_probe_cmd(
            base_model=model_path,
            adapter_dir=str(adir),
            prompts_path=args.prompts,
            out_path=probe_out,
            delta_scale=scale,
        )
        rp = subprocess.run(probe_cmd, cwd=str(REPO_ROOT), env=env)
        if rp.returncode != 0 or not probe_out.exists():
            meta["status"] = f"probe_{name}_failed"
            write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_movement_3step"})
            return 4
        reports[name] = json.loads(probe_out.read_text(encoding="utf-8"))
    verdict = evaluate_movement_gate(
        reports["real"], reports["zero"], reports["10x"], reports["100x"], lr=args.lr, steps=args.steps
    )
    git_prov = collect_git_provenance()
    verdict_out = {
        **verdict,
        "git_head": git_prov["git_head"],
        "git_head_short": git_prov["git_head_short"],
        "git_dirty": git_prov["git_dirty"],
        "git_error": git_prov["git_error"],
    }
    (out_dir / "movement_verdict.json").write_text(
        json.dumps(verdict_out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_sha256_manifest(out_dir)
    meta["verdict"] = verdict_out
    meta["status"] = "pass" if verdict["passed"] else verdict["verdict"].lower()
    write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_movement_3step", "verdict": verdict["verdict"]})
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    if verdict["verdict"] == "PASS":
        return 0
    if verdict["verdict"] == "BF16_MERGE_SUPPRESSED_FOLLOW_DEC003":
        return 5
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
