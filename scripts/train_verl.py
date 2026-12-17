#!/usr/bin/env python3
"""Main verl@9cd40aa v1 training entry (layered recipe -> Ray/TQ trainer).

Composes ``verl ppo_trainer.yaml <- configs/base.yaml <- hardware/<hw>.yaml
<- arms/<arm>.yaml <- dotted overrides`` with OmegaConf, writes the resolved
config + ``runs/<run_id>/manifest.json`` and launches ``verl.trainer.main_ppo``.

No gates / stage verdicts / metric thresholds; pass ``--dry-run`` to only
compose config + manifest.

Examples:
  python scripts/train_verl.py --arm arm2b_rsc --steps 80 \
    --verl-dir ./verl \
    --train-files runs/pool_prod_2000.jsonl \
    --val-files runs/awm_unseen_250.jsonl \
    --out-dir runs/arm2b_rsc_80step
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b.runner import (  # noqa: E402
    RunnerError,
    build_main_ppo_cmd,
    compose_verl_config,
    find_verl_dir,
    run_logged_command,
    subprocess_env,
    write_run_manifest,
)
from gate5b.evidence_collector import reset_runtime_evidence  # noqa: E402


def _parse_override(text: str) -> tuple[str, Any]:
    if "=" not in text:
        raise RunnerError(f"invalid --override {text!r}; expected dotted.key=value")
    key, raw = text.split("=", 1)
    key = key.strip()
    if not key:
        raise RunnerError(f"invalid --override {text!r}; empty key")
    try:
        value = yaml.safe_load(raw)
    except Exception:  # noqa: BLE001
        value = raw
    return key, value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hardware", default="autodl_4x4090", help="configs/hardware/<name>.yaml")
    ap.add_argument("--arm", default="arm2b_rsc", help="configs/arms/<name>.yaml")
    ap.add_argument("--verl-dir", default=None, help="verl source dir, normally ./verl (or VERL_DIR / GATE5B_VERL_DIR)")
    ap.add_argument("--out-dir", default=None, help="run directory (config, manifest, logs, checkpoints)")
    ap.add_argument("--model-path", default=None, help="override base model path")
    ap.add_argument("--train-files", default=None, help="training prompt JSONL/parquet")
    ap.add_argument("--val-files", default=None, help="validation prompt JSONL/parquet")
    ap.add_argument("--steps", type=int, default=None, help="override trainer/total steps")
    ap.add_argument("--max-gpus", type=int, default=None, help="optional topology GPU budget check")
    ap.add_argument("--override", action="append", default=[], help="extra dotted.key=value override (repeatable)")
    ap.add_argument("--timeout-seconds", type=float, default=None, help="optional wall-clock watchdog")
    ap.add_argument("--dry-run", action="store_true", help="compose config + manifest only, do not launch")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    verl_dir = find_verl_dir(args.verl_dir)
    if verl_dir is None:
        print("ERROR: --verl-dir (or VERL_DIR / GATE5B_VERL_DIR) is required", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir or (REPO_ROOT / "runs" / f"{args.arm}_{args.hardware}")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    overrides: dict[str, Any] = {}
    if args.train_files:
        overrides["data.train_files"] = str(Path(args.train_files).resolve())
    if args.val_files:
        overrides["data.val_files"] = str(Path(args.val_files).resolve())
    if args.steps is not None:
        overrides["trainer.total_training_steps"] = int(args.steps)
        overrides["actor_rollout_ref.actor.optim.total_training_steps"] = int(args.steps)
    for item in args.override:
        key, value = _parse_override(item)
        overrides[key] = value

    try:
        config_path = compose_verl_config(
            verl_dir,
            out_dir,
            overrides,
            hardware=args.hardware,
            arm=args.arm,
            model_path=args.model_path,
            max_gpus=args.max_gpus,
        )
    except RunnerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    resume_mode = "disable"
    evidence_reset: dict[str, Any] | None = None
    if not args.dry_run:
        try:
            composed_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            trainer_cfg = composed_cfg.get("trainer") if isinstance(composed_cfg, dict) else None
            resume_mode = str(
                (trainer_cfg.get("resume_mode", "disable") if isinstance(trainer_cfg, dict) else "disable")
                or "disable"
            ).strip().lower()
        except Exception:  # noqa: BLE001
            resume_mode = "disable"
        try:
            evidence_reset = reset_runtime_evidence(
                out_dir,
                archive_existing=resume_mode in ("auto", "resume_path"),
                archive_label=time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
            )
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: failed to prepare runtime evidence dir: {exc}", file=sys.stderr)
            return 2

    manifest_path = write_run_manifest(
        out_dir,
        config_path=config_path,
        extra={
            "stage": "train_verl",
            "hardware": args.hardware,
            "arm": args.arm,
            "status": "dry_run" if args.dry_run else "running",
            "resume_mode": resume_mode,
            "evidence_reset": evidence_reset,
        },
    )
    cmd = build_main_ppo_cmd(config_path)
    summary: dict[str, Any] = {
        "out_dir": str(out_dir),
        "config_path": str(config_path),
        "manifest_path": str(manifest_path),
        "command": cmd,
        "hardware": args.hardware,
        "arm": args.arm,
        "dry_run": bool(args.dry_run),
        "resume_mode": resume_mode,
        "runtime_evidence_reset": evidence_reset,
    }
    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    log_path = out_dir / "verl_run.log"
    t0 = time.time()
    run = run_logged_command(
        cmd,
        cwd=REPO_ROOT,
        env=subprocess_env(verl_dir, composed_config=config_path),
        log_path=log_path,
        timeout_seconds=args.timeout_seconds,
    )
    write_run_manifest(
        out_dir,
        config_path=config_path,
        extra={
            "stage": "train_verl",
            "hardware": args.hardware,
            "arm": args.arm,
            "status": "completed" if run["returncode"] == 0 else "failed",
            "returncode": run["returncode"],
            "timed_out": bool(run["timed_out"]),
            "wall_seconds": float(run["elapsed_seconds"]),
            "logs": {"verl_run": run["log_path"]},
            "resume_mode": resume_mode,
            "evidence_reset": evidence_reset,
        },
    )
    summary.update(
        {
            "returncode": run["returncode"],
            "timed_out": bool(run["timed_out"]),
            "wall_seconds": float(run["elapsed_seconds"]),
            "log_path": run["log_path"],
        }
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if run["timed_out"]:
        return 124
    return int(run["returncode"])


if __name__ == "__main__":
    raise SystemExit(main())
