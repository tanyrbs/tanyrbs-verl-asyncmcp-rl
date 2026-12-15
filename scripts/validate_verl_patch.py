#!/usr/bin/env python3
"""Validate patches/verl_9cd40aa_gate5b.patch against verl@9cd40aa.

Modes:
  --check-structure          static structure/hunk check (no verl checkout needed)
  --verl-dir <path>          verify pre-image SHA256 + git apply --check --whitespace=error
  VERL_DIR env var           same as --verl-dir when the flag is omitted
  --auto-checkout-dir <dir>  shallow-clone/fetch pinned verl outside the repo, then validate
No --verl-dir / VERL_DIR / --auto-checkout-dir and no --check-structure fails
closed (exit 2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
DEFAULT_PATCH = REPO_ROOT / "patches" / "verl_9cd40aa_gate5b.patch"
DEFAULT_LOCK = REPO_ROOT / "environment.lock"
PINNED_COMMIT = "9cd40aac10c2412ddb31fcc1728a14d0501e83a4"

# Pre-image SHA256 at verl@9cd40aa (LF-normalized git blobs; environment.lock + git show verify).
EXPECTED_PREIMAGE_SHA256 = {
    "verl/experimental/agent_loop/agent_loop.py": "8b41b26915012985da8396dfda18b0ea11eca5de041a833938f1c4fd3250145d",
    "verl/trainer/ppo/score_centering.py": "5dc264927a64e18fe6f17f7bc488bdedb692e89041ef834e9b42307dcccfb03b",
    # Added in the 5-file patch so structured ActorConfig preserves typed RSC
    # fields under policy_loss.rollout_correction. Hash computed from the
    # pinned commit blob (raw.githubusercontent.com at 9cd40aa...); this path
    # is not present in environment.lock's verl_file_hashes, so lock cross-check
    # skips it rather than pretending it was locked there.
    "verl/workers/config/rollout_correction.py": "91b2a51c597fe5ef12b19cf8ce029dbdda4c17e69e100d25113f26b17b30a5e5",
    "verl/trainer/ppo/v1/trainer_base.py": "e251485014ea9aee7de7692e512a5dbbc8d03c6ba33c6381ecf10c07e0585d32",
    "verl/trainer/ppo/v1/agent_loop_tq.py": "30e4c8c7abde334c5dddfb2177c7d48e0cd963e2d28612909210690c1ff462d2",
}


class ValidationError(RuntimeError):
    pass


def parse_patch_structure(patch_path: Path) -> dict:
    if not patch_path.exists():
        raise ValidationError(f"PATCH_APPLY_CHECK: FAILED - patch missing: {patch_path}")
    raw = patch_path.read_bytes()
    if b"\r\n" in raw:
        raise ValidationError("patch contains CRLF; expected LF unified diff")
    text = raw.decode("utf-8")
    targets: dict[str, dict] = {}
    current: str | None = None
    for line in text.splitlines():
        m = re.match(r"^diff --git a/(\S+) b/(\S+)$", line)
        if m:
            if m.group(1) != m.group(2):
                raise ValidationError(f"unexpected rename in patch: {line}")
            current = m.group(1)
            targets[current] = {"hunks": 0, "added": 0, "removed": 0}
            continue
        if current is None:
            continue
        if line.startswith("@@ "):
            targets[current]["hunks"] += 1
        elif line.startswith("+") and not line.startswith("+++"):
            targets[current]["added"] += 1
        elif line.startswith("-") and not line.startswith("---"):
            targets[current]["removed"] += 1
    if not targets:
        raise ValidationError("no diff --git sections found")
    missing = sorted(set(EXPECTED_PREIMAGE_SHA256) - set(targets))
    extra = sorted(set(targets) - set(EXPECTED_PREIMAGE_SHA256))
    if missing or extra:
        raise ValidationError(f"target set mismatch: missing={missing} extra={extra}")
    for path, info in targets.items():
        if info["hunks"] <= 0:
            raise ValidationError(f"target {path} has no hunks")
    return {"ok": True, "targets": targets, "patch_sha256": hashlib.sha256(raw).hexdigest()}


def _check_lock_consistency(lock_path: Path = DEFAULT_LOCK) -> dict:
    """Cross-check hardcoded pre-image hashes/commit against environment.lock when present."""
    if not lock_path.is_file():
        return {"checked": False, "reason": f"lockfile missing: {lock_path}"}
    try:
        from bootstrap_repro_env import load_repro_env_lock
    except Exception as exc:  # noqa: BLE001
        return {"checked": False, "reason": f"bootstrap_repro_env unavailable: {exc}"}
    lock = load_repro_env_lock(lock_path)
    if lock["git_commits"]["verl"] != PINNED_COMMIT:
        raise ValidationError(
            f"pinned commit mismatch vs environment.lock: {PINNED_COMMIT} != {lock['git_commits']['verl']}"
        )
    lock_hashes = lock.get("verl_preimage_sha256", {})
    for rel, expected in EXPECTED_PREIMAGE_SHA256.items():
        if rel in lock_hashes and lock_hashes[rel] and lock_hashes[rel] != expected:
            raise ValidationError(
                f"pre-image hash mismatch vs environment.lock for {rel}: {expected} != {lock_hashes[rel]}"
            )
    return {
        "checked": True,
        "lock_path": str(lock_path),
        "lock_sha256": lock["lock_sha256"],
        "verl_commit": lock["git_commits"]["verl"],
        "matched_paths": sorted(set(EXPECTED_PREIMAGE_SHA256) & set(lock_hashes)),
    }


def _ensure_checkout(dest: str, *, lock_path: str | None = None) -> Path:
    from bootstrap_repro_env import ContractViolationError, ensure_verl_readonly, load_repro_env_lock

    lock = load_repro_env_lock(lock_path) if lock_path else load_repro_env_lock()
    if lock["git_commits"]["verl"] != PINNED_COMMIT:
        raise ValidationError(
            f"pinned commit mismatch vs environment.lock: {PINNED_COMMIT} != {lock['git_commits']['verl']}"
        )
    try:
        report = ensure_verl_readonly(dest, lock=lock)
    except ContractViolationError as exc:
        raise ValidationError(str(exc)) from exc
    return Path(report["dest"])


def _git_show_sha256(verl_dir: Path, path: str) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(verl_dir), "show", f"HEAD:{path}"], stderr=subprocess.DEVNULL
        )
    except Exception:  # noqa: BLE001
        return None
    return hashlib.sha256(out).hexdigest()


def validate_against_verl(verl_dir: Path, patch_path: Path, *, run_apply: bool = True) -> dict:
    if not verl_dir.exists() or not verl_dir.is_dir():
        raise ValidationError(f"verl-dir does not exist: {verl_dir}")
    git_head = None
    try:
        git_head = subprocess.check_output(
            ["git", "-C", str(verl_dir), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:  # noqa: BLE001
        pass
    if git_head is not None and git_head != PINNED_COMMIT:
        raise ValidationError(f"verl commit mismatch: {git_head} != pinned {PINNED_COMMIT}")

    checks: dict[str, dict] = {}
    for rel, expected in EXPECTED_PREIMAGE_SHA256.items():
        target = verl_dir / rel
        if not target.exists():
            raise ValidationError(f"PATCH_APPLY_CHECK: PENDING_VERL_9CD40AA_TARGET_ENV - missing {target}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            hint = ""
            blob = _git_show_sha256(verl_dir, rel)
            if blob == expected:
                hint = " (git blob matches; working tree line endings differ - set core.autocrlf=false)"
            raise ValidationError(
                f"pre-image SHA256 mismatch for {rel}: actual={actual} expected={expected}{hint}"
            )
        checks[rel] = {"sha256": actual, "ok": True}

    if run_apply:
        patch_abs = patch_path.resolve()
        proc = subprocess.run(
            ["git", "-C", str(verl_dir), "apply", "--check", "--whitespace=error", str(patch_abs)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise ValidationError(
                f"git apply --check failed (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}"
            )
    return {
        "ok": True,
        "status": "PATCH_APPLY_CHECK: PASS_VERL_9CD40AA",
        "verl_dir": str(verl_dir),
        "git_head": git_head,
        "files": checks,
        "git_apply_check": bool(run_apply),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patch", default=str(DEFAULT_PATCH))
    ap.add_argument("--verl-dir", default=None)
    ap.add_argument("--check-structure", action="store_true")
    ap.add_argument(
        "--auto-checkout-dir",
        default=None,
        help="Shallow-clone/fetch pinned verl@9cd40aa at <dir> (must be outside repo root), then validate",
    )
    ap.add_argument("--lock-file", default=str(DEFAULT_LOCK))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    patch_path = Path(args.patch)
    try:
        structure = parse_patch_structure(patch_path)
        lock_check = _check_lock_consistency(Path(args.lock_file))
        env_verl_dir = os.environ.get("VERL_DIR") or None
        if args.verl_dir:
            result = validate_against_verl(Path(args.verl_dir), patch_path, run_apply=True)
            result["structure"] = structure
            result["lock_check"] = lock_check
        elif args.auto_checkout_dir:
            checkout_dir = _ensure_checkout(args.auto_checkout_dir, lock_path=args.lock_file)
            result = validate_against_verl(checkout_dir, patch_path, run_apply=True)
            result["verl_dir"] = str(checkout_dir)
            result["structure"] = structure
            result["lock_check"] = lock_check
        elif args.check_structure:
            result = {
                "ok": True,
                "status": "PATCH_STRUCTURE_CHECK: PASS",
                "structure": structure,
                "verl_apply_check": "PENDING_VERL_9CD40AA_TARGET_ENV",
                "lock_check": lock_check,
            }
        elif env_verl_dir:
            result = validate_against_verl(Path(env_verl_dir), patch_path, run_apply=True)
            result["structure"] = structure
            result["lock_check"] = lock_check
        else:
            print(
                "PATCH_APPLY_CHECK: PENDING_VERL_9CD40AA_TARGET_ENV - "
                "no --verl-dir / VERL_DIR / --auto-checkout-dir supplied; "
                "use --check-structure for static validation",
                file=sys.stderr,
            )
            return 2
    except ValidationError as exc:
        msg = str(exc)
        if "PENDING_VERL_9CD40AA_TARGET_ENV" not in msg:
            msg = f"PATCH_APPLY_CHECK: PENDING_VERL_9CD40AA_TARGET_ENV ({msg})"
        print(msg, file=sys.stderr)
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        return 1
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(result["status"])
        if "targets" in result.get("structure", {}):
            for path, info in result["structure"]["targets"].items():
                print(f"  {path}: hunks={info['hunks']} +{info['added']}/-{info['removed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

