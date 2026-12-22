#!/usr/bin/env python3
"""Prepare an isolated patched copy of ``verl/`` for Kaggle 2xT4 (sm_75, fp16, SDPA).

Never modifies the repository's own ``verl/`` directory or its 6 locked files in
``environment.lock``.  The destination directory MUST live outside the repo root.

Usage:
  python kaggle_t4/apply_t4_patch.py --dest /kaggle/working/verl_t4 --verify-repo-lock
  python kaggle_t4/apply_t4_patch.py --check-only
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_PATCH = HERE / "verl_t4_fp16_sdpa.patch"
DEFAULT_LOCK = REPO_ROOT / "environment.lock"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def verify_repo_verl_lock(repo_root: Path = REPO_ROOT, lock_path: Path = DEFAULT_LOCK) -> list[str]:
    """Check that the main repo's 6 locked verl/ files still match environment.lock."""
    if not lock_path.is_file():
        return [f"lockfile missing: {lock_path}"]
    data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    hashes = data.get("verl_file_hashes") or {}
    errors: list[str] = []
    for rel, meta in hashes.items():
        # environment.lock keys are package-relative (verl/worker/...); the
        # repository's in-repo checkout lives under <repo_root>/verl/.
        target = repo_root / "verl" / rel
        expected = meta.get("sha256") if isinstance(meta, dict) else None
        if not target.is_file():
            errors.append(f"missing locked file: {rel}")
            continue
        actual = _sha256_file(target)
        if expected and actual != expected:
            errors.append(f"hash mismatch: {rel} (got {actual[:12]}..., expected {expected[:12]}...)")
    return errors


def _git_apply(target_dir: Path, patch_path: Path, *, check_only: bool) -> subprocess.CompletedProcess[str]:
    cmd = ["git", "apply", "--ignore-whitespace"]
    if check_only:
        cmd.append("--check")
    cmd.extend(["--unsafe-paths", str(patch_path)])
    return subprocess.run(cmd, cwd=str(target_dir), text=True, capture_output=True)


def _ignore_copy(_dir: str, names: list[str]) -> set[str]:
    ignored = {"__pycache__", ".git", ".pytest_cache", ".mypy_cache"}
    return {n for n in names if n in ignored or n.endswith(".pyc")}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-verl", type=Path, default=REPO_ROOT / "verl", help="Source repo verl/ directory (read-only)")
    ap.add_argument("--dest", type=Path, default=None, help="External destination directory for patched verl copy")
    ap.add_argument("--patch", type=Path, default=DEFAULT_PATCH, help="Unified diff patch file")
    ap.add_argument("--overwrite", action="store_true", help="Remove existing --dest before copying")
    ap.add_argument("--check-only", action="store_true", help="Verify patch applies cleanly without writing files")
    ap.add_argument("--verify-repo-lock", action="store_true", help="Verify main repo's 6 locked verl/ files against environment.lock")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    src_verl = args.src_verl.resolve()
    patch_path = args.patch.resolve()

    if not src_verl.is_dir():
        print(f"ERROR: source verl dir not found: {src_verl}", file=sys.stderr)
        return 2
    if not patch_path.is_file():
        print(f"ERROR: patch file not found: {patch_path}", file=sys.stderr)
        return 2

    if args.check_only:
        proc = _git_apply(src_verl, patch_path, check_only=True)
        if proc.returncode != 0:
            print(f"ERROR: patch check failed:\n{proc.stderr}", file=sys.stderr)
            return proc.returncode
        print(f"OK: patch applies cleanly to {src_verl} (no files modified)")
        if args.verify_repo_lock:
            errs = verify_repo_verl_lock()
            if errs:
                print("ERROR: repo verl lock check failed:\n  - " + "\n  - ".join(errs), file=sys.stderr)
                return 1
            print("OK: main repo environment.lock 6/6 verified")
        return 0

    if args.dest is None:
        print("ERROR: --dest is required unless --check-only is passed", file=sys.stderr)
        return 2

    dest = args.dest.resolve()
    if _is_inside(dest, REPO_ROOT):
        print(
            f"ERROR: refusing --dest inside repository root ({dest}); "
            "keep the patched verl copy outside the repo (e.g. /kaggle/working/verl_t4)",
            file=sys.stderr,
        )
        return 2

    if dest.exists():
        if not args.overwrite:
            print(f"ERROR: destination already exists: {dest} (pass --overwrite to replace)", file=sys.stderr)
            return 2
        shutil.rmtree(dest)

    print(f"Copying {src_verl} -> {dest} ...")
    shutil.copytree(src_verl, dest, ignore=_ignore_copy)

    check = _git_apply(dest, patch_path, check_only=True)
    if check.returncode != 0:
        print(f"ERROR: patch check failed on copied dir {dest}:\n{check.stderr}", file=sys.stderr)
        return check.returncode

    apply_proc = _git_apply(dest, patch_path, check_only=False)
    if apply_proc.returncode != 0:
        print(f"ERROR: patch apply failed on {dest}:\n{apply_proc.stderr}", file=sys.stderr)
        return apply_proc.returncode

    print(f"OK: applied {patch_path.name} to external copy {dest}")
    if args.verify_repo_lock:
        errs = verify_repo_verl_lock()
        if errs:
            print("ERROR: repo verl lock check failed:\n  - " + "\n  - ".join(errs), file=sys.stderr)
            return 1
        print("OK: main repo environment.lock 6/6 untouched and verified")
    print(f'Next: prepend "{dest}" to PYTHONPATH and pass --verl-dir "{dest}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
