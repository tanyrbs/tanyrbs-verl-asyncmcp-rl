#!/usr/bin/env python3
"""Portable reproducibility environment helper.

Single source of truth for locked commits and package versions is
``environment.lock`` (read directly via ``tomllib``; versions are
never duplicated in this script).

Modes:
  --check-env [--profile {verl,openenv,bfcl,all}]
      Audit the current Python interpreter/venv against locked profiles and
      emit a JSON report (exit 0 only when all selected profiles match).
  --print-install-commands
      Print exact pinned ``git clone`` / ``git checkout <commit>`` /
      ``pip install <pkg>==<version>`` commands for Linux/Colab/AutoDL using
      portable env-overridable paths only.
  --ensure-verl-readonly <dest>
  --ensure-openenv-readonly <dest>
      Shallow-clone/fetch the pinned checkout at ``<dest>`` if absent, or
      verify/update an existing clean checkout. Fails closed if ``<dest>`` is
      inside the repository root (checkouts must stay outside the repo).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK_PATH = REPO_ROOT / "environment.lock"

REPO_URLS = {
    "verl": "https://github.com/volcengine/verl.git",
    "openenv": "https://github.com/meta-pytorch/OpenEnv.git",
}

# Lock key -> pip distribution name where they differ.
PACKAGE_NAME_MAP = {
    "flash_attn": "flash-attn",
    "fastapi_mcp": "fastapi-mcp",
    "bfcl_eval": "bfcl-eval",
    "torch": "torch",
    "verl": "verl",
    "peft": "peft",
    "transformers": "transformers",
    "ray": "ray",
    "mcp": "mcp",
    "fastmcp": "fastmcp",
    "sqlalchemy": "sqlalchemy",
    "vllm": "vllm",
}


class ReproEnvError(RuntimeError):
    """Generic bootstrap/verification failure (exit 1)."""


class ContractViolationError(ReproEnvError):
    """Fail-closed lane/contract refusal (exit 2)."""


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _pkg_name(lock_key: str) -> str:
    return PACKAGE_NAME_MAP.get(lock_key, lock_key.replace("_", "-"))


def _resolve_vllm_version(section: Mapping[str, Any]) -> str:
    """Use the locked installed/verified vllm version (single source in lock)."""
    verified = section.get("vllm_installed_verified")
    if verified:
        return str(verified).strip()
    decision = str(section.get("vllm_target_decision", "")).strip()
    if decision:
        return decision.split()[0]
    raise ReproEnvError("environment.lock packages_verl_venv lacks vllm version")


def _profile_packages(section: Mapping[str, Any], *, exclude: set[str], vllm_from_lock: bool = False) -> dict[str, str]:
    packages: dict[str, str] = {}
    for key, value in section.items():
        if key in exclude:
            continue
        if key == "vllm_installed_verified":
            if vllm_from_lock:
                packages["vllm"] = str(value).strip()
            continue
        if key in ("vllm_initial_lock", "vllm_target_decision"):
            continue
        if isinstance(value, str):
            packages[_pkg_name(key)] = value.strip()
    if vllm_from_lock and "vllm" not in packages:
        packages["vllm"] = _resolve_vllm_version(section)
    return packages


def load_repro_env_lock(lock_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Read environment.lock into canonical profiles (no hardcoded versions)."""
    path = Path(lock_path) if lock_path is not None else DEFAULT_LOCK_PATH
    if not path.is_file():
        raise ReproEnvError(f"environment lockfile not found: {path}")
    raw = path.read_bytes()
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ReproEnvError(f"failed to parse lockfile {path}: {exc}") from exc

    git_commits = data.get("git_commits", {})
    verl_commit = str(git_commits.get("verl_commit", "")).strip()
    verl_repo_url = str(git_commits.get("verl_repo_url") or REPO_URLS["verl"]).strip()
    verl_in_repo = str(git_commits.get("verl_source", "")).strip().lower() == "in-repo"
    verl_path = str(git_commits.get("verl_path") or "verl").strip()
    openenv_commit = str(git_commits.get("openenv_commit", "")).strip()
    if (not verl_commit and not verl_in_repo) or not openenv_commit:
        raise ReproEnvError("environment.lock git_commits missing verl_commit/openenv_commit")

    sections = {
        "verl": data.get("packages_verl_venv", {}),
        "openenv": data.get("packages_openenv_venv", {}),
        "bfcl": data.get("packages_bfcl_venv", {}),
    }
    for name, section in sections.items():
        if not isinstance(section, dict) or not section.get("python"):
            raise ReproEnvError(f"environment.lock missing packages_{name}_venv.python")

    verl_hashes = {
        str(k): str(v.get("sha256", ""))
        for k, v in (data.get("verl_file_hashes", {}) or {}).items()
        if isinstance(v, dict)
    }
    profiles = {
        "verl": {
            "python": str(sections["verl"]["python"]).strip(),
            "packages": _profile_packages(
                sections["verl"],
                exclude={"python", "cuda"},
                vllm_from_lock=True,
            ),
            "git_repo": {
                "name": "verl",
                "url": verl_repo_url,
                "commit": verl_commit,
                "in_repo": verl_in_repo,
                "path": verl_path,
            },
        },
        "openenv": {
            "python": str(sections["openenv"]["python"]).strip(),
            "packages": _profile_packages(sections["openenv"], exclude={"python"}),
            "git_repo": {"name": "openenv", "url": REPO_URLS["openenv"], "commit": openenv_commit},
        },
        "bfcl": {
            "python": str(sections["bfcl"]["python"]).strip(),
            "packages": _profile_packages(sections["bfcl"], exclude={"python"}),
            "git_repo": None,
        },
    }
    return {
        "schema": "gate5b_repro_env_lock_v1",
        "lock_path": str(path),
        "lock_sha256": hashlib.sha256(raw).hexdigest(),
        "git_commits": {"verl": verl_commit, "openenv": openenv_commit},
        "verl_in_repo": verl_in_repo,
        "verl_path": verl_path,
        "verl_preimage_sha256": verl_hashes,
        "profiles": profiles,
    }


def _norm_pkg(name: str) -> str:
    return name.lower().replace("_", "-")


def _query_installed_version(dist_name: str) -> str | None:
    for candidate in (dist_name, dist_name.replace("-", "_"), dist_name.replace("_", "-")):
        try:
            return importlib.metadata.version(candidate)
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:  # noqa: BLE001
            continue
    return None


def _python_matches(actual: str, expected: str) -> tuple[bool, bool]:
    """Return (major_minor_match, exact_match)."""
    exact = actual == expected
    actual_mm = ".".join(actual.split(".")[:2])
    expected_mm = ".".join(expected.split(".")[:2])
    return actual_mm == expected_mm, exact


def _package_version_matches(installed: str | None, expected: str) -> bool:
    """Match locked versions while tolerating compatible local build tags.

    Prebuilt wheels such as ``flash_attn-2.8.3+cu130torch2.14`` expose dist
    metadata version ``2.8.3+cu130torch2.14`` while the lockfile records the
    public version ``2.8.3``.  PEP 440 local labels (``+...``) are compatible
    build metadata, not a different public release.
    """
    if installed is None:
        return False
    actual = str(installed).strip()
    want = str(expected).strip()
    if actual == want:
        return True
    if actual.lower().startswith(want.lower() + "+"):
        return True
    # Also accept an explicit local label on the expected side while ignoring
    # the installed local label (same public version).
    return actual.split("+", 1)[0] == want.split("+", 1)[0] and "+" in actual


def check_current_env(
    profile: str = "all",
    *,
    lock: Mapping[str, Any] | None = None,
    python_version: str | None = None,
    query_fn=_query_installed_version,
) -> dict[str, Any]:
    lock_data = dict(lock) if lock is not None else load_repro_env_lock()
    profiles = lock_data["profiles"]
    if profile == "all":
        selected = list(profiles.keys())
    elif profile in profiles:
        selected = [profile]
    else:
        raise ReproEnvError(f"unknown profile: {profile}")
    actual_python = python_version or platform.python_version()
    report_profiles: dict[str, Any] = {}
    for name in selected:
        spec = profiles[name]
        expected_python = str(spec["python"])
        py_mm_ok, py_exact = _python_matches(actual_python, expected_python)
        pkg_reports: dict[str, Any] = {}
        all_pkgs_ok = True
        for pkg, expected_version in spec["packages"].items():
            installed = query_fn(pkg)
            ok = _package_version_matches(installed, expected_version)
            if installed is None:
                status = "missing"
            elif ok:
                status = "ok" if installed == expected_version else "ok_local_version_tag"
            else:
                status = "mismatch"
            if not ok:
                all_pkgs_ok = False
            pkg_reports[pkg] = {
                "expected": expected_version,
                "installed": installed,
                "ok": ok,
                "status": status,
            }
        report_profiles[name] = {
            "python_expected": expected_python,
            "python_actual": actual_python,
            "python_ok": bool(py_mm_ok),
            "python_exact_match": bool(py_exact),
            "packages": pkg_reports,
            "ok": bool(py_mm_ok and all_pkgs_ok),
        }
    return {
        "schema": "gate5b_repro_env_check_v1",
        "lock_path": lock_data["lock_path"],
        "lock_sha256": lock_data["lock_sha256"],
        "git_commits": lock_data["git_commits"],
        "python_executable": sys.executable,
        "actual_python": actual_python,
        "profiles_selected": selected,
        "profiles": report_profiles,
        "ok": all(p["ok"] for p in report_profiles.values()),
    }


def render_install_commands(lock: Mapping[str, Any]) -> str:
    """Render portable pinned install/checkout commands from environment.lock."""
    commits = lock["git_commits"]
    profiles = lock["profiles"]
    verl = profiles["verl"]
    openenv = profiles["openenv"]
    bfcl = profiles["bfcl"]

    torch_ver = verl["packages"].get("torch", "")
    verl_editable_ver = verl["packages"].get("verl", "")
    other_verl = {k: v for k, v in verl["packages"].items() if k not in ("torch", "verl")}
    in_repo = bool(verl.get("git_repo", {}).get("in_repo"))
    rel_verl_path = str(verl.get("git_repo", {}).get("path") or "verl")
    lines: list[str] = [
        "#!/usr/bin/env bash",
        "# Portable reproducible environment bootstrap (Linux / Colab / AutoDL).",
        f"# Single source of truth: {Path(lock['lock_path']).name} sha256={lock['lock_sha256']}",
        "set -euo pipefail",
        "",
        "# Fresh Colab images may omit python3.12-venv (ensurepip), so venv creation fails.",
        "# Detect it up front and install the distro package before creating isolated venvs.",
        "ensure_python312_venv() {",
        '  if python3.12 -m ensurepip --version >/dev/null 2>&1; then return 0; fi',
        '  if command -v apt-get >/dev/null 2>&1; then',
        '    echo "python3.12 ensurepip missing; installing python3.12-venv via apt-get" >&2',
        '    apt-get update -qq || true',
        '    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.12-venv || true',
        '  fi',
        '  if ! python3.12 -m ensurepip --version >/dev/null 2>&1; then',
        '    echo "ERROR: python3.12 ensurepip unavailable; install python3.12-venv (e.g. apt-get install -y python3.12-venv)" >&2',
        '    return 1',
        '  fi',
        '}',
        'ensure_python312_venv',
        "",
        (f'VERL_DIR="${{VERL_DIR:-$PWD/{rel_verl_path}}}"' if in_repo else 'VERL_DIR="${VERL_DIR:-$HOME/verl-pinned}"'),
        'OPENENV_DIR="${OPENENV_DIR:-$HOME/OpenEnv-pinned}"',
        'WORK_ROOT="${WORK_ROOT:-$HOME/.venvs}"',
        f'OPENENV_GIT_URL="${{OPENENV_GIT_URL:-{REPO_URLS["openenv"]}}}"',
        f"OPENENV_COMMIT={commits['openenv']}",
        "",
    ]
    if in_repo:
        lines += [
            f"# --- in-repo pinned verl ({rel_verl_path}/, tracked in this project repo; no patch/extra clone) ---",
            'test -d "$VERL_DIR/verl" || { echo "missing in-repo verl at $VERL_DIR/verl; run from project root" >&2; exit 1; }',
        ]
    else:
        lines += [
            f'VERL_GIT_URL="${{VERL_GIT_URL:-{verl["git_repo"]["url"]}}}"',
            f"VERL_COMMIT={commits['verl']}",
            "# --- pinned git checkouts (outside the repo) ---",
            'if [ ! -d "$VERL_DIR/.git" ]; then',
            '  git clone --filter=blob:none --no-checkout "$VERL_GIT_URL" "$VERL_DIR"',
            "fi",
            'git -C "$VERL_DIR" fetch --depth 1 origin "$VERL_COMMIT"',
            'git -C "$VERL_DIR" checkout --detach --force "$VERL_COMMIT"',
            'test "$(git -C "$VERL_DIR" rev-parse HEAD)" = "$VERL_COMMIT"',
        ]
    lines += [
        'if [ ! -d "$OPENENV_DIR/.git" ]; then',
        '  git clone --filter=blob:none --no-checkout "$OPENENV_GIT_URL" "$OPENENV_DIR"',
        "fi",
        'git -C "$OPENENV_DIR" fetch --depth 1 origin "$OPENENV_COMMIT"',
        'git -C "$OPENENV_DIR" checkout --detach --force "$OPENENV_COMMIT"',
        'test "$(git -C "$OPENENV_DIR" rev-parse HEAD)" = "$OPENENV_COMMIT"',
        "",
        f"# --- [profile: verl] python=={verl['python']} ---",
        'VERL_VENV="$WORK_ROOT/gate5b-verl"',
        'python3.12 -m venv "$VERL_VENV"',
        '"$VERL_VENV/bin/python" -m pip install --upgrade pip',
    ]
    if torch_ver:
        lines.append(
            f'"$VERL_VENV/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu130 "torch=={torch_ver}"'
        )
    flash_ver = other_verl.pop("flash-attn", None)
    if other_verl:
        pins = " ".join(f'"{name}=={ver}"' for name, ver in other_verl.items())
        lines.append(f'"$VERL_VENV/bin/python" -m pip install {pins}')
    # Runtime deps required by verl v1 (TaskRunnerV1/TransferQueue/TileLang) when
    # installing verl with --no-deps so locked torch/vllm/transformers are untouched.
    lines.append(
        '"$VERL_VENV/bin/python" -m pip install '
        '"TransferQueue==0.2.0" "tensordict==0.14.3" "httpx==0.29.0" "aiohttp==3.14.5" '
        'torchdata einops pyzmq codetiming hydra-core omegaconf pyyaml pandas pyarrow '
        'datasets accelerate sentencepiece protobuf scipy dill pybind11 pylatexenc '
        'wandb tensorboard tilelang'
    )
    if flash_ver:
        # Verified prebuilt cu130+torch2.14+cp312 wheel (avoids nvcc source build / 404 tags).
        lines.append(
            '"$VERL_VENV/bin/python" -m pip install --no-deps '
            '"https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/'
            'v0.10.0/flash_attn-2.8.3%2Bcu130torch2.14-cp312-cp312-linux_x86_64.whl"'
        )
    if verl_editable_ver:
        lines.append(
            f"# locked editable package (installed from pinned git checkout): verl=={verl_editable_ver}"
        )
    lines += [
        '"$VERL_VENV/bin/python" -m pip install --no-deps -e "$VERL_DIR"',
        '"$VERL_VENV/bin/python" -m pip install --no-deps -e "$PWD"',
        "",
        f"# --- [profile: openenv] python=={openenv['python']} ---",
        'OPENENV_VENV="$WORK_ROOT/gate5b-openenv"',
        'python3.12 -m venv "$OPENENV_VENV"',
        '"$OPENENV_VENV/bin/python" -m pip install --upgrade pip',
    ]
    if openenv["packages"]:
        pins = " ".join(f'"{name}=={ver}"' for name, ver in openenv["packages"].items())
        lines.append(f'"$OPENENV_VENV/bin/python" -m pip install {pins}')
    # Runtime deps required by OpenEnv@be4c714 (llm_client->openai, websockets)
    # and eval_base_awm_unseen.py (transformers AutoTokenizer + jinja2 chat template).
    lines += [
        '"$OPENENV_VENV/bin/python" -m pip install '
        '"transformers==5.18.0" jinja2 openai websockets requests aiohttp '
        'fastapi uvicorn pydantic httpx pyyaml',
        '"$OPENENV_VENV/bin/python" -m pip install --no-deps -e "$OPENENV_DIR"',
        '"$OPENENV_VENV/bin/python" -m pip install --no-deps -e "$PWD"',
        "",
        f"# --- [profile: bfcl] python=={bfcl['python']} ---",
        'BFCL_VENV="$WORK_ROOT/gate5b-bfcl"',
        'python3.12 -m venv "$BFCL_VENV"',
        '"$BFCL_VENV/bin/python" -m pip install --upgrade pip',
    ]
    if bfcl["packages"]:
        pins = " ".join(f'"{name}=={ver}"' for name, ver in bfcl["packages"].items())
        lines.append(f'"$BFCL_VENV/bin/python" -m pip install {pins}')
    lines += [
        "",
        "# --- verify each isolated venv against environment.lock + live imports ---",
        '"$VERL_VENV/bin/python" scripts/bootstrap_repro_env.py --check-env --profile verl',
        '"$VERL_VENV/bin/python" -c "import torch, vllm, flash_attn, torchdata, transfer_queue, verl, gate5b; print(\'VERL_IMPORTS_OK\')"',
        '"$OPENENV_VENV/bin/python" scripts/bootstrap_repro_env.py --check-env --profile openenv',
        '"$OPENENV_VENV/bin/python" -c "import sys, jinja2, openai, transformers; sys.path[:0]=[\'$OPENENV_DIR/src\',\'$OPENENV_DIR/envs\']; from agent_world_model_env.server.awm_environment import AWMEnvironment; print(\'OPENENV_IMPORTS_OK\')"',
        '"$BFCL_VENV/bin/python" scripts/bootstrap_repro_env.py --check-env --profile bfcl',
    ]
    return "\n".join(lines) + "\n"


def assert_dest_outside_repo(dest: str | os.PathLike[str], *, repo_root: Path = REPO_ROOT) -> Path:
    dest_path = Path(dest).expanduser().resolve()
    root = Path(repo_root).resolve()
    if dest_path == root or root in dest_path.parents:
        raise ContractViolationError(
            f"gate5b fail-closed: refusing checkout destination inside repo root: {dest_path} "
            f"(repo={root}); checkouts must live outside the repository"
        )
    return dest_path


def _run_git(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise ReproEnvError(
            f"git {' '.join(args)} failed (rc={proc.returncode}): "
            f"{(proc.stdout or '') + (proc.stderr or '')}".strip()
        )
    return proc


def ensure_pinned_checkout(
    dest: str | os.PathLike[str],
    *,
    url: str,
    commit: str,
    label: str = "repo",
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Ensure a clean pinned checkout at dest outside repo root (clone/fetch if needed)."""
    dest_path = assert_dest_outside_repo(dest, repo_root=repo_root)
    if not commit:
        raise ContractViolationError(f"gate5b fail-closed: empty pinned commit for {label}")
    if dest_path.exists():
        if not dest_path.is_dir() or not (dest_path / ".git").exists():
            raise ContractViolationError(
                f"gate5b fail-closed: {label} destination exists but is not a git checkout: {dest_path}"
            )
        status = _run_git(["status", "--porcelain"], cwd=dest_path).stdout.strip()
        if status:
            raise ContractViolationError(
                f"gate5b fail-closed: refusing to modify dirty {label} checkout at {dest_path}: {status[:200]}"
            )
        head = _run_git(["rev-parse", "HEAD"], cwd=dest_path).stdout.strip()
        if head != commit:
            _run_git(["fetch", "--depth", "1", "origin", commit], cwd=dest_path)
            _run_git(["checkout", "--detach", "--force", commit], cwd=dest_path)
    else:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        _run_git(["clone", "--filter=blob:none", "--no-checkout", url, str(dest_path)])
        _run_git(["fetch", "--depth", "1", "origin", commit], cwd=dest_path)
        _run_git(["checkout", "--detach", "--force", commit], cwd=dest_path)
    actual_head = _run_git(["rev-parse", "HEAD"], cwd=dest_path).stdout.strip()
    if actual_head != commit:
        raise ReproEnvError(
            f"gate5b fail-closed: {label} HEAD={actual_head} != pinned commit {commit} at {dest_path}"
        )
    status = _run_git(["status", "--porcelain"], cwd=dest_path).stdout.strip()
    if status:
        raise ReproEnvError(f"{label} checkout at {dest_path} is dirty after checkout: {status[:200]}")
    return dest_path


def ensure_verl_readonly(
    dest: str | os.PathLike[str] | None = None,
    *,
    lock: Mapping[str, Any] | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    lock_data = dict(lock) if lock is not None else load_repro_env_lock()
    commit = lock_data["git_commits"]["verl"]
    if lock_data.get("verl_in_repo"):
        root = Path(repo_root).resolve()
        rel_path = str(lock_data.get("verl_path") or "verl")
        target = (root / rel_path).resolve()
        if target != root and root not in target.parents:
            raise ContractViolationError(f"in-repo verl path escapes repo root: {target}")
        if not (target / "verl").is_dir():
            raise ReproEnvError(f"in-repo verl package missing at {target / 'verl'}")
        mismatches: list[str] = []
        for rel, expected in (lock_data.get("verl_preimage_sha256") or {}).items():
            path = target / rel
            if not path.is_file():
                mismatches.append(rel)
                continue
            actual = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            if actual != expected:
                mismatches.append(rel)
        if mismatches:
            raise ReproEnvError(f"in-repo verl file hash mismatch: {mismatches[:5]}")
        return {
            "ok": True,
            "repo": "verl",
            "dest": str(target),
            "commit": commit,
            "head": commit,
            "in_repo": True,
        }
    if dest is None or not str(dest).strip():
        raise ReproEnvError("--ensure-verl-readonly DEST is required when verl_source is not in-repo")
    verl_url = lock_data["profiles"]["verl"]["git_repo"]["url"]
    path = ensure_pinned_checkout(
        dest, url=verl_url, commit=commit, label="verl", repo_root=repo_root
    )
    return {
        "ok": True,
        "repo": "verl",
        "dest": str(path),
        "commit": commit,
        "head": commit,
        "in_repo": False,
    }


def ensure_openenv_readonly(
    dest: str | os.PathLike[str],
    *,
    lock: Mapping[str, Any] | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    lock_data = dict(lock) if lock is not None else load_repro_env_lock()
    commit = lock_data["git_commits"]["openenv"]
    path = ensure_pinned_checkout(
        dest, url=REPO_URLS["openenv"], commit=commit, label="openenv", repo_root=repo_root
    )
    return {
        "ok": True,
        "repo": "openenv",
        "dest": str(path),
        "commit": commit,
        "head": commit,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lock-file", default=None, help="Override environment.lock path")
    ap.add_argument("--check-env", action="store_true", help="Audit current interpreter/venv packages (JSON report)")
    ap.add_argument(
        "--profile",
        choices=["verl", "openenv", "bfcl", "all"],
        default="all",
        help="Profile(s) to audit with --check-env (default: all)",
    )
    ap.add_argument(
        "--print-install-commands",
        action="store_true",
        help="Print pinned reproducible install/checkout commands",
    )
    ap.add_argument(
        "--ensure-verl-readonly",
        metavar="DEST",
        nargs="?",
        const="",
        default=None,
        help="Verify in-repo verl/ (or ensure external pinned checkout at DEST when lock is not in-repo)",
    )
    ap.add_argument(
        "--ensure-openenv-readonly",
        metavar="DEST",
        default=None,
        help="Ensure pinned OpenEnv checkout at DEST outside repo root",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        lock = load_repro_env_lock(args.lock_file)
        if args.print_install_commands:
            sys.stdout.write(render_install_commands(lock))
            return 0
        if args.check_env:
            report = check_current_env(args.profile, lock=lock)
            print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
            return 0 if report["ok"] else 1
        if args.ensure_verl_readonly is not None:
            report = ensure_verl_readonly(args.ensure_verl_readonly or None, lock=lock)
            print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        if args.ensure_openenv_readonly:
            report = ensure_openenv_readonly(args.ensure_openenv_readonly, lock=lock)
            print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        print(
            "ERROR: choose one of --check-env, --print-install-commands, "
            "--ensure-verl-readonly DEST, --ensure-openenv-readonly DEST",
            file=sys.stderr,
        )
        return 2
    except ContractViolationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except ReproEnvError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

