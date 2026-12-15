"""Evidence telemetry helpers: SHA256, JSONL writer, manifest generation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_git_provenance(repo_root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Collect reproducible git provenance for evidence artifacts.

    Returns ``git_head`` (40-char SHA or ``"UNKNOWN"`` with explicit
    ``git_error``), ``git_head_short`` and ``git_dirty``.
    """
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]

    def _git(args: list[str]) -> tuple[str | None, str | None]:
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}"
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or f"git rc={proc.returncode}").strip()
            return None, detail[:300]
        return (proc.stdout or "").strip(), None

    head_raw, head_err = _git(["rev-parse", "HEAD"])
    status_raw, status_err = _git(["status", "--porcelain"])
    git_error: str | None = None
    if head_raw and re.fullmatch(r"[0-9a-f]{40}", head_raw):
        git_head = head_raw
        git_head_short = head_raw[:7]
    else:
        git_head = "UNKNOWN"
        git_head_short = "UNKNOWN"
        git_error = head_err or f"invalid git rev-parse HEAD output: {head_raw!r}"
    if status_raw is None and git_error is None:
        git_error = status_err or "git status --porcelain failed"
    return {
        "git_head": git_head,
        "git_head_short": git_head_short,
        "git_dirty": bool(status_raw) if status_raw is not None else False,
        "git_error": git_error,
    }


def write_sha256_manifest(
    out_dir: str | os.PathLike[str],
    *,
    manifest_name: str = "MANIFEST.sha256",
) -> Path:
    """Write ``<sha256>  <relpath>`` manifest covering evidence + adapter weights.

    Covers ``*.json`` / ``*.jsonl`` (including ``adapter_config.json``) and
    LoRA/adapter binary weight files (``*.safetensors`` / ``*.bin`` / ``*.pt``
    / ``*.pth`` / ``*.ckpt`` / ``*.npy`` / ``*.npz``) recursively, excluding
    the manifest itself.  Adapter exports are therefore cryptographically
    bound to their manifest, not only their config JSON.
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / manifest_name
    covered_suffixes = {
        ".json",
        ".jsonl",
        ".safetensors",
        ".bin",
        ".pt",
        ".pth",
        ".ckpt",
        ".npy",
        ".npz",
    }
    entries: list[tuple[str, str]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p == manifest:
            continue
        if p.name == manifest_name:
            continue
        if p.suffix.lower() in covered_suffixes or p.name == "adapter_config.json":
            rel = p.relative_to(root).as_posix()
            entries.append((sha256_file(p), rel))
    entries.sort(key=lambda item: item[1])
    manifest.write_text(
        "".join(f"{digest}  {rel}\n" for digest, rel in entries),
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def verify_sha256_manifest(manifest_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Verify a ``<sha256>  <relpath>`` manifest; fail closed on missing/mismatch."""
    path = Path(manifest_path)
    root = path.parent
    if not path.exists():
        return {"ok": False, "mismatched": [], "missing": [], "count": 0, "missing_manifest": True}
    mismatched: list[str] = []
    missing: list[str] = []
    malformed: list[str] = []
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        if "  " not in raw:
            malformed.append(raw)
            continue
        digest, rel = raw.split("  ", 1)
        count += 1
        target = root / rel
        if not target.exists():
            missing.append(rel)
        elif sha256_file(target) != digest:
            mismatched.append(rel)
    return {
        "ok": not mismatched and not missing and not malformed,
        "mismatched": mismatched,
        "missing": missing,
        "malformed": malformed,
        "count": count,
        "missing_manifest": False,
    }


class JsonlWriter:
    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, payload: dict[str, Any]) -> None:
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **payload}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return rows


def write_manifest(
    out_dir: str | os.PathLike[str],
    *,
    include_manifest_self: bool = False,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write MANIFEST.sha256 with relative path + sha256 + bytes for all files."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "MANIFEST.sha256"
    entries: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p == manifest and not include_manifest_self:
            continue
        rel = p.relative_to(root).as_posix()
        entries.append({"path": rel, "sha256": sha256_file(p), "bytes": p.stat().st_size})
    payload: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": str(root),
        "files": entries,
    }
    if extra:
        payload.update(extra)
    manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(manifest_path: str | os.PathLike[str]) -> dict[str, Any]:
    path = Path(manifest_path)
    root = path.parent
    payload = json.loads(path.read_text(encoding="utf-8"))
    bad: list[str] = []
    for item in payload.get("files", []):
        target = root / item["path"]
        if not target.exists() or sha256_file(target) != item["sha256"]:
            bad.append(item["path"])
    return {"ok": not bad, "mismatched": bad, "count": len(payload.get("files", []))}


# Re-export audit-hardening calibration/breaker/validator helpers (single implementation in p0_contracts).
from .p0_contracts import (  # noqa: E402,F401
    ERROR_CLASSIFIER_VERSION,
    evaluate_training_circuit_breaker,
    summarize_error_rates_dual_denominator,
    summarize_kl0_calibration,
    validate_prod_pool_composition,
    validate_staleness_distribution,
    write_t0_trajectory_jsonl,
)
