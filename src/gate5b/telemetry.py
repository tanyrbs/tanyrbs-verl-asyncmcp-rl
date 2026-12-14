"""Evidence telemetry helpers: SHA256, JSONL writer, manifest generation."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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
