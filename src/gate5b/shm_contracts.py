"""Shared-memory session directory lifecycle contracts for gate5b."""

from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .contract_core import ShmLeakError


def get_shm_root(shm_root: str | os.PathLike[str] | None = None) -> Path:
    if shm_root is not None:
        return Path(shm_root)
    env = os.environ.get("GATE5B_SHM_DIR")
    return Path(env) if env else Path("/dev/shm")


SHM_SESSION_PREFIXES = ("gate5b_", "openenv_awm_")


def list_shm_entries(shm_root: str | os.PathLike[str] | None = None) -> set[str]:
    """List tracked runtime session directories under shm root.

    Covers both gate5b client-owned dirs and official AWMEnvironment temp dirs
    (``openenv_awm_*``) so crashes/watchdogs cannot leak silently.
    """
    root = get_shm_root(shm_root)
    if not root.exists():
        return set()
    return {
        p.name
        for p in root.iterdir()
        if p.is_dir() and p.name.startswith(SHM_SESSION_PREFIXES)
    }


def make_shm_session_dir(prefix: str = "gate5b_env_", shm_root: str | os.PathLike[str] | None = None) -> Path:
    root = get_shm_root(shm_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{prefix}{uuid.uuid4().hex[:12]}"
    path.mkdir(parents=False, exist_ok=False)
    return path


def remove_shm_session_dir(path: str | os.PathLike[str]) -> None:
    p = Path(path)
    if p.exists():
        shutil.rmtree(p, ignore_errors=False)


def assert_shm_clean(
    before: Iterable[str],
    after: Iterable[str],
    shm_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Assert no new/leaked gate5b/openenv_awm session dirs remain under shm root."""
    residual = sorted({str(x) for x in after} - {str(x) for x in before})
    if residual:
        root = get_shm_root(shm_root)
        raise ShmLeakError(f"/dev/shm leak: residual session dirs under {root}: {residual}")
    return {"clean": True, "residual": []}
