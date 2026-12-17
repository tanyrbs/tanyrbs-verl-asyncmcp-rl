"""Lightweight thread/process-safe JSONL evidence collector for Gate 5b runs.

Activated by ``GATE5B_EVIDENCE_DIR`` (injected into Ray ``runtime_env`` by
``gate5b.runner.compose_verl_config`` pointing at
``<out_dir>/_runtime_evidence``).  Each producer appends one JSON object line
to a dedicated stream:

- ``trajectories.jsonl``  (AWMMCPAgentLoop)
- ``rewards.jsonl``       (reward.compute_score)
- ``adv_hook.jsonl``      (register.v1_advantage_hook)
- ``actor_metrics.jsonl`` (rsc_tis.mount_support_guarded_kl)

Writes use an in-process lock plus OS advisory file locking and a single
``os.write`` so concurrent workers cannot interleave partial lines.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_TRAJ_STREAM = "trajectories.jsonl"
_REWARD_STREAM = "rewards.jsonl"
_ADV_STREAM = "adv_hook.jsonl"
_ACTOR_STREAM = "actor_metrics.jsonl"

_THREAD_LOCK = threading.Lock()


def get_evidence_dir(explicit: str | os.PathLike[str] | None = None) -> Path | None:
    """Return evidence directory from argument or ``GATE5B_EVIDENCE_DIR``."""
    raw = explicit if explicit is not None else os.environ.get("GATE5B_EVIDENCE_DIR")
    if raw is None or str(raw).strip() == "":
        return None
    return Path(raw)


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:  # noqa: BLE001
            pass
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def append_evidence_jsonl(
    stream_name: str,
    record: dict[str, Any],
    *,
    evidence_dir: str | os.PathLike[str] | None = None,
) -> bool:
    """Append one JSON line to ``<evidence_dir>/<stream_name>`` safely.

    Returns ``True`` when written and ``False`` when collection is disabled
    (no evidence dir) or a non-fatal I/O error occurs.  The evidence stream is
    strictly additive and must never crash training/reward execution.
    """
    root = get_evidence_dir(evidence_dir)
    if root is None:
        return False
    try:
        root.mkdir(parents=True, exist_ok=True)
        path = root / stream_name
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **record,
        }
        line = (json.dumps(payload, ensure_ascii=False, sort_keys=True, default=_json_default) + "\n").encode("utf-8")
        with _THREAD_LOCK:
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                _lock_fd(fd)
                try:
                    os.write(fd, line)
                finally:
                    _unlock_fd(fd)
            finally:
                os.close(fd)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("gate5b evidence append failed (%s/%s): %s", root, stream_name, exc)
        return False


def _lock_fd(fd: int) -> None:
    try:
        import fcntl  # POSIX (Colab/AutoDL)

        fcntl.flock(fd, fcntl.LOCK_EX)
        return
    except Exception:  # noqa: BLE001
        pass
    try:
        import msvcrt  # Windows

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
    except Exception:  # noqa: BLE001
        pass


def _unlock_fd(fd: int) -> None:
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)
        return
    except Exception:  # noqa: BLE001
        pass
    try:
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except Exception:  # noqa: BLE001
        pass


def append_trajectory_evidence(record: dict[str, Any]) -> bool:
    return append_evidence_jsonl(_TRAJ_STREAM, record)


def append_reward_evidence(record: dict[str, Any]) -> bool:
    return append_evidence_jsonl(_REWARD_STREAM, record)


def append_adv_hook_evidence(record: dict[str, Any]) -> bool:
    return append_evidence_jsonl(_ADV_STREAM, record)


def append_actor_metrics_evidence(record: dict[str, Any]) -> bool:
    return append_evidence_jsonl(_ACTOR_STREAM, record)


def read_evidence_jsonl(
    evidence_dir: str | os.PathLike[str],
    stream_name: str,
) -> list[dict[str, Any]]:
    """Read a JSONL evidence stream; tolerate partial final lines."""
    path = Path(evidence_dir) / stream_name
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def reset_runtime_evidence(
    out_dir: str | os.PathLike[str],
    *,
    archive_existing: bool = False,
    archive_label: str | None = None,
) -> dict[str, Any]:
    """Prepare ``<out_dir>/_runtime_evidence`` before launching a new run.

    Non-resume runs delete previous append-only streams so stale
    trajectories/rewards/actor metrics cannot mix into the new run.  Resume
    runs archive previous streams under
    ``<out_dir>/_runtime_evidence_superseded/<label>/`` so the resumed run
    starts clean while the pre-resume evidence remains available for
    deduplicated summaries.  Only the four known stream files are touched.
    """
    evidence_dir = Path(out_dir) / "_runtime_evidence"
    removed: list[str] = []
    archived: list[str] = []
    archived_to: str | None = None
    if evidence_dir.exists():
        existing: list[tuple[str, Path]] = []
        for name in (_TRAJ_STREAM, _REWARD_STREAM, _ADV_STREAM, _ACTOR_STREAM):
            path = evidence_dir / name
            if path.is_file() or path.is_symlink():
                existing.append((name, path))
        if archive_existing and existing:
            label = archive_label or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            dest = Path(out_dir) / "_runtime_evidence_superseded" / label
            try:
                dest.mkdir(parents=True, exist_ok=True)
                for name, path in existing:
                    target = dest / name
                    os.replace(path, target)
                    archived.append(str(target))
                archived_to = str(dest)
            except OSError as exc:
                raise RuntimeError(f"failed to archive stale runtime evidence stream: {exc}") from exc
        else:
            for name, path in existing:
                try:
                    path.unlink()
                    removed.append(str(path))
                except OSError as exc:
                    raise RuntimeError(f"failed to reset stale runtime evidence stream: {path}") from exc
    return {
        "evidence_dir": str(evidence_dir),
        "removed": removed,
        "archived": archived,
        "archived_to": archived_to,
        "clean": not any((evidence_dir / name).exists() for name in (_TRAJ_STREAM, _REWARD_STREAM, _ADV_STREAM, _ACTOR_STREAM)),
    }


def collect_runtime_evidence(out_dir: str | os.PathLike[str]) -> dict[str, list[dict[str, Any]]]:
    """Collect all runtime evidence streams from ``<out_dir>/_runtime_evidence``."""
    evidence_dir = Path(out_dir) / "_runtime_evidence"
    return {
        "evidence_dir": str(evidence_dir),
        "trajectories": read_evidence_jsonl(evidence_dir, _TRAJ_STREAM),
        "rewards": read_evidence_jsonl(evidence_dir, _REWARD_STREAM),
        "adv_hook": read_evidence_jsonl(evidence_dir, _ADV_STREAM),
        "actor_metrics": read_evidence_jsonl(evidence_dir, _ACTOR_STREAM),
    }


__all__ = [
    "append_adv_hook_evidence",
    "append_actor_metrics_evidence",
    "append_evidence_jsonl",
    "append_reward_evidence",
    "append_trajectory_evidence",
    "collect_runtime_evidence",
    "get_evidence_dir",
    "read_evidence_jsonl",
    "reset_runtime_evidence",
]
