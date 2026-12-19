#!/usr/bin/env python3
"""AWM OpenEnv HTTP server for the verl multi-turn agent loop.

Wraps the official pinned ``OpenEnv@be4c714`` in-process ``AWMEnvironment``
(``agent_world_model_env``) behind the JSON HTTP protocol expected by
``gate5b.env_adapter.AWMEnvClient``:

  POST /reset  /list_tools  /call_tool  /state_check  /verify  /verify_and_close
       /done   /close     GET /health

Design rules (error classifier version gate5b_errcls_v1):
- no hardcoded ``/content/work`` path: official AWM tempdirs and SQLite
  sessions are bound under ``--shm-root`` and cleaned on close;
- structured HTTP 400/500 responses preserve application status (client maps
  them to ``http_4xx`` / ``http_500_app``), only 502/503/504/transport failures
  and official infra verifier/tool reward types are ``infra_5xx``;
- DB hashes and ``ever_mutated_db`` are computed from the real SQLite path when
  the official environment exposes it;
- ``tool_missing`` boundary candidates remove and block a real mutating tool
  from the runtime schema (never accepts a synthetic/nonexistent name);
- ``/verify_and_close`` performs verification and closes/cleans the session.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import inspect
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b.env_adapter import (  # noqa: E402
    DB_HASH_MISSING,
    _is_valid_db_hash,
    _offered_tool_names,
    compute_db_hash,
)
from gate5b.p0_contracts import ERROR_CLASSIFIER_VERSION  # noqa: E402
from gate5b.awm_prompt import select_task_required_tool  # noqa: E402
from gate5b.reward import (  # noqa: E402
    INFRA_VERIFIER_REWARD_TYPES,
    classify_tool_error,
    classify_verify_dump,
    parse_verify_outcome,
)
from gate5b.tool_env import (  # noqa: E402
    install_openenv_port_guard,
    truncate_obs_text,
)

_RESET_LOCK = threading.RLock()


class _PortToctouMismatch(RuntimeError):
    """Raised when a reset observation does not match the requested scenario/task."""


def _db_hash_or_none(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    try:
        h = compute_db_hash(path)
    except Exception:  # noqa: BLE001
        return None
    return h if _is_valid_db_hash(h) else None


def _dump(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        try:
            return dict(obj.model_dump(exclude_none=True))
        except Exception:  # noqa: BLE001
            pass
    out: dict[str, Any] = {}
    for attr in ("result", "error", "task", "reward_type", "reward", "tools", "verify_result", "success", "http_status"):
        if hasattr(obj, attr):
            out[attr] = getattr(obj, attr)
    if not out:
        try:
            out = {k: v for k, v in vars(obj).items() if not k.startswith("_")}
        except TypeError:
            out = {"result": str(obj)}
    return out


def _tool_to_schema(t: Any) -> dict[str, Any] | None:
    if isinstance(t, dict):
        if isinstance(t.get("function"), dict):
            fn = t["function"]
            name = str(fn.get("name", "") or "")
            if not name:
                return None
            return {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(fn.get("description", "") or "")[:96],
                    "parameters": fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}},
                },
            }
        name = str(t.get("name", "") or "")
        if not name:
            return None
        params = t.get("input_schema", t.get("parameters"))
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": str(t.get("description", "") or "")[:96],
                "parameters": params if isinstance(params, dict) else {"type": "object", "properties": {}},
            },
        }
    name = getattr(t, "name", None)
    if not name:
        return None
    params = getattr(t, "input_schema", None)
    return {
        "type": "function",
        "function": {
            "name": str(name),
            "description": str(getattr(t, "description", "") or "")[:96],
            "parameters": params if isinstance(params, dict) else {"type": "object", "properties": {}},
        },
    }


def _discover_env_required_tools(env: Any) -> list[str]:
    """Best-effort read of verifier/task-required tool names from official env."""
    candidates: list[Any] = []
    for attr in (
        "required_tools",
        "expected_tools",
        "task_required_tools",
        "gold_tools",
        "tool_names",
    ):
        try:
            candidates.append(getattr(env, attr, None))
        except Exception:  # noqa: BLE001
            pass
    for holder_name in ("task_spec", "task_info", "current_task", "metadata", "verifier_spec"):
        try:
            holder = getattr(env, holder_name, None)
        except Exception:  # noqa: BLE001
            holder = None
        if isinstance(holder, dict):
            for key in ("required_tools", "expected_tools", "tools", "gold_tools"):
                candidates.append(holder.get(key))
        elif holder is not None:
            for key in ("required_tools", "expected_tools", "gold_tools"):
                candidates.append(getattr(holder, key, None))
    out: list[str] = []
    for item in candidates:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        elif isinstance(item, list):
            for sub in item:
                if isinstance(sub, str) and sub.strip():
                    out.append(sub.strip())
                elif isinstance(sub, dict):
                    name = sub.get("name") or (
                        sub.get("function", {}).get("name")
                        if isinstance(sub.get("function"), dict)
                        else None
                    )
                    if isinstance(name, str) and name.strip():
                        out.append(name.strip())
    return list(dict.fromkeys(out))


def _path_under(path: str | os.PathLike[str] | None, root: Path) -> Path | None:
    if path is None:
        return None
    try:
        root_r = root.resolve()
        p = Path(path)
        if not p.exists():
            return None
        p_r = p.resolve()
        rel = p_r.relative_to(root_r)
        if p_r == root_r or not rel.parts:
            return None
        return p
    except (OSError, TypeError, ValueError):
        return None


def _strict_under(path: str | os.PathLike[str] | None, root: Path) -> Path | None:
    """Resolve ``path`` and require it strictly below ``root`` (never root itself)."""
    if path is None:
        return None
    try:
        root_r = root.resolve()
        p_r = Path(path).resolve()
        rel = p_r.relative_to(root_r)
    except (OSError, TypeError, ValueError):
        return None
    if p_r == root_r or not rel.parts:
        return None
    return p_r


def _discover_session_dir(
    env: Any,
    *,
    shm_root: Path,
    db_path: Path | None,
    before_dirs: set[str] | None = None,
) -> Path | None:
    """Resolve the official AWM session directory under ``shm_root``.

    Uses explicit env attrs / DB parent, then vars-under-shm-root strings, then
    the locked before/after ``openenv_awm_*`` diff fallback. Callers must hold
    the process-level reset/session lock across reset + discovery + cleanup.
    """
    root = shm_root.resolve()
    if db_path is not None:
        parent = _path_under(db_path.parent, root)
        if parent is not None and parent.is_dir() and parent.resolve() != root:
            return parent
    candidates: list[Any] = []
    for attr in (
        "session_dir",
        "temp_dir",
        "tmp_dir",
        "work_dir",
        "workspace_dir",
        "_session_dir",
        "_temp_dir",
        "_tmp_dir",
        "_work_dir",
    ):
        try:
            candidates.append(getattr(env, attr, None))
        except Exception:  # noqa: BLE001
            pass
    for holder_name in ("db_manager", "database_manager", "session", "state", "current_session"):
        try:
            holder = getattr(env, holder_name, None)
        except Exception:  # noqa: BLE001
            holder = None
        if holder is None:
            continue
        for attr in ("session_dir", "temp_dir", "work_dir", "dir", "path"):
            try:
                candidates.append(getattr(holder, attr, None))
            except Exception:  # noqa: BLE001
                pass
    try:
        for value in vars(env).values():
            if isinstance(value, (str, os.PathLike)):
                candidates.append(value)
    except TypeError:
        pass
    for raw in candidates:
        p = _path_under(raw, root)
        if p is not None and p.is_dir() and p.resolve() != root:
            return p
    try:
        after_dirs = {p.name for p in root.iterdir() if p.is_dir()} if root.exists() else set()
    except OSError:
        after_dirs = set()
    before = set(before_dirs or set())
    new_dirs = sorted(name for name in (after_dirs - before) if name)
    new_openenv = [name for name in new_dirs if name.startswith("openenv_awm_")]
    chosen = new_openenv[0] if new_openenv else (new_dirs[0] if len(new_dirs) == 1 else None)
    if chosen:
        candidate = root / chosen
        p = _path_under(candidate, root)
        if p is not None and p.is_dir():
            return p
    return None


def _discover_db_path(env: Any) -> Path | None:
    candidates: list[Any] = []
    for attr in ("db_path", "database_path", "sqlite_path", "_db_path", "current_db_path"):
        try:
            candidates.append(getattr(env, attr, None))
        except Exception:  # noqa: BLE001
            pass
    for holder_name in ("db_manager", "database_manager", "session", "state", "current_session"):
        try:
            holder = getattr(env, holder_name, None)
        except Exception:  # noqa: BLE001
            holder = None
        if holder is None:
            continue
        for attr in ("db_path", "database_path", "sqlite_path", "path"):
            try:
                candidates.append(getattr(holder, attr, None))
            except Exception:  # noqa: BLE001
                pass
    for raw in candidates:
        if raw is None:
            continue
        try:
            p = Path(raw)
        except (TypeError, ValueError):
            continue
        if p.is_file():
            return p
    # Restore shallow vars scan for official env compatibility; still require
    # a real existing sqlite/db file (no dump/NO_DB hash fallback).
    scan_holders: list[Any] = [env]
    for holder_name in ("db_manager", "database_manager", "session", "state", "current_session"):
        try:
            holder = getattr(env, holder_name, None)
        except Exception:  # noqa: BLE001
            holder = None
        if holder is not None:
            scan_holders.append(holder)
    for holder in scan_holders:
        try:
            values = vars(holder).values()
        except TypeError:
            continue
        for value in values:
            if isinstance(value, (str, os.PathLike)) and str(value).endswith((".sqlite", ".db")):
                try:
                    p = Path(value)
                except (TypeError, ValueError):
                    continue
                if p.is_file():
                    return p
    return None


def _explicit_db_path(env: Any) -> Path | None:
    """Read only explicit db-path attributes (never scans vars / diffs dirs)."""
    for attr in ("_db_path", "db_path", "database_path", "sqlite_path"):
        try:
            if not hasattr(env, attr):
                continue
            raw = getattr(env, attr, None)
        except Exception:  # noqa: BLE001
            continue
        if raw is None:
            continue
        try:
            p = Path(raw)
        except (TypeError, ValueError):
            continue
        if p.is_file():
            return p
    return None


def _explicit_session_dir(env: Any) -> Path | None:
    """Read only explicit session-directory attributes (never scans vars)."""
    for attr in ("_session_dir", "session_dir", "temp_dir", "tmp_dir", "work_dir"):
        try:
            if not hasattr(env, attr):
                continue
            raw = getattr(env, attr, None)
        except Exception:  # noqa: BLE001
            continue
        if raw is None:
            continue
        try:
            return Path(raw)
        except (TypeError, ValueError):
            continue
    return None


class AWMServerState:
    def __init__(
        self,
        *,
        openenv_dir: Path,
        awm_data_dir: Path,
        shm_root: Path,
        session_ttl_sec: float = 600.0,
    ) -> None:
        for extra in (openenv_dir / "envs", openenv_dir / "src", openenv_dir):
            if extra.is_dir() and str(extra) not in sys.path:
                sys.path.insert(0, str(extra))
        try:
            self.port_guard_installed = bool(install_openenv_port_guard())
        except Exception:  # noqa: BLE001
            self.port_guard_installed = False
        self._scenario_toolsets_lock = threading.Lock()
        self._scenario_toolsets: dict[str, tuple[str, ...]] = {}
        from agent_world_model_env.server.awm_environment import AWMEnvironment  # type: ignore
        from agent_world_model_env.server.data_loader import AWMDataLoader  # type: ignore

        self.AWMEnvironment = AWMEnvironment
        self.loader = AWMDataLoader(str(awm_data_dir))
        self.openenv_dir = openenv_dir
        self.awm_data_dir = awm_data_dir
        base_root = Path(shm_root)
        base_root.mkdir(parents=True, exist_ok=True)
        owned_root = base_root / f"gate5b_awm_srv_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        owned_root.mkdir(parents=True, exist_ok=True)
        self.base_shm_root = base_root
        self.shm_root = owned_root
        tmp_str = str(owned_root)
        for tmp_key in ("TMPDIR", "TEMP", "TMP"):
            os.environ[tmp_key] = tmp_str
        tempfile.tempdir = tmp_str
        self.lock = threading.RLock()
        self.sessions: dict[str, dict[str, Any]] = {}
        self.endpoint_counts: dict[str, int] = {}
        self.reset_modes: dict[str, int] = {
            "explicit_concurrent": 0,
            "serialized_fallback": 0,
        }
        self.pending_resets = 0
        self.session_ttl_sec = max(0.0, float(session_ttl_sec))
        self.reaped_sessions = 0
        self._reaper_stop = threading.Event()
        self._reaper_thread: threading.Thread | None = None
        self.error_classifier_version = ERROR_CLASSIFIER_VERSION

    def _touch(self, session: dict[str, Any]) -> None:
        session["last_activity"] = time.time()

    def reap_expired_sessions(self, *, now: float | None = None) -> int:
        """Close idle sessions past ``session_ttl_sec`` without blocking active requests."""
        if self.session_ttl_sec <= 0.0:
            return 0
        cutoff = (time.time() if now is None else float(now)) - self.session_ttl_sec
        with self.lock:
            snapshot = list(self.sessions.items())
        reaped = 0
        for sid, session in snapshot:
            lock = session.get("lock")
            if lock is None:
                continue
            if not lock.acquire(blocking=False):
                continue
            try:
                if session.get("closed") or session.get("kept"):
                    continue
                last_ts = float(
                    session.get("last_activity", session.get("created_at", 0.0))
                )
                if last_ts > cutoff:
                    continue
                self._cleanup_session_locked(session, sid)
                reaped += 1
            finally:
                lock.release()
        if reaped:
            with self.lock:
                self.reaped_sessions += reaped
        return reaped

    def start_reaper(self, *, interval_sec: float = 30.0) -> None:
        if self.session_ttl_sec <= 0.0 or self._reaper_thread is not None:
            return
        poll_sec = max(1.0, min(float(interval_sec), self.session_ttl_sec / 2.0 or 1.0))

        def _loop() -> None:
            while not self._reaper_stop.wait(poll_sec):
                try:
                    self.reap_expired_sessions()
                except Exception:  # noqa: BLE001
                    pass

        self._reaper_thread = threading.Thread(
            target=_loop, name="awm-session-reaper", daemon=True
        )
        self._reaper_thread.start()

    def stop_reaper(self) -> None:
        self._reaper_stop.set()
        if self._reaper_thread is not None:
            self._reaper_thread.join(timeout=2.0)
            self._reaper_thread = None

    def _count(self, endpoint: str) -> None:
        with self.lock:
            self.endpoint_counts[endpoint] = self.endpoint_counts.get(endpoint, 0) + 1

    def _new_env(self) -> Any:
        return self.AWMEnvironment(data_loader=self.loader)

    def _snapshot_dirs(self) -> set[str]:
        try:
            return {p.name for p in self.shm_root.iterdir() if p.is_dir()}
        except OSError:
            return set()

    def _safe_remove_dir(self, path: Path | None) -> bool:
        if path is None:
            return False
        p = _strict_under(path, self.shm_root)
        if p is None or not p.is_dir():
            return False
        try:
            shutil.rmtree(p, ignore_errors=False)
        except OSError:
            return False
        return True

    def _list_tools(self, env: Any) -> list[dict[str, Any]]:
        from openenv.core.env_server.mcp_types import ListToolsAction  # type: ignore

        obs = env.step(ListToolsAction())
        dump = _dump(obs)
        raw_tools = dump.get("tools") or []
        schemas = []
        for t in raw_tools:
            schema = _tool_to_schema(t)
            if schema is not None:
                schemas.append(schema)
        return schemas

    def _reset(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        scenario = str(payload.get("scenario", "") or "")
        if not scenario:
            return 400, {
                "error": "reset requires scenario",
                "failure_reason": "missing_scenario",
                "is_infra_5xx": False,
            }
        raw_task_idx = payload.get("task_idx", 0)
        try:
            if raw_task_idx is None or raw_task_idx == "":
                task_idx = 0
            elif isinstance(raw_task_idx, bool):
                raise ValueError("bool task_idx")
            elif isinstance(raw_task_idx, float):
                if not raw_task_idx.is_integer():
                    raise ValueError("non-integer task_idx")
                task_idx = int(raw_task_idx)
            else:
                task_idx = int(raw_task_idx)
            if task_idx < 0:
                raise ValueError("negative task_idx")
        except (TypeError, ValueError):
            return 400, {
                "error": "reset requires integer task_idx >= 0",
                "failure_reason": "invalid_task_idx",
                "is_infra_5xx": False,
            }
        with self.lock:
            self.pending_resets += 1
        try:
            toctou_retries = 0
            while True:
                status, body = self._reset_impl(payload, scenario, task_idx)
                if (
                    status == 503
                    and body.get("failure_reason") == "port_toctou_mismatch"
                    and toctou_retries < 2
                ):
                    toctou_retries += 1
                    continue
                if toctou_retries:
                    body = dict(body)
                    body["port_toctou_retries"] = toctou_retries
                return status, body
        finally:
            with self.lock:
                self.pending_resets = max(0, self.pending_resets - 1)

    def _validate_reset_identity(
        self,
        scenario: str,
        task_text: str,
        expected_task: str,
        tools: list[dict[str, Any]],
    ) -> None:
        expected = str(expected_task or "").strip()
        observed = str(task_text or "").strip()
        if expected and observed and expected != observed:
            raise _PortToctouMismatch("obs_task_mismatch")
        names: list[str] = []
        for tool in tools or []:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else {}
            name = str(fn.get("name") or tool.get("name") or "").strip()
            if name:
                names.append(name)
        observed_toolset = tuple(sorted(names))
        with self._scenario_toolsets_lock:
            expected_toolset = self._scenario_toolsets.get(scenario)
            if expected_toolset is None:
                self._scenario_toolsets[scenario] = observed_toolset
            elif expected_toolset != observed_toolset:
                raise _PortToctouMismatch(
                    f"scenario_toolset_mismatch: scenario={scenario} "
                    f"expected={expected_toolset} got={observed_toolset}"
                )

    def _reset_impl(
        self, payload: dict[str, Any], scenario: str, task_idx: int
    ) -> tuple[int, dict[str, Any]]:
        env: Any = None
        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        session_dir: Path | None = None
        db_path: Path | None = None
        reset_failure_reason = "reset_failed"
        out: dict[str, Any] = {}
        init_hash: str | None = None
        explicit_mode = False
        fallback_inside_failure_dirs: list[str] | None = None
        try:
            try:
                env = self._new_env()
                explicit_mode = bool(
                    hasattr(env, "_session_dir") or hasattr(env, "_db_path")
                )
                reset_kwargs: dict[str, Any] = {"scenario": scenario, "task_idx": task_idx}
                try:
                    sig = inspect.signature(env.reset)
                    if "boundary_mode" in sig.parameters:
                        reset_kwargs["boundary_mode"] = str(
                            payload.get("boundary_mode", "normal") or "normal"
                        )
                    if "seed" in sig.parameters:
                        reset_kwargs["seed"] = int(payload.get("seed", 0) or 0)
                except (TypeError, ValueError):
                    pass

                def _do_reset_and_discover(before_dirs: set[str] | None) -> None:
                    nonlocal out, db_path, session_dir, reset_failure_reason
                    obs = env.reset(**reset_kwargs)
                    out = _dump(obs)
                    if out.get("error"):
                        raise RuntimeError(str(out["error"]))
                    cand_db = (
                        _explicit_db_path(env)
                        if explicit_mode
                        else _discover_db_path(env)
                    )
                    if cand_db is None or not cand_db.is_file():
                        reset_failure_reason = "db_path_missing"
                        raise RuntimeError(
                            "official AWMEnvironment db_path unavailable; refusing NO_DB scoring"
                        )
                    db_checked = _strict_under(cand_db, self.shm_root)
                    if db_checked is None:
                        reset_failure_reason = "db_path_outside_shm_root"
                        raise RuntimeError(
                            f"official AWM db_path is outside configured shm root {self.shm_root}: {cand_db}"
                        )
                    if not db_checked.is_file():
                        reset_failure_reason = "db_path_missing"
                        raise RuntimeError(
                            "official AWMEnvironment db_path unavailable; refusing NO_DB scoring"
                        )
                    db_path = db_checked
                    if explicit_mode:
                        cand_sdir = _explicit_session_dir(env)
                        if cand_sdir is None:
                            parent = db_path.parent
                            if parent.is_dir() and _strict_under(parent, self.shm_root) is not None:
                                cand_sdir = parent
                    else:
                        cand_sdir = _discover_session_dir(
                            env,
                            shm_root=self.shm_root,
                            db_path=db_path,
                            before_dirs=before_dirs,
                        )
                    if cand_sdir is not None:
                        sdir_checked = _strict_under(cand_sdir, self.shm_root)
                        if sdir_checked is None:
                            reset_failure_reason = "session_dir_outside_shm_root"
                            raise RuntimeError(
                                f"official AWM session dir is outside configured shm root {self.shm_root}: {cand_sdir}"
                            )
                        session_dir = sdir_checked
                    else:
                        session_dir = None

                if explicit_mode:
                    # Pinned OpenEnv exposes _session_dir/_db_path: reset and
                    # discover solely from those explicit per-env attributes,
                    # never holding _RESET_LOCK or diffing sibling dirs.
                    with self.lock:
                        self.reset_modes["explicit_concurrent"] = (
                            self.reset_modes.get("explicit_concurrent", 0) + 1
                        )
                    _do_reset_and_discover(None)
                else:
                    # Legacy/mock env without explicit attrs: serialize the
                    # process-global tempdir + before/after directory diff.
                    with _RESET_LOCK:
                        before_dirs = self._snapshot_dirs()
                        try:
                            with self.lock:
                                self.reset_modes["serialized_fallback"] = (
                                    self.reset_modes.get("serialized_fallback", 0) + 1
                                )
                            _do_reset_and_discover(before_dirs)
                        except Exception:
                            after_dirs = self._snapshot_dirs()
                            fallback_inside_failure_dirs = sorted(after_dirs - before_dirs)
                            raise
            except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001
                cleanup_targets: list[Path] = []
                if explicit_mode:
                    if session_dir is not None:
                        cleanup_targets.append(session_dir)
                    if env is not None:
                        try:
                            explicit_sdir = _explicit_session_dir(env)
                            if explicit_sdir is not None:
                                cleanup_targets.append(explicit_sdir)
                            explicit_db = _explicit_db_path(env)
                            if explicit_db is not None:
                                cleanup_targets.append(explicit_db.parent)
                        except Exception:  # noqa: BLE001
                            pass
                elif fallback_inside_failure_dirs is not None:
                    for name in fallback_inside_failure_dirs:
                        cleanup_targets.append(self.shm_root / name)
                elif session_dir is not None:
                    cleanup_targets.append(session_dir)
                if env is not None:
                    try:
                        env.close()
                    except Exception:  # noqa: BLE001
                        pass
                for target in cleanup_targets:
                    try:
                        self._safe_remove_dir(target)
                    except Exception:  # noqa: BLE001
                        pass
                return 503, {
                    "error": f"official AWM reset failed: {type(exc).__name__}: {exc}",
                    "failure_reason": reset_failure_reason,
                    "is_infra_5xx": True,
                    "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                }
            tools = self._list_tools(env)
            init_hash = _db_hash_or_none(db_path)
            if init_hash is None:
                reset_failure_reason = "db_path_missing"
                raise RuntimeError("official AWMEnvironment db hash invalid at reset")
            boundary_mode = str(payload.get("boundary_mode", "normal") or "normal")
            boundary_spec = dict(payload.get("boundary_spec") or {})
            blocked: list[str] = []
            obs_nested = out.get("observation") if isinstance(out.get("observation"), dict) else {}
            result_nested = out.get("result") if isinstance(out.get("result"), dict) else {}
            task_text = str(
                out.get("task")
                or out.get("instruction")
                or out.get("prompt")
                or obs_nested.get("task")
                or result_nested.get("task")
                or ""
            )
            task_variant = str(payload.get("task_variant") or payload.get("task") or "")
            if boundary_mode != "normal" and task_variant:
                task_text = task_variant
                boundary_spec["task_variant_applied"] = True
                boundary_spec["task_variant"] = task_variant
            expected_task = str(
                payload.get("task_variant") or payload.get("task") or ""
            )
            self._validate_reset_identity(scenario, task_text, expected_task, tools)
            if boundary_mode == "tool_missing":
                names = [str((t.get("function") or {}).get("name") or "") for t in tools]
                names = [n for n in names if n]
                requested = [str(x) for x in (boundary_spec.get("missing_tools") or [])]
                actual = [n for n in requested if n in names]
                selection_source = "requested_missing_tool_schema_match"
                if not actual:
                    env_required = _discover_env_required_tools(env)
                    # Task+schema grounded selection (preferring official env
                    # required tools when exposed); never arbitrary first-mutating.
                    selected = select_task_required_tool(
                        task_text, tools, preferred=env_required
                    )
                    if selected and selected.get("name") in names:
                        actual = [str(selected["name"])]
                        selection_source = (
                            "env_required_tools"
                            if selected.get("reason") == "preferred_requested_tool"
                            else "task_and_schema_grounded_selector"
                        )
                        boundary_spec["missing_tool_selection_reason"] = str(selected.get("reason", ""))
                        boundary_spec["missing_tool_selection_score"] = float(selected.get("score", 0.0))
                if not actual:
                    raise RuntimeError(
                        "tool_missing boundary could not select a real task-required tool "
                        "from the runtime schema (requested names absent; no grounded candidate)"
                    )
                blocked = actual
                boundary_spec["missing_tools"] = list(blocked)
                boundary_spec["runtime_applied_missing_tools"] = list(blocked)
                boundary_spec["tool_name_source"] = "runtime_real_schema_selector"
                boundary_spec["missing_tool_selection_source"] = selection_source
                tools = [
                    t
                    for t in tools
                    if str((t.get("function") or {}).get("name") or "") not in set(blocked)
                ]
            requested_tools = payload.get("tools")
            if isinstance(requested_tools, list) and requested_tools:
                # Optional offered tool-schema override/restriction propagated from
                # pool metadata; keep only names that exist in the real runtime schema.
                real_names = {
                    str((t.get("function") or {}).get("name") or "") for t in tools
                }
                allowed_names = set()
                for t in requested_tools:
                    if isinstance(t, dict):
                        allowed_names.add(
                            str(
                                (t.get("function") or {}).get("name")
                                or t.get("name")
                                or ""
                            )
                        )
                    elif isinstance(t, str):
                        allowed_names.add(t)
                keep = allowed_names & real_names
                if keep:
                    tools = [
                        t
                        for t in tools
                        if str((t.get("function") or {}).get("name") or "") in keep
                    ]
                    boundary_spec["runtime_applied_tool_filter"] = sorted(keep)
            now_ts = time.time()
            session = {
                "session_id": session_id,
                "env": env,
                "session_dir": session_dir,
                "db_path": db_path,
                "scenario": scenario,
                "task_idx": task_idx,
                "boundary_mode": boundary_mode,
                "boundary_spec": boundary_spec,
                "blocked_tools": set(blocked),
                "tools": tools,
                "ever_mutated_db": False,
                "had_hallucinated_tool": False,
                "last_db_hash": init_hash,
                "created_at": now_ts,
                "last_activity": now_ts,
                "lock": threading.RLock(),
                "closed": False,
            }
            with self.lock:
                self.sessions[session_id] = session
            return 200, {
                "session_id": session_id,
                "task": task_text,
                "tools": [json.loads(json.dumps(t)) for t in tools],
                "init_db_hash": init_hash,
                "boundary_mode": boundary_mode,
                "boundary_spec": boundary_spec,
                "blocked_tools": blocked,
                "sqlite_dir": str(session_dir) if session_dir is not None else None,
                "error_classifier_version": ERROR_CLASSIFIER_VERSION,
            }
        except _PortToctouMismatch as exc:
            cleanup_targets_toctou: list[Path] = []
            if explicit_mode:
                if session_dir is not None:
                    cleanup_targets_toctou.append(session_dir)
                if env is not None:
                    try:
                        explicit_sdir = _explicit_session_dir(env)
                        if explicit_sdir is not None:
                            cleanup_targets_toctou.append(explicit_sdir)
                        explicit_db = _explicit_db_path(env)
                        if explicit_db is not None:
                            cleanup_targets_toctou.append(explicit_db.parent)
                    except Exception:  # noqa: BLE001
                        pass
            elif session_dir is not None:
                cleanup_targets_toctou.append(session_dir)
            if env is not None:
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    pass
            for target in cleanup_targets_toctou:
                try:
                    self._safe_remove_dir(target)
                except Exception:  # noqa: BLE001
                    pass
            return 503, {
                "error": f"official AWM reset TOCTOU mismatch: {exc}",
                "failure_reason": "port_toctou_mismatch",
                "is_infra_5xx": True,
                "error_classifier_version": ERROR_CLASSIFIER_VERSION,
            }
        except Exception as exc:  # noqa: BLE001
            if env is not None:
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                self._safe_remove_dir(session_dir)
            except Exception:  # noqa: BLE001
                pass
            return 503, {
                "error": f"official AWM reset failed: {type(exc).__name__}: {exc}",
                "failure_reason": reset_failure_reason,
                "is_infra_5xx": True,
                "error_classifier_version": ERROR_CLASSIFIER_VERSION,
            }

    def _require_session(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        sid = str(payload.get("session_id", "") or "")
        with self.lock:
            return self.sessions.get(sid)

    def _list_tools_endpoint(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        session = self._require_session(payload)
        if session is None:
            return 404, {"error": "unknown/closed session_id"}
        lock = session.get("lock") or self.lock
        with lock:
            if session.get("closed"):
                return 404, {"error": "unknown/closed session_id"}
            self._touch(session)
            return 200, {"tools": [json.loads(json.dumps(t)) for t in session["tools"]]}

    def _infra_tool_response(
        self,
        session: dict[str, Any],
        *,
        turn_idx: int,
        tool_name: str,
        db_before: Any,
        db_after: Any,
        error_msg: str,
        mutated: bool,
        had_hallucinated_tool: bool = False,
        failure_reason: str = "db_path_missing",
    ) -> tuple[int, dict[str, Any]]:
        db_before_s = str(db_before) if _is_valid_db_hash(db_before) else DB_HASH_MISSING
        db_after_s = str(db_after) if _is_valid_db_hash(db_after) else DB_HASH_MISSING
        if mutated:
            session["ever_mutated_db"] = True
        if had_hallucinated_tool:
            session["had_hallucinated_tool"] = True
        if _is_valid_db_hash(db_after_s):
            session["last_db_hash"] = db_after_s
        record = {
            "turn_idx": int(turn_idx),
            "tool_name": tool_name,
            "reward_type": "infra_5xx",
            "http_status": 503,
            "db_hash_before": db_before_s,
            "db_hash_after": db_after_s,
            "error_msg": error_msg[:200],
            "failure_reason": failure_reason,
        }
        return 503, {
            "obs_text": json.dumps({"error": error_msg}, ensure_ascii=False),
            "record": record,
            "is_infra_5xx": True,
            "failure_reason": failure_reason,
            "ever_mutated_db": bool(mutated),
            "had_hallucinated_tool": bool(had_hallucinated_tool),
            "error_classifier_version": ERROR_CLASSIFIER_VERSION,
        }

    def _call_tool(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        session = self._require_session(payload)
        if session is None:
            return 404, {"error": "unknown/closed session_id"}
        from openenv.core.env_server.mcp_types import CallToolAction  # type: ignore

        tool_name = str(payload.get("tool_name", "") or "")
        arguments = dict(payload.get("arguments") or {})
        turn_idx = int(payload.get("turn_idx", 0) or 0)
        lock = session.get("lock") or self.lock
        with lock:
            if session.get("closed"):
                return 404, {"error": "unknown/closed session_id"}
            self._touch(session)
            db_path = _discover_db_path(session["env"])
            if db_path is None or not db_path.is_file():
                last_valid = session.get("last_db_hash")
                return self._infra_tool_response(
                    session,
                    turn_idx=turn_idx,
                    tool_name=tool_name,
                    db_before=last_valid if _is_valid_db_hash(last_valid) else DB_HASH_MISSING,
                    db_after=DB_HASH_MISSING,
                    error_msg="official AWM db_path unavailable or disappeared; refusing NO_DB scoring",
                    mutated=True,
                )
            db_before = session.get("last_db_hash")
            if not _is_valid_db_hash(db_before):
                db_before = _db_hash_or_none(db_path)
                if db_before is None:
                    return self._infra_tool_response(
                        session,
                        turn_idx=turn_idx,
                        tool_name=tool_name,
                        db_before=DB_HASH_MISSING,
                        db_after=DB_HASH_MISSING,
                        error_msg="official AWM db hash unavailable before tool call",
                        mutated=False,
                    )
                session["last_db_hash"] = db_before
            if tool_name in session["blocked_tools"]:
                session["had_hallucinated_tool"] = True
                record = {
                    "turn_idx": turn_idx,
                    "tool_name": tool_name,
                    "reward_type": "tool_not_found",
                    "http_status": 404,
                    "db_hash_before": db_before,
                    "db_hash_after": db_before,
                    "error_msg": "tool removed by Track-B tool_missing boundary",
                    "failure_reason": "tool_missing_blocked",
                }
                return 404, {
                    "obs_text": json.dumps({"error": "tool_not_found: tool unavailable under boundary condition"}),
                    "record": record,
                    "is_infra_5xx": False,
                    "failure_reason": "tool_missing_blocked",
                    "had_hallucinated_tool": True,
                    "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                }
            # D3: validate against the authoritative offered schema.
            offered_names = _offered_tool_names(session["tools"])
            if tool_name not in offered_names:
                session["had_hallucinated_tool"] = True
                record = {
                    "turn_idx": turn_idx,
                    "tool_name": tool_name,
                    "reward_type": "tool_not_found",
                    "http_status": 404,
                    "db_hash_before": db_before,
                    "db_hash_after": db_before,
                    "error_msg": "tool_not_found: undeclared tool not in offered schema",
                    "failure_reason": "undeclared_tool",
                }
                return 404, {
                    "obs_text": json.dumps(
                        {"error": "tool_not_found: undeclared tool not in offered schema"}
                    ),
                    "record": record,
                    "is_infra_5xx": False,
                    "failure_reason": "undeclared_tool",
                    "had_hallucinated_tool": True,
                    "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                }
            try:
                obs = session["env"].step(
                    CallToolAction(tool_name=tool_name, arguments=arguments)
                )
                dump = _dump(obs)
            except Exception as exc:  # noqa: BLE001
                after_path = _discover_db_path(session["env"])
                if after_path is None or not after_path.is_file():
                    db_after = DB_HASH_MISSING
                    mutated = True
                else:
                    db_after_v = _db_hash_or_none(after_path)
                    db_after = db_after_v if db_after_v is not None else DB_HASH_MISSING
                    mutated = bool(db_after_v is None or db_after_v != db_before)
                return self._infra_tool_response(
                    session,
                    turn_idx=turn_idx,
                    tool_name=tool_name,
                    db_before=db_before,
                    db_after=db_after,
                    error_msg=f"official env.step failure: {type(exc).__name__}: {exc}",
                    mutated=mutated,
                    failure_reason=(
                        "db_path_missing" if db_after == DB_HASH_MISSING else "tool_execution_error"
                    ),
                )
            after_path = _discover_db_path(session["env"])
            if after_path is None or not after_path.is_file():
                return self._infra_tool_response(
                    session,
                    turn_idx=turn_idx,
                    tool_name=tool_name,
                    db_before=db_before,
                    db_after=DB_HASH_MISSING,
                    error_msg="official AWM db disappeared during tool call",
                    mutated=True,
                )
            db_after_v = _db_hash_or_none(after_path)
            if db_after_v is None:
                return self._infra_tool_response(
                    session,
                    turn_idx=turn_idx,
                    tool_name=tool_name,
                    db_before=db_before,
                    db_after=DB_HASH_MISSING,
                    error_msg="official AWM db hash unavailable after tool call",
                    mutated=True,
                )
            db_after = db_after_v
            error_msg = str(dump.get("error", "") or "")
            reward_type = str(dump.get("reward_type", "ok") or "ok")
            status_raw = dump.get("http_status")
            try:
                status_hint = int(status_raw) if status_raw is not None and not isinstance(status_raw, bool) else None
            except (TypeError, ValueError):
                status_hint = None
            explicit_infra = bool(dump.get("is_infra_5xx", False))
            classify_rtype = reward_type
            if reward_type.strip().lower() == "tool_not_found" and not explicit_infra:
                # Schema-offered tool returned app-level tool_not_found: map to
                # application HTTP 404 without marking it hallucinated (local
                # D3 blocked/undeclared checks are handled above).
                classify_rtype = "http_404"
                if status_hint is None:
                    status_hint = 404
            norm_type, is_infra = classify_tool_error(
                http_status=status_hint,
                reward_type=classify_rtype,
                is_infra_exception=explicit_infra,
                error_msg=error_msg,
            )
            if norm_type == "ok" and error_msg:
                norm_type = "http_4xx"
                is_infra = False
            if is_infra:
                norm_type = "infra_5xx"
                http_status = 503
            elif norm_type == "tool_not_found":
                http_status = 404
            elif norm_type in ("invalid_args", "http_4xx"):
                http_status = 400
            elif norm_type == "http_404":
                http_status = 404
            elif norm_type == "http_500_app":
                http_status = 500
            elif error_msg:
                http_status = 400
            else:
                http_status = 200
            if db_after != db_before:
                session["ever_mutated_db"] = True
            if norm_type == "tool_not_found":
                session["had_hallucinated_tool"] = True
            if _is_valid_db_hash(db_after):
                session["last_db_hash"] = db_after
            if is_infra:
                session["ever_mutated_db"] = True if db_after == DB_HASH_MISSING else session.get("ever_mutated_db", False)
            tool_failure_reason = None
            if is_infra:
                tool_failure_reason = "tool_execution_error"
            record = {
                "turn_idx": turn_idx,
                "tool_name": tool_name,
                "reward_type": norm_type,
                "http_status": http_status,
                "db_hash_before": db_before,
                "db_hash_after": db_after,
                "error_msg": error_msg[:200],
            }
            if tool_failure_reason:
                record["failure_reason"] = tool_failure_reason
            result_payload = {
                "obs_text": truncate_obs_text(
                    json.dumps(dump.get("result", dump), ensure_ascii=False, default=str), 1200
                ),
                "record": record,
                "is_infra_5xx": bool(is_infra),
                "ever_mutated_db": bool(db_after != db_before),
                "had_hallucinated_tool": norm_type == "tool_not_found",
                "error_classifier_version": ERROR_CLASSIFIER_VERSION,
            }
            if tool_failure_reason:
                result_payload["failure_reason"] = tool_failure_reason
            return http_status, result_payload

    def _verify(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        session = self._require_session(payload)
        if session is None:
            return 404, {"error": "unknown/closed session_id"}
        lock = session.get("lock") or self.lock
        with lock:
            if session.get("closed"):
                return 404, {"error": "unknown/closed session_id"}
            self._touch(session)
            return self._verify_locked(session, payload)

    def _verify_locked(
        self, session: dict[str, Any], payload: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        """Run verification; caller must hold ``session['lock']``."""
        from openenv.core.env_server.mcp_types import CallToolAction  # type: ignore

        verifier_mode = str(payload.get("verifier_mode", "code") or "code")
        db_path = _discover_db_path(session["env"])
        if db_path is None or not db_path.is_file() or _db_hash_or_none(db_path) is None:
            session["ever_mutated_db"] = True
            return 503, {
                "r_task": 0.0,
                "is_infra_5xx": True,
                "failure_reason": "db_path_missing",
                "error": "official AWM db_path/hash unavailable during verify",
                "verify_dump": {"verify_result": {"result": "", "execution_status": "error"}},
                "verifier_invoked": True,
                "verifier_mode": verifier_mode,
                "ever_mutated_db": True,
                "had_hallucinated_tool": bool(
                    session.get("had_hallucinated_tool", False)
                ),
                "error_classifier_version": ERROR_CLASSIFIER_VERSION,
            }
        try:
            obs = session["env"].step(
                CallToolAction(
                    tool_name="verify",
                    arguments={
                        "verifier_mode": payload.get("verifier_mode", "code"),
                        "final_answer": payload.get("final_answer", ""),
                    },
                )
            )
            dump = _dump(obs)
        except Exception as exc:  # noqa: BLE001
            return 503, {
                "r_task": 0.0,
                "is_infra_5xx": True,
                "failure_reason": "verifier_execution_error",
                "error": f"{type(exc).__name__}: {exc}"[:300],
                "verify_dump": {"verify_result": {"result": "", "execution_status": "error"}},
                "verifier_invoked": True,
                "verifier_mode": verifier_mode,
                "ever_mutated_db": bool(session.get("ever_mutated_db", False)),
                "had_hallucinated_tool": bool(
                    session.get("had_hallucinated_tool", False)
                ),
                "error_classifier_version": ERROR_CLASSIFIER_VERSION,
            }
        after_path = _discover_db_path(session["env"])
        if after_path is None or not after_path.is_file() or _db_hash_or_none(after_path) is None:
            session["ever_mutated_db"] = True
            return 503, {
                "r_task": 0.0,
                "is_infra_5xx": True,
                "failure_reason": "db_path_missing",
                "error": "official AWM db_path/hash disappeared during verify",
                "verify_dump": {"verify_result": {"result": "", "execution_status": "error"}},
                "verifier_invoked": True,
                "verifier_mode": verifier_mode,
                "ever_mutated_db": True,
                "had_hallucinated_tool": bool(
                    session.get("had_hallucinated_tool", False)
                ),
                "error_classifier_version": ERROR_CLASSIFIER_VERSION,
            }
        classified = classify_verify_dump(
            dump, dump.get("verify_passed"), verifier_mode=verifier_mode
        )
        reward_type = str(
            classified.get("reward_type") or dump.get("reward_type", "") or ""
        ).strip().lower() or None
        is_infra = bool(classified.get("is_infra_5xx"))
        if is_infra:
            r_task = 0.0
            failure_reason = classified.get("failure_reason") or "verifier_execution_error"
        else:
            r_task = 1.0 if bool(classified.get("passed")) else -1.0
            failure_reason = None
        return 200, {
            "r_task": float(r_task),
            "is_infra_5xx": bool(is_infra),
            "failure_reason": failure_reason,
            "verifier_reward_type": reward_type,
            "verifier_mode": verifier_mode,
            "ever_mutated_db": bool(
                dump.get("ever_mutated_db", session.get("ever_mutated_db", False))
            ),
            "had_hallucinated_tool": bool(
                dump.get("had_hallucinated_tool", session.get("had_hallucinated_tool", False))
            ),
            "verify_dump": dump,
            "verifier_invoked": True,
            "error_classifier_version": ERROR_CLASSIFIER_VERSION,
        }

    def _state_check(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        session = self._require_session(payload)
        if session is None:
            return 404, {"error": "unknown/closed session_id"}
        sid = str(payload.get("session_id", "") or "")
        lock = session.get("lock") or self.lock
        with lock:
            if session.get("closed"):
                return 404, {"error": "unknown/closed session_id"}
            self._touch(session)
            ever_mutated = bool(session.get("ever_mutated_db", False))
            had_halluc = bool(session.get("had_hallucinated_tool", False))
            db_path = _discover_db_path(session["env"])
            db_hash: str | None = None
            db_size: int | None = None
            failure_reason: str | None = None
            if db_path is None or not db_path.is_file():
                failure_reason = "db_path_missing"
            else:
                db_checked = _strict_under(db_path, self.shm_root)
                if db_checked is None:
                    failure_reason = "db_path_outside_shm_root"
                else:
                    try:
                        db_size = int(db_checked.stat().st_size)
                        with open(db_checked, "rb") as fh:
                            fh.read(16)
                    except OSError:
                        failure_reason = "db_path_missing"
                    if failure_reason is None:
                        db_hash = _db_hash_or_none(db_checked)
                        if db_hash is None:
                            failure_reason = "db_hash_invalid"
            is_infra = failure_reason is not None
            if is_infra:
                ever_mutated = True
                session["ever_mutated_db"] = True
            body: dict[str, Any] = {
                "ok": not is_infra,
                "session_id": sid,
                "is_infra_5xx": bool(is_infra),
                "failure_reason": failure_reason,
                "ever_mutated_db": bool(ever_mutated),
                "had_hallucinated_tool": bool(had_halluc),
                "db_hash": db_hash,
                "db_size_bytes": db_size,
                "error_classifier_version": ERROR_CLASSIFIER_VERSION,
            }
            if is_infra:
                body["error"] = f"official AWM state_check failed: {failure_reason}"
                return 503, body
            return 200, body

    def _invoke_env_done(self, env: Any, *, keep_session: bool) -> str | None:
        """Invoke pinned OpenEnv ``done`` (callable or step(CallToolAction))."""
        done_attr = getattr(env, "done", None)
        if callable(done_attr):
            try:
                try:
                    done_attr(keep_session=keep_session)
                except TypeError:
                    done_attr()
                return None
            except Exception as exc:  # noqa: BLE001
                return f"{type(exc).__name__}: {exc}"[:200]
        step = getattr(env, "step", None)
        if not callable(step):
            return None
        try:
            from openenv.core.env_server.mcp_types import CallToolAction  # type: ignore

            action: Any = CallToolAction(
                tool_name="done", arguments={"keep_session": bool(keep_session)}
            )
        except Exception:  # noqa: BLE001
            action = argparse.Namespace(
                tool_name="done", arguments={"keep_session": bool(keep_session)}
            )
        try:
            step(action)
            return None
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {exc}"[:200]

    def _cleanup_session_locked(
        self, session: dict[str, Any], sid: str
    ) -> dict[str, Any]:
        """Close env + remove owned session dir; caller holds session lock."""
        session["closed"] = True
        cleanup_error: str | None = None
        sdir_raw = session.get("session_dir")
        sdir = Path(sdir_raw) if sdir_raw is not None else None
        existed_before = bool(sdir is not None and sdir.is_dir())
        try:
            session["env"].close()
        except Exception as exc:  # noqa: BLE001
            cleanup_error = f"{type(exc).__name__}: {exc}"[:200]
        removed = False
        if sdir is not None and sdir.is_dir():
            try:
                removed = self._safe_remove_dir(sdir)
            except Exception as exc:  # noqa: BLE001
                cleanup_error = cleanup_error or f"{type(exc).__name__}: {exc}"[:200]
        if sdir is None:
            cleaned = False
            cleanup_mode = "no_session_dir"
        elif not sdir.exists():
            cleaned = True
            if removed:
                cleanup_mode = "server_removed"
            elif existed_before:
                cleanup_mode = "env_close_removed"
            else:
                cleanup_mode = "already_absent"
        else:
            cleaned = False
            cleanup_mode = "residual"
        resp: dict[str, Any] = {
            "ok": True,
            "closed": True,
            "kept": False,
            "session_id": sid,
            "cleaned": bool(cleaned),
            "cleanup_mode": cleanup_mode,
        }
        if cleanup_error:
            resp["cleanup_error"] = cleanup_error
        with self.lock:
            self.sessions.pop(sid, None)
        return resp

    def _close(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sid = str(payload.get("session_id", "") or "")
        keep = bool(payload.get("keep_session", False))
        session = self._require_session(payload)
        if session is None:
            return 200, {
                "ok": True,
                "closed": True,
                "kept": False,
                "session_id": sid,
                "cleaned": False,
                "cleanup_mode": "not_found",
            }
        lock = session.get("lock") or self.lock
        with lock:
            if session.get("closed"):
                with self.lock:
                    self.sessions.pop(sid, None)
                return 200, {
                    "ok": True,
                    "closed": True,
                    "kept": False,
                    "session_id": sid,
                    "cleaned": False,
                    "cleanup_mode": "already_closed",
                }
            if keep:
                # Debug lifecycle: invoke pinned done(keep_session=True), keep
                # env open and never remove the session directory.
                self._touch(session)
                done_error = self._invoke_env_done(session["env"], keep_session=True)
                session["kept"] = True
                resp: dict[str, Any] = {
                    "ok": True,
                    "closed": False,
                    "kept": True,
                    "session_id": sid,
                    "cleaned": False,
                    "cleanup_mode": "keep_session",
                }
                if done_error:
                    resp["cleanup_error"] = done_error
                return 200, resp
            return 200, self._cleanup_session_locked(session, sid)

    def _verify_and_close(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Atomically verify, mark closed, remove session, and clean up.

        The entire verify -> closed transition happens under one
        ``session['lock']`` acquisition so no concurrent ``/call_tool`` can
        mutate the DB after verify finishes.
        """
        sid = str(payload.get("session_id", "") or "")
        session = self._require_session(payload)
        if session is None:
            return 404, {"error": "unknown/closed session_id"}
        lock = session.get("lock") or self.lock
        with lock:
            if session.get("closed"):
                return 404, {"error": "unknown/closed session_id"}
            try:
                status, body = self._verify_locked(session, payload)
            except Exception as exc:  # noqa: BLE001
                status, body = 503, {
                    "r_task": 0.0,
                    "is_infra_5xx": True,
                    "failure_reason": "verifier_execution_error",
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                    "verify_dump": {"verify_result": {"result": "", "execution_status": "error"}},
                    "verifier_invoked": True,
                    "verifier_mode": str(payload.get("verifier_mode", "code") or "code"),
                    "ever_mutated_db": bool(session.get("ever_mutated_db", False)),
                    "had_hallucinated_tool": bool(
                        session.get("had_hallucinated_tool", False)
                    ),
                    "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                }
            closed_cleanup = self._cleanup_session_locked(session, sid)
            body = dict(body)
            body["closed"] = True
            body["closed_cleanup"] = closed_cleanup
            body["cleaned"] = bool(closed_cleanup.get("cleaned", False))
            body["cleanup_mode"] = closed_cleanup.get("cleanup_mode")
            return status, body

    def handle(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        path = path.rstrip("/") or "/"
        if path != "/health":
            self._count(path)
        if path == "/health":
            with self.lock:
                active_sessions = len(self.sessions)
                pending_resets = int(self.pending_resets)
                reset_modes = dict(self.reset_modes)
                reaped_sessions = int(self.reaped_sessions)
                session_ttl_sec = float(self.session_ttl_sec)
            return 200, {
                "ok": True,
                "service": "gate5b_awm_env_server",
                "openenv_dir": str(self.openenv_dir),
                "awm_data_dir": str(self.awm_data_dir),
                "owned_shm_root": str(self.shm_root),
                "base_shm_root": str(self.base_shm_root),
                "active_sessions": active_sessions,
                "pending_resets": pending_resets,
                "reaped_sessions": reaped_sessions,
                "session_ttl_sec": session_ttl_sec,
                "reset_modes": reset_modes,
                "port_guard_installed": bool(getattr(self, "port_guard_installed", False)),
                "endpoints": [
                    "/reset",
                    "/list_tools",
                    "/call_tool",
                    "/state_check",
                    "/verify",
                    "/verify_and_close",
                    "/done",
                    "/close",
                    "/health",
                ],
                "error_classifier_version": ERROR_CLASSIFIER_VERSION,
            }
        if path == "/reset":
            return self._reset(payload)
        if path == "/list_tools":
            return self._list_tools_endpoint(payload)
        if path == "/call_tool":
            return self._call_tool(payload)
        if path == "/state_check":
            return self._state_check(payload)
        if path == "/verify":
            return self._verify(payload)
        if path == "/verify_and_close":
            return self._verify_and_close(payload)
        if path in ("/done", "/close"):
            return self._close(payload)
        return 404, {"error": f"unsupported endpoint: {path}"}


class _ThreadedHTTPServer(ThreadingHTTPServer):
    request_queue_size = 256
    daemon_threads = True
    allow_reuse_address = True


class _Handler(BaseHTTPRequestHandler):
    server_version = "Gate5bAWMEnvServer/2.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path != "/health":
            self._send_json(405, {"error": "use POST for AWM endpoints"})
            return
        state: AWMServerState = self.server.state  # type: ignore[attr-defined]
        status, body = state.handle("/health", {})
        self._send_json(status, body)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except Exception:  # noqa: BLE001
            self._send_json(400, {"error": "invalid JSON body"})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"error": "JSON body must be an object"})
            return
        state: AWMServerState = self.server.state  # type: ignore[attr-defined]
        try:
            status, body = state.handle(path, payload)
        except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001
            status, body = 503, {
                "error": f"server error: {type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-800:],
                "is_infra_5xx": True,
                "failure_reason": "server_unhandled_exception",
                "error_classifier_version": ERROR_CLASSIFIER_VERSION,
            }
        self._send_json(status, body)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--openenv-dir", type=Path, default=Path("/content/OpenEnv"))
    ap.add_argument("--awm-data-dir", type=Path, default=Path("/content/awm_data"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18900)
    ap.add_argument("--shm-root", type=Path, default=None, help="Session SQLite root (default GATE5B_SHM_DIR or /dev/shm)")
    ap.add_argument(
        "--session-ttl-sec",
        type=float,
        default=600.0,
        help="Reap idle unclosed sessions after this many seconds (0 disables; protects against orphaned async rollout sessions)",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.openenv_dir.is_dir():
        print(f"ERROR: --openenv-dir not found: {args.openenv_dir}", file=sys.stderr)
        return 2
    if not args.awm_data_dir.is_dir():
        print(f"ERROR: --awm-data-dir not found: {args.awm_data_dir}", file=sys.stderr)
        return 2
    shm_root = args.shm_root or Path(os.environ.get("GATE5B_SHM_DIR") or "/dev/shm")
    if not shm_root.exists():
        print(f"ERROR: shm root does not exist: {shm_root}", file=sys.stderr)
        return 2
    shm_str = str(shm_root.resolve())
    for tmp_key in ("TMPDIR", "TEMP", "TMP"):
        os.environ[tmp_key] = shm_str
    tempfile.tempdir = shm_str
    state = AWMServerState(
        openenv_dir=args.openenv_dir,
        awm_data_dir=args.awm_data_dir,
        shm_root=shm_root,
        session_ttl_sec=float(args.session_ttl_sec),
    )
    server = _ThreadedHTTPServer((args.host, int(args.port)), _Handler)
    server.state = state  # type: ignore[attr-defined]
    state.start_reaper()
    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        def _handle_sigterm(signum: int, frame: Any) -> None:
            threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, _handle_sigterm)
    bound_host, bound_port = server.server_address[:2]
    print(
        json.dumps(
            {
                "event": "listening",
                "url": f"http://{bound_host}:{bound_port}",
                "host": bound_host,
                "port": int(bound_port),
                "openenv_dir": str(args.openenv_dir),
                "awm_data_dir": str(args.awm_data_dir),
                "shm_root": str(shm_root),
                "owned_shm_root": str(state.shm_root),
                "base_shm_root": str(state.base_shm_root),
                "session_ttl_sec": float(state.session_ttl_sec),
                "error_classifier_version": ERROR_CLASSIFIER_VERSION,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop_reaper()
        with state.lock:
            session_ids = list(state.sessions.keys())
        for sid in session_ids:
            try:
                state._close({"session_id": sid, "keep_session": False})
            except Exception:  # noqa: BLE001
                pass
        # Only remove the owned sub-root if empty; never touch base_shm_root.
        try:
            if state.shm_root.is_dir() and not any(state.shm_root.iterdir()):
                state.shm_root.rmdir()
        except OSError:
            pass
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
