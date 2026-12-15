#!/usr/bin/env python3
"""AWM OpenEnv HTTP server for the verl multi-turn agent loop.

Wraps the official pinned ``OpenEnv@be4c714`` in-process ``AWMEnvironment``
(``agent_world_model_env``) behind the JSON HTTP protocol expected by
``gate5b.env_adapter.AWMEnvClient``:

  POST /reset  /list_tools  /call_tool  /verify  /verify_and_close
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
import contextlib
import inspect
import json
import os
import shutil
import sys
import tempfile
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b.env_adapter import compute_db_hash  # noqa: E402
from gate5b.p0_contracts import ERROR_CLASSIFIER_VERSION  # noqa: E402
from gate5b.awm_prompt import select_task_required_tool  # noqa: E402
from gate5b.reward import (  # noqa: E402
    classify_tool_error,
    classify_verify_dump,
    parse_verify_outcome,
)

def _dump(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        try:
            return dict(obj.model_dump(exclude_none=True))
        except Exception:  # noqa: BLE001
            pass
    out: dict[str, Any] = {}
    for attr in ("result", "error", "reward_type", "reward", "tools", "verify_result", "success", "http_status"):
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
        p = Path(path)
        if not p.exists():
            return None
        p.resolve().relative_to(root.resolve())
        return p
    except (OSError, TypeError, ValueError):
        return None


def _discover_session_dir(
    env: Any,
    *,
    shm_root: Path,
    db_path: Path | None,
    before_dirs: set[str],
) -> Path | None:
    """Resolve the real official AWM session directory under ``shm_root``."""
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
        candidates.append(getattr(env, attr, None))
    for holder_name in ("db_manager", "database_manager", "session", "state", "current_session"):
        holder = getattr(env, holder_name, None)
        if holder is None:
            continue
        for attr in ("session_dir", "temp_dir", "work_dir", "dir", "path"):
            candidates.append(getattr(holder, attr, None))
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
        after_dirs = {p.name for p in root.iterdir() if p.is_dir()}
    except OSError:
        after_dirs = set()
    new_openenv = sorted(
        name for name in (after_dirs - before_dirs) if name.startswith("openenv_awm_")
    )
    if new_openenv:
        return root / new_openenv[0]
    return None


def _discover_db_path(env: Any) -> Path | None:
    candidates: list[Any] = []
    for attr in ("db_path", "database_path", "sqlite_path", "_db_path", "current_db_path"):
        candidates.append(getattr(env, attr, None))
    for holder_name in ("db_manager", "database_manager", "session", "state", "current_session"):
        holder = getattr(env, holder_name, None)
        if holder is None:
            continue
        for attr in ("db_path", "database_path", "sqlite_path", "path"):
            candidates.append(getattr(holder, attr, None))
    for raw in candidates:
        if raw is None:
            continue
        try:
            p = Path(raw)
        except (TypeError, ValueError):
            continue
        if p.is_file():
            return p
    # Last-resort shallow scan of env __dict__.
    try:
        for value in vars(env).values():
            if isinstance(value, (str, os.PathLike)) and str(value).endswith((".sqlite", ".db")):
                p = Path(value)
                if p.is_file():
                    return p
    except TypeError:
        pass
    return None


class AWMServerState:
    def __init__(self, *, openenv_dir: Path, awm_data_dir: Path, shm_root: Path) -> None:
        for extra in (openenv_dir / "src", openenv_dir):
            if extra.is_dir() and str(extra) not in sys.path:
                sys.path.insert(0, str(extra))
        from agent_world_model_env.server.awm_environment import AWMEnvironment  # type: ignore
        from agent_world_model_env.server.data_loader import AWMDataLoader  # type: ignore

        self.AWMEnvironment = AWMEnvironment
        self.loader = AWMDataLoader(str(awm_data_dir))
        self.openenv_dir = openenv_dir
        self.awm_data_dir = awm_data_dir
        self.shm_root = shm_root
        self.shm_root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.sessions: dict[str, dict[str, Any]] = {}
        self.endpoint_counts: dict[str, int] = {}
        self.error_classifier_version = ERROR_CLASSIFIER_VERSION

    def _count(self, endpoint: str) -> None:
        with self.lock:
            self.endpoint_counts[endpoint] = self.endpoint_counts.get(endpoint, 0) + 1

    def _new_env(self) -> Any:
        return self.AWMEnvironment(data_loader=self.loader)

    @contextlib.contextmanager
    def _tempdir_under_shm(self):
        """Force ``tempfile``/subprocess temp dirs under shm_root during reset."""
        prev_tempdir = tempfile.tempdir
        prev_env = {k: os.environ.get(k) for k in ("TMPDIR", "TEMP", "TMP")}
        shm = str(self.shm_root.resolve())
        tempfile.tempdir = shm
        for key in prev_env:
            os.environ[key] = shm
        try:
            yield
        finally:
            tempfile.tempdir = prev_tempdir
            for key, val in prev_env.items():
                if val is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = val

    def _safe_remove_dir(self, path: Path | None) -> bool:
        if path is None:
            return False
        p = _path_under(path, self.shm_root)
        if p is None or not p.is_dir():
            return False
        try:
            p.resolve().relative_to(self.shm_root.resolve())
        except ValueError:
            return False
        if p.resolve() == self.shm_root.resolve():
            return False
        shutil.rmtree(p, ignore_errors=False)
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
        task_idx = int(payload.get("task_idx", 0) or 0)
        if not scenario:
            return 400, {"error": "reset requires scenario"}
        env: Any = None
        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        before_dirs = {p.name for p in self.shm_root.iterdir() if p.is_dir()} if self.shm_root.exists() else set()
        session_dir: Path | None = None
        try:
            with self._tempdir_under_shm():
                env = self._new_env()
                reset_kwargs: dict[str, Any] = {"scenario": scenario, "task_idx": task_idx}
                try:
                    sig = inspect.signature(env.reset)
                    if "boundary_mode" in sig.parameters:
                        reset_kwargs["boundary_mode"] = str(payload.get("boundary_mode", "normal") or "normal")
                    if "seed" in sig.parameters:
                        reset_kwargs["seed"] = int(payload.get("seed", 0) or 0)
                except (TypeError, ValueError):
                    pass
                obs = env.reset(**reset_kwargs)
                out = _dump(obs)
                if out.get("error"):
                    raise RuntimeError(str(out["error"]))
                tools = self._list_tools(env)
            boundary_mode = str(payload.get("boundary_mode", "normal") or "normal")
            boundary_spec = dict(payload.get("boundary_spec") or {})
            blocked: list[str] = []
            db_path = _discover_db_path(env)
            session_dir = _discover_session_dir(
                env,
                shm_root=self.shm_root,
                db_path=db_path,
                before_dirs=before_dirs,
            )
            if session_dir is not None and _path_under(session_dir, self.shm_root) is None:
                raise RuntimeError(
                    f"official AWM session dir is outside configured shm root {self.shm_root}: {session_dir}"
                )
            init_hash = compute_db_hash(db_path) if db_path is not None else str(out.get("init_db_hash") or "NO_DB")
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
                "created_at": __import__("time").time(),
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
        except Exception as exc:  # noqa: BLE001
            if env is not None:
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    pass
            self._safe_remove_dir(session_dir)
            try:
                after_dirs = {p.name for p in self.shm_root.iterdir() if p.is_dir()}
                for name in after_dirs - before_dirs:
                    if name.startswith("openenv_awm_"):
                        self._safe_remove_dir(self.shm_root / name)
            except OSError:
                pass
            return 500, {"error": f"official AWM reset failed: {type(exc).__name__}: {exc}"}

    def _require_session(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        sid = str(payload.get("session_id", "") or "")
        with self.lock:
            return self.sessions.get(sid)

    def _list_tools_endpoint(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        session = self._require_session(payload)
        if session is None:
            return 404, {"error": "unknown/closed session_id"}
        return 200, {"tools": [json.loads(json.dumps(t)) for t in session["tools"]]}

    def _call_tool(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        session = self._require_session(payload)
        if session is None:
            return 404, {"error": "unknown/closed session_id"}
        from openenv.core.env_server.mcp_types import CallToolAction  # type: ignore

        tool_name = str(payload.get("tool_name", "") or "")
        arguments = dict(payload.get("arguments") or {})
        turn_idx = int(payload.get("turn_idx", 0) or 0)
        if tool_name in session["blocked_tools"]:
            with self.lock:
                session["had_hallucinated_tool"] = True
            record = {
                "turn_idx": turn_idx,
                "tool_name": tool_name,
                "reward_type": "tool_not_found",
                "http_status": 404,
                "db_hash_before": session["last_db_hash"],
                "db_hash_after": session["last_db_hash"],
                "error_msg": "tool removed by Track-B tool_missing boundary",
            }
            return 404, {
                "obs_text": json.dumps({"error": "tool_not_found: tool unavailable under boundary condition"}),
                "record": record,
                "is_infra_5xx": False,
                "query": "had_hallucinated_tool=true",
            }
        db_path = _discover_db_path(session["env"])
        db_before = compute_db_hash(db_path) if db_path is not None else session["last_db_hash"]
        try:
            obs = session["env"].step(
                CallToolAction(tool_name=tool_name, arguments=arguments)
            )
            dump = _dump(obs)
        except Exception as exc:  # noqa: BLE001
            db_after = compute_db_hash(db_path) if db_path is not None else db_before
            record = {
                "turn_idx": turn_idx,
                "tool_name": tool_name,
                "reward_type": "infra_5xx",
                "http_status": 503,
                "db_hash_before": db_before,
                "db_hash_after": db_after,
                "error_msg": f"official env.step failure: {type(exc).__name__}: {exc}"[:200],
            }
            with self.lock:
                session["last_db_hash"] = db_after
                if db_after != db_before:
                    session["ever_mutated_db"] = True
            return 503, {
                "obs_text": json.dumps({"error": record["error_msg"]}),
                "record": record,
                "is_infra_5xx": True,
            }
        db_path = _discover_db_path(session["env"]) or db_path
        db_after = compute_db_hash(db_path) if db_path is not None else str(dump.get("db_hash_after") or db_before)
        error_msg = str(dump.get("error", "") or "")
        reward_type = str(dump.get("reward_type", "ok") or "ok")
        status_raw = dump.get("http_status")
        try:
            status_hint = int(status_raw) if status_raw is not None and not isinstance(status_raw, bool) else None
        except (TypeError, ValueError):
            status_hint = None
        explicit_infra = bool(dump.get("is_infra_5xx", False))
        norm_type, is_infra = classify_tool_error(
            http_status=status_hint,
            reward_type=reward_type,
            is_infra_exception=explicit_infra,
            error_msg=error_msg,
        )
        if norm_type == "tool_not_found":
            http_status = 404
        elif norm_type in ("invalid_args", "http_4xx"):
            http_status = 400
        elif norm_type == "http_404":
            http_status = 404
        elif norm_type == "http_500_app":
            http_status = 500
        elif is_infra:
            http_status = 503
        elif error_msg:
            http_status = 400
        else:
            http_status = 200
        with self.lock:
            if db_after != db_before:
                session["ever_mutated_db"] = True
            if norm_type == "tool_not_found":
                session["had_hallucinated_tool"] = True
            session["last_db_hash"] = db_after
        record = {
            "turn_idx": turn_idx,
            "tool_name": tool_name,
            "reward_type": norm_type,
            "http_status": http_status,
            "db_hash_before": db_before,
            "db_hash_after": db_after,
            "error_msg": error_msg[:200],
        }
        result_payload = {
            "obs_text": json.dumps(dump.get("result", dump), ensure_ascii=False, default=str)[:1200],
            "record": record,
            "is_infra_5xx": bool(is_infra),
            "ever_mutated_db": bool(db_after != db_before),
            "had_hallucinated_tool": norm_type == "tool_not_found",
            "error_classifier_version": ERROR_CLASSIFIER_VERSION,
        }
        return http_status, result_payload

    def _verify(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        session = self._require_session(payload)
        if session is None:
            return 404, {"error": "unknown/closed session_id"}
        from openenv.core.env_server.mcp_types import CallToolAction  # type: ignore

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
            }
        vr = dump.get("verify_result") if isinstance(dump.get("verify_result"), dict) else {}
        parsed = parse_verify_outcome(vr if vr else dump, dump.get("verify_passed"))
        classified = classify_verify_dump(dump, dump.get("verify_passed"))
        is_infra = bool(classified.get("is_infra_5xx")) or bool(parsed.get("verifier_error"))
        reward_type = str(dump.get("reward_type", "") or "").strip().lower() or None
        if is_infra:
            r_task = 0.0
        elif parsed.get("recognized") and parsed.get("passed") is not None:
            r_task = 1.0 if parsed["passed"] else -1.0
        else:
            reward = dump.get("reward")
            try:
                reward_v = float(reward) if reward is not None else None
            except (TypeError, ValueError):
                reward_v = None
            if reward_v is not None and reward_v >= 0.99:
                r_task = 1.0
            elif str(dump.get("reward_type", "")).lower() in {"complete", "success", "passed", "ok"}:
                r_task = 1.0
            else:
                r_task = -1.0
        failure_reason = "verifier_execution_error" if is_infra else None
        return 200, {
            "r_task": float(r_task),
            "is_infra_5xx": bool(is_infra),
            "failure_reason": failure_reason,
            "verifier_reward_type": reward_type,
            "ever_mutated_db": bool(dump.get("ever_mutated_db", session["ever_mutated_db"])),
            "had_hallucinated_tool": bool(dump.get("had_hallucinated_tool", session["had_hallucinated_tool"])),
            "verify_dump": dump,
            "verifier_invoked": True,
            "error_classifier_version": ERROR_CLASSIFIER_VERSION,
        }

    def _close(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sid = str(payload.get("session_id", "") or "")
        keep = bool(payload.get("keep_session", False))
        with self.lock:
            session = self.sessions.pop(sid, None)
        if session is None:
            return 200, {"ok": True, "closed": True, "session_id": sid, "cleaned": False}
        cleaned = False
        try:
            if not keep:
                try:
                    session["env"].close()
                except Exception:  # noqa: BLE001
                    pass
                sdir_raw = session.get("session_dir")
                sdir = Path(sdir_raw) if sdir_raw is not None else None
                cleaned = self._safe_remove_dir(sdir) or cleaned
                db_raw = session.get("db_path")
                if db_raw is not None:
                    dbp = Path(db_raw)
                    if dbp.parent != sdir:
                        cleaned = self._safe_remove_dir(dbp.parent) or cleaned
        finally:
            if keep:
                pass
        return 200, {"ok": True, "closed": True, "session_id": sid, "cleaned": cleaned}

    def handle(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        path = path.rstrip("/") or "/"
        if path != "/health":
            self._count(path)
        if path == "/health":
            return 200, {
                "ok": True,
                "service": "gate5b_awm_env_server",
                "openenv_dir": str(self.openenv_dir),
                "awm_data_dir": str(self.awm_data_dir),
                "active_sessions": len(self.sessions),
                "endpoints": [
                    "/reset",
                    "/list_tools",
                    "/call_tool",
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
        if path == "/verify":
            return self._verify(payload)
        if path == "/verify_and_close":
            status, body = self._verify(payload)
            sid = str(payload.get("session_id", "") or "")
            if sid and sid in self.sessions:
                _, close_body = self._close({"session_id": sid, "keep_session": False})
                body = dict(body)
                body["closed"] = True
                body["closed_cleanup"] = close_body
            return status, body
        if path in ("/done", "/close"):
            return self._close(payload)
        return 404, {"error": f"unsupported endpoint: {path}"}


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
        except Exception as exc:  # noqa: BLE001
            status, body = 500, {
                "error": f"server error: {type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-800:],
            }
        self._send_json(status, body)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--openenv-dir", type=Path, default=Path("/content/OpenEnv"))
    ap.add_argument("--awm-data-dir", type=Path, default=Path("/content/awm_data"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18900)
    ap.add_argument("--shm-root", type=Path, default=None, help="Session SQLite root (default GATE5B_SHM_DIR or /dev/shm)")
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
    )
    server = ThreadingHTTPServer((args.host, int(args.port)), _Handler)
    server.state = state  # type: ignore[attr-defined]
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
        for sid, session in list(state.sessions.items()):
            try:
                state._close({"session_id": sid, "keep_session": False})
            except Exception:  # noqa: BLE001
                pass
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
