"""AWM OpenEnv adapter skeleton with mandatory /dev/shm isolation and frozen data checks."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import re
import socket
import threading
import time
import urllib.error
from pathlib import Path
from typing import Any

from .gvpo_taca import TrajectoryRecord
from .tool_env import truncate_obs_text
from .p0_contracts import (
    ShmLeakError,
    get_shm_root,
    make_shm_session_dir,
    remove_shm_session_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_DIR = REPO_ROOT / "data" / "frozen"
EXPECTED_SHA256_PATH = FROZEN_DIR / "EXPECTED_SHA256.txt"

DB_HASH_MISSING = "DB_MISSING"
_OFFICIAL_ENV_LOCK = threading.RLock()
_OFFICIAL_TOOL_HTTP_ERROR_RE = re.compile(r"Error calling \S+\. Status code: (\d+)\.")


def _parse_official_tool_http_status(error_msg: Any) -> int | None:
    """Extract status only from pinned OpenEnv's official tool error text."""
    if not isinstance(error_msg, str):
        return None
    match = _OFFICIAL_TOOL_HTTP_ERROR_RE.search(error_msg)
    if not match:
        return None
    try:
        status = int(match.group(1))
    except (TypeError, ValueError):
        return None
    return status if 100 <= status <= 599 else None



def _is_valid_db_hash(value: Any) -> bool:
    """Reject missing/sentinel DB hashes; scoring never uses NO_DB fallbacks."""
    if value is None or isinstance(value, bool):
        return False
    text = str(value).strip()
    if not text:
        return False
    return text.upper() not in {"NO_DB", DB_HASH_MISSING, "NONE", "NULL"}


def _offered_tool_names(tools: Any) -> set[str]:
    names: set[str] = set()
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else {}
        name = str(fn.get("name") or t.get("name") or "" or "")
        if name:
            names.add(name)
    return names


def _discover_official_session_dir(
    env: Any,
    root: Path,
    db_path: Path | None,
    before_dirs: set[str] | None = None,
) -> Path | None:
    """Resolve an official env session dir under root (caller holds module lock).

    Uses explicit attrs / DB parent, then vars-under-root strings, then the
    locked before/after ``openenv_awm_*`` diff fallback.
    """
    root = root.resolve()
    if db_path is not None:
        try:
            parent = db_path.resolve().parent
            parent.relative_to(root)
            if parent != root and parent.is_dir():
                return parent
        except (OSError, ValueError):
            pass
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
        if raw is None:
            continue
        try:
            p = Path(raw)
            p.resolve().relative_to(root)
        except (OSError, TypeError, ValueError):
            continue
        if p.is_dir() and p.resolve() != root:
            return p.resolve()
    if before_dirs is None:
        return None
    try:
        after_dirs = (
            {p.name for p in root.iterdir() if p.is_dir()} if root.exists() else set()
        )
    except OSError:
        after_dirs = set()
    before = set(before_dirs)
    new_openenv = sorted(
        name for name in (after_dirs - before) if name.startswith("openenv_awm_")
    )
    if new_openenv:
        try:
            candidate = root / new_openenv[0]
            candidate.resolve().relative_to(root)
            if candidate.is_dir() and candidate.resolve() != root:
                return candidate.resolve()
        except (OSError, ValueError):
            pass
    return None

# DEC-010 immutable frozen-data quarantine (data/frozen/*.csv must never be edited).
QUARANTINED_TRAIN_TASKS: frozenset[tuple[str, int]] = frozenset(
    {
        ("personal_finance_management_1", 4),  # clean -> null_action_fp
        ("q_a_knowledge_base_1", 1),  # clean -> verifier_error
        ("social_bookmarking_1", 9),  # malformed task_text="Ident" (len=5)
    }
)
MIN_TASK_TEXT_CHARS = 20


def _row_task_idx(row: dict[str, Any]) -> int | None:
    raw = row.get("task_idx", row.get("task_id", None))
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return None


def filter_quarantined_train_rows(
    rows: list[dict[str, Any]] | Any,
    *,
    min_task_chars: int = MIN_TASK_TEXT_CHARS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split frozen train rows into ``(clean_rows, quarantined_rows)``.

    A row is quarantined when ``(scenario, task_idx)`` is in the immutable
    ``QUARANTINED_TRAIN_TASKS`` set or its task text is shorter than
    ``min_task_chars`` (malformed short text).  Input rows are never mutated.
    """
    clean: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            quarantined.append(row)
            continue
        scenario = str(row.get("scenario", ""))
        task_idx = _row_task_idx(row)
        task_text = str(row.get("task", row.get("task_text", "")) or "")
        if (scenario, task_idx) in QUARANTINED_TRAIN_TASKS or len(task_text.strip()) < int(min_task_chars):
            quarantined.append(row)
        else:
            clean.append(row)
    return clean, quarantined


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_expected_sha256(path: str | os.PathLike[str] = EXPECTED_SHA256_PATH) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"malformed EXPECTED_SHA256 line: {line!r}")
        digest, name = parts
        mapping[name] = digest.lower()
    return mapping


def assert_frozen_sha256(
    paths: list[str | os.PathLike[str]] | None = None,
    expected_path: str | os.PathLike[str] = EXPECTED_SHA256_PATH,
) -> dict[str, dict[str, Any]]:
    """Verify frozen data SHA256 against EXPECTED_SHA256.txt (read-only)."""
    expected = parse_expected_sha256(expected_path)
    if paths is None:
        targets = [FROZEN_DIR / name for name in expected]
    else:
        targets = [Path(p) for p in paths]
    result: dict[str, dict[str, Any]] = {}
    for target in targets:
        name = target.name
        if name not in expected:
            raise ValueError(f"no expected SHA256 entry for {name}")
        if not target.exists():
            raise FileNotFoundError(f"frozen file missing: {target}")
        actual = sha256_file(target)
        ok = actual == expected[name]
        result[str(target)] = {"sha256": actual, "expected": expected[name], "ok": ok}
        if not ok:
            raise ValueError(f"SHA256 mismatch for {target}: {actual} != {expected[name]}")
    return result


def load_frozen_prompts(path: str | os.PathLike[str], limit: int | None = None) -> list[dict[str, Any]]:
    """Load prompts from frozen CSV or JSONL without mutating the source."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    prompts: list[dict[str, Any]] = []
    if p.suffix.lower() == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                prompts.append(json.loads(line))
    elif p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        prompts = list(raw) if isinstance(raw, list) else [raw]
    elif p.suffix.lower() == ".csv":
        import csv

        with open(p, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                prompts.append(dict(row))
    else:
        raise ValueError(f"unsupported prompt format: {p}")
    if limit is not None:
        prompts = prompts[: int(limit)]
    return prompts


def compute_db_hash(db_path: str | os.PathLike[str] | None) -> str:
    """Deterministic SHA256 of all user tables/rows in a SQLite database."""
    if db_path is None:
        return "NO_DB"
    path = Path(db_path)
    if not path.exists():
        return "NO_DB"
    import sqlite3

    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        tables = [
            r[0]
            for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        h = hashlib.sha256()
        for tbl in tables:
            h.update(f"TABLE:{tbl}\n".encode("utf-8"))
            rows = cur.execute(f'SELECT * FROM "{tbl}"').fetchall()
            norm_rows = sorted(json.dumps(list(row), ensure_ascii=False, default=str) for row in rows)
            for nr in norm_rows:
                h.update(nr.encode("utf-8"))
                h.update(b"\n")
        return h.hexdigest()
    finally:
        conn.close()


class AWMHTTPError(RuntimeError):
    """Structured HTTP transport error preserving the real status code."""

    def __init__(
        self,
        status_code: int,
        url: str,
        detail: str = "",
        *,
        payload: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"HTTP {int(status_code)} from {url}: {detail}")
        self.status_code = int(status_code)
        self.url = str(url)
        self.detail = str(detail)
        self.payload = payload if isinstance(payload, dict) else None


def _is_transient_reset_error(exc: BaseException) -> bool:
    """Transient transport/server failures safe to retry on /reset."""
    if isinstance(exc, AWMHTTPError):
        return exc.status_code in {502, 503, 504}
    return isinstance(
        exc,
        (
            ConnectionError,
            TimeoutError,
            socket.timeout,
            http.client.HTTPException,
            urllib.error.URLError,
        ),
    )


class AWMEnvClient:
    """AWM OpenEnv/HTTP + local-mock client with mandatory /dev/shm isolation.

    Supports a live AWM OpenEnv server (``base_url`` / ``GATE5B_AWM_SERVER_URL``,
    endpoints ``/reset``, ``/call_tool``, ``/verify_and_close`` and best-effort
    ``/close``) or a pluggable ``transport(endpoint, payload) -> dict`` callback
    for 0-GPU deterministic unit tests.

    Every trajectory runs under ``try ... finally: env.close()``; SQLite session
    directories are strictly under ``shm_root`` (default ``/dev/shm`` or
    ``GATE5B_SHM_DIR``), and ``close`` is idempotent and removes owned dirs.
    """

    def __init__(
        self,
        env_name: str = "awm",
        *,
        shm_root: str | os.PathLike[str] | None = None,
        sqlite_dir: str | os.PathLike[str] | None = None,
        close_fn: Any = None,
        base_url: str | None = None,
        transport: Any = None,
        timeout: float = 120.0,
        max_obs_chars: int = 1200,
        boundary_mode: str = "normal",
        official_env: Any = None,
    ) -> None:
        self.env_name = env_name
        self.shm_root = get_shm_root(shm_root)
        if sqlite_dir is not None:
            given = Path(sqlite_dir).resolve()
            root_resolved = self.shm_root.resolve()
            try:
                given.relative_to(root_resolved)
            except ValueError as exc:
                raise ValueError(
                    f"SQLite session dir must be under shm root {root_resolved}, got {given}"
                ) from exc
            self.sqlite_dir: Path | None = given
            self._owned_dir = False
        elif transport is not None:
            # Local mock/transport sessions need a real local SQLite dir.
            self.sqlite_dir = make_shm_session_dir(
                prefix=f"gate5b_{env_name}_", shm_root=self.shm_root
            )
            self._owned_dir = True
        else:
            # Pure HTTP or in-process official_env: no local shm dir is created.
            self.sqlite_dir = None
            self._owned_dir = False
        self.db_path: Path | None = (
            self.sqlite_dir / "awm.sqlite" if self.sqlite_dir is not None else None
        )
        self._closed = False
        self._done = False
        self._server_closed = False
        self._close_fn = close_fn
        self.base_url = (
            base_url
            or os.environ.get("GATE5B_AWM_SERVER_URL")
            or "http://127.0.0.1:18900"
        ).rstrip("/")
        self.transport = transport
        self.official_env = official_env
        self._official_session_dir: Path | None = None
        self._owned_official_session_dir = False
        self._official_env_closed = False
        self._kept_session = False
        self._kept_session_dir: Path | None = None
        self.timeout = float(timeout)
        self.max_obs_chars = int(max_obs_chars)
        self.boundary_mode = boundary_mode or "normal"
        self.boundary_spec: dict[str, Any] = {}
        self.blocked_tools: set[str] = set()
        self.applied_boundary_missing_tools: list[str] = []
        self.transport_stats: dict[str, Any] = {
            "requests": 0,
            "errors": 0,
            "total_ms": 0.0,
            "max_ms": 0.0,
            "endpoints": {},
        }
        self._stats_lock = threading.Lock()

        self.session_id: str | None = None
        self.tools: list[dict[str, Any]] = []
        self.task: str = ""
        self.reset_response: dict[str, Any] | None = None
        self._reset_done = False
        self._seen_calls: set[tuple[str, str]] = set()
        self.tool_records: list[Any] = []
        self.prev_db_hash = DB_HASH_MISSING
        self.ever_mutated_db = False
        self.had_hallucinated_tool = False
        self.infra_5xx = False
        self.last_verify_failure_reason: str | None = None
        self.verify_result: dict[str, Any] | None = None
        self.verify_passed: bool | None = None
        self.last_close_response: dict[str, Any] | None = None

    def __enter__(self) -> "AWMEnvClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _close_official_env(self) -> None:
        if self.official_env is None or self._official_env_closed:
            return
        self._official_env_closed = True
        close_fn = getattr(self.official_env, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------
    def _record_transport_stat(self, endpoint: str, started: float, *, error: bool) -> None:
        elapsed_ms = round(max(0.0, (time.perf_counter() - started) * 1000.0), 3)
        key = "/" + str(endpoint or "").lstrip("/")
        with self._stats_lock:
            stats = self.transport_stats
            stats["requests"] = int(stats.get("requests", 0)) + 1
            if error:
                stats["errors"] = int(stats.get("errors", 0)) + 1
            stats["total_ms"] = round(float(stats.get("total_ms", 0.0)) + elapsed_ms, 3)
            stats["max_ms"] = round(max(float(stats.get("max_ms", 0.0)), elapsed_ms), 3)
            endpoints = stats.setdefault("endpoints", {})
            ep = endpoints.setdefault(
                key, {"requests": 0, "errors": 0, "total_ms": 0.0, "max_ms": 0.0}
            )
            ep["requests"] = int(ep.get("requests", 0)) + 1
            if error:
                ep["errors"] = int(ep.get("errors", 0)) + 1
            ep["total_ms"] = round(float(ep.get("total_ms", 0.0)) + elapsed_ms, 3)
            ep["max_ms"] = round(max(float(ep.get("max_ms", 0.0)), elapsed_ms), 3)

    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            out = self._post_raw(endpoint, payload)
        except BaseException:
            self._record_transport_stat(endpoint, started, error=True)
            raise
        self._record_transport_stat(endpoint, started, error=False)
        return out

    def _post_raw(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.transport is not None:
            return dict(self.transport(endpoint, payload))
        if self.official_env is not None:
            return self._official_env_post(endpoint, payload)
        import urllib.error
        import urllib.parse
        import urllib.request

        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        try:
            if host in {"127.0.0.1", "localhost", "::1"}:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                resp_cm = opener.open(req, timeout=self.timeout)
            else:
                resp_cm = urllib.request.urlopen(req, timeout=self.timeout)
            with resp_cm as resp:
                out = json.loads(resp.read().decode("utf-8"))
                if not isinstance(out, dict):
                    raise RuntimeError(f"non-dict response from {url}: {type(out).__name__}")
                return out
        except urllib.error.HTTPError as exc:
            detail = ""
            payload: dict[str, Any] | None = None
            try:
                raw = exc.read(65536 + 1)
                truncated = len(raw) > 65536
                detail = raw[:65536].decode("utf-8", errors="replace")
                if truncated:
                    detail += "... [truncated]"
                try:
                    parsed_body = json.loads(raw[:65536].decode("utf-8", errors="replace"))
                    if isinstance(parsed_body, dict):
                        payload = parsed_body
                except Exception:  # noqa: BLE001
                    payload = None
            except Exception:  # noqa: BLE001
                pass
            raise AWMHTTPError(int(exc.code), url, detail, payload=payload) from exc

    def _official_env_db_path(self) -> Path | None:
        """Best-effort read-only discovery of the official in-process DB path."""
        env = self.official_env
        if env is None:
            return None
        candidates: list[Any] = [
            getattr(env, "db_path", None),
            getattr(env, "database_path", None),
            getattr(env, "sqlite_path", None),
            getattr(env, "_db_path", None),
        ]
        db_manager = getattr(env, "db_manager", None)
        if db_manager is not None:
            candidates.extend(
                [
                    getattr(db_manager, "db_path", None),
                    getattr(db_manager, "database_path", None),
                    getattr(db_manager, "path", None),
                ]
            )
        for raw in candidates:
            if raw is None:
                continue
            try:
                path = Path(raw)
            except (TypeError, ValueError):
                continue
            if path.is_file():
                return path
        # Restore shallow vars scan for official env compatibility; still
        # requires a real existing SQLite file (no dump/NO_DB hash fallback).
        scan_holders: list[Any] = [env]
        if db_manager is not None:
            scan_holders.append(db_manager)
        try:
            for holder_name in ("database_manager", "session", "state", "current_session"):
                holder = getattr(env, holder_name, None)
                if holder is not None:
                    scan_holders.append(holder)
        except Exception:  # noqa: BLE001
            pass
        for holder in scan_holders:
            try:
                values = vars(holder).values()
            except TypeError:
                continue
            for value in values:
                if isinstance(value, (str, os.PathLike)) and str(value).endswith((".sqlite", ".db")):
                    try:
                        path = Path(value)
                    except (TypeError, ValueError):
                        continue
                    if path.is_file():
                        return path
        return None

    def configure_boundary(
        self,
        boundary_mode: str,
        boundary_spec: dict[str, Any] | None = None,
        *,
        blocked_tools: list[str] | None = None,
    ) -> None:
        """Apply Track-B boundary semantics to the offered tool schema.

        If the HTTP server already applied ``tool_missing`` (it returns the
        filtered tool table plus ``blocked_tools`` / ``runtime_applied_missing_tools``),
        adopt that authoritative blocked set and never select a second tool.
        Only a legacy/mock transport that returns an unfiltered schema without
        server-applied metadata falls back to deterministic local selection.
        """
        self.boundary_mode = str(boundary_mode or "normal")
        self.boundary_spec = dict(boundary_spec or {})
        self.blocked_tools = set()
        self.applied_boundary_missing_tools = []
        if self.boundary_mode != "tool_missing":
            return
        names = [
            str((t.get("function") or {}).get("name") or t.get("name") or "")
            for t in (self.tools or [])
            if isinstance(t, dict)
        ]
        names = [n for n in names if n]
        server_blocked = [str(x) for x in (blocked_tools or []) if str(x)]
        applied_raw = self.boundary_spec.get("runtime_applied_missing_tools")
        server_applied = [str(x) for x in applied_raw if str(x)] if isinstance(applied_raw, list) else []
        selector_applied = (
            str(self.boundary_spec.get("tool_name_source") or "") == "runtime_real_schema_selector"
        )
        if server_blocked:
            actual = server_blocked
            self.boundary_spec["missing_tools"] = list(actual)
            self.boundary_spec["runtime_applied_missing_tools"] = list(actual)
            self.boundary_spec.setdefault("tool_name_source", "server_runtime_applied")
        elif server_applied:
            actual = server_applied
            self.boundary_spec["missing_tools"] = list(actual)
            self.boundary_spec.setdefault("tool_name_source", "runtime_real_schema_selector")
        elif selector_applied and self.boundary_spec.get("missing_tools"):
            actual = [str(x) for x in (self.boundary_spec.get("missing_tools") or []) if str(x)]
        else:
            requested = [str(x) for x in (self.boundary_spec.get("missing_tools") or []) if str(x)]
            if requested:
                # Server-updated/requested names are authoritative; a name
                # absent from self.tools means the server already removed it.
                actual = requested
            else:
                from .awm_prompt import select_task_required_tool

                selected = select_task_required_tool(getattr(self, "task", ""), self.tools)
                actual = [str(selected["name"])] if selected and selected.get("name") in names else []
            if actual:
                self.boundary_spec["missing_tools"] = list(actual)
                self.boundary_spec["runtime_applied_missing_tools"] = list(actual)
                self.boundary_spec["tool_name_source"] = "runtime_real_schema_selector"
        self.blocked_tools = set(actual)
        self.applied_boundary_missing_tools = list(actual)
        self.tools = [
            dict(t)
            for t in (self.tools or [])
            if str(((t.get("function") or {}) if isinstance(t, dict) else {}).get("name") or "") not in self.blocked_tools
        ]

    def _official_env_post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Adapt official OpenEnv@be4c714 MCP ``AWMEnvironment`` protocol.

        Supports an injected in-process official environment exposing
        ``reset`` / ``step(CallToolAction|ListToolsAction)`` / ``close``.
        """
        env = self.official_env
        if env is None:
            raise RuntimeError("official_env is not configured")

        def _action(kind: str, **fields: Any) -> Any:
            # Use pinned OpenEnv action models when importable; fall back to a
            # plain dict for in-process fakes without the openenv package.
            try:
                from openenv.core.env_server.mcp_types import (
                    CallToolAction,
                    ListToolsAction,
                )
            except Exception:  # noqa: BLE001
                return dict(fields)
            cls = CallToolAction if kind == "CallToolAction" else ListToolsAction
            return cls(**fields)

        def _dump(obj: Any) -> dict[str, Any]:
            if isinstance(obj, dict):
                return dict(obj)
            if hasattr(obj, "model_dump"):
                return dict(obj.model_dump(exclude_none=True))
            return {k: v for k, v in vars(obj).items() if not k.startswith("_")}

        def _tool_schema(t: Any) -> dict[str, Any]:
            if isinstance(t, dict) and isinstance(t.get("function"), dict):
                fn = t["function"]
                return {
                    "type": "function",
                    "function": {
                        "name": str(fn.get("name", "") or ""),
                        "description": str(fn.get("description", "") or "")[:96],
                        "parameters": fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}},
                    },
                }
            if isinstance(t, dict):
                params = t.get("input_schema", t.get("parameters"))
                return {
                    "type": "function",
                    "function": {
                        "name": str(t.get("name", "") or ""),
                        "description": str(t.get("description", "") or "")[:96],
                        "parameters": params if isinstance(params, dict) else {"type": "object", "properties": {}},
                    },
                }
            return {
                "type": "function",
                "function": {
                    "name": str(getattr(t, "name", t)),
                    "description": (getattr(t, "description", "") or "")[:96],
                    "parameters": getattr(t, "input_schema", None) or {"type": "object", "properties": {}},
                },
            }

        if endpoint == "/reset":
            import tempfile

            root = self.shm_root.resolve()
            with _OFFICIAL_ENV_LOCK:
                before_dirs = (
                    {p.name for p in root.iterdir() if p.is_dir()} if root.exists() else set()
                )
                prev_tempdir = tempfile.tempdir
                prev_env = {k: os.environ.get(k) for k in ("TMPDIR", "TEMP", "TMP")}
                shm = str(root)
                tempfile.tempdir = shm
                for key in prev_env:
                    os.environ[key] = shm
                session_dir: Path | None = None
                try:
                    try:
                        obs = env.reset(
                            scenario=payload.get("scenario"),
                            task_idx=int(payload.get("task_idx", 0)),
                        )
                        out = _dump(obs)
                        if out.get("error"):
                            raise RuntimeError(f"official AWM reset error: {out['error']}")
                        tools_obs = "step" in dir(env) and env.step(_action("ListToolsAction")) or None
                        if tools_obs is not None:
                            td = _dump(tools_obs)
                            raw_tools = td.get("tools") or []
                            out["tools"] = [_tool_schema(t) for t in raw_tools]
                        out["session_id"] = out.get("session_id") or "official"
                        db_path = self._official_env_db_path()
                        if db_path is None or not db_path.is_file():
                            raise RuntimeError(
                                "official AWMEnvironment db_path unavailable; refusing NO_DB scoring"
                            )
                        init_hash = compute_db_hash(db_path)
                        if not _is_valid_db_hash(init_hash):
                            raise RuntimeError("official AWMEnvironment db hash invalid")
                        out["init_db_hash"] = init_hash
                        session_dir = _discover_official_session_dir(
                            env, root, db_path, before_dirs=before_dirs
                        )
                        if session_dir is not None:
                            self._official_session_dir = session_dir
                            self._owned_official_session_dir = True
                        return out
                    except Exception:
                        try:
                            tmp_db = self._official_env_db_path()
                            cleanup_dir = session_dir or _discover_official_session_dir(
                                env, root, tmp_db, before_dirs=before_dirs
                            )
                            if cleanup_dir is not None and cleanup_dir.is_dir():
                                remove_shm_session_dir(cleanup_dir)
                        except Exception:  # noqa: BLE001
                            pass
                        self._close_official_env()
                        raise
                finally:
                    tempfile.tempdir = prev_tempdir
                    for key, val in prev_env.items():
                        if val is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = val
        if endpoint == "/call_tool":
            from .reward import classify_tool_error

            db_path = self._official_env_db_path()
            if db_path is None or not db_path.is_file():
                raise RuntimeError(
                    "official AWMEnvironment db_path unavailable or missing before tool call"
                )
            db_before = compute_db_hash(db_path)
            if not _is_valid_db_hash(db_before):
                raise RuntimeError("official AWMEnvironment db hash invalid before tool call")
            try:
                obs = env.step(
                    _action(
                        "CallToolAction",
                        tool_name=str(payload.get("tool_name")),
                        arguments=dict(payload.get("arguments") or {}),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                after_path = self._official_env_db_path()
                if after_path is None or not after_path.is_file():
                    db_after = DB_HASH_MISSING
                    ever_mutated = True
                else:
                    try:
                        db_after = compute_db_hash(after_path)
                    except Exception:  # noqa: BLE001
                        db_after = DB_HASH_MISSING
                    ever_mutated = (db_before != db_after) or not _is_valid_db_hash(db_after)
                    if not _is_valid_db_hash(db_after):
                        ever_mutated = True
                return {
                    "obs_text": json.dumps(
                        {"error": f"official env.step failure: {type(exc).__name__}: {str(exc)[:160]}"},
                        ensure_ascii=False,
                    ),
                    "record": {
                        "turn_idx": int(payload.get("turn_idx", 0)),
                        "tool_name": str(payload.get("tool_name")),
                        "reward_type": "infra_5xx",
                        "http_status": 503,
                        "db_hash_before": db_before,
                        "db_hash_after": db_after,
                        "error_msg": f"official env.step failure: {type(exc).__name__}: {exc}"[:200],
                        "failure_reason": (
                            "db_path_missing"
                            if db_after == DB_HASH_MISSING
                            else "tool_execution_error"
                        ),
                    },
                    "is_infra_5xx": True,
                    "failure_reason": (
                        "db_path_missing"
                        if db_after == DB_HASH_MISSING
                        else "tool_execution_error"
                    ),
                    "ever_mutated_db": bool(ever_mutated),
                    "had_hallucinated_tool": False,
                }
            dump = _dump(obs)
            after_path = self._official_env_db_path()
            if after_path is None or not after_path.is_file():
                return {
                    "obs_text": json.dumps(
                        {"error": "official AWM db disappeared during tool call"},
                        ensure_ascii=False,
                    ),
                    "record": {
                        "turn_idx": int(payload.get("turn_idx", 0)),
                        "tool_name": str(payload.get("tool_name")),
                        "reward_type": "infra_5xx",
                        "http_status": 503,
                        "db_hash_before": db_before,
                        "db_hash_after": DB_HASH_MISSING,
                        "error_msg": "official AWM db disappeared during tool call",
                        "failure_reason": "db_path_missing",
                    },
                    "is_infra_5xx": True,
                    "failure_reason": "db_path_missing",
                    "ever_mutated_db": True,
                    "had_hallucinated_tool": False,
                }
            try:
                db_after = compute_db_hash(after_path)
            except Exception:  # noqa: BLE001
                db_after = DB_HASH_MISSING
            db_after_valid = _is_valid_db_hash(db_after)
            err = str(dump.get("error", "") or "")
            reward_type = str(dump.get("reward_type", "ok") or "ok")
            status_raw = dump.get("http_status")
            try:
                status_int = int(status_raw) if status_raw is not None and not isinstance(status_raw, bool) else None
            except (TypeError, ValueError):
                status_int = None
            explicit_infra = bool(dump.get("is_infra_5xx", False)) or not db_after_valid
            # Pinned OpenEnv reports tool HTTP status only inside the narrow
            # ``Error calling <tool>. Status code: <n>.`` server_error text.
            if (
                not explicit_infra
                and status_int in (None, 200)
                and reward_type.strip().lower() == "server_error"
            ):
                parsed_status = _parse_official_tool_http_status(err)
                if parsed_status is not None:
                    status_int = parsed_status
            norm_type, is_infra = classify_tool_error(
                http_status=status_int,
                reward_type=reward_type,
                is_infra_exception=explicit_infra,
                error_msg=err,
            )
            if norm_type == "ok" and err:
                norm_type = "http_4xx"
                is_infra = False
            # App-level tool_not_found for an offered tool is a normal 404,
            # never a hallucinated-tool signal (local D3 handles undeclared).
            if norm_type == "tool_not_found" and not is_infra:
                norm_type = "http_404"
                status_int = 404
            if is_infra or not db_after_valid:
                norm_type = "infra_5xx"
                is_infra = True
            if is_infra:
                status_int = 503
            elif norm_type == "http_500_app":
                status_int = 500
            elif norm_type == "tool_not_found":
                status_int = 404
            elif norm_type in ("invalid_args", "http_4xx"):
                status_int = 400
            elif norm_type == "http_404":
                status_int = 404
            elif err:
                status_int = 400
            else:
                status_int = 200
            obs_text_local = json.dumps(dump.get("result", dump), ensure_ascii=False, default=str)
            if self.max_obs_chars > 0:
                obs_text_local = truncate_obs_text(obs_text_local, self.max_obs_chars)
            return {
                "obs_text": obs_text_local,
                "record": {
                    "turn_idx": int(payload.get("turn_idx", 0)),
                    "tool_name": str(payload.get("tool_name")),
                    "reward_type": norm_type,
                    "http_status": status_int,
                    "db_hash_before": db_before,
                    "db_hash_after": db_after,
                    "error_msg": err[:200] if db_after_valid else (err or "db hash unavailable")[:200],
                },
                "is_infra_5xx": bool(is_infra),
                "failure_reason": "db_path_missing" if not db_after_valid else (
                    "tool_execution_error" if is_infra else None
                ),
                "ever_mutated_db": bool(db_before != db_after) or not db_after_valid,
                "had_hallucinated_tool": False,
            }
        if endpoint in ("/verify_and_close", "/verify"):
            from .reward import classify_verify_dump

            verifier_mode = str(payload.get("verifier_mode", "code") or "code")
            db_path = self._official_env_db_path()
            if db_path is None or not db_path.is_file():
                return {
                    "r_task": 0.0,
                    "is_infra_5xx": True,
                    "failure_reason": "db_path_missing",
                    "verifier_reward_type": None,
                    "ever_mutated_db": True,
                    "had_hallucinated_tool": bool(self.had_hallucinated_tool),
                    "verify_dump": {},
                    "verifier_mode": verifier_mode,
                }
            obs = env.step(
                _action(
                    "CallToolAction",
                    tool_name="verify",
                    arguments={
                        "verifier_mode": verifier_mode,
                        "final_answer": payload.get("final_answer", ""),
                    },
                )
            )
            dump = _dump(obs)
            classified = classify_verify_dump(
                dump, dump.get("verify_passed"), verifier_mode=verifier_mode
            )
            is_infra = bool(classified.get("is_infra_5xx"))
            if is_infra:
                r_task = 0.0
                failure_reason = classified.get("failure_reason") or "verifier_execution_error"
            else:
                r_task = 1.0 if bool(classified.get("passed")) else -1.0
                failure_reason = None
            return {
                "r_task": r_task,
                "is_infra_5xx": is_infra,
                "failure_reason": failure_reason,
                "verifier_reward_type": classified.get("reward_type"),
                "ever_mutated_db": bool(dump.get("ever_mutated_db", self.ever_mutated_db)),
                "had_hallucinated_tool": bool(
                    dump.get("had_hallucinated_tool", self.had_hallucinated_tool)
                ),
                "verify_dump": dump,
                "verifier_mode": verifier_mode,
            }
        if endpoint == "/state_check":
            db_path = self._official_env_db_path()
            if db_path is None or not db_path.is_file():
                return {
                    "is_infra_5xx": True,
                    "failure_reason": "db_path_missing",
                    "ever_mutated_db": True,
                    "had_hallucinated_tool": bool(self.had_hallucinated_tool),
                    "db_hash": None,
                    "db_size_bytes": None,
                }
            try:
                db_size = int(db_path.stat().st_size)
                db_hash = compute_db_hash(db_path)
            except Exception:  # noqa: BLE001
                return {
                    "is_infra_5xx": True,
                    "failure_reason": "db_unreadable",
                    "ever_mutated_db": True,
                    "had_hallucinated_tool": bool(self.had_hallucinated_tool),
                    "db_hash": None,
                    "db_size_bytes": None,
                }
            if not _is_valid_db_hash(db_hash):
                return {
                    "is_infra_5xx": True,
                    "failure_reason": "db_path_missing",
                    "ever_mutated_db": True,
                    "had_hallucinated_tool": bool(self.had_hallucinated_tool),
                    "db_hash": None,
                    "db_size_bytes": db_size,
                }
            return {
                "is_infra_5xx": False,
                "failure_reason": None,
                "ever_mutated_db": bool(self.ever_mutated_db),
                "had_hallucinated_tool": bool(self.had_hallucinated_tool),
                "db_hash": db_hash,
                "db_size_bytes": db_size,
            }
        if endpoint == "/list_tools":
            obs = env.step(_action("ListToolsAction"))
            dump = _dump(obs)
            tools = [_tool_schema(t) for t in (dump.get("tools") or [])]
            if self.blocked_tools:
                tools = [
                    t
                    for t in tools
                    if str((t.get("function") or {}).get("name") or "") not in self.blocked_tools
                ]
            return {"tools": tools}
        if endpoint in ("/close", "/done"):
            keep = bool(payload.get("keep_session", False))
            if keep:
                # Official pinned done path: preserve session dir and never close.
                done_fn = getattr(env, "done", None)
                if callable(done_fn):
                    try:
                        done_fn(keep_session=True)
                    except TypeError:
                        done_fn()
                else:
                    env.step(
                        _action(
                            "CallToolAction",
                            tool_name="done",
                            arguments={"keep_session": True},
                        )
                    )
                session_dir = self._official_session_dir
                if session_dir is None:
                    try:
                        root = self.shm_root.resolve()
                    except OSError:
                        root = self.shm_root
                    session_dir = _discover_official_session_dir(
                        env, root, self._official_env_db_path()
                    )
                    if session_dir is not None:
                        self._official_session_dir = session_dir
                        self._owned_official_session_dir = True
                if session_dir is not None:
                    self._kept_session_dir = session_dir
                self._kept_session = True
                return {
                    "ok": True,
                    "closed": False,
                    "kept": True,
                    "cleaned": False,
                    "cleanup_mode": "keep_session",
                }
            session_dir = self._official_session_dir
            if session_dir is None:
                try:
                    root = self.shm_root.resolve()
                except OSError:
                    root = self.shm_root
                session_dir = _discover_official_session_dir(
                    env, root, self._official_env_db_path()
                )
                if session_dir is not None:
                    self._official_session_dir = session_dir
                    self._owned_official_session_dir = True
            existed_before = bool(session_dir is not None and session_dir.is_dir())
            self._close_official_env()
            adapter_removed = False
            if session_dir is not None and session_dir.exists():
                try:
                    root = self.shm_root.resolve()
                    target = session_dir.resolve()
                    target.relative_to(root)
                    if target != root and target.is_dir():
                        remove_shm_session_dir(target)
                        adapter_removed = True
                except Exception:  # noqa: BLE001
                    adapter_removed = False
            self._kept_session = False
            self._kept_session_dir = None
            if session_dir is None:
                cleaned = False
                cleanup_mode = "none"
            elif not session_dir.exists():
                cleaned = True
                cleanup_mode = (
                    "env_close_removed" if (existed_before and not adapter_removed) else "adapter_removed"
                )
            else:
                cleaned = False
                cleanup_mode = "residual"
            return {
                "ok": True,
                "closed": True,
                "kept": False,
                "cleaned": bool(cleaned),
                "cleanup_mode": cleanup_mode,
            }
        raise RuntimeError(f"unsupported official_env endpoint: {endpoint}")

    # ------------------------------------------------------------------
    # Environment lifecycle and tool calls
    # ------------------------------------------------------------------
    def reset(
        self,
        scenario: str,
        task_idx: int = 0,
        boundary_mode: str = "normal",
        seed: int = 0,
        boundary_spec: dict[str, Any] | None = None,
        task_variant: str | None = None,
        task: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        task_text = task_variant if task_variant is not None else task
        payload = {
            "scenario": str(scenario),
            "task_idx": int(task_idx),
            "boundary_mode": str(boundary_mode or "normal"),
            "seed": int(seed),
            "boundary_spec": dict(boundary_spec or {}),
        }
        if task_text not in (None, ""):
            payload["task_variant"] = str(task_text)
            payload["task"] = str(task_text)
        if tools is not None:
            payload["tools"] = list(tools)
        resp: dict[str, Any] | None = None
        for attempt in range(2):
            try:
                resp = self._post("/reset", payload)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 0 and _is_transient_reset_error(exc):
                    time.sleep(0.5)
                    continue
                raise
        if resp is None:
            raise RuntimeError("AWM reset produced no response")
        if bool(resp.get("is_infra_5xx", False)):
            raise RuntimeError("AWM reset reported infra_5xx; refusing fallback scoring")
        self.reset_response = resp
        self._reset_done = True
        self._done = False
        self._server_closed = False
        self.session_id = str(resp.get("session_id") or "local")
        self.tools = list(resp.get("tools") or [])
        self.task = str(resp.get("task") or "")
        self.boundary_mode = payload["boundary_mode"]
        self.configure_boundary(
            self.boundary_mode,
            dict(resp.get("boundary_spec") or boundary_spec or {}),
            blocked_tools=resp.get("blocked_tools") if isinstance(resp.get("blocked_tools"), list) else None,
        )
        self._seen_calls = set()
        self.tool_records = []
        self.infra_5xx = bool(resp.get("is_infra_5xx", False))
        self.ever_mutated_db = bool(resp.get("ever_mutated_db", False))
        self.had_hallucinated_tool = bool(resp.get("had_hallucinated_tool", False))
        self.verify_result = None
        self.verify_passed = None
        if self.official_env is not None:
            official_db = self._official_env_db_path()
            if official_db is None or not official_db.is_file():
                raise RuntimeError(
                    "official AWMEnvironment db_path unavailable after reset; refusing NO_DB scoring"
                )
            init_hash = compute_db_hash(official_db)
            if not _is_valid_db_hash(init_hash):
                raise RuntimeError("official AWMEnvironment db hash invalid after reset")
            self.prev_db_hash = init_hash
        elif self.db_path is not None and self.db_path.exists():
            init_hash = compute_db_hash(self.db_path)
            if not _is_valid_db_hash(init_hash):
                raise RuntimeError("local AWM db hash invalid after reset")
            self.prev_db_hash = init_hash
        else:
            init_hash = resp.get("init_db_hash")
            if not _is_valid_db_hash(init_hash):
                raise RuntimeError(
                    "reset response missing valid init_db_hash; refusing NO_DB fallback scoring"
                )
            self.prev_db_hash = str(init_hash)
        return dict(resp)

    def list_tools(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        """Official OpenEnv ``list_tools()`` (OpenAI/Hermes function schemas)."""
        if self.tools and not refresh:
            return [dict(t) for t in self.tools]
        if not self._reset_done:
            raise RuntimeError("AWMEnvClient.reset() must be called before list_tools()")
        resp = self._post("/list_tools", {"session_id": self.session_id or "local"})
        self.tools = list(resp.get("tools") or self.tools or [])
        # Re-apply boundary filtering after a real /list_tools refresh.
        self.configure_boundary(self.boundary_mode, self.boundary_spec)
        return [dict(t) for t in self.tools]

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        turn_idx: int = 0,
    ) -> dict[str, Any]:
        if not self._reset_done:
            raise RuntimeError("AWMEnvClient.reset() must be called before call_tool()")
        from .reward import classify_tool_error
        from .gvpo_taca import ToolCallRecord

        if str(tool_name) in self.blocked_tools:
            self.had_hallucinated_tool = True
            record = ToolCallRecord(
                turn_idx=int(turn_idx),
                tool_name=str(tool_name),
                args_hash="blocked_boundary_tool",
                reward_type="tool_not_found",
                http_status=404,
                db_hash_before=self.prev_db_hash,
                db_hash_after=self.prev_db_hash,
                error_msg="tool intentionally removed by Track-B tool_missing boundary",
            )
            self.tool_records.append(record)
            return {
                "obs_text": json.dumps(
                    {"error": "tool_not_found: required tool is unavailable under the boundary condition"},
                    ensure_ascii=False,
                ),
                "record": record,
                "is_infra_5xx": False,
                "failure_reason": "tool_missing_blocked",
                "normalized_reward_type": "tool_not_found",
                "http_status": 404,
            }

        args = dict(arguments or {})
        args_json = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
        args_hash = hashlib.sha1(args_json.encode("utf-8")).hexdigest()[:12]

        # D3: undeclared/hallucinated tool calls are detected locally against
        # the offered schema and never forwarded to the environment.
        offered_names = _offered_tool_names(self.tools)
        if str(tool_name) not in offered_names:
            self.had_hallucinated_tool = True
            record = ToolCallRecord(
                turn_idx=int(turn_idx),
                tool_name=str(tool_name),
                args_hash=args_hash,
                reward_type="tool_not_found",
                http_status=404,
                db_hash_before=self.prev_db_hash,
                db_hash_after=self.prev_db_hash,
                error_msg="tool_not_found: undeclared tool not in offered schema",
            )
            self.tool_records.append(record)
            return {
                "obs_text": json.dumps(
                    {"error": "tool_not_found: undeclared tool not in offered schema"},
                    ensure_ascii=False,
                ),
                "record": record,
                "is_infra_5xx": False,
                "failure_reason": "undeclared_tool",
                "normalized_reward_type": "tool_not_found",
                "http_status": 404,
            }

        payload = {
            "session_id": self.session_id or "local",
            "tool_name": str(tool_name),
            "arguments": args,
            "turn_idx": int(turn_idx),
        }
        local_db = self.db_path
        db_existed_before = bool(local_db is not None and local_db.exists())
        local_before: str | None = None
        if db_existed_before and local_db is not None:
            try:
                local_before = compute_db_hash(local_db)
            except Exception:  # noqa: BLE001
                local_before = None
            if not _is_valid_db_hash(local_before):
                local_before = None
        status_hint: int | None = None
        try:
            resp = self._post("/call_tool", payload)
        except Exception as exc:  # noqa: BLE001
            status_hint = getattr(exc, "status_code", None)
            detail_payload = getattr(exc, "payload", None)
            if not isinstance(detail_payload, dict):
                detail_payload = {}
                detail_raw = getattr(exc, "detail", None)
                if isinstance(detail_raw, str) and detail_raw.strip().startswith("{"):
                    try:
                        parsed = json.loads(detail_raw)
                        if isinstance(parsed, dict):
                            detail_payload = parsed
                    except Exception:  # noqa: BLE001
                        detail_payload = {}
            detail_record = (
                detail_payload.get("record")
                if isinstance(detail_payload.get("record"), dict)
                else {}
            )
            if detail_record.get("http_status") is not None:
                try:
                    status_hint = int(detail_record["http_status"])
                except (TypeError, ValueError):
                    pass
            raw_type = str(detail_record.get("reward_type", "") or "")
            status_int_hint: int | None = None
            if status_hint is not None:
                try:
                    status_int_hint = int(status_hint)
                except (TypeError, ValueError):
                    status_int_hint = None
            if not raw_type:
                if status_int_hint == 500:
                    raw_type = "http_500_app"
                elif status_int_hint == 404:
                    raw_type = "http_404"
                elif status_int_hint is not None and 400 <= status_int_hint <= 499:
                    raw_type = "http_4xx"
                elif status_int_hint in (502, 503, 504):
                    raw_type = "infra_5xx"
                elif status_int_hint is not None:
                    raw_type = "error"
                else:
                    raw_type = "infra_5xx"
            rec_status = status_int_hint
            if rec_status is None:
                if raw_type in ("infra_5xx", "transport_timeout", "server_crash"):
                    rec_status = 503
                elif raw_type == "http_500_app":
                    rec_status = 500
                elif raw_type in ("tool_not_found", "http_404"):
                    rec_status = 404
                elif raw_type in ("invalid_args", "http_4xx"):
                    rec_status = 400
                elif detail_payload.get("is_infra_5xx"):
                    rec_status = 503
                else:
                    rec_status = 200
            resp = {
                "obs_text": detail_payload.get("obs_text")
                or json.dumps({"error": f"tool transport exception: {str(exc)[:200]}"}),
                "record": {
                    **detail_record,
                    "turn_idx": detail_record.get("turn_idx", int(turn_idx)),
                    "tool_name": detail_record.get("tool_name", str(tool_name)),
                    "reward_type": raw_type,
                    "http_status": rec_status,
                    "error_msg": str(detail_record.get("error_msg") or str(exc))[:200],
                },
                "is_infra_5xx": bool(
                    detail_payload.get("is_infra_5xx", raw_type == "infra_5xx")
                ),
                "failure_reason": detail_payload.get("failure_reason")
                or detail_record.get("failure_reason"),
                "ever_mutated_db": bool(detail_payload.get("ever_mutated_db", False)),
            }
        if not isinstance(resp, dict):
            resp = {"obs_text": str(resp), "record": {}, "is_infra_5xx": True}
        raw_rec = dict(resp.get("record") or {})
        server_infra = bool(resp.get("is_infra_5xx", False))
        status_raw = raw_rec.get("http_status", status_hint)
        try:
            status_int = (
                int(status_raw)
                if status_raw is not None and not isinstance(status_raw, bool)
                else None
            )
        except (TypeError, ValueError):
            status_int = None
        rtype = str(raw_rec.get("reward_type", "") or "")
        err_msg = str(raw_rec.get("error_msg", "") or "")
        if (
            not server_infra
            and status_int in (None, 200)
            and rtype.strip().lower() == "server_error"
        ):
            parsed_status = _parse_official_tool_http_status(err_msg)
            if parsed_status is not None:
                status_int = parsed_status
        if server_infra:
            norm_type, is_infra = classify_tool_error(
                http_status=status_int if status_int is not None else 503,
                reward_type=rtype,
                is_infra_exception=True,
                error_msg=err_msg,
            )
        else:
            norm_type, is_infra = classify_tool_error(
                http_status=status_int,
                reward_type=rtype,
                is_infra_exception=False,
                error_msg=err_msg,
            )
        if norm_type == "ok" and err_msg:
            norm_type = "http_4xx"
            is_infra = False
        # App-level tool_not_found for an offered tool is an ordinary 404, not
        # a hallucinated tool. Local D3 (undeclared/blocked) already returned.
        if norm_type == "tool_not_found" and not is_infra:
            norm_type = "http_404"
            if status_int is None or status_int == 200:
                status_int = 404
        if norm_type == "http_4xx" and status_int in (None, 200):
            status_int = 400
        if status_int is None:
            if norm_type == "infra_5xx":
                status_int = 503
            elif norm_type == "http_500_app":
                status_int = 500
            elif norm_type == "tool_not_found":
                status_int = 404
            elif norm_type in ("invalid_args", "http_4xx"):
                status_int = 400
            elif norm_type == "http_404":
                status_int = 404
            else:
                status_int = 200

        # D1: authoritative DB hash pair: prefer local before/after when both
        # local endpoints exist; otherwise use the server record pair as a
        # single source. Missing hashes or a disappeared DB fail closed.
        local_after_exists = bool(local_db is not None and local_db.exists())
        local_after: str | None = None
        if local_after_exists and local_db is not None:
            try:
                local_after = compute_db_hash(local_db)
            except Exception:  # noqa: BLE001
                local_after = None
            if not _is_valid_db_hash(local_after):
                local_after = None
        local_hash_error = (db_existed_before and local_before is None) or (
            local_after_exists and local_after is None
        )
        db_deleted = bool(db_existed_before and not local_after_exists)
        db_hash_missing = False
        db_before: str
        db_after: str
        if db_deleted or local_hash_error:
            db_hash_missing = True
            db_before = local_before if local_before is not None else str(
                raw_rec.get("db_hash_before")
                if _is_valid_db_hash(raw_rec.get("db_hash_before"))
                else DB_HASH_MISSING
            )
            db_after = DB_HASH_MISSING
        elif local_before is not None and local_after is not None:
            db_before = local_before
            db_after = local_after
        else:
            rec_before = raw_rec.get("db_hash_before")
            rec_after = raw_rec.get("db_hash_after")
            if _is_valid_db_hash(rec_before) and _is_valid_db_hash(rec_after):
                db_before = str(rec_before)
                db_after = str(rec_after)
            else:
                db_hash_missing = True
                db_before = str(rec_before) if _is_valid_db_hash(rec_before) else DB_HASH_MISSING
                db_after = str(rec_after) if _is_valid_db_hash(rec_after) else DB_HASH_MISSING
        tool_failure_reason = str(
            raw_rec.get("failure_reason") or resp.get("failure_reason") or ""
        ) or None
        if db_hash_missing:
            is_infra = True
            norm_type = "infra_5xx"
            status_int = status_int if status_int in (502, 503, 504) else 503
            tool_failure_reason = "db_path_missing"
            err_msg = err_msg or (
                "db_deleted_after_call" if db_deleted else "missing_db_hash"
            )
        elif norm_type == "tool_not_found" and not tool_failure_reason:
            tool_failure_reason = "undeclared_tool"
        elif is_infra and not tool_failure_reason:
            tool_failure_reason = "tool_execution_error"

        call_key = (str(tool_name), args_hash)
        mutated = bool(db_deleted or (db_before != db_after))
        is_dup_noop = bool(raw_rec.get("is_dup_noop", False)) or (
            call_key in self._seen_calls and not mutated and not db_hash_missing
        )
        self._seen_calls.add(call_key)
        if mutated:
            self.ever_mutated_db = True
        if norm_type == "tool_not_found":
            self.had_hallucinated_tool = True
        if is_infra:
            self.infra_5xx = True
        if _is_valid_db_hash(db_after):
            self.prev_db_hash = db_after

        record = ToolCallRecord(
            turn_idx=int(raw_rec.get("turn_idx", turn_idx) or turn_idx),
            tool_name=str(tool_name),
            args_hash=str(raw_rec.get("args_hash") or args_hash),
            reward_type=norm_type,
            http_status=status_int,
            db_hash_before=str(db_before),
            db_hash_after=str(db_after),
            is_dup_noop=is_dup_noop,
            error_msg=err_msg[:200],
        )
        self.tool_records.append(record)
        obs_text = resp.get("obs_text")
        if obs_text is None:
            obs_text = json.dumps(resp.get("obs", resp), ensure_ascii=False, default=str)
        obs_text = str(obs_text)
        if self.max_obs_chars > 0:
            obs_text = truncate_obs_text(obs_text, self.max_obs_chars)
        return {
            "obs_text": obs_text,
            "record": record,
            "is_infra_5xx": is_infra,
            "failure_reason": tool_failure_reason,
            "normalized_reward_type": norm_type,
            "http_status": status_int,
        }

    def verify(
        self,
        verifier_mode: str = "code",
        final_answer: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Official OpenEnv ``verify(verifier_mode, final_answer)`` outcome.

        Calls ``/verify_and_close`` (falling back to ``/verify``), parses the
        OpenEnv ``verify_result``/``verify_passed`` fields directly, and fails
        closed when ``r_task`` is absent (never invents -1.0).
        """
        if not self._reset_done:
            raise RuntimeError("AWMEnvClient.reset() must be called before verify()")
        payload = {
            "session_id": self.session_id or "local",
            "final_answer": str(final_answer or ""),
            "verifier_mode": str(verifier_mode or "code"),
            **{k: v for k, v in kwargs.items() if k not in ("session_id", "final_answer", "verifier_mode")},
        }
        used_verify_retry = False
        http_structured_error = False

        def _post_verify(endpoint: str) -> tuple[dict[str, Any], bool]:
            try:
                return self._post(endpoint, payload), False
            except Exception as exc:  # noqa: BLE001
                if (
                    isinstance(exc, AWMHTTPError)
                    and isinstance(exc.payload, dict)
                    and (
                        "r_task" in exc.payload
                        or exc.payload.get("is_infra_5xx")
                        or exc.payload.get("failure_reason")
                    )
                ):
                    return dict(exc.payload), True
                raise

        try:
            resp, http_structured_error = _post_verify("/verify_and_close")
        except Exception as first_exc:  # noqa: BLE001
            # One fallback only for legacy HTTP servers where /verify_and_close
            # is unsupported (404/405). Never retry 5xx/timeouts or official env.
            if (
                self.official_env is None
                and isinstance(first_exc, AWMHTTPError)
                and first_exc.status_code in (404, 405)
            ):
                used_verify_retry = True
                try:
                    resp, http_structured_error = _post_verify("/verify")
                except Exception as second_exc:  # noqa: BLE001
                    self.last_verify_failure_reason = "verify_and_close_retry"
                    raise RuntimeError(
                        f"verify failed on /verify_and_close ({first_exc}) and /verify ({second_exc})"
                    ) from second_exc
            else:
                detail = ""
                if isinstance(first_exc, AWMHTTPError) and isinstance(first_exc.payload, dict):
                    detail = str(first_exc.payload.get("failure_reason") or "")
                self.last_verify_failure_reason = detail or "verifier_execution_error"
                raise RuntimeError(f"verify failed on /verify_and_close ({first_exc})") from first_exc

        resp_failure_reason = str(resp.get("failure_reason") or "") or None
        ever_mutated = bool(resp.get("ever_mutated_db", self.ever_mutated_db))
        had_halluc = bool(resp.get("had_hallucinated_tool", self.had_hallucinated_tool))
        verify_dump = resp.get("verify_dump")
        if not isinstance(verify_dump, dict):
            verify_dump = {}
        verify_result = verify_dump.get("verify_result") if isinstance(verify_dump.get("verify_result"), dict) else None
        if not isinstance(verify_result, dict):
            verify_result = resp.get("verify_result") if isinstance(resp.get("verify_result"), dict) else verify_dump
        try:
            from .reward import classify_verify_dump

            parse_source: dict[str, Any] = dict(verify_dump) if verify_dump else {}
            if not parse_source:
                if isinstance(resp.get("verify_result"), dict):
                    parse_source["verify_result"] = dict(resp["verify_result"])
                for key in (
                    "reward_type",
                    "verify_passed",
                    "execution_status",
                    "error",
                    "is_infra_5xx",
                ):
                    if key in resp and key not in parse_source:
                        parse_source[key] = resp[key]
                if "reward_type" not in parse_source and resp.get("verifier_reward_type"):
                    parse_source["reward_type"] = resp["verifier_reward_type"]
            classified = classify_verify_dump(
                parse_source,
                resp.get("verify_passed"),
                verifier_mode=str(verifier_mode or "code"),
            )
        except Exception:  # noqa: BLE001
            classified = {
                "recognized": False,
                "passed": None,
                "verifier_error": True,
                "conflict": False,
                "unrecognized": True,
                "is_infra_5xx": True,
                "failure_reason": "verifier_execution_error",
                "reward_type": None,
            }
        is_infra = bool(resp.get("is_infra_5xx", False)) or bool(classified.get("is_infra_5xx"))
        verify_failure_reason: str | None = None
        raw_r_task = resp.get("r_task")
        r_task: float | None = None
        if raw_r_task is not None:
            if isinstance(raw_r_task, bool):
                raise RuntimeError("verify response r_task is bool; refusing invalid score")
            try:
                r_task = float(raw_r_task)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"verify response invalid r_task={raw_r_task!r}") from exc
            if not math.isfinite(r_task):
                raise RuntimeError(f"verify response non-finite r_task={raw_r_task!r}")
        if is_infra:
            self.infra_5xx = True
            r_task_out = 0.0
            verify_failure_reason = (
                resp_failure_reason
                or classified.get("failure_reason")
                or "verifier_execution_error"
            )
        elif raw_r_task is None:
            raise RuntimeError("verify response missing r_task; refusing default -1.0")
        else:
            # Cross-check explicit r_task against the unified payload parser.
            if isinstance(classified.get("passed"), bool) and r_task is not None:
                if (r_task > 0.0) != bool(classified["passed"]):
                    is_infra = True
                    self.infra_5xx = True
                    r_task_out = 0.0
                    verify_failure_reason = "verifier_payload_conflict"
                else:
                    r_task_out = r_task
            else:
                r_task_out = r_task
        verify_passed = False if is_infra else r_task_out > 0.0
        self.ever_mutated_db = ever_mutated
        self.had_hallucinated_tool = had_halluc
        result = {
            "r_task": r_task_out,
            "terminal_state_ok": bool(r_task_out > 0.0) and not is_infra,
            "verify_passed": verify_passed,
            "verify_result": verify_result if isinstance(verify_result, dict) else {},
            "verifier_invoked": True,
            "is_infra_5xx": is_infra,
            "failure_reason": verify_failure_reason,
            "verify_and_close_retry": bool(used_verify_retry),
            "http_structured_error": bool(http_structured_error),
            "verifier_reward_type": resp.get("verifier_reward_type")
            or classified.get("reward_type")
            or resp.get("reward_type"),
            "ever_mutated_db": ever_mutated,
            "had_hallucinated_tool": had_halluc,
            "verify_dump": verify_dump,
            "verifier_mode": str(resp.get("verifier_mode") or verifier_mode or "code"),
            "raw": resp,
        }
        if isinstance(resp.get("closed_cleanup"), dict):
            result["closed_cleanup"] = dict(resp["closed_cleanup"])
            self.last_close_response = dict(resp["closed_cleanup"])
        if resp.get("closed") is True:
            self._server_closed = True
        self.verify_result = result
        self.verify_passed = verify_passed
        self.last_verify_failure_reason = verify_failure_reason
        return result

    def verify_terminal(self, final_answer: str = "", verifier_mode: str = "code") -> dict[str, Any]:
        """Backward-compatible alias for :meth:`verify`."""
        return self.verify(verifier_mode=verifier_mode, final_answer=final_answer)

    def _local_state_check(self) -> dict[str, Any]:
        """Read-only local DB integrity check for transport/local-mock sessions."""
        if self.db_path is None or not self.db_path.is_file():
            return {
                "is_infra_5xx": True,
                "failure_reason": "db_path_missing",
                "ever_mutated_db": bool(self.ever_mutated_db),
                "had_hallucinated_tool": bool(self.had_hallucinated_tool),
                "db_hash": None,
                "db_size_bytes": None,
            }
        try:
            db_size = int(self.db_path.stat().st_size)
            db_hash = compute_db_hash(self.db_path)
        except Exception:  # noqa: BLE001
            return {
                "is_infra_5xx": True,
                "failure_reason": "db_unreadable",
                "ever_mutated_db": bool(self.ever_mutated_db),
                "had_hallucinated_tool": bool(self.had_hallucinated_tool),
                "db_hash": None,
                "db_size_bytes": None,
            }
        if not _is_valid_db_hash(db_hash):
            return {
                "is_infra_5xx": True,
                "failure_reason": "db_path_missing",
                "ever_mutated_db": bool(self.ever_mutated_db),
                "had_hallucinated_tool": bool(self.had_hallucinated_tool),
                "db_hash": None,
                "db_size_bytes": db_size,
            }
        return {
            "is_infra_5xx": False,
            "failure_reason": None,
            "ever_mutated_db": bool(self.ever_mutated_db),
            "had_hallucinated_tool": bool(self.had_hallucinated_tool),
            "db_hash": db_hash,
            "db_size_bytes": db_size,
        }

    def state_check(self) -> dict[str, Any]:
        """Lightweight DB/session integrity check without invoking the verifier."""
        if not self._reset_done:
            raise RuntimeError("AWMEnvClient.reset() must be called before state_check()")
        payload = {"session_id": self.session_id or "local"}
        resp: dict[str, Any] | None = None
        try:
            raw = self._post("/state_check", payload)
            if isinstance(raw, dict):
                resp = dict(raw)
        except AWMHTTPError as exc:
            if isinstance(exc.payload, dict) and (
                "is_infra_5xx" in exc.payload or "failure_reason" in exc.payload
            ):
                resp = dict(exc.payload)
            elif self.official_env is None and self.transport is not None:
                resp = self._local_state_check()
        except Exception:  # noqa: BLE001
            if self.official_env is None and self.transport is not None:
                resp = self._local_state_check()
        if resp is None:
            resp = {
                "is_infra_5xx": True,
                "failure_reason": "state_check_error",
                "ever_mutated_db": bool(self.ever_mutated_db),
                "had_hallucinated_tool": bool(self.had_hallucinated_tool),
                "db_hash": None,
                "db_size_bytes": None,
            }
        result: dict[str, Any] = {
            "is_infra_5xx": bool(resp.get("is_infra_5xx", False)),
            "failure_reason": resp.get("failure_reason") or None,
            "ever_mutated_db": bool(resp.get("ever_mutated_db", self.ever_mutated_db)),
            "had_hallucinated_tool": bool(
                resp.get("had_hallucinated_tool", self.had_hallucinated_tool)
            ),
            "db_hash": resp.get("db_hash"),
            "db_size_bytes": resp.get("db_size_bytes"),
        }
        if result["is_infra_5xx"]:
            self.infra_5xx = True
        self.ever_mutated_db = bool(self.ever_mutated_db or result["ever_mutated_db"])
        self.had_hallucinated_tool = bool(
            self.had_hallucinated_tool or result["had_hallucinated_tool"]
        )
        return result

    def _has_kept_session(self) -> bool:
        return bool(self._kept_session or self._kept_session_dir is not None)

    def done(self, keep_session: bool = False) -> dict[str, Any]:
        """Official OpenEnv ``done(keep_session=False)`` lifecycle call."""
        if self._closed and not (not keep_session and self._has_kept_session()):
            return {"ok": True, "closed": True}
        resp: dict[str, Any] = {"ok": True}
        if self._reset_done and not self._server_closed:
            try:
                resp = dict(
                    self._post(
                        "/close",
                        {"session_id": self.session_id or "local", "keep_session": bool(keep_session)},
                    )
                )
                if isinstance(resp, dict):
                    self.last_close_response = dict(resp)
                if keep_session:
                    if resp.get("closed") is not True:
                        self._kept_session = True
                else:
                    self._server_closed = True
            except Exception:  # noqa: BLE001
                resp = {"ok": False}
        self._done = True
        if not keep_session:
            self._kept_session = False
            self._kept_session_dir = None
            self.close(force=True)
        return resp

    def close(self, force: bool = False) -> None:
        if self._closed and not force:
            return
        if not force and self._has_kept_session():
            # keep_session=True retained the session/env on purpose; a plain
            # close() must not silently delete it (use close(force=True)).
            self._closed = True
            return
        self._closed = True
        self._kept_session = False
        self._kept_session_dir = None
        try:
            if self._close_fn is not None:
                try:
                    self._close_fn()
                except Exception:  # noqa: BLE001
                    pass
            if self._reset_done and not self._server_closed:
                try:
                    close_resp = self._post(
                        "/close",
                        {"session_id": self.session_id or "local", "keep_session": False},
                    )
                    if isinstance(close_resp, dict):
                        self.last_close_response = dict(close_resp)
                    self._server_closed = True
                except Exception:  # noqa: BLE001
                    pass
        finally:
            if self._owned_dir and self.sqlite_dir is not None:
                try:
                    remove_shm_session_dir(self.sqlite_dir)
                except Exception:  # noqa: BLE001
                    pass
            self._close_official_env()
            if self._owned_official_session_dir and self._official_session_dir is not None:
                try:
                    root = self.shm_root.resolve()
                    target = self._official_session_dir.resolve()
                    target.relative_to(root)
                    if target != root and target.is_dir():
                        remove_shm_session_dir(target)
                except (OSError, ValueError):
                    pass

    def rollout_trajectory(self, rollout_fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Run a rollout callback; guarantees ``env.close()`` in ``finally``."""
        try:
            return rollout_fn(self, *args, **kwargs)
        finally:
            self.close()

    def assert_clean(self) -> dict[str, Any]:
        """Only flag this client's owned dirs, never unrelated concurrent sessions."""
        leaked: list[str] = []
        if self._owned_dir and self.sqlite_dir is not None and self.sqlite_dir.exists():
            leaked.append(self.sqlite_dir.name)
        if (
            self._owned_official_session_dir
            and self._official_session_dir is not None
            and self._official_session_dir.exists()
            and not self._has_kept_session()
        ):
            leaked.append(self._official_session_dir.name)
        if leaked:
            raise ShmLeakError(
                f"/dev/shm leak: residual owned session dirs under {self.shm_root}: {sorted(leaked)}"
            )
        return {"clean": True, "residual": []}

    def record(
        self,
        *,
        prompt_id: str = "",
        traj_id: str = "",
        boundary_mode: str | None = None,
        response_len: int | None = None,
        response_mask: list[int] | None = None,
        tool_token_mask: list[int] | None = None,
        turns: list[Any] | None = None,
        ever_mutated_db: bool | None = None,
        final_answer: str = "",
        r_task: float | None = None,
        is_infra_5xx: bool | None = None,
        error_classifier_version: str | None = None,
    ) -> TrajectoryRecord:
        from .gvpo_taca import TurnSpan
        from .p0_contracts import ERROR_CLASSIFIER_VERSION

        if response_mask is None:
            response_len = int(response_len or 0)
            response_mask = [1] * response_len
        else:
            response_mask = [int(x) for x in response_mask]
            if response_len is None:
                response_len = len(response_mask)
            elif int(response_len) != len(response_mask):
                raise ValueError(
                    f"response_len={response_len} != len(response_mask)={len(response_mask)}"
                )
        if tool_token_mask is None:
            tool_token_mask = [0] * int(response_len)
        else:
            tool_token_mask = [int(x) for x in tool_token_mask]
        if len(tool_token_mask) != int(response_len):
            raise ValueError(
                f"tool_token_mask length={len(tool_token_mask)} != response_len={response_len}"
            )
        if turns is None:
            grouped: dict[int, list[Any]] = {}
            for rec in self.tool_records:
                grouped.setdefault(int(getattr(rec, "turn_idx", 0)), []).append(rec)
            turns = [
                TurnSpan(
                    turn_idx=idx,
                    start_tok=0,
                    end_tok=min(1, int(response_len)),
                    is_tool_turn=True,
                    tool_records=recs,
                )
                for idx, recs in sorted(grouped.items())
            ]
        infra_flag = self.infra_5xx if is_infra_5xx is None else bool(is_infra_5xx)
        if self.verify_result and self.verify_result.get("is_infra_5xx"):
            infra_flag = True
        if r_task is None:
            if self.verify_result is not None and "r_task" in self.verify_result:
                r_task_val = float(self.verify_result["r_task"])
            elif infra_flag:
                r_task_val = 0.0
            else:
                raise RuntimeError(
                    "AWMEnvClient.record(): verify_terminal() must run before record() for non-infra trajectories"
                )
        else:
            r_task_val = float(r_task)
        if ever_mutated_db is None:
            ever_mutated = bool(self.ever_mutated_db)
            if self.verify_result is not None:
                ever_mutated = bool(self.verify_result.get("ever_mutated_db", ever_mutated))
        else:
            ever_mutated = bool(ever_mutated_db)
        mode = boundary_mode or self.boundary_mode or "normal"
        return TrajectoryRecord(
            prompt_id=str(prompt_id),
            traj_id=str(traj_id),
            boundary_mode=str(mode),
            r_task=r_task_val,
            is_infra_5xx=infra_flag,
            response_len=int(response_len),
            response_mask=response_mask,
            tool_token_mask=tool_token_mask,
            turns=list(turns),
            ever_mutated_db=ever_mutated,
            final_answer=str(final_answer or ""),
            error_classifier_version=str(error_classifier_version or ERROR_CLASSIFIER_VERSION),
        )
