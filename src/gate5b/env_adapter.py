"""AWM OpenEnv adapter skeleton with mandatory /dev/shm isolation and frozen data checks."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
from typing import Any

from .gvpo_taca import TrajectoryRecord
from .p0_contracts import (
    assert_shm_clean,
    get_shm_root,
    list_shm_entries,
    make_shm_session_dir,
    remove_shm_session_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_DIR = REPO_ROOT / "data" / "frozen"
EXPECTED_SHA256_PATH = FROZEN_DIR / "EXPECTED_SHA256.txt"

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

    def __init__(self, status_code: int, url: str, detail: str = "") -> None:
        super().__init__(f"HTTP {int(status_code)} from {url}: {detail}")
        self.status_code = int(status_code)
        self.url = str(url)
        self.detail = str(detail)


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
        self._before = list_shm_entries(self.shm_root)
        if sqlite_dir is not None:
            given = Path(sqlite_dir).resolve()
            root_resolved = self.shm_root.resolve()
            try:
                given.relative_to(root_resolved)
            except ValueError as exc:
                raise ValueError(
                    f"SQLite session dir must be under shm root {root_resolved}, got {given}"
                ) from exc
            self.sqlite_dir = given
            self._owned_dir = False
        else:
            self.sqlite_dir = make_shm_session_dir(
                prefix=f"gate5b_{env_name}_", shm_root=self.shm_root
            )
            self._owned_dir = True
        self.db_path = self.sqlite_dir / "awm.sqlite"
        self._closed = False
        self._done = False
        self._close_fn = close_fn
        self.base_url = (base_url or os.environ.get("GATE5B_AWM_SERVER_URL") or "http://127.0.0.1:8000").rstrip("/")
        self.transport = transport
        self.official_env = official_env
        self._official_session_dir: Path | None = None
        self._owned_official_session_dir = False
        self.timeout = float(timeout)
        self.max_obs_chars = int(max_obs_chars)
        self.boundary_mode = boundary_mode or "normal"
        self.boundary_spec: dict[str, Any] = {}
        self.blocked_tools: set[str] = set()
        self.applied_boundary_missing_tools: list[str] = []

        self.session_id: str | None = None
        self.tools: list[dict[str, Any]] = []
        self.task: str = ""
        self.reset_response: dict[str, Any] | None = None
        self._reset_done = False
        self._seen_calls: set[tuple[str, str]] = set()
        self.tool_records: list[Any] = []
        self.prev_db_hash = "NO_DB"
        self.ever_mutated_db = False
        self.had_hallucinated_tool = False
        self.infra_5xx = False
        self.verify_result: dict[str, Any] | None = None
        self.verify_passed: bool | None = None

    def __enter__(self) -> "AWMEnvClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------
    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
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
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:  # noqa: BLE001
                pass
            raise AWMHTTPError(int(exc.code), url, detail) from exc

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
                mutating_hints = (
                    "update",
                    "delete",
                    "create",
                    "insert",
                    "remove",
                    "modify",
                    "set",
                    "write",
                    "add",
                    "complete",
                    "cancel",
                    "schedule",
                    "book",
                    "transfer",
                    "pay",
                )
                mutating = [n for n in names if any(h in n.lower() for h in mutating_hints)]
                pool = mutating or names
                actual = [sorted(pool)[0]] if pool else []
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
        try:
            from openenv.core.env_server.mcp_types import CallToolAction, ListToolsAction
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"official OpenEnv env_server.mcp_types unavailable: {exc}") from exc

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

            before_dirs = (
                {p.name for p in self.shm_root.iterdir() if p.is_dir()}
                if self.shm_root.exists()
                else set()
            )
            prev_tempdir = tempfile.tempdir
            prev_env = {k: os.environ.get(k) for k in ("TMPDIR", "TEMP", "TMP")}
            shm = str(self.shm_root.resolve())
            tempfile.tempdir = shm
            for key in prev_env:
                os.environ[key] = shm
            try:
                obs = env.reset(
                    scenario=payload.get("scenario"),
                    task_idx=int(payload.get("task_idx", 0)),
                )
            finally:
                tempfile.tempdir = prev_tempdir
                for key, val in prev_env.items():
                    if val is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = val
            after_dirs = (
                {p.name for p in self.shm_root.iterdir() if p.is_dir()}
                if self.shm_root.exists()
                else set()
            )
            new_openenv = sorted(
                name for name in (after_dirs - before_dirs) if name.startswith("openenv_awm_")
            )
            if new_openenv:
                self._official_session_dir = self.shm_root.resolve() / new_openenv[0]
                self._owned_official_session_dir = True
            out = _dump(obs)
            if out.get("error"):
                raise RuntimeError(f"official AWM reset error: {out['error']}")
            tools_obs = "step" in dir(env) and env.step(ListToolsAction()) or None
            if tools_obs is not None:
                td = _dump(tools_obs)
                raw_tools = td.get("tools") or []
                out["tools"] = [_tool_schema(t) for t in raw_tools]
            out["session_id"] = out.get("session_id") or "official"
            return out
        if endpoint == "/call_tool":
            from .reward import classify_tool_error

            db_path = self._official_env_db_path()
            db_before = compute_db_hash(db_path) if db_path is not None else str(payload.get("db_hash_before") or "NO_DB")
            obs = env.step(
                CallToolAction(tool_name=str(payload.get("tool_name")), arguments=dict(payload.get("arguments") or {}))
            )
            dump = _dump(obs)
            db_after = compute_db_hash(db_path) if db_path is not None else str(dump.get("db_hash_after") or db_before)
            err = str(dump.get("error", "") or "")
            reward_type = str(dump.get("reward_type", "ok") or "ok")
            status_raw = dump.get("http_status")
            try:
                status_int = int(status_raw) if status_raw is not None and not isinstance(status_raw, bool) else None
            except (TypeError, ValueError):
                status_int = None
            explicit_infra = bool(dump.get("is_infra_5xx", False))
            norm_type, is_infra = classify_tool_error(
                http_status=status_int,
                reward_type=reward_type,
                is_infra_exception=explicit_infra,
                error_msg=err,
            )
            if status_int is None:
                if is_infra:
                    status_int = 503
                elif norm_type == "http_500_app":
                    status_int = 500
                elif norm_type == "tool_not_found":
                    status_int = 404
                elif norm_type in ("invalid_args", "http_4xx", "http_404"):
                    status_int = 404 if norm_type == "http_404" else 400
                elif err:
                    status_int = 400
                else:
                    status_int = 200
            return {
                "obs_text": json.dumps(dump.get("result", dump), ensure_ascii=False, default=str)[: self.max_obs_chars],
                "record": {
                    "turn_idx": int(payload.get("turn_idx", 0)),
                    "tool_name": str(payload.get("tool_name")),
                    "reward_type": norm_type,
                    "http_status": status_int,
                    "db_hash_before": db_before,
                    "db_hash_after": db_after,
                    "error_msg": err[:200],
                },
                "is_infra_5xx": bool(is_infra),
                "ever_mutated_db": bool(db_before != db_after),
            }
        if endpoint in ("/verify_and_close", "/verify"):
            from .reward import classify_verify_dump, parse_verify_outcome

            obs = env.step(
                CallToolAction(
                    tool_name="verify",
                    arguments={
                        "verifier_mode": payload.get("verifier_mode", "code"),
                        "final_answer": payload.get("final_answer", ""),
                    },
                )
            )
            dump = _dump(obs)
            vr = dump.get("verify_result") if isinstance(dump.get("verify_result"), dict) else {}
            parsed = parse_verify_outcome(vr if vr else dump, dump.get("verify_passed"))
            classified = classify_verify_dump(dump, dump.get("verify_passed"))
            is_infra = bool(classified.get("is_infra_5xx")) or bool(parsed.get("verifier_error"))
            if is_infra:
                r_task = 0.0
            elif parsed.get("recognized") and parsed.get("passed") is not None:
                r_task = 1.0 if parsed["passed"] else -1.0
            else:
                res_str = str(vr.get("result", dump.get("reward_type", ""))).lower()
                try:
                    reward_v = float(dump.get("reward", 0.0) or 0.0)
                except (TypeError, ValueError):
                    reward_v = 0.0
                if res_str == "complete" or reward_v >= 0.99:
                    r_task = 1.0
                else:
                    r_task = -1.0
            return {
                "r_task": r_task,
                "is_infra_5xx": is_infra,
                "failure_reason": "verifier_execution_error" if is_infra else None,
                "verifier_reward_type": classified.get("reward_type"),
                "ever_mutated_db": bool(dump.get("ever_mutated_db", self.ever_mutated_db)),
                "had_hallucinated_tool": bool(
                    dump.get("had_hallucinated_tool", self.had_hallucinated_tool)
                ),
                "verify_dump": dump,
            }
        if endpoint == "/list_tools":
            obs = env.step(ListToolsAction())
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
            return {"ok": True}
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
        resp = self._post("/reset", payload)
        self.reset_response = resp
        self._reset_done = True
        self._done = False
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
        official_db = self._official_env_db_path() if self.official_env is not None else None
        if official_db is not None:
            self.prev_db_hash = compute_db_hash(official_db)
        else:
            self.prev_db_hash = (
                compute_db_hash(self.db_path)
                if self.db_path.exists()
                else str(resp.get("init_db_hash") or "NO_DB")
            )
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
                "normalized_reward_type": "tool_not_found",
                "http_status": 404,
            }

        args = dict(arguments or {})
        args_json = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
        args_hash = hashlib.sha1(args_json.encode("utf-8")).hexdigest()[:12]
        payload = {
            "session_id": self.session_id or "local",
            "tool_name": str(tool_name),
            "arguments": args,
            "turn_idx": int(turn_idx),
        }
        db_existed_before = self.db_path.exists()
        db_before = compute_db_hash(self.db_path) if db_existed_before else self.prev_db_hash
        try:
            resp = self._post("/call_tool", payload)
        except Exception as exc:  # noqa: BLE001
            status_code = getattr(exc, "status_code", None)
            detail_payload: dict[str, Any] = {}
            detail_raw = getattr(exc, "detail", None)
            if isinstance(detail_raw, str) and detail_raw.strip().startswith("{"):
                try:
                    parsed = json.loads(detail_raw)
                    if isinstance(parsed, dict):
                        detail_payload = parsed
                except Exception:  # noqa: BLE001
                    detail_payload = {}
            detail_record = detail_payload.get("record") if isinstance(detail_payload.get("record"), dict) else {}
            if detail_record.get("http_status") is not None:
                try:
                    status_code = int(detail_record["http_status"])
                except (TypeError, ValueError):
                    pass
            raw_type = str(detail_record.get("reward_type", "") or "")
            if not raw_type:
                if status_code is not None:
                    if int(status_code) == 500:
                        raw_type = "http_500_app"
                    elif int(status_code) == 404:
                        raw_type = "http_404"
                    elif 400 <= int(status_code) <= 499:
                        raw_type = "http_4xx"
                    elif int(status_code) in (502, 503, 504):
                        raw_type = "infra_5xx"
                    else:
                        raw_type = "error"
                else:
                    raw_type = "infra_5xx"
            norm_type, is_infra = classify_tool_error(
                http_status=status_code,
                reward_type=raw_type,
                is_infra_exception=bool(detail_payload.get("is_infra_5xx", raw_type == "infra_5xx")),
                error_msg=str(exc),
            )
            resp = {
                "obs_text": detail_payload.get("obs_text")
                or json.dumps({"error": f"tool transport exception: {str(exc)[:200]}"}),
                "record": {
                    "reward_type": norm_type,
                    "http_status": int(status_code) if status_code is not None else 503,
                    "error_msg": str(detail_record.get("error_msg") or str(exc))[:200],
                    **(
                        {
                            k: detail_record[k]
                            for k in ("db_hash_before", "db_hash_after", "turn_idx", "tool_name")
                            if k in detail_record
                        }
                    ),
                },
                "is_infra_5xx": bool(is_infra),
                "ever_mutated_db": bool(detail_payload.get("ever_mutated_db", False)),
            }
        if not isinstance(resp, dict):
            resp = {"obs_text": str(resp), "record": {}, "is_infra_5xx": False}
        raw_rec = dict(resp.get("record") or {})
        server_infra = bool(resp.get("is_infra_5xx", False))
        db_now_exists = self.db_path.exists()
        db_after = compute_db_hash(self.db_path) if db_now_exists else str(
            raw_rec.get("db_hash_after") or db_before
        )
        if not db_existed_before and db_before == "NO_DB" and raw_rec.get("db_hash_before"):
            db_before = str(raw_rec["db_hash_before"])
        local_db_hash_available = db_existed_before and db_now_exists

        status_raw = raw_rec.get("http_status", None)
        try:
            status_int = int(status_raw) if status_raw is not None and not isinstance(status_raw, bool) else None
        except (TypeError, ValueError):
            status_int = None
        rtype = str(raw_rec.get("reward_type", "") or "")
        if server_infra:
            norm_type, is_infra = classify_tool_error(
                http_status=status_int if status_int is not None else 503,
                reward_type=rtype,
                is_infra_exception=True,
                error_msg=str(raw_rec.get("error_msg", "") or ""),
            )
        else:
            norm_type, is_infra = classify_tool_error(
                http_status=status_int,
                reward_type=rtype,
                is_infra_exception=False,
                error_msg=str(raw_rec.get("error_msg", "") or ""),
            )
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

        call_key = (str(tool_name), args_hash)
        is_dup_noop = bool(raw_rec.get("is_dup_noop", False)) or (
            call_key in self._seen_calls and db_after == db_before
        )
        self._seen_calls.add(call_key)
        mutated = db_after != db_before
        if mutated:
            self.ever_mutated_db = True
        if norm_type == "tool_not_found":
            self.had_hallucinated_tool = True
        if is_infra:
            self.infra_5xx = True
        self.prev_db_hash = db_after

        record = ToolCallRecord(
            turn_idx=int(raw_rec.get("turn_idx", turn_idx) or turn_idx),
            tool_name=str(tool_name),
            args_hash=str(raw_rec.get("args_hash") or args_hash),
            reward_type=norm_type,
            http_status=status_int,
            db_hash_before=str(db_before if local_db_hash_available else (raw_rec.get("db_hash_before") or db_before)),
            db_hash_after=str(db_after if local_db_hash_available else (raw_rec.get("db_hash_after") or db_after)),
            is_dup_noop=is_dup_noop,
            error_msg=str(raw_rec.get("error_msg", "") or "")[:200],
        )
        self.tool_records.append(record)
        obs_text = resp.get("obs_text")
        if obs_text is None:
            obs_text = json.dumps(resp.get("obs", resp), ensure_ascii=False, default=str)
        obs_text = str(obs_text)
        if self.max_obs_chars > 0 and len(obs_text) > self.max_obs_chars:
            obs_text = obs_text[: self.max_obs_chars] + "... [truncated]"
        return {
            "obs_text": obs_text,
            "record": record,
            "is_infra_5xx": is_infra,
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
        try:
            resp = self._post("/verify_and_close", payload)
        except Exception as first_exc:  # noqa: BLE001
            try:
                resp = self._post("/verify", payload)
            except Exception as second_exc:  # noqa: BLE001
                raise RuntimeError(
                    f"verify failed on /verify_and_close ({first_exc}) and /verify ({second_exc})"
                ) from second_exc
        if "r_task" not in resp or resp.get("r_task") is None:
            raise RuntimeError("verify response missing r_task; refusing default -1.0")
        r_task = float(resp["r_task"])
        is_infra = bool(resp.get("is_infra_5xx", False))
        ever_mutated = bool(resp.get("ever_mutated_db", self.ever_mutated_db))
        had_halluc = bool(resp.get("had_hallucinated_tool", self.had_hallucinated_tool))
        verify_dump = resp.get("verify_dump", {}) or {}
        verify_result = verify_dump.get("verify_result") if isinstance(verify_dump, dict) else None
        if not isinstance(verify_result, dict):
            verify_result = resp.get("verify_result") if isinstance(resp.get("verify_result"), dict) else verify_dump
        try:
            from .reward import INFRA_VERIFIER_REWARD_TYPES, parse_verify_outcome

            parsed = parse_verify_outcome(
                verify_dump if isinstance(verify_dump, dict) and verify_dump else verify_result,
                resp.get("verify_passed"),
            )
            reward_type = str(
                resp.get("verifier_reward_type")
                or (verify_dump.get("reward_type") if isinstance(verify_dump, dict) else "")
                or resp.get("reward_type")
                or ""
            ).strip().lower()
            if parsed.get("verifier_error") or reward_type in INFRA_VERIFIER_REWARD_TYPES:
                is_infra = True
        except Exception:  # noqa: BLE001
            parsed = {"passed": bool(r_task > 0.0), "verifier_error": False, "recognized": False}
        if parsed.get("verifier_error"):
            is_infra = True
        verify_passed = (
            False
            if is_infra
            else (bool(parsed.get("passed")) if parsed.get("recognized") else bool(r_task > 0.0))
        )
        if is_infra:
            self.infra_5xx = True
        self.ever_mutated_db = ever_mutated
        self.had_hallucinated_tool = had_halluc
        result = {
            "r_task": r_task,
            "terminal_state_ok": bool(r_task > 0.0) and not is_infra,
            "verify_passed": verify_passed,
            "verify_result": verify_result if isinstance(verify_result, dict) else {},
            "verifier_invoked": True,
            "is_infra_5xx": is_infra,
            "failure_reason": "verifier_execution_error" if is_infra else None,
            "verifier_reward_type": resp.get("verifier_reward_type"),
            "ever_mutated_db": ever_mutated,
            "had_hallucinated_tool": had_halluc,
            "verify_dump": verify_dump,
            "raw": resp,
        }
        self.verify_result = result
        self.verify_passed = verify_passed
        return result

    def verify_terminal(self, final_answer: str = "", verifier_mode: str = "code") -> dict[str, Any]:
        """Backward-compatible alias for :meth:`verify`."""
        return self.verify(verifier_mode=verifier_mode, final_answer=final_answer)

    def done(self, keep_session: bool = False) -> dict[str, Any]:
        """Official OpenEnv ``done(keep_session=False)`` lifecycle call."""
        if self._closed:
            return {"ok": True, "closed": True}
        resp: dict[str, Any] = {"ok": True}
        if self._reset_done and not self._done:
            try:
                resp = dict(
                    self._post(
                        "/close",
                        {"session_id": self.session_id or "local", "keep_session": bool(keep_session)},
                    )
                )
            except Exception:  # noqa: BLE001
                resp = {"ok": False}
        self._done = True
        if not keep_session:
            self.close()
        return resp

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._close_fn is not None:
                self._close_fn()
            if self._reset_done and not self._done:
                try:
                    self._post("/close", {"session_id": self.session_id or "local"})
                except Exception:  # noqa: BLE001
                    pass
        finally:
            if self._owned_dir:
                remove_shm_session_dir(self.sqlite_dir)
            if self._owned_official_session_dir and self._official_session_dir is not None:
                try:
                    root = self.shm_root.resolve()
                    target = self._official_session_dir.resolve()
                    target.relative_to(root)
                    if target != root and target.is_dir():
                        remove_shm_session_dir(target)
                except (OSError, ValueError):
                    pass
                self._owned_official_session_dir = False

    def rollout_trajectory(self, rollout_fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Run a rollout callback; guarantees ``env.close()`` in ``finally``."""
        try:
            return rollout_fn(self, *args, **kwargs)
        finally:
            self.close()

    def assert_clean(self) -> dict[str, Any]:
        after = list_shm_entries(self.shm_root)
        return assert_shm_clean(self._before, after, self.shm_root)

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
