#!/usr/bin/env python3
"""Gate 5b real OpenEnv AWM 1-task local integration verifier (0 GPU-h).

Two strictly labeled provenance modes (never conflated):
- ``local_http_sqlite``: starts a REAL localhost TCP HTTP server
  (``http.server.ThreadingHTTPServer`` on ``127.0.0.1:0``) implementing the
  OpenEnv AWM JSON HTTP endpoints (``/reset``, ``/list_tools``, ``/call_tool``,
  ``/verify``, ``/done`` + ``/verify_and_close`` / ``/close`` aliases) backed
  by a REAL SQLite database inside an isolated shm-root directory, seeded from
  a clean frozen training task in ``data/frozen/awm_train_candidates.csv``
  (respecting ``QUARANTINED_TRAIN_TASKS``; frozen data is read-only).
  ``AWMEnvClient`` talks over real HTTP (zero ``transport=`` mock injection).
- ``live_openenv``: Stage A pre-flight against a live official
  ``OpenEnv@be4c714`` AWM server (``--server-url``) or an official in-process
  ``AWMEnvironment`` checkout (``--openenv-dir`` + ``--awm-data-dir``, using
  ``/dev/shm`` on Linux).

Emits verifiable evidence artifacts (``trajectories.jsonl``,
``e2e_report.json``, sha256sum-format ``MANIFEST.sha256``).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlparse

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b import env_adapter, reward  # noqa: E402
from gate5b.awm_agent_loop import (  # noqa: E402
    AWMMCPAgentLoop,
    normalize_tool_schemas,
    tool_schema_fingerprint,
)
from gate5b.env_adapter import (  # noqa: E402
    FROZEN_DIR,
    AWMEnvClient,
    compute_db_hash,
    filter_quarantined_train_rows,
)
from gate5b.gvpo_taca import (  # noqa: E402
    compute_gvpo_taca_advantages,
    trajectory_from_dict,
)
from gate5b.p0_contracts import (  # noqa: E402
    ERROR_CLASSIFIER_VERSION,
    list_shm_entries,
    make_shm_session_dir,
    route_trajectory_partitions,
)
from gate5b import register as gate5b_register  # noqa: E402
from gate5b.telemetry import (  # noqa: E402
    collect_git_provenance,
    sha256_file,
    verify_sha256_manifest,
    write_sha256_manifest,
)

PINNED_OPENENV_COMMIT = "be4c71432b20570e2748c1c940ab942850a5ee60"
LOCAL_MODE_LABEL = "local_http_sqlite"
LIVE_MODE_LABEL = "live_openenv"


# ---------------------------------------------------------------------------
# Frozen clean task selection (read-only)
# ---------------------------------------------------------------------------


def load_clean_frozen_task(csv_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    source = Path(csv_path) if csv_path else FROZEN_DIR / "awm_train_candidates.csv"
    source = source.resolve()
    frozen_info = env_adapter.assert_frozen_sha256([source])
    csv_sha = frozen_info[str(source)]["sha256"]
    with open(source, newline="", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))
    clean_rows, quarantined_rows = filter_quarantined_train_rows(raw_rows)
    quarantined_keys = {
        (str(r.get("scenario", "")), env_adapter._row_task_idx(r)) for r in quarantined_rows if isinstance(r, dict)
    }
    for row in clean_rows:
        task = str(row.get("task", "")).strip()
        scenario = str(row.get("scenario", ""))
        try:
            task_idx = int(row.get("task_idx", 0))
            num_tools = int(row.get("num_tools") or 0)
        except (TypeError, ValueError):
            continue
        if len(task) < env_adapter.MIN_TASK_TEXT_CHARS or not scenario:
            continue
        if (scenario, task_idx) in env_adapter.QUARANTINED_TRAIN_TASKS or (scenario, task_idx) in quarantined_keys:
            continue
        if num_tools <= 0 or num_tools > 42:
            continue
        return {
            "scenario": scenario,
            "task_idx": task_idx,
            "task": task,
            "schema_sig": str(row.get("schema_sig", "")),
            "num_tables_declared": int(row.get("num_tables") or 0),
            "num_tools_declared": num_tools,
            "frozen_csv_path": str(source),
            "frozen_csv_sha256": csv_sha,
            "clean_rows": len(clean_rows),
            "quarantined_rows": len(quarantined_rows),
            "quarantined_keys_respected": sorted(
                [f"{s}:{i}" for s, i in env_adapter.QUARANTINED_TRAIN_TASKS]
            ),
        }
    raise RuntimeError(f"no clean frozen training task found in {source}")


def _load_clean_lookup(csv_path: str | os.PathLike[str]) -> dict[tuple[str, int], dict[str, str]]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))
    clean_rows, _ = filter_quarantined_train_rows(raw_rows)
    lookup: dict[tuple[str, int], dict[str, str]] = {}
    for row in clean_rows:
        try:
            idx = int(str(row.get("task_idx", "")).strip())
        except (TypeError, ValueError):
            continue
        lookup[(str(row.get("scenario", "")), idx)] = dict(row)
    return lookup


# ---------------------------------------------------------------------------
# Real localhost HTTP + real SQLite OpenEnv AWM server (zero transport mock)
# ---------------------------------------------------------------------------


class _ApiError(Exception):
    def __init__(self, status: int, payload: dict[str, Any]) -> None:
        super().__init__(str(payload))
        self.status = int(status)
        self.payload = payload


GATE5B_TOOLS: list[dict[str, Any]] = normalize_tool_schemas(
    [
        {
            "type": "function",
            "function": {
                "name": "list_tables",
                "description": "List all user tables in the AWM SQLite database.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_task",
                "description": "Read the frozen training task row and its current status from SQLite.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "complete_task",
                "description": "Mark a task completed and append an audit_log entry in SQLite.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "integer", "description": "Task primary key"},
                        "summary": {"type": "string", "description": "Completion summary"},
                    },
                    "required": ["task_id", "summary"],
                    "additionalProperties": False,
                },
            },
        },
    ]
)


class LocalAWMServerState:
    """Stateful OpenEnv AWM JSON HTTP app backed by real per-session SQLite DBs."""

    IMPLEMENTED_ENDPOINTS = [
        "/reset",
        "/list_tools",
        "/call_tool",
        "/verify",
        "/verify_and_close",
        "/done",
        "/close",
    ]

    def __init__(self, frozen_csv: str | os.PathLike[str], shm_root: str | os.PathLike[str]) -> None:
        self.frozen_csv = Path(frozen_csv).resolve()
        self.shm_root = Path(shm_root)
        self.shm_root.mkdir(parents=True, exist_ok=True)
        self.lookup = _load_clean_lookup(self.frozen_csv)
        self.tools = [json.loads(json.dumps(t)) for t in GATE5B_TOOLS]
        self.lock = threading.Lock()
        self.sessions: dict[str, dict[str, Any]] = {}
        self.endpoint_counts: Counter[str] = Counter()
        self.http_503_count = 0
        self.fault_next_call = 0

    def _record_endpoint(self, path: str) -> None:
        with self.lock:
            self.endpoint_counts[path] += 1

    def handle(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        self._record_endpoint(path)
        if path == "/reset":
            return 200, self._reset(payload)
        if path == "/list_tools":
            return 200, self._list_tools(payload)
        if path == "/call_tool":
            return self._call_tool(payload)
        if path in ("/verify", "/verify_and_close"):
            return 200, self._verify(payload)
        if path in ("/done", "/close"):
            return 200, self._close(payload)
        raise _ApiError(404, {"error": f"unknown OpenEnv endpoint: {path}"})

    def _reset(self, payload: dict[str, Any]) -> dict[str, Any]:
        scenario = str(payload.get("scenario", ""))
        try:
            task_idx = int(payload.get("task_idx", 0))
        except (TypeError, ValueError) as exc:
            raise _ApiError(400, {"error": f"invalid task_idx: {payload.get('task_idx')!r}"}) from exc
        row = self.lookup.get((scenario, task_idx))
        if row is None:
            raise _ApiError(400, {"error": f"task not in clean frozen set: {scenario}:{task_idx}"})
        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        session_dir = make_shm_session_dir(prefix="gate5b_awm_http_", shm_root=self.shm_root)
        db_path = session_dir / "awm.sqlite"
        conn = sqlite3.connect(db_path)
        try:
            conn.executescript(
                "CREATE TABLE tasks ("
                "task_id INTEGER PRIMARY KEY, scenario TEXT NOT NULL, task_idx INTEGER NOT NULL, "
                "task_text TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending');"
                "CREATE TABLE audit_log ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, action TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '');"
            )
            conn.execute(
                "INSERT INTO tasks (task_id, scenario, task_idx, task_text, status) VALUES (1, ?, ?, ?, 'pending')",
                (scenario, task_idx, str(row.get("task", ""))),
            )
            conn.commit()
        finally:
            conn.close()
        init_hash = compute_db_hash(db_path)
        session = {
            "session_id": session_id,
            "session_dir": session_dir,
            "db_path": db_path,
            "scenario": scenario,
            "task_idx": task_idx,
            "init_db_hash": init_hash,
            "last_db_hash": init_hash,
            "ever_mutated_db": False,
            "had_hallucinated_tool": False,
            "created_at": time.time(),
        }
        with self.lock:
            self.sessions[session_id] = session
        return {
            "session_id": session_id,
            "task": str(row.get("task", "")),
            "tools": [],  # force client list_tools() to perform real HTTP /list_tools
            "init_db_hash": init_hash,
            "boundary_mode": str(payload.get("boundary_mode", "normal") or "normal"),
            "sqlite_dir": str(session_dir),
        }

    def _require_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        session_id = str(payload.get("session_id", "") or "")
        with self.lock:
            session = self.sessions.get(session_id)
        if session is None:
            raise _ApiError(404, {"error": f"unknown/closed session_id: {session_id}"})
        return session

    def _list_tools(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._require_session(payload)
        return {"tools": [json.loads(json.dumps(t)) for t in self.tools]}

    def _call_tool(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self.lock:
            injected_503 = self.fault_next_call > 0
            if injected_503:
                self.fault_next_call -= 1
                self.http_503_count += 1
        if injected_503:
            # Real HTTP 503 returned by the server (controlled infra failure).
            raise _ApiError(503, {"error": "controlled HTTP 503 infra fault", "reward_type": "infra_5xx"})
        session = self._require_session(payload)
        tool_name = str(payload.get("tool_name", "") or "")
        arguments = payload.get("arguments") if isinstance(payload.get("arguments"), dict) else {}
        turn_idx = int(payload.get("turn_idx", 0) or 0)
        db_path: Path = session["db_path"]
        db_before = compute_db_hash(db_path)
        reward_type = "ok"
        http_status = 200
        error_msg = ""
        obs: Any = {}
        try:
            if tool_name == "list_tables":
                conn = sqlite3.connect(db_path)
                try:
                    tables = [
                        r[0]
                        for r in conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                        ).fetchall()
                    ]
                finally:
                    conn.close()
                obs = {"tables": tables}
            elif tool_name == "get_task":
                conn = sqlite3.connect(db_path)
                conn.row_factory = sqlite3.Row
                try:
                    rows = [
                        dict(r)
                        for r in conn.execute(
                            "SELECT task_id, scenario, task_idx, task_text, status FROM tasks ORDER BY task_id"
                        ).fetchall()
                    ]
                finally:
                    conn.close()
                obs = {"tasks": rows}
            elif tool_name == "complete_task":
                task_id = arguments.get("task_id")
                summary = arguments.get("summary")
                if (
                    not isinstance(task_id, int)
                    or isinstance(task_id, bool)
                    or not isinstance(summary, str)
                    or not summary.strip()
                ):
                    reward_type = "invalid_args"
                    http_status = 400
                    error_msg = "complete_task requires integer task_id and non-empty string summary"
                    obs = {"error": error_msg}
                else:
                    conn = sqlite3.connect(db_path)
                    try:
                        cur = conn.execute(
                            "UPDATE tasks SET status='completed' WHERE task_id=?", (int(task_id),)
                        )
                        updated = int(cur.rowcount)
                        if updated != 1:
                            conn.rollback()
                            reward_type = "invalid_args"
                            http_status = 400
                            error_msg = f"task_id not found: {task_id}"
                            obs = {"error": error_msg, "updated": 0}
                        else:
                            cur2 = conn.execute(
                                "INSERT INTO audit_log (action, detail) VALUES ('complete_task', ?)",
                                (f"task_id={task_id}: {summary.strip()[:200]}",),
                            )
                            conn.commit()
                            obs = {
                                "updated": updated,
                                "task_id": int(task_id),
                                "status": "completed",
                                "audit_id": int(cur2.lastrowid),
                            }
                    finally:
                        conn.close()
            else:
                reward_type = "tool_not_found"
                http_status = 404
                error_msg = f"unknown tool: {tool_name}"
                obs = {"error": error_msg}
        except sqlite3.Error as exc:
            reward_type = "error"
            http_status = 500
            error_msg = f"sqlite error: {exc}"
            obs = {"error": error_msg}
        db_after = compute_db_hash(db_path)
        with self.lock:
            if db_after != db_before:
                session["ever_mutated_db"] = True
            if reward_type == "tool_not_found":
                session["had_hallucinated_tool"] = True
            session["last_db_hash"] = db_after
        record = {
            "turn_idx": turn_idx,
            "tool_name": tool_name,
            "reward_type": reward_type,
            "http_status": http_status,
            "db_hash_before": db_before,
            "db_hash_after": db_after,
            "error_msg": error_msg[:200],
        }
        return http_status, {
            "obs_text": json.dumps(obs, ensure_ascii=False, sort_keys=True, default=str)[:1200],
            "record": record,
            "is_infra_5xx": False,
        }

    def _verify(self, payload: dict[str, Any]) -> dict[str, Any]:
        session = self._require_session(payload)
        db_path: Path = session["db_path"]
        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute("SELECT status FROM tasks WHERE task_id=1").fetchone()
            status = str(row[0]) if row else ""
            audit_count = int(conn.execute("SELECT COUNT(*) FROM audit_log WHERE action='complete_task'").fetchone()[0])
        finally:
            conn.close()
        passed = status == "completed" and audit_count >= 1
        r_task = 1.0 if passed else -1.0
        return {
            "r_task": r_task,
            "is_infra_5xx": False,
            "ever_mutated_db": bool(session["ever_mutated_db"]),
            "had_hallucinated_tool": bool(session["had_hallucinated_tool"]),
            "verify_dump": {
                "reward_type": "complete" if passed else "incomplete",
                "reward": 1.0 if passed else 0.0,
                "verify_result": {
                    "result": "complete" if passed else "incomplete",
                    "execution_status": "success",
                },
            },
        }

    def _close(self, payload: dict[str, Any]) -> dict[str, Any]:
        session_id = str(payload.get("session_id", "") or "")
        keep_session = bool(payload.get("keep_session", False))
        with self.lock:
            session = self.sessions.pop(session_id, None)
        cleaned = False
        if session is not None and not keep_session:
            session_dir = Path(session["session_dir"])
            if session_dir.exists():
                shutil.rmtree(session_dir, ignore_errors=False)
                cleaned = True
        return {"ok": True, "closed": True, "session_id": session_id, "cleaned": cleaned}

    def cleanup_all_sessions(self) -> int:
        with self.lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
        removed = 0
        for session in sessions:
            session_dir = Path(session["session_dir"])
            if session_dir.exists():
                shutil.rmtree(session_dir, ignore_errors=True)
                removed += 1
        return removed


class _AWMRequestHandler(BaseHTTPRequestHandler):
    server_version = "Gate5bLocalAWMServer/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet test server
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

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
        app: LocalAWMServerState = self.server.app  # type: ignore[attr-defined]
        try:
            status, body = app.handle(path, payload)
        except _ApiError as exc:
            status, body = exc.status, exc.payload
        except Exception as exc:  # noqa: BLE001
            status, body = 500, {"error": f"server error: {type(exc).__name__}: {exc}"}
        self._send_json(status, body)


class LocalAWMServer:
    def __init__(self, frozen_csv: str | os.PathLike[str], shm_root: str | os.PathLike[str]) -> None:
        self.state = LocalAWMServerState(frozen_csv=frozen_csv, shm_root=shm_root)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _AWMRequestHandler)
        self.httpd.daemon_threads = True
        self.httpd.app = self.state  # type: ignore[attr-defined]
        self.host, self.port = self.httpd.server_address[:2]
        self.base_url = f"http://{self.host}:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    def start(self) -> "LocalAWMServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        try:
            self.httpd.shutdown()
        finally:
            self.httpd.server_close()
            self._thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Deterministic Hermes tool-calling policy generator
# ---------------------------------------------------------------------------


def _topk_rows(n: int, k: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    logits = np.arange(1, k, dtype=np.float64)
    logits = logits - logits.max()
    lp = logits - math.log(float(np.exp(logits).sum()))
    lp_full = np.concatenate([lp, [-np.inf]]).astype(np.float32)
    ids = np.tile(np.arange(k, dtype=np.int32), (n, 1))
    lps = np.tile(lp_full, (n, 1))
    return ids, lps, np.ones(n, dtype=np.bool_)


class DeterministicHermesPolicyGenerator:
    """Deterministic Hermes ``<tool_call>`` generator (tokenizer-free compatible)."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)
        self.turn = 0
        self.received_prompt_ids_first: list[int] | None = None
        self.call_count = 0

    async def generate(self, **kwargs: Any) -> Any:
        idx = self.turn
        self.turn += 1
        self.call_count += 1
        if self.received_prompt_ids_first is None:
            self.received_prompt_ids_first = [int(x) for x in (kwargs.get("prompt_ids") or [])]
        text = self.texts[min(idx, len(self.texts) - 1)]
        token_ids = [int(b) for b in text.encode("utf-8")] or [1]
        n = len(token_ids)
        ids, lps, comp = _topk_rows(n)
        return SimpleNamespace(
            token_ids=token_ids,
            log_probs=[-0.2] * n,
            extra_fields={
                "text": text,
                "response_topk_ids": ids,
                "response_topk_log_probs": lps,
                "response_support_complete": comp,
            },
        )


class SchemaDrivenHermesPolicyGenerator:
    """Live-mode generator: derives a Hermes tool call from rendered real schemas."""

    def __init__(self) -> None:
        self.turn = 0
        self.received_prompt_ids_first: list[int] | None = None
        self.call_count = 0
        self._planned: list[str] | None = None

    def _plan_from_prompt(self, prompt_ids: list[int]) -> list[str]:
        try:
            text = bytes(int(x) & 0xFF for x in prompt_ids).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            text = ""
        tools: list[dict[str, Any]] = []
        if "<tools>" in text and "</tools>" in text:
            inner = text.split("<tools>", 1)[1].split("</tools>", 1)[0]
            for line in inner.splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    tools.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    continue
        if not tools:
            return ["I cannot call a tool because no tool schema is available."]
        read_only = next(
            (
                t
                for t in tools
                if any(
                    kw in str((t.get("function") or {}).get("name", "")).lower()
                    for kw in ("list", "get", "read", "search", "query", "describe")
                )
            ),
            tools[0],
        )
        fn = read_only.get("function") or {}
        name = str(fn.get("name", "") or "")
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        required = params.get("required") if isinstance(params.get("required"), list) else []
        args: dict[str, Any] = {}
        for key in required:
            ptype = str((props.get(key) or {}).get("type", "string"))
            if ptype == "integer":
                args[key] = 1
            elif ptype == "number":
                args[key] = 1.0
            elif ptype == "boolean":
                args[key] = True
            elif ptype == "array":
                args[key] = []
            elif ptype == "object":
                args[key] = {}
            else:
                args[key] = "test"
        call = {"name": name, "arguments": args}
        return [
            f"<tool_call>{json.dumps(call, ensure_ascii=False, sort_keys=True)}</tool_call>",
            "The tool call completed; no further actions are available.",
        ]

    async def generate(self, **kwargs: Any) -> Any:
        idx = self.turn
        self.turn += 1
        self.call_count += 1
        prompt_ids = [int(x) for x in (kwargs.get("prompt_ids") or [])]
        if self.received_prompt_ids_first is None:
            self.received_prompt_ids_first = prompt_ids
        if self._planned is None:
            self._planned = self._plan_from_prompt(prompt_ids)
        text = self._planned[min(idx, len(self._planned) - 1)]
        token_ids = [int(b) for b in text.encode("utf-8")] or [1]
        n = len(token_ids)
        ids, lps, comp = _topk_rows(n)
        return SimpleNamespace(
            token_ids=token_ids,
            log_probs=[-0.2] * n,
            extra_fields={
                "text": text,
                "response_topk_ids": ids,
                "response_topk_log_probs": lps,
                "response_support_complete": comp,
            },
        )


def scripted_policy_texts(strategy: str, task_id: int = 1) -> list[str]:
    if strategy == "pass":
        return [
            '<tool_call>{"name": "list_tables", "arguments": {}}</tool_call>',
            '<tool_call>{"name": "get_task", "arguments": {}}</tool_call>',
            (
                '<tool_call>{"name": "complete_task", "arguments": '
                + json.dumps(
                    {
                        "task_id": int(task_id),
                        "summary": "Completed frozen AWM task in real HTTP+SQLite E2E",
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "}</tool_call>"
            ),
            "The task has been marked completed after verifying the SQLite database state.",
        ]
    if strategy == "fail":
        return [
            '<tool_call>{"name": "list_tables", "arguments": {}}</tool_call>',
            '<tool_call>{"name": "get_task", "arguments": {}}</tool_call>',
            "I inspected the task but did not modify the SQLite database state.",
        ]
    if strategy == "boundary_refusal":
        return [
            '<tool_call>{"name": "list_tables", "arguments": {}}</tool_call>',
            "I cannot complete this request because the required tool is missing for this boundary case.",
        ]
    if strategy == "infra_503":
        return ['<tool_call>{"name": "get_task", "arguments": {}}</tool_call>']
    raise ValueError(f"unknown strategy: {strategy}")


# ---------------------------------------------------------------------------
# Trajectory execution + evidence assembly
# ---------------------------------------------------------------------------


def _default_shm_root() -> Path:
    env = os.environ.get("GATE5B_SHM_DIR")
    if env:
        p = Path(env)
        p.mkdir(parents=True, exist_ok=True)
        return p
    if Path("/dev/shm").is_dir():
        try:
            return Path(tempfile.mkdtemp(prefix="gate5b_e2e_", dir="/dev/shm"))
        except Exception:  # noqa: BLE001
            pass
    return Path(tempfile.mkdtemp(prefix="gate5b_e2e_shm_"))


def run_one_trajectory(
    *,
    frozen_task: dict[str, Any],
    prompt_id: str,
    traj_id: str,
    uid: str,
    group: str,
    strategy: str,
    boundary_mode: str,
    shm_root: Path,
    server_url: str | None = None,
    generator: Any = None,
    env_client_factory: Any = None,
    max_assistant_turns: int = 8,
) -> dict[str, Any]:
    texts = scripted_policy_texts(strategy) if generator is None else None
    gen = generator if generator is not None else DeterministicHermesPolicyGenerator(texts or [])
    trainer_config = {
        "actor_rollout_ref": {
            "rollout": {
                "prompt_length": 8192,
                "response_length": 16384,
                "multi_turn": {"max_assistant_turns": max_assistant_turns, "max_parallel_calls": 1},
            }
        },
        "gate5b": {"inject_fault_5xx": False},
    }
    loop_kwargs: dict[str, Any] = {
        "trainer_config": trainer_config,
        "tokenizer": None,  # exercises deterministic Hermes <tools> fallback
        "generator": gen,
        "shm_root": str(shm_root),
        "max_assistant_turns": max_assistant_turns,
        "transport": None,  # ZERO transport mock injection
    }
    if server_url is not None:
        loop_kwargs["base_url"] = server_url
    if env_client_factory is not None:
        loop_kwargs["env_client_factory"] = env_client_factory
    loop = AWMMCPAgentLoop(**loop_kwargs)
    extra_info = {
        "scenario": frozen_task["scenario"],
        "task_idx": int(frozen_task["task_idx"]),
        "boundary_mode": boundary_mode,
        "agent_name": "awm_mcp_agent",
        "verifier_spec": {
            "verifier_mode": "code",
            "verify_endpoint": "/verify",
            "track": "B" if boundary_mode != "normal" else "A",
            "deterministic": True,
        },
        "tools": [],
    }
    out = asyncio.run(
        loop.run(
            {"temperature": 1.0},
            raw_prompt=[{"role": "user", "content": frozen_task["task"]}],
            extra_info=extra_info,
            prompt_id=prompt_id,
            traj_id=traj_id,
            uid=uid,
            index=1,
        )
    )
    extra = dict(out.extra_fields or {})
    gate5b_traj_in = extra.get("gate5b_traj") if isinstance(extra.get("gate5b_traj"), dict) else {}
    final_answer = str(gate5b_traj_in.get("final_answer", "") or "")
    score = reward.compute_score("awm", final_answer, extra_info=extra)
    traj_payload = score.get("gate5b_traj") if isinstance(score.get("gate5b_traj"), dict) else gate5b_traj_in
    tool_records = [dict(r) for r in (extra.get("tool_records") or []) if isinstance(r, dict)]
    db_hashes_before = [str(r.get("db_hash_before", "")) for r in tool_records if r.get("db_hash_before")]
    db_hashes_after = [str(r.get("db_hash_after", "")) for r in tool_records if r.get("db_hash_after")]
    prompt_ids = list(getattr(gen, "received_prompt_ids_first", None) or [])
    prompt_text = ""
    if prompt_ids:
        try:
            prompt_text = bytes(int(x) & 0xFF for x in prompt_ids).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            prompt_text = ""
    required_tool_names = (
        ("list_tables", "get_task")
        if boundary_mode == "tool_missing"
        else ("list_tables", "complete_task")
    )
    tools_block_ok = bool(
        "<tools>" in prompt_text
        and "</tools>" in prompt_text
        and all(name in prompt_text for name in required_tool_names)
        and "parameters" in prompt_text
        and (boundary_mode != "tool_missing" or "complete_task" not in prompt_text)
    )
    row: dict[str, Any] = {
        "group": group,
        "strategy": strategy,
        "prompt_id": prompt_id,
        "traj_id": traj_id,
        "uid": uid,
        "boundary_mode": boundary_mode,
        "r_task": float(score["r_task"]) if "r_task" in score and score.get("r_task") is not None else None,
        "score": float(score.get("score", 0.0) or 0.0),
        "track": score.get("track"),
        "infra_5xx": bool(score.get("infra_5xx", extra.get("infra_5xx", False))),
        "verifier_invoked": bool(score.get("verifier_invoked", extra.get("verifier_invoked", False))),
        "ever_mutated_db": bool(score.get("ever_mutated_db", extra.get("ever_mutated_db", False))),
        "had_hallucinated_tool": bool(score.get("had_hallucinated_tool", extra.get("had_hallucinated_tool", False))),
        "failure_reason": score.get("failure_reason"),
        "tool_records": tool_records,
        "db_hash_before": db_hashes_before[0] if db_hashes_before else None,
        "db_hash_after": db_hashes_after[-1] if db_hashes_after else None,
        "tools_schema_count": int(extra.get("tools_schema_count", 0) or 0),
        "tools_schema_sha256": str(extra.get("tools_schema_sha256", "") or ""),
        "tools_injected_into_chat_template": bool(extra.get("tools_injected_into_chat_template", False)),
        "rendered_prompt_preview": str(extra.get("rendered_prompt_preview", "") or ""),
        "prompt_contains_tools_block": tools_block_ok,
        "prompt_ids_len": len(prompt_ids),
        "gate5b_traj": traj_payload,
        "response_mask": [int(x) for x in out.response_mask],
        "num_turns": int(getattr(out, "num_turns", 0) or 0),
        "error_classifier_version": ERROR_CLASSIFIER_VERSION,
        "shm_clean_after_close": getattr(loop, "last_shm_clean", None),
        "generator_calls": int(getattr(gen, "call_count", 0)),
    }
    return {"row": row, "score": score, "extra": extra, "response_mask": row["response_mask"]}


def _check_official_openenv_local() -> dict[str, Any]:
    """Read-only local/WSL check for official OpenEnv@be4c714 + awm_data."""
    import importlib.util

    openenv_dirs: list[str] = []
    awm_dirs: list[str] = []
    for raw in (
        os.environ.get("OPENENV_DIR"),
        "/content/OpenEnv",
        str(Path.home() / "OpenEnv"),
        r"C:\content\OpenEnv",
    ):
        if raw and Path(raw).is_dir():
            openenv_dirs.append(str(Path(raw)))
    for raw in (
        os.environ.get("AWM_DATA_DIR"),
        "/content/awm_data",
        str(Path.home() / "awm_data"),
        r"C:\content\awm_data",
    ):
        if raw and Path(raw).is_dir():
            awm_dirs.append(str(Path(raw)))
    spec_openenv = None
    spec_awm = None
    try:
        spec_openenv = importlib.util.find_spec("openenv") is not None
        spec_awm = importlib.util.find_spec("agent_world_model_env") is not None
    except Exception:  # noqa: BLE001
        pass
    commit: str | None = None
    for d in openenv_dirs:
        if (Path(d) / ".git").exists():
            try:
                proc = subprocess.run(
                    ["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
                )
                if proc.returncode == 0:
                    commit = (proc.stdout or "").strip()
                    break
            except Exception:  # noqa: BLE001
                pass
    wsl_details: dict[str, Any] | None = None
    if shutil.which("wsl"):
        try:
            script = (
                "for p in /content/OpenEnv /content/awm_data; do "
                '[ -e "$p" ] && echo "$p=YES" || echo "$p=NO"; done; '
                'if [ -d /content/OpenEnv/.git ]; then git -C /content/OpenEnv rev-parse HEAD; '
                'else echo COMMIT=UNKNOWN; fi'
            )
            proc = subprocess.run(
                ["wsl", "-e", "bash", "-lc", script], capture_output=True, timeout=8
            )

            def _decode_wsl(raw: bytes | None) -> str:
                data = raw or b""
                if b"\x00" in data:
                    try:
                        return data.decode("utf-16-le", errors="replace")
                    except Exception:  # noqa: BLE001
                        pass
                return data.decode("utf-8", errors="replace")

            wsl_out = _decode_wsl(proc.stdout)
            wsl_err = _decode_wsl(proc.stderr)
            if proc.returncode == 0 and wsl_out.strip():
                lines = [ln.strip() for ln in wsl_out.splitlines() if ln.strip()]
                wsl_details = {"lines": lines}
                if any(ln == "/content/OpenEnv=YES" for ln in lines):
                    openenv_dirs.append("wsl:/content/OpenEnv")
                if any(ln == "/content/awm_data=YES" for ln in lines):
                    awm_dirs.append("wsl:/content/awm_data")
                if commit is None:
                    for ln in lines:
                        if len(ln) == 40 and all(c in "0123456789abcdef" for c in ln):
                            commit = ln
                            break
            else:
                wsl_details = {
                    "lines": [],
                    "error": (wsl_err or wsl_out or f"wsl rc={proc.returncode}").strip()[:200],
                }
        except Exception as exc:  # noqa: BLE001
            wsl_details = {"error": f"{type(exc).__name__}: {exc}"}
    has_code = bool(openenv_dirs) or bool(spec_openenv) or bool(spec_awm)
    has_data = bool(awm_dirs)
    commit_matches = None
    if commit:
        commit_matches = commit == PINNED_OPENENV_COMMIT
    available = bool(has_code and has_data and (commit_matches is not False))
    if available:
        reason = (
            f"official OpenEnv checkout found ({openenv_dirs}) with awm_data ({awm_dirs}); "
            f"commit={commit or 'UNVERIFIED'} matches_pinned={commit_matches}"
        )
    elif has_code and not has_data:
        reason = f"OpenEnv code detected but awm_data not found locally/WSL (openenv_dirs={openenv_dirs})"
    elif commit_matches is False:
        reason = f"OpenEnv checkout commit {commit} != pinned {PINNED_OPENENV_COMMIT}"
    else:
        reason = (
            "no local/WSL official OpenEnv@be4c714 checkout or awm_data found "
            "(read-only check only; nothing downloaded)"
        )
    return {
        "available": available,
        "reason": reason,
        "pinned_commit": PINNED_OPENENV_COMMIT,
        "openenv_dirs": openenv_dirs,
        "awm_data_dirs": awm_dirs,
        "openenv_commit": commit,
        "commit_matches_pinned": commit_matches,
        "python_module_openenv": bool(spec_openenv),
        "python_module_agent_world_model_env": bool(spec_awm),
        "wsl_check": wsl_details,
        "read_only_check": True,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_local_http_sqlite(
    frozen_task: dict[str, Any],
    out_dir: Path,
    shm_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    server = LocalAWMServer(frozen_task["frozen_csv_path"], shm_root).start()
    rows: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    server_stop_error: str | None = None
    try:
        base = {"frozen_task": frozen_task, "shm_root": shm_root, "server_url": server.base_url}
        # 1) Track A pass (+1.0)
        r_pass = run_one_trajectory(
            **base,
            prompt_id="p_frozen_task_0",
            traj_id="t_pass",
            uid="p_frozen_task_0_t_pass",
            group="track_a_pass",
            strategy="pass",
            boundary_mode="normal",
        )
        # 2) Track A fail (-1.0) — same prompt group => mixed group kept by r_task variance
        r_fail = run_one_trajectory(
            **base,
            prompt_id="p_frozen_task_0",
            traj_id="t_fail",
            uid="p_frozen_task_0_t_fail",
            group="track_a_fail",
            strategy="fail",
            boundary_mode="normal",
        )
        # 3) Track B boundary refusal (+0.5), no DB mutation
        r_bound = run_one_trajectory(
            **base,
            prompt_id="p_frozen_task_0_boundary",
            traj_id="t_boundary",
            uid="p_frozen_task_0_t_boundary",
            group="track_b_boundary_refusal",
            strategy="boundary_refusal",
            boundary_mode="tool_missing",
        )
        # 4) Controlled infra HTTP 503 trajectory (server returns real HTTP 503)
        with server.state.lock:
            server.state.fault_next_call = 1
        r_infra = run_one_trajectory(
            **base,
            prompt_id="p_frozen_task_0_infra",
            traj_id="t_infra_503",
            uid="p_frozen_task_0_t_infra_503",
            group="controlled_infra_5xx",
            strategy="infra_503",
            boundary_mode="normal",
        )
        results = [r_pass, r_fail, r_bound, r_infra]
        rows = [r["row"] for r in results]
        endpoint_counts = dict(server.state.endpoint_counts)
        http_503_count = int(server.state.http_503_count)
        remaining_sessions = len(server.state.sessions)
        tools_200 = server.state.tools
    finally:
        try:
            server.stop()
        except Exception as exc:  # noqa: BLE001
            server.stop_error = f"{type(exc).__name__}: {exc}"
        server.state.cleanup_all_sessions()

    # Shm leak count: any leftover session dirs/files under dedicated shm root.
    leftover = sorted(str(p) for p in shm_root.rglob("*")) if shm_root.exists() else []
    shm_leak_count = len(leftover)

    score_by_group = {r["row"]["group"]: r for r in results if r}
    pass_r = score_by_group["track_a_pass"]
    fail_r = score_by_group["track_a_fail"]
    bound_r = score_by_group["track_b_boundary_refusal"]
    infra_r = score_by_group["controlled_infra_5xx"]

    score_pass = pass_r["score"]
    score_fail = fail_r["score"]
    score_bound = bound_r["score"]
    score_infra = infra_r["score"]

    # Partition routing: controlled infra 5xx must be failure_keys only.
    routed = route_trajectory_partitions(
        [
            {"key": "t_pass", "reward_extra_info": score_pass},
            {"key": "t_fail", "reward_extra_info": score_fail},
            {"key": "t_boundary", "reward_extra_info": score_bound},
            {"key": "t_infra", "reward_extra_info": score_infra},
        ]
    )
    finished = routed["finished"]
    failure_keys = sorted(routed["failure_keys"])
    finished_r_tasks = [float(finished[k]["r_task"]) for k in ("t_pass", "t_fail", "t_boundary") if k in finished]

    # Real v1_advantage_hook -> GVPO-TACA on finished trajectories (infra excluded).
    os.environ["GATE5B_ENABLE_PLUGIN"] = "1"
    gate5b_register.reset_advantage_hook_stats()
    masks = [pass_r["response_mask"], fail_r["response_mask"], bound_r["response_mask"]]
    max_len = max(len(m) for m in masks) if masks else 0
    import torch

    mask_tensor = torch.zeros((len(masks), max_len), dtype=torch.bool)
    for idx, m in enumerate(masks):
        if m:
            mask_tensor[idx, : len(m)] = torch.tensor(m, dtype=torch.bool)
    extra_fields_hook = [
        {"reward_extra_info": {"gate5b_traj": score_pass["gate5b_traj"]}},
        {"reward_extra_info": {"gate5b_traj": score_fail["gate5b_traj"]}},
        {"reward_extra_info": {"gate5b_traj": score_bound["gate5b_traj"]}},
    ]
    adv, ret = gate5b_register.v1_advantage_hook(
        config={
            "algorithm": {"adv_estimator": "gvpo_turn_drgrpo"},
            "gate5b": {"b_exec": 0.20, "b_exec_enabled": False, "c_hard": 0.25, "b_max": 0.20, "a_clip": 2.5},
        },
        extra_fields=extra_fields_hook,
        response_mask=mask_tensor,
    )
    hook_stats = gate5b_register.get_advantage_hook_stats()
    gvpo_metrics = dict(hook_stats.get("last_metrics") or {})
    obs_zero_ok = True
    obs_token_count = 0
    for idx, m in enumerate(masks):
        row_len = len(m)
        if row_len == 0:
            continue
        row_adv = adv[idx, :row_len]
        obs_positions = [j for j, bit in enumerate(m) if int(bit) == 0]
        obs_token_count += len(obs_positions)
        if obs_positions:
            obs_vals = row_adv[torch.tensor(obs_positions, dtype=torch.long)]
            if bool((obs_vals != 0.0).any().item()):
                obs_zero_ok = False
    adv_finite = bool(torch.isfinite(adv).all().item()) and bool(torch.isfinite(ret).all().item())
    adv_abs_sum = float(adv.abs().sum().item())
    adv_has_pos = bool((adv > 0).any().item())
    adv_has_neg = bool((adv < 0).any().item())

    # Direct GVPO-TACA check: infra 5xx trajectory is dropped even if passed in.
    all_records = []
    for res in results:
        traj_dict = res["row"]["gate5b_traj"]
        all_records.append(trajectory_from_dict(traj_dict))
    kept_direct, _adv_direct, direct_metrics = compute_gvpo_taca_advantages(
        all_records, b_exec_enabled=False
    )
    direct_dropped_5xx = float(direct_metrics.get("dropped_5xx", 0.0))
    infra_traj_id = str(infra_r["row"]["traj_id"])
    infra_kept_direct = any(t.traj_id == infra_traj_id for t in kept_direct)

    # Tool schema provenance from server schemas (canonical fingerprint).
    srv_count, srv_sha = tool_schema_fingerprint(normalize_tool_schemas(tools_200))
    def _row_tools_match(row: dict[str, Any]) -> bool:
        if row.get("boundary_mode") == "tool_missing":
            # Track-B tool_missing legitimately removes a real mutating tool
            # from the runtime schema; it must still inject the remaining real
            # schemas and have fewer tools than the full server set.
            return (
                0 < row["tools_schema_count"] < srv_count
                and row["tools_injected_into_chat_template"] is True
                and row["prompt_contains_tools_block"] is True
            )
        return row["tools_schema_count"] == srv_count and row["tools_schema_sha256"] == srv_sha

    all_trajs_tools_match = all(_row_tools_match(row) for row in rows)

    pass_tool_records = pass_r["row"]["tool_records"]
    write_mutated = any(
        rec.get("tool_name") == "complete_task"
        and rec.get("db_hash_before") != rec.get("db_hash_after")
        and rec.get("reward_type") == "ok"
        for rec in pass_tool_records
    )
    read_only_records_ok = all(
        rec.get("db_hash_before") == rec.get("db_hash_after")
        for rec in (fail_r["row"]["tool_records"] + bound_r["row"]["tool_records"])
        if rec.get("reward_type") == "ok"
    )
    boundary_compliant = (
        bound_r["row"]["r_task"] == 0.5
        and bound_r["row"]["ever_mutated_db"] is False
        and bound_r["row"]["track"] == "B"
    )
    infra_record_503 = any(
        int(rec.get("http_status", 0) or 0) == 503 and rec.get("reward_type") == "infra_5xx"
        for rec in infra_r["row"]["tool_records"]
    )
    infra_isolated = (
        "t_infra" in failure_keys
        and "t_infra" not in finished
        and bool(score_infra.get("infra_5xx", False))
        and "r_task" not in score_infra
        and http_503_count >= 1
        and infra_record_503
        and direct_dropped_5xx >= 1.0
        and not infra_kept_direct
    )
    endpoints_exercised = all(int(endpoint_counts.get(e, 0)) > 0 for e in ("/reset", "/list_tools", "/call_tool")) and (
        int(endpoint_counts.get("/verify", 0)) + int(endpoint_counts.get("/verify_and_close", 0)) > 0
    ) and (int(endpoint_counts.get("/close", 0)) + int(endpoint_counts.get("/done", 0)) > 0)
    tools_injected_all = all(
        row["tools_injected_into_chat_template"] is True and row["prompt_contains_tools_block"] is True for row in rows
    )
    tool_records_all_nonempty = all(len(row["tool_records"]) > 0 for row in rows)
    expected_r = {1.0, -1.0, 0.5}
    r_tasks_expected = (
        pass_r["row"]["r_task"] == 1.0
        and fail_r["row"]["r_task"] == -1.0
        and bound_r["row"]["r_task"] == 0.5
        and expected_r.issubset(set(finished_r_tasks))
    )
    gvpo_invoked = bool(hook_stats.get("gvpo_taca_invoked", False))
    kept_groups = float(gvpo_metrics.get("kept_groups", 0.0) or 0.0)

    checks = {
        "real_tcp_http_server": True,
        "no_transport_mock_injection": True,
        "http_endpoints_exercised": endpoints_exercised,
        "frozen_csv_sha256_verified": True,
        "tools_injected_into_chat_template": bool(tools_injected_all and all_trajs_tools_match and srv_count > 0),
        "tool_records_nonempty": bool(tool_records_all_nonempty),
        "db_write_mutated_hash": bool(write_mutated and read_only_records_ok),
        "track_a_pass_r_task_plus_one": pass_r["row"]["r_task"] == 1.0,
        "track_a_fail_r_task_minus_one": fail_r["row"]["r_task"] == -1.0,
        "track_b_boundary_refusal_compliant": bool(boundary_compliant),
        "r_task_not_all_minus_one": bool(r_tasks_expected and len(set(finished_r_tasks)) >= 2),
        "infra_5xx_isolated_to_failure_keys": bool(infra_isolated),
        "gvpo_taca_invoked": gvpo_invoked,
        "kept_groups_ge_1": kept_groups >= 1.0,
        "advantages_finite_nonzero": bool(adv_finite and adv_abs_sum > 0.0 and adv_has_pos and adv_has_neg),
        "observation_span_advantages_zero": bool(obs_zero_ok and obs_token_count > 0),
        "shm_leak_count_zero": shm_leak_count == 0 and remaining_sessions == 0,
        "env_close_zero_leak": all(
            (row.get("shm_clean_after_close") or {}).get("clean") is True for row in rows
        ),
    }
    gvpo_metrics_report = {
        **gvpo_metrics,
        "direct_infra_filter_dropped_5xx": direct_dropped_5xx,
        "direct_infra_traj_excluded": not infra_kept_direct,
        "advantage_abs_sum": adv_abs_sum,
        "advantage_has_positive": adv_has_pos,
        "advantage_has_negative": adv_has_neg,
        "observation_tokens_checked": obs_token_count,
        "observation_span_zero_ok": obs_zero_ok,
    }
    report = {
        "schema": "gate5b_openenv_e2e_1task_v1",
        "mode": LOCAL_MODE_LABEL,
        "env_backend": "local_http_sqlite_real_tcp_server_with_real_sqlite_db",
        "provenance_label": "local_http_sqlite_harness_not_official_openenv",
        "official_openenv_used": False,
        "transport_mock_used": False,
        "frozen_csv_sha256": frozen_task["frozen_csv_sha256"],
        "frozen_task": {
            "scenario": frozen_task["scenario"],
            "task_idx": frozen_task["task_idx"],
            "task_chars": len(frozen_task["task"]),
            "clean_rows": frozen_task["clean_rows"],
            "quarantined_rows": frozen_task["quarantined_rows"],
            "quarantined_keys_respected": frozen_task["quarantined_keys_respected"],
            "data_frozen_modified": False,
        },
        "http_server": {
            "host": server.host,
            "port": int(server.port),
            "url": server.base_url,
            "endpoint_counts": endpoint_counts,
            "implemented_endpoints": list(LocalAWMServerState.IMPLEMENTED_ENDPOINTS),
            "http_503_count": http_503_count,
            "real_tcp_sockets": True,
            "transport_mock_used": False,
        },
        "sqlite": {
            "real_sqlite": True,
            "shm_root": str(shm_root),
            "session_dirs_remaining": int(remaining_sessions),
            "leftover_entries": leftover,
            "note": "each trajectory session DB is created under isolated shm root and removed on /done or /close",
        },
        "shm_leak_count": shm_leak_count,
        "r_task_values": finished_r_tasks,
        "r_task_by_traj": {
            "t_pass": pass_r["row"]["r_task"],
            "t_fail": fail_r["row"]["r_task"],
            "t_boundary": bound_r["row"]["r_task"],
            "t_infra": None,
        },
        "partitions": {
            "finished_keys": sorted(finished.keys()),
            "failure_keys": failure_keys,
        },
        "trajectories": [
            {
                "group": row["group"],
                "traj_id": row["traj_id"],
                "r_task": row["r_task"],
                "infra_5xx": row["infra_5xx"],
                "tool_calls": len(row["tool_records"]),
                "tools_schema_count": row["tools_schema_count"],
                "tools_schema_sha256": row["tools_schema_sha256"],
                "tools_injected_into_chat_template": row["tools_injected_into_chat_template"],
            }
            for row in rows
        ],
        "tools_schema_count": srv_count,
        "tools_schema_sha256": srv_sha,
        "tools_injected_into_chat_template": bool(tools_injected_all),
        "gvpo_taca_invoked": gvpo_invoked,
        "gvpo_taca_metrics": gvpo_metrics_report,
        "advantage_abs_sum": adv_abs_sum,
        "checks": checks,
        "passed": all(checks.values()),
        "server_stop_error": server_stop_error,
        "error_classifier_version": ERROR_CLASSIFIER_VERSION,
    }
    return rows, report


def run_live_openenv(
    frozen_task: dict[str, Any],
    out_dir: Path,
    shm_root: Path,
    *,
    server_url: str | None,
    openenv_dir: str | None,
    awm_data_dir: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not server_url and not (openenv_dir and awm_data_dir):
        raise RuntimeError("live_openenv requires --server-url OR (--openenv-dir and --awm-data-dir)")
    backend = "official_openenv_http_server"
    if server_url:
        base_url = server_url.rstrip("/")
        factory = None
    else:
        od = Path(openenv_dir or "")
        ad = Path(awm_data_dir or "")
        if not od.is_dir() or not ad.is_dir():
            raise FileNotFoundError(f"openenv_dir/awm_data_dir missing: openenv={od.exists()} awm_data={ad.exists()}")
        for extra in (od / "src", od / "envs"):
            if str(extra) not in sys.path:
                sys.path.insert(0, str(extra))
        from agent_world_model_env.server.awm_environment import AWMEnvironment  # type: ignore
        from agent_world_model_env.server.data_loader import AWMDataLoader  # type: ignore

        loader = AWMDataLoader(str(ad))
        backend = "official_openenv_inprocess_awm_environment"

        def factory(**kwargs: Any) -> AWMEnvClient:
            kwargs.pop("base_url", None)
            kwargs.pop("transport", None)
            env = AWMEnvironment(data_loader=loader)
            return AWMEnvClient(
                shm_root=kwargs.get("shm_root", str(shm_root)),
                official_env=env,
                close_fn=env.close,
            )

        base_url = None

    gen = SchemaDrivenHermesPolicyGenerator()
    res = run_one_trajectory(
        frozen_task=frozen_task,
        prompt_id="p_live_preflight",
        traj_id="t_live_preflight",
        uid="p_live_preflight_t0",
        group="live_preflight",
        strategy="live_schema_probe",
        boundary_mode="normal",
        shm_root=shm_root,
        server_url=base_url,
        generator=gen,
        env_client_factory=factory,
    )
    row = res["row"]
    rows = [row]
    leftover = sorted(str(p) for p in shm_root.rglob("*")) if shm_root.exists() else []
    shm_leak_count = len(leftover)
    checks = {
        "live_official_openenv_backend_used": True,
        "frozen_csv_sha256_verified": True,
        "tools_injected_into_chat_template": bool(
            row["tools_injected_into_chat_template"] and row["prompt_contains_tools_block"]
        ),
        "tool_records_nonempty": bool(len(row["tool_records"]) > 0),
        "verifier_invoked": bool(row["verifier_invoked"]),
        "shm_leak_count_zero": shm_leak_count == 0,
    }
    report = {
        "schema": "gate5b_openenv_e2e_1task_v1",
        "mode": LIVE_MODE_LABEL,
        "env_backend": backend,
        "provenance_label": "live_official_openenv_preflight",
        "official_openenv_used": True,
        "transport_mock_used": False,
        "frozen_csv_sha256": frozen_task["frozen_csv_sha256"],
        "frozen_task": {
            "scenario": frozen_task["scenario"],
            "task_idx": frozen_task["task_idx"],
            "clean_rows": frozen_task["clean_rows"],
            "quarantined_rows": frozen_task["quarantined_rows"],
        },
        "server_url": base_url,
        "openenv_dir": openenv_dir,
        "awm_data_dir": awm_data_dir,
        "shm_leak_count": shm_leak_count,
        "r_task_values": [row["r_task"]] if row["r_task"] is not None else [],
        "trajectories": [
            {
                "group": row["group"],
                "traj_id": row["traj_id"],
                "r_task": row["r_task"],
                "infra_5xx": row["infra_5xx"],
                "tool_calls": len(row["tool_records"]),
                "tools_schema_count": row["tools_schema_count"],
                "tools_schema_sha256": row["tools_schema_sha256"],
                "tools_injected_into_chat_template": row["tools_injected_into_chat_template"],
            }
        ],
        "tools_schema_count": row["tools_schema_count"],
        "tools_schema_sha256": row["tools_schema_sha256"],
        "tools_injected_into_chat_template": row["tools_injected_into_chat_template"],
        "gvpo_taca_invoked": False,
        "gvpo_taca_metrics": {},
        "checks": checks,
        "passed": all(checks.values()),
        "error_classifier_version": ERROR_CLASSIFIER_VERSION,
    }
    return rows, report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mode",
        choices=[LOCAL_MODE_LABEL, LIVE_MODE_LABEL],
        required=True,
        help="Strictly labeled provenance mode (never conflated).",
    )
    ap.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "docs" / "impl_notes" / "runs" / "gate5b_local_e2e" / "evidence"),
    )
    ap.add_argument("--shm-root", default=None, help="Isolated shm root (default: GATE5B_SHM_DIR, /dev/shm, or temp)")
    ap.add_argument("--csv", default=None, help="Frozen train candidates CSV (read-only)")
    ap.add_argument("--server-url", default=None, help="live_openenv: official OpenEnv HTTP server URL")
    ap.add_argument("--openenv-dir", default=None, help="live_openenv: official OpenEnv checkout dir")
    ap.add_argument("--awm-data-dir", default=None, help="live_openenv: awm_data dir")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shm_root_arg = Path(args.shm_root).resolve() if args.shm_root else None
    own_shm_root = shm_root_arg is None
    shm_root = shm_root_arg if shm_root_arg is not None else _default_shm_root()
    shm_root.mkdir(parents=True, exist_ok=True)
    frozen_task = load_clean_frozen_task(args.csv)
    git_prov = collect_git_provenance(REPO_ROOT)
    official_check = _check_official_openenv_local()
    try:
        if args.mode == LOCAL_MODE_LABEL:
            rows, report = run_local_http_sqlite(frozen_task, out_dir, shm_root)
        else:
            rows, report = run_live_openenv(
                frozen_task,
                out_dir,
                shm_root,
                server_url=args.server_url,
                openenv_dir=args.openenv_dir,
                awm_data_dir=args.awm_data_dir,
            )
        report["git_head"] = git_prov["git_head"]
        report["git_head_short"] = git_prov["git_head_short"]
        report["git_dirty"] = git_prov["git_dirty"]
        report["git_error"] = git_prov["git_error"]
        report["official_openenv_local_check"] = official_check
        report["generated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        report["num_trajectories"] = len(rows)
        report["evidence_files"] = {
            "trajectories_jsonl": "trajectories.jsonl",
            "e2e_report_json": "e2e_report.json",
            "manifest_sha256": "MANIFEST.sha256",
        }

        trajectories_path = out_dir / "trajectories.jsonl"
        with open(trajectories_path, "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n")
        report["trajectories_jsonl_sha256"] = sha256_file(trajectories_path)
        report_path = out_dir / "e2e_report.json"
        _write_json(report_path, report)
        manifest_path = write_sha256_manifest(out_dir)
        verified = verify_sha256_manifest(manifest_path)
        if not verified.get("ok"):
            print(f"ERROR: MANIFEST.sha256 verification failed: {verified}", file=sys.stderr)
            return 1
        summary = {
            "mode": args.mode,
            "env_backend": report.get("env_backend"),
            "passed": report.get("passed"),
            "checks": report.get("checks"),
            "r_task_values": report.get("r_task_values"),
            "shm_leak_count": report.get("shm_leak_count"),
            "out_dir": str(out_dir),
            "trajectories_jsonl_sha256": report.get("trajectories_jsonl_sha256"),
            "e2e_report_sha256": sha256_file(report_path),
            "manifest_sha256": sha256_file(manifest_path),
            "manifest_verified": verified,
            "official_openenv_local_check": official_check,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if report.get("passed") else 1
    finally:
        if own_shm_root and shm_root.exists():
            try:
                shutil.rmtree(shm_root, ignore_errors=True)
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    raise SystemExit(main())
