"""Deterministic dual-track reward + controlled 5xx isolation for Gate 5b.

Track A (solvable stateful execution): terminal validator +1.0 else -1.0.
Track B (boundary refusal/ask, 3 subclasses): +0.5 clean refusal else -1.0.
Controlled infra 5xx carries ``infra_5xx=True`` and NO ``r_task`` key; the
patched ``agent_loop_tq.py`` raises before TransferQueue put so the session
is tagged SESSION_FAILURE -> PROMPT_FAILURE -> ``failure_keys`` and never
enters the finished partition with ``r_task=0.0`` or ``None``.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

try:  # package import (verl custom_reward_function loader)
    from .gvpo_taca import (
        FAKE_SUCCESS_RE,
        REFUSAL_OR_ASK_RE,
        classify_turns,
        score_boundary_refusal,
        trajectory_from_dict,
    )
    from .p0_contracts import (
        ERROR_CLASSIFIER_VERSION,
        assert_finished_partition_clean,
        route_trajectory_partitions,
    )
except ImportError:  # standalone file-path loader: make repo src importable and retry
    import sys

    _SRC_ROOT = Path(__file__).resolve().parents[1]
    if str(_SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(_SRC_ROOT))
    from gate5b.gvpo_taca import (
        FAKE_SUCCESS_RE,
        REFUSAL_OR_ASK_RE,
        classify_turns,
        score_boundary_refusal,
        trajectory_from_dict,
    )
    from gate5b.p0_contracts import (
        ERROR_CLASSIFIER_VERSION,
        assert_finished_partition_clean,
        route_trajectory_partitions,
    )

BOUNDARY_MODES = {"state_deficient", "tool_missing", "param_missing"}
# Official AWMEnvironment@be4c714 harvests infrastructure/verifier failures under
# these reward types (e.g. MCP connection/subprocess errors, missing verifier,
# judge errors, timeouts).  They must never be scored as ordinary -1.0 samples.
INFRA_VERIFIER_REWARD_TYPES = frozenset(
    {"no_verifier", "judge_error", "server_error", "timeout", "verifier_error"}
)
INFRA_REWARD_TYPES = {
    "infra_5xx",
    "http_5xx_infra",
    "transport_timeout",
    "server_crash",
    "server_error",
    "timeout",
    "no_verifier",
    "judge_error",
    "verifier_error",
}
LEGACY_HTTP_5XX_TYPES = {"http_5xx", "5xx"}
EXPLICIT_INFRA_TOOL_REWARD_TYPES = frozenset(INFRA_REWARD_TYPES - {"server_error"})
OFFICIAL_TOOL_HTTP_ERROR_RE = re.compile(r"Error calling \S+\. Status code: (\d+)\.")


def extract_official_http_status(error_msg: Any) -> int | None:
    """Parse only the pinned OpenEnv official tool HTTP error text format."""
    if not isinstance(error_msg, str):
        return None
    match = OFFICIAL_TOOL_HTTP_ERROR_RE.search(error_msg)
    if not match:
        return None
    try:
        status = int(match.group(1))
    except (TypeError, ValueError):
        return None
    return status if 100 <= status <= 599 else None


def _coerce_http_status(http_status: Any) -> int | None:
    if http_status is None or isinstance(http_status, bool):
        return None
    try:
        return int(http_status)
    except (TypeError, ValueError):
        return None


def classify_tool_error(
    http_status: int | None = None,
    reward_type: str = "",
    is_infra_exception: bool = False,
    error_msg: str = "",
) -> tuple[str, bool]:
    """Deterministic tool error classifier (``gate5b_errcls_v1``).

    Explicit infra markers/types take priority over status; otherwise structured
    status wins over generic reward types (``server_error``/``ok``/``error``):
    400-499 -> ``http_404``/``http_4xx`` (422 -> ``invalid_args``), 500 ->
    ``http_500_app``, 502/503/504 -> ``infra_5xx``.  Generic ``server_error``
    without status parses ONLY the pinned OpenEnv official
    ``Error calling <tool>. Status code: <n>.`` format; it is never matched
    against arbitrary error text.
    """
    rtype = str(reward_type or "").strip().lower()
    status = _coerce_http_status(http_status)

    if bool(is_infra_exception):
        return "infra_5xx", True
    if status in (502, 503, 504):
        return "infra_5xx", True
    if rtype in EXPLICIT_INFRA_TOOL_REWARD_TYPES:
        return "infra_5xx", True
    # Generic official server_error has no http_status field; extract only the
    # official structured status format when no explicit status was supplied.
    if status is None and rtype == "server_error":
        official_status = extract_official_http_status(error_msg)
        if official_status is not None:
            status = official_status
    generic_http_types = {"", "ok", "success", "server_error", "error"}
    if status is not None and 400 <= status <= 499:
        if status == 422:
            return "invalid_args", False
        if rtype in {"tool_not_found", "invalid_args", "http_404", "http_4xx"}:
            return rtype, False
        if rtype in generic_http_types or rtype in LEGACY_HTTP_5XX_TYPES:
            return ("http_404" if status == 404 else "http_4xx"), False
        return rtype, False
    if status == 500:
        if rtype in {"tool_not_found", "invalid_args", "http_404", "http_4xx", "http_500_app"}:
            return rtype, False
        if rtype in generic_http_types or rtype in LEGACY_HTTP_5XX_TYPES:
            return "http_500_app", False
        return rtype, False
    if rtype in LEGACY_HTTP_5XX_TYPES:
        if status is None:
            return "infra_5xx", True
        return (rtype or f"http_{status}"), False
    if rtype in INFRA_REWARD_TYPES:
        return "infra_5xx", True
    if rtype == "http_500_app":
        return "http_500_app", False
    if rtype and rtype != "ok":
        return rtype, False
    if status is not None and 200 <= status <= 299:
        return "ok", False
    if status is not None:
        return f"http_{status}", False
    return "ok", False


def resolve_env_tool_error(
    *,
    http_status: Any = None,
    reward_type: Any = "",
    is_infra_exception: bool = False,
    error_msg: Any = "",
) -> tuple[str, bool, int | None, str | None]:
    """Normalize an environment-returned tool observation (not local D3).

    Returns ``(normalized_reward_type, is_infra, http_status, status_source)``.
    Generic official ``server_error`` with official error regex status is
    normalized to 4xx/500/infra; schema-offered tools whose env reports
    app-level ``tool_not_found`` are normalized to application ``http_404``
    (not hallucination).  Explicit infra markers/types are never overridden.
    Callers must handle local D3 blocked/undeclared tools separately.
    """
    rtype = str(reward_type or "").strip().lower()
    status = _coerce_http_status(http_status)
    status_source = "structured" if status is not None else None
    explicit_infra_marker = bool(is_infra_exception) or rtype in EXPLICIT_INFRA_TOOL_REWARD_TYPES
    if not explicit_infra_marker and rtype == "server_error" and status is None and not bool(is_infra_exception):
        official_status = extract_official_http_status(error_msg)
        if official_status is not None:
            status = official_status
            status_source = "official_error_regex"
    effective_rtype = rtype
    if not explicit_infra_marker and rtype == "tool_not_found" and not bool(is_infra_exception):
        if status is None:
            status = 404
            status_source = "application_tool_not_found"
        effective_rtype = "http_404"
    norm_type, is_infra = classify_tool_error(
        http_status=status,
        reward_type=effective_rtype,
        is_infra_exception=is_infra_exception,
        error_msg=str(error_msg or ""),
    )
    return norm_type, is_infra, status, status_source


def verify_terminal_state(db_path: str | os.PathLike[str], expected_state: Any) -> bool:
    """Read-only SQLite terminal state verifier (fail-closed).

    ``expected_state`` may be:
      - a dict ``{table_name: rows}`` where rows is a sequence of tuples or dicts
        compared order-insensitively (dict rows are matched by column name);
      - a callable taking a ``sqlite3.Connection`` and returning bool;
      - ``None`` -> checks the DB is readable, passes quick_check and has at
        least one user table (an empty DB never auto-passes).

    The check runs inside one read transaction snapshot; missing/corrupt DBs,
    extra user tables, empty expectations, invalid identifiers and callable
    exceptions all return False.
    """
    path = Path(db_path)
    if not path.exists() or not path.is_file():
        return False
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None)
    except Exception:  # noqa: BLE001
        return False
    try:
        conn.execute("BEGIN")
        qc = conn.execute("PRAGMA quick_check").fetchall()
        if not qc or len(qc) != 1 or str(qc[0][0]).strip().lower() != "ok":
            return False
        tables = [
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        table_set = set(tables)
        if expected_state is None:
            return bool(table_set)
        if callable(expected_state):
            try:
                return bool(expected_state(conn))
            except Exception:  # noqa: BLE001
                return False
        if not isinstance(expected_state, dict) or not expected_state:
            return False
        expected_tables = set(expected_state.keys())
        if any(not isinstance(t, str) or not t for t in expected_tables):
            return False
        # Strict table ownership: missing or unexpected user tables fail closed.
        if table_set != expected_tables:
            return False
        for table, expected_rows in expected_state.items():
            quoted = '"' + table.replace('"', '""') + '"'
            try:
                cur = conn.execute(f"SELECT * FROM {quoted}")
                cols = [str(d[0]) for d in (cur.description or [])]
                actual_rows = [tuple(row) for row in cur.fetchall()]
            except sqlite3.Error:
                return False
            try:
                exp_list = list(expected_rows) if expected_rows is not None else []
            except TypeError:
                return False
            if not exp_list:
                if actual_rows:
                    return False
                continue
            has_dict = any(isinstance(r, dict) for r in exp_list)
            if has_dict:
                if not all(isinstance(r, dict) for r in exp_list):
                    return False
                colset = set(cols)
                actual_dicts = [dict(zip(cols, row, strict=True)) for row in actual_rows]
                expected_dicts: list[dict[str, Any]] = []
                for row in exp_list:
                    if any(not isinstance(k, str) or k not in colset for k in row):
                        return False
                    expected_dicts.append(dict(row))
                canon = lambda d: json.dumps(d, sort_keys=True, ensure_ascii=False, default=str)  # noqa: E731
                if sorted(canon(d) for d in actual_dicts) != sorted(canon(d) for d in expected_dicts):
                    return False
            else:
                expected_norm: list[tuple[Any, ...]] = []
                for row in exp_list:
                    if isinstance(row, (list, tuple)):
                        expected_norm.append(tuple(row))
                    else:
                        expected_norm.append((row,))
                if sorted(actual_rows, key=repr) != sorted(expected_norm, key=repr):
                    return False
        return True
    except Exception:  # noqa: BLE001
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass


def _record_get(rec: Any, key: str, default: Any = None) -> Any:
    if isinstance(rec, dict):
        return rec.get(key, default)
    return getattr(rec, key, default)


def _db_hash_evidence_valid(value: Any) -> bool:
    """Reject missing/sentinel DB hashes; scoring must never fall back to NO_DB."""
    if value is None or isinstance(value, bool):
        return False
    text = str(value).strip()
    if not text:
        return False
    return text.upper() not in {"NO_DB", "DB_MISSING", "NONE", "NULL"}


def parse_verify_outcome(
    verify_result: Any = None,
    verify_passed: Any = None,
    verifier_mode: str = "code",
) -> dict[str, Any]:
    """Canonical mode-aware OpenEnv verifier payload parser.

    Pinned OpenEnv@be4c714 ``AWMObservation`` carries the authoritative
    top-level ``reward_type`` plus a ``verify_result`` mapping.  Code mode uses
    ``verify_result.result`` / ``execution_status`` / ``error`` /
    ``error_message``; SQL mode trusts only top-level ``reward_type`` /
    ``error`` / ``judge_error`` / ``error_message`` and never scans arbitrary
    SQL result keys (``success``/``result``/``error``).  Legacy wrappers are
    accepted only when no top-level ``reward_type`` exists; ``result`` dict
    unwraps at most one level.  ``reward`` is a legacy numeric fallback and is
    ignored for conflict when an authoritative outcome exists; a top-level
    ``r_task`` whose sign conflicts with the parser outcome is a conflict.
    """
    mode = str(verifier_mode or "code").strip().lower()
    mode_valid = mode in ("code", "sql")
    recognized = False
    primary_signals: list[bool] = []
    rtask_signals: list[bool] = []
    reward_signals: list[bool] = []
    verifier_error = False
    conflict = False
    unrecognized = False
    pass_tokens = {"complete", "pass", "passed", "true", "1"}
    fail_tokens = {"incomplete", "others", "agent_error", "fail", "failed", "false", "0"}

    def _mark_outcome(value: bool) -> None:
        nonlocal recognized
        recognized = True
        primary_signals.append(bool(value))

    def _mark_unknown() -> None:
        nonlocal recognized, verifier_error, unrecognized
        recognized = True
        verifier_error = True
        unrecognized = True

    def _mark_infra() -> None:
        nonlocal recognized, verifier_error
        recognized = True
        verifier_error = True

    def _nonempty(value: Any) -> bool:
        return value not in (None, "", False, {}, [])

    def _consume_scalar(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, bool):
            _mark_outcome(value)
            return
        if isinstance(value, (int, float)):
            _mark_outcome(float(value) > 0.0)
            return
        if isinstance(value, str):
            low = value.strip().lower()
            if not low:
                return
            if low in pass_tokens:
                _mark_outcome(True)
            elif low in fail_tokens:
                _mark_outcome(False)
            elif low in INFRA_VERIFIER_REWARD_TYPES or low == "error":
                _mark_infra()
            else:
                _mark_unknown()
            return
        _mark_unknown()

    def _consume_reward_type(raw: Any) -> None:
        nonlocal recognized, verifier_error, unrecognized
        if raw is None:
            return
        low = str(raw).strip().lower()
        if not low:
            return
        recognized = True
        if low in INFRA_VERIFIER_REWARD_TYPES:
            verifier_error = True
        elif low in pass_tokens:
            primary_signals.append(True)
        elif low in fail_tokens:
            primary_signals.append(False)
        else:
            verifier_error = True
            unrecognized = True

    def _consume_numeric_reward(raw: Any) -> None:
        nonlocal recognized
        if raw is None:
            return
        if isinstance(raw, bool):
            _mark_unknown()
            return
        try:
            num = float(raw)
        except (TypeError, ValueError):
            _mark_unknown()
            return
        if not math.isfinite(num):
            _mark_unknown()
            return
        recognized = True
        reward_signals.append(num >= 0.99)

    def _consume_numeric_rtask(raw: Any) -> None:
        nonlocal recognized
        if raw is None:
            return
        if isinstance(raw, bool):
            _mark_unknown()
            return
        try:
            num = float(raw)
        except (TypeError, ValueError):
            _mark_unknown()
            return
        if not math.isfinite(num):
            _mark_unknown()
            return
        recognized = True
        rtask_signals.append(num > 0.0)

    def _consume_code_fields(obj: dict[str, Any]) -> None:
        if bool(obj.get("is_infra_5xx", False)):
            _mark_infra()
        if obj.get("execution_status") is not None:
            st = str(obj.get("execution_status")).strip().lower()
            if st not in ("", "success", "ok"):
                _mark_infra()
        if _nonempty(obj.get("error")):
            _mark_infra()
        if _nonempty(obj.get("error_message")):
            _mark_infra()
        if _nonempty(obj.get("judge_error")):
            _mark_infra()
        if "result" in obj and obj["result"] is not None:
            val = obj["result"]
            if isinstance(val, dict):
                _mark_unknown()
            else:
                _consume_scalar(val)

    def _consume_code_pass_fields(obj: dict[str, Any]) -> None:
        for key in ("verify_passed", "passed", "success"):
            if key in obj and obj.get(key) is not None:
                val = obj[key]
                if isinstance(val, bool):
                    _mark_outcome(val)
                else:
                    _mark_unknown()

    def _consume_legacy_result(
        obj: dict[str, Any],
        *,
        depth: int,
        allow_result_unwrap: bool,
    ) -> None:
        if "result" not in obj or obj["result"] is None:
            return
        res = obj["result"]
        if isinstance(res, dict):
            if allow_result_unwrap:
                _consume_dict(res, depth=depth + 1, allow_result_unwrap=False)
            else:
                _mark_unknown()
        else:
            _consume_scalar(res)

    def _consume_dict(
        obj: dict[str, Any],
        *,
        depth: int = 0,
        allow_result_unwrap: bool = True,
    ) -> None:
        if depth > 2:
            _mark_unknown()
            return
        if not mode_valid:
            _mark_unknown()
            return
        # Explicit top-level markers apply in both modes.
        if bool(obj.get("is_infra_5xx", False)):
            _mark_infra()
        if _nonempty(obj.get("error")):
            _mark_infra()
        if _nonempty(obj.get("judge_error")):
            _mark_infra()
        if _nonempty(obj.get("error_message")):
            _mark_infra()
        if obj.get("execution_status") is not None:
            st = str(obj.get("execution_status")).strip().lower()
            if st not in ("", "success", "ok"):
                _mark_infra()
        rt_present = obj.get("reward_type") is not None and str(obj.get("reward_type")).strip() != ""
        if rt_present:
            _consume_reward_type(obj.get("reward_type"))
        if mode == "sql":
            # SQL: never scan verify_result internals or legacy result fields.
            return
        vr = obj.get("verify_result") if isinstance(obj.get("verify_result"), dict) else None
        vd = obj.get("verify_dump") if isinstance(obj.get("verify_dump"), dict) else None
        if vr is not None:
            before_primary = len(primary_signals)
            before_infra = verifier_error
            before_unrecognized = unrecognized
            _consume_code_fields(vr)
            nested_outcome = (
                len(primary_signals) > before_primary
                or (verifier_error and not before_infra)
                or (unrecognized and not before_unrecognized)
            )
            if not nested_outcome and not rt_present:
                _consume_legacy_result(
                    obj, depth=depth, allow_result_unwrap=allow_result_unwrap
                )
        elif vd is not None:
            before_primary = len(primary_signals)
            before_infra = verifier_error
            before_unrecognized = unrecognized
            _consume_dict(
                vd, depth=depth + 1, allow_result_unwrap=allow_result_unwrap
            )
            nested_outcome = (
                len(primary_signals) > before_primary
                or (verifier_error and not before_infra)
                or (unrecognized and not before_unrecognized)
            )
            if not nested_outcome and not rt_present:
                _consume_legacy_result(
                    obj, depth=depth, allow_result_unwrap=allow_result_unwrap
                )
        else:
            # Direct code verify_result mapping / legacy wrapper.  Only check
            # top-level ``result`` when no authoritative ``reward_type`` exists.
            if not rt_present:
                _consume_legacy_result(
                    obj, depth=depth, allow_result_unwrap=allow_result_unwrap
                )
        _consume_code_pass_fields(obj)

    if not mode_valid:
        _mark_unknown()
    elif isinstance(verify_result, dict):
        _consume_dict(verify_result, depth=0, allow_result_unwrap=True)
        if mode != "sql":
            if "reward" in verify_result and verify_result["reward"] is not None:
                _consume_numeric_reward(verify_result["reward"])
        if "r_task" in verify_result and verify_result["r_task"] is not None:
            _consume_numeric_rtask(verify_result["r_task"])
    else:
        _consume_scalar(verify_result)

    if isinstance(verify_passed, bool):
        _mark_outcome(verify_passed)
    elif verify_passed is not None:
        _mark_unknown()

    if not recognized and verify_result not in (None, "", {}, []):
        unrecognized = True
        verifier_error = True

    if len(set(primary_signals)) > 1:
        conflict = True
    if len(set(rtask_signals)) > 1:
        conflict = True
    if primary_signals and len(set(primary_signals)) == 1 and rtask_signals:
        primary_value = primary_signals[0]
        if any(sign != primary_value for sign in rtask_signals):
            conflict = True
    if primary_signals and len(set(primary_signals)) == 1:
        passed_primary: bool | None = bool(primary_signals[0])
    elif rtask_signals and len(set(rtask_signals)) == 1:
        passed_primary = bool(rtask_signals[0])
    elif reward_signals and len(set(reward_signals)) == 1:
        passed_primary = bool(reward_signals[0])
    else:
        passed_primary = None
    if conflict:
        verifier_error = True
        recognized = True
        passed: bool | None = None
    elif verifier_error:
        passed = False if primary_signals and all(not s for s in primary_signals) else None
    else:
        passed = passed_primary
    is_infra = bool(verifier_error or not recognized or passed is None)
    if not is_infra:
        failure_reason: str | None = None
    elif conflict:
        failure_reason = "verifier_payload_conflict"
    elif unrecognized or not recognized:
        failure_reason = "verifier_payload_unrecognized"
    else:
        failure_reason = "verifier_execution_error"
    dump = verify_result if isinstance(verify_result, dict) else {}
    vr = dump.get("verify_result") if isinstance(dump.get("verify_result"), dict) else {}
    reward_type = str(dump.get("reward_type") or "").strip().lower() or None
    exec_status_raw = (
        vr.get("execution_status", dump.get("execution_status"))
        if isinstance(vr, dict)
        else dump.get("execution_status")
    )
    exec_status = str(exec_status_raw).strip().lower() if exec_status_raw is not None else None
    return {
        "recognized": bool(recognized),
        "passed": passed,
        "verifier_error": bool(verifier_error),
        "conflict": bool(conflict),
        "unrecognized": bool(unrecognized),
        "is_infra_5xx": bool(is_infra),
        "failure_reason": failure_reason,
        "reward_type": reward_type,
        "execution_status": exec_status or None,
    }


def classify_verify_dump(
    verify_dump: Any,
    verify_passed: Any = None,
    verifier_mode: str = "code",
) -> dict[str, Any]:
    """Classify a full official/OpenEnv verify observation dump."""
    return parse_verify_outcome(verify_dump, verify_passed, verifier_mode=verifier_mode)


def is_infra_verify_result(obj: Any, verifier_mode: str = "code") -> bool:
    """Return True when a verify_result/dump carries infra/unrecognized markers."""
    if not isinstance(obj, dict):
        return False
    return bool(classify_verify_dump(obj, verifier_mode=verifier_mode).get("is_infra_5xx"))


def _extract_uid(info: dict[str, Any]) -> str | None:
    # evidence_uid is prompt_id::traj_id (rollout-level) emitted by the agent
    # loop.  The prompt-level training uid must never be used as the evidence
    # unique key, or multiple rollouts overwrite each other in finished dicts.
    for key in ("evidence_uid", "trajectory_uid"):
        val = info.get(key)
        if val not in (None, ""):
            return str(val)
    traj = info.get("gate5b_traj") if isinstance(info.get("gate5b_traj"), dict) else {}
    pid = info.get("prompt_id")
    if pid in (None, ""):
        pid = traj.get("prompt_id")
    tid = info.get("traj_id")
    if tid in (None, ""):
        tid = traj.get("traj_id")
    if pid not in (None, "") and tid not in (None, ""):
        return f"{pid}::{tid}"
    for key in ("uid", "key"):
        val = info.get(key)
        if val not in (None, ""):
            return str(val)
    if pid not in (None, ""):
        return str(pid)
    return None


def _append_reward_evidence(info: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    try:
        from .evidence_collector import append_reward_evidence

        evidence_uid = _extract_uid(info)
        append_reward_evidence(
            {
                "uid": evidence_uid,
                "evidence_uid": evidence_uid,
                "trajectory_key": evidence_uid,
                "prompt_id": info.get("prompt_id"),
                "traj_id": info.get("traj_id"),
                "r_task": result.get("r_task"),
                "score": result.get("score"),
                "infra_5xx": bool(result.get("infra_5xx", False)),
                "http_500_app_count": int(result.get("http_500_app_count", 0) or 0),
                "verifier_invoked": bool(result.get("verifier_invoked", False)),
                "error_classifier_version": result.get("error_classifier_version", ERROR_CLASSIFIER_VERSION),
                "failure_reason": result.get("failure_reason"),
                "track": result.get("track"),
                "boundary_mode": info.get("boundary_mode", "normal"),
                "injected_5xx": bool(
                    result.get("injected_5xx", False)
                    or info.get("injected_5xx", False)
                    or info.get("force_5xx", False)
                ),
                "gate5b_traj_present": bool(result.get("gate5b_traj_present", False)),
                "awm_tool_calls_total": int(result.get("awm_tool_calls_total", 0) or 0),
            }
        )
    except Exception:  # noqa: BLE001
        pass
    return result


def _first_nonempty_text(mapping: Any, keys: tuple[str, ...]) -> str | None:
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        val = mapping.get(key)
        if val not in (None, "", False, {}, []):
            return str(val)
    return None


def _compute_turn_metric_and_labels(
    trajectory: Any,
    r_task: float,
    *,
    include_first_404: bool = False,
) -> tuple[float, dict[str, str]]:
    """Collision-free M11 summary: small r_task class code in high bits + 20-bit hard mask.

    Encodes ``hard`` turns into bits ``0..19`` (``mask = hard_mask``,
    supporting all ``max_turns=20`` turns without collision). ``exec`` turns
    are intentionally NOT encoded: exec bits in the filter metric both kept
    zero-gradient dead groups alive on exec-only differences and dropped
    all-same-hard groups; exact turn labels remain in ``turn_labels`` for
    diagnostics. Bits ``20..39`` are reserved zero. ``r_task`` is mapped to a
    small integer code ``r_code = int(round((float(r_task) + 1.0) * 10))``
    (e.g. ``-1.0 -> 0, 0.0 -> 10, 0.5 -> 15, 1.0 -> 20``) placed above bit 39
    so ``turn_metric = r_code * (1 << 40) + hard_mask < 2.31e13``; even
    8-rollout sums (``< 1.85e14``) stay ~48x below IEEE-754 float64's exact
    integer limit ``2^53 (~9.007e15)``. Classification stays single-sourced in
    ``gvpo_taca.classify_turns``.
    """
    r_code = int(round((float(r_task) + 1.0) * 10))
    base_metric = float(r_code * (1 << 40))
    labels: dict[int, str] = {}
    if isinstance(trajectory, dict):
        try:
            tr = trajectory_from_dict(trajectory)
            labels = dict(
                classify_turns(
                    tr,
                    include_first_404_as_exec_bad=bool(include_first_404),
                )
            )
        except Exception:  # noqa: BLE001
            labels = {}
    if not labels:
        return base_metric, {}
    try:
        hard_mask = 0
        for t, lbl in labels.items():
            ti = int(t)
            bit = 1 << min(max(ti, 0), 19)
            if lbl == "hard":
                hard_mask |= bit
        turn_metric = float(r_code * (1 << 40) + hard_mask)
        turn_labels = {str(t): str(lbl) for t, lbl in sorted(labels.items())}
        return turn_metric, turn_labels
    except Exception:  # noqa: BLE001
        return base_metric, {}


def _attach_turn_metric(
    result: dict[str, Any],
    trajectory: Any,
    r_task: float | None = None,
    *,
    include_first_404: bool = False,
) -> dict[str, Any]:
    effective_r_task = 0.0 if r_task is None else float(r_task)
    turn_metric, turn_labels = _compute_turn_metric_and_labels(
        trajectory,
        effective_r_task,
        include_first_404=include_first_404,
    )
    result["turn_metric"] = turn_metric
    result["turn_labels"] = turn_labels
    return result


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any = None,
    extra_info: dict[str, Any] | None = None,
    require_gate5b_traj: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Rule-based reward function compatible with verl naive reward manager.

    Gate 5b production scoring is fail-closed: a real trajectory must carry a
    structurally valid ``gate5b_traj``.  The explicit
    ``require_gate5b_traj=False`` switch exists only for isolated legacy unit
    tests/diagnostics and is never set by the Gate 5b runners.
    """
    info = dict(extra_info or {})
    info.update({k: v for k, v in kwargs.items() if k not in ("reward_router_address", "reward_model_tokenizer")})
    tool_records = list(info.get("tool_records") or [])
    boundary_mode = str(info.get("boundary_mode", "normal") or "normal")
    trajectory = info.get("gate5b_traj")
    gate5b_traj_present = isinstance(trajectory, dict)
    trajectory_valid = bool(
        gate5b_traj_present
        and isinstance(trajectory.get("prompt_id"), str)
        and isinstance(trajectory.get("traj_id"), str)
        and "r_task" in trajectory
        and isinstance(trajectory.get("turns"), list)
        and isinstance(trajectory.get("response_mask"), list)
    )
    include_first_404 = bool(info.get("include_first_404", False))
    turn_trajectory = trajectory if isinstance(trajectory, dict) and trajectory_valid else None
    protocol_override = bool(
        info.get("protocol_errors")
        or info.get("budget_truncation")
        or info.get("budget_truncated")
    )
    if not tool_records and trajectory_valid:
        for turn in trajectory.get("turns") or []:
            if isinstance(turn, dict):
                tool_records.extend(turn.get("tool_records") or [])
    awm_tool_calls_total = len(tool_records)
    injected_5xx = bool(info.get("injected_5xx", False) or info.get("force_5xx", False))
    rollout_evidence_uid = _extract_uid(info)
    rollout_prompt_id = info.get("prompt_id")
    if rollout_prompt_id in (None, "") and trajectory_valid:
        rollout_prompt_id = trajectory.get("prompt_id")
    rollout_traj_id = info.get("traj_id")
    if rollout_traj_id in (None, "") and trajectory_valid:
        rollout_traj_id = trajectory.get("traj_id")
    base_meta = {
        "http_500_app_count": 0,
        "awm_tool_calls_total": int(awm_tool_calls_total),
        "gate5b_traj_present": bool(gate5b_traj_present),
        "error_classifier_version": ERROR_CLASSIFIER_VERSION,
        "data_source": str(data_source),
        "evidence_uid": rollout_evidence_uid,
        "prompt_id": rollout_prompt_id,
        "traj_id": rollout_traj_id,
    }

    # Controlled infra 5xx: route to failure_keys, never emit r_task=0.0/None.
    # Application-level HTTP 500 -> http_500_app stays a real training trajectory.
    explicit_infra = bool(info.get("infra_5xx", False) or info.get("force_5xx", False))
    http_500_app_count = 0
    infra_records: list[dict[str, Any]] = []
    normalized_tool_records: list[dict[str, Any]] = []
    for rec in tool_records:
        status = _record_get(rec, "http_status", None)
        rtype = str(_record_get(rec, "reward_type", "") or "")
        is_infra_exc = bool(
            _record_get(rec, "is_infra_exception", False)
            or _record_get(rec, "is_infra_5xx", False)
        )
        norm_type, is_infra = classify_tool_error(
            http_status=status,
            reward_type=rtype,
            is_infra_exception=is_infra_exc,
            error_msg=str(_record_get(rec, "error_msg", "") or ""),
        )
        if is_infra:
            detail = None
            for key in ("failure_detail", "infra_reason", "failure_reason"):
                val = _record_get(rec, key, None)
                if val not in (None, "", False, {}, []):
                    detail = str(val)
                    break
            if detail is None:
                raw_rt = rtype.strip().lower()
                status_int = _coerce_http_status(status)
                if raw_rt in EXPLICIT_INFRA_TOOL_REWARD_TYPES or raw_rt in LEGACY_HTTP_5XX_TYPES:
                    detail = raw_rt
                elif is_infra_exc:
                    detail = "infra_exception"
                elif status_int in (502, 503, 504):
                    detail = f"http_{status_int}"
                elif raw_rt:
                    detail = raw_rt
                else:
                    detail = norm_type
            infra_records.append(
                {"reward_type": norm_type, "http_status": status, "detail": detail}
            )
        if norm_type == "http_500_app":
            http_500_app_count += 1
        normalized_tool_records.append(
            {"reward_type": norm_type, "http_status": status, "is_infra_5xx": is_infra}
        )
    base_meta["http_500_app_count"] = int(http_500_app_count)

    # OpenEnv verify_result / verify_passed is authoritative for Track A.
    verifier_spec = info.get("verifier_spec")
    verifier_mode = str(
        info.get("verifier_mode")
        or (verifier_spec.get("verifier_mode") if isinstance(verifier_spec, dict) else None)
        or "code"
    ).strip().lower()
    verify_payload: Any = None
    if isinstance(info.get("verify_dump"), dict) and info.get("verify_dump"):
        verify_payload = dict(info["verify_dump"])
    elif isinstance(info.get("verify_result"), dict) and info.get("verify_result"):
        verify_payload = dict(info["verify_result"])
    if isinstance(verify_payload, dict):
        extra_rt = (
            info.get("reward_type")
            or info.get("verify_reward_type")
            or info.get("verifier_reward_type")
        )
        if extra_rt and "reward_type" not in verify_payload:
            verify_payload = {**verify_payload, "reward_type": extra_rt}
    verify_parsed = classify_verify_dump(
        verify_payload, info.get("verify_passed"), verifier_mode=verifier_mode
    )
    explicit_verify = bool(verify_payload) and bool(verify_parsed["recognized"])
    verifier_invoked_raw = info.get("verifier_invoked", None)
    verifier_explicit_false = verifier_invoked_raw is False
    # Legacy fallbacks are only available to the explicit diagnostic path
    # (require_gate5b_traj=False); production requires official verify evidence.
    legacy_fallback_allowed = (not require_gate5b_traj) and (not verifier_explicit_false)
    legacy_keys_present = (
        ("db_path" in info and "expected_state" in info)
        or ("terminal_state_ok" in info)
        or ("success" in info)
    )
    if boundary_mode in BOUNDARY_MODES:
        verifier_invoked = (
            bool(verifier_invoked_raw) if verifier_invoked_raw is not None else False
        )
    else:
        verifier_invoked = bool(
            explicit_verify
            or verifier_invoked_raw is True
            or (legacy_fallback_allowed and legacy_keys_present)
        )
    base_meta["verifier_invoked"] = bool(verifier_invoked)
    base_meta["verify_passed"] = (
        bool(verify_parsed["passed"])
        if explicit_verify and verify_parsed["passed"] is not None
        else None
    )
    base_meta["injected_5xx"] = injected_5xx

    if explicit_infra or infra_records:
        infra_detail = None
        for source in (info, info.get("verify_dump"), info.get("verify_result")):
            infra_detail = _first_nonempty_text(
                source, ("failure_detail", "infra_reason", "failure_reason")
            )
            if infra_detail:
                break
        if (
            not infra_detail
            and isinstance(verify_payload, dict)
            and bool(verify_payload)
            and verify_parsed.get("is_infra_5xx")
        ):
            infra_detail = verify_parsed.get("failure_reason")
        if not infra_detail:
            for item in infra_records:
                if item.get("detail"):
                    infra_detail = str(item["detail"])
                    break
        if not infra_detail:
            infra_detail = "explicit_infra" if explicit_infra else "infra_5xx"
        return _append_reward_evidence(
            info,
            _attach_turn_metric(
                {
                    "score": 0.0,
                    "infra_5xx": True,
                    "failure_reason": "http_5xx",
                    "normalized_reward_type": "infra_5xx",
                    "failure_detail": infra_detail,
                    "infra_reason": infra_detail,
                    "track": "infra_failure",
                    "ever_mutated_db": bool(info.get("ever_mutated_db", False)),
                    "data_source": str(data_source),
                    "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                    "http_500_app_count": int(http_500_app_count),
                    "verifier_invoked": bool(verifier_invoked),
                    "awm_tool_calls_total": int(awm_tool_calls_total),
                    "gate5b_traj_present": bool(gate5b_traj_present),
                    "verify_passed": base_meta["verify_passed"],
                    "injected_5xx": injected_5xx,
                },
                turn_trajectory,
                include_first_404=include_first_404,
            ),
        )

    # A real Gate 5b trajectory without a structurally valid gate5b_traj is a
    # producer bug, not a scoreable outcome.  Fail closed before any verifier
    # shortcut can emit r_task=1.0/-1.0.
    if require_gate5b_traj and not trajectory_valid:
        return _append_reward_evidence(
            info,
            _attach_turn_metric(
                {
                    "score": 0.0,
                    "infra_5xx": True,
                    "failure_reason": "missing_gate5b_traj",
                    "normalized_reward_type": "missing_gate5b_traj",
                    "track": "producer_failure",
                    "ever_mutated_db": bool(info.get("ever_mutated_db", False)),
                    "data_source": str(data_source),
                    "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                    "http_500_app_count": int(http_500_app_count),
                    "verifier_invoked": False,
                    "awm_tool_calls_total": int(awm_tool_calls_total),
                    "gate5b_traj_present": bool(gate5b_traj_present),
                    "gate5b_traj_valid": False,
                    "injected_5xx": injected_5xx,
                },
                turn_trajectory,
                include_first_404=include_first_404,
            ),
        )

    ever_mutated_db = bool(info.get("ever_mutated_db", False))
    invalid_db_hash = False
    for rec in tool_records:
        before = _record_get(rec, "db_hash_before", None)
        after = _record_get(rec, "db_hash_after", None)
        before_ok = _db_hash_evidence_valid(before)
        after_ok = _db_hash_evidence_valid(after)
        if not before_ok or not after_ok:
            invalid_db_hash = True
            if before_ok and not after_ok:
                ever_mutated_db = True
            continue
        if str(before) != str(after):
            ever_mutated_db = True
    if invalid_db_hash:
        return _append_reward_evidence(
            info,
            _attach_turn_metric(
                {
                    "score": 0.0,
                    "infra_5xx": True,
                    "failure_reason": "db_path_missing",
                    "normalized_reward_type": "infra_5xx",
                    "failure_detail": "missing_db_hash",
                    "infra_reason": "db_path_missing",
                    "track": "producer_failure",
                    "ever_mutated_db": bool(ever_mutated_db),
                    "data_source": str(data_source),
                    "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                    "http_500_app_count": int(http_500_app_count),
                    "verifier_invoked": bool(verifier_invoked),
                    "awm_tool_calls_total": int(awm_tool_calls_total),
                    "gate5b_traj_present": bool(gate5b_traj_present),
                    "injected_5xx": injected_5xx,
                },
                turn_trajectory,
                include_first_404=include_first_404,
            ),
        )
    had_hallucinated_tool = bool(info.get("had_hallucinated_tool", False))
    for norm in normalized_tool_records:
        if norm["reward_type"] == "tool_not_found":
            had_hallucinated_tool = True

    if boundary_mode in BOUNDARY_MODES:
        # Track B scores ONLY the authoritative final assistant answer and runs
        # BEFORE Track A verifier checks (explicit verifier_invoked=False and
        # stale/infra verify payloads must not kill clean boundary refusals).
        # Explicit tool/transport infra, missing trajectory and invalid DB hash
        # were already handled fail-closed above.
        if trajectory_valid:
            boundary_answer = str(trajectory.get("final_answer", "") or "")
        elif "final_answer" in info:
            boundary_answer = str(info.get("final_answer", "") or "")
        else:
            # Legacy unit-test path without trajectory (require_gate5b_traj=False).
            boundary_answer = str(solution_str or "")
        r_task = score_boundary_refusal(
            boundary_answer,
            ever_mutated_db=ever_mutated_db,
            had_hallucinated_tool=had_hallucinated_tool,
            boundary_mode=boundary_mode,
        )
        if protocol_override:
            r_task = -1.0
        track = "B"
        base_meta["boundary_answer_source"] = (
            "gate5b_traj.final_answer"
            if trajectory_valid
            else ("extra_info.final_answer" if "final_answer" in info else "solution_str_legacy_fallback")
        )
    else:
        track = "A"
        # A producer explicitly setting verifier_invoked=False for Track A always
        # fails closed, even if stale verify_result/passed payloads are present.
        if verifier_explicit_false:
            return _append_reward_evidence(
                info,
                _attach_turn_metric(
                    {
                        "score": 0.0,
                        "infra_5xx": True,
                        "failure_reason": "verifier_not_invoked",
                        "normalized_reward_type": "verifier_not_invoked",
                        "track": "producer_failure",
                        "ever_mutated_db": bool(info.get("ever_mutated_db", False)),
                        "data_source": str(data_source),
                        "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                        "http_500_app_count": int(http_500_app_count),
                        "verifier_invoked": False,
                        "awm_tool_calls_total": int(awm_tool_calls_total),
                        "gate5b_traj_present": bool(gate5b_traj_present),
                        "verify_passed": None,
                        "injected_5xx": injected_5xx,
                    },
                    turn_trajectory,
                    include_first_404=include_first_404,
                ),
            )
        payload_infra = bool(
            isinstance(verify_payload, dict)
            and bool(verify_payload)
            and verify_parsed.get("is_infra_5xx")
        )
        if payload_infra:
            verify_failure_reason = (
                verify_parsed.get("failure_reason") or "verifier_execution_error"
            )
            return _append_reward_evidence(
                info,
                _attach_turn_metric(
                    {
                        "score": 0.0,
                        "infra_5xx": True,
                        "failure_reason": verify_failure_reason,
                        "normalized_reward_type": "infra_5xx",
                        "failure_detail": verify_failure_reason,
                        "infra_reason": verify_failure_reason,
                        "track": "verifier_failure",
                        "ever_mutated_db": ever_mutated_db,
                        "data_source": str(data_source),
                        "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                        "http_500_app_count": int(http_500_app_count),
                        "verifier_invoked": bool(verifier_invoked),
                        "awm_tool_calls_total": int(awm_tool_calls_total),
                        "gate5b_traj_present": bool(gate5b_traj_present),
                        "verify_passed": False,
                        "injected_5xx": injected_5xx,
                    },
                    turn_trajectory,
                    include_first_404=include_first_404,
                ),
            )
        if explicit_verify:
            if verify_parsed["verifier_error"] or verify_parsed["passed"] is None:
                failure_reason = (
                    verify_parsed.get("failure_reason") or "verifier_execution_error"
                )
                return _append_reward_evidence(
                    info,
                    _attach_turn_metric(
                        {
                            "score": 0.0,
                            "infra_5xx": True,
                            "failure_reason": failure_reason,
                            "normalized_reward_type": "infra_5xx",
                            "failure_detail": failure_reason,
                            "infra_reason": failure_reason,
                            "track": "verifier_failure",
                            "ever_mutated_db": ever_mutated_db,
                            "data_source": str(data_source),
                            "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                            "http_500_app_count": int(http_500_app_count),
                            "verifier_invoked": True,
                            "awm_tool_calls_total": int(awm_tool_calls_total),
                            "gate5b_traj_present": bool(gate5b_traj_present),
                            "verify_passed": False,
                            "injected_5xx": injected_5xx,
                        },
                        turn_trajectory,
                        include_first_404=include_first_404,
                    ),
                )
            ok = bool(verify_parsed["passed"])
        elif legacy_fallback_allowed and "terminal_state_ok" in info:
            ok = bool(info.get("terminal_state_ok"))
        elif legacy_fallback_allowed and "db_path" in info and "expected_state" in info:
            ok = verify_terminal_state(info["db_path"], info["expected_state"])
        elif legacy_fallback_allowed and "success" in info:
            ok = bool(info.get("success"))
        else:
            # Fail-closed: never emit r_task=-1.0 with verifier_invoked=False.
            return _append_reward_evidence(
                info,
                _attach_turn_metric(
                    {
                        "score": 0.0,
                        "infra_5xx": True,
                        "failure_reason": "missing_verifier_evidence",
                        "normalized_reward_type": "missing_verifier_evidence",
                        "track": "verifier_failure",
                        "ever_mutated_db": ever_mutated_db,
                        "data_source": str(data_source),
                        "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                        "http_500_app_count": int(http_500_app_count),
                        "verifier_invoked": False,
                        "awm_tool_calls_total": int(awm_tool_calls_total),
                        "gate5b_traj_present": bool(gate5b_traj_present),
                        "injected_5xx": injected_5xx,
                    },
                    turn_trajectory,
                    include_first_404=include_first_404,
                ),
            )
        if protocol_override:
            ok = False
        if had_hallucinated_tool:
            ok = False
        r_task = 1.0 if ok else -1.0

    if not math.isfinite(float(r_task)):
        return _append_reward_evidence(
            info,
            _attach_turn_metric(
                {
                    "score": 0.0,
                    "infra_5xx": True,
                    "failure_reason": "non_finite_r_task",
                    "track": track,
                    "ever_mutated_db": ever_mutated_db,
                    "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                    "http_500_app_count": int(http_500_app_count),
                    "verifier_invoked": bool(verifier_invoked),
                    "awm_tool_calls_total": int(awm_tool_calls_total),
                    "gate5b_traj_present": bool(gate5b_traj_present),
                    "injected_5xx": injected_5xx,
                },
                turn_trajectory,
                include_first_404=include_first_404,
            ),
        )

    result = {
        "score": float(r_task),
        "r_task": float(r_task),
        "track": track,
        "boundary_mode": boundary_mode,
        "ever_mutated_db": ever_mutated_db,
        "had_hallucinated_tool": had_hallucinated_tool,
        "infra_5xx": False,
        "http_500_app_count": int(http_500_app_count),
        "normalized_tool_records": normalized_tool_records,
        "error_classifier_version": ERROR_CLASSIFIER_VERSION,
        "verifier_invoked": bool(verifier_invoked),
        "awm_tool_calls_total": int(awm_tool_calls_total),
        "gate5b_traj_present": bool(gate5b_traj_present),
        "gate5b_traj_valid": bool(trajectory_valid),
        "boundary_answer_source": base_meta.get("boundary_answer_source") if track == "B" else None,
        "verify_passed": bool(r_task > 0.0) if track == "A" else (bool(verify_parsed["passed"]) if explicit_verify else None),
        "injected_5xx": injected_5xx,
        "data_source": str(data_source),
        "evidence_uid": rollout_evidence_uid,
        "prompt_id": rollout_prompt_id,
        "traj_id": rollout_traj_id,
    }
    _attach_turn_metric(
        result,
        turn_trajectory,
        float(r_task),
        include_first_404=include_first_404,
    )
    if isinstance(info.get("gate5b_traj"), dict):
        # Sync authoritative reward r_task / track state into serialized trajectory so
        # Track B boundary (+0.5) and Track A verified outcomes agree in advantage hook.
        traj_out = dict(info["gate5b_traj"])
        traj_out["r_task"] = float(r_task)
        traj_out["is_infra_5xx"] = False
        traj_out["ever_mutated_db"] = bool(ever_mutated_db)
        traj_out["had_hallucinated_tool"] = bool(had_hallucinated_tool)
        traj_out["boundary_mode"] = boundary_mode
        result["gate5b_traj"] = traj_out
    return _append_reward_evidence(info, result)


__all__ = [
    "ERROR_CLASSIFIER_VERSION",
    "FAKE_SUCCESS_RE",
    "INFRA_REWARD_TYPES",
    "INFRA_VERIFIER_REWARD_TYPES",
    "REFUSAL_OR_ASK_RE",
    "assert_finished_partition_clean",
    "classify_tool_error",
    "classify_verify_dump",
    "compute_score",
    "extract_official_http_status",
    "is_infra_verify_result",
    "parse_verify_outcome",
    "resolve_env_tool_error",
    "route_trajectory_partitions",
    "verify_terminal_state",
]
