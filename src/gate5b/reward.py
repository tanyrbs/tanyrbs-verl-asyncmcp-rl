"""Deterministic dual-track reward + controlled 5xx isolation for Gate 5b.

Track A (solvable stateful execution): terminal validator +1.0 else -1.0.
Track B (boundary refusal/ask, 3 subclasses): +0.5 clean refusal else -1.0.
Controlled infra 5xx carries ``infra_5xx=True`` and NO ``r_task`` key; the
patched ``agent_loop_tq.py`` raises before TransferQueue put so the session
is tagged SESSION_FAILURE -> PROMPT_FAILURE -> ``failure_keys`` and never
enters the finished partition with ``r_task=0.0`` or ``None``.
"""

from __future__ import annotations

import math
import os
import sqlite3
from pathlib import Path
from typing import Any

try:  # package import (verl custom_reward_function loader)
    from .gvpo_taca import FAKE_SUCCESS_RE, REFUSAL_OR_ASK_RE, score_boundary_refusal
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
    from gate5b.gvpo_taca import FAKE_SUCCESS_RE, REFUSAL_OR_ASK_RE, score_boundary_refusal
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


def classify_tool_error(
    http_status: int | None = None,
    reward_type: str = "",
    is_infra_exception: bool = False,
    error_msg: str = "",
) -> tuple[str, bool]:
    """Deterministic tool error classifier (``gate5b_errcls_v1``).

    Returns ``(normalized_reward_type, is_infra_5xx)``.

    - Infrastructure failures ONLY: explicit ``is_infra_exception=True``,
      explicit infra reward types (``infra_5xx`` / ``http_5xx_infra`` /
      ``transport_timeout`` / ``server_crash`` / official ``server_error`` /
      ``timeout`` / ``no_verifier`` / ``judge_error`` / ``verifier_error``),
      HTTP ``502/503/504``, or legacy ``http_5xx`` when ``http_status`` is None
      or 502/503/504.
    - Structured HTTP ``500`` (without explicit infra markers) is
      application-level ``http_500_app`` and is NOT an infra 5xx.
    - Arbitrary ``error_msg`` / tool_result payloads are NEVER substring-matched.
    """
    del error_msg  # intentionally unused: no free-text substring classification
    rtype = str(reward_type or "").strip().lower()
    status: int | None
    if http_status is None or isinstance(http_status, bool):
        status = None
    else:
        try:
            status = int(http_status)
        except (TypeError, ValueError):
            status = None

    if bool(is_infra_exception) or rtype in INFRA_REWARD_TYPES:
        return "infra_5xx", True
    if status in (502, 503, 504):
        return "infra_5xx", True
    if rtype in LEGACY_HTTP_5XX_TYPES:
        if status is None or status in (502, 503, 504):
            return "infra_5xx", True
        if status == 500:
            return "http_500_app", False
        return (rtype or (f"http_{status}" if status is not None else "error")), False
    if status == 500:
        return "http_500_app", False
    if rtype == "http_500_app":
        return "http_500_app", False
    # Structured 4xx status is authoritative even when the transport left the
    # generic reward_type="ok": never let that mask a real client error.
    if status is not None and 400 <= status <= 499:
        if rtype and rtype not in {"ok", "success"}:
            return rtype, False
        if status == 404:
            return "http_404", False
        return "http_4xx", False
    if rtype and rtype != "ok":
        return rtype, False
    if status is not None and 200 <= status <= 299:
        return "ok", False
    if status is not None:
        return f"http_{status}", False
    return "ok", False


def verify_terminal_state(db_path: str | os.PathLike[str], expected_state: Any) -> bool:
    """Read-only SQLite terminal state verifier.

    ``expected_state`` may be:
      - a dict ``{table_name: rows}`` where rows is a sequence of tuples or dicts
        compared order-insensitively (rows sorted canonically);
      - a callable taking a ``sqlite3.Connection`` and returning bool;
      - ``None`` -> only checks that the DB file exists and is readable.
    """
    path = Path(db_path)
    if not path.exists():
        return False
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error:
        return False
    try:
        conn.row_factory = sqlite3.Row
        if expected_state is None:
            conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()
            return True
        if callable(expected_state):
            return bool(expected_state(conn))
        if not isinstance(expected_state, dict):
            return False
        for table, expected_rows in expected_state.items():
            try:
                cur = conn.execute(f'SELECT * FROM "{table}"')
                actual_rows = [tuple(row) for row in cur.fetchall()]
            except sqlite3.Error:
                return False
            expected_norm = []
            for row in expected_rows:
                if isinstance(row, dict):
                    expected_norm.append(tuple(row.values()))
                else:
                    expected_norm.append(tuple(row))
            if sorted(actual_rows, key=repr) != sorted(expected_norm, key=repr):
                return False
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def _record_get(rec: Any, key: str, default: Any = None) -> Any:
    if isinstance(rec, dict):
        return rec.get(key, default)
    return getattr(rec, key, default)


def parse_verify_outcome(verify_result: Any = None, verify_passed: Any = None) -> dict[str, Any]:
    """Parse OpenEnv ``verify_result`` / ``verify_passed`` into a track-A outcome.

    Recognizes official OpenEnv verifier payloads such as
    ``{"result": "complete", "execution_status": "success"}`` (nested under
    ``verify_result``/``verify_dump`` too as well as direct bool / reward_type
    forms).  Never guesses a pass; unrecognized payloads return
    ``recognized=False`` so callers fail closed.
    """
    recognized = False
    passed: bool | None = None
    verifier_error = False

    def _consume(obj: Any) -> None:
        nonlocal recognized, passed, verifier_error
        if obj is None:
            return
        if isinstance(obj, bool):
            recognized = True
            passed = obj if passed is None else passed
            return
        if isinstance(obj, (int, float)) and not isinstance(obj, bool):
            recognized = True
            passed = bool(float(obj) > 0.0) if passed is None else passed
            return
        if isinstance(obj, str):
            low = obj.strip().lower()
            if low:
                recognized = True
                if passed is None:
                    passed = low in {"complete", "1", "true", "pass", "passed", "success", "ok"}
            return
        if not isinstance(obj, dict):
            return
        # Unwrap nested verify_dump / verify_result payloads.
        for nested_key in ("verify_dump", "verify_result"):
            nested = obj.get(nested_key)
            if isinstance(nested, dict) and nested is not obj:
                _consume(nested)
        exec_st = obj.get("execution_status")
        if exec_st is not None:
            st = str(exec_st).strip().lower()
            if st not in ("", "success", "ok"):
                verifier_error = True
                recognized = True
                if passed is None:
                    passed = False
        # Partial judge_error payloads carry only {"error": ...} with no
        # execution_status; any non-empty verifier error marker is infra.
        err_obj = obj.get("error")
        if err_obj not in (None, "", False, {}, []):
            verifier_error = True
            recognized = True
            if passed is None:
                passed = False
        for key in ("verify_passed", "passed"):
            if key in obj and isinstance(obj[key], bool):
                recognized = True
                passed = obj[key]
        if "success" in obj and isinstance(obj["success"], bool):
            recognized = True
            if passed is None:
                passed = obj["success"]
        rt = obj.get("reward_type")
        if rt is not None and str(rt).strip():
            rtl = str(rt).strip().lower()
            recognized = True
            if rtl in INFRA_VERIFIER_REWARD_TYPES:
                verifier_error = True
                if passed is None:
                    passed = False
            elif passed is None:
                if rtl in {"complete", "pass", "passed", "success", "ok", "true", "1"}:
                    passed = True
                elif rtl in {"fail", "failed", "incomplete", "error", "false", "0"}:
                    passed = False
        if "result" in obj:
            res = str(obj["result"]).strip().lower()
            if res:
                recognized = True
                if res in INFRA_VERIFIER_REWARD_TYPES or res == "error":
                    verifier_error = True
                    if passed is None:
                        passed = False
                elif passed is None:
                    if res in {"complete", "1", "true", "pass", "passed", "success", "ok"}:
                        passed = True
                    elif res in {"fail", "failed", "incomplete", "false", "0"}:
                        passed = False
        if "reward" in obj and obj["reward"] is not None:
            try:
                rw = float(obj["reward"])
            except (TypeError, ValueError):
                rw = None
            if rw is not None and math.isfinite(rw):
                recognized = True
                if passed is None:
                    passed = rw >= 0.99
        if "r_task" in obj and obj["r_task"] is not None:
            try:
                rv = float(obj["r_task"])
            except (TypeError, ValueError):
                rv = None
            if rv is not None and math.isfinite(rv):
                recognized = True
                if passed is None:
                    passed = rv > 0.0

    _consume(verify_result)
    if isinstance(verify_passed, bool):
        recognized = True
        passed = verify_passed
    return {
        "recognized": bool(recognized),
        "passed": bool(passed) if passed is not None else None,
        "verifier_error": bool(verifier_error),
    }


def classify_verify_dump(verify_dump: Any, verify_passed: Any = None) -> dict[str, Any]:
    """Classify an official/OpenEnv verify observation dump (infra vs task outcome)."""
    dump = verify_dump if isinstance(verify_dump, dict) else {}
    vr = dump.get("verify_result") if isinstance(dump.get("verify_result"), dict) else {}
    parsed = parse_verify_outcome(dump, verify_passed)
    reward_type = str(
        dump.get("reward_type")
        or vr.get("reward_type")
        or (dump.get("verify_result") if isinstance(dump.get("verify_result"), dict) else {}).get("reward_type")
        or ""
    ).strip().lower()
    exec_st = str(
        vr.get("execution_status", dump.get("execution_status", "success")) or ""
    ).strip().lower()
    is_infra = bool(
        dump.get("is_infra_5xx", False)
        or parsed.get("verifier_error")
        or reward_type in INFRA_VERIFIER_REWARD_TYPES
        or exec_st not in ("success", "ok", "")
    )
    return {
        **parsed,
        "reward_type": reward_type or None,
        "execution_status": exec_st or None,
        "is_infra_5xx": bool(is_infra),
    }


def is_infra_verify_result(obj: Any) -> bool:
    """Return True when a verify_result/dump carries official infra markers."""
    if not isinstance(obj, dict):
        return False
    if bool(obj.get("is_infra_5xx", False)):
        return True
    rt = str(obj.get("reward_type", "") or "").strip().lower()
    if rt in INFRA_VERIFIER_REWARD_TYPES:
        return True
    return bool(parse_verify_outcome(obj).get("verifier_error"))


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
            infra_records.append({"reward_type": norm_type, "http_status": status})
        if norm_type == "http_500_app":
            http_500_app_count += 1
        normalized_tool_records.append(
            {"reward_type": norm_type, "http_status": status, "is_infra_5xx": is_infra}
        )
    base_meta["http_500_app_count"] = int(http_500_app_count)

    # OpenEnv verify_result / verify_passed is authoritative for Track A.
    verify_payload = info.get("verify_result")
    if (not isinstance(verify_payload, dict) or not verify_payload) and isinstance(
        info.get("verify_dump"), dict
    ):
        verify_payload = info.get("verify_dump")
    if isinstance(verify_payload, dict):
        extra_rt = info.get("reward_type") or info.get("verify_reward_type")
        if extra_rt and "reward_type" not in verify_payload:
            verify_payload = {**verify_payload, "reward_type": extra_rt}
    verify_parsed = parse_verify_outcome(verify_payload, info.get("verify_passed"))
    explicit_verify = bool(verify_parsed["recognized"])
    # A producer explicitly setting verifier_invoked=False must fail closed instead
    # of being rescued by stale terminal_state_ok/success keys; legacy callers that
    # omit the flag keep the previous fallback behaviour.
    verifier_allowed = info.get("verifier_invoked", True) is not False
    verifier_invoked = bool(
        boundary_mode in BOUNDARY_MODES
        or explicit_verify
        or (
            verifier_allowed
            and (
                ("db_path" in info and "expected_state" in info)
                or ("terminal_state_ok" in info)
                or ("success" in info)
            )
        )
    )
    base_meta["verifier_invoked"] = bool(verifier_invoked)
    base_meta["verify_passed"] = bool(verify_parsed["passed"]) if explicit_verify else None
    base_meta["injected_5xx"] = injected_5xx

    if explicit_infra or infra_records:
        return _append_reward_evidence(
            info,
            {
                "score": 0.0,
                "infra_5xx": True,
                "failure_reason": "http_5xx",
                "normalized_reward_type": "infra_5xx",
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
        )

    # A real Gate 5b trajectory without a structurally valid gate5b_traj is a
    # producer bug, not a scoreable outcome.  Fail closed before any verifier
    # shortcut can emit r_task=1.0/-1.0.
    if require_gate5b_traj and not trajectory_valid:
        return _append_reward_evidence(
            info,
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
        )

    ever_mutated_db = bool(info.get("ever_mutated_db", False))
    for rec in tool_records:
        before = _record_get(rec, "db_hash_before", None)
        after = _record_get(rec, "db_hash_after", None)
        if before is not None and after is not None and before != after:
            ever_mutated_db = True
    had_hallucinated_tool = bool(info.get("had_hallucinated_tool", False))
    for rec, norm in zip(tool_records, normalized_tool_records, strict=True):
        if norm["reward_type"] == "tool_not_found" or str(_record_get(rec, "reward_type", "")) == "tool_not_found":
            had_hallucinated_tool = True

    if boundary_mode in BOUNDARY_MODES:
        # Score ONLY the authoritative final assistant answer.  solution_str in
        # verl naive reward manager is the full decoded multi-turn transcript
        # and contains tool arguments/observations; keyword matches there must
        # never grant +0.5.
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
        track = "B"
        verifier_invoked = True
        base_meta["boundary_answer_source"] = (
            "gate5b_traj.final_answer"
            if trajectory_valid
            else ("extra_info.final_answer" if "final_answer" in info else "solution_str_legacy_fallback")
        )
    else:
        track = "A"
        if explicit_verify:
            if verify_parsed["verifier_error"]:
                return _append_reward_evidence(
                    info,
                    {
                        "score": 0.0,
                        "infra_5xx": True,
                        "failure_reason": "verifier_execution_error",
                        "normalized_reward_type": "infra_5xx",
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
                )
            ok = bool(verify_parsed["passed"])
        elif "terminal_state_ok" in info and verifier_allowed:
            ok = bool(info.get("terminal_state_ok"))
        elif "db_path" in info and "expected_state" in info and verifier_allowed:
            ok = verify_terminal_state(info["db_path"], info["expected_state"])
        elif "success" in info and verifier_allowed:
            ok = bool(info.get("success"))
        else:
            # Fail-closed: never emit r_task=-1.0 with verifier_invoked=False.
            return _append_reward_evidence(
                info,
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
            )
        if had_hallucinated_tool:
            ok = False
        r_task = 1.0 if ok else -1.0

    if not math.isfinite(float(r_task)):
        return _append_reward_evidence(
            info,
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
    "is_infra_verify_result",
    "parse_verify_outcome",
    "route_trajectory_partitions",
    "verify_terminal_state",
]
