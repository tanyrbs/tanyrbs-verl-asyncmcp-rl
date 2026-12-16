#!/usr/bin/env python3
"""Convert AWMMCPAgentLoop trajectory JSONL/evidence to Arm 0 SFT input JSONL.

The agent loop emits both raw ``messages`` and normalized ``arm0_messages``
(canonical Qwen3/Hermes: assistant structured ``tool_calls`` with cleaned
content and ``role="tool"`` raw observations).  This producer closes the gap
between real rollout trajectories and ``scripts/build_arm0_sft_dataset.py``;
it never wraps tool content in ``<tool_response>`` (the Qwen3 chat template
adds exactly one wrapper) and never self-stamps ``verified=true`` for
unverified rows.

Input rows may be:
- a trajectory evidence row containing ``arm0_messages``/``messages``,
  ``scenario``, ``task_idx``, ``schema_sig``, ``task``/``task_text``,
  ``tools``, ``tools_schema_count``, ``tools_schema_sha256``, ``r_task``,
  ``verified``, ``verifier_invoked``, ``verify_passed``,
  ``terminal_state_ok``, ``had_hallucinated_tool`` and ``infra_5xx``;
- an evidence.json wrapper containing a ``trajectories`` list.

Only verified, non-infra trajectories with the complete verifier metadata,
exact tool-schema fingerprint and native tool-role observations are exported.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b.awm_prompt import (  # noqa: E402
    canonicalize_qwen3_messages,
    message_has_tool_call,
    normalize_tool_schemas,
    tool_schema_fingerprint,
)
from gate5b.env_adapter import FROZEN_DIR  # noqa: E402


def _strict_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text and (text.isdigit() or (text[0] in "+-" and text[1:].isdigit())):
            return int(text)
    return None


def _is_under_frozen(path: Path) -> bool:
    try:
        path.resolve().relative_to(FROZEN_DIR.resolve())
    except ValueError:
        return False
    return True


def _load_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    # Accept a JSON array / object wrapper or JSONL.
    if text.startswith(("[", "{")):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, list):
            if not all(isinstance(r, dict) for r in data):
                raise ValueError(f"{path}: JSON array entries must be objects")
            return list(data)
        if isinstance(data, dict):
            for key in ("trajectories", "rows", "samples"):
                if isinstance(data.get(key), list):
                    entries = data[key]
                    if not all(isinstance(r, dict) for r in entries):
                        raise ValueError(f"{path}: {key} entries must be objects")
                    return list(entries)
            return [data]
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{line_no} must be a JSON object")
        rows.append(obj)
    return rows


def convert_row(row: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(row, dict):
        return None
    scenario = row.get("scenario")
    if not isinstance(scenario, str) or not scenario.strip():
        return None
    task_idx = _strict_int(row.get("task_idx"))
    if task_idx is None:
        return None
    schema_sig = row.get("schema_sig")
    if not isinstance(schema_sig, str) or not schema_sig.strip():
        return None
    task = row.get("task")
    if task is None or (isinstance(task, str) and not task.strip()):
        task = row.get("task_text")
    if not isinstance(task, str) or not task.strip():
        return None

    if row.get("verified") is not True:
        return None
    if row.get("boundary_mode") != "normal":
        return None
    r_task = row.get("r_task")
    try:
        r_task_val = float(r_task) if r_task is not None and not isinstance(r_task, bool) else None
    except (TypeError, ValueError):
        r_task_val = None
    if r_task_val is None or not math.isfinite(r_task_val) or r_task_val <= 0.0:
        return None
    if row.get("verifier_invoked") is not True:
        return None
    if row.get("verify_passed") is not True:
        return None
    if row.get("terminal_state_ok") is not True:
        return None
    if row.get("had_hallucinated_tool") is not False:
        return None
    if row.get("infra_5xx") is not False:
        return None
    for key in ("is_infra_5xx", "injected_5xx"):
        if key in row and row.get(key) is not None and row.get(key) is not False:
            return None

    messages = row.get("arm0_messages")
    if not isinstance(messages, list) or not messages:
        messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    for msg in messages:
        if not isinstance(msg, dict):
            return None
        role = str(msg.get("role", "") or "")
        if role not in {"system", "user", "assistant", "tool"}:
            return None
    norm_messages = canonicalize_qwen3_messages(messages)
    if not norm_messages:
        return None
    if not any(m["role"] == "user" and m["content"].strip() for m in norm_messages):
        return None
    if any(m["role"] == "user" and ("<tool_response>" in m["content"] or "</tool_response>" in m["content"]) for m in norm_messages):
        return None
    if not any(m["role"] == "tool" and m["content"].strip() for m in norm_messages):
        return None
    if not message_has_tool_call(norm_messages):
        return None
    last = norm_messages[-1]
    if last["role"] != "assistant" or not last["content"].strip() or last.get("tool_calls"):
        return None

    tools_raw = row.get("tools")
    if not isinstance(tools_raw, list) or not tools_raw:
        return None
    tools = normalize_tool_schemas(tools_raw)
    if not tools or len(tools) != len(tools_raw):
        return None
    tools_count, tools_sig = tool_schema_fingerprint(tools)
    expected_count = _strict_int(row.get("tools_schema_count"))
    expected_sig = row.get("tools_schema_sha256")
    if expected_count != tools_count or not isinstance(expected_sig, str) or expected_sig != tools_sig:
        return None

    out = {
        "messages": norm_messages,
        "tools": tools,
        "tools_schema_count": tools_count,
        "tools_schema_sha256": tools_sig,
        "scenario": scenario,
        "task_idx": task_idx,
        "schema_sig": schema_sig,
        "task": task,
        "r_task": r_task_val,
        "verified": True,
        "had_hallucinated_tool": False,
        "verify_passed": True,
        "terminal_state_ok": True,
        "verifier_invoked": True,
        "infra_5xx": False,
        "boundary_mode": "normal",
        "source_prompt_id": row.get("prompt_id"),
        "source_traj_id": row.get("traj_id"),
    }
    if row.get("source_model"):
        out["source_model"] = str(row["source_model"])
    if row.get("source_model_revision"):
        out["source_model_revision"] = str(row["source_model_revision"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trajectories", type=Path, required=True, help="trajectories.jsonl or evidence.json")
    ap.add_argument("--out", type=Path, required=True, help="Output Arm 0 input JSONL")
    args = ap.parse_args(argv)
    if not args.trajectories.exists():
        print(f"ERROR: trajectories input missing: {args.trajectories}", file=sys.stderr)
        return 2
    if _is_under_frozen(args.out):
        print(f"ERROR: refusing to write output inside frozen data directory: {args.out}", file=sys.stderr)
        return 2
    rows = _load_rows(args.trajectories)
    out_rows = []
    skipped = 0
    for row in rows:
        converted = convert_row(row)
        if converted is None:
            skipped += 1
            continue
        out_rows.append(converted)
    if not out_rows:
        print("ERROR: no convertible Arm 0 trajectory rows found", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"ok": True, "input_rows": len(rows), "written": len(out_rows), "skipped": skipped, "out": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
