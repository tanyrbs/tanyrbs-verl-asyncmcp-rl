#!/usr/bin/env python3
"""Convert AWMMCPAgentLoop trajectory JSONL/evidence to Arm 0 SFT input JSONL.

The agent loop emits both raw ``messages`` and normalized ``arm0_messages``
(with tool observations wrapped as ``<tool_response>`` and assistant
``<tool_call>`` text preserved).  This producer closes the gap between real
rollout trajectories and ``scripts/build_arm0_sft_dataset.py``.

Input rows may be:
- a trajectory evidence row containing ``arm0_messages``/``messages``,
  ``scenario``, ``task_idx``, ``schema_sig``, ``task``/``task_text``,
  ``tools``, ``r_task``, ``verified``;
- an evidence.json wrapper containing a ``trajectories`` list.

Only verified non-infra trajectories are exported by default.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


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
            return [r for r in data if isinstance(r, dict)]
        if isinstance(data, dict):
            for key in ("trajectories", "rows", "samples"):
                if isinstance(data.get(key), list):
                    return [r for r in data[key] if isinstance(r, dict)]
            return [data]
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def convert_row(row: dict[str, Any], *, include_unverified: bool = False) -> dict[str, Any] | None:
    r_task = row.get("r_task")
    try:
        r_task_val = float(r_task) if r_task is not None and not isinstance(r_task, bool) else None
    except (TypeError, ValueError):
        r_task_val = None
    verified = bool(row.get("verified") is True or (r_task_val is not None and r_task_val > 0.0))
    if bool(row.get("infra_5xx", False)):
        return None
    if not verified and not include_unverified:
        return None
    messages = row.get("arm0_messages")
    if not isinstance(messages, list) or not messages:
        messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    norm_messages = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "") or "")
        if role not in {"system", "user", "assistant", "tool"}:
            continue
        content = str(msg.get("content", "") or "")
        if role == "tool" and "<tool_response>" not in content:
            content = f"<tool_response>{content}</tool_response>"
        norm_messages.append({"role": role, "content": content})
    if not norm_messages:
        return None
    tools = row.get("tools") if isinstance(row.get("tools"), list) else []
    if not tools:
        tools = []
    sample: dict[str, Any] = {
        "messages": norm_messages,
        "tools": tools,
        "scenario": str(row.get("scenario", "") or ""),
        "task_idx": row.get("task_idx"),
        "schema_sig": str(row.get("schema_sig", "") or ""),
        "task": str(row.get("task", row.get("task_text", "")) or ""),
        "r_task": r_task_val,
        "verified": True,
        "boundary_mode": str(row.get("boundary_mode", "normal") or "normal"),
        "source_prompt_id": row.get("prompt_id"),
        "source_traj_id": row.get("traj_id"),
    }
    if isinstance(row.get("boundary_spec"), dict):
        sample["boundary_spec"] = row["boundary_spec"]
    return sample


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trajectories", type=Path, required=True, help="trajectories.jsonl or evidence.json")
    ap.add_argument("--out", type=Path, required=True, help="Output Arm 0 input JSONL")
    ap.add_argument("--include-unverified", action="store_true")
    args = ap.parse_args(argv)
    if not args.trajectories.exists():
        print(f"ERROR: trajectories input missing: {args.trajectories}", file=sys.stderr)
        return 2
    rows = _load_rows(args.trajectories)
    out_rows = []
    skipped = 0
    for row in rows:
        converted = convert_row(row, include_unverified=args.include_unverified)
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
