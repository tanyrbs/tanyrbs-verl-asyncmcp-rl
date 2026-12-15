"""Pool/candidate JSONL normalization and export to verl prompt JSONL for gate5b runner."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .runner_runtime import RunnerError


def _load_jsonl_rows(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    import json

    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise RunnerError(f"invalid JSON at {p}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise RunnerError(f"{p}:{line_no} must be a JSON object")
            rows.append(obj)
    return rows


def _row_task_text(row: dict[str, Any], extra: dict[str, Any]) -> str:
    for src in (row, extra):
        for key in ("task", "task_text", "task_variant", "original_task"):
            val = src.get(key)
            if isinstance(val, str) and val.strip():
                return val
    prompt = row.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        for msg in reversed(prompt):
            if isinstance(msg, dict) and str(msg.get("role", "")) == "user":
                content = msg.get("content", "")
                if isinstance(content, str) and content.strip():
                    return content
    return ""


def _sibling_source_csv_sha256(source_jsonl: Path) -> str | None:
    import json

    for name in ("pool_meta.json", "screening_manifest.json"):
        p = source_jsonl.parent / name
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(data, dict):
            sha = data.get("source_csv_sha256")
            if isinstance(sha, str) and len(sha) == 64:
                return sha
    return None


def normalize_pool_row_to_verl(
    row: dict[str, Any],
    *,
    source_name: str = "",
    source_sha256: str = "",
    source_csv_sha256: str | None = None,
) -> dict[str, Any]:
    """Normalize a candidate/pool/verl row into a full verl prompt JSONL row.

    Preserves Track B ``boundary_mode`` / ``boundary_spec`` / task variant and
    builds the full ``awm_env_spec`` + ``verifier_spec`` metadata consumed by
    ``AWMMCPAgentLoop`` and ``awm_env_server.py``.
    """
    if not isinstance(row, dict):
        raise RunnerError("pool row must be a JSON object")
    existing_extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
    extra_base = dict(existing_extra)

    def _pick(key: str, default: Any = None) -> Any:
        val = row.get(key, None)
        if val is not None:
            return val
        val = existing_extra.get(key, None)
        return default if val is None else val

    scenario = str(_pick("scenario", "") or "")
    if not scenario:
        raise RunnerError(f"pool row missing scenario: {row.get('prompt_id')!r}")
    try:
        task_idx = int(_pick("task_idx", 0))
    except (TypeError, ValueError) as exc:
        raise RunnerError(f"pool row invalid task_idx: {_pick('task_idx')!r}") from exc
    mode_raw = _pick("boundary_mode", "normal")
    boundary_mode = str(mode_raw or "normal")
    if boundary_mode not in ("normal", "state_deficient", "tool_missing", "param_missing"):
        raise RunnerError(f"pool row invalid boundary_mode={boundary_mode!r}")
    boundary_spec_raw = _pick("boundary_spec", {})
    boundary_spec = dict(boundary_spec_raw) if isinstance(boundary_spec_raw, dict) else {}
    task = _row_task_text(row, existing_extra)
    if not task.strip():
        raise RunnerError(f"pool row missing task text: prompt_id={row.get('prompt_id')!r}")
    prompt_id = str(_pick("prompt_id", "") or f"{scenario}:{task_idx}")
    tools = _pick("tools", [])
    if not isinstance(tools, list):
        tools = []
    try:
        num_tools = int(_pick("num_tools", _pick("num_tools_declared", 0)) or 0)
    except (TypeError, ValueError):
        num_tools = 0
    track = str(_pick("track", "") or ("B" if boundary_mode != "normal" else "A"))
    seed = int(_pick("seed", 2026) or 2026)
    source_csv_sha = str(_pick("source_csv_sha256", "") or source_csv_sha256 or "")
    schema_sig = str(_pick("schema_sig", "") or "")

    task_variant = task if boundary_mode != "normal" else str(_pick("task_variant", task) or task)
    awm_env_spec = dict(existing_extra.get("awm_env_spec") or row.get("awm_env_spec") or {})
    awm_env_spec.update(
        {
            "scenario": scenario,
            "task_idx": task_idx,
            "boundary_mode": boundary_mode,
            "boundary_spec": boundary_spec,
            "seed": seed,
            "task_variant": task_variant,
            "server_url_env": "GATE5B_AWM_SERVER_URL",
            "reset_endpoint": "/reset",
            "call_tool_endpoint": "/call_tool",
            "list_tools_action": "list_tools",
            "verify_endpoint": "/verify_and_close",
            "done_keep_session": False,
            "sqlite_dir_policy": "/dev/shm",
        }
    )
    if tools:
        awm_env_spec["tools"] = list(tools)
    verifier_spec = dict(existing_extra.get("verifier_spec") or row.get("verifier_spec") or {})
    verifier_spec.update(
        {
            "verifier_mode": "code",
            "verify_endpoint": "/verify_and_close",
            "track": "B" if boundary_mode != "normal" else "A",
            "deterministic": True,
            "db_hash_tables": True,
        }
    )
    extra = dict(extra_base)
    extra.update(
        {
            "prompt_id": prompt_id,
            "scenario": scenario,
            "task_idx": task_idx,
            "boundary_mode": boundary_mode,
            "boundary_subclass": boundary_mode if boundary_mode != "normal" else None,
            "boundary_spec": boundary_spec,
            "track": track,
            "task_variant": task_variant,
            "original_task": str(_pick("original_task", task) or task),
            "tools": list(tools),
            "num_tools_declared": num_tools,
            "awm_env_spec": awm_env_spec,
            "verifier_spec": verifier_spec,
            "schema_sig": schema_sig,
            "agent_name": "awm_mcp_agent",
            "source_jsonl": source_name,
            "source_jsonl_sha256": source_sha256,
            "source_csv_sha256": source_csv_sha,
        }
    )
    if "boundary_smoke" in row:
        extra["boundary_smoke"] = bool(row["boundary_smoke"])
    for key in ("bucket", "candidate_class", "pass_count", "k_rollouts", "boundary_smoke"):
        val = _pick(key, None)
        if val is not None and key not in extra:
            extra[key] = val
    metadata = {
        k: extra[k]
        for k in (
            "prompt_id",
            "scenario",
            "task_idx",
            "boundary_mode",
            "boundary_subclass",
            "boundary_spec",
            "track",
            "task_variant",
            "original_task",
            "tools",
            "num_tools_declared",
            "awm_env_spec",
            "verifier_spec",
            "schema_sig",
            "agent_name",
            "source_jsonl",
            "source_jsonl_sha256",
            "source_csv_sha256",
        )
    }
    if "boundary_smoke" in extra:
        metadata["boundary_smoke"] = extra["boundary_smoke"]
    return {
        "prompt": [{"role": "user", "content": task_variant}],
        "data_source": "awm",
        "agent_name": "awm_mcp_agent",
        "reward_model": {
            "ground_truth": {"scenario": scenario, "task_idx": task_idx}
        },
        "extra_info": extra,
        **metadata,
    }


def export_pool_to_verl_jsonl(
    source_jsonl: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    limit: int | None = None,
    inject_5xx: bool = False,
    include_boundary: bool = True,
    max_num_tools: int | None = None,
    output_name: str = "gate5b_prompts.jsonl",
) -> dict[str, Any]:
    """Convert ``pool_prod_2000.jsonl`` / ``candidates.jsonl`` to verl JSONL.

    Unlike the raw frozen CSV path, pool/candidate conversion preserves all
    Track-B boundary metadata (``boundary_spec``, task variant, subclass) and
    never silently drops the heavy ``num_tools > 42`` bucket unless a caller
    explicitly supplies ``max_num_tools``.
    """
    import json

    from .env_adapter import sha256_file

    source = Path(source_jsonl)
    if not source.is_file():
        raise RunnerError(f"pool/candidate JSONL not found: {source}")
    raw_rows = _load_jsonl_rows(source)
    if not raw_rows:
        raise RunnerError(f"empty pool/candidate JSONL: {source}")
    source_sha = sha256_file(source)
    csv_sha = _sibling_source_csv_sha256(source)
    if not csv_sha:
        hexchars = set("0123456789abcdefABCDEF")
        for row in raw_rows:
            extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
            val = row.get("source_csv_sha256") or extra.get("source_csv_sha256")
            if isinstance(val, str) and len(val.strip()) == 64 and all(c in hexchars for c in val.strip()):
                csv_sha = val.strip()
                break

    normalized_all: list[dict[str, Any]] = []
    filtered_boundary = 0
    filtered_tools = 0
    for row in raw_rows:
        existing_extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
        mode = str(row.get("boundary_mode", existing_extra.get("boundary_mode", "normal")) or "normal")
        if not include_boundary and mode != "normal":
            filtered_boundary += 1
            continue
        try:
            n_tools = int(
                row.get("num_tools", existing_extra.get("num_tools_declared", existing_extra.get("num_tools", 0)))
                or 0
            )
        except (TypeError, ValueError):
            n_tools = 0
        if max_num_tools is not None and n_tools > int(max_num_tools):
            filtered_tools += 1
            continue
        normalized_all.append(
            normalize_pool_row_to_verl(
                row,
                source_name=source.name,
                source_sha256=source_sha,
                source_csv_sha256=csv_sha,
            )
        )
    if not normalized_all:
        raise RunnerError(f"no prompts selected from {source} (filters removed all rows)")

    def _row_mode(row: dict[str, Any]) -> str:
        return str((row.get("extra_info") or {}).get("boundary_mode", "normal"))

    if limit is None or int(limit) >= len(normalized_all):
        selected = list(normalized_all)
    else:
        target = max(0, int(limit))
        normal_rows = [r for r in normalized_all if _row_mode(r) == "normal"]
        boundary_rows = [r for r in normalized_all if _row_mode(r) != "normal"]
        selected = []
        if target == 0:
            pass
        elif include_boundary and boundary_rows:
            subclasses_present = {m for m in ("tool_missing", "state_deficient", "param_missing") if any(_row_mode(r) == m for r in boundary_rows)}
            import math

            desired_boundary = max(
                min(len(subclasses_present), target),
                min(len(boundary_rows), int(math.ceil(target * 0.165))),
            )
            if target < len(subclasses_present):
                desired_boundary = target
            desired_boundary = min(desired_boundary, len(boundary_rows), target)
            # Round-robin boundary subclasses first (guarantees 3-subclass coverage).
            buckets: dict[str, list[dict[str, Any]]] = {}
            order: list[str] = []
            for r in boundary_rows:
                m = _row_mode(r)
                if m not in buckets:
                    buckets[m] = []
                    order.append(m)
                buckets[m].append(r)
            picked_boundary: list[dict[str, Any]] = []
            while len(picked_boundary) < desired_boundary:
                progressed = False
                for m in order:
                    bucket = buckets[m]
                    if bucket and len(picked_boundary) < desired_boundary:
                        picked_boundary.append(bucket.pop(0))
                        progressed = True
                if not progressed:
                    break
            selected.extend(picked_boundary)
        remaining = target - len(selected)
        if remaining > 0:
            if normal_rows:
                # Round-robin across scenarios to avoid single-env concentration.
                buckets_n: dict[str, list[dict[str, Any]]] = {}
                order_n: list[str] = []
                for r in normal_rows:
                    sc = str((r.get("extra_info") or {}).get("scenario", ""))
                    if sc not in buckets_n:
                        buckets_n[sc] = []
                        order_n.append(sc)
                    buckets_n[sc].append(r)
                while len(selected) < target:
                    progressed = False
                    for sc in order_n:
                        bucket = buckets_n[sc]
                        if bucket and len(selected) < target:
                            selected.append(bucket.pop(0))
                            progressed = True
                    if not progressed:
                        break
            else:
                extras = [r for r in boundary_rows if r not in selected]
                selected.extend(extras[:remaining])
        if len(selected) > target:
            selected = selected[:target]

    for idx, row in enumerate(selected):
        extra = dict(row.get("extra_info") or {})
        if inject_5xx and idx == 0:
            extra["force_5xx"] = True
            extra["injected_5xx"] = True
        else:
            extra.pop("force_5xx", None)
            extra.pop("injected_5xx", None)
        row["extra_info"] = extra

    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    out_path = out_dir_p / output_name
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    boundary_counts = {m: 0 for m in ("tool_missing", "state_deficient", "param_missing")}
    for row in selected:
        m = _row_mode(row)
        if m in boundary_counts:
            boundary_counts[m] += 1
    num_boundary = sum(boundary_counts.values())
    num_normal = len(selected) - num_boundary
    return {
        "path": str(out_path),
        "sha256": sha256_file(out_path),
        "num_prompts": len(selected),
        "inject_5xx": bool(inject_5xx),
        "injected_5xx_prompt_index": 0 if inject_5xx else None,
        "source_kind": "pool_jsonl",
        "source_jsonl": str(source),
        "source_jsonl_sha256": source_sha,
        "source_sha256": source_sha,
        "source_csv_sha256": csv_sha,
        "source_total_rows": len(raw_rows),
        "selected_rows": len(selected),
        "limit": limit,
        "include_boundary": bool(include_boundary),
        "max_num_tools": max_num_tools,
        "num_tools_filtered_count": filtered_tools,
        "boundary_filtered_count": filtered_boundary,
        "num_normal": num_normal,
        "num_boundary": num_boundary,
        "boundary_subclass_counts": boundary_counts,
        "round_robin": True,
        "distinct_scenarios": len(
            {str((r.get("extra_info") or {}).get("scenario", "")) for r in selected}
        ),
    }
