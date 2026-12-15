"""Pool/candidate JSONL normalization and export to verl prompt JSONL for gate5b runner."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .runner_runtime import RunnerError


_CONFLICT_KEYS = (
    "prompt_id",
    "scenario",
    "task_idx",
    "task",
    "task_text",
    "boundary_mode",
    "boundary_subclass",
    "boundary_spec",
    "track",
    "task_variant",
    "original_task",
    "schema_sig",
    "source_csv_sha256",
    "seed",
    "tools",
    "num_tools",
    "num_tools_declared",
    "num_tables",
    "bucket",
    "candidate_class",
    "pass_count",
    "k_rollouts",
    "awm_env_spec",
    "verifier_spec",
)
_INT_CONFLICT_KEYS = frozenset({"task_idx", "seed", "num_tools", "num_tools_declared", "num_tables"})
_HEX = frozenset("0123456789abcdefABCDEF")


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


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value.strip()) == 64 and all(c in _HEX for c in value.strip())


def _assert_output_not_frozen(out_dir: str | os.PathLike[str]) -> Path:
    from .env_adapter import FROZEN_DIR

    resolved = Path(out_dir).resolve()
    try:
        resolved.relative_to(FROZEN_DIR.resolve())
    except ValueError:
        return Path(out_dir)
    raise RunnerError(f"refusing to write output inside frozen data directory: {resolved}")


def _resolve_num_tools(row: dict[str, Any], extra: dict[str, Any], tools: list[Any]) -> int:
    raw = row.get("num_tools", None)
    if raw is None:
        raw = extra.get("num_tools_declared", None)
    if raw is None:
        raw = extra.get("num_tools", None)
    if raw is None:
        return len(tools)
    num_tools = _strict_int(raw)
    if num_tools is None or num_tools < 0:
        raise RunnerError(
            f"pool row invalid num_tools={raw!r} (prompt_id={row.get('prompt_id')!r})"
        )
    return num_tools


def _same_conflict_value(key: str, left: Any, right: Any) -> bool:
    if key in _INT_CONFLICT_KEYS:
        left_i = _strict_int(left)
        right_i = _strict_int(right)
        return left_i is not None and left_i == right_i
    return left == right


def _check_row_extra_conflicts(row: dict[str, Any], extra: dict[str, Any]) -> None:
    for key in _CONFLICT_KEYS:
        if key not in row or key not in extra:
            continue
        left = row.get(key)
        right = extra.get(key)
        if left is None or right is None:
            continue
        if not _same_conflict_value(key, left, right):
            raise RunnerError(
                f"conflicting metadata for {key!r}: top-level={left!r} extra_info={right!r} "
                f"(prompt_id={row.get('prompt_id', extra.get('prompt_id'))!r})"
            )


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

    found: set[str] = set()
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
            if sha is None or sha == "":
                continue
            if not _is_sha256_hex(sha):
                raise RunnerError(f"invalid source_csv_sha256 in {p}: {sha!r}")
            found.add(sha.strip().lower())
    if len(found) > 1:
        raise RunnerError(f"conflicting sibling source_csv_sha256 values in {source_jsonl.parent}: {sorted(found)}")
    return next(iter(sorted(found)), None)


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
    _check_row_extra_conflicts(row, existing_extra)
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
    task_idx_raw = _pick("task_idx", 0)
    task_idx = _strict_int(task_idx_raw)
    if task_idx is None:
        raise RunnerError(f"pool row invalid task_idx: {task_idx_raw!r}")
    mode_raw = _pick("boundary_mode", "normal")
    boundary_mode = str(mode_raw or "normal")
    if boundary_mode not in ("normal", "state_deficient", "tool_missing", "param_missing"):
        raise RunnerError(f"pool row invalid boundary_mode={boundary_mode!r}")
    boundary_spec_raw = _pick("boundary_spec", {})
    if boundary_spec_raw is None:
        boundary_spec_raw = {}
    if not isinstance(boundary_spec_raw, dict):
        raise RunnerError(f"pool row invalid boundary_spec: {boundary_spec_raw!r}")
    boundary_spec = dict(boundary_spec_raw)
    task = _row_task_text(row, existing_extra)
    if not task.strip():
        raise RunnerError(f"pool row missing task text: prompt_id={row.get('prompt_id')!r}")
    prompt_id = str(_pick("prompt_id", "") or f"{scenario}:{task_idx}")
    tools_raw = _pick("tools", [])
    if not isinstance(tools_raw, list):
        raise RunnerError(f"pool row invalid tools list: prompt_id={prompt_id!r}")
    tools = list(tools_raw)
    num_tools = _resolve_num_tools(row, existing_extra, tools)
    expected_track = "B" if boundary_mode != "normal" else "A"
    track_raw = _pick("track", "")
    if track_raw in (None, ""):
        track = expected_track
    else:
        track = str(track_raw)
        if track != expected_track:
            raise RunnerError(
                f"pool row track={track!r} conflicts with boundary_mode={boundary_mode!r}"
            )
    seed_raw = _pick("seed", None)
    if seed_raw is None:
        seed = 2026
    else:
        seed = _strict_int(seed_raw)
        if seed is None:
            raise RunnerError(f"pool row invalid seed: {seed_raw!r}")
    explicit_csv_sha = _pick("source_csv_sha256", "")
    if explicit_csv_sha not in (None, "") and not _is_sha256_hex(explicit_csv_sha):
        raise RunnerError(f"pool row invalid source_csv_sha256: {explicit_csv_sha!r}")
    if source_csv_sha256 not in (None, "") and not _is_sha256_hex(source_csv_sha256):
        raise RunnerError(f"invalid source_csv_sha256 argument: {source_csv_sha256!r}")
    if explicit_csv_sha not in (None, "") and source_csv_sha256 not in (None, ""):
        if str(explicit_csv_sha).strip().lower() != str(source_csv_sha256).strip().lower():
            raise RunnerError(
                f"conflicting source_csv_sha256: row={explicit_csv_sha!r} source={source_csv_sha256!r}"
            )
    source_csv_sha = str(
        explicit_csv_sha or (source_csv_sha256 if source_csv_sha256 not in (None, "") else "") or ""
    ).strip()
    schema_sig = str(_pick("schema_sig", "") or "")

    if boundary_mode != "normal":
        task_variant = task
    else:
        task_variant = str(_pick("task_variant", task) or task)
        if task_variant != task:
            raise RunnerError(
                f"pool row normal task_variant conflicts with task: prompt_id={prompt_id!r}"
            )
    awm_env_spec_raw = existing_extra.get("awm_env_spec") or row.get("awm_env_spec") or {}
    if not isinstance(awm_env_spec_raw, dict):
        raise RunnerError(f"pool row invalid awm_env_spec: prompt_id={prompt_id!r}")
    awm_env_spec = dict(awm_env_spec_raw)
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
    verifier_spec_raw = existing_extra.get("verifier_spec") or row.get("verifier_spec") or {}
    if not isinstance(verifier_spec_raw, dict):
        raise RunnerError(f"pool row invalid verifier_spec: prompt_id={prompt_id!r}")
    verifier_spec = dict(verifier_spec_raw)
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
            "num_tools": num_tools,
            "num_tools_declared": num_tools,
            "awm_env_spec": awm_env_spec,
            "verifier_spec": verifier_spec,
            "schema_sig": schema_sig,
            "seed": seed,
            "agent_name": "awm_mcp_agent",
            "source_jsonl": source_name,
            "source_jsonl_sha256": source_sha256,
            "source_csv_sha256": source_csv_sha,
        }
    )
    for key in (
        "base_scenario",
        "base_task_idx",
        "original_num_tools",
        "generation_seed",
        "num_tables",
    ):
        val = _pick(key, None)
        if val is not None and key not in extra:
            extra[key] = val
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
    row_shas: set[str] = set()
    for idx, row in enumerate(raw_rows):
        extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
        val = row.get("source_csv_sha256")
        if val in (None, ""):
            val = extra.get("source_csv_sha256")
        if val in (None, ""):
            continue
        if not _is_sha256_hex(val):
            raise RunnerError(f"row[{idx}] invalid source_csv_sha256={val!r}")
        row_shas.add(val.strip().lower())
    if len(row_shas) > 1:
        raise RunnerError(f"conflicting row-level source_csv_sha256 values: {sorted(row_shas)}")
    row_sha = next(iter(sorted(row_shas)), None)
    if csv_sha and row_sha and csv_sha.lower() != row_sha:
        raise RunnerError(
            f"conflicting source_csv_sha256: sibling={csv_sha!r} rows={row_sha!r}"
        )
    csv_sha = row_sha or csv_sha

    if limit is not None:
        limit_i = _strict_int(limit)
        if limit_i is None or limit_i <= 0:
            raise RunnerError(f"limit must be a positive integer, got {limit!r}")
        limit = limit_i
    max_tools: int | None = None
    if max_num_tools is not None:
        max_tools = _strict_int(max_num_tools)
        if max_tools is None or max_tools < 0:
            raise RunnerError(f"max_num_tools must be a non-negative integer, got {max_num_tools!r}")

    normalized_all: list[dict[str, Any]] = []
    filtered_boundary = 0
    filtered_tools = 0
    for row in raw_rows:
        existing_extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
        mode = str(row.get("boundary_mode", existing_extra.get("boundary_mode", "normal")) or "normal")
        if not include_boundary and mode != "normal":
            filtered_boundary += 1
            continue
        tools_for_count = (
            row.get("tools")
            if isinstance(row.get("tools"), list)
            else existing_extra.get("tools")
            if isinstance(existing_extra.get("tools"), list)
            else []
        )
        n_tools = _resolve_num_tools(row, existing_extra, tools_for_count)
        if max_tools is not None and n_tools > max_tools:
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

    if limit is None or limit >= len(normalized_all):
        selected = list(normalized_all)
    else:
        target = limit
        normal_rows = [r for r in normalized_all if _row_mode(r) == "normal"]
        boundary_rows = [r for r in normalized_all if _row_mode(r) != "normal"]
        selected = []
        if include_boundary and boundary_rows:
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
    if not selected:
        raise RunnerError(f"no prompts selected from {source} (limit={limit})")

    for idx, row in enumerate(selected):
        extra = dict(row.get("extra_info") or {})
        if inject_5xx and idx == 0:
            extra["force_5xx"] = True
            extra["injected_5xx"] = True
        else:
            extra.pop("force_5xx", None)
            extra.pop("injected_5xx", None)
        row["extra_info"] = extra

    out_dir_p = _assert_output_not_frozen(out_dir)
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
