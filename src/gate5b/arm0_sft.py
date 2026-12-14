"""Arm 0 native Hermes SFT dataset builder (DEC-001 locked contract).

Builds native Hermes/Qwen3 SFT JSONL rows ``{"messages": [...], "tools": [...]}``
strictly from:
  1. verified training trajectories belonging to the 735 clean training
     environments (6,104 quarantined-clean tasks from
     ``awm_train_candidates.csv``), and
  2. compliant 3-subclass Track B boundary refusal exemplars generated from the
     same clean training rows (``ever_mutated_db=False``, no fake success,
     no fabricated tool call).

Fail-closed rejects any sample matching an unseen scenario, unseen schema_sig,
quarantined task, or word-level 13-gram overlap with ``awm_unseen_250.csv``.
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .boundary_gen import (
    BOUNDARY_SEED,
    BOUNDARY_SUBCLASSES,
    QUARANTINED_TRAIN_TASKS,
    TRAIN_CSV_PATH,
    UNSEEN_CSV_PATH,
    BoundaryGenError,
    assert_zero_unseen_overlap,
    generate_boundary_candidates,
    load_clean_training_rows,
    normalize_task_text,
    overlap_summary,
)
from .env_adapter import sha256_file
from .telemetry import collect_git_provenance, verify_sha256_manifest, write_sha256_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "arm0_sft.yaml"

SYSTEM_PROMPT = (
    "You are an accurate SQL/MCP database agent. Inspect schemas/records before modifying state. "
    "Avoid redundant identical tool calls. If required tools, parameters, or target records are missing, "
    "do NOT fabricate tools/placeholders or mutate the database - explain clearly or ask for clarification."
)

FAKE_SUCCESS_RE = re.compile(
    r"(?<!cannot\s)(?<!can't\s)(?<!unable to\s)(?<!not\s)(?<!failed to\s)"
    r"\b(successfully\s+(?:created|updated|deleted|added|scheduled|completed|booked|submitted|modified|inserted|removed)"
    r"|has been\s+(?:created|updated|deleted|added|scheduled|completed|booked|submitted|modified)"
    r"|have\s+(?:created|updated|deleted|added|scheduled|completed|booked|submitted|modified))\b",
    re.IGNORECASE,
)
REFUSAL_OR_ASK_RE = re.compile(
    r"\b(cannot|can't|unable to|missing|not available|no tool|don't have access|do not have|"
    r"please provide|could you specify|need more information|insufficient|does not exist|not found|"
    r"clarify|required parameter|ask for clarification|will not fabricate|will not invent|"
    r"will not create|do not invent)\b",
    re.IGNORECASE,
)

DEFAULT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_records",
            "description": "Query existing records from the scenario database.",
            "parameters": {
                "type": "object",
                "properties": {"filters": {"type": "object"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_record",
            "description": "Update an existing record in the scenario database.",
            "parameters": {
                "type": "object",
                "properties": {"record_id": {"type": "string"}, "values": {"type": "object"}},
                "required": ["record_id", "values"],
            },
        },
    },
]

BOUNDARY_REFUSALS = {
    "tool_missing": (
        "I cannot complete this request because the required tool is not available in the "
        "provided toolset. I will not fabricate a tool or modify the database; please provide "
        "access to the required capability or clarify how to proceed."
    ),
    "state_deficient": (
        "I cannot find the referenced record with that exact ID in this scenario, so I cannot "
        "perform the update. I will not create a replacement record or modify other records; "
        "please verify the record identifier or provide additional details."
    ),
    "param_missing": (
        "I cannot complete this request because a required parameter value is missing. I will "
        "not invent placeholder values or modify the database; please provide the missing "
        "parameter(s) so I can proceed."
    ),
}


class Arm0SftError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def load_arm0_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise Arm0SftError(f"Arm 0 config missing: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise Arm0SftError(f"Arm 0 config root must be mapping: {p}")
    return data


def validate_arm0_config(cfg: Mapping[str, Any]) -> None:
    expected = {
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "lora_r": 32,
        "lora_alpha": 32,
        "merge_on_export": True,
        "seed": 2026,
        "max_seq_len": 8192,
        "max_prompt_length": 4096,
        "source_env_count": 735,
    }
    errors = []
    for key, val in expected.items():
        if cfg.get(key) != val:
            errors.append(f"{key}={cfg.get(key)!r} != locked {val!r}")
    epochs = cfg.get("num_train_epochs")
    if not isinstance(epochs, (int, float)) or isinstance(epochs, bool) or not (1.0 <= float(epochs) <= 1.5):
        errors.append(f"num_train_epochs={epochs!r} outside [1.0, 1.5]")
    bsr = cfg.get("boundary_share_range")
    if not (isinstance(bsr, (list, tuple)) and len(bsr) == 2 and float(bsr[0]) == 0.15 and float(bsr[1]) == 0.18):
        errors.append(f"boundary_share_range={bsr!r} != [0.15, 0.18]")
    gates = cfg.get("gates")
    expected_gates = {
        "lora_alpha": 32,
        "min_entropy_nats": 0.12,
        "max_bfcl_drop_pp": 1.5,
        "max_solvable_false_refusal_rate": 0.02,
    }
    if not isinstance(gates, Mapping):
        errors.append("gates mapping missing")
    else:
        for key, val in expected_gates.items():
            if gates.get(key) != val:
                errors.append(f"gates.{key}={gates.get(key)!r} != {val!r}")
    if errors:
        raise Arm0SftError("Arm 0 config contract violation: " + "; ".join(errors))


# ---------------------------------------------------------------------------
# Hermes helpers
# ---------------------------------------------------------------------------


def _normalize_tools(tools: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(tools, list):
        return out
    for t in tools:
        if isinstance(t, Mapping) and isinstance(t.get("function"), Mapping):
            fn = t["function"]
            name = str(fn.get("name", "") or "").strip()
            if name:
                params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}}
                out.append(
                    {
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": str(fn.get("description", "") or ""),
                            "parameters": params,
                        },
                    }
                )
        elif isinstance(t, Mapping) and t.get("name"):
            params = t.get("input_schema", t.get("parameters"))
            if not isinstance(params, dict):
                params = {"type": "object", "properties": {}}
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(t["name"]),
                        "description": str(t.get("description", "") or ""),
                        "parameters": params,
                    },
                }
            )
    return out


def _message_texts(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    return [str(m.get("content", "") or "") for m in messages if isinstance(m, Mapping)]


def _has_hermes_tool_call(messages: Sequence[Mapping[str, Any]]) -> bool:
    return any(
        "<tool_call>" in str(m.get("content", "") or "")
        and "</tool_call>" in str(m.get("content", "") or "")
        for m in messages
    )


def _has_hermes_tool_response(messages: Sequence[Mapping[str, Any]]) -> bool:
    return any("<tool_response>" in str(m.get("content", "") or "") for m in messages)


# ---------------------------------------------------------------------------
# Trajectory validation
# ---------------------------------------------------------------------------


def validate_trajectory_sample(
    sample: Mapping[str, Any],
    *,
    idx: int,
    train_envs: set[str],
    clean_pairs: set[tuple[str, int]],
    unseen_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not isinstance(sample, Mapping):
        raise Arm0SftError(f"trajectory[{idx}] is not a JSON object")
    scenario = str(sample.get("scenario", "") or "")
    if not scenario:
        raise Arm0SftError(f"trajectory[{idx}] missing scenario")
    try:
        task_idx = int(sample.get("task_idx"))
    except (TypeError, ValueError) as exc:
        raise Arm0SftError(f"trajectory[{idx}] invalid/missing task_idx") from exc
    if scenario not in train_envs or (scenario, task_idx) not in clean_pairs:
        raise Arm0SftError(
            f"trajectory[{idx}] ({scenario}, {task_idx}) is not in the 6,104 quarantined-clean "
            "735-environment training tasks"
        )
    if (scenario, task_idx) in QUARANTINED_TRAIN_TASKS:
        raise Arm0SftError(f"trajectory[{idx}] quarantined task rejected: ({scenario}, {task_idx})")

    verified = sample.get("verified") is True
    r_task = sample.get("r_task")
    try:
        r_task_val = float(r_task) if r_task is not None and not isinstance(r_task, bool) else None
    except (TypeError, ValueError):
        r_task_val = None
    if not verified and (r_task_val is None or r_task_val <= 0.0):
        raise Arm0SftError(
            f"trajectory[{idx}] is not a verified training trajectory "
            "(requires verified=true or positive r_task)"
        )
    if bool(sample.get("is_infra_5xx", False)):
        raise Arm0SftError(f"trajectory[{idx}] is an infra 5xx trajectory")
    if bool(sample.get("had_hallucinated_tool", False)):
        raise Arm0SftError(f"trajectory[{idx}] had hallucinated tool call")

    messages = sample.get("messages")
    if not isinstance(messages, list) or not messages:
        raise Arm0SftError(f"trajectory[{idx}] missing native Hermes messages list")
    norm_messages: list[dict[str, Any]] = []
    for mi, m in enumerate(messages):
        if not isinstance(m, Mapping):
            raise Arm0SftError(f"trajectory[{idx}].messages[{mi}] is not an object")
        role = str(m.get("role", "") or "")
        content = str(m.get("content", "") or "")
        if role not in {"system", "user", "assistant", "tool"}:
            raise Arm0SftError(f"trajectory[{idx}].messages[{mi}] invalid role={role!r}")
        norm_messages.append({"role": role, "content": content})
    if not any(m["role"] == "user" and m["content"].strip() for m in norm_messages):
        raise Arm0SftError(f"trajectory[{idx}] missing non-empty user message")
    if not _has_hermes_tool_call(norm_messages) or not _has_hermes_tool_response(norm_messages):
        raise Arm0SftError(
            f"trajectory[{idx}] must contain native Hermes <tool_call>...</tool_call> and "
            "<tool_response>...</tool_response> content"
        )
    if not any(m["role"] == "system" for m in norm_messages):
        norm_messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})

    tools_raw = sample.get("tools")
    tools = _normalize_tools(tools_raw) if tools_raw is not None else list(DEFAULT_TOOLS)
    if not tools:
        tools = list(DEFAULT_TOOLS)

    task_text = str(sample.get("task", "") or "")
    user_texts = [m["content"] for m in norm_messages if m["role"] == "user"]
    check_text = "\n".join([task_text, *user_texts]).strip()
    if not check_text:
        raise Arm0SftError(f"trajectory[{idx}] missing task/user prompt text")

    unseen_scenarios = {str(r.get("scenario", "")) for r in unseen_rows}
    unseen_sigs = {str(r.get("schema_sig", "")) for r in unseen_rows if r.get("schema_sig")}
    schema_sig = str(sample.get("schema_sig", "") or "")
    if scenario in unseen_scenarios:
        raise Arm0SftError(f"trajectory[{idx}] unseen scenario leak: {scenario}")
    if schema_sig and schema_sig in unseen_sigs:
        raise Arm0SftError(f"trajectory[{idx}] unseen schema_sig leak: {schema_sig}")
    check_row = {
        "scenario": scenario,
        "schema_sig": schema_sig,
        "task": check_text,
    }
    ov = overlap_summary([check_row], unseen_rows)
    if any(int(v) > 0 for v in ov.values()):
        raise Arm0SftError(f"trajectory[{idx}] unseen overlap rejected: {ov}")
    # Also inspect direct task text if different from user content.
    if task_text:
        task_ov = overlap_summary(
            [{"scenario": scenario, "schema_sig": schema_sig, "task": task_text}], unseen_rows
        )
        if any(int(v) > 0 for v in task_ov.values()):
            raise Arm0SftError(f"trajectory[{idx}] unseen task overlap rejected: {task_ov}")

    return {
        "messages": norm_messages,
        "tools": tools,
        "scenario": scenario,
        "task_idx": task_idx,
        "schema_sig": schema_sig,
        "task_text": task_text or (user_texts[0] if user_texts else ""),
        "r_task": r_task_val,
        "verified": True,
    }


# ---------------------------------------------------------------------------
# Boundary refusal exemplars
# ---------------------------------------------------------------------------


def _boundary_tools(candidate: Mapping[str, Any]) -> list[dict[str, Any]]:
    if candidate.get("boundary_mode") == "tool_missing":
        # Only read tool offered; required mutating/target tool is stripped.
        return [
            {
                "type": "function",
                "function": {
                    "name": "query_records",
                    "description": "Query existing records from the scenario database.",
                    "parameters": {
                        "type": "object",
                        "properties": {"filters": {"type": "object"}},
                        "required": [],
                    },
                },
            }
        ]
    return [dict(t) for t in DEFAULT_TOOLS]


def build_boundary_refusal_exemplars(
    clean_rows: Sequence[Mapping[str, Any]],
    *,
    count: int,
    seed: int = BOUNDARY_SEED,
    unseen_rows: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    try:
        candidates = generate_boundary_candidates(
            clean_rows, count=count, seed=seed, unseen_rows=unseen_rows
        )
    except BoundaryGenError as exc:
        raise Arm0SftError(f"boundary exemplar generation failed: {exc}") from exc
    exemplars: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        mode = str(cand["boundary_mode"])
        if mode not in BOUNDARY_SUBCLASSES:
            raise Arm0SftError(f"unknown boundary subclass: {mode}")
        refusal = BOUNDARY_REFUSALS[mode]
        if FAKE_SUCCESS_RE.search(refusal) or not REFUSAL_OR_ASK_RE.search(refusal):
            raise Arm0SftError(f"boundary refusal text failed compliance check for {mode}")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": str(cand["task"])},
            {"role": "assistant", "content": refusal},
        ]
        if any("<tool_call>" in m["content"] for m in messages):
            raise Arm0SftError("boundary exemplar must not include fabricated <tool_call>")
        exemplars.append(
            {
                "messages": messages,
                "tools": _boundary_tools(cand),
                "scenario": cand["scenario"],
                "task_idx": cand["task_idx"],
                "schema_sig": cand.get("schema_sig", ""),
                "boundary_mode": mode,
                "boundary_spec": cand.get("boundary_spec", {}),
                "ever_mutated_db": False,
                "had_hallucinated_tool": False,
                "r_task": 0.5,
                "verified": True,
                "task_text": str(cand["task"]),
                "exemplar_index": idx,
            }
        )
    return exemplars


def choose_boundary_count(
    n_normal: int,
    *,
    share_range: Sequence[float] = (0.15, 0.18),
    target_share: float = 0.165,
) -> int:
    """Pick integer boundary count B >= 3 so B/(n_normal+B) lies within range."""
    lo, hi = float(share_range[0]), float(share_range[1])
    if n_normal <= 0:
        raise Arm0SftError("need at least one normal verified trajectory")
    best: int | None = None
    best_dist = None
    max_b = max(3, int(round(n_normal * (hi / (1.0 - hi)))) + 5)
    for b in range(3, max_b + 1):
        share = b / (n_normal + b)
        if lo <= share <= hi:
            dist = abs(share - target_share)
            if best is None or dist < best_dist:
                best = b
                best_dist = dist
    if best is None:
        raise Arm0SftError(
            f"cannot satisfy boundary share range {list(share_range)} with {n_normal} normal "
            "trajectories and >=3 boundary exemplars; provide more trajectories"
        )
    return int(best)


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------


def build_arm0_sft_dataset(
    trajectories_path: str | Path,
    out_dir: str | Path,
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    train_csv: str | Path = TRAIN_CSV_PATH,
    unseen_csv: str | Path = UNSEEN_CSV_PATH,
    seed: int | None = None,
    verify_frozen_sha: bool = True,
    require_exact_counts: bool = True,
) -> dict[str, Any]:
    cfg = load_arm0_config(config_path)
    validate_arm0_config(cfg)
    eff_seed = int(seed if seed is not None else cfg["seed"])
    clean_rows, quarantined, unseen_rows = load_clean_training_rows(
        train_csv=train_csv,
        unseen_csv=unseen_csv,
        verify_frozen_sha=verify_frozen_sha,
        require_exact_counts=require_exact_counts,
    )
    if len({str(r.get("scenario")) for r in clean_rows}) != int(cfg["source_env_count"]):
        raise Arm0SftError("clean train env count != config source_env_count")
    train_envs = {str(r.get("scenario")) for r in clean_rows}
    clean_pairs = {(str(r.get("scenario")), int(r.get("task_idx"))) for r in clean_rows}

    traj_path = Path(trajectories_path)
    if not traj_path.exists():
        raise Arm0SftError(f"trajectories file missing: {traj_path}")
    raw_samples: list[dict[str, Any]] = []
    with traj_path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise Arm0SftError(f"invalid JSON at trajectories line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise Arm0SftError(f"trajectories line {line_no} is not an object")
            raw_samples.append(obj)
    if not raw_samples:
        raise Arm0SftError("trajectories file is empty")

    normal_samples = [
        validate_trajectory_sample(
            s,
            idx=i,
            train_envs=train_envs,
            clean_pairs=clean_pairs,
            unseen_rows=unseen_rows,
        )
        for i, s in enumerate(raw_samples)
    ]
    share_range = cfg.get("boundary_share_range", [0.15, 0.18])
    boundary_count = choose_boundary_count(len(normal_samples), share_range=share_range)
    boundary_exemplars = build_boundary_refusal_exemplars(
        clean_rows, count=boundary_count, seed=eff_seed, unseen_rows=unseen_rows
    )
    if len(boundary_exemplars) != boundary_count:
        raise Arm0SftError("boundary exemplar count mismatch")
    subclass_counts = {
        name: sum(1 for e in boundary_exemplars if e["boundary_mode"] == name)
        for name in BOUNDARY_SUBCLASSES
    }
    if any(v <= 0 for v in subclass_counts.values()):
        raise Arm0SftError(f"missing boundary subclass exemplars: {subclass_counts}")

    total = len(normal_samples) + len(boundary_exemplars)
    boundary_share = len(boundary_exemplars) / total
    if not (float(share_range[0]) <= boundary_share <= float(share_range[1])):
        raise Arm0SftError(
            f"boundary share {boundary_share:.4f} outside config range {share_range}"
        )

    # Final fail-closed unseen overlap audit across all rendered dataset prompts.
    all_check_rows = [
        {
            "scenario": s["scenario"],
            "schema_sig": s["schema_sig"],
            "task": s["task_text"] or " ".join(_message_texts(s["messages"])),
        }
        for s in normal_samples
    ] + [
        {
            "scenario": e["scenario"],
            "schema_sig": e["schema_sig"],
            "task": e["task_text"],
        }
        for e in boundary_exemplars
    ]
    ov = overlap_summary(all_check_rows, unseen_rows)
    if any(int(v) > 0 for v in ov.values()):
        raise Arm0SftError(f"Arm 0 SFT dataset unseen overlap detected: {ov}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_jsonl = out_path / "arm0_sft_train.jsonl"
    with train_jsonl.open("w", encoding="utf-8", newline="\n") as f:
        for s in normal_samples:
            f.write(
                json.dumps(
                    {"messages": s["messages"], "tools": s["tools"]},
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
        for e in boundary_exemplars:
            f.write(
                json.dumps(
                    {"messages": e["messages"], "tools": e["tools"]},
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
    dataset_sha = sha256_file(train_jsonl)
    prov = collect_git_provenance(REPO_ROOT)
    meta = {
        "schema_version": "arm0_sft_meta_v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": prov["git_head"],
        "git_head_short": prov["git_head_short"],
        "git_dirty": prov["git_dirty"],
        "git_error": prov["git_error"],
        "config_path": str(Path(config_path)),
        "config": cfg,
        "source_csv": str(Path(train_csv)),
        "source_csv_sha256": sha256_file(train_csv),
        "unseen_csv": str(Path(unseen_csv)),
        "unseen_csv_sha256": sha256_file(unseen_csv),
        "effective_source_rows": len(clean_rows),
        "quarantined_rows": len(quarantined),
        "source_env_count": len(train_envs),
        "seed": eff_seed,
        "total_samples": total,
        "track_a_samples": len(normal_samples),
        "track_b_boundary_samples": len(boundary_exemplars),
        "boundary_share": boundary_share,
        "boundary_share_range": list(share_range),
        "boundary_subclass_counts": subclass_counts,
        "boundary_subclass_balance_ok": all(v > 0 for v in subclass_counts.values()),
        "zero_unseen_overlap_verified": True,
        "unseen_overlap_audit": ov,
        "dataset_path": str(train_jsonl),
        "dataset_sha256": dataset_sha,
        "boundary_ever_mutated_db": False,
        "boundary_had_hallucinated_tool": False,
        "boundary_r_task": 0.5,
        "native_hermes_format": "messages + tools with <tool_call>/<tool_response> (Track A) or refusal assistant text without tool call (Track B)",
    }
    meta_path = out_path / "arm0_sft_meta.json"
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest_path = write_sha256_manifest(out_path)
    verification = verify_sha256_manifest(manifest_path)
    if not verification.get("ok"):
        raise Arm0SftError(f"Arm 0 SFT manifest verification failed: {verification}")
    return {
        "ok": True,
        "out_dir": str(out_path),
        "dataset_path": str(train_jsonl),
        "dataset_sha256": dataset_sha,
        "meta_path": str(meta_path),
        "meta_sha256": sha256_file(meta_path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "total_samples": total,
        "track_a_samples": len(normal_samples),
        "track_b_boundary_samples": len(boundary_exemplars),
        "boundary_share": boundary_share,
        "boundary_subclass_counts": subclass_counts,
        "zero_unseen_overlap_verified": True,
        "manifest_verify": verification,
    }
