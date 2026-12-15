"""Arm 0 lightweight SFT dataset builder (simple RFT/STaR-style pipeline).

Pipeline:
  1. consume base-rollout trajectories from the frozen training subset;
  2. keep only trajectories with official-verifier success metadata
     (``r_task > 0``, ``verified is True``, ``had_hallucinated_tool`` false,
     non-infra, all called tools declared in the real AWM tool schema);
  3. reject any trajectory touching AWM-Unseen (scenario / schema_sig / task /
     13-gram overlap), quarantined rows, or malformed messages;
  4. deduplicate by canonical prompt+messages and write Hermes/Qwen3 SFT JSONL
     rows ``{"messages": [...], "tools": [...]}`` plus a provenance meta file.

No synthetic tools, no fixed refusal templates, no self-stamped verified flags.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .awm_prompt import (
    SYSTEM_PROMPT,
    canonicalize_qwen3_messages,
    message_has_tool_call,
    message_has_tool_response,
    normalize_tool_schemas,
    tool_schema_fingerprint,
)
from .boundary_gen import (
    QUARANTINED_TRAIN_TASKS,
    TRAIN_CSV_PATH,
    UNSEEN_CSV_PATH,
    load_clean_training_rows,
    overlap_summary,
)
from .env_adapter import sha256_file
from .telemetry import collect_git_provenance, verify_sha256_manifest, write_sha256_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "arms" / "arm0_sft.yaml"

class Arm0SftError(RuntimeError):
    pass


def load_arm0_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise Arm0SftError(f"Arm 0 config missing: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise Arm0SftError(f"Arm 0 config root must be mapping: {p}")
    return data


def validate_arm0_config(cfg: Mapping[str, Any]) -> None:
    errors: list[str] = []
    if cfg.get("model") != "Qwen/Qwen3-4B-Instruct-2507":
        errors.append(f"model={cfg.get('model')!r} != Qwen/Qwen3-4B-Instruct-2507")
    if int(cfg.get("lora_r", 0) or 0) != 32 or int(cfg.get("lora_alpha", 0) or 0) != 32:
        errors.append("lora_r/lora_alpha must be 32/32")
    if cfg.get("merge_on_export") is not True:
        errors.append("merge_on_export must be true")
    epochs = cfg.get("num_train_epochs")
    if not isinstance(epochs, (int, float)) or isinstance(epochs, bool) or not (0.5 <= float(epochs) <= 2.0):
        errors.append(f"num_train_epochs={epochs!r} outside [0.5, 2.0]")
    if not isinstance(cfg.get("dataset"), Mapping) or not isinstance(cfg.get("trainer"), Mapping):
        errors.append("dataset/trainer mappings required")
    if errors:
        raise Arm0SftError("Arm 0 config violation: " + "; ".join(errors))


def _message_texts(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    return [str(m.get("content", "") or "") for m in messages if isinstance(m, Mapping)]


def validate_trajectory_sample(
    sample: Mapping[str, Any],
    *,
    idx: int,
    train_envs: set[str],
    clean_pairs: set[tuple[str, int]],
    unseen_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate one candidate trajectory; raise Arm0SftError if not SFT-eligible."""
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
            f"trajectory[{idx}] ({scenario}, {task_idx}) is not in the clean 735-env training tasks"
        )
    if (scenario, task_idx) in QUARANTINED_TRAIN_TASKS:
        raise Arm0SftError(f"trajectory[{idx}] quarantined task rejected: ({scenario}, {task_idx})")

    boundary_mode = str(sample.get("boundary_mode", "normal") or "normal")
    if boundary_mode != "normal":
        raise Arm0SftError(
            f"trajectory[{idx}] boundary_mode={boundary_mode!r}; only verified Track-A successes are SFT data"
        )
    r_task = sample.get("r_task")
    try:
        r_task_val = float(r_task) if r_task is not None and not isinstance(r_task, bool) else None
    except (TypeError, ValueError):
        r_task_val = None
    if sample.get("verified") is not True or r_task_val is None or r_task_val <= 0.0:
        raise Arm0SftError(
            f"trajectory[{idx}] requires verified=true metadata AND r_task>0 (got verified="
            f"{sample.get('verified')!r}, r_task={r_task!r})"
        )
    for key in ("verify_passed", "terminal_state_ok"):
        if key in sample and sample.get(key) is not True:
            raise Arm0SftError(f"trajectory[{idx}] {key} is not true")
    if sample.get("verifier_invoked") is False:
        raise Arm0SftError(f"trajectory[{idx}] verifier_invoked=false")
    if bool(sample.get("is_infra_5xx", False)) or bool(sample.get("infra_5xx", False)):
        raise Arm0SftError(f"trajectory[{idx}] is an infra failure trajectory")
    if sample.get("had_hallucinated_tool", False) not in (False, None):
        raise Arm0SftError(f"trajectory[{idx}] had hallucinated tool call")

    tools_raw = sample.get("tools")
    if not isinstance(tools_raw, list) or not tools_raw:
        raise Arm0SftError(f"trajectory[{idx}] missing real AWM tool schema")
    tools = normalize_tool_schemas(tools_raw)
    if not tools:
        raise Arm0SftError(f"trajectory[{idx}] tools schema normalized to empty")
    tool_names = {str((t.get("function") or {}).get("name") or "") for t in tools}

    messages = sample.get("messages")
    if not isinstance(messages, list) or not messages:
        messages = sample.get("arm0_messages")
    if not isinstance(messages, list) or not messages:
        raise Arm0SftError(f"trajectory[{idx}] missing native Hermes messages list")
    for mi, m in enumerate(messages):
        if not isinstance(m, Mapping):
            raise Arm0SftError(f"trajectory[{idx}].messages[{mi}] is not an object")
        role = str(m.get("role", "") or "")
        if role not in {"system", "user", "assistant", "tool"}:
            raise Arm0SftError(f"trajectory[{idx}].messages[{mi}] invalid role={role!r}")
    norm_messages = canonicalize_qwen3_messages(messages)
    if not any(m["role"] == "user" and m["content"].strip() for m in norm_messages):
        raise Arm0SftError(f"trajectory[{idx}] missing non-empty user message")
    if not message_has_tool_call(norm_messages) or not message_has_tool_response(norm_messages):
        raise Arm0SftError(f"trajectory[{idx}] must contain real assistant tool_calls and role=tool observations")
    for mi, m in enumerate(norm_messages):
        if m["role"] == "assistant":
            for call in m.get("tool_calls") or []:
                name = str(((call.get("function") or {}).get("name", "")) or "")
                if not name:
                    raise Arm0SftError(f"trajectory[{idx}].messages[{mi}] tool_call missing name")
                if name not in tool_names:
                    raise Arm0SftError(
                        f"trajectory[{idx}].messages[{mi}] called undeclared tool {name!r} (hallucinated)"
                    )
    if not any(m["role"] == "system" for m in norm_messages):
        norm_messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    last = norm_messages[-1]
    if last["role"] != "assistant" or not last["content"].strip() or last.get("tool_calls"):
        raise Arm0SftError(
            f"trajectory[{idx}] must end with a non-empty final assistant answer (no pending tool call)"
        )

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
    check_row = {"scenario": scenario, "schema_sig": schema_sig, "task": check_text}
    ov = overlap_summary([check_row], unseen_rows)
    if any(int(v) > 0 for v in ov.values()):
        raise Arm0SftError(f"trajectory[{idx}] unseen overlap rejected: {ov}")
    if task_text:
        task_ov = overlap_summary(
            [{"scenario": scenario, "schema_sig": schema_sig, "task": task_text}], unseen_rows
        )
        if any(int(v) > 0 for v in task_ov.values()):
            raise Arm0SftError(f"trajectory[{idx}] unseen task overlap rejected: {task_ov}")

    tools_count, tools_sig = tool_schema_fingerprint(tools)
    return {
        "messages": norm_messages,
        "tools": tools,
        "scenario": scenario,
        "task_idx": task_idx,
        "schema_sig": schema_sig,
        "task_text": task_text or (user_texts[0] if user_texts else ""),
        "r_task": r_task_val,
        "tools_schema_count": tools_count,
        "tools_schema_sha256": tools_sig,
    }


def _dedup_key(sample: Mapping[str, Any]) -> str:
    payload = {
        "scenario": sample["scenario"],
        "task_idx": sample["task_idx"],
        "messages": sample["messages"],
        "tools_sig": sample["tools_schema_sha256"],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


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
    clean_rows, quarantined, unseen_rows = load_clean_training_rows(
        train_csv=train_csv,
        unseen_csv=unseen_csv,
        verify_frozen_sha=verify_frozen_sha,
        require_exact_counts=require_exact_counts,
    )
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

    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    dedup_seen: set[str] = set()
    duplicates = 0
    for i, raw in enumerate(raw_samples):
        try:
            sample = validate_trajectory_sample(
                raw,
                idx=i,
                train_envs=train_envs,
                clean_pairs=clean_pairs,
                unseen_rows=unseen_rows,
            )
        except Arm0SftError as exc:
            rejected.append({"index": i, "reason": str(exc)})
            continue
        key = _dedup_key(sample)
        if key in dedup_seen:
            duplicates += 1
            rejected.append({"index": i, "reason": "duplicate canonical trajectory"})
            continue
        dedup_seen.add(key)
        kept.append(sample)
    if not kept:
        raise Arm0SftError(
            f"no verified successful trajectories passed filters (input={len(raw_samples)}, rejected={len(rejected)})"
        )

    all_check_rows = [
        {
            "scenario": s["scenario"],
            "schema_sig": s["schema_sig"],
            "task": s["task_text"] or " ".join(_message_texts(s["messages"])),
        }
        for s in kept
    ]
    ov = overlap_summary(all_check_rows, unseen_rows)
    if any(int(v) > 0 for v in ov.values()):
        raise Arm0SftError(f"Arm 0 SFT dataset unseen overlap detected: {ov}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_jsonl = out_path / "arm0_sft_train.jsonl"
    with train_jsonl.open("w", encoding="utf-8", newline="\n") as f:
        for s in kept:
            f.write(
                json.dumps(
                    {"messages": s["messages"], "tools": s["tools"]},
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
    dataset_sha = sha256_file(train_jsonl)
    prov = collect_git_provenance(REPO_ROOT)
    meta = {
        "schema_version": "arm0_sft_meta_v2_rft",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": prov["git_head"],
        "git_head_short": prov["git_head_short"],
        "git_dirty": prov["git_dirty"],
        "git_error": prov["git_error"],
        "config_path": str(Path(config_path)),
        "config": cfg,
        "source_trajectories": str(traj_path),
        "source_trajectories_sha256": sha256_file(traj_path),
        "source_csv": str(Path(train_csv)),
        "source_csv_sha256": sha256_file(train_csv),
        "unseen_csv": str(Path(unseen_csv)),
        "unseen_csv_sha256": sha256_file(unseen_csv),
        "effective_source_rows": len(clean_rows),
        "quarantined_rows": len(quarantined),
        "source_env_count": len(train_envs),
        "seed": int(seed if seed is not None else cfg["seed"]),
        "input_trajectories": len(raw_samples),
        "total_samples": len(kept),
        "duplicates_dropped": duplicates,
        "rejected_count": len(rejected),
        "rejected_reasons_sample": rejected[:20],
        "pipeline": "base rollouts -> official verifier r_task>0 & verified metadata -> dedup & declared-tool filter -> SFT JSONL",
        "zero_unseen_overlap_verified": True,
        "unseen_overlap_audit": ov,
        "dataset_path": str(train_jsonl),
        "dataset_sha256": dataset_sha,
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
        "input_trajectories": len(raw_samples),
        "total_samples": len(kept),
        "duplicates_dropped": duplicates,
        "rejected_count": len(rejected),
        "zero_unseen_overlap_verified": True,
        "manifest_verify": verification,
    }
