"""Arm 0 lightweight SFT dataset builder (simple RFT/STaR-style pipeline).

Pipeline:
  1. consume base-rollout trajectories from the frozen training subset;
  2. keep only trajectories with complete official-verifier success metadata
     (``verified is True``, finite ``r_task > 0``, ``verifier_invoked is True``,
     ``verify_passed is True``, ``terminal_state_ok is True``,
     ``had_hallucinated_tool is False``, ``infra_5xx is False``,
     ``boundary_mode == "normal"``, matching frozen ``schema_sig``/task and
     matching tool-schema fingerprint, all called tools declared in the exact
     AWM tool schema, native ``role="tool"`` observations);
  3. reject any trajectory touching AWM-Unseen (scenario / schema_sig / task /
     13-gram overlap), quarantined rows, or malformed messages;
  4. deduplicate by canonical prompt+messages and write Hermes/Qwen3 SFT JSONL
     rows ``{"messages": [...], "tools": [...]}`` plus a provenance meta file.

No synthetic tools, no fixed refusal templates, no self-stamped verified flags.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .awm_prompt import (
    SYSTEM_PROMPT,
    canonicalize_qwen3_messages,
    message_has_tool_call,
    normalize_tool_schemas,
    tool_schema_fingerprint,
)
from .boundary_gen import (
    QUARANTINED_TRAIN_TASKS,
    TRAIN_CSV_PATH,
    UNSEEN_CSV_PATH,
    load_clean_training_rows,
    normalize_task_text,
    overlap_summary,
)
from .env_adapter import FROZEN_DIR, sha256_file
from .telemetry import collect_git_provenance, verify_sha256_manifest, write_sha256_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "arms" / "arm0_sft.yaml"

class Arm0SftError(RuntimeError):
    pass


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


def _assert_not_frozen_output(out_dir: str | Path) -> None:
    resolved = Path(out_dir).resolve()
    try:
        resolved.relative_to(FROZEN_DIR.resolve())
    except ValueError:
        return
    raise Arm0SftError(f"refusing to write output inside frozen data directory: {resolved}")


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
    if not isinstance(cfg.get("trainer"), Mapping):
        errors.append("trainer mapping required")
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
    clean_source_rows: Mapping[tuple[str, int], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate one candidate trajectory; raise Arm0SftError if not SFT-eligible."""
    if not isinstance(sample, Mapping):
        raise Arm0SftError(f"trajectory[{idx}] is not a JSON object")
    scenario_raw = sample.get("scenario")
    scenario = str(scenario_raw or "")
    if not isinstance(scenario_raw, str) or not scenario.strip():
        raise Arm0SftError(f"trajectory[{idx}] missing scenario")
    task_idx = _strict_int(sample.get("task_idx"))
    if task_idx is None:
        raise Arm0SftError(f"trajectory[{idx}] invalid/missing task_idx")
    if scenario not in train_envs or (scenario, task_idx) not in clean_pairs:
        raise Arm0SftError(
            f"trajectory[{idx}] ({scenario}, {task_idx}) is not in the clean 735-env training tasks"
        )
    if (scenario, task_idx) in QUARANTINED_TRAIN_TASKS:
        raise Arm0SftError(f"trajectory[{idx}] quarantined task rejected: ({scenario}, {task_idx})")

    if sample.get("boundary_mode") != "normal":
        raise Arm0SftError(
            f"trajectory[{idx}] boundary_mode={sample.get('boundary_mode')!r}; "
            "only verified Track-A successes are SFT data"
        )
    r_task = sample.get("r_task")
    try:
        r_task_val = float(r_task) if r_task is not None and not isinstance(r_task, bool) else None
    except (TypeError, ValueError):
        r_task_val = None
    if r_task_val is None or not math.isfinite(r_task_val) or r_task_val <= 0.0:
        raise Arm0SftError(
            f"trajectory[{idx}] requires finite r_task>0 (got r_task={r_task!r})"
        )
    if sample.get("verified") is not True:
        raise Arm0SftError(
            f"trajectory[{idx}] requires verified=true metadata (got verified={sample.get('verified')!r})"
        )
    for key in ("verify_passed", "terminal_state_ok", "verifier_invoked"):
        if sample.get(key) is not True:
            raise Arm0SftError(f"trajectory[{idx}] {key} is not true")
    if sample.get("had_hallucinated_tool") is not False:
        raise Arm0SftError(f"trajectory[{idx}] had hallucinated tool call")
    if sample.get("infra_5xx") is not False:
        raise Arm0SftError(f"trajectory[{idx}] is an infra failure trajectory")
    for key in ("is_infra_5xx", "injected_5xx"):
        if key in sample and sample.get(key) is not None and sample.get(key) is not False:
            raise Arm0SftError(f"trajectory[{idx}] is an infra failure trajectory ({key})")

    schema_sig_raw = sample.get("schema_sig")
    if not isinstance(schema_sig_raw, str) or not schema_sig_raw.strip():
        raise Arm0SftError(f"trajectory[{idx}] missing schema_sig")
    schema_sig = schema_sig_raw.strip()
    source_row = None
    if clean_source_rows is not None:
        source_row = clean_source_rows.get((scenario, task_idx))
        if source_row is None:
            raise Arm0SftError(f"trajectory[{idx}] ({scenario}, {task_idx}) missing from clean training rows")
        frozen_schema = str(source_row.get("schema_sig", "") or "")
        if schema_sig != frozen_schema:
            raise Arm0SftError(
                f"trajectory[{idx}] schema_sig={schema_sig!r} != frozen schema_sig={frozen_schema!r}"
            )

    tools_raw = sample.get("tools")
    if not isinstance(tools_raw, list) or not tools_raw:
        raise Arm0SftError(f"trajectory[{idx}] missing real AWM tool schema")
    tools = normalize_tool_schemas(tools_raw)
    if not tools or len(tools) != len(tools_raw):
        raise Arm0SftError(f"trajectory[{idx}] tools schema normalized to empty/incomplete")
    tools_count, tools_sig = tool_schema_fingerprint(tools)
    expected_count = _strict_int(sample.get("tools_schema_count"))
    expected_sig = sample.get("tools_schema_sha256")
    if expected_count != tools_count or not isinstance(expected_sig, str) or expected_sig != tools_sig:
        raise Arm0SftError(
            f"trajectory[{idx}] tools schema fingerprint mismatch "
            f"(count={expected_count!r} vs {tools_count}, sha={expected_sig!r} vs {tools_sig})"
        )
    tool_names = {str((t.get("function") or {}).get("name") or "") for t in tools}

    messages = sample.get("arm0_messages")
    if not isinstance(messages, list) or not messages:
        messages = sample.get("messages")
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
    if any(
        m["role"] == "user"
        and ("<tool_response>" in m["content"] or "</tool_response>" in m["content"])
        for m in norm_messages
    ):
        raise Arm0SftError(f"trajectory[{idx}] legacy user <tool_response> wrapper rejected")
    if not any(m["role"] == "tool" and m["content"].strip() for m in norm_messages):
        raise Arm0SftError(f"trajectory[{idx}] must contain non-empty role=tool observations")
    if not message_has_tool_call(norm_messages):
        raise Arm0SftError(f"trajectory[{idx}] must contain real assistant tool_calls")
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

    task_raw = sample.get("task")
    if task_raw is None or (isinstance(task_raw, str) and not task_raw.strip()):
        task_raw = sample.get("task_text")
    if not isinstance(task_raw, str) or not task_raw.strip():
        raise Arm0SftError(f"trajectory[{idx}] missing task text")
    task_text = task_raw
    if source_row is not None:
        frozen_task = str(source_row.get("task", "") or "")
        if normalize_task_text(task_text) != normalize_task_text(frozen_task):
            raise Arm0SftError(f"trajectory[{idx}] task text does not match frozen clean row")

    user_texts = [m["content"] for m in norm_messages if m["role"] == "user"]
    check_text = "\n".join([task_text, *user_texts]).strip()
    if not check_text:
        raise Arm0SftError(f"trajectory[{idx}] missing task/user prompt text")

    unseen_scenarios = {str(r.get("scenario", "")) for r in unseen_rows}
    unseen_sigs = {str(r.get("schema_sig", "")) for r in unseen_rows if r.get("schema_sig")}
    if scenario in unseen_scenarios:
        raise Arm0SftError(f"trajectory[{idx}] unseen scenario leak: {scenario}")
    if schema_sig in unseen_sigs:
        raise Arm0SftError(f"trajectory[{idx}] unseen schema_sig leak: {schema_sig}")
    check_row = {"scenario": scenario, "schema_sig": schema_sig, "task": check_text}
    ov = overlap_summary([check_row], unseen_rows)
    if any(int(v) > 0 for v in ov.values()):
        raise Arm0SftError(f"trajectory[{idx}] unseen overlap rejected: {ov}")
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
        "task_text": task_text,
        "r_task": r_task_val,
        "tools_schema_count": tools_count,
        "tools_schema_sha256": tools_sig,
    }


def _structural_quality(sample: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic structural trajectory quality metrics (no LLM judge)."""
    messages = sample.get("messages") or []
    tool_calls: list[tuple[str, str]] = []
    n_assistant_turns = 0
    had_tool_error = False
    for m in messages:
        role = str(m.get("role", ""))
        if role == "assistant":
            n_assistant_turns += 1
            for call in m.get("tool_calls") or []:
                fn = call.get("function") if isinstance(call.get("function"), Mapping) else {}
                name = str(fn.get("name", "") or "")
                args_s = str(fn.get("arguments", "") or "")
                tool_calls.append((name, args_s))
        elif role == "tool":
            raw_c = str(m.get("content", "") or "").strip()
            if raw_c.startswith("{"):
                try:
                    parsed_obs = json.loads(raw_c)
                except Exception:  # noqa: BLE001
                    parsed_obs = None
                if isinstance(parsed_obs, Mapping):
                    rt = str(parsed_obs.get("reward_type", "") or "").strip().lower()
                    if parsed_obs.get("error") or rt in {
                        "invalid_args",
                        "server_error",
                        "http_404",
                        "http_4xx",
                        "http_500_app",
                    }:
                        had_tool_error = True
                        continue
            low = raw_c.lower()
            if "error calling " in low and "status code:" in low:
                had_tool_error = True
    seen_calls: set[tuple[str, str]] = set()
    dup_calls = 0
    max_consec_dup = 0
    cur_consec = 0
    prev_call: tuple[str, str] | None = None
    for call in tool_calls:
        if call in seen_calls:
            dup_calls += 1
        seen_calls.add(call)
        if call == prev_call:
            cur_consec += 1
            max_consec_dup = max(max_consec_dup, cur_consec)
        else:
            cur_consec = 0
        prev_call = call
    # Recovery means a tool returned an error, yet the trajectory still passed official verify.
    return {
        "n_assistant_turns": n_assistant_turns,
        "n_tool_calls": len(tool_calls),
        "unique_tool_calls": len(seen_calls),
        "dup_tool_calls": dup_calls,
        "max_consec_dup_tool_calls": max_consec_dup,
        "had_error_recovery": bool(had_tool_error and len(tool_calls) >= 2),
    }


def _load_outcomes_class_map(outcomes_path: str | Path | None) -> dict[tuple[str, int], dict[str, Any]]:
    if outcomes_path is None:
        return {}
    p = Path(outcomes_path)
    if not p.is_file():
        raise Arm0SftError(f"outcomes_path missing: {p}")
    mapping: dict[tuple[str, int], dict[str, Any]] = {}
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        if str(row.get("boundary_mode", "normal")) != "normal":
            continue
        sc = str(row.get("scenario", "") or "")
        tidx = _strict_int(row.get("task_idx"))
        if not sc or tidx is None:
            continue
        mapping[(sc, tidx)] = {
            "candidate_class": str(row.get("candidate_class") or row.get("normalized_class") or ""),
            "pass_count": row.get("pass_count"),
            "bucket": str(row.get("bucket") or ""),
        }
    return mapping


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
    outcomes_path: str | Path | None = None,
    max_per_task_all_pass: int | None = None,
    max_per_task_mixed: int | None = None,
    max_per_task_all_fail: int | None = None,
    max_dup_tool_calls: int | None = None,
    exclude_dropped_5xx: bool = False,
    tokenizer_path: str | Path | None = None,
    max_seq_len: int | None = None,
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
    clean_source_rows = {
        (str(r.get("scenario")), int(r.get("task_idx"))): r for r in clean_rows
    }
    clean_pairs = set(clean_source_rows)
    outcomes_map = _load_outcomes_class_map(outcomes_path)

    tokenizer = None
    seq_limit = int(max_seq_len if max_seq_len is not None else (cfg.get("max_seq_len") or 24576))
    if tokenizer_path is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)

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

    validated: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    rejection_counts: dict[str, int] = {}
    dedup_seen: set[str] = set()
    duplicates = 0

    def _reject(idx: int, reason_cat: str, detail: str) -> None:
        rejection_counts[reason_cat] = rejection_counts.get(reason_cat, 0) + 1
        rejected.append({"index": idx, "category": reason_cat, "reason": detail})

    for i, raw in enumerate(raw_samples):
        try:
            sample = validate_trajectory_sample(
                raw,
                idx=i,
                train_envs=train_envs,
                clean_pairs=clean_pairs,
                unseen_rows=unseen_rows,
                clean_source_rows=clean_source_rows,
            )
        except Arm0SftError as exc:
            _reject(i, "validation_error", str(exc))
            continue
        key = _dedup_key(sample)
        if key in dedup_seen:
            duplicates += 1
            _reject(i, "duplicate_canonical", "duplicate canonical trajectory")
            continue
        dedup_seen.add(key)

        qual = _structural_quality(sample)
        if max_dup_tool_calls is not None and qual["dup_tool_calls"] > int(max_dup_tool_calls):
            _reject(
                i,
                "excessive_dup_tool_calls",
                f"dup_tool_calls={qual['dup_tool_calls']} > max_dup_tool_calls={max_dup_tool_calls}",
            )
            continue
        seq_tokens: int | None = None
        if tokenizer is not None:
            rendered = tokenizer.apply_chat_template(
                sample["messages"],
                tools=sample["tools"],
                tokenize=False,
                add_generation_prompt=False,
            )
            seq_tokens = len(tokenizer.encode(rendered, add_special_tokens=False))
            if seq_tokens > seq_limit:
                _reject(i, "seq_len_over_cap", f"seq_tokens={seq_tokens} > max_seq_len={seq_limit}")
                continue

        pair = (sample["scenario"], int(sample["task_idx"]))
        src_row = clean_source_rows.get(pair, {})
        num_tools = int(src_row.get("num_tools") or sample["tools_schema_count"] or 0)
        bucket = "bucket_std" if num_tools <= 42 else "bucket_heavy"
        out_info = outcomes_map.get(pair, {})
        c_class = out_info.get("candidate_class") or "unknown"
        if exclude_dropped_5xx and c_class == "dropped_5xx":
            _reject(
                i,
                "candidate_dropped_5xx",
                f"candidate ({pair[0]}, {pair[1]}) marked dropped_5xx in screening outcomes",
            )
            continue
        sample["quality"] = qual
        sample["seq_tokens"] = seq_tokens
        sample["bucket"] = out_info.get("bucket") or bucket
        sample["candidate_class"] = c_class
        sample["pass_count"] = out_info.get("pass_count")
        sample["source_model"] = str(raw.get("source_model") or "base_self_rft")
        sample["_input_index"] = i
        sample["_dedup_key"] = key
        validated.append(sample)

    # Group by (scenario, task_idx) for per-task multiplicity cap & structural ranking
    by_task: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for s in validated:
        by_task.setdefault((s["scenario"], int(s["task_idx"])), []).append(s)

    kept: list[dict[str, Any]] = []
    for pair in sorted(by_task.keys()):
        group = by_task[pair]
        c_cls = group[0]["candidate_class"]
        if c_cls == "all_pass":
            cap = max_per_task_all_pass
        elif c_cls == "mixed":
            cap = max_per_task_mixed
        elif c_cls == "all_fail":
            cap = max_per_task_all_fail if max_per_task_all_fail is not None else max_per_task_mixed
        else:
            # Fallback when outcomes_path not provided: infer from group multiplicity
            cap = max_per_task_all_pass if (len(group) >= 4 and max_per_task_all_pass is not None) else max_per_task_mixed
        # Rank within task: prefer error recovery (for non-all_pass), fewer duplicate calls, cleaner turn count
        ranked = sorted(
            group,
            key=lambda s: (
                0 if (s["candidate_class"] != "all_pass" and s["quality"]["had_error_recovery"]) else 1,
                int(s["quality"]["dup_tool_calls"]),
                int(s["quality"]["max_consec_dup_tool_calls"]),
                int(s["quality"]["n_assistant_turns"]),
                str(s["_dedup_key"]),
            ),
        )
        if cap is not None and int(cap) > 0 and len(ranked) > int(cap):
            for dropped in ranked[int(cap) :]:
                _reject(
                    int(dropped["_input_index"]),
                    f"per_task_cap_{c_cls}",
                    f"exceeded per-task cap={cap} for ({pair[0]}, {pair[1]}, class={c_cls})",
                )
            ranked = ranked[: int(cap)]
        kept.extend(ranked)

    if not kept:
        raise Arm0SftError(
            f"no verified successful trajectories passed filters (input={len(raw_samples)}, rejected={len(rejected)})"
        )

    # Curation diagnostics
    task_mult: dict[str, int] = {}
    class_counts: dict[str, int] = {}
    source_model_counts: dict[str, int] = {}
    bucket_counts: dict[str, int] = {"bucket_std": 0, "bucket_heavy": 0}
    turns_list: list[int] = []
    tools_list: list[int] = []
    dup_list: list[int] = []
    recovery_count = 0
    seq_tok_list: list[int] = []
    for s in kept:
        tk = f"{s['scenario']}|{s['task_idx']}"
        task_mult[tk] = task_mult.get(tk, 0) + 1
        cc = str(s["candidate_class"])
        class_counts[cc] = class_counts.get(cc, 0) + 1
        sm = str(s.get("source_model") or "base_self_rft")
        source_model_counts[sm] = source_model_counts.get(sm, 0) + 1
        bk = str(s["bucket"])
        bucket_counts[bk] = bucket_counts.get(bk, 0) + 1
        q = s["quality"]
        turns_list.append(int(q["n_assistant_turns"]))
        tools_list.append(int(q["n_tool_calls"]))
        dup_list.append(int(q["dup_tool_calls"]))
        if q["had_error_recovery"]:
            recovery_count += 1
        if s["seq_tokens"] is not None:
            seq_tok_list.append(int(s["seq_tokens"]))

    def _stat_summary(vals: list[int]) -> dict[str, Any]:
        if not vals:
            return {"count": 0}
        sv = sorted(vals)
        n = len(sv)
        return {
            "count": n,
            "mean": round(sum(sv) / n, 2),
            "p50": sv[int(0.50 * (n - 1))],
            "p90": sv[int(0.90 * (n - 1))],
            "max": sv[-1],
        }

    curation_stats = {
        "outcomes_path": str(outcomes_path) if outcomes_path is not None else None,
        "outcomes_sha256": sha256_file(outcomes_path) if outcomes_path is not None else None,
        "exclude_dropped_5xx": bool(exclude_dropped_5xx),
        "max_per_task_all_pass": max_per_task_all_pass,
        "max_per_task_mixed": max_per_task_mixed,
        "max_per_task_all_fail": max_per_task_all_fail,
        "max_dup_tool_calls": max_dup_tool_calls,
        "max_seq_len_filter": seq_limit if tokenizer is not None else None,
        "unique_tasks": len(task_mult),
        "unique_envs": len({s["scenario"] for s in kept}),
        "per_task_multiplicity_hist": {
            str(m): sum(1 for v in task_mult.values() if v == m)
            for m in sorted(set(task_mult.values()))
        },
        "candidate_class_counts": class_counts,
        "source_model_counts": source_model_counts,
        "bucket_counts": bucket_counts,
        "error_recovery_trajectories": recovery_count,
        "turns_stats": _stat_summary(turns_list),
        "tool_calls_stats": _stat_summary(tools_list),
        "dup_tool_calls_stats": _stat_summary(dup_list),
        "seq_tokens_stats": _stat_summary(seq_tok_list),
        "rejection_counts_by_category": rejection_counts,
    }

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
    _assert_not_frozen_output(out_path)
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
        "curation_stats": curation_stats,
        "pipeline": "base rollouts -> official verifier r_task>0 & verified metadata -> structural quality & per-task multiplicity curation -> dedup & declared-tool filter -> SFT JSONL",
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
        "curation_stats": curation_stats,
        "zero_unseen_overlap_verified": True,
        "manifest_verify": verification,
    }
