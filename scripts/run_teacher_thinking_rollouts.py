#!/usr/bin/env python3
"""Standalone Thinking-teacher rollout collector with strict thinking stripping
and student-tokenizer visible-budget verification.

Designed for open-weight Qwen3 Thinking teachers (e.g.,
``Qwen/Qwen3-30B-A3B-Thinking-2507``) running on vLLM against real
``OpenEnv@be4c714`` via ``scripts/awm_env_server.py``.

Hard protocol invariants (student contract unchanged):
- Student visible turns: ``max_turns=20``, each visible assistant turn
  (content + Hermes tool_call, rendered with real student tokenizer
  ``Qwen3-4B-Instruct-2507``) ``<= 512`` tokens, ``max_parallel_calls=1``.
- Student visible shared container: ``assistant + tool obs <= 16384`` tokens,
  total ``<= 24576`` tokens.
- Teacher thinking is allowed a larger per-turn generation budget
  (e.g., ``--teacher-max-tokens 4096``), is strictly separated at ``</think>``,
  is NEVER written into SFT ``messages`` or fed back into subsequent turns,
  and is NEVER passed to ``parse_hermes_tool_calls``.
- Any ``finish_reason=="length"``, missing/malformed ``</think>``, or visible
  turn ``> 512`` tokens fails closed (trajectory rejected; zero hard truncation
  of JSON or tool calls).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b.awm_prompt import (  # noqa: E402
    SYSTEM_PROMPT,
    TOOL_CALL_RE,
    canonicalize_qwen3_messages,
    clean_assistant_content,
    compact_tool_schemas,
    make_openai_tool_schema,
    normalize_tool_schemas,
    parse_hermes_tool_calls,
    tool_schema_fingerprint,
)
from gate5b.telemetry import collect_git_provenance  # noqa: E402
from gate5b.tool_env import truncate_obs_text  # noqa: E402

THINKING_STRIP_RULE = (
    "prompt_ends_with_<think>\\n; reject finish_reason==length; "
    "require exact single </think> and no <think> in visible; "
    "strip reasoning before </think> completely from messages and history; "
    "verify visible assistant turn <= visible_max_tokens with student tokenizer"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def strip_thinking_strict(
    raw_text: str,
    finish_reason: str | None,
    *,
    prompt_opened_think: bool,
) -> tuple[str | None, str | None, str | None]:
    """Return ``(reasoning_text, visible_text, reject_reason)``.

    Fail-closed: never falls back to raw_text if thinking tags are missing or
    malformed, and never truncates partial outputs when finish_reason=='length'.
    """
    if finish_reason == "length":
        return None, None, "teacher_turn_length_truncated"

    close_tag = "</think>"
    open_tag = "<think>"
    close_count = raw_text.count(close_tag)
    if close_count == 0:
        return None, None, "missing_think_close"
    if close_count > 1:
        return None, None, "multiple_think_close"

    close_idx = raw_text.index(close_tag)
    reasoning_part = raw_text[:close_idx]
    visible_part = raw_text[close_idx + len(close_tag) :].lstrip("\r\n")

    if not prompt_opened_think:
        if open_tag not in reasoning_part:
            return None, None, "missing_think_open"
        open_idx = reasoning_part.index(open_tag)
        if reasoning_part[:open_idx].strip():
            return None, None, "prefix_before_think_open"
        reasoning_part = reasoning_part[open_idx + len(open_tag) :]

    if open_tag in visible_part or close_tag in visible_part:
        return None, None, "think_tag_leaked_into_visible"
    if not visible_part.strip():
        return None, None, "empty_visible_after_think"

    return reasoning_part.strip(), visible_part, None


def _make_rollout_row(
    cand: dict[str, Any],
    run_idx: int,
    k_rollouts: int,
    seed_val: int,
    r_task: float,
    is_infra: bool,
    n_turns: int,
    proto_errs: list[str],
    trunc: bool,
    reject_reason: str | None,
    reasoning_toks: list[int],
    visible_turn_toks: list[int],
    visible_resp_toks: int,
    wall: float,
) -> dict[str, Any]:
    return {
        "prompt_id": cand["prompt_id"],
        "run_idx": int(run_idx),
        "k_rollouts": int(k_rollouts),
        "seed": int(seed_val),
        "scenario": cand["scenario"],
        "task_idx": int(cand["task_idx"]),
        "boundary_mode": str(cand.get("boundary_mode", "normal") or "normal"),
        "bucket": cand.get("bucket"),
        "r_task": float(r_task),
        "is_infra_5xx": bool(is_infra),
        "n_turns": int(n_turns),
        "protocol_error": bool(proto_errs),
        "protocol_error_types": list(proto_errs),
        "budget_truncated": bool(trunc),
        "reject_reason": reject_reason,
        "teacher_reasoning_tokens_total": int(sum(reasoning_toks)),
        "teacher_reasoning_tokens_per_turn": [int(x) for x in reasoning_toks],
        "visible_turn_tokens_per_turn": [int(x) for x in visible_turn_toks],
        "visible_turn_tokens_max": int(max(visible_turn_toks)) if visible_turn_toks else 0,
        "visible_response_tokens": int(visible_resp_toks),
        "wall_sec": round(wall, 2),
    }


async def run_one_rollout(
    cand: dict[str, Any],
    cand_idx: int,
    run_idx: int,
    args: argparse.Namespace,
    teacher_tok: Any,
    student_tok: Any,
    vllm_client: httpx.AsyncClient,
    env_client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    async with sem:
        t0 = time.perf_counter()
        pid = cand["prompt_id"]
        scenario = cand["scenario"]
        task_idx = int(cand["task_idx"])
        bmode = str(cand.get("boundary_mode", "normal") or "normal")
        bspec = cand.get("boundary_spec") or {}
        task_text_cand = str(cand.get("task", "") or "")
        k_val = int(args.k_rollouts)
        seed_val = (int(args.seed_base) + run_idx) * 1_000_003 + cand_idx
        traj_id = f"{pid}_r{run_idx}"

        sid = None
        is_infra = False
        r_task = -1.0
        n_turns = 0
        protocol_errors: list[str] = []
        budget_truncated = False
        reject_reason: str | None = None
        had_halluc = False
        reasoning_toks: list[int] = []
        visible_turn_toks: list[int] = []
        visible_resp_toks = 0
        arm0_row: dict[str, Any] | None = None

        try:
            rr = await env_client.post(
                "/reset",
                json={
                    "scenario": scenario,
                    "task_idx": task_idx,
                    "boundary_mode": bmode,
                    "boundary_spec": bspec,
                    "task": task_text_cand,
                },
                timeout=120.0,
            )
            if rr.status_code != 200:
                return _make_rollout_row(
                    cand, run_idx, k_val, seed_val, 0.0, True, 0, [], False,
                    f"reset_http_{rr.status_code}", [], [], 0, time.perf_counter() - t0,
                ), None
            rdata = rr.json()
            sid = rdata.get("session_id")
            if not sid:
                return _make_rollout_row(
                    cand, run_idx, k_val, seed_val, 0.0, True, 0, [], False,
                    "missing_session_id", [], [], 0, time.perf_counter() - t0,
                ), None

            tools = make_openai_tool_schema(rdata.get("tools") or [])
            effective_task = str(rdata.get("task") or task_text_cand)
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": effective_task},
            ]

            def _render_student(msgs: list[dict[str, Any]], tls: list[dict[str, Any]], add_gen: bool = True) -> str:
                return student_tok.apply_chat_template(
                    canonicalize_qwen3_messages(msgs),
                    tools=tls,
                    tokenize=False,
                    add_generation_prompt=add_gen,
                )

            def _render_teacher(msgs: list[dict[str, Any]], tls: list[dict[str, Any]]) -> str:
                return teacher_tok.apply_chat_template(
                    canonicalize_qwen3_messages(msgs),
                    tools=tls,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            # Compact tool schemas using exact student-tokenizer 7936 threshold (same as screening/eval)
            init_student_prompt = _render_student(messages, tools, add_gen=True)
            init_student_toks = len(student_tok.encode(init_student_prompt, add_special_tokens=False))
            if init_student_toks > 7936:
                tools = compact_tool_schemas(tools, description_limit=48, strip_parameter_descriptions=True)
                init_student_prompt = _render_student(messages, tools, add_gen=True)
                init_student_toks = len(student_tok.encode(init_student_prompt, add_special_tokens=False))
            if init_student_toks > 7936:
                tools = compact_tool_schemas(tools, description_limit=24, strip_parameter_descriptions=True)
                init_student_prompt = _render_student(messages, tools, add_gen=True)
                init_student_toks = len(student_tok.encode(init_student_prompt, add_special_tokens=False))
            if init_student_toks > 7936:
                return _make_rollout_row(
                    cand, run_idx, k_val, seed_val, 0.0, True, 0, [], False,
                    f"prompt_over_cap_{init_student_toks}", [], [], 0, time.perf_counter() - t0,
                ), None

            final_text = ""
            for turn_idx in range(args.max_turns):
                student_prompt = init_student_prompt if turn_idx == 0 else _render_student(messages, tools, add_gen=True)
                n_student_prompt = init_student_toks if turn_idx == 0 else len(student_tok.encode(student_prompt, add_special_tokens=False))
                used_visible = max(0, n_student_prompt - init_student_toks)
                visible_resp_toks = used_visible
                if used_visible >= args.visible_max_response_tokens:
                    budget_truncated = True
                    reject_reason = "observation_over_budget"
                    final_text = ""
                    break

                teacher_prompt = _render_teacher(messages, tools)
                prompt_opened_think = teacher_prompt.endswith("<think>\n") or teacher_prompt.endswith("<think>")
                n_teacher_prompt = len(teacher_tok.encode(teacher_prompt, add_special_tokens=False))
                max_avail_teacher = args.max_context - n_teacher_prompt
                if max_avail_teacher < 64:
                    budget_truncated = True
                    reject_reason = "teacher_context_exhausted"
                    final_text = ""
                    break
                call_max = min(args.teacher_max_tokens, max_avail_teacher)

                vr = await vllm_client.post(
                    "/v1/completions",
                    json={
                        "model": args.model,
                        "prompt": teacher_prompt,
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "top_k": args.top_k,
                        "max_tokens": call_max,
                        "seed": seed_val,
                        "stop": ["<|im_end|>", "<|endoftext|>"],
                    },
                    timeout=300.0,
                )
                if vr.status_code != 200:
                    is_infra = True
                    reject_reason = f"vllm_http_{vr.status_code}"
                    break
                vdata = vr.json()
                ch = vdata["choices"][0]
                raw_text = ch.get("text") or ""
                finish_reason = ch.get("finish_reason")
                n_turns += 1

                reasoning_text, visible_text, think_err = strip_thinking_strict(
                    raw_text, finish_reason, prompt_opened_think=prompt_opened_think,
                )
                if think_err is not None:
                    # Count reasoning tokens best-effort for cost telemetry
                    r_len = len(teacher_tok.encode(raw_text, add_special_tokens=False))
                    reasoning_toks.append(r_len)
                    if think_err == "teacher_turn_length_truncated":
                        budget_truncated = True
                    reject_reason = think_err
                    final_text = ""
                    break

                assert reasoning_text is not None and visible_text is not None
                reasoning_toks.append(len(teacher_tok.encode(reasoning_text, add_special_tokens=False)))

                # Parse ONLY visible_text (thinking NEVER reaches parse_hermes_tool_calls)
                calls, parse_errs = parse_hermes_tool_calls(visible_text)
                open_t = visible_text.count("<tool_call>")
                close_t = visible_text.count("</tool_call>")
                matched = len(TOOL_CALL_RE.findall(visible_text))
                tag_errs = ["unmatched_tool_call_tags"] if (open_t != matched or close_t != matched) else []
                turn_perrs = list(parse_errs) + tag_errs
                if len(calls) > 1:
                    turn_perrs.append("too_many_tool_calls")

                if turn_perrs:
                    protocol_errors.extend(turn_perrs)
                    reject_reason = ",".join(turn_perrs)
                    final_text = ""
                    break

                # Build canonical visible student assistant message
                if not calls:
                    cleaned = clean_assistant_content(visible_text)
                    asst_msg: dict[str, Any] = {"role": "assistant", "content": cleaned}
                else:
                    call_name, call_args = calls[0]
                    asst_msg = {
                        "role": "assistant",
                        "content": clean_assistant_content(visible_text),
                        "tool_calls": [{
                            "id": f"call_{turn_idx}",
                            "type": "function",
                            "function": {
                                "name": call_name,
                                "arguments": json.dumps(call_args, ensure_ascii=False, sort_keys=True),
                            },
                        }],
                    }

                # Strictly verify visible assistant turn <= visible_max_tokens (512) under student tokenizer
                raw_vis_toks = len(student_tok.encode(visible_text, add_special_tokens=False))
                after_asst_rendered = _render_student(messages + [asst_msg], tools, add_gen=False)
                n_after_asst = len(student_tok.encode(after_asst_rendered, add_special_tokens=False))
                # n_after_asst - n_student_prompt includes trailing "<|im_end|>\n" (2 tokens)
                rendered_asst_body_toks = max(0, (n_after_asst - n_student_prompt) - 2)
                turn_vis_toks = max(raw_vis_toks, rendered_asst_body_toks)
                visible_turn_toks.append(turn_vis_toks)

                if turn_vis_toks > args.visible_max_tokens:
                    budget_truncated = True
                    reject_reason = f"visible_turn_over_{args.visible_max_tokens}({turn_vis_toks})"
                    final_text = ""
                    break

                after_asst_resp_toks = max(0, n_after_asst - init_student_toks)
                visible_resp_toks = after_asst_resp_toks
                if after_asst_resp_toks > args.visible_max_response_tokens or n_after_asst > args.max_context:
                    budget_truncated = True
                    reject_reason = "visible_response_over_budget"
                    final_text = ""
                    break

                # Append ONLY clean visible assistant message (NEVER thinking)
                messages.append(asst_msg)

                if not calls:
                    final_text = asst_msg["content"]
                    break

                call_name, call_args = calls[0]
                tr = await env_client.post(
                    "/call_tool",
                    json={"session_id": sid, "tool_name": call_name, "arguments": call_args, "turn_idx": turn_idx},
                    timeout=90.0,
                )
                tdata = tr.json() if tr.content else {}
                if tr.status_code in (502, 503, 504) or tdata.get("is_infra_5xx"):
                    is_infra = True
                    reject_reason = f"tool_http_{tr.status_code}"
                    break
                if tdata.get("had_hallucinated_tool"):
                    had_halluc = True
                obs_text = truncate_obs_text(str(tdata.get("obs_text") or ""), 1200)
                messages.append({"role": "tool", "tool_call_id": f"call_{turn_idx}", "content": obs_text})

                cand_student_prompt = _render_student(messages, tools, add_gen=True)
                n_cand_student = len(student_tok.encode(cand_student_prompt, add_special_tokens=False))
                cand_used = max(0, n_cand_student - init_student_toks)
                visible_resp_toks = cand_used
                if cand_used >= args.visible_max_response_tokens or n_cand_student >= args.max_context:
                    messages.pop()
                    budget_truncated = True
                    reject_reason = "observation_over_budget"
                    final_text = ""
                    break

            if not is_infra:
                vcr = await env_client.post(
                    "/verify_and_close",
                    json={"session_id": sid, "verifier_mode": "code", "final_answer": final_text},
                    timeout=120.0,
                )
                sid = None
                vcdata = vcr.json() if vcr.content else {}
                if vcr.status_code != 200 or vcdata.get("is_infra_5xx"):
                    is_infra = True
                    reject_reason = f"verify_http_{vcr.status_code}"
                else:
                    verifier_invoked = bool(vcdata.get("verifier_invoked", True))
                    had_halluc = had_halluc or bool(vcdata.get("had_hallucinated_tool", False))
                    verify_passed = float(vcdata.get("r_task", -1.0)) > 0.0
                    if protocol_errors or budget_truncated or had_halluc or reject_reason is not None:
                        r_task = -1.0
                    else:
                        r_task = 1.0 if verify_passed else -1.0
                    if r_task > 0.0 and verifier_invoked and verify_passed and not had_halluc:
                        norm_msgs = canonicalize_qwen3_messages(messages)
                        # Final defense-in-depth: guarantee zero thinking leakage in exported messages
                        for m in norm_msgs:
                            c_str = str(m.get("content") or "")
                            if "<think>" in c_str or "</think>" in c_str:
                                raise RuntimeError("Thinking tag leaked into canonical arm0_messages!")
                        norm_tools = normalize_tool_schemas(tools)
                        t_cnt, t_sha = tool_schema_fingerprint(norm_tools)
                        arm0_row = {
                            "prompt_id": pid,
                            "traj_id": traj_id,
                            "scenario": scenario,
                            "task_idx": task_idx,
                            "schema_sig": str(cand.get("schema_sig", "")),
                            "task": task_text_cand,
                            "boundary_mode": "normal",
                            "arm0_messages": norm_msgs,
                            "tools": norm_tools,
                            "tools_schema_count": t_cnt,
                            "tools_schema_sha256": t_sha,
                            "r_task": 1.0,
                            "verified": True,
                            "verifier_invoked": True,
                            "verify_passed": True,
                            "terminal_state_ok": True,
                            "had_hallucinated_tool": False,
                            "infra_5xx": False,
                            "is_infra_5xx": False,
                            "source_model": args.model,
                            "source_model_revision": args.model_revision or None,
                            "seed": seed_val,
                            "teacher_max_tokens": int(args.teacher_max_tokens),
                            "teacher_reasoning_tokens_total": int(sum(reasoning_toks)),
                            "visible_turn_tokens_max": int(max(visible_turn_toks)) if visible_turn_toks else 0,
                            "thinking_strip_rule": THINKING_STRIP_RULE,
                        }
        except Exception as exc:  # noqa: BLE001
            return _make_rollout_row(
                cand, run_idx, k_val, seed_val, 0.0, True, n_turns,
                protocol_errors, budget_truncated, f"{type(exc).__name__}:{str(exc)[:120]}",
                reasoning_toks, visible_turn_toks, visible_resp_toks, time.perf_counter() - t0,
            ), None
        finally:
            if sid is not None:
                try:
                    await env_client.post("/close", json={"session_id": sid, "keep_session": False}, timeout=30.0)
                except Exception:  # noqa: BLE001
                    pass

        return _make_rollout_row(
            cand, run_idx, k_val, seed_val, 0.0 if is_infra else r_task, is_infra, n_turns,
            protocol_errors, budget_truncated, reject_reason,
            reasoning_toks, visible_turn_toks, visible_resp_toks, time.perf_counter() - t0,
        ), arm0_row


def _pct(vals: list[int], q: float) -> int:
    if not vals:
        return 0
    sv = sorted(vals)
    return sv[int(q * (len(sv) - 1))]


def _dist(vals: list[int]) -> dict[str, Any]:
    if not vals:
        return {"count": 0}
    return {
        "count": len(vals),
        "mean": round(sum(vals) / len(vals), 2),
        "p50": _pct(vals, 0.50),
        "p90": _pct(vals, 0.90),
        "p95": _pct(vals, 0.95),
        "max": max(vals),
    }


def _load_and_clean_existing_rollouts(rollouts_path: Path) -> tuple[list[dict[str, Any]], int]:
    """Load resumable rows, retiring infra rows and superseded duplicates.

    Retried infra rows remain in a sidecar archive instead of the live JSONL so
    ``merge_pool_outcomes.py`` still sees exactly one row per (prompt_id, run_idx).
    """
    if not rollouts_path.exists():
        return [], 0
    raw_lines = [ln for ln in rollouts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    order: list[tuple[str, int]] = []
    for ln in raw_lines:
        r = json.loads(ln)
        if r.get("is_infra_5xx", False):
            continue
        key = (str(r["prompt_id"]), int(r["run_idx"]))
        if key not in by_key:
            order.append(key)
        by_key[key] = r
    clean_rows = [by_key[k] for k in order]
    total_removed = len(raw_lines) - len(clean_rows)
    if total_removed > 0:
        archive_path = rollouts_path.with_name(rollouts_path.stem + "_superseded.jsonl")
        with archive_path.open("a", encoding="utf-8") as af:
            for ln in raw_lines:
                af.write(ln + "\n")
        with rollouts_path.open("w", encoding="utf-8", newline="\n") as f:
            for r in clean_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return clean_rows, total_removed


async def main_async(args: argparse.Namespace) -> None:
    cand_path = Path(args.candidates).resolve()
    cands = [json.loads(ln) for ln in cand_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit_candidates > 0:
        cands = cands[: args.limit_candidates]

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = out_dir / "rollouts.jsonl"
    arm0_path = out_dir / "arm0_candidates.jsonl"

    teacher_tok = AutoTokenizer.from_pretrained(args.teacher_model_path, local_files_only=True)
    student_tok = AutoTokenizer.from_pretrained(args.student_tokenizer_path, local_files_only=True)

    prov = collect_git_provenance(REPO_ROOT)
    manifest: dict[str, Any] = {
        "schema_version": "teacher_thinking_rollouts_manifest_v1",
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": prov.get("git_head"),
        "git_dirty": prov.get("git_dirty"),
        "candidates_path": str(cand_path),
        "candidates_sha256": _sha256_file(cand_path),
        "n_candidates": len(cands),
        "k_rollouts": int(args.k_rollouts),
        "seed_base": int(args.seed_base),
        "model": args.model,
        "model_revision": args.model_revision or None,
        "teacher_model_path": args.teacher_model_path,
        "student_tokenizer_path": args.student_tokenizer_path,
        "teacher_chat_template_sha256": _sha256_str(str(teacher_tok.chat_template or "")),
        "student_chat_template_sha256": _sha256_str(str(student_tok.chat_template or "")),
        "vllm_url": args.vllm_url,
        "env_url": args.env_url,
        "concurrency": int(args.concurrency),
        "in_flight_candidates": int(args.in_flight_candidates),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "top_k": int(args.top_k),
        "max_turns": int(args.max_turns),
        "teacher_max_tokens": int(args.teacher_max_tokens),
        "visible_max_tokens": int(args.visible_max_tokens),
        "visible_max_response_tokens": int(args.visible_max_response_tokens),
        "max_context": int(args.max_context),
        "max_parallel_calls": 1,
        "thinking_strip_rule": THINKING_STRIP_RULE,
        "response_budget_scope": "shared_assistant_plus_observation_visible_only",
        "protocol_error_policy": "option_a_normal_fail_not_infra",
    }
    (out_dir / "teacher_thinking_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    done_keys: set[tuple[str, int]] = set()
    all_rows: list[dict[str, Any]] = []
    arm0_count = 0
    retired_superseded_rows = 0
    if rollouts_path.exists():
        existing_rows, retired_superseded_rows = _load_and_clean_existing_rollouts(rollouts_path)
        for r in existing_rows:
            done_keys.add((r["prompt_id"], int(r["run_idx"])))
            all_rows.append(r)
    if arm0_path.exists():
        arm0_count = sum(1 for ln in arm0_path.read_text(encoding="utf-8").splitlines() if ln.strip())

    sem = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=args.concurrency * 2 + 16, max_keepalive_connections=args.concurrency + 16)

    t0 = time.perf_counter()
    start_comp = len(done_keys)
    completed_rollouts = start_comp
    total_rollouts = len(cands) * int(args.k_rollouts)

    async with httpx.AsyncClient(base_url=args.vllm_url, limits=limits) as vllm_client, \
               httpx.AsyncClient(base_url=args.env_url, limits=limits) as env_client:
        hr = await env_client.get("/health", timeout=10.0)
        if hr.status_code != 200:
            raise RuntimeError(f"awm_env_server /health failed: {hr.status_code}")
        mr = await vllm_client.get("/v1/models", timeout=10.0)
        if mr.status_code != 200:
            raise RuntimeError(f"vLLM /v1/models failed: {mr.status_code}")

        with rollouts_path.open("a", encoding="utf-8") as f_roll, arm0_path.open("a", encoding="utf-8") as f_arm0:
            async def _run_cand(c: dict[str, Any], cidx: int) -> None:
                nonlocal completed_rollouts, arm0_count
                coros = [
                    run_one_rollout(c, cidx, ridx, args, teacher_tok, student_tok, vllm_client, env_client, sem)
                    for ridx in range(int(args.k_rollouts))
                    if (c["prompt_id"], ridx) not in done_keys
                ]
                if not coros:
                    return
                for row, a0 in await asyncio.gather(*coros):
                    f_roll.write(json.dumps(row, ensure_ascii=False) + "\n")
                    all_rows.append(row)
                    completed_rollouts += 1
                    if a0 is not None:
                        f_arm0.write(json.dumps(a0, ensure_ascii=False) + "\n")
                        arm0_count += 1
                f_roll.flush()
                f_arm0.flush()

            in_flight: set[asyncio.Task[None]] = set()
            cand_done = 0
            for cidx, c in enumerate(cands):
                in_flight.add(asyncio.create_task(_run_cand(c, cidx)))
                if len(in_flight) >= args.in_flight_candidates:
                    done_set, in_flight = await asyncio.wait(in_flight, return_when=asyncio.FIRST_COMPLETED)
                    for dt in done_set:
                        dt.result()
                        cand_done += 1
                        if cand_done % 10 == 0:
                            elapsed = time.perf_counter() - t0
                            rate = max(completed_rollouts - start_comp, 1) / max(elapsed, 0.1)
                            print(f"[{completed_rollouts}/{total_rollouts}] elapsed={elapsed:.0f}s rate={rate:.2f} traj/s arm0_ok={arm0_count}", flush=True)
            if in_flight:
                await asyncio.gather(*in_flight)

    elapsed_total = time.perf_counter() - t0
    by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        by_pid[r["prompt_id"]].append(r)

    all_r_turn = [t for r in all_rows for t in (r.get("teacher_reasoning_tokens_per_turn") or [])]
    all_v_turn = [t for r in all_rows for t in (r.get("visible_turn_tokens_per_turn") or [])]
    pass_rows = [r for r in all_rows if r.get("r_task", -1.0) > 0]
    reject_hist = Counter(r.get("reject_reason") for r in all_rows if r.get("reject_reason"))

    manifest["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["elapsed_sec"] = round(elapsed_total, 2)
    manifest["total_rollouts"] = len(all_rows)
    manifest["rollouts_passed"] = len(pass_rows)
    manifest["rollout_pass_rate"] = round(len(pass_rows) / max(len(all_rows), 1), 4)
    manifest["tasks_solved"] = sum(1 for rs in by_pid.values() if any(r.get("r_task", -1.0) > 0 for r in rs))
    manifest["task_solve_rate"] = round(manifest["tasks_solved"] / max(len(by_pid), 1), 4)
    manifest["arm0_verified_rows"] = arm0_count
    manifest["retired_superseded_rows"] = int(retired_superseded_rows)
    manifest["n_infra_errors"] = sum(1 for r in all_rows if r.get("is_infra_5xx"))
    manifest["n_protocol_errors"] = sum(1 for r in all_rows if r.get("protocol_error"))
    manifest["n_budget_truncated"] = sum(1 for r in all_rows if r.get("budget_truncated"))
    manifest["reject_reason_counts"] = dict(reject_hist)
    manifest["teacher_reasoning_tokens_total_sum"] = int(sum(r.get("teacher_reasoning_tokens_total", 0) for r in all_rows))
    manifest["teacher_reasoning_tokens_per_turn_dist"] = _dist(all_r_turn)
    manifest["visible_turn_tokens_per_turn_dist"] = _dist(all_v_turn)
    manifest["visible_response_tokens_dist"] = _dist([int(r.get("visible_response_tokens", 0)) for r in all_rows])
    manifest["rollouts_sha256"] = _sha256_file(rollouts_path)
    manifest["arm0_candidates_sha256"] = _sha256_file(arm0_path)
    (out_dir / "teacher_thinking_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"DONE total={len(all_rows)} passed={len(pass_rows)} tasks_solved={manifest['tasks_solved']}/{len(by_pid)} arm0_ok={arm0_count} elapsed={elapsed_total:.1f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--teacher-model-path", default="/content/hf_models/Qwen3-30B-A3B-Thinking-2507")
    ap.add_argument("--student-tokenizer-path", default="/content/hf_models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B-Thinking-2507")
    ap.add_argument("--model-revision", default="144afc2f379b542fdd4e85a1fcd5e1f79112d95d")
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    ap.add_argument("--env-url", default="http://127.0.0.1:18900")
    ap.add_argument("--k-rollouts", type=int, default=2)
    ap.add_argument("--seed-base", type=int, default=2026)
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--in-flight-candidates", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--teacher-max-tokens", type=int, default=2048)
    ap.add_argument("--visible-max-tokens", type=int, default=512)
    ap.add_argument("--visible-max-response-tokens", type=int, default=16384)
    ap.add_argument("--max-context", type=int, default=24576)
    ap.add_argument("--limit-candidates", type=int, default=0)
    args = ap.parse_args()
    asyncio.run(main_async(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
