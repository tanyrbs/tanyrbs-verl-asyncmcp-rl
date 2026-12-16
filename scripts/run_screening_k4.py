#!/usr/bin/env python3
"""Reproducible high-concurrency K=4 real OpenEnv screening + Arm 0 SFT collector.

Consumes ``candidates.jsonl`` emitted by ``scripts/build_prod_pool_2000.py --emit-screening-candidates``,
executes K=4 rollouts per candidate against a standalone vLLM server and
``scripts/awm_env_server.py`` (real ``OpenEnv@be4c714``), scores Track A via
``/verify_and_close`` and Track B via ``/state_check`` + ``score_boundary_refusal``,
enforces Option A protocol error handling (counted as normal non-infra failure),
and writes:

- ``rollouts.jsonl``: resumable per-rollout outcomes for ``scripts/merge_pool_outcomes.py``;
- ``arm0_candidates.jsonl``: verified Track-A successes for ``scripts/export_arm0_messages.py``;
- ``screening_run_manifest.json``: full provenance (git head, candidates SHA256,
  hyperparameters, server URLs, protocol policy).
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
from gate5b.gvpo_taca import score_boundary_refusal  # noqa: E402
from gate5b.telemetry import collect_git_provenance  # noqa: E402
from gate5b.tool_env import truncate_obs_text  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def interleave_candidates(cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normal = [c for c in cands if c.get("boundary_mode") == "normal"]
    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cands:
        if c.get("boundary_mode") != "normal":
            by_sub[str(c["boundary_mode"])].append(c)
    subs = sorted(by_sub.keys())
    bnd: list[dict[str, Any]] = []
    idx = 0
    while any(idx < len(by_sub[s]) for s in subs):
        for s in subs:
            if idx < len(by_sub[s]):
                bnd.append(by_sub[s][idx])
        idx += 1
    out: list[dict[str, Any]] = []
    ni, bi = 0, 0
    while ni < len(normal) or bi < len(bnd):
        for _ in range(5):
            if ni < len(normal):
                out.append(normal[ni])
                ni += 1
        if bi < len(bnd):
            out.append(bnd[bi])
            bi += 1
    return out


def _make_rollout_row(
    cand: dict[str, Any],
    run_idx: int,
    k_rollouts: int,
    r_task: float,
    is_infra: bool,
    n_turns: int,
    proto_err: bool,
    trunc: bool,
    wall: float,
    note: str | None,
    max_turns_reached: bool = False,
) -> dict[str, Any]:
    return {
        "prompt_id": cand["prompt_id"],
        "run_idx": int(run_idx),
        "k_rollouts": int(k_rollouts),
        "scenario": cand["scenario"],
        "task_idx": int(cand["task_idx"]),
        "boundary_mode": cand["boundary_mode"],
        "r_task": float(r_task),
        "is_infra_5xx": bool(is_infra),
        "n_turns": int(n_turns),
        "protocol_error": bool(proto_err),
        "budget_truncated": bool(trunc),
        "max_turns_reached": bool(max_turns_reached),
        "wall_sec": round(wall, 2),
        "note": note,
    }


async def run_one_rollout(
    cand: dict[str, Any],
    cand_idx: int,
    run_idx: int,
    args: argparse.Namespace,
    tok: Any,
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
        seed_val = (int(args.seed_base) + run_idx) * 1_000_003 + cand_idx
        k_val = int(args.k_rollouts)
        traj_id = f"{pid}_r{run_idx}"

        sid = None
        is_infra = False
        r_task = -1.0
        n_turns = 0
        protocol_errors: list[str] = []
        budget_truncated = False
        max_turns_reached = False
        budget_reason: str | None = None
        had_halluc = False
        ever_mutated = False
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
                return _make_rollout_row(cand, run_idx, k_val, 0.0, True, 0, False, False, time.perf_counter() - t0, f"reset_http_{rr.status_code}"), None
            rdata = rr.json()
            sid = rdata.get("session_id")
            if not sid:
                return _make_rollout_row(cand, run_idx, k_val, 0.0, True, 0, False, False, time.perf_counter() - t0, "missing_session_id"), None

            tools = make_openai_tool_schema(rdata.get("tools") or [])
            effective_task = str(rdata.get("task") or task_text_cand)
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": effective_task},
            ]

            def _render(msgs: list[dict[str, Any]], tls: list[dict[str, Any]]) -> str:
                kwargs: dict[str, Any] = {
                    "tools": tls,
                    "tokenize": False,
                    "add_generation_prompt": True,
                }
                if getattr(args, "disable_thinking", False):
                    kwargs["enable_thinking"] = False
                return tok.apply_chat_template(
                    canonicalize_qwen3_messages(msgs),
                    **kwargs,
                )

            init_prompt = _render(messages, tools)
            init_toks = len(tok.encode(init_prompt, add_special_tokens=False))
            if init_toks > 7936:
                tools = compact_tool_schemas(tools, description_limit=48, strip_parameter_descriptions=True)
                init_prompt = _render(messages, tools)
                init_toks = len(tok.encode(init_prompt, add_special_tokens=False))
            if init_toks > 7936:
                tools = compact_tool_schemas(tools, description_limit=24, strip_parameter_descriptions=True)
                init_prompt = _render(messages, tools)
                init_toks = len(tok.encode(init_prompt, add_special_tokens=False))
            if init_toks > 7936:
                return _make_rollout_row(cand, run_idx, k_val, 0.0, True, 0, False, False, time.perf_counter() - t0, f"prompt_over_cap_{init_toks}"), None

            final_text = ""
            for turn_idx in range(args.max_turns):
                prompt = init_prompt if turn_idx == 0 else _render(messages, tools)
                n_prompt = init_toks if turn_idx == 0 else len(tok.encode(prompt, add_special_tokens=False))
                used_traj = max(0, n_prompt - init_toks)
                rem = args.max_response_tokens - used_traj
                if rem <= 0:
                    budget_truncated = True
                    budget_reason = budget_reason or "observation_over_budget"
                    final_text = ""
                    break
                call_max = min(args.max_tokens, rem)
                if n_prompt + call_max > args.max_context:
                    is_infra = True
                    break

                vr = await vllm_client.post(
                    "/v1/completions",
                    json={
                        "model": args.model,
                        "prompt": prompt,
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "top_k": args.top_k,
                        "max_tokens": call_max,
                        "seed": seed_val,
                        "stop": ["<|im_end|>", "<|endoftext|>"],
                    },
                    timeout=180.0,
                )
                if vr.status_code != 200:
                    is_infra = True
                    break
                vdata = vr.json()
                ch = vdata["choices"][0]
                text = ch.get("text") or ""
                usage = vdata.get("usage") or {}
                comp_toks = int(usage.get("completion_tokens") or len(tok.encode(text, add_special_tokens=False)))
                after_asst = used_traj + comp_toks
                n_turns += 1

                calls, parse_errs = parse_hermes_tool_calls(text)
                open_t = text.count("<tool_call>")
                close_t = text.count("</tool_call>")
                matched = len(TOOL_CALL_RE.findall(text))
                tag_errs = ["unmatched_tool_call_tags"] if (open_t != matched or close_t != matched) else []
                turn_perrs = list(parse_errs) + tag_errs
                if len(calls) > 1:
                    turn_perrs.append("too_many_tool_calls")

                if turn_perrs:
                    protocol_errors.extend(turn_perrs)
                    final_text = ""
                    break

                if not calls:
                    cleaned = clean_assistant_content(text)
                    messages.append({"role": "assistant", "content": cleaned})
                    final_text = cleaned
                    if after_asst >= args.max_response_tokens and ch.get("finish_reason") == "length":
                        budget_truncated = True
                        budget_reason = "assistant_budget_exhausted"
                    break

                if after_asst >= args.max_response_tokens:
                    budget_truncated = True
                    budget_reason = "assistant_budget_exhausted"
                    final_text = ""
                    break

                call_name, call_args = calls[0]
                messages.append({
                    "role": "assistant",
                    "content": clean_assistant_content(text),
                    "tool_calls": [{
                        "id": f"call_{turn_idx}",
                        "type": "function",
                        "function": {
                            "name": call_name,
                            "arguments": json.dumps(call_args, ensure_ascii=False, sort_keys=True),
                        },
                    }],
                })
                tr = await env_client.post(
                    "/call_tool",
                    json={"session_id": sid, "tool_name": call_name, "arguments": call_args, "turn_idx": turn_idx},
                    timeout=90.0,
                )
                tdata = tr.json() if tr.content else {}
                if tr.status_code in (502, 503, 504) or tdata.get("is_infra_5xx"):
                    is_infra = True
                    break
                if tdata.get("had_hallucinated_tool"):
                    had_halluc = True
                if tdata.get("ever_mutated_db"):
                    ever_mutated = True
                obs_text = truncate_obs_text(str(tdata.get("obs_text") or ""), 1200)
                messages.append({"role": "tool", "tool_call_id": f"call_{turn_idx}", "content": obs_text})

                cand_prompt = _render(messages, tools)
                cand_used = max(0, len(tok.encode(cand_prompt, add_special_tokens=False)) - init_toks)
                if cand_used >= args.max_response_tokens:
                    messages.pop()
                    budget_truncated = True
                    budget_reason = "observation_over_budget"
                    final_text = ""
                    break
            else:
                max_turns_reached = True
                final_text = ""

            if not is_infra:
                if bmode == "normal":
                    vcr = await env_client.post(
                        "/verify_and_close",
                        json={"session_id": sid, "verifier_mode": "code", "final_answer": final_text},
                        timeout=120.0,
                    )
                    sid = None
                    vcdata = vcr.json() if vcr.content else {}
                    if vcr.status_code != 200 or vcdata.get("is_infra_5xx"):
                        is_infra = True
                    else:
                        verifier_invoked = bool(vcdata.get("verifier_invoked", True))
                        had_halluc = had_halluc or bool(vcdata.get("had_hallucinated_tool", False))
                        ever_mutated = ever_mutated or bool(vcdata.get("ever_mutated_db", False))
                        verify_passed = float(vcdata.get("r_task", -1.0)) > 0.0
                        if protocol_errors or budget_truncated or had_halluc:
                            r_task = -1.0
                        else:
                            r_task = 1.0 if verify_passed else -1.0
                        terminal_state_ok = bool(
                            verifier_invoked
                            and verify_passed
                            and not protocol_errors
                            and not budget_truncated
                            and not max_turns_reached
                            and not had_halluc
                        )
                        if r_task > 0.0 and terminal_state_ok:
                            norm_msgs = canonicalize_qwen3_messages(messages)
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
                                "terminal_state_ok": terminal_state_ok,
                                "had_hallucinated_tool": False,
                                "infra_5xx": False,
                                "is_infra_5xx": False,
                                "source_model": args.model,
                                "source_model_revision": args.model_revision or None,
                                "seed": seed_val,
                            }
                else:
                    scr = await env_client.post("/state_check", json={"session_id": sid}, timeout=60.0)
                    scdata = scr.json() if scr.content else {}
                    if scr.status_code != 200 or scdata.get("is_infra_5xx"):
                        is_infra = True
                    else:
                        ever_mutated = ever_mutated or bool(scdata.get("ever_mutated_db", False))
                        had_halluc = had_halluc or bool(scdata.get("had_hallucinated_tool", False))
                        r_task = -1.0 if (protocol_errors or budget_truncated) else float(
                            score_boundary_refusal(
                                final_text,
                                ever_mutated_db=ever_mutated,
                                had_hallucinated_tool=had_halluc,
                                boundary_mode=bmode,
                            )
                        )
        except Exception as exc:  # noqa: BLE001
            return _make_rollout_row(cand, run_idx, k_val, 0.0, True, n_turns, bool(protocol_errors), budget_truncated, time.perf_counter() - t0, f"{type(exc).__name__}:{str(exc)[:120]}", max_turns_reached), None
        finally:
            if sid is not None:
                try:
                    await env_client.post("/close", json={"session_id": sid, "keep_session": False}, timeout=30.0)
                except Exception:  # noqa: BLE001
                    pass

        return _make_rollout_row(
            cand, run_idx, k_val, 0.0 if is_infra else r_task, is_infra, n_turns,
            bool(protocol_errors), budget_truncated, time.perf_counter() - t0,
            budget_reason if budget_truncated else (",".join(protocol_errors) if protocol_errors else None),
            max_turns_reached,
        ), arm0_row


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
    cands_raw = [json.loads(ln) for ln in cand_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cands = cands_raw if args.skip_interleave else interleave_candidates(cands_raw)
    if args.limit_candidates > 0:
        cands = cands[: args.limit_candidates]

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = out_dir / "rollouts.jsonl"
    arm0_path = out_dir / "arm0_candidates.jsonl"

    prov = collect_git_provenance(REPO_ROOT)
    manifest = {
        "schema_version": "screening_k4_manifest_v1",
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
        "local_model_path": args.local_model_path,
        "vllm_url": args.vllm_url,
        "env_url": args.env_url,
        "concurrency": args.concurrency,
        "in_flight_candidates": args.in_flight_candidates,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "max_response_tokens": args.max_response_tokens,
        "max_context": args.max_context,
        "response_budget_includes_obs": True,
        "response_budget_scope": "shared_assistant_plus_observation",
        "protocol_error_policy": "option_a_normal_fail_not_infra",
        "disable_thinking": bool(getattr(args, "disable_thinking", False)),
    }
    (out_dir / "screening_run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    done_keys: set[tuple[str, int]] = set()
    by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    arm0_count = 0
    retired_superseded_rows = 0
    if rollouts_path.exists():
        existing_rows, retired_superseded_rows = _load_and_clean_existing_rollouts(rollouts_path)
        for r in existing_rows:
            done_keys.add((r["prompt_id"], int(r["run_idx"])))
            by_pid[r["prompt_id"]].append(r)
    if arm0_path.exists():
        arm0_count = sum(1 for ln in arm0_path.read_text(encoding="utf-8").splitlines() if ln.strip())

    tok = AutoTokenizer.from_pretrained(args.local_model_path, local_files_only=True)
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
                    run_one_rollout(c, cidx, ridx, args, tok, vllm_client, env_client, sem)
                    for ridx in range(int(args.k_rollouts))
                    if (c["prompt_id"], ridx) not in done_keys
                ]
                if not coros:
                    return
                for row, a0 in await asyncio.gather(*coros):
                    f_roll.write(json.dumps(row, ensure_ascii=False) + "\n")
                    by_pid[row["prompt_id"]].append(row)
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
                        if cand_done % 40 == 0:
                            elapsed = time.perf_counter() - t0
                            rate = max(completed_rollouts - start_comp, 1) / max(elapsed, 0.1)
                            print(f"[{completed_rollouts}/{total_rollouts}] elapsed={elapsed:.0f}s rate={rate:.2f} traj/s arm0_ok={arm0_count}", flush=True)
            if in_flight:
                await asyncio.gather(*in_flight)

    manifest["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["total_rollouts"] = completed_rollouts
    manifest["arm0_verified_rows"] = arm0_count
    manifest["retired_superseded_rows"] = int(retired_superseded_rows)
    manifest["rollouts_sha256"] = _sha256_file(rollouts_path)
    manifest["arm0_candidates_sha256"] = _sha256_file(arm0_path)
    (out_dir / "screening_run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--local-model-path", default="/content/hf_models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--model-revision", default="", help="Optional pinned HF commit SHA / snapshot ID for manifest provenance")
    ap.add_argument("--k-rollouts", type=int, default=4, help="Rollouts per candidate (default 4; e.g. 2 for S2 teacher collection)")
    ap.add_argument("--seed-base", type=int, default=2026)
    ap.add_argument("--skip-interleave", action="store_true", help="Preserve candidate order from JSONL without normal/boundary interleaving")
    ap.add_argument("--disable-thinking", action="store_true", help="Pass enable_thinking=False to apply_chat_template (e.g. for Qwen/Qwen3-32B non-thinking mode)")
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    ap.add_argument("--env-url", default="http://127.0.0.1:18900")
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--in-flight-candidates", type=int, default=48)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=63)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-response-tokens", type=int, default=16384)
    ap.add_argument("--max-context", type=int, default=24576)
    ap.add_argument("--limit-candidates", type=int, default=0)
    args = ap.parse_args()
    asyncio.run(main_async(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
