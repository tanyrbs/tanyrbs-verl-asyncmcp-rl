import os
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

import sys, re, json, time, math, argparse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from verl.workers.rollout.vllm.utils.logprob_utils import (
    extract_response_topk_logprobs_with_coverage,
)

ENV_URL = "http://127.0.0.1:18900"
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
SYSTEM_PROMPT = (
    "You are an accurate SQL/MCP database agent. Inspect schemas/records before modifying state. "
    "Avoid redundant identical tool calls. If required tools, parameters, or target records are missing, "
    "do NOT fabricate tools/placeholders or mutate the database — explain clearly or ask for clarification."
)

def post_json(path: str, payload: dict, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(
        f"{ENV_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def parse_tool_calls(text: str):
    matches = TOOL_CALL_RE.findall(text)
    calls, errors = [], []
    for raw in matches:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        errors.append(f"Non-JSON arguments string: {args[:80]}")
                        continue
                if not isinstance(args, dict):
                    errors.append(f"Arguments not dict: {type(args).__name__}")
                    continue
                calls.append((str(obj["name"]), args))
            else:
                errors.append(f"Missing 'name' key in tool_call: {raw[:80]}")
        except Exception as e:
            errors.append(f"JSON decode error: {str(e)[:80]}")
    return calls, errors

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--tasks_json", required=True)
    ap.add_argument("--out_pt", required=True)
    ap.add_argument("--policy_version", type=int, required=True)
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--max_turns", type=int, default=6)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--max_turn_tokens", type=int, default=448)
    ap.add_argument("--gpu_util", type=float, default=0.72)
    ap.add_argument("--seed_base", type=int, default=1000)
    ap.add_argument("--skip_logprobs", action="store_true", help="Only for lightweight K=4 pool screening")
    args = ap.parse_args()

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "L4"
    is_t4 = "T4" in gpu_name.upper()
    vllm_dtype = "float16" if is_t4 else "bfloat16"

    t_start = time.perf_counter()
    tasks = json.load(open(args.tasks_json))
    tok = AutoTokenizer.from_pretrained(args.model_path)
    vocab_size = len(tok)

    def _init_one(item):
        t_idx, t_spec, g = item
        seed = args.seed_base + t_idx * 100 + g
        try:
            res = post_json("/reset", {
                "scenario": t_spec["scenario"],
                "task_idx": int(t_spec["task_idx"]),
                "boundary_mode": t_spec["boundary_mode"],
                "seed": seed,
            }, timeout=45.0)
            prompt_str = tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": res["task"]}],
                tools=res["tools"],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
            if len(prompt_ids) > args.max_model_len - 1024:
                try:
                    post_json("/verify_and_close", {"session_id": res["session_id"], "final_answer": ""}, timeout=15.0)
                except Exception:
                    pass
                return {
                    "prompt_id": t_spec["prompt_id"],
                    "traj_id": f"{t_spec['prompt_id']}_g{g}",
                    "boundary_mode": t_spec["boundary_mode"],
                    "is_infra_5xx": True,
                    "skip_reason": f"prompt_too_long_{len(prompt_ids)}",
                    "done": True,
                }
            return {
                "prompt_id": t_spec["prompt_id"],
                "traj_id": f"{t_spec['prompt_id']}_g{g}",
                "scenario": t_spec["scenario"],
                "task_idx": int(t_spec["task_idx"]),
                "boundary_mode": t_spec["boundary_mode"],
                "session_id": res["session_id"],
                "init_db_hash": res["init_db_hash"],
                "prompt_ids": prompt_ids,
                "cur_ids": list(prompt_ids),
                "resp_ids": [],
                "response_mask": [],
                "tool_token_mask": [],
                "asst_sampled_lp": [],
                "asst_head_ids": [],
                "asst_head_lp": [],
                "asst_complete": [],
                "turns": [],
                "is_infra_5xx": False,
                "done": False,
                "final_answer": "",
                "ever_mutated_db": False,
            }
        except Exception as e:
            return {
                "prompt_id": t_spec["prompt_id"],
                "traj_id": f"{t_spec['prompt_id']}_g{g}",
                "boundary_mode": t_spec["boundary_mode"],
                "is_infra_5xx": True,
                "skip_reason": f"reset_err:{str(e)[:80]}",
                "done": True,
            }

    work_items = [(ti, t, g) for ti, t in enumerate(tasks) for g in range(args.group_size)]
    with ThreadPoolExecutor(max_workers=12) as pool:
        states = list(pool.map(_init_one, work_items))

    active_init = sum(1 for s in states if not s["done"])
    print(f"[Rollout v{args.policy_version} {gpu_name} {vllm_dtype}] Init {active_init}/{len(states)} AWM sessions in {time.perf_counter()-t_start:.1f}s")

    t_vllm = time.perf_counter()
    llm_kwargs = dict(
        model=args.model_path,
        dtype=vllm_dtype,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_util,
        enable_prefix_caching=True,
    )
    if not args.skip_logprobs:
        llm_kwargs["max_logprobs"] = 64
        llm_kwargs["logprobs_mode"] = "processed_logprobs"
    llm = LLM(**llm_kwargs)
    print(f"[Rollout v{args.policy_version}] vLLM 0.35.0 booted in {time.perf_counter()-t_vllm:.1f}s")

    sp_kwargs = dict(
        temperature=1.0,
        top_k=63,
        top_p=1.0,
        max_tokens=args.max_turn_tokens,
    )
    if not args.skip_logprobs:
        sp_kwargs["logprobs"] = 64
        sp_kwargs["flat_logprobs"] = True
    sp = SamplingParams(**sp_kwargs)

    total_asst_toks = 0
    total_complete_toks = 0
    dup_slot_rows = 0
    rank64_neginf_rows = 0

    for turn_idx in range(args.max_turns):
        active = [s for s in states if not s["done"]]
        if not active:
            break
        prompts_in, valid_active = [], []
        for s in active:
            room = args.max_model_len - len(s["cur_ids"])
            if room < 64:
                s["done"] = True
                continue
            prompts_in.append({"prompt_token_ids": s["cur_ids"]})
            valid_active.append(s)
        if not valid_active:
            break

        t_gen = time.perf_counter()
        outs = llm.generate(prompts_in, sp, use_tqdm=False)
        gen_sec = time.perf_counter() - t_gen

        tool_jobs = []
        for s, out in zip(valid_active, outs):
            seq = out.outputs[0]
            t_ids = list(seq.token_ids)
            if not t_ids:
                s["done"] = True
                continue
            T = len(t_ids)
            total_asst_toks += T
            if not args.skip_logprobs:
                sampled_lp, head_ids, head_lp, complete = extract_response_topk_logprobs_with_coverage(
                    seq.logprobs, 64, vocab_size=vocab_size
                )
                total_complete_toks += int(complete.sum())
                for r in range(T):
                    if len(set(head_ids[r].tolist())) != 64:
                        dup_slot_rows += 1
                    if np.isneginf(head_lp[r, 63]):
                        rank64_neginf_rows += 1
                s["asst_sampled_lp"].extend(sampled_lp)
                s["asst_head_ids"].append(head_ids.astype(np.int32))
                s["asst_head_lp"].append(head_lp.astype(np.float32))
                s["asst_complete"].append(complete.astype(np.bool_))

            start_tok = len(s["resp_ids"])
            end_tok = start_tok + T
            calls, parse_errs = parse_tool_calls(seq.text)
            has_tool_intent = (len(calls) > 0) or (len(parse_errs) > 0) or ("<tool_call>" in seq.text)

            s["resp_ids"].extend(t_ids)
            s["cur_ids"].extend(t_ids)
            s["response_mask"].extend([1] * T)
            s["tool_token_mask"].extend([1 if has_tool_intent else 0] * T)

            if has_tool_intent and (turn_idx < args.max_turns - 1):
                tool_jobs.append((s, start_tok, end_tok, calls, parse_errs, seq.text))
            else:
                s["turns"].append({
                    "turn_idx": turn_idx,
                    "start_tok": start_tok,
                    "end_tok": end_tok,
                    "is_tool_turn": has_tool_intent,
                    "tool_records": [],
                })
                s["final_answer"] = seq.text
                s["done"] = True

        def _exec_tools(job):
            s, start_tok, end_tok, calls, parse_errs, raw_text = job
            recs, obs_blocks = [], []
            for err in parse_errs:
                recs.append({
                    "turn_idx": turn_idx,
                    "tool_name": "__malformed_json__",
                    "args_hash": "parse_err",
                    "reward_type": "invalid_args",
                    "http_status": 400,
                    "db_hash_before": s["init_db_hash"],
                    "db_hash_after": s["init_db_hash"],
                    "is_dup_noop": False,
                    "error_msg": err,
                })
                obs_blocks.append(f"<tool_response>\n{json.dumps({'error': err})}\n</tool_response>")
            for tname, targs in calls[:4]:
                try:
                    cres = post_json("/call_tool", {
                        "session_id": s["session_id"],
                        "tool_name": tname,
                        "arguments": targs,
                        "turn_idx": turn_idx,
                    }, timeout=25.0)
                    if cres.get("is_infra_5xx"):
                        s["is_infra_5xx"] = True
                    recs.append(cres["record"])
                    obs_blocks.append(f"<tool_response>\n{cres['obs_text']}\n</tool_response>")
                except Exception as e:
                    s["is_infra_5xx"] = True
                    obs_blocks.append(f"<tool_response>\n{json.dumps({'error': f'500 env error: {str(e)[:120]}'})}\n</tool_response>")

            s["turns"].append({
                "turn_idx": turn_idx,
                "start_tok": start_tok,
                "end_tok": end_tok,
                "is_tool_turn": True,
                "tool_records": recs,
            })
            if s["is_infra_5xx"]:
                s["done"] = True
                return
            obs_str = "\n<|im_start|>user\n" + "\n".join(obs_blocks) + "<|im_end|>\n<|im_start|>assistant\n"
            obs_ids = tok.encode(obs_str, add_special_tokens=False)
            if len(s["cur_ids"]) + len(obs_ids) > args.max_model_len - 128:
                s["done"] = True
                s["final_answer"] = raw_text
                return
            s["resp_ids"].extend(obs_ids)
            s["cur_ids"].extend(obs_ids)
            s["response_mask"].extend([0] * len(obs_ids))
            s["tool_token_mask"].extend([0] * len(obs_ids))

        if tool_jobs:
            with ThreadPoolExecutor(max_workers=12) as pool:
                list(pool.map(_exec_tools, tool_jobs))
        print(f"  [Turn {turn_idx}] active={len(valid_active)} | tool_jobs={len(tool_jobs)} | gen={gen_sec:.1f}s")

    def _finish_one(s):
        if "session_id" not in s:
            s["r_task"] = 0.0
            return s
        try:
            vres = post_json("/verify_and_close", {
                "session_id": s["session_id"],
                "final_answer": s.get("final_answer", ""),
            }, timeout=30.0)
            if vres.get("is_infra_5xx"):
                s["is_infra_5xx"] = True
            s["r_task"] = float(vres["r_task"])
            s["ever_mutated_db"] = bool(vres.get("ever_mutated_db", False))
        except Exception:
            s["is_infra_5xx"] = True
            s["r_task"] = 0.0
        if not args.skip_logprobs and s.get("asst_head_ids"):
            s["asst_head_ids"] = np.concatenate(s["asst_head_ids"], axis=0)
            s["asst_head_lp"] = np.concatenate(s["asst_head_lp"], axis=0)
            s["asst_complete"] = np.concatenate(s["asst_complete"], axis=0)
            s["asst_sampled_lp"] = np.asarray(s["asst_sampled_lp"], dtype=np.float32)
        s.pop("cur_ids", None)
        s.pop("session_id", None)
        if args.skip_logprobs:
            s.pop("prompt_ids", None)
            s.pop("resp_ids", None)
            s.pop("response_mask", None)
            s.pop("tool_token_mask", None)
        return s

    with ThreadPoolExecutor(max_workers=12) as pool:
        finished = list(pool.map(_finish_one, states))

    post_json("/cleanup_all", {}, timeout=15.0)

    if not args.skip_logprobs:
        aligned_frac = total_complete_toks / max(total_asst_toks, 1)
        rank64_frac = rank64_neginf_rows / max(total_asst_toks, 1)
        print(f"[Rollout v{args.policy_version}] DONE in {time.perf_counter()-t_start:.1f}s | asst_toks={total_asst_toks} | support_complete={aligned_frac:.6f} | rank64_neginf={rank64_frac:.6f} | dup_slots={dup_slot_rows}")
        assert dup_slot_rows == 0, f"vllm#42259 dup_slot_rows={dup_slot_rows}"
        assert aligned_frac == 1.0, f"support_complete={aligned_frac}"
        assert rank64_frac == 1.0, f"rank64_neginf={rank64_frac}"
    else:
        aligned_frac, rank64_frac = 1.0, 1.0
        print(f"[Rollout v{args.policy_version} screen] DONE in {time.perf_counter()-t_start:.1f}s | asst_toks={total_asst_toks}")

    payload = {
        "policy_version": args.policy_version,
        "trajectories": finished,
        "rollout_stats": {
            "wall_sec": time.perf_counter() - t_start,
            "total_asst_toks": total_asst_toks,
            "support_complete": aligned_frac,
            "rank64_neginf": rank64_frac,
            "dup_slot_rows": dup_slot_rows,
            "gpu_name": gpu_name,
            "dtype": vllm_dtype,
        },
    }
    torch.save(payload, args.out_pt)
    print(f"[Rollout v{args.policy_version}] Saved {len(finished)} trajs -> {args.out_pt}")

if __name__ == "__main__":
    main()
