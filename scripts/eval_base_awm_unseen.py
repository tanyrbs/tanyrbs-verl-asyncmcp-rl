#!/usr/bin/env python3
"""Standalone AWM-Unseen (POOL-AWM-UNSEEN-250) Avg@4 evaluator.

Protocol comes from configs/eval/awm_unseen.yaml (CLI flags override):
80 envs / 250 tasks, fixed T=0.6, 4 frozen seeds (2026-2029), turn/response
budgets aligned with training (8 assistant turns, <=2048 response tokens).
Headline is task-weighted Avg@4 = sum(r_task)/sum(rows) with an 80-env
cluster ratio bootstrap (B=10,000); env-equal-weighted mean is diagnostic only.

Drives the frozen OpenEnv (commit be4c71432b20570e2748c1c940ab942850a5ee60)
AWMEnvironment in-process against a standalone vLLM 0.35.0 /v1/completions
server. Shared prompt/schema/tool-call conventions live in gate5b.awm_prompt
(used by training, Base eval and final eval). Every trajectory runs inside
try/finally with env.close(); SQLite sessions live under TMPDIR=/dev/shm.

Usage (inside Colab, openenv venv):
  python eval_base_awm_unseen.py \
    --csv /content/awm_unseen_250.csv \
    --out-dir /content/awm_runs/base_avg4 \
    --model /content/hf_models/Qwen3-4B-Instruct-2507 \
    --server http://127.0.0.1:8000
"""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def _ensure_gate5b_importable() -> None:
    here = Path(__file__).resolve()
    candidates = [
        here.parent / "src",
        here.parents[1] / "src" if len(here.parents) > 1 else None,
        Path.cwd() / "src",
        Path("/content/src"),
    ]
    for cand in candidates:
        if cand is not None and (cand / "gate5b").is_dir():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            return
    if os.environ.get("GATE5B_SRC_DIR"):
        sys.path.insert(0, os.environ["GATE5B_SRC_DIR"])


_ensure_gate5b_importable()

from gate5b.awm_prompt import (  # noqa: E402
    SYSTEM_PROMPT,
    clean_assistant_content,
    make_openai_tool_schema,
    parse_hermes_tool_calls,
)
from gate5b.stats import (  # noqa: E402
    cluster_ratio_bootstrap,
    paired_cluster_ratio_bootstrap,
)

EXPECTED_CSV_SHA256 = "546c4634111a89181b02169341431c0e6d55e67eafd4510d40f3380f1b4f9cf8"
DEFAULT_CONFIG = {
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "seeds": [2026, 2027, 2028, 2029],
    "temperature": 0.6,
    "top_p": 1.0,
    "top_k": 63,
    "max_turns": 8,
    "max_tokens": 512,
    "max_parallel_calls": 1,
    "max_response_tokens": 2048,
    "max_context": 16384,
    "concurrency": 24,
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def post_json(url, payload, timeout=120.0):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class CompletionClient:
    def __init__(self, base_url, model, timeout=180.0):
        self.url = base_url.rstrip("/") + "/v1/completions"
        self.model = model
        self.timeout = timeout

    def complete(self, prompt, temperature, top_p, top_k, max_tokens, seed):
        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
            "stop": ["<|im_end|>"],
        }
        resp = post_json(self.url, payload, timeout=self.timeout)
        choice = resp["choices"][0]
        return choice.get("text") or "", choice.get("finish_reason"), resp.get("usage", {})


def obs_payload(obs):
    for attr in ("result", "content", "observation"):
        val = getattr(obs, attr, None)
        if val is not None:
            return val
    try:
        return obs.model_dump(exclude_none=True)
    except Exception:
        return str(obs)


def run_trajectory(task, seed_id, args, loader, tok, client, append_lock, out_path):
    from agent_world_model_env.server.awm_environment import AWMEnvironment
    from openenv.core.env_server.mcp_types import CallToolAction, ListToolsAction

    t0 = time.perf_counter()
    rec = {
        "traj_id": f"{task['row']:03d}_{task['scenario']}_{task['task_idx']}_s{seed_id}",
        "row": task["row"],
        "scenario": task["scenario"],
        "task_idx": task["task_idx"],
        "seed": seed_id,
        "num_tools_declared": task["num_tools"],
        "num_tools_exposed": None,
        "turns": [],
        "n_turns": 0,
        "n_tool_calls": 0,
        "n_parse_errors": 0,
        "final_answer": "",
        "reward_type": None,
        "reward": None,
        "r_task": 0.0,
        "is_infra_error": False,
        "error": None,
        "prompt_tokens_max": 0,
        "output_tokens_total": 0,
        "wall_sec": None,
    }
    env = AWMEnvironment(data_loader=loader)
    try:
        obs = env.reset(scenario=task["scenario"], task_idx=task["task_idx"])
        if getattr(obs, "error", None):
            rec["error"] = f"reset_error: {obs.error}"
            rec["is_infra_error"] = True
            return rec
        tools = env.step(ListToolsAction()).tools
        schemas = make_openai_tool_schema(tools)
        rec["num_tools_exposed"] = len(schemas)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": str(obs.task)},
        ]
        final_text = ""
        for turn_idx in range(args.max_turns):
            remaining_budget = int(args.max_response_tokens) - int(rec["output_tokens_total"])
            if remaining_budget <= 0:
                final_text = ""
                break
            call_max_tokens = min(int(args.max_tokens), remaining_budget)
            prompt = tok.apply_chat_template(
                messages, tools=schemas, tokenize=False, add_generation_prompt=True
            )
            n_prompt = len(tok.encode(prompt, add_special_tokens=False))
            rec["prompt_tokens_max"] = max(rec["prompt_tokens_max"], n_prompt)
            if n_prompt + call_max_tokens > args.max_context:
                rec["error"] = f"context_cap: prompt={n_prompt}"
                rec["is_infra_error"] = True
                final_text = final_text or ""
                break
            text, finish_reason, usage = client.complete(
                prompt,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                max_tokens=call_max_tokens,
                seed=seed_id * 1_000_003 + task["row"],
            )
            rec["output_tokens_total"] += int(usage.get("completion_tokens", 0) or 0)
            calls, parse_errors = parse_hermes_tool_calls(text)
            has_intent = bool(calls) or bool(parse_errors) or ("<tool_call>" in (text or ""))
            rec["turns"].append({
                "turn_idx": turn_idx,
                "prompt_tokens": n_prompt,
                "output_tokens": int(usage.get("completion_tokens", 0) or 0),
                "finish_reason": finish_reason,
                "has_tool_intent": has_intent,
                "n_calls": len(calls),
                "n_parse_errors": len(parse_errors),
                "text_head": (text or "")[:400],
            })
            if not has_intent:
                final_text = text or ""
                break
            # Execute requested tool calls even on the final allowed assistant
            # turn (never drop a requested tool call at turn max_turns-1).
            obs_blocks = []
            for err in parse_errors:
                rec["n_parse_errors"] += 1
                obs_blocks.append(
                    "<tool_response>\n" + json.dumps({"error": err}) + "\n</tool_response>"
                )
            max_calls = max(1, int(getattr(args, "max_parallel_calls", 1) or 1))
            for tname, targs in calls[:max_calls]:
                try:
                    res = env.step(CallToolAction(tool_name=tname, arguments=targs))
                    payload = obs_payload(res)
                    if isinstance(payload, (dict, list)):
                        payload_str = json.dumps(payload, ensure_ascii=False, default=str)
                    else:
                        payload_str = str(payload)
                    if len(payload_str) > 1200:
                        payload_str = payload_str[:1200] + "... [truncated]"
                    rec["n_tool_calls"] += 1
                    obs_blocks.append("<tool_response>\n" + payload_str + "\n</tool_response>")
                except Exception as e:
                    obs_blocks.append(
                        "<tool_response>\n"
                        + json.dumps({"error": f"tool_exec_error: {str(e)[:150]}"})
                        + "\n</tool_response>"
                    )
            messages.append({"role": "assistant", "content": text or ""})
            messages.append({"role": "user", "content": "\n".join(obs_blocks)})
            final_text = ""
            if turn_idx == args.max_turns - 1:
                break

        rec["n_turns"] = len(rec["turns"])
        if not rec["is_infra_error"]:
            try:
                ver = env.step(CallToolAction(
                    tool_name="verify",
                    arguments={"verifier_mode": "code", "final_answer": final_text or "done"},
                ))
                rec["reward_type"] = getattr(ver, "reward_type", None)
                rec["reward"] = getattr(ver, "reward", None)
                vr = getattr(ver, "verify_result", None)
                if isinstance(vr, dict):
                    rec["verify_result"] = {
                        "result": vr.get("result"),
                        "execution_status": vr.get("execution_status"),
                    }
                if rec["reward_type"] is None:
                    rec["error"] = "verify_returned_no_reward_type"
                    rec["is_infra_error"] = True
                    rec["r_task"] = 0.0
                else:
                    rec["r_task"] = 1.0 if rec["reward_type"] == "complete" else 0.0
                    if rec["reward_type"] in ("judge_error", "no_verifier", "timeout", "server_error"):
                        rec["is_infra_error"] = True
                        rec["error"] = rec["error"] or f"verifier_error:{rec['reward_type']}"
            except Exception as e:
                rec["error"] = f"verify_error: {str(e)[:200]}"
                rec["is_infra_error"] = True
                rec["r_task"] = 0.0
        rec["final_answer"] = (final_text or "")[:2000]
    except Exception as e:
        rec["error"] = f"traj_error: {str(e)[:300]}"
        rec["is_infra_error"] = True
        rec["r_task"] = 0.0
    finally:
        try:
            env.close()
        except Exception:
            pass
        rec["wall_sec"] = round(time.perf_counter() - t0, 3)
        with append_lock:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def _quantile(sorted_vals, q):
    return sorted_vals[max(0, min(len(sorted_vals) - 1, int(q * len(sorted_vals))))]


def cluster_equal_weighted_bootstrap(per_env_values, n_boot=10000, seed=2026):
    """Env-equal-weighted cluster bootstrap over per-env means (secondary diagnostic)."""
    import random

    rng = random.Random(seed)
    keys = sorted(per_env_values)
    n = len(keys)
    if n == 0:
        return None
    vals = [per_env_values[k] for k in keys]
    draws = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        draws.append(s / n)
    draws.sort()
    return {
        "estimator": "env-equal-weighted mean of env means",
        "n_envs": n,
        "point": sum(vals) / n,
        "ci95_low": _quantile(draws, 0.025),
        "ci95_high": _quantile(draws, 0.975),
        "n_boot": n_boot,
        "seed": seed,
    }


def _load_eval_defaults(config_path=None):
    cfg = dict(DEFAULT_CONFIG)
    candidates = []
    if config_path:
        candidates.append(Path(config_path))
    here = Path(__file__).resolve()
    candidates.extend([
        here.parents[1] / "configs" / "eval" / "awm_unseen.yaml" if len(here.parents) > 1 else None,
        Path.cwd() / "configs" / "eval" / "awm_unseen.yaml",
    ])
    for cand in candidates:
        if cand is not None and cand.is_file():
            try:
                import yaml

                loaded = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
                if isinstance(loaded, dict):
                    for key in DEFAULT_CONFIG:
                        if key in loaded:
                            cfg[key] = loaded[key]
                    if "bootstrap" in loaded and isinstance(loaded["bootstrap"], dict):
                        cfg["bootstrap"] = loaded["bootstrap"]
                break
            except Exception:
                continue
    return cfg


def main():
    defaults = _load_eval_defaults()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--local-model-path", default=None,
                    help="tokenizer path; defaults to --model")
    ap.add_argument("--openenv-dir", default=os.environ.get("OPENENV_DIR", "/content/OpenEnv"))
    ap.add_argument("--awm-data-dir", default=os.environ.get("AWM_DATA_DIR", "/content/awm_data"))
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--max-parallel-calls", type=int, default=None)
    ap.add_argument("--max-response-tokens", type=int, default=None)
    ap.add_argument("--max-context", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--limit-tasks", type=int, default=0)
    ap.add_argument("--limit-seeds", type=int, default=0)
    ap.add_argument("--expected-sha256", default=EXPECTED_CSV_SHA256)
    args = ap.parse_args()
    if args.config:
        defaults = _load_eval_defaults(args.config)

    def _resolve(name, cli_val, attr):
        val = cli_val if cli_val is not None else defaults.get(name)
        setattr(args, attr, val)

    _resolve("seeds", args.seeds, "seeds")
    _resolve("temperature", args.temperature, "temperature")
    _resolve("top_p", args.top_p, "top_p")
    _resolve("top_k", args.top_k, "top_k")
    _resolve("max_turns", args.max_turns, "max_turns")
    _resolve("max_tokens", args.max_tokens, "max_tokens")
    _resolve("max_parallel_calls", args.max_parallel_calls, "max_parallel_calls")
    _resolve("max_response_tokens", args.max_response_tokens, "max_response_tokens")
    _resolve("max_context", args.max_context, "max_context")
    _resolve("concurrency", args.concurrency, "concurrency")
    if args.model is None:
        args.model = defaults.get("model", "Qwen/Qwen3-4B-Instruct-2507")

    os.environ["TMPDIR"] = "/dev/shm"
    sys.path.insert(0, os.path.join(args.openenv_dir, "src"))
    sys.path.insert(0, os.path.join(args.openenv_dir, "envs"))

    from transformers import AutoTokenizer
    from agent_world_model_env.server.data_loader import AWMDataLoader

    got = sha256_file(args.csv)
    if args.expected_sha256 and got != args.expected_sha256:
        raise SystemExit(f"FROZEN CSV SHA256 MISMATCH: {got} != {args.expected_sha256}")
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    tasks = [
        {
            "row": i,
            "scenario": r["scenario"],
            "task_idx": int(r["task_idx"]),
            "num_tools": int(r.get("num_tools") or 0),
        }
        for i, r in enumerate(rows)
    ]
    if args.limit_tasks:
        tasks = tasks[: args.limit_tasks]
    seeds = args.seeds[: args.limit_seeds] if args.limit_seeds else args.seeds

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "trajectories.jsonl")
    open(out_path, "w").close()

    shm_before = sorted(x for x in os.listdir("/dev/shm") if x.startswith("openenv_awm"))
    manifest = {
        "csv": os.path.abspath(args.csv),
        "csv_sha256": got,
        "n_tasks": len(tasks),
        "n_envs": len(sorted({t["scenario"] for t in tasks})),
        "task_counts_per_env": {
            sc: sum(1 for t in tasks if t["scenario"] == sc)
            for sc in sorted({t["scenario"] for t in tasks})
        },
        "seeds": seeds,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "max_parallel_calls": args.max_parallel_calls,
        "max_response_tokens": args.max_response_tokens,
        "max_context": args.max_context,
        "concurrency": args.concurrency,
        "model": args.model,
        "server": args.server,
        "openenv_dir": args.openenv_dir,
        "awm_data_dir": args.awm_data_dir,
        "shm_before": shm_before,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    json.dump(manifest, open(os.path.join(args.out_dir, "manifest.json"), "w"), indent=2)

    loader = AWMDataLoader(args.awm_data_dir)
    tok = AutoTokenizer.from_pretrained(args.local_model_path or args.model, local_files_only=True)
    client = CompletionClient(args.server, args.model)

    work = [(t, s) for t in tasks for s in seeds]
    append_lock = threading.Lock()
    t0 = time.perf_counter()
    results = []
    n_infra = 0
    done = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(run_trajectory, t, s, args, loader, tok, client, append_lock, out_path)
                for t, s in work]
        for fut in futs:
            rec = fut.result()
            results.append(rec)
            done += 1
            if rec.get("is_infra_error"):
                n_infra += 1
            if done % 25 == 0 or done == len(work):
                strict = sum(r["r_task"] for r in results) / max(done, 1)
                print(f"[{done}/{len(work)}] elapsed={time.perf_counter()-t0:.0f}s "
                      f"strict_avg={strict:.4f} infra={n_infra}", flush=True)

    wall = time.perf_counter() - t0
    per_task = {}
    for rec in results:
        key = f"{rec['scenario']}|{rec['task_idx']}"
        per_task.setdefault(key, {"scenario": rec["scenario"], "task_idx": rec["task_idx"],
                                  "rewards": [], "reward_types": [], "infra": 0})
        per_task[key]["rewards"].append(rec["r_task"])
        per_task[key]["reward_types"].append(rec["reward_type"])
        per_task[key]["infra"] += int(bool(rec["is_infra_error"]))
    task_rows = []
    for key, v in sorted(per_task.items()):
        task_rows.append({
            "task_key": key,
            "scenario": v["scenario"],
            "task_idx": v["task_idx"],
            "n": len(v["rewards"]),
            "avg_at_4": sum(v["rewards"]) / len(v["rewards"]),
            "n_infra": v["infra"],
            "reward_types": v["reward_types"],
        })
    env_stats = {}
    env_means = {}
    for row in task_rows:
        env_stats.setdefault(row["scenario"], {"sum": 0.0, "count": 0})
        env_stats[row["scenario"]]["sum"] += row["avg_at_4"] * row["n"]
        env_stats[row["scenario"]]["count"] += row["n"]
        env_means.setdefault(row["scenario"], []).append(row["avg_at_4"])
    env_mean_vals = {k: sum(v) / len(v) for k, v in env_means.items()}
    per_env_rows = [{"env_id": k, "scenario": k, "n_tasks": len(env_means[k]),
                     "n_rows": env_stats[k]["count"], "avg_at_4": env_mean_vals[k],
                     "task_weighted_avg": env_stats[k]["sum"] / env_stats[k]["count"]}
                    for k in sorted(env_stats)]

    total_rows = len(results)
    strict_sum = sum(r["r_task"] for r in results)
    valid_rows = [r for r in results if not r["is_infra_error"]]
    avg_strict = strict_sum / max(total_rows, 1)
    avg_valid = (sum(r["r_task"] for r in valid_rows) / len(valid_rows)) if valid_rows else None
    boot_cfg = defaults.get("bootstrap") if isinstance(defaults.get("bootstrap"), dict) else {}
    n_boot = int(boot_cfg.get("n_boot", 10000))
    boot_seed = int(boot_cfg.get("seed", 2026))
    boot_ratio = cluster_ratio_bootstrap(env_stats, n_boot=n_boot, seed=boot_seed)
    boot_env = cluster_equal_weighted_bootstrap(env_mean_vals, n_boot=n_boot, seed=boot_seed)
    per_seed = {}
    for s in seeds:
        vals = [r["r_task"] for r in results if r["seed"] == s]
        per_seed[str(s)] = sum(vals) / max(len(vals), 1)
    no_verifier = sum(1 for r in results if r["reward_type"] == "no_verifier")

    with open(os.path.join(args.out_dir, "per_seed.jsonl"), "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps({
                "env_id": r["scenario"],
                "scenario": r["scenario"],
                "task_idx": r["task_idx"],
                "seed": r["seed"],
                "r_task": r["r_task"],
                "is_infra_error": bool(r["is_infra_error"]),
                "num_turns": r.get("n_turns", 0),
                "tool_calls": r.get("n_tool_calls", 0),
                "n_parse_errors": r.get("n_parse_errors", 0),
                "reward_type": r.get("reward_type"),
                "error": r.get("error"),
            }, ensure_ascii=False) + "\n")

    shm_after = sorted(x for x in os.listdir("/dev/shm") if x.startswith("openenv_awm"))
    summary = {
        "run_id": "baseline_eval_base_w0_awm_unseen",
        "pool": "POOL-AWM-UNSEEN-250",
        "csv_sha256": got,
        "n_tasks": len(tasks),
        "n_envs": len(env_stats),
        "n_trajectories": total_rows,
        "n_errors": sum(1 for r in results if r.get("error")),
        "n_infra_errors": n_infra,
        "infra_error_rate": n_infra / max(total_rows, 1),
        "n_no_verifier": no_verifier,
        "avg_at_4": avg_strict,
        "avg_at_4_strict": avg_strict,
        "avg_at_4_valid_only": avg_valid,
        "n_rows_valid_only": len(valid_rows),
        "env_equal_weighted_avg4": boot_env["point"] if boot_env else None,
        "peak_avg_at_4": avg_strict,
        "final_avg_at_4": avg_strict,
        "per_seed_avg": per_seed,
        "cluster_bootstrap_task_weighted": boot_ratio,
        "cluster_bootstrap_env_equal_weighted": boot_env,
        "headline_estimator": "task-weighted Avg@4 (sum r_task / sum rows), cluster ratio bootstrap",
        "dev_shm_before": shm_before,
        "dev_shm_after": shm_after,
        "dev_shm_leak": len(shm_after),
        "wall_sec": round(wall, 1),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": manifest,
        "paired_cluster_ratio_bootstrap_available": (
            "paired_cluster_ratio_bootstrap(arm_a_by_env, arm_b_by_env, n_boot=10000, seed=2026)"
        ),
    }
    json.dump(summary, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=2)
    with open(os.path.join(args.out_dir, "per_task.json"), "w") as f:
        json.dump(task_rows, f, indent=2)
    with open(os.path.join(args.out_dir, "per_env.json"), "w") as f:
        json.dump(per_env_rows, f, indent=2)
    print(json.dumps({k: summary[k] for k in [
        "n_tasks", "n_envs", "n_trajectories", "n_infra_errors", "infra_error_rate",
        "avg_at_4", "avg_at_4_strict", "avg_at_4_valid_only", "env_equal_weighted_avg4",
        "per_seed_avg", "cluster_bootstrap_task_weighted", "dev_shm_leak", "wall_sec"]},
        indent=2))
    with open(os.path.join(args.out_dir, "DONE"), "w") as f:
        f.write("ok\n")
    if shm_after:
        raise SystemExit(f"DEV_SHM LEAK: {shm_after}")


if __name__ == "__main__":
    main()
