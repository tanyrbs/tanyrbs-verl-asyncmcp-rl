#!/usr/bin/env python3
"""Launch BFCL v4 Path B run (generate + evaluate) and write raw-accuracy summary.

Protocol comes from configs/eval/bfcl_v4.yaml: Qwen/Qwen3-4B-Instruct-2507-FC
(QwenFCHandler, /v1/completions, NO --tool-call-parser, max-model-len >= 32K),
isolated --result-dir/--score-dir per run. Evaluation is staged: 1 fixed-seed
screening run is valid; finalists are confirmed with 3-run mean.

We report raw accuracy per category over the 20 included offline categories and
NEVER present it as the official weighted BFCL v4 Overall (official Overall =
Agentic 40% + Multi-Turn 30% + Live 10% + Non-Live 10% + Hallucination 10%;
Web Search and format sensitivity are excluded here).
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_CONFIG = {
    "protocol": "bfcl_v4_path_b",
    "model": "Qwen/Qwen3-4B-Instruct-2507-FC",
    "max_model_len": 32768,
    "categories": [
        "simple_python", "simple_java", "simple_javascript", "multiple", "parallel",
        "parallel_multiple", "irrelevance",
        "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
        "live_irrelevance", "live_relevance",
        "multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context",
        "memory_kv", "memory_vector", "memory_rec_sum",
    ],
}
GROUP_MAP = {
    "multi_turn": ["multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context"],
    "hallucination": ["irrelevance", "live_irrelevance"],
    "memory": ["memory_kv", "memory_vector", "memory_rec_sum"],
    "live": [
        "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
        "live_irrelevance", "live_relevance",
    ],
    "non_live": ["simple_python", "simple_java", "simple_javascript", "multiple", "parallel", "parallel_multiple", "irrelevance"],
}


def _load_config(path):
    cfg = dict(DEFAULT_CONFIG)
    if path and Path(path).is_file():
        try:
            import yaml

            loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
            if isinstance(loaded, dict):
                for k in DEFAULT_CONFIG:
                    if k in loaded:
                        cfg[k] = loaded[k]
                cfg["_raw"] = loaded
        except Exception:
            pass
    return cfg


def run(args, env, log):
    print("+", " ".join(args), flush=True)
    p = subprocess.run(args, env=env)
    print(f"  exit={p.returncode} log={log}", flush=True)
    return p.returncode


def summarize_scores(score_dir, out_path):
    """Compute raw accuracy per category from BFCL score JSONL files.

    Reports raw (micro) category accuracy only; explicitly flags that the
    official weighted Overall is NOT computed here.
    """
    by_cat = {}
    total_ok = total_n = 0
    for path in sorted(Path(score_dir).rglob("*_score.json")):
        cat = None
        ok = n = 0
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                if cat is None:
                    cat = str(rec.get("test_category") or path.name.replace("BFCL_v4_", "").replace("_score.json", ""))
                n += 1
                if bool(rec.get("valid", False)):
                    ok += 1
        except OSError:
            continue
        if cat is None or n == 0:
            continue
        if path.name.startswith("BFCL_v4_memory_") or path.name.startswith("BFCL_v4_multi_turn_") or path.name.startswith("BFCL_v4_live_") or path.name == "BFCL_v4_irrelevance_score.json":
            # score json contains multiple categories for some files only if prefix differs; keep aggregate by filename
            pass
        prev = by_cat.get(cat)
        if prev is None:
            by_cat[cat] = {"correct": ok, "total": n, "raw_accuracy": ok / n}
        else:
            prev["correct"] += ok
            prev["total"] += n
            prev["raw_accuracy"] = prev["correct"] / prev["total"]
        total_ok += ok
        total_n += n
    groups = {}
    for group, cats in GROUP_MAP.items():
        c = sum(by_cat.get(cat, {}).get("correct", 0) for cat in cats)
        t = sum(by_cat.get(cat, {}).get("total", 0) for cat in cats)
        groups[group] = {"correct": c, "total": t, "raw_accuracy": (c / t) if t else None}
    summary = {
        "categories": by_cat,
        "groups": groups,
        "raw_micro_accuracy_20_categories": (total_ok / total_n) if total_n else None,
        "weighted_overall_computed": False,
        "note": (
            "Raw accuracy over the 20 included offline BFCL v4 categories only. "
            "This is NOT the official weighted Overall (official Overall = "
            "Agentic 40% + Multi-Turn 30% + Live 10% + Non-Live 10% + "
            "Hallucination 10%; Web Search and format sensitivity are excluded)."
        ),
    }
    Path(out_path).write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main():
    here = Path(__file__).resolve()
    default_cfg = here.parents[1] / "configs" / "eval" / "bfcl_v4.yaml"
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(default_cfg))
    ap.add_argument("--run-idx", type=int, required=True, help="1,2,3,... -> <run-root>/run<idx>")
    ap.add_argument("--run-root", default="/content/bfcl_runs")
    ap.add_argument("--model", default=None)
    ap.add_argument("--local-model-path", default="/content/hf_models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--bfcl-bin", default="bfcl")
    ap.add_argument("--server-host", default="127.0.0.1")
    ap.add_argument("--server-port", default="8000")
    ap.add_argument("--num-threads", type=int, default=48)
    ap.add_argument("--categories", default=None)
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--evaluate-only", action="store_true")
    ap.add_argument("--log-dir", default="/content/logs")
    args = ap.parse_args()
    cfg = _load_config(args.config)
    if args.model is None:
        args.model = cfg["model"]
    if args.categories is None:
        args.categories = ",".join(cfg["categories"])

    run_dir = os.path.join(args.run_root, f"run{args.run_idx}")
    result_dir = os.path.join(run_dir, "results")
    score_dir = os.path.join(run_dir, "scores")
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(score_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    env = dict(os.environ)
    env["LOCAL_SERVER_ENDPOINT"] = args.server_host
    env["LOCAL_SERVER_PORT"] = str(args.server_port)

    rc = 0
    if not args.evaluate_only:
        rc |= run([
            args.bfcl_bin, "generate",
            "--model", args.model,
            "--backend", "vllm",
            "--skip-server-setup",
            "--local-model-path", args.local_model_path,
            "--test-category", args.categories,
            "--result-dir", result_dir,
            "--num-threads", str(args.num_threads),
        ], env, os.path.join(args.log_dir, f"bfcl_run{args.run_idx}_gen.log"))

    if not args.generate_only and rc == 0:
        rc |= run([
            args.bfcl_bin, "evaluate",
            "--model", args.model,
            "--test-category", args.categories,
            "--result-dir", result_dir,
            "--score-dir", score_dir,
        ], env, os.path.join(args.log_dir, f"bfcl_run{args.run_idx}_eval.log"))

    if rc == 0 and not args.generate_only:
        summarize_scores(score_dir, os.path.join(run_dir, "summary_scores.json"))

    print(f"run{args.run_idx}: result_dir={result_dir} score_dir={score_dir} rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
