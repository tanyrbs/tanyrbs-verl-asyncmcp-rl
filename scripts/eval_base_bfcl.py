#!/usr/bin/env python3
"""Launch BFCL v4 Path B run (generate + evaluate) and write raw-accuracy summary.

Protocol comes from configs/eval/bfcl_v4.yaml: Qwen/Qwen3-4B-Instruct-2507-FC
(QwenFCHandler via BFCL's model registry, /v1/completions, NO
--tool-call-parser, max-model-len >= 32K on the external vLLM server),
isolated --result-dir/--score-dir per run.  Evaluation staging repeats
(screening=1, finalist=3) remain a manual run_idx process in this script; no
BFCL seed flag exists, so seed control is unavailable here and recorded as a
risk.  `max_model_len` is an external vLLM server startup contract (the bfcl
generate CLI has no --max-model-len option) and is recorded as unverified.

We report raw accuracy per category over the 20 included offline categories and
NEVER present it as the official weighted BFCL v4 Overall (official Overall =
Agentic 40% + Multi-Turn 30% + Live 10% + Non-Live 10% + Hallucination 10%;
Web Search and format sensitivity are excluded here).  BFCL score files are
JSONL: the first line is a header with accuracy/correct_count/total_count and
subsequent lines are failure/error diagnostics only, so summaries are built
from the header, never from counting records.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_CONFIG = {
    "protocol": "bfcl_v4_path_b",
    "handler": "QwenFCHandler",
    "endpoint": "/v1/completions",
    "tool_call_parser": None,
    "model": "Qwen/Qwen3-4B-Instruct-2507-FC",
    "max_model_len": 32768,
    "temperature": 0.001,
    "repeats": {"screening": 1, "finalist": 3},
    "categories": [
        "simple_python", "simple_java", "simple_javascript", "multiple", "parallel",
        "parallel_multiple", "irrelevance",
        "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
        "live_irrelevance", "live_relevance",
        "multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context",
        "memory_kv", "memory_vector", "memory_rec_sum",
    ],
    "excluded": ["web_search", "format_sensitivity"],
}
CONFIG_FIELDS = tuple(DEFAULT_CONFIG.keys())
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
DECLARED_PASSED_GENERATE_FLAGS = [
    "--model",
    "--backend",
    "--skip-server-setup",
    "--local-model-path",
    "--test-category",
    "--result-dir",
    "--num-threads",
    "--temperature",
]


class BfclConfigError(ValueError):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_str(value, name):
    if not isinstance(value, str) or not value.strip():
        raise BfclConfigError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _require_int(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise BfclConfigError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise BfclConfigError(f"{name} must be >= {minimum}, got {value!r}")
    return int(value)


def _require_number(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BfclConfigError(f"{name} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise BfclConfigError(f"{name} must be finite, got {value!r}")
    if minimum is not None and number < minimum:
        raise BfclConfigError(f"{name} must be >= {minimum}, got {value!r}")
    return number


def _require_str_list(value, name, *, allow_empty=False):
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
        raise BfclConfigError(f"{name} must be a list of strings, got {value!r}")
    out = [_require_str(item, f"{name} item") for item in value]
    if not out and not allow_empty:
        raise BfclConfigError(f"{name} must be non-empty")
    if len(set(out)) != len(out):
        raise BfclConfigError(f"{name} must not contain duplicates")
    return out


def _validate_config(cfg):
    if not isinstance(cfg, dict):
        raise BfclConfigError(f"eval config must be a mapping, got {type(cfg).__name__}")
    handler = _require_str(cfg.get("handler"), "handler")
    endpoint = _require_str(cfg.get("endpoint"), "endpoint")
    tool_call_parser = cfg.get("tool_call_parser", None)
    if tool_call_parser is not None:
        raise BfclConfigError(
            "tool_call_parser must be null: this Path B script never passes "
            f"--tool-call-parser (got {tool_call_parser!r})"
        )
    repeats_raw = cfg.get("repeats")
    if not isinstance(repeats_raw, dict):
        raise BfclConfigError(f"repeats must be a mapping, got {repeats_raw!r}")
    repeats = {
        "screening": _require_int(repeats_raw.get("screening"), "repeats.screening", 1),
        "finalist": _require_int(repeats_raw.get("finalist"), "repeats.finalist", 1),
    }
    categories = _require_str_list(cfg.get("categories"), "categories")
    excluded = _require_str_list(cfg.get("excluded"), "excluded", allow_empty=True)
    overlap = sorted(set(categories) & set(excluded))
    if overlap:
        raise BfclConfigError(f"categories must be disjoint from excluded; overlap={overlap}")
    return {
        "protocol": _require_str(cfg.get("protocol"), "protocol"),
        "handler": handler,
        "endpoint": endpoint,
        "tool_call_parser": None,
        "model": _require_str(cfg.get("model"), "model"),
        "max_model_len": _require_int(cfg.get("max_model_len"), "max_model_len", 1),
        "temperature": _require_number(cfg.get("temperature"), "temperature", minimum=0.0),
        "repeats": repeats,
        "categories": categories,
        "excluded": excluded,
    }


def _load_config(path):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    loaded_path = None
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"BFCL config not found: {path}")
        loaded_path = p.resolve()
        try:
            import yaml

            loaded = yaml.safe_load(loaded_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise BfclConfigError(
                f"failed to read/parse BFCL config {loaded_path}: {type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(loaded, dict):
            raise BfclConfigError(
                f"BFCL config {loaded_path} must be a YAML mapping, got {type(loaded).__name__}"
            )
        for key in CONFIG_FIELDS:
            if key == "repeats":
                continue
            if key in loaded:
                cfg[key] = loaded[key]
        if "repeats" in loaded:
            raw_repeats = loaded["repeats"]
            if not isinstance(raw_repeats, dict):
                raise BfclConfigError(
                    f"repeats in {loaded_path} must be a mapping, got {raw_repeats!r}"
                )
            merged_repeats = dict(cfg["repeats"])
            merged_repeats.update(raw_repeats)
            cfg["repeats"] = merged_repeats
    validated = _validate_config(cfg)
    validated["_config_path"] = str(loaded_path) if loaded_path is not None else None
    validated["_config_sha256"] = sha256_file(loaded_path) if loaded_path is not None else None
    return validated


def _public_config(cfg):
    return {key: copy.deepcopy(cfg[key]) for key in CONFIG_FIELDS}


def run_command(args, env, log):
    print("+", " ".join(str(x) for x in args), flush=True)
    log_path = Path(log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with open(log_path, "wb") as log_f:
        p = subprocess.run(
            [str(x) for x in args],
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
    elapsed = round(time.perf_counter() - started, 3)
    print(f"  exit={p.returncode} log={log_path} elapsed={elapsed}s", flush=True)
    record = {
        "argv": [str(x) for x in args],
        "returncode": int(p.returncode),
        "log": str(log_path),
        "elapsed_sec": elapsed,
    }
    return int(p.returncode), record


def run(args, env, log):
    rc, _record = run_command(args, env, log)
    return rc


def _category_from_score_path(path):
    name = path.name
    match = re.match(r"^BFCL_v[0-9A-Za-z.]+_(.+)_score\.json$", name)
    if match:
        return match.group(1)
    return None


def _parse_score_file(path):
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"failed to read BFCL score file {path}: {exc}") from exc
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"BFCL score file {path} is empty (missing header)")
    try:
        header = json.loads(lines[0])
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"BFCL score file {path} has invalid header JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"BFCL score file {path} header must be a JSON object")
    missing = sorted({"accuracy", "correct_count", "total_count"} - set(header.keys()))
    if missing:
        raise ValueError(f"BFCL score file {path} header missing keys {missing}")
    accuracy = header["accuracy"]
    correct_count = header["correct_count"]
    total_count = header["total_count"]
    if not _is_finite_number(accuracy):
        raise ValueError(f"BFCL score file {path} has invalid accuracy {accuracy!r}")
    if isinstance(correct_count, bool) or not isinstance(correct_count, int):
        raise ValueError(f"BFCL score file {path} has invalid correct_count {correct_count!r}")
    if isinstance(total_count, bool) or not isinstance(total_count, int):
        raise ValueError(f"BFCL score file {path} has invalid total_count {total_count!r}")
    if total_count <= 0 or correct_count < 0 or correct_count > total_count:
        raise ValueError(
            f"BFCL score file {path} has invalid counts correct={correct_count} total={total_count}"
        )
    computed_accuracy = correct_count / total_count
    if abs(float(accuracy) - computed_accuracy) > 1e-6:
        raise ValueError(
            f"BFCL score file {path} header accuracy {accuracy} inconsistent with "
            f"{correct_count}/{total_count}={computed_accuracy}"
        )
    failure_rows = 0
    malformed_failure_rows = 0
    error_type_counts = {}
    fallback_category = None
    for line in lines[1:]:
        try:
            rec = json.loads(line)
        except Exception:
            malformed_failure_rows += 1
            continue
        if not isinstance(rec, dict):
            malformed_failure_rows += 1
            continue
        failure_rows += 1
        if fallback_category is None and rec.get("test_category"):
            fallback_category = str(rec["test_category"])
        error_type = rec.get("error_type")
        if isinstance(error_type, str) and error_type:
            error_type_counts[error_type] = error_type_counts.get(error_type, 0) + 1
    category = _category_from_score_path(path) or fallback_category
    if not category:
        raise ValueError(f"cannot determine BFCL category for score file {path}")
    return category, {
        "correct": int(correct_count),
        "total": int(total_count),
        "raw_accuracy": computed_accuracy,
        "reported_accuracy": float(accuracy),
        "failure_rows": failure_rows,
        "malformed_failure_rows": malformed_failure_rows,
        "failure_error_types": error_type_counts,
        "score_file": str(path),
    }


def summarize_scores(score_dir, out_path, expected_categories=None):
    """Compute raw accuracy per category from BFCL score JSONL files.

    BFCL `*_score.json` files are JSONL: line 1 is a header
    `{accuracy, correct_count, total_count}` and remaining lines are failure /
    error diagnostics only (successful entries are not listed). Counts come
    from the header; failure rows are diagnostics only. Bad/missing headers
    fail closed. Reports raw (micro) category accuracy only; explicitly flags
    that the official weighted Overall is NOT computed here.
    """
    score_root = Path(score_dir)
    if not score_root.is_dir():
        raise ValueError(f"BFCL score_dir not found: {score_root}")
    paths = sorted(score_root.rglob("*_score.json"))
    if not paths:
        raise ValueError(f"no BFCL *_score.json files found in {score_root}")
    by_cat = {}
    for path in paths:
        category, record = _parse_score_file(path)
        if category in by_cat:
            raise ValueError(
                f"duplicate BFCL score files for category {category!r}: "
                f"{by_cat[category]['score_file']} and {path}"
            )
        by_cat[category] = record
    expected = None
    if expected_categories is not None:
        expected = _require_str_list(list(expected_categories), "expected_categories")
        missing_categories = [cat for cat in expected if cat not in by_cat]
        if missing_categories:
            raise ValueError(
                f"BFCL score files missing expected categories: {missing_categories}"
            )
        unexpected_categories = sorted(cat for cat in by_cat if cat not in expected)
    else:
        missing_categories = []
        unexpected_categories = []
    total_ok = sum(record["correct"] for record in by_cat.values())
    total_n = sum(record["total"] for record in by_cat.values())
    groups = {}
    for group, cats in GROUP_MAP.items():
        c = sum(by_cat.get(cat, {}).get("correct", 0) for cat in cats)
        t = sum(by_cat.get(cat, {}).get("total", 0) for cat in cats)
        groups[group] = {"correct": c, "total": t, "raw_accuracy": (c / t) if t else None}
    summary = {
        "categories": by_cat,
        "groups": groups,
        "raw_micro_accuracy_20_categories": (total_ok / total_n) if total_n else None,
        "n_categories": len(by_cat),
        "expected_categories": expected,
        "missing_categories": missing_categories,
        "unexpected_categories": unexpected_categories,
        "weighted_overall_computed": False,
        "groups_descriptive_only": True,
        "groups_note": (
            "Groups are descriptive raw micro views only; hallucination overlaps "
            "live/non_live categories and the official BFCL v4 weighted Overall "
            "is NOT computed."
        ),
        "summary_format": "bfcl_v4_score_header_v1",
        "note": (
            "Raw accuracy over the included offline BFCL v4 categories only, "
            "parsed from BFCL score-file header {accuracy, correct_count, "
            "total_count}. This is NOT the official weighted Overall (official "
            "Overall = Agentic 40% + Multi-Turn 30% + Live 10% + Non-Live 10% + "
            "Hallucination 10%; Web Search and format sensitivity are excluded)."
        ),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return summary


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _detect_bfcl_version():
    for dist in ("bfcl-eval", "bfcl_eval", "bfcl"):
        try:
            from importlib.metadata import version

            return version(dist), f"importlib.metadata:{dist}"
        except Exception:
            continue
    lock_path = Path(__file__).resolve().parents[1] / "environment.lock"
    if lock_path.is_file():
        try:
            text = lock_path.read_text(encoding="utf-8")
            match = re.search(r'^\s*bfcl_eval\s*=\s*"([^"]+)"', text, re.MULTILINE)
            if match:
                return match.group(1), "environment.lock"
        except OSError:
            pass
    return None, "unavailable"


def _resolve_bfcl_bin(bfcl_bin):
    resolved = shutil.which(bfcl_bin)
    if resolved:
        return resolved
    path = Path(bfcl_bin)
    if path.exists():
        return str(path.resolve())
    return bfcl_bin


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
    if args.run_idx < 1:
        raise SystemExit("--run-idx must be >= 1")
    cfg = _load_config(args.config)
    if args.model is None:
        args.model = cfg["model"]
    if not isinstance(args.model, str) or not args.model.strip():
        raise SystemExit("--model must be non-empty")
    if args.categories is None:
        effective_categories = list(cfg["categories"])
    else:
        effective_categories = [
            item.strip() for item in str(args.categories).split(",") if item.strip()
        ]
    if not effective_categories:
        raise SystemExit("categories must be non-empty")
    if len(set(effective_categories)) != len(effective_categories):
        raise SystemExit(f"duplicate categories: {effective_categories}")
    overlap = sorted(set(effective_categories) & set(cfg["excluded"]))
    if overlap:
        raise SystemExit(f"categories overlap excluded: {overlap}")
    args.categories = ",".join(effective_categories)

    run_dir = os.path.join(args.run_root, f"run{args.run_idx}")
    result_dir = os.path.join(run_dir, "results")
    score_dir = os.path.join(run_dir, "scores")
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(score_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    manifest_path = os.path.join(run_dir, "run_manifest.json")

    env = dict(os.environ)
    env["LOCAL_SERVER_ENDPOINT"] = args.server_host
    env["LOCAL_SERVER_PORT"] = str(args.server_port)

    gen_log = os.path.join(args.log_dir, f"bfcl_run{args.run_idx}_gen.log")
    eval_log = os.path.join(args.log_dir, f"bfcl_run{args.run_idx}_eval.log")
    generate_args = [
        args.bfcl_bin, "generate",
        "--model", args.model,
        "--backend", "vllm",
        "--skip-server-setup",
        "--local-model-path", args.local_model_path,
        "--test-category", args.categories,
        "--result-dir", result_dir,
        "--num-threads", str(args.num_threads),
        "--temperature", str(cfg["temperature"]),
    ]
    evaluate_args = [
        args.bfcl_bin, "evaluate",
        "--model", args.model,
        "--test-category", args.categories,
        "--result-dir", result_dir,
        "--score-dir", score_dir,
    ]

    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0 = time.perf_counter()
    rc = 0
    commands = []
    summary_path = None
    error_info = None
    try:
        if not args.evaluate_only:
            rc_gen, record = run_command(generate_args, env, gen_log)
            commands.append(record)
            rc |= rc_gen
        if not args.generate_only and rc == 0:
            rc_eval, record = run_command(evaluate_args, env, eval_log)
            commands.append(record)
            rc |= rc_eval
        if rc == 0 and not args.generate_only:
            summary_path = os.path.join(run_dir, "summary_scores.json")
            summarize_scores(
                score_dir,
                summary_path,
                expected_categories=effective_categories,
            )
    except Exception as exc:  # noqa: BLE001
        error_info = f"{type(exc).__name__}: {exc}"
        rc = rc or 1
        print(f"ERROR: {error_info}", file=sys.stderr, flush=True)

    bfcl_version, bfcl_version_source = _detect_bfcl_version()
    manifest = {
        "run_idx": args.run_idx,
        "stage": "manual",
        "run_dir": str(Path(run_dir).resolve()),
        "result_dir": str(Path(result_dir).resolve()),
        "score_dir": str(Path(score_dir).resolve()),
        "log_dir": str(Path(args.log_dir).resolve()),
        "config_path": cfg.get("_config_path"),
        "config_sha256": cfg.get("_config_sha256"),
        "resolved_config": _public_config(cfg),
        "effective_categories": effective_categories,
        "excluded": list(cfg["excluded"]),
        "model": args.model,
        "local_model_path": args.local_model_path,
        "server_host": args.server_host,
        "server_port": args.server_port,
        "num_threads": args.num_threads,
        "bfcl_bin": args.bfcl_bin,
        "bfcl_bin_resolved": _resolve_bfcl_bin(args.bfcl_bin),
        "bfcl_version": bfcl_version,
        "bfcl_version_source": bfcl_version_source,
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "argv": list(sys.argv),
        "generate_only": bool(args.generate_only),
        "evaluate_only": bool(args.evaluate_only),
        "commands": commands,
        "rc": int(rc),
        "error": error_info,
        "summary_scores_path": summary_path,
        "summary_scores_sha256": (
            sha256_file(summary_path)
            if summary_path is not None and Path(summary_path).is_file()
            else None
        ),
        "declared_registry_contract": {
            "handler": cfg["handler"],
            "handler_matches_expected": cfg["handler"] == "QwenFCHandler",
            "endpoint": cfg["endpoint"],
            "endpoint_matches_expected": cfg["endpoint"] == "/v1/completions",
            "tool_call_parser": None,
            "handler_selection": "bfcl_model_registry",
            "endpoint_selection": "handler_implementation",
            "passed_generate_flags": list(DECLARED_PASSED_GENERATE_FLAGS),
        },
        "external_server_contracts": {
            "vllm_max_model_len": cfg["max_model_len"],
            "enforced_by": "external_vllm_server_startup",
            "verified": False,
            "note": (
                "bfcl generate CLI has no --max-model-len option; --skip-server-setup "
                "assumes an external vLLM server launched with max_model_len >= configured value"
            ),
        },
        "repeats": copy.deepcopy(cfg["repeats"]),
        "seed_control": {
            "status": "unavailable_via_bfcl_cli",
            "note": (
                "bfcl generate CLI has no seed option; run_idx isolation is manual; "
                "fixed-seed evaluation requires external server/request control (pending decision)"
            ),
        },
        "env_override_risk": {
            "bfcl_project_root": os.environ.get("BFCL_PROJECT_ROOT"),
            "note": (
                "BFCL CLI calls load_dotenv(..., override=True) and may override "
                "LOCAL_SERVER_ENDPOINT/LOCAL_SERVER_PORT from BFCL_PROJECT_ROOT/.env"
            ),
        },
        "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")

    print(f"run{args.run_idx}: result_dir={result_dir} score_dir={score_dir} rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
