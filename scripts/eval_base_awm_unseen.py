#!/usr/bin/env python3
"""Standalone AWM-Unseen (POOL-AWM-UNSEEN-250) Avg@4 evaluator.

Protocol comes from configs/eval/awm_unseen.yaml (CLI flags override):
80 envs / 250 tasks, fixed T=0.6, 4 frozen seeds (2026-2029), turn/response
budgets aligned with training (max_turns=20 upper bound, per-turn max_tokens=512,
shared trajectory container max_response_tokens=16384 counting BOTH assistant
completions and tool observations, max_context=24576).
Headline is task-weighted Avg@4 = sum(r_task)/sum(rows) with an 80-env
cluster ratio bootstrap (B=10,000); env-equal-weighted mean is diagnostic only.
The eval r_task scale remains binary 0/1 (complete -> 1.0, otherwise 0.0;
infra rows are stored as r_task=0.0 with is_infra_error=true) and strict /
valid_only headline semantics are unchanged.  Training reward scale decisions
remain pending separately.

Drives the frozen OpenEnv (commit be4c71432b20570e2748c1c940ab942850a5ee60)
AWMEnvironment in-process against a standalone vLLM 0.35.0 /v1/completions
server.  Valid tool calls use native Qwen3/Hermes messages: structured
assistant tool_calls with cleaned content and raw role="tool" observations
(the template wraps <tool_response> once).  Protocol errors (parse errors,
unmatched/unclosed <tool_call> tags, or more calls than max_parallel_calls)
follow M7b Option A: execute no tools, never use malformed text as final
answer, and verify with the actual final_text (may be empty) as a normal
non-infra failure.  Budget-exhausted tool turns keep assistant evidence
without executing tools; per-turn max_tokens=512 semantics are unchanged.
The vLLM server's max_model_len is an external startup contract; this client
only enforces its configured max_context check.  All product config fields
(pool/csv/csv_sha256/seeds/avg_at_n/bootstrap.estimator) are read from
configs/eval/awm_unseen.yaml.

Usage (inside Colab, openenv venv):
  python eval_base_awm_unseen.py \
    --config configs/eval/awm_unseen.yaml \
    --out-dir /content/awm_runs/base_avg4 \
    --server http://127.0.0.1:8000
"""

import argparse
import copy
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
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
    TOOL_CALL_RE,
    canonicalize_qwen3_messages,
    clean_assistant_content,
    make_openai_tool_schema,
    parse_hermes_tool_calls,
)
from gate5b.stats import (  # noqa: E402
    cluster_ratio_bootstrap,
    paired_cluster_ratio_bootstrap,
)
from gate5b.tool_env import (  # noqa: E402
    install_openenv_port_guard,
    truncate_obs_text,
)

_SCENARIO_TOOLSET_LOCK = threading.Lock()
_SCENARIO_TOOLSETS: dict[str, tuple[str, ...]] = {}

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "eval" / "awm_unseen.yaml"
EXPECTED_CSV_SHA256 = "546c4634111a89181b02169341431c0e6d55e67eafd4510d40f3380f1b4f9cf8"
BOOTSTRAP_ESTIMATOR = "cluster_ratio_task_weighted"
SEED_FORMULA = "seed_id * 1_000_003 + row"
METRIC_SCALE = "binary_0_1"
DEFAULT_BOOTSTRAP = {"n_boot": 10000, "seed": 2026, "estimator": BOOTSTRAP_ESTIMATOR}
DEFAULT_CONFIG = {
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "pool": "POOL-AWM-UNSEEN-250",
    "csv": "data/frozen/awm_unseen_250.csv",
    "csv_sha256": EXPECTED_CSV_SHA256,
    "seeds": [2026, 2027, 2028, 2029],
    "avg_at_n": 4,
    "temperature": 0.6,
    "top_p": 1.0,
    "top_k": 63,
    "max_turns": 20,
    "max_tokens": 512,
    "max_parallel_calls": 1,
    "max_response_tokens": 16384,
    "max_context": 24576,
    "concurrency": 24,
    "apply_chat_template_kwargs": {},
    "bootstrap": dict(DEFAULT_BOOTSTRAP),
}
CONFIG_FIELDS = tuple(DEFAULT_CONFIG.keys())
MAX_MODEL_LEN_EXTERNAL_NOTE = (
    "vLLM server max_model_len is an external startup contract; this script "
    "only enforces client max_context and does not receive a max_model_len flag"
)

class EvalConfigError(ValueError):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_str(value, name):
    if not isinstance(value, str) or not value.strip():
        raise EvalConfigError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _require_int(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvalConfigError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise EvalConfigError(f"{name} must be >= {minimum}, got {value!r}")
    return int(value)


def _require_number(value, name, minimum=None, strict_min=False, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvalConfigError(f"{name} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise EvalConfigError(f"{name} must be finite, got {value!r}")
    if minimum is not None:
        if number < minimum or (strict_min and number == minimum):
            op = ">" if strict_min else ">="
            raise EvalConfigError(f"{name} must be {op} {minimum}, got {value!r}")
    if maximum is not None and number > maximum:
        raise EvalConfigError(f"{name} must be <= {maximum}, got {value!r}")
    return number


def _validate_sha256(value, name):
    text = _require_str(value, name)
    if not re.fullmatch(r"[0-9a-fA-F]{64}", text):
        raise EvalConfigError(f"{name} must be a 64-char hex SHA256, got {value!r}")
    return text.lower()


def _validate_seeds(value):
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)) or not value:
        raise EvalConfigError(f"seeds must be a non-empty integer list, got {value!r}")
    seeds = [_require_int(item, "seeds entry") for item in value]
    if len(set(seeds)) != len(seeds):
        raise EvalConfigError(f"seeds must be unique, got {value!r}")
    return seeds


def _validate_bootstrap(value):
    if not isinstance(value, dict):
        raise EvalConfigError(f"bootstrap must be a mapping, got {value!r}")
    n_boot = _require_int(value.get("n_boot"), "bootstrap.n_boot", 1)
    seed = _require_int(value.get("seed"), "bootstrap.seed")
    estimator = _require_str(value.get("estimator"), "bootstrap.estimator")
    if estimator != BOOTSTRAP_ESTIMATOR:
        raise EvalConfigError(
            f"bootstrap.estimator must be {BOOTSTRAP_ESTIMATOR!r}, got {estimator!r}"
        )
    return {"n_boot": n_boot, "seed": seed, "estimator": estimator}


def _validate_chat_template_kwargs(value):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise EvalConfigError(
            f"apply_chat_template_kwargs must be a mapping, got {type(value).__name__}"
        )
    return copy.deepcopy(value)


def _validate_config(cfg):
    if not isinstance(cfg, dict):
        raise EvalConfigError(f"eval config must be a mapping, got {type(cfg).__name__}")
    out = {
        "model": _require_str(cfg.get("model"), "model"),
        "pool": _require_str(cfg.get("pool"), "pool"),
        "csv": _require_str(cfg.get("csv"), "csv"),
        "csv_sha256": _validate_sha256(cfg.get("csv_sha256"), "csv_sha256"),
        "seeds": _validate_seeds(cfg.get("seeds")),
        "avg_at_n": _require_int(cfg.get("avg_at_n"), "avg_at_n", 1),
        "temperature": _require_number(cfg.get("temperature"), "temperature", minimum=0.0),
        "top_p": _require_number(
            cfg.get("top_p"), "top_p", minimum=0.0, strict_min=True, maximum=1.0
        ),
        "top_k": _require_int(cfg.get("top_k"), "top_k", 1),
        "max_turns": _require_int(cfg.get("max_turns"), "max_turns", 1),
        "max_tokens": _require_int(cfg.get("max_tokens"), "max_tokens", 1),
        "max_parallel_calls": _require_int(
            cfg.get("max_parallel_calls"), "max_parallel_calls", 1
        ),
        "max_response_tokens": _require_int(
            cfg.get("max_response_tokens"), "max_response_tokens", 1
        ),
        "max_context": _require_int(cfg.get("max_context"), "max_context", 1),
        "concurrency": _require_int(cfg.get("concurrency"), "concurrency", 1),
        "apply_chat_template_kwargs": _validate_chat_template_kwargs(
            cfg.get("apply_chat_template_kwargs")
        ),
        "bootstrap": _validate_bootstrap(cfg.get("bootstrap")),
    }
    return out


def _load_eval_defaults(config_path=None):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    explicit = config_path is not None
    candidates = (
        [Path(config_path)]
        if explicit
        else [DEFAULT_CONFIG_PATH, Path.cwd() / "configs" / "eval" / "awm_unseen.yaml"]
    )
    loaded_path = None
    for cand in candidates:
        if cand.is_file():
            loaded_path = cand
            break
    if loaded_path is None:
        if explicit:
            raise FileNotFoundError(f"eval config not found: {config_path}")
        validated = _validate_config(cfg)
        validated["_config_path"] = None
        validated["_config_sha256"] = None
        return validated
    try:
        import yaml

        loaded = yaml.safe_load(loaded_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise EvalConfigError(
            f"failed to read/parse eval config {loaded_path}: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(loaded, dict):
        raise EvalConfigError(
            f"eval config {loaded_path} must be a YAML mapping, got {type(loaded).__name__}"
        )
    for key in CONFIG_FIELDS:
        if key == "bootstrap":
            continue
        if key in loaded:
            cfg[key] = loaded[key]
    if "bootstrap" in loaded:
        raw_bootstrap = loaded["bootstrap"]
        if not isinstance(raw_bootstrap, dict):
            raise EvalConfigError(
                f"bootstrap in {loaded_path} must be a mapping, got {raw_bootstrap!r}"
            )
        merged_bootstrap = dict(cfg["bootstrap"])
        merged_bootstrap.update(raw_bootstrap)
        cfg["bootstrap"] = merged_bootstrap
    validated = _validate_config(cfg)
    validated["_config_path"] = str(loaded_path.resolve())
    validated["_config_sha256"] = sha256_file(loaded_path)
    return validated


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


def _load_reward_helpers():
    """Import shared gate5b.reward classifiers; fail closed with a clear error."""
    try:
        from gate5b.reward import (
            INFRA_REWARD_TYPES,
            INFRA_VERIFIER_REWARD_TYPES,
            classify_tool_error,
            classify_verify_dump,
            parse_verify_outcome,
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "failed to import gate5b.reward classification helpers "
            f"(ensure repo src is on sys.path): {type(exc).__name__}: {exc}"
        ) from exc
    if not callable(classify_verify_dump):
        raise RuntimeError("gate5b.reward.classify_verify_dump is unavailable")
    return {
        "infra_verifier_types": frozenset(INFRA_VERIFIER_REWARD_TYPES),
        "infra_reward_types": frozenset(INFRA_REWARD_TYPES),
        "classify_tool_error": classify_tool_error,
        "classify_verify_dump": classify_verify_dump,
        "parse_verify_outcome": parse_verify_outcome,
        "import_error": None,
    }


def _obs_to_dump(ver):
    dump = {}
    if isinstance(ver, dict):
        dump.update(ver)
    else:
        if hasattr(ver, "model_dump"):
            try:
                model_dump = ver.model_dump(exclude_none=True)
                if isinstance(model_dump, dict):
                    dump.update(model_dump)
            except Exception:
                pass
        for attr in (
            "result",
            "error",
            "reward_type",
            "reward",
            "tools",
            "verify_result",
            "verify_dump",
            "success",
            "http_status",
            "execution_status",
            "is_infra_5xx",
            "verify_passed",
            "r_task",
            "final_answer",
            "had_hallucinated_tool",
            "error_message",
            "judge_error",
        ):
            try:
                value = getattr(ver, attr, None)
            except Exception:
                value = None
            if value is not None and attr not in dump:
                dump[attr] = value
    for key in ("verify_result", "verify_dump"):
        nested = dump.get(key)
        if nested is not None and not isinstance(nested, dict) and hasattr(nested, "model_dump"):
            try:
                nested_dump = nested.model_dump(exclude_none=True)
                if isinstance(nested_dump, dict):
                    dump[key] = nested_dump
            except Exception:
                pass
    return dump


def _collect_nested_values(obj, key, depth=0):
    values = []
    if depth > 4:
        return values
    if isinstance(obj, dict):
        if key in obj and obj[key] is not None:
            values.append(obj[key])
        for nested_key in ("verify_result", "verify_dump", "result", "error"):
            if nested_key in obj and isinstance(obj[nested_key], (dict, list)):
                values.extend(_collect_nested_values(obj[nested_key], key, depth + 1))
    elif isinstance(obj, list):
        for item in obj:
            values.extend(_collect_nested_values(item, key, depth + 1))
    return values


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _classify_verify_observation(ver, helpers):
    dump = _obs_to_dump(ver)
    raw_reward_type = dump.get("reward_type")
    reward_type = (
        str(raw_reward_type).strip()
        if raw_reward_type is not None and str(raw_reward_type).strip()
        else None
    )
    classify_dump = helpers.get("classify_verify_dump") if isinstance(helpers, dict) else None
    if not callable(classify_dump):
        raise RuntimeError(
            "classify_verify_dump is unavailable; refusing fallback verify classification"
        )
    classified = {}
    infra_reasons = []
    try:
        result = classify_dump(dump, dump.get("verify_passed"), verifier_mode="code")
        if isinstance(result, dict):
            classified = result
    except Exception as exc:  # noqa: BLE001
        classified = {}
        infra_reasons.append(f"verify_parser_error:{type(exc).__name__}")
    if not classified:
        infra_reasons.append("verify_parser_failed")
    else:
        if classified.get("is_infra_5xx"):
            infra_reasons.append(
                str(classified.get("failure_reason") or "classify_verify_dump.is_infra_5xx")
            )
        if classified.get("verifier_error"):
            infra_reasons.append("classify_verify_dump.verifier_error")
        if reward_type is None and classified.get("reward_type"):
            reward_type = str(classified.get("reward_type")).strip() or None

    explicit_r_task_values = _collect_nested_values(dump, "r_task")
    if any(not _is_finite_number(value) for value in explicit_r_task_values):
        infra_reasons.append("malformed_r_task")
    reward_value = dump.get("reward")
    if reward_value is not None and not _is_finite_number(reward_value):
        infra_reasons.append("malformed_reward")

    verify_result = dump.get("verify_result")
    return {
        "dump": dump,
        "reward_type": reward_type,
        "reward": reward_value,
        "verify_result": verify_result if isinstance(verify_result, dict) else None,
        "infra": bool(infra_reasons),
        "infra_reasons": infra_reasons,
        "explicit_r_task_values": explicit_r_task_values,
        "passed": classified.get("passed") if classified else None,
        "classified": classified,
        "parsed": classified,
    }


def _classify_tool_observation(obs, payload, helpers):
    info = {}
    error_msg = ""
    for source in (obs, payload):
        if isinstance(source, dict):
            for key in (
                "http_status",
                "reward_type",
                "is_infra_exception",
                "is_infra_5xx",
                "error_type",
            ):
                if key in source and source[key] is not None and key not in info:
                    info[key] = source[key]
            if not error_msg:
                for key in ("error_msg", "error_message", "error"):
                    value = source.get(key)
                    if value not in (None, ""):
                        error_msg = str(value)
                        break
        else:
            for attr in (
                "http_status",
                "reward_type",
                "is_infra_exception",
                "is_infra_5xx",
                "error_type",
            ):
                try:
                    value = getattr(source, attr, None)
                except Exception:
                    value = None
                if value is not None and attr not in info:
                    info[attr] = value
            if not error_msg:
                for attr in ("error_msg", "error_message", "error"):
                    try:
                        value = getattr(source, attr, None)
                    except Exception:
                        value = None
                    if value not in (None, ""):
                        error_msg = str(value)
                        break
    http_status = info.get("http_status")
    reward_type = info.get("reward_type")
    is_infra_exception = bool(info.get("is_infra_exception") or info.get("is_infra_5xx"))
    classify_tool_error = helpers.get("classify_tool_error")
    if classify_tool_error is not None:
        try:
            norm_type, is_infra = classify_tool_error(
                http_status=http_status,
                reward_type=str(reward_type or ""),
                is_infra_exception=is_infra_exception,
                error_msg=error_msg,
            )
            if is_infra:
                return True, f"tool_infra:{norm_type}"
            return False, None
        except Exception:
            pass
    infra_types = set(helpers.get("infra_verifier_types") or ()) | set(
        helpers.get("infra_reward_types") or ()
    )
    rt_low = str(reward_type or "").strip().lower()
    status_int = None
    if http_status is not None and not isinstance(http_status, bool):
        try:
            status_int = int(http_status)
        except (TypeError, ValueError):
            status_int = None
    if is_infra_exception or rt_low in infra_types or status_int in (502, 503, 504):
        return True, "tool_infra"
    return False, None


def _apply_verify_outcome(rec, verify_info):
    """Apply unified parser result + Option A protocol/budget override to a row."""
    rec["verifier_reward_type"] = verify_info.get("reward_type")
    rec["reward_type"] = verify_info.get("reward_type")
    rec["reward"] = verify_info.get("reward")
    verify_result = verify_info.get("verify_result")
    if isinstance(verify_result, dict):
        rec["verify_result"] = {
            "result": verify_result.get("result"),
            "execution_status": verify_result.get("execution_status"),
        }
    if verify_info.get("infra_reasons"):
        rec.setdefault("infra_reasons", []).extend(verify_info["infra_reasons"])
    classified = verify_info.get("classified") or {}
    passed = verify_info.get("passed")
    if verify_info.get("infra"):
        rec["is_infra_error"] = True
        rec["error"] = rec.get("error") or (
            f"verifier_error:{rec.get('reward_type') or 'unrecognized'}"
        )
        rec["r_task"] = 0.0
    elif rec.get("reward_type") is None and not (
        classified.get("recognized") and passed is not None
    ):
        rec["error"] = "verify_returned_no_reward_type"
        rec["is_infra_error"] = True
        rec["r_task"] = 0.0
    else:
        rec["r_task"] = 1.0 if bool(passed) else 0.0
        rec["is_infra_error"] = False
    override_reason = (
        "protocol_error"
        if rec.get("protocol_errors")
        else (
            "budget_truncation"
            if (rec.get("budget_truncation") or rec.get("budget_truncated"))
            else None
        )
    )
    protocol_override = bool(
        rec.get("protocol_errors")
        or rec.get("budget_truncation")
        or rec.get("budget_truncated")
    )
    if protocol_override and not rec.get("is_infra_error"):
        rec["r_task"] = 0.0
        rec["is_infra_error"] = False
        rec["override_reason"] = override_reason
        rec["reward_type"] = f"override:{override_reason}"
    else:
        rec["override_reason"] = None
    rec["scored_pass"] = bool(
        (not rec.get("is_infra_error"))
        and float(rec.get("r_task") or 0.0) > 0.0
    )
    return rec


def _canonical_tool_names(schemas) -> tuple[str, ...]:
    names: list[str] = []
    for schema in schemas or []:
        if not isinstance(schema, dict):
            continue
        fn = schema.get("function") if isinstance(schema.get("function"), dict) else {}
        name = fn.get("name") or schema.get("name") or ""
        if str(name).strip():
            names.append(str(name).strip())
    return tuple(sorted(names))


def _validate_env_reset_identity(task, obs, schemas) -> str | None:
    """Return a mismatch reason for P0-5 TOCTOU validation, else None."""
    num_tools = int(task.get("num_tools") or 0)
    if num_tools > 0 and len(schemas) != num_tools:
        return f"num_tools_mismatch: declared={num_tools} exposed={len(schemas)}"
    expected_task = str(task.get("task") or "").strip()
    obs_task = str(getattr(obs, "task", "") or "").strip()
    if expected_task and obs_task and expected_task != obs_task:
        return "obs_task_mismatch"
    scenario = str(task.get("scenario") or "")
    tool_names = _canonical_tool_names(schemas)
    with _SCENARIO_TOOLSET_LOCK:
        expected_toolset = _SCENARIO_TOOLSETS.get(scenario)
        if expected_toolset is None:
            _SCENARIO_TOOLSETS[scenario] = tool_names
        elif expected_toolset != tool_names:
            return (
                f"scenario_toolset_mismatch: scenario={scenario} "
                f"expected={expected_toolset} got={tool_names}"
            )
    return None


def run_trajectory(task, seed_id, args, loader, tok, client, append_lock, out_path):
    from agent_world_model_env.server.awm_environment import AWMEnvironment
    from openenv.core.env_server.mcp_types import CallToolAction, ListToolsAction

    reward_helpers = _load_reward_helpers()
    max_calls = max(1, int(getattr(args, "max_parallel_calls", 1) or 1))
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
        "protocol_errors": [],
        "parse_errors": [],
        "tool_calls_seen": 0,
        "max_parallel_calls": max_calls,
        "budget_truncated": False,
        "budget_truncation_reason": None,
        "max_turns_reached": False,
        "final_answer": "",
        "reward_type": None,
        "verifier_reward_type": None,
        "override_reason": None,
        "scored_pass": False,
        "reward": None,
        "r_task": 0.0,
        "is_infra_error": False,
        "schema_sig": str(task.get("schema_sig") or ""),
        "port_toctou_retries": 0,
        "error": None,
        "infra_reasons": [],
        "init_prompt_tokens": 0,
        "prompt_tokens_max": 0,
        "output_tokens_total": 0,
        "observation_tokens_total": 0,
        "trajectory_response_tokens": 0,
        "output_token_source_counts": {"usage": 0, "tokenizer_fallback": 0, "char_fallback": 0},
        "wall_sec": None,
    }
    env = AWMEnvironment(data_loader=loader)
    try:
        obs = None
        schemas = None
        while True:
            obs = env.reset(scenario=task["scenario"], task_idx=task["task_idx"])
            if getattr(obs, "error", None):
                rec["error"] = f"reset_error: {obs.error}"
                rec["is_infra_error"] = True
                return rec
            tools = env.step(ListToolsAction()).tools
            schemas = make_openai_tool_schema(tools)
            rec["num_tools_exposed"] = len(schemas)
            mismatch_reason = _validate_env_reset_identity(task, obs, schemas)
            if mismatch_reason is None:
                break
            if int(rec.get("port_toctou_retries", 0)) >= 2:
                rec["error"] = f"port_toctou_mismatch:{mismatch_reason}"
                rec["is_infra_error"] = True
                rec["r_task"] = 0.0
                return rec
            rec["port_toctou_retries"] = int(rec.get("port_toctou_retries", 0)) + 1
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass
            env = AWMEnvironment(data_loader=loader)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": str(obs.task)},
        ]
        template_kwargs = dict(getattr(args, "apply_chat_template_kwargs", {}) or {})
        init_prompt = tok.apply_chat_template(
            canonicalize_qwen3_messages(messages),
            tools=schemas,
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )
        init_prompt_tokens = len(tok.encode(init_prompt, add_special_tokens=False))
        rec["init_prompt_tokens"] = int(init_prompt_tokens)
        rec["prompt_tokens_max"] = int(init_prompt_tokens)
        final_text = ""
        for turn_idx in range(args.max_turns):
            canonical_messages = canonicalize_qwen3_messages(messages)
            prompt = (
                init_prompt
                if turn_idx == 0
                else tok.apply_chat_template(
                    canonical_messages,
                    tools=schemas,
                    tokenize=False,
                    add_generation_prompt=True,
                    **template_kwargs,
                )
            )
            n_prompt = (
                init_prompt_tokens
                if turn_idx == 0
                else len(tok.encode(prompt, add_special_tokens=False))
            )
            rec["prompt_tokens_max"] = max(rec["prompt_tokens_max"], n_prompt)
            used_traj_tokens = max(0, int(n_prompt) - int(init_prompt_tokens))
            rec["trajectory_response_tokens"] = max(
                int(rec["trajectory_response_tokens"]), used_traj_tokens
            )
            remaining_budget = int(args.max_response_tokens) - used_traj_tokens
            if remaining_budget <= 0:
                rec["budget_truncated"] = True
                rec["budget_truncation_reason"] = (
                    rec["budget_truncation_reason"] or "observation_over_budget"
                )
                final_text = ""
                break
            call_max_tokens = min(int(args.max_tokens), remaining_budget)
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
            usage_dict = usage if isinstance(usage, dict) else {}
            raw_completion = usage_dict.get("completion_tokens")
            if (
                isinstance(raw_completion, (int, float))
                and not isinstance(raw_completion, bool)
                and math.isfinite(float(raw_completion))
                and float(raw_completion) >= 0
            ):
                completion_tokens = int(raw_completion)
                token_source = "usage"
            else:
                try:
                    completion_tokens = len(tok.encode(text or "", add_special_tokens=False))
                    token_source = "tokenizer_fallback"
                except Exception:
                    completion_tokens = len(text or "")
                    token_source = "char_fallback"
            rec["output_tokens_total"] += int(completion_tokens)
            after_assistant_traj_tokens = used_traj_tokens + int(completion_tokens)
            rec["trajectory_response_tokens"] = max(
                int(rec["trajectory_response_tokens"]), after_assistant_traj_tokens
            )
            rec["output_token_source_counts"][token_source] = (
                rec["output_token_source_counts"].get(token_source, 0) + 1
            )
            calls, parse_errors = parse_hermes_tool_calls(text)
            raw_open_tags = (text or "").count("<tool_call>")
            raw_close_tags = (text or "").count("</tool_call>")
            matched_blocks = len(TOOL_CALL_RE.findall(text or ""))
            tag_errors = []
            if raw_open_tags != matched_blocks or raw_close_tags != matched_blocks:
                tag_errors.append(
                    "unmatched/unclosed tool_call tags: "
                    f"open={raw_open_tags}, close={raw_close_tags}, matched={matched_blocks}"
                )
            turn_protocol_errors = list(parse_errors) + tag_errors
            if len(calls) > max_calls:
                turn_protocol_errors.append(
                    "too_many_tool_calls: "
                    f"tool_calls_seen={len(calls)} > max_parallel_calls={max_calls}"
                )
            has_intent = bool(calls) or bool(parse_errors) or ("<tool_call>" in (text or ""))
            rec["turns"].append({
                "turn_idx": turn_idx,
                "prompt_tokens": n_prompt,
                "output_tokens": int(completion_tokens),
                "token_source": token_source,
                "finish_reason": finish_reason,
                "has_tool_intent": has_intent,
                "n_calls": len(calls),
                "n_parse_errors": len(parse_errors),
                "tag_errors": list(tag_errors),
                "protocol_errors": list(turn_protocol_errors),
                "protocol_error": bool(turn_protocol_errors),
                "tool_calls_seen": len(calls),
                "text_head": (text or "")[:400],
            })
            if turn_protocol_errors:
                # Option A (aligned with M7b): model protocol failure is a
                # normal non-infra task failure. Execute no tools, never use or
                # pass malformed raw/cleaned text as a final answer, and verify
                # with final_answer="".
                rec["protocol_errors"] = list(turn_protocol_errors)
                rec["parse_errors"] = list(parse_errors) + list(tag_errors)
                rec["tool_calls_seen"] = len(calls)
                rec["n_parse_errors"] += len(parse_errors)
                if text:
                    messages.append({"role": "assistant", "content": text})
                final_text = ""
                break
            if not calls:
                if (
                    after_assistant_traj_tokens >= int(args.max_response_tokens)
                    and str(finish_reason or "").lower() == "length"
                ):
                    rec["turns"][-1]["budget_exhausted"] = True
                    rec["budget_truncated"] = True
                    rec["budget_truncation_reason"] = "assistant_budget_exhausted"
                final_text = text or ""
                break
            selected_calls = list(calls)  # protocol check guarantees len <= max_calls
            budget_exhausted = (
                after_assistant_traj_tokens >= int(args.max_response_tokens)
            )
            if budget_exhausted:
                # Mirror M7a/M7b: keep assistant message/evidence but do not
                # execute tools when shared response budget is already exhausted.
                tool_calls_payload = [
                    {
                        "id": f"call_{turn_idx}_{j}",
                        "type": "function",
                        "function": {
                            "name": tname,
                            "arguments": json.dumps(targs, ensure_ascii=False, sort_keys=True),
                        },
                    }
                    for j, (tname, targs) in enumerate(selected_calls)
                ]
                messages.append({
                    "role": "assistant",
                    "content": clean_assistant_content(text or ""),
                    "tool_calls": tool_calls_payload,
                })
                rec["turns"][-1]["budget_exhausted"] = True
                rec["turns"][-1]["n_tool_calls_executed"] = 0
                rec["budget_truncated"] = True
                rec["budget_truncation_reason"] = "assistant_budget_exhausted"
                final_text = ""
                break
            call_records = []
            for call_idx, (tname, targs) in enumerate(selected_calls):
                call_id = f"call_{turn_idx}_{call_idx}"
                try:
                    res = env.step(CallToolAction(tool_name=tname, arguments=targs))
                    payload = obs_payload(res)
                    is_tool_infra, tool_infra_reason = _classify_tool_observation(
                        res, payload, reward_helpers
                    )
                    if is_tool_infra and not rec["is_infra_error"]:
                        rec["is_infra_error"] = True
                        rec["error"] = rec["error"] or f"tool_infra_error:{tool_infra_reason}"
                    if is_tool_infra:
                        rec["infra_reasons"].append(f"{tool_infra_reason}:{tname}")
                    if isinstance(payload, (dict, list)):
                        payload_str = json.dumps(payload, ensure_ascii=False, default=str)
                    else:
                        payload_str = str(payload)
                    payload_str = truncate_obs_text(payload_str, 1200)
                    rec["n_tool_calls"] += 1
                    call_records.append({
                        "call_id": call_id,
                        "name": tname,
                        "arguments": targs,
                        "content": payload_str,
                    })
                except Exception as e:
                    if not rec["is_infra_error"]:
                        rec["is_infra_error"] = True
                        rec["error"] = (
                            rec["error"]
                            or f"tool_infra_error:exception:{type(e).__name__}:{str(e)[:120]}"
                        )
                    rec["infra_reasons"].append(f"tool_step_exception:{tname}")
                    call_records.append({
                        "call_id": call_id,
                        "name": tname,
                        "arguments": targs,
                        "content": json.dumps({"error": f"tool_exec_error: {str(e)[:150]}"}),
                    })
                    break
            tool_calls_payload = [
                {
                    "id": item["call_id"],
                    "type": "function",
                    "function": {
                        "name": item["name"],
                        "arguments": json.dumps(
                            item["arguments"], ensure_ascii=False, sort_keys=True
                        ),
                    },
                }
                for item in call_records
            ]
            messages.append({
                "role": "assistant",
                "content": clean_assistant_content(text or ""),
                "tool_calls": tool_calls_payload,
            })
            pre_obs_msg_count = len(messages)
            for item in call_records:
                messages.append({
                    "role": "tool",
                    "content": item["content"],
                    "tool_call_id": item["call_id"],
                })
            rec["turns"][-1]["n_tool_calls_executed"] = len(selected_calls)
            final_text = ""
            if rec["is_infra_error"]:
                break
            # Enforce the exact same shared assistant+observation trajectory
            # container as training (awm_agent_loop.py); roll back the tool
            # observation append if it overflows max_response_tokens.
            post_obs_prompt = tok.apply_chat_template(
                canonicalize_qwen3_messages(messages),
                tools=schemas,
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs,
            )
            n_prompt_post = len(tok.encode(post_obs_prompt, add_special_tokens=False))
            post_obs_traj_tokens = max(0, int(n_prompt_post) - int(init_prompt_tokens))
            obs_added = max(0, post_obs_traj_tokens - after_assistant_traj_tokens)
            if post_obs_traj_tokens > int(args.max_response_tokens):
                del messages[pre_obs_msg_count:]
                rec["turns"][-1]["observation_over_budget"] = True
                rec["turns"][-1]["dropped_observation_tokens"] = int(obs_added)
                rec["budget_truncated"] = True
                rec["budget_truncation_reason"] = "observation_over_budget"
                break
            rec["observation_tokens_total"] += int(obs_added)
            rec["trajectory_response_tokens"] = max(
                int(rec["trajectory_response_tokens"]), post_obs_traj_tokens
            )
            rec["prompt_tokens_max"] = max(rec["prompt_tokens_max"], n_prompt_post)
            if turn_idx == args.max_turns - 1:
                rec["max_turns_reached"] = True
                rec["budget_truncation_reason"] = "max_turns_reached"
                break

        rec["n_turns"] = len(rec["turns"])
        if not rec["is_infra_error"]:
            try:
                ver = env.step(CallToolAction(
                    tool_name="verify",
                    arguments={"verifier_mode": "code", "final_answer": final_text},
                ))
                verify_info = _classify_verify_observation(ver, reward_helpers)
                _apply_verify_outcome(rec, verify_info)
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
        if not _is_finite_number(rec.get("r_task")):
            rec["error"] = rec.get("error") or "malformed_r_task"
            rec["is_infra_error"] = True
            rec["r_task"] = 0.0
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


def _load_baseline_env_stats(baseline_dir):
    root = Path(baseline_dir)
    if root.is_dir():
        per_env_path = root / "per_env.json"
    else:
        per_env_path = root
    if not per_env_path.is_file():
        raise FileNotFoundError(f"paired baseline per_env.json not found: {per_env_path}")
    try:
        rows = json.loads(per_env_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise EvalConfigError(
            f"failed to read paired baseline {per_env_path}: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(rows, list):
        raise EvalConfigError(f"paired baseline {per_env_path} must be a JSON list")
    out = {}
    for row in rows:
        if not isinstance(row, dict):
            raise EvalConfigError(f"paired baseline {per_env_path} contains non-mapping row")
        env_id = row.get("env_id") or row.get("scenario")
        if not env_id:
            raise EvalConfigError(f"paired baseline {per_env_path} row missing env_id")
        if "sum_r_task" not in row or "n_rows" not in row:
            raise EvalConfigError(
                f"paired baseline {per_env_path} row for {env_id!r} missing sum_r_task/n_rows; "
                "rerun baseline with current eval script"
            )
        out[str(env_id)] = {"sum": row["sum_r_task"], "count": row["n_rows"]}
    return out


def _git_provenance():
    try:
        from gate5b.telemetry import collect_git_provenance

        return collect_git_provenance(REPO_ROOT)
    except Exception as exc:  # noqa: BLE001
        return {
            "git_head": "UNKNOWN",
            "git_head_short": "UNKNOWN",
            "git_dirty": False,
            "git_error": f"{type(exc).__name__}: {exc}",
        }


def _list_openenv_shm():
    try:
        return sorted(x for x in os.listdir("/dev/shm") if x.startswith("openenv_awm"))
    except OSError:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--csv", default=None)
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
    ap.add_argument("--expected-sha256", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--paired-baseline-dir", default=None)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    cfg = _load_eval_defaults(args.config)
    config_meta = {
        "config_path": cfg.get("_config_path"),
        "config_sha256": cfg.get("_config_sha256"),
    }
    merged = {key: copy.deepcopy(cfg[key]) for key in CONFIG_FIELDS}
    for key in (
        "model",
        "seeds",
        "temperature",
        "top_p",
        "top_k",
        "max_turns",
        "max_tokens",
        "max_parallel_calls",
        "max_response_tokens",
        "max_context",
        "concurrency",
    ):
        cli_value = getattr(args, key)
        if cli_value is not None:
            merged[key] = cli_value
    if args.csv is not None:
        csv_path = Path(args.csv)
        if not csv_path.is_absolute():
            csv_path = Path.cwd() / csv_path
    else:
        csv_path = Path(merged["csv"])
        if not csv_path.is_absolute():
            csv_path = REPO_ROOT / csv_path
    csv_path = csv_path.resolve()
    merged["csv"] = str(csv_path)
    expected_sha_raw = (
        args.expected_sha256 if args.expected_sha256 is not None else merged["csv_sha256"]
    )
    merged["csv_sha256"] = _validate_sha256(expected_sha_raw, "expected_sha256")
    resolved = _validate_config(merged)
    resolved_config = copy.deepcopy(resolved)
    for key in (
        "model",
        "pool",
        "seeds",
        "avg_at_n",
        "temperature",
        "top_p",
        "top_k",
        "max_turns",
        "max_tokens",
        "max_parallel_calls",
        "max_response_tokens",
        "max_context",
        "concurrency",
        "bootstrap",
        "apply_chat_template_kwargs",
    ):
        setattr(args, key, resolved[key])
    args.csv = str(csv_path)
    args.expected_sha256 = resolved["csv_sha256"]
    args.resolved_config = resolved_config
    args.config_path = config_meta["config_path"]
    args.config_sha256 = config_meta["config_sha256"]
    if args.limit_tasks < 0 or args.limit_seeds < 0:
        raise SystemExit("--limit-tasks and --limit-seeds must be >= 0")
    out_dir = Path(args.out_dir)
    run_id = args.run_id or out_dir.resolve().name or "awm_unseen_eval"
    if not args.overwrite and (
        (out_dir / "trajectories.jsonl").exists() or (out_dir / "summary.json").exists()
    ):
        raise SystemExit(
            f"refusing to overwrite existing eval artifacts in {out_dir}; pass --overwrite"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(out_dir / "trajectories.jsonl")
    summary_path = out_dir / "summary.json"

    os.environ["TMPDIR"] = "/dev/shm"
    sys.path.insert(0, os.path.join(args.openenv_dir, "src"))
    sys.path.insert(0, os.path.join(args.openenv_dir, "envs"))

    try:
        openenv_port_guard_installed = bool(install_openenv_port_guard())
    except Exception:  # noqa: BLE001
        openenv_port_guard_installed = False

    from transformers import AutoTokenizer
    from agent_world_model_env.server.data_loader import AWMDataLoader

    try:
        got = sha256_file(args.csv)
    except OSError as exc:
        raise SystemExit(f"failed to read CSV {args.csv}: {exc}") from exc
    if got.lower() != args.expected_sha256.lower():
        raise SystemExit(f"FROZEN CSV SHA256 MISMATCH: {got} != {args.expected_sha256}")
    try:
        with open(args.csv, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except OSError as exc:
        raise SystemExit(f"failed to read CSV {args.csv}: {exc}") from exc
    try:
        all_tasks = [
            {
                "row": i,
                "scenario": r["scenario"],
                "task_idx": int(r["task_idx"]),
                "num_tools": int(r.get("num_tools") or 0),
                "task": r.get("task") or "",
                "schema_sig": r.get("schema_sig") or "",
            }
            for i, r in enumerate(rows)
        ]
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"malformed CSV {args.csv}: {type(exc).__name__}: {exc}") from exc
    tasks = all_tasks[: args.limit_tasks] if args.limit_tasks else all_tasks
    seeds = args.seeds[: args.limit_seeds] if args.limit_seeds else list(args.seeds)
    if not tasks:
        raise SystemExit("no tasks selected for evaluation")
    if not seeds:
        raise SystemExit("no seeds selected for evaluation")
    partial_reasons = []
    if args.limit_tasks:
        partial_reasons.append("limit_tasks")
    if args.limit_seeds:
        partial_reasons.append("limit_seeds")
    if len(tasks) != len(all_tasks):
        partial_reasons.append("tasks_truncated")
    if len(seeds) != len(args.seeds):
        partial_reasons.append("seeds_truncated")
    avg_at_n_matches = len(seeds) == args.avg_at_n
    if not avg_at_n_matches:
        partial_reasons.append("seeds_count_ne_avg_at_n")
    is_partial = bool(partial_reasons)

    with open(out_path, "w", encoding="utf-8"):
        pass

    shm_before = _list_openenv_shm()
    git_prov = _git_provenance()
    manifest = {
        "run_id": run_id,
        "csv": os.path.abspath(args.csv),
        "csv_sha256": got,
        "expected_sha256": args.expected_sha256,
        "pool": args.pool,
        "config_path": args.config_path,
        "config_sha256": args.config_sha256,
        "resolved_config": resolved_config,
        "model": args.model,
        "local_model_path": args.local_model_path,
        "n_tasks": len(tasks),
        "n_envs": len(sorted({t["scenario"] for t in tasks})),
        "task_counts_per_env": {
            sc: sum(1 for t in tasks if t["scenario"] == sc)
            for sc in sorted({t["scenario"] for t in tasks})
        },
        "seeds": seeds,
        "seed_formula": SEED_FORMULA,
        "avg_at_n": args.avg_at_n,
        "n_seeds": len(seeds),
        "avg_at_n_matches_seeds": avg_at_n_matches,
        "is_partial": is_partial,
        "partial_reasons": partial_reasons,
        "limits": {"limit_tasks": args.limit_tasks, "limit_seeds": args.limit_seeds},
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "max_parallel_calls": args.max_parallel_calls,
        "max_response_tokens": args.max_response_tokens,
        "response_budget_includes_obs": True,
        "response_budget_scope": "shared_assistant_plus_observation",
        "max_context": args.max_context,
        "max_model_len_external_contract": MAX_MODEL_LEN_EXTERNAL_NOTE,
        "openenv_port_guard_installed": bool(openenv_port_guard_installed),
        "concurrency": args.concurrency,
        "server": args.server,
        "openenv_dir": args.openenv_dir,
        "awm_data_dir": args.awm_data_dir,
        "overwrite": bool(args.overwrite),
        "paired_baseline_dir": args.paired_baseline_dir,
        "metric_scale": METRIC_SCALE,
        "shm_before": shm_before,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": git_prov.get("git_head"),
        "git_head_short": git_prov.get("git_head_short"),
        "git_dirty": git_prov.get("git_dirty"),
        "git_error": git_prov.get("git_error"),
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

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
                     "n_rows": env_stats[k]["count"],
                     "sum_r_task": env_stats[k]["sum"],
                     "avg_at_4": env_mean_vals[k],
                     "task_weighted_avg": env_stats[k]["sum"] / env_stats[k]["count"]}
                    for k in sorted(env_stats)]

    total_rows = len(results)
    strict_sum = sum(r["r_task"] for r in results)
    valid_rows = [r for r in results if not r["is_infra_error"]]
    avg_strict = strict_sum / max(total_rows, 1)
    avg_valid = (sum(r["r_task"] for r in valid_rows) / len(valid_rows)) if valid_rows else None
    valid_non_protocol_rows = [
        r for r in valid_rows if not r.get("protocol_errors") and not r.get("protocol_error")
    ]
    non_protocol_error_pass_rate = (
        sum(float(r.get("r_task") or 0.0) for r in valid_non_protocol_rows)
        / len(valid_non_protocol_rows)
        if valid_non_protocol_rows
        else None
    )
    protocol_error_count = sum(1 for r in results if r.get("protocol_errors"))
    budget_truncation_count = sum(1 for r in results if r.get("budget_truncated"))
    asst_budget_count = sum(
        1 for r in results if r.get("budget_truncation_reason") == "assistant_budget_exhausted"
    )
    obs_over_budget_count = sum(
        1 for r in results if r.get("budget_truncation_reason") == "observation_over_budget"
    )
    max_turns_reached_count = sum(1 for r in results if r.get("max_turns_reached"))
    max_turns_empty_final_pass_count = sum(
        1
        for r in results
        if r.get("max_turns_reached")
        and not str(r.get("final_answer") or "").strip()
        and bool(r.get("scored_pass"))
    )
    port_toctou_retries_total = sum(
        int(r.get("port_toctou_retries", 0) or 0) for r in results
    )

    def _dist_stats(vals):
        if not vals:
            return {"count": 0, "mean": None, "p50": None, "p90": None, "p95": None, "max": None}
        sv = sorted(vals)
        n = len(sv)
        return {
            "count": n,
            "mean": round(sum(sv) / n, 2),
            "p50": sv[int(0.50 * (n - 1))],
            "p90": sv[int(0.90 * (n - 1))],
            "p95": sv[int(0.95 * (n - 1))],
            "max": sv[-1],
        }

    passed_rows = [r for r in results if float(r.get("r_task") or 0.0) > 0.0]
    tok_budget_90 = int(0.90 * int(args.max_response_tokens))
    truncation_breakdown = {
        "response_budget_includes_obs": True,
        "response_budget_scope": "shared_assistant_plus_observation",
        "assistant_budget_exhausted_count": asst_budget_count,
        "assistant_budget_exhausted_rate": round(asst_budget_count / max(total_rows, 1), 6),
        "observation_over_budget_count": obs_over_budget_count,
        "observation_over_budget_rate": round(obs_over_budget_count / max(total_rows, 1), 6),
        "token_budget_truncated_total": budget_truncation_count,
        "token_budget_truncated_rate": round(budget_truncation_count / max(total_rows, 1), 6),
        "max_turns_reached_count": max_turns_reached_count,
        "max_turns_reached_rate": round(max_turns_reached_count / max(total_rows, 1), 6),
        "max_turns_empty_final_pass_count": max_turns_empty_final_pass_count,
        "port_toctou_retries_total": port_toctou_retries_total,
        "protocol_error_count": protocol_error_count,
        "protocol_error_rate": round(protocol_error_count / max(total_rows, 1), 6),
    }
    length_and_turn_diagnostics = {
        "all_trajectory_response_tokens": _dist_stats(
            [int(r.get("trajectory_response_tokens") or 0) for r in results]
        ),
        "all_assistant_output_tokens": _dist_stats(
            [int(r.get("output_tokens_total") or 0) for r in results]
        ),
        "all_observation_tokens": _dist_stats(
            [int(r.get("observation_tokens_total") or 0) for r in results]
        ),
        "all_turns": _dist_stats([int(r.get("n_turns") or 0) for r in results]),
        "passed_trajectory_response_tokens": _dist_stats(
            [int(r.get("trajectory_response_tokens") or 0) for r in passed_rows]
        ),
        "passed_turns": _dist_stats([int(r.get("n_turns") or 0) for r in passed_rows]),
        "passed_near_token_budget_90pct_count": sum(
            1 for r in passed_rows if int(r.get("trajectory_response_tokens") or 0) >= tok_budget_90
        ),
        "passed_near_max_turns_count": sum(
            1 for r in passed_rows if int(r.get("n_turns") or 0) >= max(1, int(args.max_turns) - 1)
        ),
    }
    manifest["protocol_error_count"] = protocol_error_count
    manifest["budget_truncation_count"] = budget_truncation_count
    manifest["truncation_breakdown"] = truncation_breakdown
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    boot_cfg = args.bootstrap
    n_boot = int(boot_cfg["n_boot"])
    boot_seed = int(boot_cfg["seed"])
    boot_ratio = cluster_ratio_bootstrap(env_stats, n_boot=n_boot, seed=boot_seed)
    boot_env = cluster_equal_weighted_bootstrap(env_mean_vals, n_boot=n_boot, seed=boot_seed)
    paired_result = None
    if args.paired_baseline_dir:
        try:
            baseline_stats = _load_baseline_env_stats(args.paired_baseline_dir)
            paired_result = paired_cluster_ratio_bootstrap(
                env_stats, baseline_stats, n_boot=n_boot, seed=boot_seed
            )
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(
                f"paired cluster bootstrap failed: {type(exc).__name__}: {exc}"
            ) from exc
    per_seed = {}
    for s in seeds:
        vals = [r["r_task"] for r in results if r["seed"] == s]
        per_seed[str(s)] = sum(vals) / max(len(vals), 1)
    no_verifier = sum(1 for r in results if r["reward_type"] == "no_verifier")

    with open(out_dir / "per_seed.jsonl", "w", encoding="utf-8") as f:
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
                "protocol_errors": r.get("protocol_errors", []),
                "parse_errors": r.get("parse_errors", []),
                "tool_calls_seen": r.get("tool_calls_seen", 0),
                "max_parallel_calls": r.get("max_parallel_calls", args.max_parallel_calls),
                "budget_truncated": bool(r.get("budget_truncated", False)),
                "budget_truncation_reason": r.get("budget_truncation_reason"),
                "max_turns_reached": bool(r.get("max_turns_reached", False)),
                "trajectory_response_tokens": int(r.get("trajectory_response_tokens", 0)),
                "output_tokens_total": int(r.get("output_tokens_total", 0)),
                "observation_tokens_total": int(r.get("observation_tokens_total", 0)),
                "reward_type": r.get("reward_type"),
                "error": r.get("error"),
            }, ensure_ascii=False) + "\n")

    shm_after = _list_openenv_shm()
    shm_diff = sorted(set(shm_after) - set(shm_before))
    token_source_totals = {}
    for r in results:
        for source, count in (r.get("output_token_source_counts") or {}).items():
            token_source_totals[source] = token_source_totals.get(source, 0) + int(count)
    summary = {
        "run_id": run_id,
        "pool": args.pool,
        "csv_sha256": got,
        "expected_sha256": args.expected_sha256,
        "config_path": args.config_path,
        "config_sha256": args.config_sha256,
        "resolved_config": resolved_config,
        "metric_scale": METRIC_SCALE,
        "is_partial": is_partial,
        "partial_reasons": partial_reasons,
        "limits": {"limit_tasks": args.limit_tasks, "limit_seeds": args.limit_seeds},
        "avg_at_n": args.avg_at_n,
        "n_seeds": len(seeds),
        "avg_at_n_matches_seeds": avg_at_n_matches,
        "seed_formula": SEED_FORMULA,
        "n_tasks": len(tasks),
        "n_envs": len(env_stats),
        "n_trajectories": total_rows,
        "n_errors": sum(1 for r in results if r.get("error")),
        "n_infra_errors": n_infra,
        "infra_error_rate": n_infra / max(total_rows, 1),
        "infra_rate": n_infra / max(total_rows, 1),
        "protocol_error_count": protocol_error_count,
        "budget_truncation_count": budget_truncation_count,
        "max_turns_empty_final_pass_count": max_turns_empty_final_pass_count,
        "port_toctou_retries_total": port_toctou_retries_total,
        "response_budget_includes_obs": True,
        "response_budget_scope": "shared_assistant_plus_observation",
        "truncation_breakdown": truncation_breakdown,
        "length_and_turn_diagnostics": length_and_turn_diagnostics,
        "output_token_source_counts": token_source_totals,
        "n_no_verifier": no_verifier,
        "avg_at_4": avg_strict,
        "avg_at_4_strict": avg_strict,
        "avg_at_4_valid_only": avg_valid,
        "n_rows_valid_only": len(valid_rows),
        "n_non_protocol_error_rows": len(valid_non_protocol_rows),
        "non_protocol_error_pass_rate": non_protocol_error_pass_rate,
        "env_equal_weighted_avg4": boot_env["point"] if boot_env else None,
        "peak_avg_at_4": avg_strict,
        "final_avg_at_4": avg_strict,
        "per_seed_avg": per_seed,
        "cluster_bootstrap_task_weighted": boot_ratio,
        "cluster_bootstrap_env_equal_weighted": boot_env,
        "headline_estimator": "task-weighted Avg@4 (sum r_task / sum rows), cluster ratio bootstrap",
        "max_model_len_external_contract": MAX_MODEL_LEN_EXTERNAL_NOTE,
        "paired_baseline_dir": args.paired_baseline_dir,
        "paired_cluster_ratio_bootstrap": paired_result,
        "dev_shm_before": shm_before,
        "dev_shm_after": shm_after,
        "dev_shm_diff": shm_diff,
        "dev_shm_leak": len(shm_diff),
        "wall_sec": round(wall, 1),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": manifest,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(out_dir / "per_task.json", "w", encoding="utf-8") as f:
        json.dump(task_rows, f, ensure_ascii=False, indent=2)
    with open(out_dir / "per_env.json", "w", encoding="utf-8") as f:
        json.dump(per_env_rows, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in [
        "n_tasks", "n_envs", "n_trajectories", "n_infra_errors", "infra_error_rate",
        "avg_at_4", "avg_at_4_strict", "avg_at_4_valid_only", "env_equal_weighted_avg4",
        "per_seed_avg", "cluster_bootstrap_task_weighted", "truncation_breakdown",
        "length_and_turn_diagnostics", "dev_shm_leak", "wall_sec"]},
        indent=2))
    with open(out_dir / "DONE", "w", encoding="utf-8") as f:
        f.write("ok\n")
    if shm_diff:
        raise SystemExit(f"DEV_SHM LEAK: {shm_diff}")


if __name__ == "__main__":
    main()
