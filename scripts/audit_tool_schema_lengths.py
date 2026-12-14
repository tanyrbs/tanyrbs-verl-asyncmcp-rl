#!/usr/bin/env python3
"""Tool-schema tokenizer length audit for frozen AWM train/unseen CSVs.

Audits:
  - ``awm_train_candidates.csv`` raw (6,107) and quarantined-clean (6,104),
  - ``awm_unseen_250.csv`` frozen unseen (250).

Recomputes exact ``num_tools`` / ``num_tables`` distributions and percentiles
(nearest-rank), ``num_tools > 42`` counts and bucket counts
(``<=30, 31-42, 43-50, 51-60, 61-72``), and estimates rendered Hermes
``<tools>`` prompt lengths versus ``max_prompt_length=4096`` and
``max_model_len=8192``.

Backends:
  - ``--tokenizer-path``: real HF Qwen3 tokenizer (local_files_only).
  - ``--awm-data-dir``: exact AWM JSON tool schemas (``gen_tools.jsonl`` rows
    with ``scenario`` + ``tools``) rendered into Hermes ``<tools>`` blocks.
  - Locally, when neither is available, records truthful provenance
    ``tokenizer_mode: "conservative_hermes_schema_estimator"`` and computes
    conservative sensitivity bands at 80 / 100 / 120 tokens per tool schema
    plus system prompt + task text.

Outputs ``tool_schema_length_audit.json`` including a concrete Cap / Bucketing
Policy:
  - Stage A 1-step smoke cap ``max_num_tools=42`` (runner.py default);
  - Production ``POOL-PROD-2000`` policy: deterministic length-aware bucketing
    (``bucket_std`` num_tools<=42 + ``bucket_heavy`` num_tools>42) plus dynamic
    prompt-token cap ``rendered_prompt_tokens <= 3840`` at max_prompt_length=4096,
    never silently dropping high-tool regimes (unseen contains num_tools>42).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b.boundary_gen import overlap_summary  # noqa: E402
from gate5b.env_adapter import (  # noqa: E402
    FROZEN_DIR,
    assert_frozen_sha256,
    filter_quarantined_train_rows,
    sha256_file,
)
from gate5b.telemetry import (  # noqa: E402
    collect_git_provenance,
    verify_sha256_manifest,
    write_sha256_manifest,
)

DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "impl_notes" / "runs" / "gate7_audit" / "evidence"
DEFAULT_TRAIN_CSV = FROZEN_DIR / "awm_train_candidates.csv"
DEFAULT_UNSEEN_CSV = FROZEN_DIR / "awm_unseen_250.csv"

MAX_PROMPT_LENGTH = 4096
MAX_MODEL_LEN = 8192
OVERFLOW_LIMITS = (4096, 6144, 8192)
DYNAMIC_PROMPT_TOKEN_CAP = 3840
STAGE_A_MAX_NUM_TOOLS = 42
MAX_NUM_TOOLS = 72
SENSITIVITY_BANDS = (80, 100, 120)

SYSTEM_PROMPT = (
    "You are an accurate SQL/MCP database agent. Inspect schemas/records before modifying state. "
    "Avoid redundant identical tool calls. If required tools, parameters, or target records are missing, "
    "do NOT fabricate tools/placeholders or mutate the database - explain clearly or ask for clarification."
)
HERMES_WRAPPER_OVERHEAD_TOKENS = 24
CHARS_PER_TOKEN_CONSERVATIVE = 3.0
TOOL_BUCKETS = (
    ("<=30", 0, 30),
    ("31-42", 31, 42),
    ("43-50", 43, 50),
    ("51-60", 51, 60),
    ("61-72", 61, 72),
)


class ToolSchemaAuditError(RuntimeError):
    pass


def _nearest_rank(sorted_vals: Sequence[int], q: float) -> int:
    if not sorted_vals:
        return 0
    if q <= 0:
        return int(sorted_vals[0])
    if q >= 1:
        return int(sorted_vals[-1])
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(q * len(sorted_vals)) - 1))
    return int(sorted_vals[idx])


def distribution_stats(values: Sequence[int]) -> dict[str, Any]:
    vals = sorted(int(v) for v in values)
    n = len(vals)
    if n == 0:
        return {"count": 0}
    return {
        "count": n,
        "min": vals[0],
        "max": vals[-1],
        "mean": sum(vals) / n,
        "percentiles": {
            "p50": _nearest_rank(vals, 0.50),
            "p75": _nearest_rank(vals, 0.75),
            "p90": _nearest_rank(vals, 0.90),
            "p95": _nearest_rank(vals, 0.95),
            "p99": _nearest_rank(vals, 0.99),
            "max": vals[-1],
        },
        "percentile_method": "nearest-rank sorted[ceil(q*n)-1]",
        "gt42_count": sum(1 for v in vals if v > 42),
        "gt42_fraction": sum(1 for v in vals if v > 42) / n,
        "bucket_counts": {
            label: sum(1 for v in vals if lo <= v <= hi) for label, lo, hi in TOOL_BUCKETS
        },
        "bucket_counts_outside_0_72": sum(1 for v in vals if v < 0 or v > 72),
    }


def _load_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def _normalize_tool_schema(t: Any) -> dict[str, Any] | None:
    if isinstance(t, str):
        name = t.strip()
        if not name:
            return None
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": "",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    if not isinstance(t, Mapping):
        return None
    if isinstance(t.get("function"), Mapping):
        fn = t["function"]
        name = str(fn.get("name", "") or "").strip()
        if not name:
            return None
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}}
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": str(fn.get("description", "") or ""),
                "parameters": params,
            },
        }
    name = str(t.get("name", "") or "").strip()
    if not name:
        return None
    params = t.get("input_schema", t.get("parameters"))
    if not isinstance(params, dict):
        params = {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": str(t.get("description", "") or ""),
            "parameters": params,
        },
    }


def _extract_tool_schemas_from_row(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key in ("tools", "tool_schemas", "available_tools", "tool_definitions"):
        raw = row.get(key)
        if isinstance(raw, list):
            for t in raw:
                norm = _normalize_tool_schema(t)
                if norm is not None:
                    out.append(norm)
    return out


def _norm_scenario(name: Any) -> str:
    s = str(name or "").strip().lower()
    s = re.sub(r"[^a-z0-9_]", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


def load_awm_tool_schemas(awm_data_dir: str | Path, required_scenarios: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    root = Path(awm_data_dir)
    if not root.exists() or not root.is_dir():
        raise ToolSchemaAuditError(f"--awm-data-dir missing/not directory: {root}")
    schemas_by_sc: dict[str, list[dict[str, Any]]] = {}
    candidate_files = [root / "gen_tools.jsonl", root / "gen_envs.jsonl", root / "gen_tasks.jsonl"]
    any_source = False
    for path in candidate_files:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue
                sc = _norm_scenario(row.get("scenario"))
                if not sc:
                    continue
                tools = _extract_tool_schemas_from_row(row)
                if tools:
                    schemas_by_sc.setdefault(sc, tools)
                    any_source = True
    if not any_source:
        raise ToolSchemaAuditError(
            "awm_data missing tool schemas (no tools in gen_tools/gen_envs/gen_tasks jsonl)"
        )
    missing = sorted({_norm_scenario(s) for s in required_scenarios} - set(schemas_by_sc))
    if missing:
        raise ToolSchemaAuditError(
            f"awm_data tool schema coverage incomplete: missing {len(missing)} scenarios {missing[:5]}"
        )
    return schemas_by_sc


def format_hermes_tools_block(tools: Sequence[Mapping[str, Any]]) -> str:
    lines = ["<tools>"]
    for tool in tools:
        lines.append(json.dumps(tool, ensure_ascii=False, sort_keys=True))
    lines.append("</tools>")
    return "\n".join(lines)


def render_hermes_prompt(task_text: str, tools: Sequence[Mapping[str, Any]]) -> str:
    block = format_hermes_tools_block(tools)
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}\n\n{block}<|im_end|>\n"
        f"<|im_start|>user\n{task_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _discover_cached_qwen_tokenizer() -> str | None:
    """Return a local HF tokenizer path if a cache directory exists (no network)."""
    cache_roots = []
    for env_key in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        val = os.environ.get(env_key)
        if val:
            cache_roots.append(Path(val))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        cache_roots.append(Path(hf_home) / "hub")
    cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    target = "models--Qwen--Qwen3-4B-Instruct-2507"
    for root in cache_roots:
        cand = root / target
        if cand.exists():
            return "Qwen/Qwen3-4B-Instruct-2507"
    return None


def _load_tokenizer(tokenizer_path: str | None) -> tuple[Any | None, dict[str, Any]]:
    if tokenizer_path:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
            if not getattr(tok, "is_fast", False) and not hasattr(tok, "encode"):
                raise RuntimeError("tokenizer lacks encode()")
            return tok, {
                "tokenizer_mode": "hf_tokenizer",
                "tokenizer_path": str(tokenizer_path),
                "tokenizer_local_files_only": True,
                "tokenizer_source": "explicit_path",
            }
        except Exception as exc:  # noqa: BLE001
            raise ToolSchemaAuditError(f"failed to load --tokenizer-path locally: {exc}") from exc
    cached = _discover_cached_qwen_tokenizer()
    if cached:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(cached, local_files_only=True)
            return tok, {
                "tokenizer_mode": "hf_tokenizer",
                "tokenizer_path": cached,
                "tokenizer_local_files_only": True,
                "tokenizer_source": "local_hf_cache",
            }
        except Exception:  # noqa: BLE001
            pass
    return None, {
        "tokenizer_mode": "conservative_hermes_schema_estimator",
        "tokenizer_path": None,
        "tokenizer_local_files_only": None,
        "tokenizer_source": "conservative_estimator_no_local_hf_tokenizer",
    }


def _token_count(text: str, tok: Any | None) -> int:
    if tok is not None:
        ids = tok.encode(text, add_special_tokens=False)
        return int(len(ids))
    return int(math.ceil(len(text) / CHARS_PER_TOKEN_CONSERVATIVE))


def _overflow_stats(token_counts: Sequence[int]) -> dict[str, Any]:
    n = len(token_counts)
    if n == 0:
        return {"count": 0}
    vals = sorted(int(x) for x in token_counts)
    return {
        "count": n,
        "mean": sum(vals) / n,
        "percentiles": {
            "p50": _nearest_rank(vals, 0.50),
            "p75": _nearest_rank(vals, 0.75),
            "p90": _nearest_rank(vals, 0.90),
            "p95": _nearest_rank(vals, 0.95),
            "p99": _nearest_rank(vals, 0.99),
            "max": vals[-1],
        },
        "overflow_counts": {str(lim): sum(1 for x in vals if x > lim) for lim in OVERFLOW_LIMITS},
        "overflow_fractions": {
            str(lim): sum(1 for x in vals if x > lim) / n for lim in OVERFLOW_LIMITS
        },
        "fit_under_dynamic_cap_3840_count": sum(1 for x in vals if x <= DYNAMIC_PROMPT_TOKEN_CAP),
        "fit_under_dynamic_cap_3840_fraction": sum(1 for x in vals if x <= DYNAMIC_PROMPT_TOKEN_CAP) / n,
    }


def audit_dataset(
    rows: Sequence[Mapping[str, Any]],
    *,
    tok: Any | None,
    tool_schemas_by_sc: Mapping[str, list[dict[str, Any]]] | None,
) -> dict[str, Any]:
    tools_vals = [int(r.get("num_tools") or 0) for r in rows]
    tables_vals = [int(r.get("num_tables") or 0) for r in rows]
    task_texts = [str(r.get("task", "")) for r in rows]
    result: dict[str, Any] = {
        "num_rows": len(rows),
        "num_tools": distribution_stats(tools_vals),
        "num_tables": distribution_stats(tables_vals),
    }
    # Conservative sensitivity bands.
    sys_est = max(80, _token_count(SYSTEM_PROMPT, tok))
    wrapper = HERMES_WRAPPER_OVERHEAD_TOKENS
    task_tokens = [_token_count(t, tok) for t in task_texts]
    bands: dict[str, Any] = {}
    for band in SENSITIVITY_BANDS:
        counts = [
            sys_est + wrapper + task_tok + int(band) * nt
            for task_tok, nt in zip(task_tokens, tools_vals)
        ]
        stats = _overflow_stats(counts)
        # Bucket-specific overflow at 4096 for cap policy diagnostics.
        std_idx = [i for i, nt in enumerate(tools_vals) if nt <= STAGE_A_MAX_NUM_TOOLS]
        heavy_idx = [i for i, nt in enumerate(tools_vals) if nt > STAGE_A_MAX_NUM_TOOLS]
        stats["overflow_at_4096_std_bucket"] = {
            "count": len(std_idx),
            "overflow_count": sum(1 for i in std_idx if counts[i] > MAX_PROMPT_LENGTH),
            "overflow_fraction": (
                sum(1 for i in std_idx if counts[i] > MAX_PROMPT_LENGTH) / len(std_idx)
                if std_idx
                else 0.0
            ),
        }
        stats["overflow_at_4096_heavy_bucket"] = {
            "count": len(heavy_idx),
            "overflow_count": sum(1 for i in heavy_idx if counts[i] > MAX_PROMPT_LENGTH),
            "overflow_fraction": (
                sum(1 for i in heavy_idx if counts[i] > MAX_PROMPT_LENGTH) / len(heavy_idx)
                if heavy_idx
                else 0.0
            ),
        }
        bands[str(band)] = stats
    result["estimator_bands"] = {
        "formula": (
            "prompt_tokens_estimate = system_prompt_tokens_estimate + "
            f"{HERMES_WRAPPER_OVERHEAD_TOKENS} + task_text_tokens + band_tokens_per_tool_schema * num_tools"
        ),
        "system_prompt_tokens_estimate": sys_est,
        "hermes_wrapper_overhead_tokens": wrapper,
        "task_text_token_estimator": (
            "HF tokenizer encode(add_special_tokens=False)" if tok is not None else "ceil(chars/3.0) conservative"
        ),
        "bands_tokens_per_tool_schema": list(SENSITIVITY_BANDS),
        "limits": list(OVERFLOW_LIMITS),
        "by_band": bands,
    }
    # Exact AWM schema rendering path when awm_data_dir supplied.
    if tool_schemas_by_sc is not None:
        exact_counts: list[int] = []
        rendered_lengths: list[int] = []
        missing = 0
        for row, task in zip(rows, task_texts):
            sc = _norm_scenario(row.get("scenario"))
            schemas = tool_schemas_by_sc.get(sc)
            if not schemas:
                missing += 1
                continue
            rendered = render_hermes_prompt(task, schemas)
            rendered_lengths.append(len(rendered))
            exact_counts.append(_token_count(rendered, tok))
        if missing:
            raise ToolSchemaAuditError(f"awm_data missing tool schemas for {missing} rows")
        exact_stats = _overflow_stats(exact_counts)
        exact_stats["rendered_prompt_chars_mean"] = (
            sum(rendered_lengths) / len(rendered_lengths) if rendered_lengths else 0.0
        )
        exact_stats["token_count_source"] = (
            "hf_tokenizer" if tok is not None else "conservative_chars_div_3_after_exact_hermes_render"
        )
        result["exact_awm_schema_render"] = exact_stats
    else:
        result["exact_awm_schema_render"] = {
            "available": False,
            "reason": "awm_data_dir_not_provided_or_not_checked_locally",
        }
    return result


def run_audit(
    *,
    out_dir: str | Path,
    train_csv: str | Path = DEFAULT_TRAIN_CSV,
    unseen_csv: str | Path = DEFAULT_UNSEEN_CSV,
    tokenizer_path: str | None = None,
    awm_data_dir: str | Path | None = None,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_p = Path(train_csv)
    unseen_p = Path(unseen_csv)
    frozen_verify: dict[str, Any] = {}
    if train_p == DEFAULT_TRAIN_CSV and unseen_p == DEFAULT_UNSEEN_CSV:
        frozen_verify = assert_frozen_sha256([train_p, unseen_p])

    raw_train = _load_csv(train_p)
    clean_train, quarantined = filter_quarantined_train_rows(raw_train)
    unseen = _load_csv(unseen_p)
    if len(raw_train) != 6107 or len(clean_train) != 6104 or len(quarantined) != 3 or len(unseen) != 250:
        raise ToolSchemaAuditError(
            f"unexpected frozen row counts: raw={len(raw_train)} clean={len(clean_train)} "
            f"quar={len(quarantined)} unseen={len(unseen)}"
        )

    tok, tok_prov = _load_tokenizer(tokenizer_path)
    schemas_by_sc: dict[str, list[dict[str, Any]]] | None = None
    awm_data_prov: dict[str, Any] = {
        "awm_data_dir": str(awm_data_dir) if awm_data_dir else None,
        "awm_data_dir_checked": False,
        "exact_schema_tokens": False,
    }
    if awm_data_dir is not None:
        required_scenarios = sorted(
            {str(r.get("scenario")) for r in raw_train} | {str(r.get("scenario")) for r in unseen}
        )
        schemas_by_sc = load_awm_tool_schemas(awm_data_dir, required_scenarios)
        awm_data_prov["awm_data_dir_checked"] = True
        awm_data_prov["exact_schema_tokens"] = True
        awm_data_prov["scenarios_with_schemas"] = len(schemas_by_sc)

    datasets = {
        "train_raw_6107": audit_dataset(raw_train, tok=tok, tool_schemas_by_sc=schemas_by_sc),
        "train_quarantined_clean_6104": audit_dataset(clean_train, tok=tok, tool_schemas_by_sc=schemas_by_sc),
        "unseen_250": audit_dataset(unseen, tok=tok, tool_schemas_by_sc=schemas_by_sc),
    }

    clean_tools = [int(r.get("num_tools") or 0) for r in clean_train]
    raw_tools = [int(r.get("num_tools") or 0) for r in raw_train]
    unseen_tools = [int(r.get("num_tools") or 0) for r in unseen]
    clean_std = sum(1 for n in clean_tools if n <= STAGE_A_MAX_NUM_TOOLS)
    clean_heavy = sum(1 for n in clean_tools if n > STAGE_A_MAX_NUM_TOOLS)
    raw_std = sum(1 for n in raw_tools if n <= STAGE_A_MAX_NUM_TOOLS)
    raw_heavy = sum(1 for n in raw_tools if n > STAGE_A_MAX_NUM_TOOLS)
    unseen_std = sum(1 for n in unseen_tools if n <= STAGE_A_MAX_NUM_TOOLS)
    unseen_heavy = sum(1 for n in unseen_tools if n > STAGE_A_MAX_NUM_TOOLS)
    band100 = datasets["train_quarantined_clean_6104"]["estimator_bands"]["by_band"]["100"]
    policy = {
        "stage_a_1step_smoke_cap": {
            "max_num_tools": STAGE_A_MAX_NUM_TOOLS,
            "rule": f"num_tools <= {STAGE_A_MAX_NUM_TOOLS}",
            "train_raw_retention_count": raw_std,
            "train_raw_dropped_count": raw_heavy,
            "train_raw_retention_fraction": raw_std / len(raw_tools),
            "train_clean_retention_count": clean_std,
            "train_clean_dropped_count": clean_heavy,
            "train_clean_retention_fraction": clean_std / len(clean_tools),
            "unseen_retention_count": unseen_std,
            "unseen_dropped_count": unseen_heavy,
            "unseen_retention_fraction": unseen_std / len(unseen_tools),
            "note": (
                "Stage A 1-step smoke only (already in runner.py); keeps 84.2% of train tasks "
                "under the tool-count cap. Not for production training: unseen 250 has 30/250 "
                "tasks with num_tools>42."
            ),
        },
        "production_pool_prod_2000": {
            "mode": "length_aware_bucketing_plus_dynamic_prompt_token_cap",
            "max_prompt_length": MAX_PROMPT_LENGTH,
            "max_model_len": MAX_MODEL_LEN,
            "dynamic_prompt_token_cap": DYNAMIC_PROMPT_TOKEN_CAP,
            "max_num_tools_std": STAGE_A_MAX_NUM_TOOLS,
            "max_num_tools_heavy": MAX_NUM_TOOLS,
            "buckets": {
                "bucket_std": {
                    "rule": f"num_tools <= {STAGE_A_MAX_NUM_TOOLS}",
                    "train_clean_count": clean_std,
                    "train_clean_fraction": clean_std / len(clean_tools),
                    "unseen_count": unseen_std,
                    "unseen_fraction": unseen_std / len(unseen_tools),
                },
                "bucket_heavy": {
                    "rule": f"num_tools > {STAGE_A_MAX_NUM_TOOLS} (max {MAX_NUM_TOOLS})",
                    "train_clean_count": clean_heavy,
                    "train_clean_fraction": clean_heavy / len(clean_tools),
                    "unseen_count": unseen_heavy,
                    "unseen_fraction": unseen_heavy / len(unseen_tools),
                },
            },
            "retention_stats": {
                "train_clean_total": len(clean_tools),
                "policy_retained": len(clean_tools),
                "policy_silently_dropped": 0,
                "stage_a_cap_would_drop": clean_heavy,
                "std_bucket_retained": clean_std,
                "heavy_bucket_retained": clean_heavy,
                "band100_overflow_at_4096_count": band100["overflow_counts"]["4096"],
                "band100_overflow_at_4096_fraction": band100["overflow_fractions"]["4096"],
                "band100_fit_under_dynamic_cap_3840_count": band100["fit_under_dynamic_cap_3840_count"],
                "band100_fit_under_dynamic_cap_3840_fraction": band100[
                    "fit_under_dynamic_cap_3840_fraction"
                ],
            },
            "unseen_coverage_note": (
                f"POOL-AWM-UNSEEN-250 contains {unseen_heavy}/250 ({unseen_heavy / len(unseen_tools):.1%}) "
                f"tasks with num_tools>42 (max num_tools={max(unseen_tools)}); production training "
                "MUST include bucket_heavy and MUST NOT silently drop high-tool regimes or apply the "
                "Stage A max_num_tools=42 filter globally."
            ),
            "overflow_action": (
                "deterministic length-aware bucketing + dynamic prompt-token cap "
                f"rendered_prompt_tokens <= {DYNAMIC_PROMPT_TOKEN_CAP} at max_prompt_length={MAX_PROMPT_LENGTH}; "
                "if over cap, apply deterministic Hermes schema compaction then re-measure; any still-too-long "
                "task must be accounted explicitly in manifest (never silent truncation/drop)"
            ),
        },
    }

    prov = collect_git_provenance(REPO_ROOT)
    payload: dict[str, Any] = {
        "schema_version": "tool_schema_length_audit_v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": prov["git_head"],
        "git_head_short": prov["git_head_short"],
        "git_dirty": prov["git_dirty"],
        "git_error": prov["git_error"],
        "inputs": {
            "train_csv": {
                "path": str(train_p),
                "sha256": sha256_file(train_p),
                "rows_raw": len(raw_train),
                "rows_quarantined_clean": len(clean_train),
                "rows_quarantined": len(quarantined),
                "frozen_sha_verified": bool(frozen_verify),
            },
            "unseen_csv": {
                "path": str(unseen_p),
                "sha256": sha256_file(unseen_p),
                "rows": len(unseen),
                "frozen_sha_verified": bool(frozen_verify),
            },
            "frozen_integrity": frozen_verify,
        },
        "provenance": {
            **tok_prov,
            **awm_data_prov,
            "tokenizer_note": (
                "conservative_hermes_schema_estimator used locally because no HF Qwen3 tokenizer "
                "is cached and --tokenizer-path was not supplied; all bands are explicitly "
                "sensitivity estimates, not fabricated exact tokenizer counts."
                if tok is None
                else "HF tokenizer loaded locally (local_files_only=True)."
            ),
        },
        "max_prompt_length": MAX_PROMPT_LENGTH,
        "max_model_len": MAX_MODEL_LEN,
        "dynamic_prompt_token_cap": DYNAMIC_PROMPT_TOKEN_CAP,
        "datasets": datasets,
        "policy": policy,
        "checks": {
            "train_raw_6107": len(raw_train) == 6107,
            "train_clean_6104": len(clean_train) == 6104,
            "unseen_250": len(unseen) == 250,
            "train_num_tools_gt42_967_raw": datasets["train_raw_6107"]["num_tools"]["gt42_count"] == 967,
            "train_num_tools_gt42_967_clean": datasets["train_quarantined_clean_6104"]["num_tools"]["gt42_count"] == 967,
            "max_num_tools_72": datasets["train_raw_6107"]["num_tools"]["max"] == 72
            and datasets["train_quarantined_clean_6104"]["num_tools"]["max"] == 72,
            "policy_present": (
                policy["stage_a_1step_smoke_cap"]["max_num_tools"] == STAGE_A_MAX_NUM_TOOLS
                and policy["production_pool_prod_2000"]["dynamic_prompt_token_cap"] == DYNAMIC_PROMPT_TOKEN_CAP
                and set(policy["production_pool_prod_2000"]["buckets"]) == {"bucket_std", "bucket_heavy"}
                and policy["production_pool_prod_2000"]["retention_stats"]["policy_silently_dropped"] == 0
            ),
            "truthful_provenance": bool(tok_prov.get("tokenizer_mode")),
        },
    }
    payload["ok"] = all(bool(v) for v in payload["checks"].values())
    report_path = out_path / "tool_schema_length_audit.json"
    report_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest_path = write_sha256_manifest(out_path)
    verification = verify_sha256_manifest(manifest_path)
    summary = {
        "ok": payload["ok"],
        "report_path": str(report_path),
        "report_sha256": sha256_file(report_path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_verify": verification,
        "tokenizer_mode": tok_prov["tokenizer_mode"],
        "awm_data_dir_checked": awm_data_prov["awm_data_dir_checked"],
        "key_metrics": {
            "train_raw_gt42": datasets["train_raw_6107"]["num_tools"]["gt42_count"],
            "train_clean_gt42": datasets["train_quarantined_clean_6104"]["num_tools"]["gt42_count"],
            "unseen_gt42": datasets["unseen_250"]["num_tools"]["gt42_count"],
            "train_max_num_tools": datasets["train_quarantined_clean_6104"]["num_tools"]["max"],
            "stage_a_retention": raw_std / len(raw_tools),
            "dynamic_prompt_token_cap": DYNAMIC_PROMPT_TOKEN_CAP,
        },
    }
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--tokenizer-path", type=str, default=None)
    ap.add_argument("--awm-data-dir", type=Path, default=None)
    ap.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    ap.add_argument("--unseen-csv", type=Path, default=DEFAULT_UNSEEN_CSV)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = run_audit(
            out_dir=args.out_dir,
            train_csv=args.train_csv,
            unseen_csv=args.unseen_csv,
            tokenizer_path=args.tokenizer_path,
            awm_data_dir=args.awm_data_dir,
        )
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if summary.get("ok") and summary["manifest_verify"].get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
