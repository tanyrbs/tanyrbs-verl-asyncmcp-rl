#!/usr/bin/env python3
"""Reproducible Gate 7 audit for frozen AWM data and unseen zero-overlap.

This script is 0 GPU-h and strictly read-only on ``data/frozen/`` and the
archived ``awm_clean_1000.json`` artifact.  It recomputes:

1. Frozen CSV integrity (``data/frozen/EXPECTED_SHA256.txt``) and
   ``awm_clean_1000.json`` SHA256.
2. ``DEC-010`` / ``CLM-024`` cleaning counts:
   - 815 clean environments, 8,150 deduplicated unique total tasks,
   - raw verifier-duplicate count 8,159 across the exact 8 environments,
   - 6,761 strictly clean unique tasks = 6,105 train (735 envs) + 656 unseen (80 envs),
   - runtime quarantine of ``awm_train_candidates.csv``: 6,107 -> 6,104
     effective clean rows with exact 3 quarantined tasks (frozen CSV untouched).
3. Exact ``awm_unseen_250.csv`` prefix-sampling reconstruction
   (sorted 80 unseen scenarios: first 10 take smallest 4 sorted clean task_idx,
   remaining 70 take smallest 3 => 10*4 + 70*3 = 250 rows) and the 406 unused
   held-out clean unseen tasks (656 - 250 = 406).
4. Zero-overlap audits (train 6,107 raw AND 6,104 quarantined-clean against
   unseen 250 frozen AND all 656 unseen clean):
   - scenario overlap, exact schema_sig overlap, exact normalized task overlap,
   - word-level 13-gram overlap with BOTH normalization rules reported:
     lowercase regex ``[a-z0-9]+`` tokens and lowercase whitespace tokens,
   - exact table/tool set overlap.  The local ``awm_clean_1000.json`` and
     frozen CSVs do NOT store per-table / per-tool name lists.  When
     ``--awm-data-dir`` is not supplied we truthfully report
     ``table_tool_names_available_locally: false`` and ``checked: false``
     (never fabricate a zero).  When ``--awm-data-dir`` IS supplied (e.g. the
     Colab ``awm_data`` directory with ``gen_db.jsonl`` and ``gen_tools.jsonl``)
     exact scenario-level table-name and tool-name set/Jaccard overlap is
     computed and gated at zero exact-set overlap.

CLI:
  python scripts/audit_gate7_reproducible.py \
      --out-dir docs/impl_notes/runs/gate7_audit/evidence [--awm-data-dir PATH]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b.env_adapter import (  # noqa: E402
    QUARANTINED_TRAIN_TASKS,
    filter_quarantined_train_rows,
    parse_expected_sha256,
    sha256_file,
)
from gate5b.telemetry import (  # noqa: E402
    collect_git_provenance,
    verify_sha256_manifest,
    write_sha256_manifest,
)

FROZEN_DIR = REPO_ROOT / "data" / "frozen"
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "impl_notes" / "runs" / "gate7_audit" / "evidence"
DEFAULT_CLEAN_JSON = (
    REPO_ROOT
    / "docs"
    / "impl_notes"
    / "runs"
    / "arm2b"
    / "evidence"
    / "drive_mirror"
    / "artifacts"
    / "awm_clean_1000.json"
)
EXPECTED_CLEAN_JSON_SHA256 = (
    "933be2920fd06c59d8a3225b43c2ba324583ca8ef27db7700c54ef8575dd3ca3"
)

WORD_13GRAM_N = 13
REGEX_WORD_RE = re.compile(r"[a-z0-9]+")
CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE(?:\s+IF\s+NOT\s+EXISTS)?\s+[\"`\[]?([A-Za-z0-9_]+)[\"`\]]?",
    re.IGNORECASE,
)

EXPECTED_DUPLICATE_VERIFIER_ENVS = [
    "asset_management_1",
    "donation_fundraising_platform_1",
    "loyalty_and_rewards_1",
    "peer_to_peer_payments_1",
    "personal_finance_management_1",
    "q_a_knowledge_base_1",
    "social_platform_1",
    "ticketing_and_access_management_1",
]


class Gate7AuditError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Text normalization / overlap primitives (pure, unit-testable)
# ---------------------------------------------------------------------------


def normalize_task_text(text: Any) -> str:
    """Exact normalized task: lowercase + whitespace collapsed."""
    return " ".join(str(text or "").lower().split())


def word_tokens_regex_alnum(text: Any) -> list[str]:
    """Lowercase regex word tokens ``[a-z0-9]+``."""
    return REGEX_WORD_RE.findall(str(text or "").lower())


def word_tokens_whitespace(text: Any) -> list[str]:
    """Lowercase whitespace-delimited words."""
    return str(text or "").lower().split()


def ngram_shingles(tokens: Sequence[str], n: int = WORD_13GRAM_N) -> set[tuple[str, ...]]:
    if n <= 0:
        raise ValueError("n must be positive")
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def word_13gram_overlap_report(
    train_texts: Iterable[Any],
    unseen_texts: Iterable[Any],
    *,
    n: int = WORD_13GRAM_N,
) -> dict[str, Any]:
    """Compute word-level n-gram overlaps under both normalization rules."""
    train_list = [str(t or "") for t in train_texts]
    unseen_list = [str(t or "") for t in unseen_texts]

    def _one(train_tokens_fn, unseen_tokens_fn) -> dict[str, Any]:
        train_grams: set[tuple[str, ...]] = set()
        unseen_index: dict[tuple[str, ...], int] = {}
        for idx, text in enumerate(unseen_list):
            for gram in ngram_shingles(unseen_tokens_fn(text), n):
                unseen_index.setdefault(gram, idx)
        overlap_grams: set[tuple[str, ...]] = set()
        matched_train_rows: set[int] = set()
        matched_unseen_rows: set[int] = set()
        for row_idx, text in enumerate(train_list):
            for gram in ngram_shingles(train_tokens_fn(text), n):
                if gram in unseen_index:
                    overlap_grams.add(gram)
                    matched_train_rows.add(row_idx)
                    matched_unseen_rows.add(unseen_index[gram])
            train_grams.update(ngram_shingles(train_tokens_fn(text), n))
        return {
            "train_shingles": len(train_grams),
            "unseen_shingles": len(unseen_index),
            "overlap_shingles": len(overlap_grams),
            "overlap_count": len(overlap_grams),
            "train_rows_with_overlap": len(matched_train_rows),
            "unseen_rows_with_overlap": len(matched_unseen_rows),
            "sample_overlap_shingles": [" ".join(g) for g in sorted(overlap_grams)[:5]],
        }

    regex_report = _one(word_tokens_regex_alnum, word_tokens_regex_alnum)
    ws_report = _one(word_tokens_whitespace, word_tokens_whitespace)
    return {
        "n": int(n),
        "normalization_rules": {
            "regex_alnum": "lowercase, regex [a-z0-9]+ tokens, sliding 13-word shingles",
            "whitespace": "lowercase, whitespace-split tokens, sliding 13-word shingles",
        },
        "regex_alnum": regex_report,
        "whitespace": ws_report,
        "overlap_count": max(regex_report["overlap_count"], ws_report["overlap_count"]),
        "overlap_count_regex_alnum": regex_report["overlap_count"],
        "overlap_count_whitespace": ws_report["overlap_count"],
    }


def overlap_counts(train_rows: Sequence[Mapping[str, Any]], unseen_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Scenario/schema/exact-task/13-gram overlap counts between two row sets."""
    train_scenarios = {str(r.get("scenario", "")) for r in train_rows}
    unseen_scenarios = {str(r.get("scenario", "")) for r in unseen_rows}
    train_sigs = {str(r.get("schema_sig", "")) for r in train_rows if r.get("schema_sig")}
    unseen_sigs = {str(r.get("schema_sig", "")) for r in unseen_rows if r.get("schema_sig")}
    train_norm = {normalize_task_text(r.get("task", r.get("task_text", ""))) for r in train_rows}
    unseen_norm = {normalize_task_text(r.get("task", r.get("task_text", ""))) for r in unseen_rows}
    gram_report = word_13gram_overlap_report(
        [r.get("task", r.get("task_text", "")) for r in train_rows],
        [r.get("task", r.get("task_text", "")) for r in unseen_rows],
    )
    return {
        "train_rows": len(train_rows),
        "unseen_rows": len(unseen_rows),
        "scenario_overlap": len(train_scenarios & unseen_scenarios),
        "scenario_overlap_values": sorted(train_scenarios & unseen_scenarios)[:20],
        "schema_sig_overlap": len(train_sigs & unseen_sigs),
        "schema_sig_overlap_values": sorted(train_sigs & unseen_sigs)[:20],
        "exact_normalized_task_overlap": len(train_norm & unseen_norm),
        "word_level_13gram_overlap": gram_report["overlap_count"],
        "word_level_13gram_overlap_regex_alnum": gram_report["overlap_count_regex_alnum"],
        "word_level_13gram_overlap_whitespace": gram_report["overlap_count_whitespace"],
        "regex_alnum_shingles": gram_report["regex_alnum"]["train_shingles"],
        "unseen_regex_alnum_shingles": gram_report["regex_alnum"]["unseen_shingles"],
        "whitespace_shingles": gram_report["whitespace"]["train_shingles"],
        "unseen_whitespace_shingles": gram_report["whitespace"]["unseen_shingles"],
        "word_level_13gram_details": gram_report,
    }


# ---------------------------------------------------------------------------
# AWM data directory table/tool name extraction (Colab-only exact audit)
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
    return rows


def _extract_table_names_from_schema(db_schema: Any) -> set[str]:
    names: set[str] = set()
    if isinstance(db_schema, Mapping):
        tables = db_schema.get("tables")
        if isinstance(tables, list):
            for table in tables:
                if isinstance(table, Mapping):
                    for key in ("name", "table_name", "table"):
                        val = table.get(key)
                        if isinstance(val, str) and val.strip():
                            names.add(val.strip())
                            break
                    ddl = table.get("ddl") or table.get("sql") or table.get("create_statement")
                    if isinstance(ddl, str):
                        for m in CREATE_TABLE_RE.finditer(ddl):
                            names.add(m.group(1))
                elif isinstance(table, str):
                    for m in CREATE_TABLE_RE.finditer(table):
                        names.add(m.group(1))
        elif isinstance(tables, Mapping):
            names.update(str(k) for k in tables.keys())
        for key in ("table_names", "tables_names"):
            val = db_schema.get(key)
            if isinstance(val, list):
                names.update(str(x) for x in val if str(x).strip())
    elif isinstance(db_schema, list):
        for item in db_schema:
            if isinstance(item, Mapping):
                name = item.get("name") or item.get("table_name")
                if name:
                    names.add(str(name))
                ddl = item.get("ddl")
                if isinstance(ddl, str):
                    names.update(m.group(1) for m in CREATE_TABLE_RE.finditer(ddl))
    return names


def _extract_tool_names_from_value(value: Any) -> set[str]:
    names: set[str] = set()
    if isinstance(value, Mapping):
        fn = value.get("function")
        if isinstance(fn, Mapping) and fn.get("name"):
            names.add(str(fn["name"]))
            return names
        if value.get("name"):
            names.add(str(value["name"]))
            return names
        for key in ("tools", "tool_schemas", "available_tools"):
            if key in value:
                names.update(_extract_tool_names_from_value(value[key]))
    elif isinstance(value, list):
        for item in value:
            names.update(_extract_tool_names_from_value(item))
    elif isinstance(value, str):
        s = value.strip()
        if s:
            names.add(s)
    return names


def _normalize_scenario_name(name: Any) -> str:
    s = str(name or "").strip().lower()
    s = re.sub(r"[^a-z0-9_]", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


def load_awm_table_tool_names(
    awm_data_dir: str | Path,
    required_scenarios: Iterable[str],
) -> dict[str, dict[str, set[str]]]:
    """Load per-scenario table and tool name sets from an AWM data directory.

    Supported layouts (fail-closed if required scenarios are missing):
      - ``gen_db.jsonl``: rows with ``scenario`` and ``db_schema`` (tables with
        ``name``/``table_name`` and/or ``ddl`` CREATE TABLE statements).
      - ``gen_tools.jsonl`` (preferred) or tool fields inside
        ``gen_envs.jsonl`` / ``gen_tasks.jsonl`` / ``gen_db.jsonl``: rows with
        ``scenario`` and ``tools``/``tool_schemas``/``available_tools``.
    """
    root = Path(awm_data_dir)
    if not root.exists() or not root.is_dir():
        raise Gate7AuditError(f"--awm-data-dir does not exist or is not a directory: {root}")
    tables_by_scenario: dict[str, set[str]] = {}
    tools_by_scenario: dict[str, set[str]] = {}

    db_path = root / "gen_db.jsonl"
    if not db_path.exists():
        raise Gate7AuditError(f"awm_data missing gen_db.jsonl: {db_path}")
    for row in _read_jsonl(db_path):
        sc = _normalize_scenario_name(row.get("scenario"))
        if not sc:
            continue
        schema = row.get("db_schema", row)
        names = _extract_table_names_from_schema(schema)
        if names:
            tables_by_scenario.setdefault(sc, set()).update(names)
        tools = _extract_tool_names_from_value(row)
        if tools:
            tools_by_scenario.setdefault(sc, set()).update(tools)

    # Tool names: prefer gen_tools.jsonl; also scan other jsonl rows that carry tools.
    tool_files = [root / "gen_tools.jsonl", root / "gen_envs.jsonl", root / "gen_tasks.jsonl"]
    found_tool_source = (root / "gen_tools.jsonl").exists()
    for path in tool_files:
        if not path.exists():
            continue
        for row in _read_jsonl(path):
            sc = _normalize_scenario_name(row.get("scenario"))
            if not sc:
                continue
            for key in ("tools", "tool_schemas", "available_tools", "tool_definitions"):
                if key in row:
                    names = _extract_tool_names_from_value(row.get(key))
                    if names:
                        tools_by_scenario.setdefault(sc, set()).update(names)
                        if path.name == "gen_tools.jsonl":
                            found_tool_source = True
    if not found_tool_source:
        raise Gate7AuditError(
            "awm_data missing tool names: no gen_tools.jsonl and no 'tools' fields found in gen_envs/gen_tasks"
        )

    required = sorted({_normalize_scenario_name(s) for s in required_scenarios})
    missing_tables = [sc for sc in required if not tables_by_scenario.get(sc)]
    missing_tools = [sc for sc in required if not tools_by_scenario.get(sc)]
    if missing_tables or missing_tools:
        raise Gate7AuditError(
            "awm_data coverage incomplete: "
            f"missing_tables={len(missing_tables)} {missing_tables[:5]}; "
            f"missing_tools={len(missing_tools)} {missing_tools[:5]}"
        )
    return {
        sc: {
            "tables": set(tables_by_scenario.get(sc, set())),
            "tools": set(tools_by_scenario.get(sc, set())),
        }
        for sc in required
    }


def compute_table_tool_overlap(
    names_by_scenario: Mapping[str, Mapping[str, set[str]]],
    train_scenarios: Iterable[str],
    unseen_scenarios: Iterable[str],
) -> dict[str, Any]:
    """Exact scenario-level table/tool set signature overlap + name Jaccard."""
    train_sc = sorted({_normalize_scenario_name(s) for s in train_scenarios})
    unseen_sc = sorted({_normalize_scenario_name(s) for s in unseen_scenarios})

    def _one(kind: str) -> dict[str, Any]:
        train_sig_to_sc: dict[frozenset[str], list[str]] = {}
        unseen_sig_to_sc: dict[frozenset[str], list[str]] = {}
        train_union: set[str] = set()
        unseen_union: set[str] = set()
        for sc in train_sc:
            names = set((names_by_scenario.get(sc) or {}).get(kind) or set())
            if not names:
                continue
            train_union.update(names)
            train_sig_to_sc.setdefault(frozenset(names), []).append(sc)
        for sc in unseen_sc:
            names = set((names_by_scenario.get(sc) or {}).get(kind) or set())
            if not names:
                continue
            unseen_union.update(names)
            unseen_sig_to_sc.setdefault(frozenset(names), []).append(sc)
        shared_sigs = set(train_sig_to_sc) & set(unseen_sig_to_sc)
        collisions = []
        for sig in sorted(shared_sigs, key=lambda s: (len(s), sorted(s)))[:20]:
            collisions.append(
                {
                    "train_scenarios": sorted(train_sig_to_sc[sig])[:5],
                    "unseen_scenarios": sorted(unseen_sig_to_sc[sig])[:5],
                    "set_size": len(sig),
                    "sample_names": sorted(sig)[:10],
                }
            )
        shared_names = train_union & unseen_union
        union = train_union | unseen_union
        return {
            "exact_set_signature_overlap": len(shared_sigs),
            "exact_set_signature_collisions": collisions,
            "train_union_size": len(train_union),
            "unseen_union_size": len(unseen_union),
            "shared_individual_names_count": len(shared_names),
            "shared_individual_names_sample": sorted(shared_names)[:20],
            "jaccard": (len(shared_names) / len(union)) if union else 0.0,
        }

    table_info = _one("tables")
    tool_info = _one("tools")
    return {
        "checked": True,
        "exact_table_set_signature_overlap": table_info["exact_set_signature_overlap"],
        "exact_table_set_overlap": table_info["exact_set_signature_overlap"],
        "exact_tool_set_signature_overlap": tool_info["exact_set_signature_overlap"],
        "exact_tool_set_overlap": tool_info["exact_set_signature_overlap"],
        "table_name_jaccard": table_info["jaccard"],
        "tool_name_jaccard": tool_info["jaccard"],
        "tables": table_info,
        "tools": tool_info,
    }


# ---------------------------------------------------------------------------
# Cleaning / prefix / audit recomputation
# ---------------------------------------------------------------------------


def _task_text_lookup(
    train_rows: Sequence[Mapping[str, Any]],
    unseen_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, int], str]:
    lookup: dict[tuple[str, int], str] = {}
    for row in list(train_rows) + list(unseen_rows):
        try:
            idx = int(row.get("task_idx"))
        except (TypeError, ValueError):
            continue
        lookup[(str(row.get("scenario", "")), idx)] = str(row.get("task", row.get("task_text", "")) or "")
    return lookup


def _strict_clean_task_ids(
    detail: Mapping[str, Any],
    *,
    text_by_pair: Mapping[tuple[str, int], str] | None = None,
) -> tuple[set[int], set[int]]:
    """Return (strict_clean_ids, excluded_ids) from one awm_clean detail.

    The old ``awm_clean_1000.json`` predates the malformed-short-task
    partition, so clean task IDs are rechecked against frozen task text when
    available and moved into the malformed exclusion set.
    """
    scenario = str(detail.get("scenario", ""))
    clean = {int(x) for x in (detail.get("clean_tasks") or [])}
    detected_malformed: set[int] = set()
    if text_by_pair:
        for idx in clean:
            text = text_by_pair.get((scenario, idx))
            if text is not None and len(str(text).strip()) < 20:
                detected_malformed.add(idx)
    excluded = (
        {int(x) for x in (detail.get("null_action_fp_tasks") or [])}
        | {int(x) for x in (detail.get("verifier_error_tasks") or [])}
        | {int(x) for x in (detail.get("malformed_short_task_tasks") or [])}
        | detected_malformed
    )
    return clean - excluded, excluded


def load_frozen_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def compute_cleaning_repro(
    clean_payload: Mapping[str, Any],
    train_rows: Sequence[Mapping[str, Any]],
    unseen_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    details = clean_payload.get("details")
    summary = clean_payload.get("summary")
    if not isinstance(details, list) or not isinstance(summary, Mapping):
        raise Gate7AuditError("awm_clean_1000.json missing summary/details")
    s1 = [d for d in details if isinstance(d, Mapping) and d.get("stage1_pass")]
    clean_env_count = len(s1)
    detail_by_scenario = {str(d.get("scenario")): d for d in s1}

    train_envs = sorted({str(r.get("scenario", "")) for r in train_rows})
    unseen_envs = sorted({str(r.get("scenario", "")) for r in unseen_rows})
    frozen_envs = set(train_envs) | set(unseen_envs)

    raw_list_total = 0
    raw_clean_records = 0
    duplicate_env_details: dict[str, dict[str, Any]] = {}
    unique_total_pairs: set[tuple[str, int]] = set()
    unique_clean_strict_pairs: set[tuple[str, int]] = set()
    unique_clean_before_exclusion_pairs: set[tuple[str, int]] = set()
    clean_duplicate_removed = 0
    clean_conflicts: list[list[Any]] = []

    text_by_pair = _task_text_lookup(train_rows, unseen_rows)
    detected_malformed_pairs: list[tuple[str, int]] = []
    repro_totals = {"clean": 0, "null_action_fp": 0, "verifier_errors": 0, "malformed": 0}
    for sc, d in sorted(detail_by_scenario.items()):
        raw_clean_list = [int(x) for x in (d.get("clean_tasks") or [])]
        existing_malformed = [int(x) for x in (d.get("malformed_short_task_tasks") or [])]
        detected_malformed = sorted(
            idx
            for idx in set(raw_clean_list)
            if (text := text_by_pair.get((sc, idx))) is not None and len(str(text).strip()) < 20
        )
        for idx in detected_malformed:
            detected_malformed_pairs.append((sc, idx))
        lists = {
            "clean_tasks": [idx for idx in raw_clean_list if idx not in set(detected_malformed)],
            "null_action_fp_tasks": [int(x) for x in (d.get("null_action_fp_tasks") or [])],
            "verifier_error_tasks": [int(x) for x in (d.get("verifier_error_tasks") or [])],
            "malformed_short_task_tasks": sorted(set(existing_malformed) | set(detected_malformed)),
        }
        raw_count = sum(len(v) for v in lists.values())
        repro_totals["clean"] += len(lists["clean_tasks"])
        repro_totals["null_action_fp"] += len(lists["null_action_fp_tasks"])
        repro_totals["verifier_errors"] += len(lists["verifier_error_tasks"])
        repro_totals["malformed"] += len(lists["malformed_short_task_tasks"])
        raw_list_total += raw_count
        raw_clean_records += len(lists["clean_tasks"])
        all_ids = set()
        for v in lists.values():
            all_ids.update(v)
        for idx in all_ids:
            unique_total_pairs.add((sc, idx))
        if raw_count != len(all_ids) or raw_count != int(d.get("num_tasks", raw_count)):
            duplicate_env_details[sc] = {
                "raw_list_records": raw_count,
                "unique_task_idx": len(all_ids),
                "num_tasks_field": d.get("num_tasks"),
                "raw_lists": {k: len(v) for k, v in lists.items()},
                "duplicate_task_indices": sorted(
                    {i for i in all_ids if sum(v.count(i) for v in lists.values()) > 1}
                ),
            }
        clean_set_raw = set(lists["clean_tasks"])
        clean_duplicate_removed += len(lists["clean_tasks"]) - len(clean_set_raw)
        excluded = set(lists["null_action_fp_tasks"]) | set(lists["verifier_error_tasks"]) | set(
            lists["malformed_short_task_tasks"]
        )
        conflicts = sorted(clean_set_raw & excluded)
        for idx in conflicts:
            clean_conflicts.append(
                {
                    "scenario": sc,
                    "task_idx": idx,
                    "in_null_action_fp": idx in set(lists["null_action_fp_tasks"]),
                    "in_verifier_error": idx in set(lists["verifier_error_tasks"]),
                    "in_malformed_short": idx in set(lists["malformed_short_task_tasks"]),
                }
            )
        for idx in clean_set_raw:
            unique_clean_before_exclusion_pairs.add((sc, idx))
        for idx in clean_set_raw - excluded:
            unique_clean_strict_pairs.add((sc, idx))

    summary_raw_checked = int(summary.get("stage2_tasks_checked", 0))
    summary_raw_clean = int(summary.get("stage2_clean_tasks", 0))

    train_strict = sorted(p for p in unique_clean_strict_pairs if p[0] in set(train_envs))
    unseen_strict = sorted(p for p in unique_clean_strict_pairs if p[0] in set(unseen_envs))
    outside_frozen = sorted(p for p in unique_clean_strict_pairs if p[0] not in frozen_envs)

    frozen_train_pairs = {(str(r["scenario"]), int(r["task_idx"])) for r in train_rows}
    frozen_unseen_pairs = {(str(r["scenario"]), int(r["task_idx"])) for r in unseen_rows}
    train_rows_not_strict = sorted(frozen_train_pairs - set(train_strict))
    train_rows_not_strict_detail = []
    for sc, idx in train_rows_not_strict:
        d = detail_by_scenario.get(sc, {})
        train_rows_not_strict_detail.append(
            {
                "scenario": sc,
                "task_idx": idx,
                "in_null_action_fp": idx in {int(x) for x in d.get("null_action_fp_tasks") or []},
                "in_verifier_error": idx in {int(x) for x in d.get("verifier_error_tasks") or []},
                "in_malformed_short": idx
                in {int(x) for x in d.get("malformed_short_task_tasks") or []},
            }
        )

    clean_rows_effective, quarantined_rows = filter_quarantined_train_rows(list(train_rows))
    quarantined_detail = []
    for q in quarantined_rows:
        if not isinstance(q, dict):
            continue
        task_text = str(q.get("task", q.get("task_text", "")) or "")
        sc = str(q.get("scenario", ""))
        try:
            idx = int(q.get("task_idx"))
        except (TypeError, ValueError):
            idx = q.get("task_idx")
        reasons = []
        if (sc, idx) in QUARANTINED_TRAIN_TASKS:
            reasons.append("DEC-010_QUARANTINED_TRAIN_TASKS")
        if len(task_text.strip()) < 20:
            reasons.append("task_text_too_short_lt_20")
        quarantined_detail.append(
            {
                "scenario": sc,
                "task_idx": idx,
                "task": task_text,
                "reasons": reasons,
            }
        )

    return {
        "clean_environments": clean_env_count,
        "raw_task_records": raw_list_total,
        "raw_task_records_summary_stage2_tasks_checked": summary_raw_checked,
        "raw_task_records_match_summary": raw_list_total == summary_raw_checked,
        "null_action_fp_count": int(repro_totals["null_action_fp"]),
        "null_action_fp_summary_stage2": int(summary.get("stage2_null_action_fp", 0) or 0),
        "verifier_error_count": int(repro_totals["verifier_errors"]),
        "verifier_errors_summary_stage2": int(summary.get("stage2_verifier_errors", 0) or 0),
        "malformed_short_task_count": int(repro_totals["malformed"]),
        "malformed_clean_tasks_excluded_from_clean": [
            {"scenario": sc, "task_idx": idx, "reason": "task_text_shorter_than_20_chars"}
            for sc, idx in sorted(detected_malformed_pairs)
        ],
        "partition_accounting": {
            "unique_clean_tasks": len(unique_clean_strict_pairs),
            "null_action_fp": int(repro_totals["null_action_fp"]),
            "verifier_errors": int(repro_totals["verifier_errors"]),
            "malformed_short_tasks": int(repro_totals["malformed"]),
            "sum": len(unique_clean_strict_pairs)
            + int(repro_totals["null_action_fp"])
            + int(repro_totals["verifier_errors"])
            + int(repro_totals["malformed"]),
            "expected_unique_total": len(unique_total_pairs),
            "consistent": len(unique_clean_strict_pairs)
            + int(repro_totals["null_action_fp"])
            + int(repro_totals["verifier_errors"])
            + int(repro_totals["malformed"])
            == len(unique_total_pairs),
        },
        "deduplicated_unique_total_tasks": len(unique_total_pairs),
        "verifier_duplicate_extras": raw_list_total - len(unique_total_pairs),
        "environments_with_duplicate_verifiers": sorted(duplicate_env_details.keys()),
        "environment_duplicate_counts": duplicate_env_details,
        "raw_clean_task_records": raw_clean_records,
        "raw_clean_task_records_summary": summary_raw_clean,
        "clean_task_duplicates_removed": clean_duplicate_removed,
        "clean_tasks_before_exclusion_unique": len(unique_clean_before_exclusion_pairs),
        "clean_tasks_conflicting_with_fp_or_verifier_error_excluded": len(clean_conflicts),
        "conflicting_clean_tasks": clean_conflicts,
        "unique_clean_tasks": len(unique_clean_strict_pairs),
        "split": {
            "train": {
                "envs": len(train_envs),
                "unique_clean_tasks": len(train_strict),
            },
            "unseen": {
                "envs": len(unseen_envs),
                "unique_clean_tasks": len(unseen_strict),
            },
            "clean_tasks_outside_frozen_815_envs": len(outside_frozen),
        },
        "frozen_train_csv_rows": len(train_rows),
        "frozen_train_rows_not_in_strict_clean": train_rows_not_strict_detail,
        "runtime_quarantine": {
            "input_rows": len(train_rows),
            "quarantined_count": len(quarantined_rows),
            "effective_clean_rows": len(clean_rows_effective),
            "quarantined": quarantined_detail,
            "expected_quarantined": sorted(
                [{"scenario": sc, "task_idx": idx} for sc, idx in QUARANTINED_TRAIN_TASKS],
                key=lambda x: (x["scenario"], x["task_idx"]),
            ),
            "matches_expected_three": sorted(
                [(d["scenario"], int(d["task_idx"])) for d in quarantined_detail]
            )
            == sorted(list(QUARANTINED_TRAIN_TASKS)),
        },
    }


def compute_prefix_sampling_repro(
    clean_payload: Mapping[str, Any],
    train_rows: Sequence[Mapping[str, Any]],
    unseen_rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[tuple[str, int]]]:
    details = clean_payload.get("details")
    s1 = {str(d.get("scenario")): d for d in details if isinstance(d, Mapping) and d.get("stage1_pass")}
    unseen_envs = sorted({str(r.get("scenario", "")) for r in unseen_rows})
    text_by_pair = _task_text_lookup(train_rows, unseen_rows)
    strict_clean_by_env: dict[str, set[int]] = {}
    for sc in unseen_envs:
        strict, _ = _strict_clean_task_ids(s1.get(sc, {}), text_by_pair=text_by_pair)
        strict_clean_by_env[sc] = strict

    expected_pairs: set[tuple[str, int]] = set()
    first_10 = unseen_envs[:10]
    for pos, sc in enumerate(unseen_envs):
        take = 4 if pos < 10 else 3
        for idx in sorted(strict_clean_by_env[sc])[:take]:
            expected_pairs.add((sc, idx))
    frozen_pairs = {(str(r["scenario"]), int(r["task_idx"])) for r in unseen_rows}
    frozen_pairs_list = sorted(frozen_pairs)
    all_clean_unseen_pairs = sorted(
        (sc, idx) for sc in unseen_envs for idx in strict_clean_by_env[sc]
    )
    unused = sorted(set(all_clean_unseen_pairs) - frozen_pairs)
    unused_digest = hashlib.sha256(
        json.dumps(unused, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    train_pairs = {(str(r["scenario"]), int(r["task_idx"])) for r in train_rows}
    heldout_train_overlap = {
        "scenario": len({sc for sc, _ in unused} & {sc for sc, _ in train_pairs}),
        "exact_pair": len(set(unused) & train_pairs),
    }
    all_unseen_clean_pair_set = {tuple(p) for p in all_clean_unseen_pairs}
    report = {
        "rows": len(unseen_rows),
        "envs": len(unseen_envs),
        "all_rows_strictly_clean": frozen_pairs <= all_unseen_clean_pair_set,
        "clean_fraction": (
            len(frozen_pairs & all_unseen_clean_pair_set) / len(frozen_pairs) if frozen_pairs else 0.0
        ),
        "rule": (
            "sorted 80 unseen scenarios: first 10 scenarios take smallest 4 sorted "
            "clean task_idx; remaining 70 scenarios take smallest 3 sorted clean task_idx "
            "(10*4 + 70*3 = 250)"
        ),
        "first_10_scenarios": first_10,
        "rows_from_first_10": sum(1 for sc, _ in expected_pairs if sc in set(first_10)),
        "rows_from_remaining_70": sum(1 for sc, _ in expected_pairs if sc not in set(first_10)),
        "expected_rows": len(expected_pairs),
        "matches_frozen_row_for_row": expected_pairs == frozen_pairs,
        "row_order_matches_frozen_order": [tuple(x) for x in frozen_pairs_list]
        == sorted(expected_pairs),
        "frozen_row_count": len(frozen_pairs),
        "all_clean_unseen_count": len(all_clean_unseen_pairs),
        "unused_heldout_clean_count": len(unused),
        "unused_heldout_clean_sha256": unused_digest,
        "unused_heldout_clean_tasks": [[sc, idx] for sc, idx in unused],
        "unused_heldout_vs_train_overlap": heldout_train_overlap,
    }
    return report, unused


def audit_table_tool_overlap_for_variants(
    *,
    awm_data_dir: str | Path | None,
    train_scenarios: Sequence[str],
    unseen_scenarios: Sequence[str],
) -> dict[str, Any]:
    provenance = {
        "table_tool_names_available_locally": False,
        "local_checked_fields": [
            "scenario",
            "schema_sig",
            "exact_normalized_task",
            "word_level_13gram_regex_alnum",
            "word_level_13gram_whitespace",
        ],
        "awm_data_dir_checked": False,
        "awm_data_dir": str(awm_data_dir) if awm_data_dir else None,
        "why_local_unavailable": (
            "awm_clean_1000.json stores only scenario/syntax/db/clean task indices and "
            "frozen CSVs store only scenario/task_idx/task/schema_sig/num_tables/num_tools; "
            "per-table and per-tool name lists exist only in Colab awm_data/."
        ),
    }
    if awm_data_dir is None:
        return {
            "provenance": provenance,
            "overlap": {
                "checked": False,
                "exact_table_set_overlap": None,
                "exact_tool_set_overlap": None,
                "exact_table_set_signature_overlap": None,
                "exact_tool_set_signature_overlap": None,
                "table_name_jaccard": None,
                "tool_name_jaccard": None,
                "awm_data_dir_checked": False,
                "reason": "awm_data_dir_not_provided_local_table_tool_names_unavailable",
            },
        }
    required = sorted(set(train_scenarios) | set(unseen_scenarios))
    names = load_awm_table_tool_names(awm_data_dir, required)
    overlap = compute_table_tool_overlap(names, train_scenarios, unseen_scenarios)
    provenance["table_tool_names_available_locally"] = True
    provenance["awm_data_dir_checked"] = True
    provenance["coverage"] = {
        "required_scenarios": len(required),
        "train_scenarios": len(set(train_scenarios)),
        "unseen_scenarios": len(set(unseen_scenarios)),
    }
    return {"provenance": provenance, "overlap": overlap}


def run_audit(
    *,
    out_dir: str | Path,
    awm_data_dir: str | Path | None = None,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_csv = FROZEN_DIR / "awm_train_candidates.csv"
    unseen_csv = FROZEN_DIR / "awm_unseen_250.csv"
    expected_path = FROZEN_DIR / "EXPECTED_SHA256.txt"
    clean_json_path = DEFAULT_CLEAN_JSON

    expected = parse_expected_sha256(expected_path)
    train_sha = sha256_file(train_csv)
    unseen_sha = sha256_file(unseen_csv)
    clean_sha = sha256_file(clean_json_path)
    frozen_ok = (
        expected.get("awm_train_candidates.csv") == train_sha
        and expected.get("awm_unseen_250.csv") == unseen_sha
    )
    clean_ok = clean_sha == EXPECTED_CLEAN_JSON_SHA256

    train_rows = load_frozen_csv(train_csv)
    unseen_rows = load_frozen_csv(unseen_csv)
    clean_payload = json.loads(clean_json_path.read_text(encoding="utf-8"))
    clean_rows_effective, _quarantined_rows = filter_quarantined_train_rows(train_rows)

    cleaning = compute_cleaning_repro(clean_payload, train_rows, unseen_rows)
    prefix_report, unused_heldout = compute_prefix_sampling_repro(clean_payload, train_rows, unseen_rows)

    unseen_all_clean_rows = [
        {
            "scenario": sc,
            "task_idx": idx,
            "task": "",
            "schema_sig": "",
        }
        for sc, idx in []
    ]
    # Build all-656 unseen clean rows with frozen task fields where available;
    # task/schema metadata is scenario-level in the frozen CSV, but the held-out
    # 406 rows have no task text locally in awm_clean_1000.json (only task_idx).
    # For overlap audit we still include all frozen unseen rows for task/schema
    # checks and keep the 250 frozen task texts for text checks; the audit of
    # the 656-unseen clean set is scenario/schema/task-index complete and the
    # task-text checks use the 250 available unseen task texts (the local
    # artifact does not store held-out task texts; recorded truthfully).
    unseen_250_map = {(str(r["scenario"]), int(r["task_idx"])): dict(r) for r in unseen_rows}
    unseen_scenario_schema: dict[str, str] = {}
    for r in unseen_rows:
        unseen_scenario_schema.setdefault(str(r["scenario"]), str(r.get("schema_sig", "")))
    for sc, idx in prefix_report["unused_heldout_clean_tasks"]:
        unseen_all_clean_rows.append(
            {
                "scenario": sc,
                "task_idx": idx,
                "task": "",
                "schema_sig": unseen_scenario_schema.get(sc, ""),
                "task_text_available": False,
            }
        )
    # Deduplicate / keep all 656 clean unseen rows for structural overlap audit.
    seen_pairs = set()
    unseen_all_rows_final: list[dict[str, Any]] = []
    for r in list(unseen_rows) + unseen_all_clean_rows:
        key = (str(r["scenario"]), int(r["task_idx"]))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        unseen_all_rows_final.append(r)
    # For exact 13-gram text audit, only the 250 frozen unseen tasks carry task
    # text locally; record held-out text availability honestly.
    train_scenarios = sorted({str(r["scenario"]) for r in train_rows})
    unseen_scenarios = sorted({str(r["scenario"]) for r in unseen_rows})
    tt = audit_table_tool_overlap_for_variants(
        awm_data_dir=awm_data_dir,
        train_scenarios=train_scenarios,
        unseen_scenarios=unseen_scenarios,
    )

    variants: dict[str, dict[str, Any]] = {}
    variant_specs = [
        ("train_raw_6107_vs_unseen_250", train_rows, unseen_rows),
        ("train_quarantined_clean_6104_vs_unseen_250", clean_rows_effective, unseen_rows),
        ("train_raw_6107_vs_unseen_all_clean_656", train_rows, unseen_all_rows_final),
        ("train_quarantined_clean_6104_vs_unseen_all_clean_656", clean_rows_effective, unseen_all_rows_final),
    ]
    for name, tr, un in variant_specs:
        rec = overlap_counts(tr, un)
        rec["exact_table_tool_overlap"] = dict(tt["overlap"])
        variants[name] = rec

    heldout_overlap = overlap_counts(clean_rows_effective, [
        {"scenario": sc, "task_idx": idx, "task": "", "schema_sig": unseen_scenario_schema.get(sc, "")}
        for sc, idx in unused_heldout
    ])

    # Note on 13-gram audit for all-656: only 250 unseen task texts exist locally.
    unseen_text_coverage = {
        "frozen_unseen_250_task_texts_available": True,
        "heldout_406_task_texts_available_locally": False,
        "heldout_406_note": (
            "awm_clean_1000.json stores only clean task indices; held-out 406 task texts "
            "are not available locally. Word-level 13-gram audit is exact on frozen 250 "
            "unseen task texts; --awm-data-dir can extend schema/table/tool checks on Colab."
        ),
    }

    checks = {
        "frozen_sha256_ok": bool(frozen_ok),
        "awm_clean_1000_sha256_ok": bool(clean_ok),
        "clean_environments_815": cleaning["clean_environments"] == 815,
        "unique_total_tasks_8150": cleaning["deduplicated_unique_total_tasks"] == 8150,
        "raw_task_records_8159": cleaning["raw_task_records"] == 8159,
        "duplicate_verifier_envs_8": cleaning["environments_with_duplicate_verifiers"]
        == EXPECTED_DUPLICATE_VERIFIER_ENVS,
        "null_action_fp_1387": cleaning["null_action_fp_count"] == 1387
        and cleaning["null_action_fp_summary_stage2"] == 1387,
        "verifier_errors_2": cleaning["verifier_error_count"] == 2
        and cleaning["verifier_errors_summary_stage2"] == 2,
        "malformed_short_tasks_1": cleaning["malformed_short_task_count"] == 1,
        "unique_clean_6760_excludes_malformed": cleaning["unique_clean_tasks"] == 6760,
        "split_6104_656": cleaning["split"]["train"]["unique_clean_tasks"] == 6104
        and cleaning["split"]["unseen"]["unique_clean_tasks"] == 656,
        "partition_accounting_consistent": cleaning["partition_accounting"]["consistent"] is True,
        "quarantine_6107_to_6104": cleaning["runtime_quarantine"]["input_rows"] == 6107
        and cleaning["runtime_quarantine"]["effective_clean_rows"] == 6104
        and cleaning["runtime_quarantine"]["quarantined_count"] == 3,
        "unseen_250_clean": prefix_report["rows"] == 250
        and prefix_report["all_rows_strictly_clean"] is True,
        "prefix_rule_10x4_70x3_matches": prefix_report["matches_frozen_row_for_row"] is True,
        "unused_heldout_clean_406": prefix_report["unused_heldout_clean_count"] == 406,
        "zero_overlap_all_checked_variants": all(
            v["scenario_overlap"] == 0
            and v["schema_sig_overlap"] == 0
            and v["exact_normalized_task_overlap"] == 0
            and v["word_level_13gram_overlap"] == 0
            for v in variants.values()
        ),
        "heldout_406_zero_train_overlap": heldout_overlap["scenario_overlap"] == 0,
    }
    table_tool_check: dict[str, Any] = {
        "checked": bool(tt["overlap"]["checked"]),
        "passed": None,
    }
    if tt["overlap"]["checked"]:
        table_tool_pass = (
            tt["overlap"]["exact_table_set_signature_overlap"] == 0
            and tt["overlap"]["exact_tool_set_signature_overlap"] == 0
        )
        table_tool_check["passed"] = bool(table_tool_pass)
        checks["table_tool_exact_set_overlap_zero"] = bool(table_tool_pass)

    prov = collect_git_provenance(REPO_ROOT)
    payload: dict[str, Any] = {
        "schema_version": "gate7_repro_audit_v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": prov["git_head"],
        "git_head_short": prov["git_head_short"],
        "git_dirty": prov["git_dirty"],
        "git_error": prov["git_error"],
        "inputs": {
            "awm_train_candidates_csv": {
                "path": str(train_csv),
                "sha256": train_sha,
                "expected_sha256": expected.get("awm_train_candidates.csv"),
                "ok": train_sha == expected.get("awm_train_candidates.csv"),
                "rows": len(train_rows),
            },
            "awm_unseen_250_csv": {
                "path": str(unseen_csv),
                "sha256": unseen_sha,
                "expected_sha256": expected.get("awm_unseen_250.csv"),
                "ok": unseen_sha == expected.get("awm_unseen_250.csv"),
                "rows": len(unseen_rows),
            },
            "expected_sha256_txt": {
                "path": str(expected_path),
                "sha256": sha256_file(expected_path),
                "entries": expected,
            },
            "awm_clean_1000_json": {
                "path": str(clean_json_path),
                "sha256": clean_sha,
                "expected_sha256": EXPECTED_CLEAN_JSON_SHA256,
                "ok": clean_ok,
            },
            "awm_data_dir": str(awm_data_dir) if awm_data_dir else None,
        },
        "frozen_integrity": {
            "ok": bool(frozen_ok),
            "expected_sha256_txt_sha256": sha256_file(expected_path),
            "train_csv_sha256": train_sha,
            "unseen_csv_sha256": unseen_sha,
        },
        "cleaning_repro": cleaning,
        "unseen_250_prefix_sampling": prefix_report,
        "unseen_text_coverage": unseen_text_coverage,
        "overlap_audits": {
            "normalization_rules": {
                "word_level_13gram": {
                    "n": WORD_13GRAM_N,
                    "regex_alnum": "lowercase regex [a-z0-9]+ word tokens; sliding 13-word shingles",
                    "whitespace": "lowercase whitespace-split word tokens; sliding 13-word shingles",
                },
                "exact_normalized_task": "lowercase + collapse whitespace",
                "schema_sig": "exact string equality",
            },
            "variants": variants,
            "heldout_406_vs_train_quarantined_clean": heldout_overlap,
        },
        "table_tool_names_provenance": tt["provenance"],
        "table_tool_overlap": tt["overlap"],
        "checks": checks,
        "table_tool_overlap_check": table_tool_check,
        "ok": all(bool(v) for v in checks.values()) and (
            table_tool_check["passed"] is not False
        ),
    }
    report_path = out_path / "gate7_repro_audit.json"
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
        "key_metrics": {
            "clean_environments": cleaning["clean_environments"],
            "raw_task_records": cleaning["raw_task_records"],
            "deduplicated_unique_total_tasks": cleaning["deduplicated_unique_total_tasks"],
            "unique_clean_tasks": cleaning["unique_clean_tasks"],
            "null_action_fp": cleaning["null_action_fp_count"],
            "verifier_errors": cleaning["verifier_error_count"],
            "malformed_short_tasks": cleaning["malformed_short_task_count"],
            "train_clean_6104": cleaning["split"]["train"]["unique_clean_tasks"],
            "unseen_clean_656": cleaning["split"]["unseen"]["unique_clean_tasks"],
            "quarantine_6107_to_6104": [
                cleaning["runtime_quarantine"]["input_rows"],
                cleaning["runtime_quarantine"]["effective_clean_rows"],
            ],
            "prefix_250": prefix_report["matches_frozen_row_for_row"],
            "unused_heldout_clean_406": prefix_report["unused_heldout_clean_count"],
            "word_13gram_overlap": max(
                v["word_level_13gram_overlap"] for v in variants.values()
            ),
            "table_tool_checked": bool(tt["overlap"]["checked"]),
        },
    }
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Evidence output directory (default: docs/impl_notes/runs/gate7_audit/evidence)",
    )
    ap.add_argument(
        "--awm-data-dir",
        type=Path,
        default=None,
        help="Optional AWM data dir (e.g. /content/awm_data) for exact table/tool name audit",
    )
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = run_audit(out_dir=args.out_dir, awm_data_dir=args.awm_data_dir)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if summary.get("ok") and summary["manifest_verify"].get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
