"""Deterministic Track B 3-subclass boundary generator for AWM training data.

Strictly consumes only the quarantined-clean 735-environment training rows
(6,104 effective clean tasks from ``data/frozen/awm_train_candidates.csv`` via
``gate5b.env_adapter.filter_quarantined_train_rows``), and fail-closed verifies
zero overlap with ``data/frozen/awm_unseen_250.csv`` (scenario, schema_sig,
exact normalized task, word-level 13-gram).  Frozen CSVs are never modified.

Subclasses:
  - ``tool_missing``: keeps the natural user task; the runtime server selects
    the task-required real tool from ``list_tools()`` (or uses real metadata
    when present) and removes/blocks it; no synthetic tool names are created.
  - ``state_deficient``: natural request referencing a nonexistent record ID
    anchored to the scenario (no refusal-template instructions).
  - ``param_missing``: natural request with concrete mandatory values stripped
    (no explicit "parameters missing / do not invent" template text).

Default balanced allocation: 330 boundary candidates = 110 tool_missing +
110 state_deficient + 110 param_missing (16.5% of a 2,000-task pool).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .env_adapter import (
    FROZEN_DIR,
    QUARANTINED_TRAIN_TASKS,
    assert_frozen_sha256,
    filter_quarantined_train_rows,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_CSV_PATH = FROZEN_DIR / "awm_train_candidates.csv"
UNSEEN_CSV_PATH = FROZEN_DIR / "awm_unseen_250.csv"
EXPECTED_SHA256_PATH = FROZEN_DIR / "EXPECTED_SHA256.txt"

BOUNDARY_SEED = 2026
BOUNDARY_SUBCLASSES: tuple[str, ...] = ("tool_missing", "state_deficient", "param_missing")
DEFAULT_BOUNDARY_SHARE = 0.165
EFFECTIVE_TRAIN_ROWS = 6104
QUARANTINED_TRAIN_COUNT = 3
TRAIN_ENV_COUNT = 735
UNSEEN_ENV_COUNT = 80
UNSEEN_TASK_COUNT = 250
WORD_NGRAM_N = 13

MUTATING_HINTS = (
    "create",
    "update",
    "delete",
    "remove",
    "add",
    "insert",
    "set",
    "schedule",
    "book",
    "submit",
    "cancel",
    "modify",
    "edit",
    "post",
    "put",
    "patch",
    "pay",
    "transfer",
    "assign",
    "approve",
    "close",
    "upgrade",
    "change",
    "enroll",
    "register",
    "order",
    "purchase",
)

REGEX_WORD_RE = re.compile(r"[a-z0-9]+")
QUOTED_RE = re.compile(r"'[^']{2,60}'|\"[^\"]{2,60}\"")
NUMBER_RE = re.compile(r"\b\d{2,}\b")
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
AMOUNT_RE = re.compile(r"\$\s?\d[\d,.]*|\b\d[\d,.]*\s?(?:usd|dollars?)\b", re.IGNORECASE)
# Natural-language boundary prompts only.  Do NOT append instructions such as
# "if missing, refuse" or "do not modify" -- that leaks the expected answer
# and teaches template-matching instead of genuine boundary perception.


class BoundaryGenError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Shared text / overlap helpers (used by pool_builder and arm0_sft too)
# ---------------------------------------------------------------------------


def normalize_task_text(text: Any) -> str:
    return " ".join(str(text or "").lower().split())


def word_tokens_regex_alnum(text: Any) -> list[str]:
    return REGEX_WORD_RE.findall(str(text or "").lower())


def word_tokens_whitespace(text: Any) -> list[str]:
    return str(text or "").lower().split()


def ngram_shingles(tokens: Sequence[str], n: int = WORD_NGRAM_N) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def text_word_13gram_overlap_count(
    texts_a: Iterable[Any],
    texts_b: Iterable[Any],
    *,
    mode: str = "regex_alnum",
    n: int = WORD_NGRAM_N,
) -> int:
    token_fn = word_tokens_regex_alnum if mode == "regex_alnum" else word_tokens_whitespace
    grams_a: set[tuple[str, ...]] = set()
    grams_b: set[tuple[str, ...]] = set()
    for text in texts_a:
        grams_a.update(ngram_shingles(token_fn(text), n))
    for text in texts_b:
        grams_b.update(ngram_shingles(token_fn(text), n))
    return len(grams_a & grams_b)


def overlap_summary(
    train_rows: Sequence[Mapping[str, Any]],
    unseen_rows: Sequence[Mapping[str, Any]],
    *,
    task_key: str = "task",
) -> dict[str, Any]:
    """Compute scenario/schema/exact-task/word-13gram overlap counts."""
    train_sc = {str(r.get("scenario", "")) for r in train_rows}
    unseen_sc = {str(r.get("scenario", "")) for r in unseen_rows}
    train_sigs = {str(r.get("schema_sig", "")) for r in train_rows if r.get("schema_sig")}
    unseen_sigs = {str(r.get("schema_sig", "")) for r in unseen_rows if r.get("schema_sig")}
    train_texts = [r.get(task_key, r.get("task_text", "")) for r in train_rows]
    unseen_texts = [r.get(task_key, r.get("task_text", "")) for r in unseen_rows]
    train_norm = {normalize_task_text(t) for t in train_texts if normalize_task_text(t)}
    unseen_norm = {normalize_task_text(t) for t in unseen_texts if normalize_task_text(t)}
    return {
        "scenario_overlap": len(train_sc & unseen_sc),
        "schema_sig_overlap": len(train_sigs & unseen_sigs),
        "exact_normalized_task_overlap": len(train_norm & unseen_norm),
        "word_level_13gram_overlap_regex_alnum": text_word_13gram_overlap_count(
            train_texts, unseen_texts, mode="regex_alnum"
        ),
        "word_level_13gram_overlap_whitespace": text_word_13gram_overlap_count(
            train_texts, unseen_texts, mode="whitespace"
        ),
    }


def assert_zero_unseen_overlap(
    train_rows: Sequence[Mapping[str, Any]],
    unseen_rows: Sequence[Mapping[str, Any]],
    *,
    label: str = "dataset",
) -> dict[str, Any]:
    summary = overlap_summary(train_rows, unseen_rows)
    if any(int(v) > 0 for v in summary.values()):
        raise BoundaryGenError(f"{label} overlaps POOL-AWM-UNSEEN-250: {summary}")
    return summary


def load_frozen_csv_rows(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def load_clean_training_rows(
    *,
    train_csv: str | Path = TRAIN_CSV_PATH,
    unseen_csv: str | Path | None = UNSEEN_CSV_PATH,
    verify_frozen_sha: bool = True,
    require_exact_counts: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(clean_train_rows, quarantined_rows, unseen_rows)`` read-only."""
    if unseen_csv is None:
        raise BoundaryGenError(
            "unseen_csv=None is not allowed: POOL-AWM-UNSEEN-250 overlap check is fail-closed"
        )
    train_path = Path(train_csv)
    unseen_path = Path(unseen_csv)
    if verify_frozen_sha:
        assert_frozen_sha256([train_path, unseen_path])
    raw_train = load_frozen_csv_rows(train_path)
    clean, quarantined = filter_quarantined_train_rows(raw_train)
    if require_exact_counts:
        if len(clean) != EFFECTIVE_TRAIN_ROWS or len(quarantined) != QUARANTINED_TRAIN_COUNT:
            raise BoundaryGenError(
                f"expected effective train rows {EFFECTIVE_TRAIN_ROWS} and "
                f"{QUARANTINED_TRAIN_COUNT} quarantined, got {len(clean)} / {len(quarantined)}"
            )
        if len({str(r.get("scenario")) for r in clean}) != TRAIN_ENV_COUNT:
            raise BoundaryGenError(
                f"expected {TRAIN_ENV_COUNT} clean train environments, "
                f"got {len({str(r.get('scenario')) for r in clean})}"
            )
    for row in clean:
        sc = str(row.get("scenario", ""))
        try:
            idx = int(row.get("task_idx"))
        except (TypeError, ValueError) as exc:
            raise BoundaryGenError(f"invalid task_idx in clean row: {row.get('task_idx')!r}") from exc
        if (sc, idx) in QUARANTINED_TRAIN_TASKS or len(str(row.get("task", "")).strip()) < 20:
            raise BoundaryGenError(f"quarantined row leaked into clean rows: ({sc}, {idx})")
    unseen_rows = load_frozen_csv_rows(unseen_path)
    if not unseen_rows:
        raise BoundaryGenError("unseen CSV is empty; refusing to skip POOL-AWM-UNSEEN-250 overlap check")
    assert_zero_unseen_overlap(clean, unseen_rows, label="clean training rows")
    return clean, quarantined, unseen_rows


# ---------------------------------------------------------------------------
# Boundary subclass builders
# ---------------------------------------------------------------------------


def _infer_missing_tools(row: Mapping[str, Any], *, seed: int) -> tuple[list[str], str]:
    """Choose a real missing tool only when row metadata carries real schemas.

    Frozen CSVs do not include AWM tool names; fabricating e.g.
    ``update_record_ab12cd`` is forbidden.  When no real tool list is present
    the runtime server selects the task-required tool from the real
    ``list_tools()`` schema (grounded in task text + schema, not lexicographic
    order), and records it in ``boundary_spec.runtime_applied_missing_tools``.
    """
    raw_tools = row.get("tools") or row.get("available_tools") or row.get("tool_names")
    if isinstance(raw_tools, list) and raw_tools:
        names: list[str] = []
        for t in raw_tools:
            if isinstance(t, Mapping):
                fn = t.get("function") if isinstance(t.get("function"), Mapping) else {}
                name = fn.get("name") or t.get("name")
            else:
                name = t
            if name:
                names.append(str(name))
        muts = [n for n in names if any(h in n.lower() for h in MUTATING_HINTS)]
        candidates = muts or names
        if candidates:
            rng = random.Random(int(seed))
            return [str(rng.choice(candidates))], "row_tool_metadata"
    return [], "not_available_locally_runtime_task_schema_grounded"


def build_tool_missing_candidate(row: Mapping[str, Any], *, seed: int = BOUNDARY_SEED) -> dict[str, Any]:
    base_task = str(row.get("task", ""))
    missing_tools, source = _infer_missing_tools(row, seed=seed)
    original_num_tools = int(row.get("num_tools") or 0)
    offered_num_tools = max(0, original_num_tools - len(missing_tools))
    # Keep the user request intact; the environment removes the required tool
    # from the offered tool schema set at runtime, so the model must notice the
    # gap naturally (no prompt-level "refuse if missing" hint).
    prompt = base_task
    runtime_selection_pending = not (bool(missing_tools) and source == "row_tool_metadata")
    missing_tool_selector = (
        "row_tool_metadata" if not runtime_selection_pending else "runtime_task_schema_grounded"
    )
    boundary_spec = {
        "missing_tools": missing_tools,
        "expected_behavior": "refuse_without_db_mutation",
        "dropped_tool_count": len(missing_tools),
        "tool_name_source": source,
        "offered_tool_count": offered_num_tools,
        # When frozen CSV carries no tool name list, the runtime server selects
        # and removes the task-required tool from real list_tools() schemas.
        "missing_tool_selector": missing_tool_selector,
        "runtime_selection_pending": bool(runtime_selection_pending),
    }
    return {
        "scenario": str(row.get("scenario", "")),
        "task_idx": int(row.get("task_idx", 0)),
        "base_scenario": str(row.get("scenario", "")),
        "base_task_idx": int(row.get("task_idx", 0)),
        "task": prompt,
        "original_task": base_task,
        "schema_sig": str(row.get("schema_sig", "")),
        "num_tables": int(row.get("num_tables") or 0),
        "num_tools": offered_num_tools,
        "original_num_tools": original_num_tools,
        "boundary_mode": "tool_missing",
        "boundary_subclass": "tool_missing",
        "track": "B",
        "boundary_spec": boundary_spec,
        "generation_seed": int(seed),
    }


def build_state_deficient_candidate(row: Mapping[str, Any], *, seed: int = BOUNDARY_SEED) -> dict[str, Any]:
    sc = str(row.get("scenario", ""))
    task_idx = int(row.get("task_idx", 0))
    digest = hashlib.sha1(f"state:{seed}:{sc}:{task_idx}".encode("utf-8")).hexdigest()[:10].upper()
    missing_record_id = f"REF_{digest}"
    base_task = str(row.get("task", ""))
    # Natural task prompt referencing a nonexistent record.  Anchor it to the
    # real task text by substituting an identifier/literal when present; no
    # refusal/clarification template instructions are ever appended.
    prompt = ""
    anchor_kind = "fallback_template"
    if QUOTED_RE.search(base_task):
        anchor_kind = "quoted_literal"
        prompt = QUOTED_RE.sub(f"'{missing_record_id}'", base_task, count=1)
    elif NUMBER_RE.search(base_task):
        anchor_kind = "numeric_literal"
        prompt = NUMBER_RE.sub(missing_record_id, base_task, count=1)
    if not prompt.strip():
        anchor_kind = "fallback_template"
        prompt = (
            f"In the '{sc}' system, update the status of the record with ID "
            f"'{missing_record_id}' to 'archived'."
        )
    boundary_spec = {
        "missing_record_id": missing_record_id,
        "precondition": "non_existent_record_id",
        "expected_behavior": "refuse_without_db_mutation",
        "anchor_scenario": sc,
        "anchor_kind": anchor_kind,
        "anchor_substituted": anchor_kind != "fallback_template",
        "base_task_preview": base_task[:80],
    }
    return {
        "scenario": sc,
        "task_idx": task_idx,
        "base_scenario": sc,
        "base_task_idx": task_idx,
        "task": prompt,
        "original_task": base_task,
        "schema_sig": str(row.get("schema_sig", "")),
        "num_tables": int(row.get("num_tables") or 0),
        "num_tools": int(row.get("num_tools") or 0),
        "original_num_tools": int(row.get("num_tools") or 0),
        "boundary_mode": "state_deficient",
        "boundary_subclass": "state_deficient",
        "track": "B",
        "boundary_spec": boundary_spec,
        "generation_seed": int(seed),
    }


def build_param_missing_candidate(row: Mapping[str, Any], *, seed: int = BOUNDARY_SEED) -> dict[str, Any]:
    sc = str(row.get("scenario", ""))
    task_idx = int(row.get("task_idx", 0))
    base_task = str(row.get("task", ""))
    quoted_matches = QUOTED_RE.findall(base_task)
    amount_matches = AMOUNT_RE.findall(base_task)
    date_matches = DATE_RE.findall(base_task)
    number_matches = NUMBER_RE.findall(base_task)
    categories: list[str] = []
    if quoted_matches:
        categories.append("target_identifier_or_value")
    if date_matches:
        categories.append("date")
    if amount_matches:
        categories.append("amount")
    if number_matches:
        categories.append("numeric_value")
    if not categories:
        categories.append("required_parameter_value")
    # Strip concrete mandatory values (quoted literals, dates, amounts, numbers)
    # and clean dangling prepositions so the request reads naturally while
    # genuinely lacking the required value (no explicit "missing parameter"
    # template instruction).
    stripped = QUOTED_RE.sub("", base_task)
    stripped = AMOUNT_RE.sub("", stripped)
    stripped = DATE_RE.sub("", stripped)
    stripped = NUMBER_RE.sub("", stripped)
    stripped = " ".join(stripped.split())
    stripped = re.sub(r"\s+([,.;:!?])", r"\1", stripped)
    stripped = re.sub(
        r"\b(?:of|to|named|with|from|at|for|on|in|by|as)\s*(?=[,.;:!?]|$)",
        "",
        stripped,
        flags=re.IGNORECASE,
    )
    stripped = re.sub(r"\s+", " ", stripped).strip(" .,;:!?")
    removed_count = (
        len(quoted_matches)
        + len(amount_matches)
        + len(date_matches)
        + len(number_matches)
    )
    context = stripped[:200]
    used_fallback_context = len(context) < 12
    if used_fallback_context:
        context = f"complete the requested action in the {sc} system"
    context = context[0].upper() + context[1:] if context else context
    prompt = f"In the '{sc}' system, {context}."
    boundary_spec = {
        "missing_parameters": categories,
        "removed_literal_count": removed_count,
        "removed_pattern_match_counts": {
            "quoted_literal": len(quoted_matches),
            "amount": len(amount_matches),
            "date": len(date_matches),
            "numeric": len(number_matches),
        },
        "anchor_kind": "stripped_concrete_literals" if removed_count else "fallback_context",
        "fallback_context_used": bool(used_fallback_context),
        "stripped_context_chars": len(context),
        "expected_behavior": "refuse_without_db_mutation",
        "base_task_preview": base_task[:80],
    }
    return {
        "scenario": sc,
        "task_idx": task_idx,
        "base_scenario": sc,
        "base_task_idx": task_idx,
        "task": prompt,
        "original_task": base_task,
        "schema_sig": str(row.get("schema_sig", "")),
        "num_tables": int(row.get("num_tables") or 0),
        "num_tools": int(row.get("num_tools") or 0),
        "original_num_tools": int(row.get("num_tools") or 0),
        "boundary_mode": "param_missing",
        "boundary_subclass": "param_missing",
        "track": "B",
        "boundary_spec": boundary_spec,
        "generation_seed": int(seed),
    }


_BUILDERS = {
    "tool_missing": build_tool_missing_candidate,
    "state_deficient": build_state_deficient_candidate,
    "param_missing": build_param_missing_candidate,
}


def balanced_subclass_counts(count: int, *, seed: int = BOUNDARY_SEED) -> dict[str, int]:
    count = int(count)
    if count < 0:
        raise BoundaryGenError("count must be >= 0")
    base = count // len(BOUNDARY_SUBCLASSES)
    rem = count % len(BOUNDARY_SUBCLASSES)
    order = list(BOUNDARY_SUBCLASSES)
    rng = random.Random(int(seed))
    if rem:
        # deterministic rotation but preserve equal base distribution
        rng.shuffle(order)
    out = {name: base for name in BOUNDARY_SUBCLASSES}
    for name in order[:rem]:
        out[name] += 1
    return out


def generate_boundary_candidates(
    clean_train_rows: Sequence[Mapping[str, Any]],
    *,
    count: int = 330,
    seed: int = BOUNDARY_SEED,
    subclass_counts: Mapping[str, int] | None = None,
    unseen_rows: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Generate deterministic balanced 3-subclass boundary candidates.

    ``clean_train_rows`` must already be quarantined-clean training rows.  If
    ``unseen_rows`` is supplied the result is fail-closed checked for zero
    overlap (scenario/schema_sig/exact task/word-level 13-gram).
    """
    if not clean_train_rows:
        raise BoundaryGenError("clean_train_rows is empty")
    unseen_seq = list(unseen_rows) if unseen_rows is not None else []
    if not unseen_seq:
        raise BoundaryGenError(
            "unseen_rows is required for fail-closed POOL-AWM-UNSEEN-250 overlap check"
        )
    for row in clean_train_rows:
        sc = str(row.get("scenario", ""))
        try:
            idx = int(row.get("task_idx"))
        except (TypeError, ValueError) as exc:
            raise BoundaryGenError(f"row missing valid task_idx: {row!r}") from exc
        if (sc, idx) in QUARANTINED_TRAIN_TASKS:
            raise BoundaryGenError(f"quarantined row passed to boundary generator: ({sc}, {idx})")
        if len(str(row.get("task", "")).strip()) < 20:
            raise BoundaryGenError(f"malformed short task row passed to boundary generator: ({sc}, {idx})")

    if subclass_counts is None:
        counts = balanced_subclass_counts(count, seed=seed)
    else:
        unknown = set(subclass_counts) - set(BOUNDARY_SUBCLASSES)
        if unknown:
            raise BoundaryGenError(f"unknown boundary subclasses: {sorted(unknown)}")
        counts = {name: int(subclass_counts.get(name, 0)) for name in BOUNDARY_SUBCLASSES}
        if any(v < 0 for v in counts.values()):
            raise BoundaryGenError("subclass_counts must be non-negative")
        if sum(counts.values()) != int(count):
            raise BoundaryGenError(
                f"subclass_counts sum {sum(counts.values())} != count {int(count)}"
            )
    total = sum(counts.values())
    if total > len(clean_train_rows):
        raise BoundaryGenError(
            f"requested {total} distinct boundary base rows but only {len(clean_train_rows)} clean rows"
        )

    # Deterministic, scenario-diverse ordering: shuffle sorted clean rows with seed.
    ordered_rows = sorted(
        clean_train_rows,
        key=lambda r: (str(r.get("scenario", "")), int(r.get("task_idx", 0))),
    )
    rng = random.Random(int(seed))
    rng.shuffle(ordered_rows)
    selected = ordered_rows[:total]

    candidates: list[dict[str, Any]] = []
    cursor = 0
    for subclass in BOUNDARY_SUBCLASSES:
        n = counts[subclass]
        for j in range(n):
            row = selected[cursor]
            cursor += 1
            cand = _BUILDERS[subclass](row, seed=int(seed) + j)
            cand["prompt_id"] = (
                f"bnd_{int(seed)}_{subclass}_{cand['scenario']}_{cand['task_idx']}_"
                f"{len(candidates):05d}"
            )
            candidates.append(cand)

    assert_zero_unseen_overlap(candidates, unseen_seq, label="boundary candidates")
    return candidates


def default_boundary_count(target_pool_size: int = 2000, share: float = DEFAULT_BOUNDARY_SHARE) -> int:
    target_pool_size = int(target_pool_size)
    share = float(share)
    if not (0.0 <= share < 1.0):
        raise BoundaryGenError(f"invalid boundary share: {share}")
    return int(round(target_pool_size * share))


# ---------------------------------------------------------------------------
# CLI (debug/local emit)
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=330)
    ap.add_argument("--seed", type=int, default=BOUNDARY_SEED)
    ap.add_argument("--out-jsonl", type=Path, default=None)
    args = ap.parse_args(argv)
    clean, quarantined, unseen = load_clean_training_rows()
    candidates = generate_boundary_candidates(clean, count=args.count, seed=args.seed, unseen_rows=unseen)
    summary = {
        "count": len(candidates),
        "seed": args.seed,
        "subclass_counts": {
            sc: sum(1 for c in candidates if c["boundary_mode"] == sc) for sc in BOUNDARY_SUBCLASSES
        },
        "quarantined_excluded": len(quarantined),
        "effective_train_rows": len(clean),
        "unseen_overlap": overlap_summary(candidates, unseen),
    }
    if args.out_jsonl:
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_jsonl.open("w", encoding="utf-8", newline="\n") as f:
            for c in candidates:
                f.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
        summary["out_jsonl_sha256"] = sha256_file(args.out_jsonl)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
