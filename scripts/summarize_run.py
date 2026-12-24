#!/usr/bin/env python3
"""Summarize a GATE5B verl run into validation_summary.json.

Reads only evidence produced by the run:
  - manifest.json / composed_config.yaml
  - watchdog_summary.json / watchdog_events.jsonl
  - verl_run.log (per-step metrics)
  - _runtime_evidence/{adv_hook,actor_metrics,trajectories}.jsonl

Missing metrics are reported as ``null`` instead of being defaulted to zero.
Non-zero advantage steps are cross-checked with ``advantages_abs_sum`` and
``kept_records``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(r"step:(\d+) - ")

STEP_KEYS = [
    "timing_s/gen",
    "timing_s/old_log_prob",
    "timing_s/adv",
    "timing_s/update_actor",
    "timing_s/update_weights",
    "timing_s/step",
    "actor/perf/max_memory_allocated_gb",
    "actor/perf/max_memory_reserved_gb",
    "actor/perf/cpu_memory_used_gb",
    "perf/mfu/actor",
    "actor/sc_support_aligned",
    "actor/sc_support_unknown",
    "actor/sc_sampler_head_mass",
    "actor/sc_train_head_mass",
    "actor/sc_sampler_tail_mass",
    "actor/rollout_corr/rollout_is_eff_sample_size",
    "actor/rollout_corr/rollout_is_mean",
    "actor/rollout_corr/rollout_is_max",
    "actor/rollout_corr/rollout_is_min",
    "actor/ppo_kl",
    "actor/grad_norm",
    "actor/gate5b_kl_loss",
    "actor/gate5b_d_kl_rev_in",
    "actor/gate5b_leak_barrier",
    "actor/gate5b_l_norm",
    "actor/loss",
    "actor/lr",
    "adv/total_groups",
    "adv/kept_groups",
    "adv/small_groups",
    "adv/zero_var_groups",
    "adv/zero_var_groups_with_signal",
    "adv/dropped_zero_var_groups",
    "adv/adv_nonzero_frac",
    "adv/net_group_adv_mass",
    "adv/net_group_adv_mass_total",
    "adv/hard_turn_count",
    "adv/exec_turn_count",
    "adv/good_turn_count",
    "adv/protocol_turn_count",
    "adv/budget_turn_count",
    "adv/hard_turn_tok_ratio",
    "adv/exec_turn_tok_ratio",
    "adv/taca_b_x_z_mean",
    "adv/taca_b_x_z_max",
    "adv/b_x_applied_groups",
    "adv/dropped_5xx",
    "adv/b_exec_enabled",
    "adv/b_exec",
    "adv/c_hard",
    "adv/b_max",
    "adv/taca_v3_strength",
    "adv/taca_v3_text_weight",
    "adv/zv_fault_budget_ratio",
    "adv/zv_fault_c_zv",
    "adv/taca_v3_nm_groups",
    "adv/taca_v3_nm_applied_groups",
    "adv/taca_v3_nm_moved_ratio",
    "adv/taca_v3_nm_tool_l1_share",
    "adv/taca_v3_nm_tool_amp_share",
    "adv/taca_v3_nm_good_tool_bias",
    "adv/taca_v3_nm_l2_var_ratio",
    "adv/zv_fault_penalty_mass",
    "adv/zv_fault_applied_groups",
    "adv/zv_fault_zero_budget_guard",
    "critic/score/mean",
    "critic/score/max",
    "critic/score/min",
    "critic/advantages/mean",
    "response_length/mean",
    "response_length/max",
    "prompt_length/mean",
    "num_turns/mean",
    "num_turns/max",
    "training/global_step",
    "training/off_policy/trajectory_spans/mean",
    "training/off_policy/trajectory_spans/max",
    "training/off_policy/trajectory_staleness/mean",
    "training/off_policy/trajectory_staleness/max",
    "training/off_policy/trajectory_staleness_worst/mean",
    "training/off_policy/trajectory_staleness_worst/max",
    "training/rollout_failure/evicted_samples",
]


def _strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def _num(raw: str | None) -> float | int | None:
    if raw is None:
        return None
    s = raw.strip()
    m = re.fullmatch(r"np\.(?:float|int)\d*\(([^()]*)\)", s)
    if m:
        s = m.group(1).strip()
    try:
        v = float(s)
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    if v.is_integer():
        return int(v)
    return v


def _read_jsonl(path: Path) -> list[dict[str, Any]] | None:
    if not path.is_file():
        return None
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _evidence_segment_dirs(run_dir: Path) -> list[Path]:
    """Return archived superseded evidence dirs (chronological) then current."""
    dirs: list[Path] = []
    sup_root = run_dir / "_runtime_evidence_superseded"
    if sup_root.is_dir():
        dirs.extend(sorted(p for p in sup_root.iterdir() if p.is_dir()))
    dirs.append(run_dir / "_runtime_evidence")
    return dirs


def _dedupe_key(filename: str, row: dict[str, Any]) -> str:
    if filename == "trajectories.jsonl":
        uid = row.get("uid")
        traj_id = row.get("traj_id")
        if uid is not None and traj_id is not None:
            return f"traj:{uid}:{traj_id}"
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def _read_evidence_stream(
    run_dir: Path, filename: str
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]]]:
    """Merge superseded + current evidence streams with deduplication.

    Resume runs archive pre-resume streams under
    ``_runtime_evidence_superseded/<label>/`` and restart a clean current
    stream.  For ``actor_metrics.jsonl``, if a later segment contains rows for
    a ``global_step`` present in an earlier segment, only the latest segment's
    rows for that step are retained (preventing resume double-counting while
    preserving earlier non-overlapping steps and legacy rows without
    ``global_step``).
    """
    per_segment: list[tuple[Path, list[dict[str, Any]]]] = []
    any_file = False
    for seg_dir in _evidence_segment_dirs(run_dir):
        path = seg_dir / filename
        rows = _read_jsonl(path)
        if rows is None:
            continue
        any_file = True
        per_segment.append((path, rows))
    if not any_file:
        return None, []

    latest_seg_for_step: dict[int, int] = {}
    if filename == "actor_metrics.jsonl":
        for seg_idx, (_path, rows) in enumerate(per_segment):
            for row in rows:
                gs = row.get("global_step")
                if isinstance(gs, int) and not isinstance(gs, bool):
                    latest_seg_for_step[gs] = seg_idx

    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    segments: list[dict[str, Any]] = []
    for seg_idx, (path, rows) in enumerate(per_segment):
        kept = 0
        for row in rows:
            if filename == "actor_metrics.jsonl":
                gs = row.get("global_step")
                if isinstance(gs, int) and not isinstance(gs, bool):
                    if latest_seg_for_step.get(gs) != seg_idx:
                        continue
            key = _dedupe_key(filename, row)
            if key in seen:
                continue
            seen.add(key)
            merged.append(row)
            kept += 1
        try:
            rel = str(path.relative_to(run_dir))
        except ValueError:
            rel = str(path)
        segments.append({"path": rel, "rows": len(rows), "kept": kept})
    return merged, segments


def _parse_steps(log_text: str) -> list[dict[str, Any]]:
    by_step: dict[int, dict[str, Any]] = {}
    for line in log_text.splitlines():
        clean = _strip_ansi(line)
        m = STEP_RE.search(clean)
        if not m:
            continue
        step = int(m.group(1))
        body = clean[m.end():]
        row: dict[str, Any] = {"step": step}
        for key in STEP_KEYS:
            km = re.search(
                rf"(?:^| - ){re.escape(key)}:(\S+)", body
            )
            row[key] = _num(km.group(1)) if km else None
        by_step[step] = row
    return [by_step[k] for k in sorted(by_step)]


def _aggregate(values: Iterable[Any], op: str) -> float | int | None:
    vals: list[float] = []
    for v in values:
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            vals.append(float(v))
    if not vals:
        return None
    if op == "sum":
        out = sum(vals)
    elif op == "mean":
        out = statistics.fmean(vals)
    elif op == "max":
        out = max(vals)
    elif op == "min":
        out = min(vals)
    elif op == "median":
        out = statistics.median(vals)
    else:
        raise ValueError(op)
    return out


def _metric_agg(rows: list[dict[str, Any]], field: str, op: str) -> float | int | None:
    vals = []
    for r in rows:
        metrics = r.get("metrics")
        if isinstance(metrics, dict) and field in metrics:
            vals.append(metrics[field])
    return _aggregate(vals, op)


def _summarize_adv_hook(rows: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    if rows is None:
        return None
    out: dict[str, Any] = {
        "rows": len(rows),
        "advantage_modes": sorted({str(r.get("advantage_mode")) for r in rows}),
        "alignment_checked_all": (
            all(bool(r.get("alignment_checked")) for r in rows) if rows else None
        ),
        "gvpo_taca_invoked_all": (
            all(bool(r.get("gvpo_taca_invoked")) for r in rows) if rows else None
        ),
        "advantages_finite_all": (
            all(bool(r.get("advantages_finite")) for r in rows) if rows else None
        ),
        "total_groups": _metric_agg(rows, "total_groups", "sum"),
        "kept_groups": _metric_agg(rows, "kept_groups", "sum"),
        "kept_records": _aggregate(
            [r.get("kept_records") for r in rows], "sum"
        ),
        "advantages_abs_sum_total": _aggregate(
            [r.get("advantages_abs_sum") for r in rows], "sum"
        ),
        "rows_adv_nonzero_abs_sum": None,
        "rows_adv_nonzero_indices_abs_sum": None,
        "rows_adv_nonzero_kept_records": None,
        "rows_adv_nonzero_indices_kept_records": None,
        "rows_kept_records_positive": None,
        "strict_zero_rows_abs_sum": None,
        "strict_zero_rows_kept_records": None,
        "nonzero_cross_check_consistent": None,
        "nonzero_cross_check_exact_match": None,
    }
    idx_abs: list[int] = []
    idx_kept: list[int] = []
    for i, r in enumerate(rows):
        abs_sum = r.get("advantages_abs_sum")
        kept = r.get("kept_records")
        if isinstance(abs_sum, (int, float)) and abs_sum > 0:
            idx_abs.append(i)
        if isinstance(kept, (int, float)) and kept > 0:
            idx_kept.append(i)
    out["rows_adv_nonzero_abs_sum"] = len(idx_abs)
    out["rows_adv_nonzero_indices_abs_sum"] = idx_abs
    out["strict_zero_rows_abs_sum"] = len(rows) - len(idx_abs)
    if rows and all(
        isinstance(r.get("kept_records"), (int, float)) for r in rows
    ):
        out["rows_adv_nonzero_indices_kept_records"] = idx_kept
        out["rows_adv_nonzero_kept_records"] = len(idx_kept)
        out["rows_kept_records_positive"] = len(idx_kept)
        out["strict_zero_rows_kept_records"] = len(rows) - len(idx_kept)
        # Independent cross-check: adv-nonzero rows must have kept_records>0.
        # TACA can keep zero-advantage records (kept_records>0 with abs_sum==0),
        # so exact index equality is reported separately and need not hold.
        subset_ok = set(idx_abs).issubset(set(idx_kept))
        out["nonzero_cross_check_consistent"] = subset_ok
        out["nonzero_cross_check_exact_match"] = idx_abs == idx_kept

    for field, op in [
        ("adv_nonzero_frac", "mean"),
        ("net_group_adv_mass", "mean"),
        ("net_group_adv_mass_total", "sum"),
        ("net_group_adv_mass_total", "mean"),
        ("zero_var_groups", "sum"),
        ("zero_var_groups_with_signal", "sum"),
        ("dropped_zero_var_groups", "sum"),
        ("small_groups", "sum"),
        ("dropped_5xx", "sum"),
        ("deduped_trajs", "sum"),
        ("hard_turn_count", "sum"),
        ("exec_turn_count", "sum"),
        ("good_turn_count", "sum"),
        ("protocol_turn_count", "sum"),
        ("budget_turn_count", "sum"),
        ("hard_turn_tok_ratio", "mean"),
        ("exec_turn_tok_ratio", "mean"),
        ("proto_turn_tok_ratio", "mean"),
        ("budget_turn_tok_ratio", "mean"),
        ("bad_turn_tok_ratio", "mean"),
        ("exec_recovered_turn_ratio", "mean"),
        ("exec_recovered_tok_ratio", "mean"),
        ("good_tool_tok_count", "sum"),
        ("taca_b_x_z_mean", "mean"),
        ("taca_b_x_z_max", "max"),
        ("b_x_applied_groups", "sum"),
        ("bar_A_good_tool", "mean"),
        ("bar_A_tool", "mean"),
        ("mean_group_A_token", "mean"),
        ("adv_final_sq_mean", "mean"),
        ("adv_terminal_sq_mean", "mean"),
        ("adv_var_ratio", "mean"),
        ("b_exec_enabled", "mean"),
        ("b_exec", "mean"),
        ("c_hard", "mean"),
        ("b_max", "mean"),
        ("a_clip", "mean"),
        ("first_404_ratio", "mean"),
        ("taca_v3_strength", "mean"),
        ("taca_v3_text_weight", "mean"),
        ("zv_fault_budget_ratio", "mean"),
        ("zv_fault_c_zv", "mean"),
        ("taca_v3_nm_groups", "sum"),
        ("taca_v3_nm_applied_groups", "sum"),
        ("taca_v3_nm_moved_ratio", "mean"),
        ("taca_v3_nm_tool_l1_share", "mean"),
        ("taca_v3_nm_tool_amp_share", "mean"),
        ("taca_v3_nm_good_tool_bias", "mean"),
        ("taca_v3_nm_l2_var_ratio", "mean"),
        ("zv_fault_penalty_mass", "sum"),
        ("zv_fault_applied_groups", "sum"),
        ("zv_fault_zero_budget_guard", "sum"),
    ]:
        key = field if not (field == "net_group_adv_mass_total" and op == "mean") else "net_group_adv_mass_total_mean"
        if field == "net_group_adv_mass" and op == "mean":
            key = "net_group_adv_mass_mean"
        if field == "net_group_adv_mass_total" and op == "sum":
            key = "net_group_adv_mass_total_sum"
        out[key] = _metric_agg(rows, field, op)

    # turn-level diagnostics
    labels: dict[str, dict[str, Any]] = {}
    any_turns = False
    for r in rows:
        diag = r.get("turn_diag")
        if not isinstance(diag, list):
            continue
        for item in diag:
            if not isinstance(item, dict):
                continue
            for t in item.get("turns") or []:
                if not isinstance(t, dict):
                    continue
                label = str(t.get("label"))
                any_turns = True
                ent = labels.setdefault(
                    label,
                    {"values": [], "nonzero": 0, "positive": 0, "tokens": 0, "turns": 0},
                )
                v = t.get("mean_adv")
                ent["turns"] += 1
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    ent["values"].append(float(v))
                    if abs(float(v)) > 1e-12:
                        ent["nonzero"] += 1
                    if float(v) > 0:
                        ent["positive"] += 1
                tok = t.get("tokens")
                if isinstance(tok, (int, float)):
                    ent["tokens"] += int(tok)
    if any_turns:
        out["turn_diag"] = {}
        for label, ent in sorted(labels.items()):
            vals = ent["values"]
            n = ent["turns"]
            out["turn_diag"][label] = {
                "turns": n,
                "tokens": ent["tokens"],
                "mean_adv": statistics.fmean(vals) if vals else None,
                "nonzero_frac": (ent["nonzero"] / len(vals)) if vals else None,
                "positive_frac": (ent["positive"] / len(vals)) if vals else None,
                "min_adv": min(vals) if vals else None,
                "max_adv": max(vals) if vals else None,
            }
    else:
        out["turn_diag"] = None
    out["params"] = rows[0].get("params") if rows else None
    return out


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _pool_bucket_rows(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool microbatch bucket dicts without naively averaging ESS scalars.

    - ``seqs`` and ``resp_tokens`` are summed.
    - ``ess`` is pooled via Kish ESS ``(sum w)^2 / (n * sum w^2)`` ONLY when
      raw ``weight_sum`` / ``weight_sq_sum`` are present on TIS-active rows;
      legacy rows without raw sums report ``ess=None`` and an explicit mode.
    - ``is_clip_frac`` uses ``sum(is_clip_count)/sum(toks)`` when counts exist,
      else token-weighted mean over TIS-active rows with non-null ``is_clip_frac``
      (skipping non-TIS rows).
    - ``d_kl`` and ``sc_train_head_mass`` use raw sums when present, else
      token-weighted means over rows with ``resp_tokens > 0``.
    """
    seqs = 0
    resp_tokens = 0
    rows_seen = len(entries)
    tis_active_rows = 0
    non_tis_rows = 0

    w_sum = 0.0
    w_sq_sum = 0.0
    w_tokens = 0
    has_raw_w = False
    missing_raw_w_tis = False

    clip_count_sum = 0.0
    clip_tokens_sum = 0
    clip_weighted_sum = 0.0
    clip_weighted_tokens = 0

    dkl_sum = 0.0
    dkl_tokens = 0
    thm_sum = 0.0
    thm_tokens = 0

    for ent in entries:
        s = ent.get("seqs")
        if isinstance(s, int) and not isinstance(s, bool):
            seqs += s
        elif _is_finite_num(s):
            seqs += int(round(float(s)))

        nt = ent.get("resp_tokens")
        if isinstance(nt, int) and not isinstance(nt, bool):
            ntok = nt
        elif _is_finite_num(nt):
            ntok = int(round(float(nt)))
        else:
            ntok = 0
        if ntok > 0:
            resp_tokens += ntok

        tis_flag = ent.get("tis_active")
        # Backward compat: legacy rows lack tis_active; treat non-null numeric is_clip_frac as legacy TIS only for clip/dkl.
        is_explicit_non_tis = tis_flag is False
        is_explicit_tis = tis_flag is True
        if is_explicit_non_tis:
            non_tis_rows += 1
        elif is_explicit_tis:
            tis_active_rows += 1

        if not is_explicit_non_tis:
            ws = ent.get("weight_sum")
            wqs = ent.get("weight_sq_sum")
            if _is_finite_num(ws) and _is_finite_num(wqs):
                if ntok > 0:
                    w_sum += float(ws)
                    w_sq_sum += float(wqs)
                    w_tokens += ntok
                    has_raw_w = True
            elif ntok > 0:
                missing_raw_w_tis = True

            cc = ent.get("is_clip_count")
            cf = ent.get("is_clip_frac")
            if ntok > 0:
                if _is_finite_num(cc):
                    clip_count_sum += float(cc)
                    clip_tokens_sum += ntok
                elif _is_finite_num(cf):
                    clip_weighted_sum += float(cf) * float(ntok)
                    clip_weighted_tokens += ntok

        ds = ent.get("d_kl_sum")
        dt = ent.get("d_kl_tokens")
        if _is_finite_num(ds) and isinstance(dt, int) and not isinstance(dt, bool) and dt > 0:
            dkl_sum += float(ds)
            dkl_tokens += dt
        elif "d_kl_sum" not in ent and ntok > 0 and _is_finite_num(ent.get("d_kl")):
            dkl_sum += float(ent["d_kl"]) * float(ntok)
            dkl_tokens += ntok

        hs = ent.get("sc_train_head_mass_sum")
        ht = ent.get("sc_train_head_mass_tokens")
        if _is_finite_num(hs) and isinstance(ht, int) and not isinstance(ht, bool) and ht > 0:
            thm_sum += float(hs)
            thm_tokens += ht
        elif "sc_train_head_mass_sum" not in ent and ntok > 0 and _is_finite_num(ent.get("sc_train_head_mass")):
            thm_sum += float(ent["sc_train_head_mass"]) * float(ntok)
            thm_tokens += ntok

    if non_tis_rows > 0 and tis_active_rows == 0 and not has_raw_w and clip_tokens_sum == 0 and clip_weighted_tokens == 0:
        ess: float | None = None
        ess_agg_mode = "not_tis_mode"
    elif has_raw_w and not missing_raw_w_tis and w_tokens > 0 and w_sum > 0.0 and w_sq_sum > 0.0:
        ess = (w_sum * w_sum) / (float(w_tokens) * w_sq_sum)
        ess_agg_mode = "kish_pooled"
    elif has_raw_w and missing_raw_w_tis:
        ess = None
        ess_agg_mode = "unavailable_mixed_legacy_rows"
    elif missing_raw_w_tis:
        ess = None
        ess_agg_mode = "unavailable_missing_raw_sums"
    elif resp_tokens == 0:
        ess = None if (non_tis_rows > 0 and tis_active_rows == 0) else 0.0
        ess_agg_mode = "not_tis_mode" if (non_tis_rows > 0 and tis_active_rows == 0) else "empty"
    else:
        ess = 0.0
        ess_agg_mode = "kish_pooled"

    if clip_tokens_sum > 0 and clip_weighted_tokens == 0:
        is_clip_frac: float | None = clip_count_sum / float(clip_tokens_sum)
        is_clip_tokens = clip_tokens_sum
    elif clip_tokens_sum + clip_weighted_tokens > 0:
        is_clip_frac = (clip_count_sum + clip_weighted_sum) / float(
            clip_tokens_sum + clip_weighted_tokens
        )
        is_clip_tokens = clip_tokens_sum + clip_weighted_tokens
    else:
        is_clip_frac = None
        is_clip_tokens = 0

    return {
        "seqs": seqs,
        "resp_tokens": resp_tokens,
        "ess": ess,
        "ess_agg_mode": ess_agg_mode,
        "is_clip_frac": is_clip_frac,
        "is_clip_tokens": is_clip_tokens,
        "d_kl": (dkl_sum / float(dkl_tokens)) if dkl_tokens > 0 else None,
        "sc_train_head_mass": (thm_sum / float(thm_tokens)) if thm_tokens > 0 else None,
        "weight_sum": w_sum if (has_raw_w and not missing_raw_w_tis) else None,
        "weight_sq_sum": w_sq_sum if (has_raw_w and not missing_raw_w_tis) else None,
        "weight_tokens": w_tokens if (has_raw_w and not missing_raw_w_tis) else 0,
        "rows_seen": rows_seen,
        "tis_active_rows": tis_active_rows,
        "non_tis_rows": non_tis_rows,
    }


def _summarize_actor_buckets(
    rows: list[dict[str, Any]], field: str
) -> dict[str, Any] | None:
    any_present = False
    by_label: dict[str, list[dict[str, Any]]] = {"0": [], "1": [], "2+": []}
    by_label_step: dict[str, dict[int, list[dict[str, Any]]]] = {
        "0": {},
        "1": {},
        "2+": {},
    }
    for r in rows:
        bdict = r.get(field)
        if not isinstance(bdict, dict):
            continue
        any_present = True
        gs = r.get("global_step")
        gs_int = gs if isinstance(gs, int) and not isinstance(gs, bool) else None
        for label in ("0", "1", "2+"):
            ent = bdict.get(label)
            if not isinstance(ent, dict):
                continue
            by_label[label].append(ent)
            if gs_int is not None:
                by_label_step[label].setdefault(gs_int, []).append(ent)
    if not any_present:
        return None
    out: dict[str, Any] = {}
    for label in ("0", "1", "2+"):
        pooled = _pool_bucket_rows(by_label[label])
        if by_label_step[label]:
            pooled["by_global_step"] = {
                str(step): _pool_bucket_rows(by_label_step[label][step])
                for step in sorted(by_label_step[label])
            }
        out[label] = pooled
    return out


def _summarize_actor(
    rows: list[dict[str, Any]] | None, *, num_steps: int | None = None
) -> dict[str, Any] | None:
    if rows is None:
        return None
    bucket_errors = [
        str(r.get("bucket_metrics_error"))
        for r in rows
        if r.get("bucket_metrics_error")
    ]
    out: dict[str, Any] = {
        "rows": len(rows),
        "loss_modes": sorted({str(r.get("loss_mode")) for r in rows}),
        "fallback_any": any(bool(r.get("fallback")) for r in rows) if rows else None,
        "fallback_count": sum(1 for r in rows if bool(r.get("fallback"))),
        "bucket_metrics_error_count": len(bucket_errors),
        "bucket_metrics_errors": sorted(set(bucket_errors))[:5],
        "sc_support_aligned_min": _aggregate(
            [r.get("sc_support_aligned") for r in rows], "min"
        ),
        "sc_support_aligned_mean": _aggregate(
            [r.get("sc_support_aligned") for r in rows], "mean"
        ),
        "sc_support_unknown_max": _aggregate(
            [r.get("sc_support_unknown") for r in rows], "max"
        ),
        "q_mass_mean": _aggregate([r.get("q_mass_mean") for r in rows], "mean"),
        "q_mass_min": _aggregate([r.get("q_mass_mean") for r in rows], "min"),
        "q_mass_max": _aggregate([r.get("q_mass_mean") for r in rows], "max"),
        "l_norm_values": sorted(
            {r.get("l_norm") for r in rows if r.get("l_norm") is not None}
        ),
        "peak_vram_gib_max": _aggregate(
            [r.get("peak_vram_gib") for r in rows], "max"
        ),
        "peak_vram_gib_mean": _aggregate(
            [r.get("peak_vram_gib") for r in rows], "mean"
        ),
        "rsc_beta_values": sorted(
            {r.get("rsc_beta") for r in rows if r.get("rsc_beta") is not None}
        ),
        "rsc_lambda_leak_values": sorted(
            {
                r.get("rsc_lambda_leak")
                for r in rows
                if r.get("rsc_lambda_leak") is not None
            }
        ),
        "tis_cap_values": sorted(
            {r.get("tis_cap") for r in rows if r.get("tis_cap") is not None}
        ),
    }
    def _valid_dp_size(val: Any) -> int | None:
        if isinstance(val, int) and not isinstance(val, bool) and val >= 1:
            return int(val)
        return None

    def _unit_key(r: dict[str, Any]) -> tuple[Any, int] | None:
        gs = r.get("global_step")
        if gs is None:
            return None
        lts = r.get("local_trigger_step")
        lts_int = int(lts) if isinstance(lts, int) and not isinstance(lts, bool) else 0
        return (gs, lts_int)

    all_dp_sizes = sorted(
        {d for d in (_valid_dp_size(r.get("dp_size")) for r in rows) if d is not None}
    )
    out["dp_size_values"] = all_dp_sizes
    dp_by_unit: dict[tuple[Any, int], list[int]] = {}
    for r in rows:
        uk = _unit_key(r)
        ds_val = _valid_dp_size(r.get("dp_size"))
        if uk is not None and ds_val is not None:
            dp_by_unit.setdefault(uk, []).append(ds_val)
    legacy_dp = max(all_dp_sizes) if all_dp_sizes else 1

    has_global_step = bool(rows) and all(r.get("global_step") is not None for r in rows)
    valid_num_steps = int(num_steps) if isinstance(num_steps, int) and num_steps > 0 else None
    if has_global_step:
        agg_mode = "global_step_sum"
    elif valid_num_steps is not None:
        agg_mode = "legacy_total_div_steps"
    else:
        agg_mode = "raw_row_mean"
    out["actor_agg_mode"] = agg_mode

    # Note: verl agg_loss multiplies per-rank partial sums by dp_size (cancelled
    # by ReduceOp.AVG in verl logs).  Group by (global_step, local_trigger_step)
    # so separate_async with parameter_sync_step > 1 (multiple _update_actor
    # calls per global_step) does not double-count partial sums.  Divide each
    # update-unit sum by dp_size (default 1 for legacy single-GPU rows).
    # Bucket pooling below accumulates raw token sums directly and must NOT
    # divide by dp_size.
    for col in ("d_kl_rev_in", "d_kl_ps_q", "kl_loss", "leak_barrier"):
        raw_vals = [
            float(v)
            for v in (r.get(col) for r in rows)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
        ]
        raw_mean = statistics.fmean(raw_vals) if raw_vals else None
        out[f"{col}_microbatch_raw_mean"] = raw_mean
        agg_value: float | None
        if has_global_step:
            by_unit: dict[tuple[Any, int], list[float]] = {}
            for r in rows:
                uk = _unit_key(r)
                if uk is None:
                    continue
                v = r.get(col)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    by_unit.setdefault(uk, []).append(float(v))
            unit_sums = [
                sum(vals) / float(max(dp_by_unit[uk]) if dp_by_unit.get(uk) else 1)
                for uk, vals in by_unit.items()
                if vals
            ]
            agg_value = statistics.fmean(unit_sums) if unit_sums else None
        elif valid_num_steps is not None:
            agg_value = (
                sum(raw_vals) / (float(max(valid_num_steps, 1)) * float(legacy_dp))
                if raw_vals
                else None
            )
        else:
            agg_value = raw_mean
        out[f"{col}_mean"] = agg_value

    out["actor_by_version_span"] = _summarize_actor_buckets(rows, "by_version_span")
    out["actor_by_staleness"] = _summarize_actor_buckets(rows, "by_staleness")
    return out


def _topk_passed(tc: Any) -> bool:
    if not isinstance(tc, dict):
        return False
    try:
        if float(tc.get("rank64_neginf_frac", 1.0)) != 1.0:
            return False
        if float(tc.get("dup_slot_rows", 0.0)) != 0.0:
            return False
        if float(tc.get("unaligned_token_count", 0.0)) != 0.0:
            return False
        if float(tc.get("sc_support_unknown", 0.0)) != 0.0:
            return False
        if "q_mass_min" in tc and abs(float(tc["q_mass_min"]) - 1.0) > 1e-3:
            return False
        if "q_mass_max" in tc and abs(float(tc["q_mass_max"]) - 1.0) > 1e-3:
            return False
        if "sc_support_aligned" in tc:
            if abs(float(tc["sc_support_aligned"]) - 1.0) > 1e-3:
                return False
    except (TypeError, ValueError):
        return False
    return True


def _summarize_trajectories(rows: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    if rows is None:
        return None
    out: dict[str, Any] = {"rows": len(rows)}
    out["infra_5xx_true"] = sum(1 for r in rows if bool(r.get("infra_5xx")))
    out["boundary_modes"] = dict(
        sorted(Counter(str(r.get("boundary_mode")) for r in rows).items())
    )
    out["version_span"] = dict(
        sorted(
            Counter(str(int(r.get("version_span", 0))) for r in rows).items(),
            key=lambda kv: int(kv[0]),
        )
    )
    out["trajectory_spans"] = dict(
        sorted(
            Counter(str(int(r.get("trajectory_spans", 1))) for r in rows).items(),
            key=lambda kv: int(kv[0]),
        )
    )
    # Note: max_global_steps - min_global_steps is version_span (intra-trajectory
    # weight version span).  trajectories.jsonl does not store consumer
    # global_steps, so true traj_staleness cannot be computed here;
    # trajectory_staleness_{mean,max} are retained as historical compat aliases.
    version_spans = []
    for r in rows:
        lo = r.get("min_global_steps")
        hi = r.get("max_global_steps")
        if (
            isinstance(lo, (int, float))
            and not isinstance(lo, bool)
            and isinstance(hi, (int, float))
            and not isinstance(hi, bool)
        ):
            version_spans.append(float(hi) - float(lo))
    out["version_span_mean"] = _aggregate(version_spans, "mean")
    out["version_span_max"] = _aggregate(version_spans, "max")
    out["trajectory_staleness_mean"] = out["version_span_mean"]
    out["trajectory_staleness_max"] = out["version_span_max"]
    topk_rows = [r for r in rows if isinstance(r.get("topk_check"), dict)]
    out["topk_total"] = len(topk_rows)
    out["topk_passed"] = sum(1 for r in topk_rows if _topk_passed(r.get("topk_check")))
    out["topk_failed"] = out["topk_total"] - out["topk_passed"]
    out["rank64_neginf_frac_min"] = _aggregate(
        [r["topk_check"].get("rank64_neginf_frac") for r in topk_rows], "min"
    )
    out["topk_q_mass_min"] = _aggregate(
        [r["topk_check"].get("q_mass_min") for r in topk_rows], "min"
    )
    out["topk_q_mass_max"] = _aggregate(
        [r["topk_check"].get("q_mass_max") for r in topk_rows], "max"
    )
    out["topk_unaligned_token_count_sum"] = _aggregate(
        [r["topk_check"].get("unaligned_token_count") for r in topk_rows], "sum"
    )
    out["max_turns_reached_count"] = sum(
        1 for r in rows if bool(r.get("max_turns_reached"))
    )
    out["had_hallucinated_tool_count"] = sum(
        1 for r in rows if bool(r.get("had_hallucinated_tool"))
    )
    out["verified_true_count"] = sum(1 for r in rows if bool(r.get("verified")))
    return out


def _summarize_watchdog(
    summary: dict[str, Any] | None,
    events: list[dict[str, Any]] | None,
    manifest: dict[str, Any],
) -> dict[str, Any] | None:
    out: dict[str, Any] = {}
    if isinstance(summary, dict):
        out.update(
            {
                "status": summary.get("status"),
                "reason": summary.get("reason"),
                "process_returncode": summary.get("process_returncode"),
                "wall_seconds": summary.get("wall_seconds"),
                "sync": summary.get("sync"),
                "shm": summary.get("shm"),
                "ready_after_s": summary.get("ready_after_s"),
            }
        )
    else:
        out.update(
            {
                "status": None,
                "reason": None,
                "process_returncode": manifest.get("returncode"),
                "wall_seconds": manifest.get("wall_seconds"),
                "sync": None,
                "shm": None,
                "ready_after_s": None,
            }
        )
    if events is not None:
        hb = [e for e in events if e.get("event") == "heartbeat"]
        mems = [
            e.get("gpu", {}).get("mem_used_mb")
            for e in hb
            if isinstance(e.get("gpu"), dict)
            and isinstance(e["gpu"].get("mem_used_mb"), (int, float))
        ]
        totals = [
            e.get("gpu", {}).get("mem_total_mb")
            for e in hb
            if isinstance(e.get("gpu"), dict)
            and isinstance(e["gpu"].get("mem_total_mb"), (int, float))
        ]
        out["heartbeat_count"] = len(hb)
        out["gpu_mem_used_mb_max"] = max(mems) if mems else None
        out["gpu_mem_used_mb_mean"] = statistics.fmean(mems) if mems else None
        out["gpu_mem_total_mb"] = max(totals) if totals else None
        failures = [e for e in events if e.get("event") in ("failure", "fatal", "error")]
        out["failure_event_count"] = len(failures)
    else:
        out["heartbeat_count"] = None
        out["gpu_mem_used_mb_max"] = None
        out["gpu_mem_used_mb_mean"] = None
        out["gpu_mem_total_mb"] = None
        out["failure_event_count"] = None
    return out


def _config_summary(config_path: Path) -> dict[str, Any] | None:
    if not config_path.is_file():
        return None
    try:
        import yaml

        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return None
    trainer = cfg.get("trainer") or {}
    v1 = trainer.get("v1") or {}
    colocate = v1.get("colocate_async") or {}
    data = cfg.get("data") or {}
    ar = cfg.get("actor_rollout_ref") or {}
    actor = ar.get("actor") or {}
    model = ar.get("model") or {}
    rollout = ar.get("rollout") or {}
    multi_turn = rollout.get("multi_turn") or {}
    algorithm = cfg.get("algorithm") or {}
    filter_groups = algorithm.get("filter_groups") or {}
    gate5b = cfg.get("gate5b") or {}
    fsdp = actor.get("fsdp_config") or {}
    lora = model.get("lora") or {}
    return {
        "hardware": None,
        "trainer_mode": v1.get("trainer_mode"),
        "watermark_batches": colocate.get("watermark_batches"),
        "batch_size": data.get("train_batch_size"),
        "ppo_mini_batch_size": actor.get("ppo_mini_batch_size"),
        "ppo_max_token_len_per_gpu": actor.get("ppo_max_token_len_per_gpu"),
        "use_dynamic_bsz": actor.get("use_dynamic_bsz"),
        "rollout_n": rollout.get("n"),
        "rollout_max_num_batched_tokens": rollout.get("max_num_batched_tokens"),
        "rollout_gpu_memory_utilization": rollout.get("gpu_memory_utilization"),
        "apply_chat_template_kwargs": data.get("apply_chat_template_kwargs"),
        "max_prompt_length": data.get("max_prompt_length"),
        "max_response_length": data.get("max_response_length"),
        "max_model_len": rollout.get("max_model_len"),
        "max_assistant_turns": multi_turn.get("max_assistant_turns"),
        "max_tool_response_length": multi_turn.get("max_tool_response_length"),
        "max_tokens_per_turn": gate5b.get("max_tokens_per_turn"),
        "loss_scale_factor": actor.get("loss_scale_factor"),
        "model_path": model.get("path"),
        "model_dtype": fsdp.get("model_dtype"),
        "actor_strategy": actor.get("strategy"),
        "fsdp_strategy": fsdp.get("strategy"),
        "offload_policy": fsdp.get("offload_policy"),
        "param_offload": fsdp.get("param_offload"),
        "optimizer_offload": fsdp.get("optimizer_offload"),
        "lora_merge": lora.get("merge"),
        "lora_rank": lora.get("rank"),
        "lora_alpha": lora.get("alpha"),
        "advantage_mode": gate5b.get("advantage_mode"),
        "b_max": gate5b.get("b_max"),
        "c_hard": gate5b.get("c_hard"),
        "b_exec_enabled": gate5b.get("b_exec_enabled"),
        "taca_v3_strength": gate5b.get("taca_v3_strength"),
        "taca_v3_text_weight": gate5b.get("taca_v3_text_weight"),
        "zv_fault_budget_ratio": gate5b.get("zv_fault_budget_ratio"),
        "zv_fault_c_zv": gate5b.get("zv_fault_c_zv"),
        "loss_mode": gate5b.get("loss_mode"),
        "policy_loss_mode": (actor.get("policy_loss") or {}).get("loss_mode"),
        "turn_ratio_mode": ((actor.get("policy_loss") or {}).get("rollout_correction") or {}).get("turn_ratio_mode"),
        "cispo_granularity": ((actor.get("policy_loss") or {}).get("rollout_correction") or {}).get("cispo_granularity"),
        "filter_groups_enable": filter_groups.get("enable"),
        "filter_groups_metric": filter_groups.get("metric"),
        "default_local_dir": trainer.get("default_local_dir"),
        "total_training_steps": trainer.get("total_training_steps"),
        "resume_mode": trainer.get("resume_mode"),
        "save_freq": trainer.get("save_freq"),
    }


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(run_dir: Path, hardware: str | None = None) -> dict[str, Any]:
    manifest_p = run_dir / "manifest.json"
    manifest = (
        json.loads(manifest_p.read_text(encoding="utf-8"))
        if manifest_p.is_file()
        else {}
    )
    config_summary = _config_summary(run_dir / "composed_config.yaml")
    if config_summary is not None:
        config_summary["hardware"] = hardware or manifest.get("hardware")
    log_path = run_dir / "verl_run.log"
    log_text = (
        log_path.read_text(encoding="utf-8", errors="replace")
        if log_path.is_file()
        else ""
    )
    steps = _parse_steps(log_text)
    ev_dir = run_dir / "_runtime_evidence"
    adv_rows, adv_segments = _read_evidence_stream(run_dir, "adv_hook.jsonl")
    actor_rows, actor_segments = _read_evidence_stream(run_dir, "actor_metrics.jsonl")
    traj_rows, traj_segments = _read_evidence_stream(run_dir, "trajectories.jsonl")
    watchdog_summary = None
    wd_path = run_dir / "watchdog_summary.json"
    if wd_path.is_file():
        try:
            watchdog_summary = json.loads(wd_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            watchdog_summary = None
    events = _read_jsonl(run_dir / "watchdog_events.jsonl")

    timing = {}
    for field, key in [
        ("timing_s/step", "timing_s_step"),
        ("timing_s/gen", "timing_s_gen"),
        ("timing_s/update_actor", "timing_s_update_actor"),
        ("timing_s/update_weights", "timing_s_update_weights"),
        ("timing_s/old_log_prob", "timing_s_old_log_prob"),
        ("timing_s/adv", "timing_s_adv"),
        ("actor/perf/max_memory_allocated_gb", "actor_max_mem_allocated_gb"),
        ("actor/perf/max_memory_reserved_gb", "actor_max_mem_reserved_gb"),
        ("actor/ppo_kl", "ppo_kl"),
        ("actor/grad_norm", "grad_norm"),
        ("actor/rollout_corr/rollout_is_eff_sample_size", "rollout_is_eff_sample_size"),
        ("actor/sc_support_aligned", "sc_support_aligned"),
        ("actor/sc_support_unknown", "sc_support_unknown"),
        ("actor/gate5b_kl_loss", "kl_loss"),
        ("adv/adv_nonzero_frac", "adv_nonzero_frac"),
        ("adv/hard_turn_tok_ratio", "hard_turn_tok_ratio"),
        ("adv/exec_turn_tok_ratio", "exec_turn_tok_ratio"),
        (
            "training/off_policy/trajectory_spans/mean",
            "trajectory_spans_mean_from_step",
        ),
        (
            "training/off_policy/trajectory_staleness/mean",
            "trajectory_staleness_mean_from_step",
        ),
        (
            "training/rollout_failure/evicted_samples",
            "evicted_samples",
        ),
    ]:
        vals = [s.get(field) for s in steps]
        timing[key] = {
            "mean": _aggregate(vals, "mean"),
            "median": _aggregate(vals, "median"),
            "min": _aggregate(vals, "min"),
            "max": _aggregate(vals, "max"),
        }

    log_errors = 0
    if log_text:
        for line in log_text.splitlines():
            if re.search(r"\bERROR\b|Traceback \(most recent call last\)|out of memory|CUDA error|NCCL error", line):
                log_errors += 1

    actor_stats = _summarize_actor(
        actor_rows, num_steps=len(steps) if steps else None
    )
    summary = {
        "schema": "gate5b_validation_summary_v1",
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "hardware": hardware or manifest.get("hardware"),
        "arm": manifest.get("arm"),
        "git_head": manifest.get("git_head"),
        "status": manifest.get("status"),
        "returncode": manifest.get("returncode"),
        "wall_seconds": manifest.get("wall_seconds"),
        "steps_completed": len(steps),
        "config": config_summary,
        "timing": timing,
        "timeseries": steps,
        "trajectory": _summarize_trajectories(traj_rows),
        "adv_hook": _summarize_adv_hook(adv_rows),
        "actor_stats": actor_stats,
        "actor_by_version_span": (
            actor_stats.get("actor_by_version_span") if actor_stats else None
        ),
        "actor_by_staleness": (
            actor_stats.get("actor_by_staleness") if actor_stats else None
        ),
        "watchdog": _summarize_watchdog(watchdog_summary, events, manifest),
        "log_error_line_count": log_errors,
        "evidence_segments": {
            "adv_hook.jsonl": adv_segments,
            "actor_metrics.jsonl": actor_segments,
            "trajectories.jsonl": traj_segments,
        },
        "file_sha256": {
            "manifest.json": _sha256_file(manifest_p),
            "verl_run.log": _sha256_file(log_path),
            "composed_config.yaml": _sha256_file(run_dir / "composed_config.yaml"),
            "adv_hook.jsonl": _sha256_file(ev_dir / "adv_hook.jsonl"),
            "actor_metrics.jsonl": _sha256_file(ev_dir / "actor_metrics.jsonl"),
            "trajectories.jsonl": _sha256_file(ev_dir / "trajectories.jsonl"),
            "watchdog_summary.json": _sha256_file(wd_path),
        },
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--hardware", default=None)
    args = ap.parse_args()
    out_path = args.out or (args.run_dir / "validation_summary.json")
    summary = summarize(args.run_dir, hardware=args.hardware)
    out_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "out": str(out_path),
        "sha256": _sha256_file(out_path),
        "steps_completed": summary["steps_completed"],
        "status": summary["status"],
        "returncode": summary["returncode"],
        "wall_seconds": summary["wall_seconds"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
