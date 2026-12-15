#!/usr/bin/env python3
"""Fail-closed Arm 0 (DEC-001) three-gate evaluator.

Exits 0 ONLY if all three DEC-001 gates pass:
  1. lora_alpha == 32 from runtime adapter_config.json / merged export
     metadata (NO training-config fallback; missing or r != 32 fails);
  2. fixed-probe entropy_nats >= 0.12 with finite value and positive
     num_probe_prompts;
  3. BFCL v4 Path B overall and Multi-Turn drop <= 1.5 pp vs Base, and Arm 0
     solvable false refusal rate < 2% (0.02).

Always writes ``arm0_gate_verdict.json`` (+ input SHA256s, git provenance) and
``MANIFEST.sha256`` into ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b.telemetry import (  # noqa: E402
    collect_git_provenance,
    sha256_file,
    verify_sha256_manifest,
    write_sha256_manifest,
)

LOCKED_LORA_ALPHA = 32
LOCKED_LORA_RANK = 32
MIN_ENTROPY_NATS = 0.12
MAX_BFCL_DROP_PP = 1.5
MAX_SOLVABLE_FALSE_REFUSAL_RATE = 0.02


class Arm0GateError(RuntimeError):
    pass


def _input_record(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {"path": None, "exists": False, "sha256": None}
    p = Path(path)
    return {
        "path": str(p),
        "exists": p.exists() and p.is_file(),
        "sha256": sha256_file(p) if p.exists() and p.is_file() else None,
    }


def _load_json_object(path: str | Path, label: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise Arm0GateError(f"{label} file missing: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise Arm0GateError(f"{label} invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise Arm0GateError(f"{label} JSON root must be object, got {type(raw).__name__}")
    return raw


# ---------------------------------------------------------------------------
# Gate 1: runtime LoRA alpha/rank (NO config fallback)
# ---------------------------------------------------------------------------


def evaluate_gate1_lora(
    adapter_config_path: str | Path | None,
    merged_export_meta_path: str | Path | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "gate": "gate1_lora_alpha",
        "passed": False,
        "required_lora_alpha": LOCKED_LORA_ALPHA,
        "required_lora_rank": LOCKED_LORA_RANK,
        "inputs": [],
        "errors": [],
        "config_fallback_used": False,
    }
    provided = []
    if adapter_config_path is not None:
        provided.append(("adapter_config", Path(adapter_config_path)))
    if merged_export_meta_path is not None:
        provided.append(("merged_export_meta", Path(merged_export_meta_path)))
    if not provided:
        out["errors"].append("no runtime adapter_config.json or merged export metadata provided")
        return out

    all_valid = True
    observed: list[dict[str, Any]] = []
    for kind, path in provided:
        rec = {"kind": kind, **_input_record(path)}
        out["inputs"].append(rec)
        if not path.exists() or not path.is_file():
            rec["error"] = "runtime metadata file missing"
            out["errors"].append(f"{kind} missing: {path}")
            all_valid = False
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"invalid JSON: {exc}"
            out["errors"].append(f"{kind} invalid JSON: {exc}")
            all_valid = False
            continue
        if not isinstance(raw, dict):
            rec["error"] = "JSON root not object"
            out["errors"].append(f"{kind} JSON root not object")
            all_valid = False
            continue
        alpha = raw.get("lora_alpha")
        if alpha is None:
            rec["error"] = "missing lora_alpha"
            out["errors"].append(f"{kind} missing lora_alpha")
            all_valid = False
            continue
        rank = raw.get("r", raw.get("lora_r"))
        if rank is None:
            rec["error"] = "missing r/lora_r"
            out["errors"].append(f"{kind} missing r/lora_r")
            all_valid = False
            continue
        if isinstance(alpha, bool) or isinstance(rank, bool):
            rec["error"] = "bool lora_alpha/rank"
            out["errors"].append(f"{kind} lora_alpha/r must be integers")
            all_valid = False
            continue
        try:
            alpha_i = int(alpha)
            rank_i = int(rank)
        except (TypeError, ValueError):
            rec["error"] = f"non-integer lora_alpha/r: {alpha!r}/{rank!r}"
            out["errors"].append(f"{kind} non-integer lora_alpha/r")
            all_valid = False
            continue
        if float(alpha) != alpha_i or float(rank) != rank_i:
            rec["error"] = "non-integer numeric lora_alpha/r"
            out["errors"].append(f"{kind} non-integer numeric lora_alpha/r")
            all_valid = False
            continue
        rec["lora_alpha"] = alpha_i
        rec["r"] = rank_i
        if alpha_i != LOCKED_LORA_ALPHA:
            rec["error"] = f"lora_alpha={alpha_i} != {LOCKED_LORA_ALPHA}"
            out["errors"].append(rec["error"])
            all_valid = False
        if rank_i != LOCKED_LORA_RANK:
            rec["error"] = f"r={rank_i} != {LOCKED_LORA_RANK}"
            out["errors"].append(rec["error"])
            all_valid = False
        # If an explicit merged export bool exists and is false, fail closed.
        for merge_key in ("merged_export", "merge_on_export"):
            if merge_key in raw and raw.get(merge_key) is False:
                rec["error"] = f"{merge_key}=false in runtime merge metadata"
                out["errors"].append(rec["error"])
                all_valid = False
        observed.append(rec)
    out["observed"] = observed
    out["passed"] = bool(all_valid and observed)
    return out


# ---------------------------------------------------------------------------
# Gate 2: fixed-probe entropy
# ---------------------------------------------------------------------------


def evaluate_gate2_entropy(entropy_json_path: str | Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "gate": "gate2_entropy",
        "passed": False,
        "required_min_entropy_nats": MIN_ENTROPY_NATS,
        "input": _input_record(entropy_json_path),
        "errors": [],
    }
    if entropy_json_path is None:
        out["errors"].append("entropy JSON path missing")
        return out
    try:
        raw = _load_json_object(entropy_json_path, "entropy JSON")
    except Arm0GateError as exc:
        out["errors"].append(str(exc))
        return out
    entropy = raw.get("entropy_nats")
    probes = raw.get("num_probe_prompts")
    out["entropy_nats"] = entropy
    out["num_probe_prompts"] = probes
    if isinstance(entropy, bool) or not isinstance(entropy, (int, float)):
        out["errors"].append(f"entropy_nats missing/non-numeric: {entropy!r}")
        entropy_ok = False
    else:
        val = float(entropy)
        finite = math.isfinite(val)
        out["entropy_finite"] = finite
        if not finite:
            out["errors"].append(f"entropy_nats non-finite: {entropy!r}")
        entropy_ok = finite and val >= MIN_ENTROPY_NATS
        if finite and val < MIN_ENTROPY_NATS:
            out["errors"].append(f"entropy_nats={val} < {MIN_ENTROPY_NATS}")
    if isinstance(probes, bool) or not isinstance(probes, int):
        try:
            probes_i = int(probes) if probes is not None and not isinstance(probes, bool) else None
        except (TypeError, ValueError):
            probes_i = None
    else:
        probes_i = probes
    out["num_probe_prompts_int"] = probes_i
    probes_ok = probes_i is not None and probes_i > 0
    if not probes_ok:
        out["errors"].append(f"num_probe_prompts must be positive integer, got {probes!r}")
    out["passed"] = bool(entropy_ok and probes_ok)
    return out


# ---------------------------------------------------------------------------
# Gate 3: BFCL v4 Path B drop + solvable false refusal
# ---------------------------------------------------------------------------


def _coerce_rate(value: Any, label: str) -> tuple[float, str]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Arm0GateError(f"{label} must be numeric, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise Arm0GateError(f"{label} non-finite: {value!r}")
    if 0.0 <= v <= 1.0:
        return v, "fraction"
    if 1.0 < v <= 100.0:
        return v / 100.0, "percent_normalized_to_fraction"
    raise Arm0GateError(f"{label} outside [0,1] or [0,100]: {value!r}")


def _find_metric(raw: Mapping[str, Any], direct_keys: Sequence[str], nested_groups: Sequence[str]) -> Any:
    for key in direct_keys:
        if key in raw and raw.get(key) is not None and not isinstance(raw.get(key), Mapping):
            return raw.get(key)
    for group in nested_groups:
        node = raw.get(group)
        if isinstance(node, Mapping):
            for key in direct_keys:
                if key in node and node.get(key) is not None and not isinstance(node.get(key), Mapping):
                    return node.get(key)
            for subkey in ("accuracy", "score", "value", "rate"):
                if subkey in node and node.get(subkey) is not None and not isinstance(node.get(subkey), Mapping):
                    return node.get(subkey)
    return None


def _extract_bfcl(raw: Mapping[str, Any], *, require_false_refusal: bool) -> dict[str, Any]:
    overall_raw = _find_metric(
        raw,
        ("overall", "overall_score", "overall_accuracy", "path_b_overall", "total_score"),
        ("scores", "metrics", "bfcl", "path_b", "overall"),
    )
    mt_raw = _find_metric(
        raw,
        ("multi_turn", "multi_turn_score", "multi_turn_accuracy", "mt_score", "multi_turn_800"),
        ("scores", "metrics", "bfcl", "path_b", "multi_turn"),
    )
    fr_raw = _find_metric(
        raw,
        (
            "solvable_false_refusal_rate",
            "false_refusal_rate",
            "solvable_false_refusal",
            "false_refusal_rate_solvable",
            "false_refusal",
        ),
        ("scores", "metrics", "bfcl", "path_b", "false_refusal"),
    )
    if overall_raw is None:
        raise Arm0GateError("missing overall Path B score")
    if mt_raw is None:
        raise Arm0GateError("missing multi_turn Path B score")
    overall, overall_kind = _coerce_rate(overall_raw, "overall")
    mt, mt_kind = _coerce_rate(mt_raw, "multi_turn")
    result: dict[str, Any] = {
        "overall": overall,
        "overall_normalization": overall_kind,
        "multi_turn": mt,
        "multi_turn_normalization": mt_kind,
    }
    if fr_raw is None:
        if require_false_refusal:
            raise Arm0GateError("missing solvable false refusal rate")
        result["solvable_false_refusal_rate"] = None
    else:
        fr, fr_kind = _coerce_rate(fr_raw, "solvable_false_refusal_rate")
        result["solvable_false_refusal_rate"] = fr
        result["solvable_false_refusal_normalization"] = fr_kind
    return result


def _validate_bfcl_provenance(raw: Mapping[str, Any], label: str) -> list[str]:
    """Require BFCL Path B protocol / >=3-run mean / source command provenance."""
    errors: list[str] = []
    prov = raw.get("provenance") if isinstance(raw.get("provenance"), Mapping) else {}
    protocol = raw.get("protocol", prov.get("protocol"))
    if not isinstance(protocol, str) or "path_b" not in protocol.lower() or "bfcl" not in protocol.lower():
        errors.append(
            f"{label} provenance missing locked BFCL v4 Path B protocol "
            f"(got protocol={protocol!r})"
        )
    runs = raw.get("num_runs", raw.get("runs", raw.get("repeats", prov.get("num_runs", prov.get("runs")))))
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 3:
        errors.append(f"{label} provenance requires >=3-run mean (got runs={runs!r})")
    command = raw.get("source_command", raw.get("command", prov.get("source_command", prov.get("command"))))
    if not isinstance(command, str) or not command.strip():
        errors.append(f"{label} provenance missing non-empty source_command")
    return errors


def evaluate_gate3_bfcl(
    base_bfcl_path: str | Path | None,
    arm0_bfcl_path: str | Path | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "gate": "gate3_bfcl_and_false_refusal",
        "passed": False,
        "max_bfcl_drop_pp": MAX_BFCL_DROP_PP,
        "max_solvable_false_refusal_rate": MAX_SOLVABLE_FALSE_REFUSAL_RATE,
        "inputs": {
            "base_bfcl": _input_record(base_bfcl_path),
            "arm0_bfcl": _input_record(arm0_bfcl_path),
        },
        "errors": [],
    }
    if base_bfcl_path is None or arm0_bfcl_path is None:
        out["errors"].append("both --base-bfcl and --arm0-bfcl are required")
        return out
    try:
        base_raw = _load_json_object(base_bfcl_path, "base BFCL JSON")
        arm0_raw = _load_json_object(arm0_bfcl_path, "Arm 0 BFCL JSON")
        prov_errors = _validate_bfcl_provenance(base_raw, "base BFCL JSON") + _validate_bfcl_provenance(
            arm0_raw, "Arm 0 BFCL JSON"
        )
        if prov_errors:
            raise Arm0GateError("; ".join(prov_errors))
        base = _extract_bfcl(base_raw, require_false_refusal=False)
        arm0 = _extract_bfcl(arm0_raw, require_false_refusal=True)
    except Arm0GateError as exc:
        out["errors"].append(str(exc))
        return out
    if arm0.get("solvable_false_refusal_rate") is None:
        out["errors"].append("Arm 0 missing solvable false refusal rate")
        return out
    overall_drop_pp = (base["overall"] - arm0["overall"]) * 100.0
    mt_drop_pp = (base["multi_turn"] - arm0["multi_turn"]) * 100.0
    fr = float(arm0["solvable_false_refusal_rate"])
    out.update(
        {
            "base": base,
            "arm0": arm0,
            "overall_drop_pp": overall_drop_pp,
            "multi_turn_drop_pp": mt_drop_pp,
            "overall_drop_ok": overall_drop_pp <= MAX_BFCL_DROP_PP + 1e-9,
            "multi_turn_drop_ok": mt_drop_pp <= MAX_BFCL_DROP_PP + 1e-9,
            "solvable_false_refusal_ok": fr < MAX_SOLVABLE_FALSE_REFUSAL_RATE,
        }
    )
    if overall_drop_pp > MAX_BFCL_DROP_PP + 1e-9:
        out["errors"].append(
            f"overall drop {overall_drop_pp:.4f} pp > {MAX_BFCL_DROP_PP} pp"
        )
    if mt_drop_pp > MAX_BFCL_DROP_PP + 1e-9:
        out["errors"].append(
            f"multi_turn drop {mt_drop_pp:.4f} pp > {MAX_BFCL_DROP_PP} pp"
        )
    if fr >= MAX_SOLVABLE_FALSE_REFUSAL_RATE:
        out["errors"].append(
            f"solvable false refusal {fr} >= {MAX_SOLVABLE_FALSE_REFUSAL_RATE}"
        )
    out["passed"] = bool(
        out["overall_drop_ok"] and out["multi_turn_drop_ok"] and out["solvable_false_refusal_ok"]
    )
    return out


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def evaluate_all_gates(
    *,
    adapter_config_path: str | Path | None,
    merged_export_meta_path: str | Path | None,
    entropy_json_path: str | Path | None,
    base_bfcl_path: str | Path | None,
    arm0_bfcl_path: str | Path | None,
    out_dir: str | Path,
) -> dict[str, Any]:
    gates = {
        "gate1_lora_alpha": evaluate_gate1_lora(adapter_config_path, merged_export_meta_path),
        "gate2_entropy": evaluate_gate2_entropy(entropy_json_path),
        "gate3_bfcl_and_false_refusal": evaluate_gate3_bfcl(base_bfcl_path, arm0_bfcl_path),
    }
    all_passed = all(bool(g.get("passed")) for g in gates.values())
    prov = collect_git_provenance(REPO_ROOT)
    verdict: dict[str, Any] = {
        "schema_version": "arm0_gate_verdict_v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": prov["git_head"],
        "git_head_short": prov["git_head_short"],
        "git_dirty": prov["git_dirty"],
        "git_error": prov["git_error"],
        "ok": all_passed,
        "all_gates_passed": all_passed,
        "verdict": "pass" if all_passed else "fail",
        "gates": gates,
        "inputs": {
            "adapter_config": _input_record(adapter_config_path),
            "merged_export_meta": _input_record(merged_export_meta_path),
            "entropy_json": _input_record(entropy_json_path),
            "base_bfcl": _input_record(base_bfcl_path),
            "arm0_bfcl": _input_record(arm0_bfcl_path),
        },
        "thresholds": {
            "lora_alpha": LOCKED_LORA_ALPHA,
            "lora_r": LOCKED_LORA_RANK,
            "min_entropy_nats": MIN_ENTROPY_NATS,
            "max_bfcl_drop_pp": MAX_BFCL_DROP_PP,
            "max_solvable_false_refusal_rate": MAX_SOLVABLE_FALSE_REFUSAL_RATE,
        },
    }
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    verdict_path = out_path / "arm0_gate_verdict.json"
    verdict_path.write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest_path = write_sha256_manifest(out_path)
    verification = verify_sha256_manifest(manifest_path)
    if not verification.get("ok"):
        all_passed = False
    return {
        "ok": bool(all_passed),
        "verdict": "pass" if all_passed else "fail",
        "verdict_path": str(verdict_path),
        "verdict_sha256": sha256_file(verdict_path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_verify": verification,
        "gates": {
            name: {"passed": bool(g.get("passed")), "errors": g.get("errors", [])}
            for name, g in gates.items()
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter-config", type=Path, default=None)
    ap.add_argument("--merged-export-meta", type=Path, default=None)
    ap.add_argument("--entropy-json", type=Path, default=None)
    ap.add_argument("--base-bfcl", type=Path, default=None)
    ap.add_argument("--arm0-bfcl", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = evaluate_all_gates(
        adapter_config_path=args.adapter_config,
        merged_export_meta_path=args.merged_export_meta,
        entropy_json_path=args.entropy_json,
        base_bfcl_path=args.base_bfcl,
        arm0_bfcl_path=args.arm0_bfcl,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if summary["ok"] and summary["manifest_verify"].get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
