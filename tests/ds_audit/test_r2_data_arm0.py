"""Round 2 DS audit tests: reproducible Gate 7 audit + Step 4 data/Arm 0 pipeline."""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gate5b.telemetry import verify_sha256_manifest  # noqa: E402


def _load_script(name: str, relpath: str):
    path = ROOT / relpath
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(cmd: list[str], *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)


# ---------------------------------------------------------------------------
# M3: scripts/audit_gate7_reproducible.py
# ---------------------------------------------------------------------------


def test_gate7_repro_audit_passes_on_real_frozen_data(tmp_path: Path) -> None:
    out_dir = tmp_path / "gate7_evidence"
    proc = _run(
        [
            sys.executable,
            str(ROOT / "scripts" / "audit_gate7_reproducible.py"),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads((out_dir / "gate7_repro_audit.json").read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["frozen_integrity"]["ok"] is True
    assert payload["inputs"]["awm_clean_1000_json"]["ok"] is True

    cleaning = payload["cleaning_repro"]
    assert cleaning["clean_environments"] == 815
    assert cleaning["raw_task_records"] == 8159
    assert cleaning["deduplicated_unique_total_tasks"] == 8150
    assert cleaning["verifier_duplicate_extras"] == 9
    assert len(cleaning["environments_with_duplicate_verifiers"]) == 8
    assert cleaning["unique_clean_tasks"] == 6761
    assert cleaning["split"]["train"]["unique_clean_tasks"] == 6105
    assert cleaning["split"]["unseen"]["unique_clean_tasks"] == 656
    assert cleaning["split"]["train"]["envs"] == 735
    assert cleaning["split"]["unseen"]["envs"] == 80
    q = cleaning["runtime_quarantine"]
    assert q["input_rows"] == 6107
    assert q["effective_clean_rows"] == 6104
    assert q["quarantined_count"] == 3
    assert q["matches_expected_three"] is True

    prefix = payload["unseen_250_prefix_sampling"]
    assert prefix["rows"] == 250
    assert prefix["envs"] == 80
    assert prefix["all_rows_strictly_clean"] is True
    assert prefix["rows_from_first_10"] == 40
    assert prefix["rows_from_remaining_70"] == 210
    assert prefix["rows_from_first_10"] + prefix["rows_from_remaining_70"] == 250
    assert prefix["matches_frozen_row_for_row"] is True
    assert prefix["all_clean_unseen_count"] == 656
    assert prefix["unused_heldout_clean_count"] == 406
    assert len(prefix["unused_heldout_clean_tasks"]) == 406

    variants = payload["overlap_audits"]["variants"]
    assert set(variants) == {
        "train_raw_6107_vs_unseen_250",
        "train_quarantined_clean_6104_vs_unseen_250",
        "train_raw_6107_vs_unseen_all_clean_656",
        "train_quarantined_clean_6104_vs_unseen_all_clean_656",
    }
    for rec in variants.values():
        assert rec["scenario_overlap"] == 0
        assert rec["schema_sig_overlap"] == 0
        assert rec["exact_normalized_task_overlap"] == 0
        assert rec["word_level_13gram_overlap"] == 0
        assert rec["word_level_13gram_overlap_regex_alnum"] == 0
        assert rec["word_level_13gram_overlap_whitespace"] == 0
        assert rec["exact_table_tool_overlap"]["checked"] is False
        assert rec["exact_table_tool_overlap"]["exact_table_set_overlap"] is None
        assert rec["exact_table_tool_overlap"]["exact_tool_set_overlap"] is None

    prov = payload["table_tool_names_provenance"]
    assert prov["table_tool_names_available_locally"] is False
    assert prov["awm_data_dir_checked"] is False
    assert "schema_sig" in prov["local_checked_fields"]
    assert payload["checks"]["zero_overlap_all_checked_variants"] is True
    assert verify_sha256_manifest(out_dir / "MANIFEST.sha256")["ok"] is True


def test_gate7_repro_audit_detects_synthetic_13gram_injection() -> None:
    mod = _load_script("audit_gate7_reproducible", "scripts/audit_gate7_reproducible.py")
    unseen_task = " ".join(f"w{i}" for i in range(20))
    train_task = "synthetic-prefix " + " ".join(f"w{i}" for i in range(13))
    rec = mod.overlap_counts(
        [{"scenario": "train_env", "task": train_task, "schema_sig": "sig_t"}],
        [{"scenario": "unseen_env", "task": unseen_task, "schema_sig": "sig_u"}],
    )
    assert rec["word_level_13gram_overlap_regex_alnum"] >= 1
    assert rec["word_level_13gram_overlap_whitespace"] >= 1
    assert rec["word_level_13gram_overlap"] >= 1

    clean = mod.overlap_counts(
        [{"scenario": "train_env", "task": "totally distinct alpha beta gamma", "schema_sig": "sig_t"}],
        [{"scenario": "unseen_env", "task": unseen_task, "schema_sig": "sig_u"}],
    )
    assert clean["word_level_13gram_overlap"] == 0


def test_gate7_repro_audit_detects_table_tool_overlap_with_mock_awm_data_dir(tmp_path: Path) -> None:
    train_rows = list(csv.DictReader((ROOT / "data/frozen/awm_train_candidates.csv").open(encoding="utf-8")))
    unseen_rows = list(csv.DictReader((ROOT / "data/frozen/awm_unseen_250.csv").open(encoding="utf-8")))
    train_scenarios = sorted({r["scenario"] for r in train_rows})
    unseen_scenarios = sorted({r["scenario"] for r in unseen_rows})

    awm_dir = tmp_path / "mock_awm_data"
    awm_dir.mkdir()
    with (awm_dir / "gen_db.jsonl").open("w", encoding="utf-8") as f_db, (
        awm_dir / "gen_tools.jsonl"
    ).open("w", encoding="utf-8") as f_tools:
        for sc in sorted(set(train_scenarios) | set(unseen_scenarios)):
            # Deliberate signature collision between one train and one unseen scenario.
            if sc in {train_scenarios[0], unseen_scenarios[0]}:
                tables = ["shared_table_alpha", "shared_table_beta"]
                tools = ["shared_tool_alpha", "shared_tool_beta"]
            else:
                tables = [f"tbl_{sc}_a", f"tbl_{sc}_b"]
                tools = [f"tool_{sc}_a", f"tool_{sc}_b"]
            f_db.write(
                json.dumps(
                    {
                        "scenario": sc,
                        "db_schema": {
                            "tables": [{"name": t, "ddl": f"CREATE TABLE {t} (id INTEGER)"} for t in tables]
                        },
                    }
                )
                + "\n"
            )
            f_tools.write(json.dumps({"scenario": sc, "tools": [{"name": t} for t in tools]}) + "\n")

    out_dir = tmp_path / "overlap_evidence"
    proc = _run(
        [
            sys.executable,
            str(ROOT / "scripts" / "audit_gate7_reproducible.py"),
            "--out-dir",
            str(out_dir),
            "--awm-data-dir",
            str(awm_dir),
        ]
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    payload = json.loads((out_dir / "gate7_repro_audit.json").read_text(encoding="utf-8"))
    assert payload["ok"] is False
    assert payload["table_tool_names_provenance"]["awm_data_dir_checked"] is True
    assert payload["table_tool_overlap"]["checked"] is True
    assert payload["table_tool_overlap"]["exact_table_set_signature_overlap"] >= 1
    assert payload["table_tool_overlap"]["exact_tool_set_signature_overlap"] >= 1
    assert payload["checks"]["table_tool_exact_set_overlap_zero"] is False

    # Same mock layout with unique names yields zero exact-set overlap.
    mod = _load_script("audit_gate7_reproducible", "scripts/audit_gate7_reproducible.py")
    names: dict[str, dict[str, set[str]]] = {}
    for sc in sorted(set(train_scenarios) | set(unseen_scenarios)):
        names[sc] = {"tables": {f"tbl_{sc}"}, "tools": {f"tool_{sc}"}}
    ok_overlap = mod.compute_table_tool_overlap(names, train_scenarios, unseen_scenarios)
    assert ok_overlap["exact_table_set_signature_overlap"] == 0
    assert ok_overlap["exact_tool_set_signature_overlap"] == 0
