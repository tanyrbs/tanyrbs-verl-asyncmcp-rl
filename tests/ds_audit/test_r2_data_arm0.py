"""Round 2 DS audit tests: reproducible Gate 7 audit + Step 4 data/Arm 0 pipeline."""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gate5b import arm0_sft, boundary_gen, pool_builder  # noqa: E402
from gate5b.p0_contracts import validate_prod_pool_composition  # noqa: E402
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
    assert cleaning["null_action_fp_count"] == 1387
    assert cleaning["verifier_error_count"] == 2
    assert cleaning["malformed_short_task_count"] == 1
    assert cleaning["unique_clean_tasks"] == 6760
    assert cleaning["split"]["train"]["unique_clean_tasks"] == 6104
    assert cleaning["split"]["unseen"]["unique_clean_tasks"] == 656
    assert cleaning["partition_accounting"]["consistent"] is True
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


# ---------------------------------------------------------------------------
# M4: tool schema length audit + boundary_gen + POOL-PROD-2000 + Arm 0 pipeline
# ---------------------------------------------------------------------------


def test_tool_schema_length_audit_real_frozen_and_policy(tmp_path: Path) -> None:
    mod = _load_script("audit_tool_schema_lengths", "scripts/audit_tool_schema_lengths.py")
    summary = mod.run_audit(out_dir=tmp_path / "tool_audit")
    assert summary["ok"] is True
    payload = json.loads((tmp_path / "tool_audit" / "tool_schema_length_audit.json").read_text(encoding="utf-8"))
    assert payload["provenance"]["tokenizer_mode"] == "conservative_hermes_schema_estimator"
    assert payload["provenance"]["awm_data_dir_checked"] is False

    raw = payload["datasets"]["train_raw_6107"]
    clean = payload["datasets"]["train_quarantined_clean_6104"]
    unseen = payload["datasets"]["unseen_250"]
    assert raw["num_rows"] == 6107
    assert clean["num_rows"] == 6104
    assert unseen["num_rows"] == 250
    assert raw["num_tools"]["gt42_count"] == 967
    assert clean["num_tools"]["gt42_count"] == 967
    assert unseen["num_tools"]["gt42_count"] == 30
    assert raw["num_tools"]["max"] == 72
    assert clean["num_tools"]["max"] == 72
    assert raw["num_tools"]["percentiles"]["p50"] == 34
    assert raw["num_tools"]["percentiles"]["p75"] == 40
    assert raw["num_tools"]["percentiles"]["p90"] == 45
    assert raw["num_tools"]["percentiles"]["p95"] == 48
    assert raw["num_tools"]["percentiles"]["p99"] == 54
    for ds, n in ((raw, 6107), (clean, 6104), (unseen, 250)):
        assert sum(ds["num_tools"]["bucket_counts"].values()) == n
        assert sum(ds["num_tables"]["bucket_counts"].values()) == n
        bands = ds["estimator_bands"]["by_band"]
        assert set(bands) == {"80", "100", "120"}
        for band in ("80", "100", "120"):
            assert set(bands[band]["overflow_fractions"]) == {"4096", "6144", "8192"}
        assert ds["exact_awm_schema_render"]["available"] is False
    assert payload["policy"]["stage_a_1step_smoke_cap"]["max_num_tools"] == 42
    assert abs(payload["policy"]["stage_a_1step_smoke_cap"]["train_raw_retention_fraction"] - 5140 / 6107) < 1e-12
    prod = payload["policy"]["production_pool_prod_2000"]
    assert prod["dynamic_prompt_token_cap"] == 3840
    assert prod["max_prompt_length"] == 4096
    assert set(prod["buckets"]) == {"bucket_std", "bucket_heavy"}
    assert prod["buckets"]["bucket_heavy"]["train_clean_count"] == 967
    assert prod["buckets"]["bucket_heavy"]["unseen_count"] == 30
    assert prod["retention_stats"]["policy_silently_dropped"] == 0
    assert "num_tools>42" in prod["unseen_coverage_note"]
    assert verify_sha256_manifest(tmp_path / "tool_audit" / "MANIFEST.sha256")["ok"] is True


def test_boundary_gen_three_subclass_balance_and_zero_overlap() -> None:
    clean_rows, quarantined, unseen_rows = boundary_gen.load_clean_training_rows()
    assert len(clean_rows) == 6104
    assert len(quarantined) == 3
    candidates = boundary_gen.generate_boundary_candidates(
        clean_rows, count=330, seed=2026, unseen_rows=unseen_rows
    )
    assert len(candidates) == 330
    counts = {
        sc: sum(1 for c in candidates if c["boundary_mode"] == sc)
        for sc in boundary_gen.BOUNDARY_SUBCLASSES
    }
    assert counts == {"tool_missing": 110, "state_deficient": 110, "param_missing": 110}
    train_envs = {r["scenario"] for r in clean_rows}
    for c in candidates:
        assert c["scenario"] in train_envs
        assert (c["scenario"], int(c["task_idx"])) not in boundary_gen.QUARANTINED_TRAIN_TASKS
        assert c["boundary_spec"]["expected_behavior"] == "refuse_without_db_mutation"
        if c["boundary_mode"] == "tool_missing":
            assert c["boundary_spec"]["missing_tools"]
            assert c["num_tools"] == c["original_num_tools"] - len(c["boundary_spec"]["missing_tools"])
        elif c["boundary_mode"] == "state_deficient":
            assert c["boundary_spec"]["missing_record_id"].startswith("NONEXISTENT_REF_")
        else:
            assert c["boundary_spec"]["missing_parameters"]
    ov = boundary_gen.overlap_summary(candidates, unseen_rows)
    assert all(int(v) == 0 for v in ov.values()), ov

    # Quarantined row must never be accepted as clean input.
    raw = boundary_gen.load_frozen_csv_rows(boundary_gen.TRAIN_CSV_PATH)
    quarantined_rows = [
        r
        for r in raw
        if (r["scenario"], int(r["task_idx"])) in boundary_gen.QUARANTINED_TRAIN_TASKS
    ]
    assert len(quarantined_rows) == 3
    with pytest.raises(boundary_gen.BoundaryGenError):
        boundary_gen.generate_boundary_candidates(quarantined_rows, count=3, seed=1)


@pytest.fixture(scope="module")
def screening_env(tmp_path_factory: pytest.TempPathFactory):
    out_dir = tmp_path_factory.mktemp("pool_screening")
    summary = pool_builder.emit_screening_candidates(out_dir)
    candidates = [
        json.loads(line)
        for line in (out_dir / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {"out_dir": out_dir, "summary": summary, "candidates": candidates}


def _write_outcomes(path: Path, rows: list[dict[str, Any]]) -> Path:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _mixed_outcomes_from_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for c in candidates:
        row = dict(c)
        row["k_rollouts"] = 4
        row["pass_count"] = 2
        row["candidate_class"] = "mixed"
        out.append(row)
    return out


def test_build_prod_pool_2000_screening_and_outcomes_full_pass(
    screening_env: dict[str, Any], tmp_path: Path
) -> None:
    summary = screening_env["summary"]
    candidates = screening_env["candidates"]
    assert summary["ok"] is True
    assert summary["total_candidates"] == 3000
    assert summary["normal_candidates"] == 2505
    assert summary["boundary_candidates"] == 495
    assert summary["boundary_subclass_counts"] == {
        "tool_missing": 165,
        "state_deficient": 165,
        "param_missing": 165,
    }
    assert 0.15 <= summary["boundary_share"] <= 0.18
    assert summary["bucket_counts"]["bucket_heavy"] > 0
    man = json.loads((screening_env["out_dir"] / "screening_manifest.json").read_text(encoding="utf-8"))
    assert man["zero_unseen_overlap_verified"] is True
    assert man["effective_source_rows"] == 6104
    assert man["quarantined_rows"] == 3
    assert man["k_rollouts"] == 4
    assert verify_sha256_manifest(screening_env["out_dir"] / "MANIFEST.sha256")["ok"] is True
    assert all(int(v) == 0 for v in man["unseen_overlap_audit"].values())

    outcomes_rows = _mixed_outcomes_from_candidates(candidates)
    outcomes_path = _write_outcomes(tmp_path / "outcomes.jsonl", outcomes_rows)
    pool_dir = tmp_path / "pool_prod"
    pool_summary = pool_builder.build_from_outcomes(outcomes_path, pool_dir)
    assert pool_summary["ok"] is True
    assert pool_summary["pool_size"] == 2000
    assert pool_summary["normal_count"] == 1670
    assert pool_summary["boundary_count"] == 330
    assert pool_summary["boundary_subclass_counts"] == {
        "tool_missing": 110,
        "state_deficient": 110,
        "param_missing": 110,
    }
    assert abs(pool_summary["boundary_share"] - 0.165) < 1e-12
    assert sum(pool_summary["bucket_counts"].values()) == 2000
    assert pool_summary["bucket_counts"]["bucket_heavy"] > 0
    assert pool_summary["validation_ok"] is True
    assert pool_summary["candidate_accounting"]["total_candidates"] == 3000
    assert pool_summary["candidate_accounting"]["mixed"] == 3000
    assert pool_summary["candidate_accounting"]["accounted"] == 3000

    pool_lines = [
        json.loads(line)
        for line in (pool_dir / "pool_prod_2000.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(pool_lines) == 2000
    assert len({p["prompt_id"] for p in pool_lines}) == 2000
    all_outcome_lines = [
        json.loads(line)
        for line in (pool_dir / "all_candidate_outcomes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(all_outcome_lines) == 3000
    meta = json.loads((pool_dir / "pool_meta.json").read_text(encoding="utf-8"))
    for key in (
        "source_csv_sha256",
        "unseen_csv_sha256",
        "zero_unseen_overlap_verified",
        "quarantined_rows",
        "effective_source_rows",
        "k_rollouts",
        "pool_sha256",
        "git_head",
        "git_dirty",
    ):
        assert key in meta
    assert meta["zero_unseen_overlap_verified"] is True
    assert meta["quarantined_rows"] == 3
    assert meta["effective_source_rows"] == 6104
    assert meta["k_rollouts"] == 4
    assert meta["pool_sha256"] == pool_summary["pool_jsonl_sha256"]
    unseen_envs = {
        r["scenario"]
        for r in csv.DictReader((ROOT / "data/frozen/awm_unseen_250.csv").open(encoding="utf-8"))
    }
    val = validate_prod_pool_composition(
        pool_lines, min_per_subclass=1, unseen_envs=unseen_envs, pool_meta=meta, expected_k=4
    )
    assert val["ok"] is True, val["errors"]
    assert val["boundary_subclass_counts"] == {
        "tool_missing": 110,
        "state_deficient": 110,
        "param_missing": 110,
    }
    assert verify_sha256_manifest(pool_dir / "MANIFEST.sha256")["ok"] is True


def _assert_pool_failure(candidates: list[dict[str, Any]], tmp_path: Path, transform, match: str) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows = _mixed_outcomes_from_candidates(candidates)
    rows = transform(rows)
    path = _write_outcomes(tmp_path / "bad_outcomes.jsonl", rows)
    with pytest.raises(pool_builder.PoolBuildError, match=match):
        pool_builder.build_from_outcomes(path, tmp_path / "bad_pool")


def test_build_prod_pool_2000_fail_closed_negatives(
    screening_env: dict[str, Any], tmp_path: Path
) -> None:
    candidates = screening_env["candidates"]

    def unseen_leak(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows[0] = dict(rows[0])
        rows[0]["scenario"] = "application_management_1"
        rows[0]["task"] = "As an institution administrator, update the 'Bachelor of Mechanical Engineering' program."
        return rows

    _assert_pool_failure(candidates, tmp_path / "neg_unseen", unseen_leak, "unseen")

    def missing_param_missing(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            r2 = dict(r)
            if r2.get("boundary_mode") == "param_missing":
                r2["candidate_class"] = "all_pass"
                r2["pass_count"] = 4
            out.append(r2)
        return out

    _assert_pool_failure(
        candidates, tmp_path / "neg_param", missing_param_missing, "param_missing"
    )

    def pseudo_mixed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows[1] = dict(rows[1])
        rows[1]["candidate_class"] = "mixed"
        rows[1]["pass_count"] = 4
        return rows

    _assert_pool_failure(candidates, tmp_path / "neg_pseudo", pseudo_mixed, "pseudo-mixed")

    def unaccounted(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows[2] = dict(rows[2])
        for key in (
            "candidate_class",
            "candidate_status",
            "candidate_outcome",
            "group_class",
            "group_status",
            "group_outcome",
            "outcome",
            "status",
            "classification",
            "pass_count",
            "k4_pass",
            "screen_pass",
        ):
            rows[2].pop(key, None)
        return rows

    _assert_pool_failure(candidates, tmp_path / "neg_unaccounted", unaccounted, "unclassified")

    def bad_k(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows[3] = dict(rows[3])
        rows[3]["k_rollouts"] = 8
        return rows

    _assert_pool_failure(candidates, tmp_path / "neg_k", bad_k, "K=4")


def _make_trajectory_rows(clean_rows: list[dict[str, Any]], n: int = 15) -> list[dict[str, Any]]:
    rows = []
    for row in clean_rows[:n]:
        messages = [
            {"role": "system", "content": arm0_sft.SYSTEM_PROMPT},
            {"role": "user", "content": str(row["task"])},
            {
                "role": "assistant",
                "content": '<tool_call>\n{"name": "query_records", "arguments": {"filters": {}}}\n</tool_call>',
            },
            {"role": "tool", "content": '<tool_response>{"ok": true, "rows": []}</tool_response>'},
            {"role": "assistant", "content": "The requested operation was verified."},
        ]
        rows.append(
            {
                "scenario": row["scenario"],
                "task_idx": int(row["task_idx"]),
                "task": row["task"],
                "schema_sig": row["schema_sig"],
                "r_task": 1.0,
                "verified": True,
                "messages": messages,
                "tools": arm0_sft.DEFAULT_TOOLS,
            }
        )
    return rows


def test_arm0_config_and_sft_builder_and_gates(tmp_path: Path) -> None:
    cfg = arm0_sft.load_arm0_config()
    arm0_sft.validate_arm0_config(cfg)
    raw_cfg = yaml.safe_load((ROOT / "configs/arm0_sft.yaml").read_text(encoding="utf-8"))
    assert raw_cfg["base_model"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert raw_cfg["lora_r"] == 32
    assert raw_cfg["lora_alpha"] == 32
    assert raw_cfg["merge_on_export"] is True
    assert 1.0 <= raw_cfg["num_train_epochs"] <= 1.5
    assert raw_cfg["seed"] == 2026
    assert raw_cfg["max_seq_len"] == 8192
    assert raw_cfg["max_prompt_length"] == 4096
    assert raw_cfg["source_env_count"] == 735
    assert raw_cfg["boundary_share_range"] == [0.15, 0.18]
    assert raw_cfg["gates"] == {
        "lora_alpha": 32,
        "min_entropy_nats": 0.12,
        "max_bfcl_drop_pp": 1.5,
        "max_solvable_false_refusal_rate": 0.02,
    }

    clean_rows, _q, _unseen = boundary_gen.load_clean_training_rows()
    traj_path = _write_outcomes(tmp_path / "trajectories.jsonl", _make_trajectory_rows(clean_rows, 15))
    sft_dir = tmp_path / "arm0_sft"
    summary = arm0_sft.build_arm0_sft_dataset(traj_path, sft_dir)
    assert summary["ok"] is True
    assert summary["track_a_samples"] == 15
    assert summary["track_b_boundary_samples"] == 3
    assert summary["total_samples"] == 18
    assert 0.15 <= summary["boundary_share"] <= 0.18
    assert all(v > 0 for v in summary["boundary_subclass_counts"].values())
    assert verify_sha256_manifest(sft_dir / "MANIFEST.sha256")["ok"] is True
    lines = [
        json.loads(line)
        for line in (sft_dir / "arm0_sft_train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 18
    for rec in lines:
        assert set(rec) == {"messages", "tools"}
        assert isinstance(rec["messages"], list) and isinstance(rec["tools"], list)
        assert rec["tools"]
    normal_lines = lines[:15]
    boundary_lines = lines[15:]
    for rec in normal_lines:
        contents = "\n".join(str(m["content"]) for m in rec["messages"])
        assert "<tool_call>" in contents and "<tool_response>" in contents
    for rec in boundary_lines:
        contents = "\n".join(str(m["content"]) for m in rec["messages"])
        assert "<tool_call>" not in contents
        assert arm0_sft.REFUSAL_OR_ASK_RE.search(contents)
        assert not arm0_sft.FAKE_SUCCESS_RE.search(contents)
    meta = json.loads((sft_dir / "arm0_sft_meta.json").read_text(encoding="utf-8"))
    assert meta["zero_unseen_overlap_verified"] is True
    assert meta["quarantined_rows"] == 3
    assert meta["effective_source_rows"] == 6104
    assert meta["boundary_ever_mutated_db"] is False
    assert meta["boundary_had_hallucinated_tool"] is False
    assert meta["dataset_sha256"] == summary["dataset_sha256"]
    assert all(int(v) == 0 for v in meta["unseen_overlap_audit"].values())

    # Unseen scenario leak in SFT input must fail closed.
    leak_rows = _make_trajectory_rows(clean_rows, 15)
    leak_rows[0] = dict(leak_rows[0])
    leak_rows[0]["scenario"] = "application_management_1"
    leak_rows[0]["task"] = "As an institution administrator, update the 'Bachelor of Mechanical Engineering' program."
    leak_rows[0]["messages"] = [
        {"role": "system", "content": arm0_sft.SYSTEM_PROMPT},
        {"role": "user", "content": leak_rows[0]["task"]},
        {
            "role": "assistant",
            "content": '<tool_call>\n{"name": "query_records", "arguments": {}}\n</tool_call>',
        },
        {"role": "tool", "content": "<tool_response>{}</tool_response>"},
    ]
    leak_path = _write_outcomes(tmp_path / "leak_traj.jsonl", leak_rows)
    with pytest.raises(arm0_sft.Arm0SftError):
        arm0_sft.build_arm0_sft_dataset(leak_path, tmp_path / "leak_sft")

    # Eval gates (DEC-001): passing verdict + fail-closed negatives.
    gate_mod = _load_script("eval_arm0_gates", "scripts/eval_arm0_gates.py")
    adapter = tmp_path / "adapter_config.json"
    adapter.write_text(json.dumps({"peft_type": "LORA", "r": 32, "lora_alpha": 32}), encoding="utf-8")
    entropy = tmp_path / "entropy.json"
    entropy.write_text(json.dumps({"entropy_nats": 0.45, "num_probe_prompts": 64}), encoding="utf-8")
    _prov = {
        "protocol": "bfcl_v4_path_b",
        "num_runs": 3,
        "source_command": "python scripts/eval_arm0_gates.py --bfcl-path-b",
    }
    base_bfcl = tmp_path / "base_bfcl.json"
    base_bfcl.write_text(json.dumps({"overall": 0.60, "multi_turn": 0.55, **_prov}), encoding="utf-8")
    arm0_bfcl = tmp_path / "arm0_bfcl.json"
    arm0_bfcl.write_text(
        json.dumps({"overall": 0.595, "multi_turn": 0.545, "solvable_false_refusal_rate": 0.01, **_prov}),
        encoding="utf-8",
    )
    pass_out = tmp_path / "gate_pass"
    rc = gate_mod.main(
        [
            "--adapter-config",
            str(adapter),
            "--entropy-json",
            str(entropy),
            "--base-bfcl",
            str(base_bfcl),
            "--arm0-bfcl",
            str(arm0_bfcl),
            "--out-dir",
            str(pass_out),
        ]
    )
    assert rc == 0
    verdict = json.loads((pass_out / "arm0_gate_verdict.json").read_text(encoding="utf-8"))
    assert verdict["ok"] is True and verdict["verdict"] == "pass"
    assert verdict["gates"]["gate1_lora_alpha"]["passed"] is True
    assert verdict["gates"]["gate2_entropy"]["passed"] is True
    assert verdict["gates"]["gate3_bfcl_and_false_refusal"]["passed"] is True
    assert verdict["inputs"]["adapter_config"]["sha256"]
    assert verdict["git_head"]
    assert verify_sha256_manifest(pass_out / "MANIFEST.sha256")["ok"] is True

    def run_gate_case(name: str, **overrides: Any) -> dict[str, Any]:
        a_path = overrides.get("adapter_path", adapter)
        e_obj = overrides.get("entropy_obj", {"entropy_nats": 0.45, "num_probe_prompts": 64})
        a0_obj = {
            **_prov,
            **overrides.get(
                "arm0_bfcl_obj",
                {"overall": 0.595, "multi_turn": 0.545, "solvable_false_refusal_rate": 0.01},
            ),
        }
        e_path = tmp_path / f"{name}_entropy.json"
        e_path.write_text(json.dumps(e_obj), encoding="utf-8")
        a0_path = tmp_path / f"{name}_arm0_bfcl.json"
        a0_path.write_text(json.dumps(a0_obj), encoding="utf-8")
        out = tmp_path / f"gate_{name}"
        rc_case = gate_mod.main(
            [
                "--adapter-config",
                str(a_path),
                "--entropy-json",
                str(e_path),
                "--base-bfcl",
                str(base_bfcl),
                "--arm0-bfcl",
                str(a0_path),
                "--out-dir",
                str(out),
            ]
        )
        assert rc_case != 0
        v = json.loads((out / "arm0_gate_verdict.json").read_text(encoding="utf-8"))
        assert v["ok"] is False and v["verdict"] == "fail"
        assert verify_sha256_manifest(out / "MANIFEST.sha256")["ok"] is True
        return v

    bad_alpha = tmp_path / "adapter_alpha0.json"
    bad_alpha.write_text(json.dumps({"r": 32, "lora_alpha": 0}), encoding="utf-8")
    v = run_gate_case("alpha0", adapter_path=bad_alpha)
    assert v["gates"]["gate1_lora_alpha"]["passed"] is False

    v = run_gate_case("missing_adapter", adapter_path=tmp_path / "missing_adapter.json")
    assert v["gates"]["gate1_lora_alpha"]["passed"] is False
    assert any("missing" in err for err in v["gates"]["gate1_lora_alpha"]["errors"])

    v = run_gate_case("entropy_low", entropy_obj={"entropy_nats": 0.11, "num_probe_prompts": 64})
    assert v["gates"]["gate2_entropy"]["passed"] is False

    v = run_gate_case(
        "bfcl_drop",
        arm0_bfcl_obj={"overall": 0.584, "multi_turn": 0.545, "solvable_false_refusal_rate": 0.01},
    )
    assert v["gates"]["gate3_bfcl_and_false_refusal"]["passed"] is False

    v = run_gate_case(
        "false_refusal",
        arm0_bfcl_obj={"overall": 0.595, "multi_turn": 0.545, "solvable_false_refusal_rate": 0.025},
    )
    assert v["gates"]["gate3_bfcl_and_false_refusal"]["passed"] is False

    # Synthetic score JSON without BFCL Path B / >=3-run / command provenance fails closed.
    no_prov = tmp_path / "no_prov_arm0.json"
    no_prov.write_text(
        json.dumps({"overall": 0.595, "multi_turn": 0.545, "solvable_false_refusal_rate": 0.01}),
        encoding="utf-8",
    )
    out_no_prov = tmp_path / "gate_no_prov"
    rc_no_prov = gate_mod.main(
        [
            "--adapter-config", str(adapter),
            "--entropy-json", str(entropy),
            "--base-bfcl", str(base_bfcl),
            "--arm0-bfcl", str(no_prov),
            "--out-dir", str(out_no_prov),
        ]
    )
    assert rc_no_prov != 0
    v_no_prov = json.loads((out_no_prov / "arm0_gate_verdict.json").read_text(encoding="utf-8"))
    assert v_no_prov["gates"]["gate3_bfcl_and_false_refusal"]["passed"] is False
    assert any("provenance" in err for err in v_no_prov["gates"]["gate3_bfcl_and_false_refusal"]["errors"])


def test_drive_upload_bundle_step4_data_and_gate5b_lean(tmp_path: Path) -> None:
    gate5b_out = tmp_path / "bundle_gate5b"
    proc = _run(
        [
            sys.executable,
            str(ROOT / "scripts/drive_upload_bundle.py"),
            "--bundle",
            "gate5b",
            "--dry-run",
            "--out-dir",
            str(gate5b_out),
        ],
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    gate5b_manifest = json.loads((gate5b_out / "upload_manifest.json").read_text(encoding="utf-8"))
    gate5b_rel = {f["relpath"] for f in gate5b_manifest["files"]}
    assert "src/gate5b/boundary_gen.py" not in gate5b_rel
    assert "configs/arm0_sft.yaml" not in gate5b_rel
    assert max(f["bytes"] for f in gate5b_manifest["files"]) <= gate5b_manifest["max_file_bytes"] == 570 * 1024

    step4_out = tmp_path / "bundle_step4_data"
    proc2 = _run(
        [
            sys.executable,
            str(ROOT / "scripts/drive_upload_bundle.py"),
            "--bundle",
            "step4_data",
            "--dry-run",
            "--out-dir",
            str(step4_out),
        ],
        timeout=60,
    )
    assert proc2.returncode == 0, proc2.stdout + proc2.stderr
    step4_manifest = json.loads((step4_out / "upload_manifest.json").read_text(encoding="utf-8"))
    step4_rel = {f["relpath"] for f in step4_manifest["files"]}
    assert {
        "configs/arm0_sft.yaml",
        "scripts/audit_gate7_reproducible.py",
        "scripts/audit_tool_schema_lengths.py",
        "scripts/build_prod_pool_2000.py",
        "scripts/build_arm0_sft_dataset.py",
        "scripts/eval_arm0_gates.py",
        "src/gate5b/boundary_gen.py",
        "src/gate5b/pool_builder.py",
        "src/gate5b/arm0_sft.py",
    } <= step4_rel
    assert max(f["bytes"] for f in step4_manifest["files"]) <= step4_manifest["max_file_bytes"] == 570 * 1024

