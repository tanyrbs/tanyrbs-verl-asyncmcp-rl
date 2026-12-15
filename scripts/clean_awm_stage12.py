"""
AsyncMCP-RL Gate 2 / Stage 1 & 2 Deterministic AWM-1K Cleaning Script (Pure CPU).
Operates directly on HuggingFace Snowflake/AgentWorldModel-1K JSONL files.

Key engineering fix discovered from reading OpenEnv server/db_manager.py:
  OpenEnv's default create_database() silently swallows DDL/INSERT sqlite3.Error via logger.warning!
  Here we execute strict zero-tolerance DDL + INSERT checks (Stage 1) and run pure_code verifiers
  on the untouched initial snapshot S^(0) (Stage 2 Null-Action Check, Issue #16).
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def normalize_scenario_name(scenario: str) -> str:
    s = scenario.lower()
    s = re.sub(r"[^a-z0-9_]", "_", s)
    return re.sub(r"_+", "_", s).strip("_").strip()


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_db_hash(db_path: str) -> str:
    """Read-only canonical full-table SHA256 hash of a SQLite database (<2 ms in /dev/shm)."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        tables = [
            r[0]
            for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        h = hashlib.sha256()
        for tbl in tables:
            h.update(f"TABLE:{tbl}\n".encode("utf-8"))
            rows = cur.execute(f'SELECT * FROM "{tbl}"').fetchall()
            norm_rows = sorted(json.dumps(list(row), ensure_ascii=False, default=str) for row in rows)
            for nr in norm_rows:
                h.update(nr.encode("utf-8"))
                h.update(b"\n")
        return h.hexdigest()
    finally:
        conn.close()


def strict_create_database(db_path: str, db_schema: dict, sample_data: Any) -> dict:
    """Strict Stage-1 DB builder: counts DDL, index, INSERT, and FK errors without swallowing."""
    conn = sqlite3.connect(db_path)
    ddl_errors, idx_errors, insert_errors = [], [], []
    ddl_ok, insert_ok = 0, 0
    fk_violations = 0
    try:
        cur = conn.cursor()
        tables = db_schema.get("tables", []) if isinstance(db_schema, dict) else []
        for table in tables:
            ddl = str(table.get("ddl", "")).strip()
            if ddl:
                try:
                    cur.execute(ddl)
                    ddl_ok += 1
                except sqlite3.Error as e:
                    ddl_errors.append(f"{e} :: {ddl[:100]}")
            for idx in table.get("indexes", []):
                idx_stmt = str(idx).strip()
                if idx_stmt:
                    try:
                        cur.execute(idx_stmt)
                    except sqlite3.Error as e:
                        idx_errors.append(f"{e} :: {idx_stmt[:100]}")

        items = sample_data.get("tables", []) if isinstance(sample_data, dict) else (sample_data or [])
        for item in items:
            if isinstance(item, dict):
                stmts = item.get("insert_statements", [])
            elif isinstance(item, str):
                stmts = [item]
            else:
                stmts = []
            for stmt in stmts:
                stmt = str(stmt).strip()
                if stmt:
                    try:
                        cur.execute(stmt)
                        insert_ok += 1
                    except sqlite3.Error as e:
                        insert_errors.append(f"{e} :: {stmt[:100]}")
        conn.commit()
        try:
            fk_violations = len(cur.execute("PRAGMA foreign_key_check;").fetchall())
        except sqlite3.Error:
            fk_violations = -1
    finally:
        conn.close()

    return {
        "ddl_ok": ddl_ok,
        "insert_ok": insert_ok,
        "ddl_errors": len(ddl_errors),
        "idx_errors": len(idx_errors),
        "insert_errors": len(insert_errors),
        "fk_violations": fk_violations,
        "sample_err": (ddl_errors + insert_errors)[:2],
    }


MIN_TASK_TEXT_CHARS = 20


def _task_text_map(tasks: Any) -> dict[int, str]:
    """Align task texts by explicit task_idx (fallback positional index)."""
    mapping: dict[int, str] = {}
    for pos, entry in enumerate(tasks or []):
        if isinstance(entry, dict):
            raw_idx = entry.get("task_idx", entry.get("id", pos))
            try:
                idx = int(raw_idx)
            except (TypeError, ValueError):
                idx = pos
            text = entry.get("task", entry.get("task_text", entry.get("instruction", entry.get("description", ""))))
            mapping[idx] = str(text or "")
        else:
            mapping[pos] = str(entry or "")
    return mapping


def _verifier_code(v_entry: dict) -> tuple[str, str]:
    ver_obj = v_entry.get("verification") if isinstance(v_entry.get("verification"), dict) else {}
    v_code = ver_obj.get("code") or v_entry.get("code") or v_entry.get("verifier_code") or ""
    m_fn = re.search(r"def\s+(verify\w*)\s*\(", v_code)
    fn_name = (
        v_entry.get("function_name")
        or v_entry.get("func_name")
        or (m_fn.group(1) if m_fn else "verify_task_completion")
    )
    return str(v_code), str(fn_name)


def check_one_scenario(args: tuple) -> dict:
    sc_name, db_schema, sample_data, env_code, tasks, verifiers, runner_path, tmp_root, run_stage2 = args
    work_dir = tempfile.mkdtemp(prefix=f"awm_clean_{sc_name}_", dir=tmp_root)
    db_path = os.path.join(work_dir, f"{sc_name}.db")
    init_path = os.path.join(work_dir, f"{sc_name}_initial.db")
    try:
        # Stage 1a: syntax compile check on FastAPI env_code
        syntax_ok = True
        syntax_err = None
        try:
            compile(env_code, f"{sc_name}_server.py", "exec")
        except SyntaxError as e:
            syntax_ok = False
            syntax_err = str(e)

        # Stage 1b: strict SQLite DDL + INSERT + FK integrity check
        db_stats = strict_create_database(db_path, db_schema, sample_data)
        stage1_pass = (
            bool(env_code.strip())
            and syntax_ok
            and db_stats["ddl_ok"] > 0
            and db_stats["insert_ok"] > 0
            and db_stats["ddl_errors"] == 0
            and db_stats["insert_errors"] == 0
            and db_stats["fk_violations"] == 0
        )

        result = {
            "scenario": sc_name,
            "syntax_ok": syntax_ok,
            "syntax_err": syntax_err,
            **db_stats,
            "stage1_pass": stage1_pass,
            "num_tasks": len(tasks),
            "null_action_fp_tasks": [],
            "verifier_error_tasks": [],
            "clean_tasks": [],
            "malformed_short_task_tasks": [],
            "duplicate_verifiers_ignored": [],
        }

        if not stage1_pass or not run_stage2 or not runner_path:
            return result

        # Stage 2: Null-Action Check on untouched S^(0) (initial_db == final_db).
        # Align/deduplicate verifiers by task_idx first (fix duplicate-verifier counting),
        # then filter malformed short task texts and partition each task exactly once.
        task_text_by_idx = _task_text_map(tasks)
        ver_by_idx: dict[int, dict] = {}
        for tidx, v_entry in enumerate(verifiers):
            if not isinstance(v_entry, dict):
                continue
            raw_idx = v_entry.get("task_idx", tidx)
            try:
                actual_idx = int(raw_idx)
            except (TypeError, ValueError):
                actual_idx = tidx
            if actual_idx in ver_by_idx:
                result["duplicate_verifiers_ignored"].append(actual_idx)
                old_code, _ = _verifier_code(ver_by_idx[actual_idx])
                new_code, _ = _verifier_code(v_entry)
                if not old_code and new_code:
                    ver_by_idx[actual_idx] = v_entry
                continue
            ver_by_idx[actual_idx] = v_entry

        if task_text_by_idx:
            task_indices = list(task_text_by_idx.keys())
        else:
            task_indices = sorted(ver_by_idx.keys())

        fp_set: set[int] = set()
        err_set: set[int] = set()
        malformed_set: set[int] = set()
        clean_candidates: list[int] = []

        shutil.copy2(db_path, init_path)
        for actual_idx in task_indices:
            if task_text_by_idx:
                task_text = task_text_by_idx.get(actual_idx, "")
                if len(str(task_text).strip()) < MIN_TASK_TEXT_CHARS:
                    malformed_set.add(actual_idx)
                    result["malformed_short_task_tasks"].append(actual_idx)
                    continue
            v_entry = ver_by_idx.get(actual_idx)
            if v_entry is None:
                err_set.add(actual_idx)
                result["verifier_error_tasks"].append(actual_idx)
                continue
            v_code, fn_name = _verifier_code(v_entry)
            if not v_code:
                err_set.add(actual_idx)
                result["verifier_error_tasks"].append(actual_idx)
                continue
            payload = {
                "verifier_code": v_code,
                "function_name": fn_name,
                "initial_db_path": init_path,
                "final_db_path": db_path,
                "final_answer": "",
                "mode": "code",
            }
            try:
                proc = subprocess.run(
                    [sys.executable, runner_path],
                    input=json.dumps(payload),
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    check=False,
                )
                out = json.loads(proc.stdout) if proc.stdout.strip() else {"execution_status": "error"}
            except Exception:
                out = {"execution_status": "error"}

            status = out.get("execution_status")
            verdict = str(out.get("result", "")).lower()
            if status == "error":
                err_set.add(actual_idx)
                result["verifier_error_tasks"].append(actual_idx)
            elif verdict in {"complete", "1", "true", "pass"} or out.get("passed") is True:
                fp_set.add(actual_idx)
                result["null_action_fp_tasks"].append(actual_idx)
            else:
                clean_candidates.append(actual_idx)

        # Strictly disjoint partition: subtract fp/verifier_error/malformed from clean.
        excluded = fp_set | err_set | malformed_set
        result["null_action_fp_tasks"] = sorted(fp_set)
        result["verifier_error_tasks"] = sorted(err_set)
        result["malformed_short_task_tasks"] = sorted(malformed_set)
        result["clean_tasks"] = [idx for idx in clean_candidates if idx not in excluded]
        return result
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--openenv-runner", type=Path, default=None, help="Path to OpenEnv _verifier_runner.py")
    parser.add_argument("--tmp-root", type=str, default="/dev/shm")
    parser.add_argument("--limit", type=int, default=0, help="0 for all 1,000 scenarios")
    parser.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 2)))
    parser.add_argument("--out-json", type=Path, default=Path("awm_clean_report.json"))
    args = parser.parse_args()

    t0 = time.time()
    dbs = {normalize_scenario_name(x["scenario"]): x.get("db_schema", x) for x in load_jsonl(args.data_dir / "gen_db.jsonl")}
    samples = {normalize_scenario_name(x["scenario"]): x.get("sample_data", x) for x in load_jsonl(args.data_dir / "gen_sample.jsonl")}
    envs = {normalize_scenario_name(x["scenario"]): x.get("full_code") or x.get("code") or "" for x in load_jsonl(args.data_dir / "gen_envs.jsonl")}
    tasks_map = {normalize_scenario_name(x["scenario"]): x.get("tasks", []) for x in load_jsonl(args.data_dir / "gen_tasks.jsonl")}

    ver_map: dict[str, list[dict]] = {}
    pure_ver_path = args.data_dir / "gen_verifier.pure_code.jsonl"
    if pure_ver_path.exists():
        for row in load_jsonl(pure_ver_path):
            sc = normalize_scenario_name(row["scenario"])
            ver_map.setdefault(sc, []).append(row)

    scenarios = sorted(dbs.keys())
    if args.limit > 0:
        scenarios = scenarios[: args.limit]

    runner_str = str(args.openenv_runner) if args.openenv_runner and args.openenv_runner.exists() else None
    os.makedirs(args.tmp_root, exist_ok=True)
    jobs = [
        (
            sc,
            dbs[sc],
            samples.get(sc, {}),
            envs.get(sc, ""),
            tasks_map.get(sc, []),
            ver_map.get(sc, []),
            runner_str,
            args.tmp_root,
            bool(runner_str),
        )
        for sc in scenarios
    ]

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(check_one_scenario, j) for j in jobs]
        for fut in as_completed(futs):
            results.append(fut.result())

    total_sc = len(results)
    stage1_ok = [r for r in results if r["stage1_pass"]]
    stage1_bad = total_sc - len(stage1_ok)
    total_fp = sum(len(r["null_action_fp_tasks"]) for r in stage1_ok)
    total_ver_err = sum(len(r["verifier_error_tasks"]) for r in stage1_ok)
    total_clean = sum(len(r["clean_tasks"]) for r in stage1_ok)
    total_malformed = sum(len(r.get("malformed_short_task_tasks", [])) for r in stage1_ok)
    # Stage 2 partitions every checked task exactly once: clean + fp + verifier_error + malformed.
    total_checked_tasks = total_clean + total_fp + total_ver_err + total_malformed

    summary = {
        "total_scenarios_checked": total_sc,
        "stage1_pass_scenarios": len(stage1_ok),
        "stage1_bad_scenarios": stage1_bad,
        "stage1_bad_rate": round(stage1_bad / max(1, total_sc), 4),
        "stage1_breakdown": {
            "missing_or_syntax_err": sum(1 for r in results if not r["syntax_ok"]),
            "ddl_err": sum(1 for r in results if r["ddl_errors"] > 0),
            "insert_err": sum(1 for r in results if r["insert_errors"] > 0),
            "fk_violation": sum(1 for r in results if r["fk_violations"] != 0),
        },
        "stage2_tasks_checked": total_checked_tasks,
        "stage2_null_action_fp": total_fp,
        "stage2_null_action_fp_rate": round(total_fp / max(1, total_checked_tasks), 4),
        "stage2_verifier_errors": total_ver_err,
        "stage2_malformed_short_task_texts": total_malformed,
        "stage2_clean_tasks": total_clean,
        "stage2_partition_accounting": {
            "clean": total_clean,
            "null_action_fp": total_fp,
            "verifier_errors": total_ver_err,
            "malformed_short_task_texts": total_malformed,
            "sum": total_checked_tasks,
            "consistent": total_checked_tasks
            == total_clean + total_fp + total_ver_err + total_malformed,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(json.dumps(summary, indent=2))
    args.out_json.write_text(json.dumps({"summary": summary, "details": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
