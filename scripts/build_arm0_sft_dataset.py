#!/usr/bin/env python3
"""Build Arm 0 native Hermes SFT dataset (simple RFT/STaR-style pipeline).

Consumes base-rollout training trajectories (JSONL), keeps only official
verifier successes (r_task>0 + complete verified metadata, no infra failure,
no hallucinated tools, all called tools declared in real AWM schemas), drops
duplicates, and rejects unseen overlap / quarantined tasks / malformed rows.
Outputs Hermes/Qwen3 SFT JSONL ``{"messages": [...], "tools": [...]}``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b.arm0_sft import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    build_arm0_sft_dataset,
)
from gate5b.boundary_gen import TRAIN_CSV_PATH, UNSEEN_CSV_PATH  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trajectories", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--train-csv", type=Path, default=TRAIN_CSV_PATH)
    ap.add_argument("--unseen-csv", type=Path, default=UNSEEN_CSV_PATH)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--outcomes-jsonl", type=Path, default=None, help="Optional screening outcomes.jsonl for mixed vs all_pass per-task capping")
    ap.add_argument("--max-per-task-all-pass", type=int, default=None, help="Max trajectories per all_pass (4/4) task (e.g. 1)")
    ap.add_argument("--max-per-task-mixed", type=int, default=None, help="Max trajectories per mixed (1..3/4) task (e.g. 2)")
    ap.add_argument("--max-per-task-all-fail", type=int, default=None, help="Max trajectories per Base all_fail (0/4) frontier task (e.g. 1 for S2-Hybrid teacher)")
    ap.add_argument("--max-dup-tool-calls", type=int, default=None, help="Filter trajectories with >N identical repeated tool calls (e.g. 2)")
    ap.add_argument("--exclude-dropped-5xx", action="store_true", help="Exclude trajectories whose screening candidate had a sibling infra 5xx (dropped_5xx)")
    ap.add_argument("--tokenizer-path", type=Path, default=None, help="Optional local tokenizer path to pre-filter rendered tokens <= max_seq_len")
    ap.add_argument("--max-seq-len", type=int, default=None, help="Override max_seq_len token filter (default from arm0_sft.yaml)")
    ap.add_argument("--no-verify-frozen-sha", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = build_arm0_sft_dataset(
            args.trajectories,
            args.out_dir,
            config_path=args.config,
            train_csv=args.train_csv,
            unseen_csv=args.unseen_csv,
            seed=args.seed,
            verify_frozen_sha=not bool(args.no_verify_frozen_sha),
            outcomes_path=args.outcomes_jsonl,
            max_per_task_all_pass=args.max_per_task_all_pass,
            max_per_task_mixed=args.max_per_task_mixed,
            max_per_task_all_fail=args.max_per_task_all_fail,
            max_dup_tool_calls=args.max_dup_tool_calls,
            exclude_dropped_5xx=bool(args.exclude_dropped_5xx),
            tokenizer_path=args.tokenizer_path,
            max_seq_len=args.max_seq_len,
        )
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False, indent=2),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
