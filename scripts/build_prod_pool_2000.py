#!/usr/bin/env python3
"""POOL-PROD-2000 builder CLI (0 GPU-h local, testable with synthetic outcomes).

Submodes:
  --emit-screening-candidates --out-dir DIR
      Emit stratified K=4 candidate screening manifest from 6,104 quarantined-clean
      training rows + balanced 3-subclass Track B boundary candidates + length-aware
      tool bucket policy; fail-closed verified zero overlap with unseen 250.

  --build-from-outcomes OUTCOMES.jsonl --out-dir DIR
      Consume all K=4 screening outcomes (retain 100% in all_candidate_outcomes.jsonl),
      enforce strict K=4 / mixed 0<pass<4 / 15%-18% boundary / balanced 3 subclasses /
      zero unseen overlap, and emit frozen POOL-PROD-2000 + pool_meta.json + MANIFEST.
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

from gate5b.boundary_gen import (  # noqa: E402
    BOUNDARY_SEED,
    DEFAULT_BOUNDARY_SHARE,
    TRAIN_CSV_PATH,
    UNSEEN_CSV_PATH,
)
from gate5b.pool_builder import (  # noqa: E402
    DEFAULT_K_ROLLOUTS,
    DEFAULT_SCREENING_MULTIPLIER,
    DEFAULT_TARGET_POOL_SIZE,
    STD_MAX_NUM_TOOLS,
    build_from_outcomes,
    emit_screening_candidates,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--emit-screening-candidates", action="store_true")
    mode.add_argument("--build-from-outcomes", type=Path, default=None)
    mode.add_argument(
        "--export-verl",
        type=Path,
        default=None,
        metavar="SOURCE_JSONL",
        help="Export pool_prod_2000.jsonl / candidates.jsonl to verl prompt JSONL",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-num-tools", type=int, default=None)
    ap.add_argument("--no-boundary", action="store_true")
    ap.add_argument("--inject-5xx", action="store_true")
    ap.add_argument("--train-csv", type=Path, default=TRAIN_CSV_PATH)
    ap.add_argument("--unseen-csv", type=Path, default=UNSEEN_CSV_PATH)
    ap.add_argument("--seed", type=int, default=BOUNDARY_SEED)
    ap.add_argument("--target-pool-size", type=int, default=DEFAULT_TARGET_POOL_SIZE)
    ap.add_argument("--boundary-share", type=float, default=DEFAULT_BOUNDARY_SHARE)
    ap.add_argument("--screening-multiplier", type=float, default=DEFAULT_SCREENING_MULTIPLIER)
    ap.add_argument("--max-num-tools-std", type=int, default=STD_MAX_NUM_TOOLS)
    ap.add_argument(
        "--selection-policy",
        choices=("mixed_only", "mixed_plus_frontier"),
        default="mixed_only",
        help="Pool selection rule: strict mixed_only (default) or pre-registered mixed_plus_frontier (0% all_pass, 0% dropped_5xx)",
    )
    ap.add_argument("--pool-name", default=None, help="Explicit output pool basename (defaults to honest size/policy name)")
    ap.add_argument(
        "--k-rollouts",
        type=int,
        default=DEFAULT_K_ROLLOUTS,
        help="Expected K rollouts per candidate (default 4 for historical pools; use 8 for K=8 calibration)",
    )
    ap.add_argument("--no-verify-frozen-sha", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    verify = not bool(args.no_verify_frozen_sha)
    try:
        if args.export_verl is not None:
            from gate5b.runner import export_pool_to_verl_jsonl

            summary = export_pool_to_verl_jsonl(
                args.export_verl,
                args.out_dir,
                limit=args.limit,
                inject_5xx=args.inject_5xx,
                include_boundary=not args.no_boundary,
                max_num_tools=args.max_num_tools,
                output_name="gate5b_prompts.jsonl",
            )
        elif args.emit_screening_candidates:
            summary = emit_screening_candidates(
                args.out_dir,
                train_csv=args.train_csv,
                unseen_csv=args.unseen_csv,
                seed=args.seed,
                target_pool_size=args.target_pool_size,
                boundary_share=args.boundary_share,
                screening_multiplier=args.screening_multiplier,
                max_num_tools_std=args.max_num_tools_std,
                verify_frozen_sha=verify,
                k_rollouts=int(args.k_rollouts),
            )
        else:
            summary = build_from_outcomes(
                args.build_from_outcomes,
                args.out_dir,
                train_csv=args.train_csv,
                unseen_csv=args.unseen_csv,
                seed=args.seed,
                target_pool_size=args.target_pool_size,
                boundary_share=args.boundary_share,
                max_num_tools_std=args.max_num_tools_std,
                verify_frozen_sha=verify,
                selection_policy=args.selection_policy,
                pool_name=args.pool_name,
                k_rollouts=int(args.k_rollouts),
            )
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
