#!/usr/bin/env python3
"""Build DEC-001 Arm 0 native Hermes SFT dataset (0 GPU-h local).

Consumes verified training trajectories (JSONL with ``messages`` + optional
``tools``) belonging to the 735 clean training environments and appends
compliant 3-subclass Track B boundary refusal exemplars.  Fail-closed rejects
unseen scenario/schema_sig/task/13-gram overlap, quarantined tasks, and
non-native/malformed trajectories.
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
    Arm0SftError,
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
        )
    except (Arm0SftError, Exception) as exc:  # noqa: BLE001
        print(
            json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False, indent=2),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
