#!/usr/bin/env python3
"""Isolated launcher for Kaggle 2xT4 (sm_75, fp16, SDPA) Qwen3-1.7B validation.

Wraps ``scripts/train_verl.py`` with explicit CLI overrides so the main repo's
``configs/``, ``src/gate5b/``, ``data/frozen/``, and 6 locked ``verl/`` files
remain completely untouched.  All effective hyperparameters are recorded by
``train_verl.py`` in ``<out_dir>/manifest.json``.

Examples:
  # 1. Generate patched external verl/ copy
  python kaggle_t4/apply_t4_patch.py --dest /kaggle/working/verl_t4 --verify-repo-lock

  # 2. 2-step probe (stop immediately if RAM > 26 GiB or steady step > 300s)
  python kaggle_t4/run_kaggle_t4.py --mode probe \
    --verl-dir /kaggle/working/verl_t4 \
    --model-path /kaggle/input/qwen3-1p7b \
    --train-files /kaggle/input/pool-1p7b-mixed/pool_1p7b_mixed.jsonl \
    --val-files /kaggle/input/pool-1p7b-mixed/pool_1p7b_mixed.jsonl \
    --out-dir /kaggle/working/runs/t4_probe

  # 3. Unconfounded Baseline (S0) vs Ours (TACA v3)
  python kaggle_t4/run_kaggle_t4.py --mode s0 --steps 40 ...
  python kaggle_t4/run_kaggle_t4.py --mode taca_v3 --steps 40 ...

  # 4. Emit matching eval YAML for Qwen3-1.7B (enable_thinking=false)
  python kaggle_t4/run_kaggle_t4.py --write-eval-yaml /kaggle/working/eval_t4_1p7b.yaml \
    --model-path /kaggle/working/runs/t4_s0_merged --max-response-length 8192
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train_verl.py"
EXPECTED_UNSEEN_CSV_SHA = "546c4634111a89181b02169341431c0e6d55e67eafd4510d40f3380f1b4f9cf8"


def _is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def build_t4_overrides(args: argparse.Namespace) -> list[str]:
    """Return explicit dotted overrides for Kaggle 2xT4 (fp16, SDPA, 1-seq microbatch)."""
    max_prompt = int(args.max_prompt_length)
    max_resp = int(args.max_response_length)
    max_ctx = max_prompt + max_resp
    batch = int(args.batch_size)
    save_freq = int(args.save_freq) if args.save_freq is not None else (0 if args.mode == "probe" else 10)
    resume_mode = "disable" if args.mode == "probe" else str(args.resume_mode)

    overrides = [
        # Topology & memory (2x T4 16 GiB, ~30 GiB host RAM)
        "trainer.n_gpus_per_node=2",
        "actor_rollout_ref.actor.strategy=fsdp2",
        "actor_rollout_ref.actor.fsdp_config.strategy=fsdp2",
        "actor_rollout_ref.actor.fsdp_config.fsdp_size=2",
        "actor_rollout_ref.actor.fsdp_config.offload_policy=true",
        "actor_rollout_ref.actor.fsdp_config.param_offload=true",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=true",
        # Explicit fp16 (avoid transformer_impl.py:410 bf16 fallback)
        "actor_rollout_ref.actor.fsdp_config.model_dtype=fp16",
        "actor_rollout_ref.actor.fsdp_config.dtype=float16",
        (
            "actor_rollout_ref.actor.fsdp_config.mixed_precision="
            "{param_dtype: fp16, reduce_dtype: fp32, buffer_dtype: fp32}"
        ),
        "actor_rollout_ref.rollout.dtype=float16",
        "actor_rollout_ref.rollout.enforce_eager=true",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={args.gpu_memory_utilization}",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        # Non-FA2 SDPA + no fused kernels
        "actor_rollout_ref.model.override_config.attn_implementation=sdpa",
        "actor_rollout_ref.actor.use_fused_kernels=false",
        "actor_rollout_ref.model.use_fused_kernels=false",
        # 1 sequence per microbatch: zero cross-seq attention leakage, O(L) SDPA, 1 offload copy
        "actor_rollout_ref.actor.use_dynamic_bsz=false",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1",
        # Budgets & batching
        f"data.train_batch_size={batch}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={batch}",
        f"actor_rollout_ref.rollout.n={args.n}",
        f"data.max_prompt_length={max_prompt}",
        f"data.max_response_length={max_resp}",
        f"actor_rollout_ref.rollout.max_model_len={max_ctx}",
        f"actor_rollout_ref.rollout.max_num_batched_tokens={max_ctx}",
        f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={max_ctx}",
        # Checkpointing (protect ~20 GiB /kaggle/working) & seed
        f"trainer.save_freq={save_freq}",
        "trainer.max_actor_ckpt_to_keep=1",
        f"trainer.resume_mode={resume_mode}",
        f"trainer.v1.trainer_mode={args.trainer_mode}",
        f"seed={args.seed}",
        # Explicitly clear legacy TACA-v1/v2 switches across ALL arms (no confounding)
        "gate5b.c_hard=0.0",
        "gate5b.b_exec_enabled=false",
        "gate5b.b_max=0.0",
        "gate5b.match_protect_alpha=0.0",
        "gate5b.match_protect_redistrib_cap=0.0",
        "gate5b.boundary_adv_weight=1.0",
        "gate5b.zv_fault_budget_ratio=0.0",
    ]

    use_v3 = args.mode == "taca_v3" or (args.mode == "probe" and args.probe_taca_v3)
    if use_v3:
        overrides.extend(
            [
                "gate5b.advantage_mode=gvpo_taca",
                f"gate5b.taca_v3_strength={args.taca_v3_strength}",
                f"gate5b.taca_v3_text_weight={args.taca_v3_text_weight}",
            ]
        )
    else:
        overrides.extend(
            [
                "gate5b.advantage_mode=group_centered",
                "gate5b.taca_v3_strength=0.0",
                "gate5b.taca_v3_text_weight=1.0",
            ]
        )

    for extra in args.extra_override:
        overrides.append(extra)
    return overrides


def write_eval_yaml(args: argparse.Namespace) -> Path:
    """Emit a Kaggle 1.7B eval YAML compatible with scripts/eval_base_awm_unseen.py."""
    out = args.write_eval_yaml.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    max_ctx = int(args.max_prompt_length) + int(args.max_response_length)
    model_name = args.model_path or "Qwen/Qwen3-1.7B"
    content = (
        "# Generated by kaggle_t4/run_kaggle_t4.py — Kaggle 2xT4 fp16 1.7B validation ONLY.\n"
        "# Do NOT mix results with 4x4090 / bf16 / 4B main table.\n"
        f"model: {model_name}\n"
        "pool: POOL-AWM-UNSEEN-250\n"
        "csv: data/frozen/awm_unseen_250.csv\n"
        f"csv_sha256: {EXPECTED_UNSEEN_CSV_SHA}\n"
        "seeds: [2026, 2027, 2028, 2029]\n"
        "avg_at_n: 4\n"
        "temperature: 0.6\n"
        "top_p: 1.0\n"
        "top_k: 63\n"
        "max_turns: 20\n"
        "max_tokens: 512\n"
        "max_parallel_calls: 1\n"
        f"max_response_tokens: {int(args.max_response_length)}\n"
        f"max_context: {max_ctx}\n"
        f"concurrency: {int(args.eval_concurrency)}\n"
        "apply_chat_template_kwargs:\n"
        "  enable_thinking: false\n"
        "bootstrap:\n"
        "  n_boot: 10000\n"
        f"  seed: {int(args.seed)}\n"
        "  estimator: cluster_ratio_task_weighted\n"
    )
    out.write_text(content, encoding="utf-8")
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("probe", "s0", "taca_v3"), default="probe")
    ap.add_argument("--probe-taca-v3", action="store_true", help="Enable TACA v3 during --mode probe")
    ap.add_argument("--verl-dir", type=Path, default=None, help="External patched verl/ dir from apply_t4_patch.py")
    ap.add_argument("--model-path", default=None, help="Local path or HF id for Qwen3-1.7B")
    ap.add_argument("--train-files", type=Path, default=None, help="pool_1p7b_mixed.jsonl (do NOT use frontier_1200 for 1.7B)")
    ap.add_argument("--val-files", type=Path, default=None, help="Validation JSONL path")
    ap.add_argument("--out-dir", type=Path, default=None, help="Run output directory")
    ap.add_argument("--steps", type=int, default=None, help="Default: 2 for probe, 40 for s0/taca_v3")
    ap.add_argument("--save-freq", type=int, default=None, help="Default: 0 for probe, 10 for s0/taca_v3")
    ap.add_argument("--resume-mode", choices=("auto", "disable"), default="auto")
    ap.add_argument("--trainer-mode", choices=("colocate_async", "sync"), default="colocate_async")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    ap.add_argument("--max-prompt-length", type=int, default=8192)
    ap.add_argument("--max-response-length", type=int, default=8192, help="8192 safe T4 start; 16384 if probe passes")
    ap.add_argument("--taca-v3-strength", type=float, default=2.5)
    ap.add_argument("--taca-v3-text-weight", type=float, default=0.70)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--eval-concurrency", type=int, default=16)
    ap.add_argument("--extra-override", action="append", default=[], help="Additional dotted.key=value override")
    ap.add_argument("--write-eval-yaml", type=Path, default=None, help="Only write eval YAML and exit")
    ap.add_argument("--print-only", action="store_true", help="Print command without executing")
    ap.add_argument("--dry-run", action="store_true", help="Forward --dry-run to scripts/train_verl.py")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.write_eval_yaml is not None:
        out = write_eval_yaml(args)
        print(f"Wrote eval config: {out}")
        return 0

    if args.verl_dir is None or args.model_path is None or args.train_files is None or args.val_files is None:
        print(
            "ERROR: --verl-dir, --model-path, --train-files, and --val-files are required",
            file=sys.stderr,
        )
        return 2

    verl_dir = args.verl_dir.resolve()
    if _is_inside(verl_dir, REPO_ROOT):
        print(
            f"ERROR: refusing --verl-dir inside repository root ({verl_dir}); "
            "pass the external patched copy created by kaggle_t4/apply_t4_patch.py",
            file=sys.stderr,
        )
        return 2
    if not verl_dir.is_dir():
        print(f"ERROR: --verl-dir does not exist: {verl_dir}", file=sys.stderr)
        return 2

    steps = int(args.steps) if args.steps is not None else (2 if args.mode == "probe" else 40)
    out_dir = (args.out_dir or Path(f"/kaggle/working/runs/t4_{args.mode}")).resolve()
    overrides = build_t4_overrides(args)

    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--hardware",
        "colab_1x_l4",
        "--arm",
        "arm2b_rsc",
        "--verl-dir",
        str(verl_dir),
        "--model-path",
        str(args.model_path),
        "--train-files",
        str(args.train_files.resolve()),
        "--val-files",
        str(args.val_files.resolve()),
        "--out-dir",
        str(out_dir),
        "--steps",
        str(steps),
        "--max-gpus",
        "2",
    ]
    for ov in overrides:
        cmd.extend(["--override", ov])
    if args.dry_run:
        cmd.append("--dry-run")

    if args.print_only:
        print("PYTHONPATH=" + os.pathsep.join([str(verl_dir), str(REPO_ROOT), str(REPO_ROOT / "src")]))
        print(" ".join(shlex.quote(c) for c in cmd))
        return 0

    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [str(verl_dir), str(REPO_ROOT), str(REPO_ROOT / "src")]
    if existing_pp:
        pp_parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(pp_parts))

    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
