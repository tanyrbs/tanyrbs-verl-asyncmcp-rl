
import os, sys, csv, json, time, random, shutil, argparse, subprocess
from collections import deque

EXP = "/content/work/colab_exp"
VERL_PY = "/content/venvs/verl/bin/python"


def build_task_stream(csv_path: str, seed: int = 42, max_tools_cap: int = 42):
    rows = list(csv.DictReader(open(csv_path)))
    # Filter to scenarios with <= max_tools_cap tools so compact prompts stay comfortably <= 4.2K toks inside 8K ctx
    rows = [r for r in rows if int(r["num_tools"]) <= max_tools_cap]
    rng = random.Random(seed)
    rng.shuffle(rows)
    stream = []
    for i, r in enumerate(rows):
        # 16% 3-subtype Boundary Abstention mix (6% tool_missing, 5% param_missing, 5% state_deficient)
        u = rng.random()
        if u < 0.06:
            mode = "tool_missing"
        elif u < 0.11:
            mode = "param_missing"
        elif u < 0.16:
            mode = "state_deficient"
        else:
            mode = "normal"
        stream.append({
            "prompt_id": f"t{i:05d}_{r['scenario']}_{r['task_idx']}_{mode}",
            "scenario": r["scenario"],
            "task_idx": int(r["task_idx"]),
            "boundary_mode": mode,
        })
    return stream


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--mode", default="rsc_tis", choices=["rsc_tis", "sfc_kl", "dapo_tis"])
    ap.add_argument("--flat_drgrpo", action="store_true")
    ap.add_argument("--target_steps", type=int, default=2)
    ap.add_argument("--prompts_per_step", type=int, default=2)
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--steps_per_wave", type=int, default=1)
    ap.add_argument("--lag_waves", type=int, default=1, help="K-step Deque warmup waves before training (lag = lag_waves * steps_per_wave)")
    ap.add_argument("--max_turns", type=int, default=6)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--beta0_sfc", type=float, default=0.08)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--save_drive_every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--archive_waves_for_t0", type=int, default=3)
    ap.add_argument("--include_first_404", action="store_true")
    args = ap.parse_args()

    run_root = f"/content/work/runs/{args.run_name}"
    wave_dir = f"{run_root}/waves"
    state_dir = f"{run_root}/state"
    merged_dir = f"{run_root}/latest_policy_hf"
    drive_dir = f"/content/drive/MyDrive/AsyncMCP-RL/colab_validation/{args.run_name}"
    metrics_jsonl = f"{run_root}/metrics.jsonl"
    base_model = "/content/work/Qwen3-4B-Instruct-2507"
    os.makedirs(wave_dir, exist_ok=True)
    os.makedirs(state_dir, exist_ok=True)
    os.makedirs(drive_dir, exist_ok=True)

    stream = build_task_stream("/content/work/artifacts/awm_train_candidates.csv", seed=args.seed)
    print(f"[Orch {args.run_name}] Task stream size={len(stream)} | mode={args.mode} | target_steps={args.target_steps} | "
          f"prompts/step={args.prompts_per_step} x G={args.group_size} | steps/wave={args.steps_per_wave} | lag_waves={args.lag_waves}")

    # Track explicit K-step Deque of step batch .pt paths
    step_deque = deque()
    cursor = 0
    wave_id = 0
    policy_version = 0

    # Resume support if meta.json already exists
    meta_p = os.path.join(state_dir, "meta.json")
    if os.path.exists(meta_p):
        m0 = json.load(open(meta_p))
        policy_version = int(m0.get("global_step", 0))
        cursor = policy_version * args.prompts_per_step
        print(f"[Orch] Resuming from global_step={policy_version}, cursor={cursor}")

    def run_rollout_wave(cur_model_path: str, p_ver: int):
        nonlocal cursor, wave_id
        # Generate args.steps_per_wave batches in ONE vLLM boot (amortizes startup!)
        wave_tasks = []
        for s_off in range(args.steps_per_wave):
            batch_t = []
            for _ in range(args.prompts_per_step):
                batch_t.append(stream[cursor % len(stream)])
                cursor += 1
            wave_tasks.extend(batch_t)
        tasks_json = f"{wave_dir}/wave_{wave_id:04d}_tasks.json"
        out_pt = f"{wave_dir}/wave_{wave_id:04d}.pt"
        json.dump(wave_tasks, open(tasks_json, "w"))

        cmd = [
            VERL_PY, "-u", f"{EXP}/rollout_wave_worker.py",
            "--model_path", cur_model_path,
            "--tasks_json", tasks_json,
            "--out_pt", out_pt,
            "--policy_version", str(p_ver),
            "--group_size", str(args.group_size),
            "--max_turns", str(args.max_turns),
            "--max_model_len", "8192",
            "--max_turn_tokens", "448",
            "--gpu_util", "0.72",
            "--seed_base", str(args.seed * 1000 + wave_id * 500),
        ]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            raise RuntimeError(f"rollout_wave_worker failed rc={r.returncode}")

        # Split wave .pt into per-step .pt files and push into K-step Deque
        import torch
        w_data = torch.load(out_pt, weights_only=False)
        trajs = w_data["trajectories"]
        per_step = args.prompts_per_step * args.group_size
        for s_off in range(args.steps_per_wave):
            sub = trajs[s_off * per_step : (s_off + 1) * per_step]
            sub_pt = f"{wave_dir}/wave_{wave_id:04d}_s{s_off}.pt"
            torch.save({"policy_version": p_ver, "trajectories": sub}, sub_pt)
            step_deque.append(sub_pt)
        os.remove(out_pt)
        wave_id += 1

    # 1. Warmup K-step Deque with lag_waves of initial rollouts (creates authentic async staleness a = lag_waves * steps_per_wave!)
    cur_model = merged_dir if os.path.exists(os.path.join(merged_dir, "config.json")) else base_model
    for w in range(args.lag_waves):
        print(f"\n=== [Orch] Warmup Deque wave {w+1}/{args.lag_waves} (policy_version={policy_version}) ===")
        run_rollout_wave(cur_model, policy_version)

    # 2. Main Async Loop: train steps_per_wave from front of Deque -> export merged -> generate fresh wave to back of Deque
    while policy_version < args.target_steps:
        n_take = min(args.steps_per_wave, args.target_steps - policy_version, len(step_deque))
        batch_pts = [step_deque.popleft() for _ in range(n_take)]
        print(f"\n=== [Orch] Train wave: consuming {len(batch_pts)} stale batches (global_step={policy_version} -> {policy_version+len(batch_pts)}) ===")
        cmd = [
            VERL_PY, "-u", f"{EXP}/train_wave_worker.py",
            "--base_model", base_model,
            "--state_dir", state_dir,
            "--merged_out", merged_dir,
            "--batch_pts", *batch_pts,
            "--metrics_jsonl", metrics_jsonl,
            "--drive_run_dir", drive_dir,
            "--mode", args.mode,
            "--beta", str(args.beta),
            "--beta0_sfc", str(args.beta0_sfc),
            "--lr", str(args.lr),
            "--total_steps", str(args.target_steps),
            "--save_drive_every", str(args.save_drive_every),
        ]
        if args.flat_drgrpo:
            cmd.append("--flat_drgrpo")
        if args.include_first_404:
            cmd.append("--include_first_404")
        r = subprocess.run(cmd)
        # Clean consumed batch .pt files to save SSD
        t0_dir = f"{run_root}/t0_archive"
        os.makedirs(t0_dir, exist_ok=True)
        for bp in batch_pts:
            if os.path.exists(bp):
                if policy_version < args.archive_waves_for_t0 * args.steps_per_wave:
                    shutil.move(bp, os.path.join(t0_dir, os.path.basename(bp)))
                else:
                    os.remove(bp)
        if r.returncode == 42:
            print("[Orch] Stop-loss triggered cleanly! Exiting.")
            break
        if r.returncode != 0:
            raise RuntimeError(f"train_wave_worker failed rc={r.returncode}")

        meta_now = json.load(open(meta_p))
        policy_version = int(meta_now["global_step"])
        cur_model = merged_dir

        if policy_version < args.target_steps:
            print(f"\n=== [Orch] Rollout wave (policy_version={policy_version}, deque_size={len(step_deque)}) ===")
            run_rollout_wave(cur_model, policy_version)

    # Final summary
    print(f"\n=== [Orch {args.run_name}] FINISHED at global_step={policy_version} | Drive dir: {drive_dir} ===")


if __name__ == "__main__":
    main()
