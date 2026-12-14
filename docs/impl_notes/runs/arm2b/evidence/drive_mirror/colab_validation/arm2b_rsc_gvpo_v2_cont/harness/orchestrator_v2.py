import os, sys, csv, json, time, random, shutil, argparse, subprocess
from collections import deque

EXP = "/content/work/colab_exp_v2"
VERL_PY = "/content/venvs/verl/bin/python"

def build_task_stream(csv_path: str, pool_json: str = None, seed: int = 2026, max_tools_cap: int = 42):
    if pool_json and os.path.exists(pool_json):
        data = json.load(open(pool_json))
        items = list(data["mixed_prompts"])
        rng = random.Random(seed)
        normals = [x for x in items if x["boundary_mode"] == "normal"]
        bounds = [x for x in items if x["boundary_mode"] != "normal"]
        rng.shuffle(normals)
        rng.shuffle(bounds)
        if bounds and normals:
            # Build a balanced epoch stream with ~16.7% boundary prompts (5 normal : 1 boundary)
            stream = []
            ni = bi = 0
            total_slots = max(len(normals) * 3, 120)
            for idx in range(total_slots):
                if idx % 6 == 5:
                    src = dict(bounds[bi % len(bounds)])
                    bi += 1
                else:
                    src = dict(normals[ni % len(normals)])
                    ni += 1
                src["prompt_id"] = f"k4s_{idx:04d}_{src['scenario']}_{src['task_idx']}_{src['boundary_mode']}"
                stream.append(src)
            return stream
        if not bounds:
            # Synthesize boundary items from the normal pool (735 train envs only)
            stream = []
            for i, x in enumerate(normals):
                u = rng.random()
                mode = "tool_missing" if u < 0.06 else ("param_missing" if u < 0.11 else ("state_deficient" if u < 0.16 else "normal"))
                stream.append({
                    "prompt_id": f"k4_{i:05d}_{x['scenario']}_{x['task_idx']}_{mode}",
                    "scenario": x["scenario"],
                    "task_idx": int(x["task_idx"]),
                    "boundary_mode": mode,
                })
            return stream
        return items

    rows = list(csv.DictReader(open(csv_path)))
    rows = [r for r in rows if int(r["num_tools"]) <= max_tools_cap]
    rng = random.Random(seed)
    rng.shuffle(rows)
    stream = []
    for i, r in enumerate(rows):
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
    ap.add_argument("--pool_json", default="")
    ap.add_argument("--mode", default="rsc_tis", choices=["rsc_tis", "sfc_kl", "dapo_tis"])
    ap.add_argument("--flat_drgrpo", action="store_true")
    ap.add_argument("--target_steps", type=int, default=26)
    ap.add_argument("--prompts_per_step", type=int, default=8)
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--steps_per_wave", type=int, default=3)
    ap.add_argument("--lag_waves", type=int, default=2)
    ap.add_argument("--max_turns", type=int, default=6)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--beta0_sfc", type=float, default=0.08)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--min_lr", type=float, default=5.0e-6)
    ap.add_argument("--l_norm", type=float, default=512.0)
    ap.add_argument("--const_lr", action="store_true")
    ap.add_argument("--save_drive_every", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--include_first_404", action="store_true")
    args = ap.parse_args()

    assert args.group_size == 8, f"G=8 is strictly locked! Got {args.group_size}"

    run_root = f"/content/work/runs/{args.run_name}"
    wave_dir = f"{run_root}/waves"
    state_dir = f"{run_root}/state"
    merged_dir = f"{run_root}/latest_policy_hf"
    drive_dir = f"/content/drive/MyDrive/AsyncMCP-RL/colab_validation/{args.run_name}"
    metrics_jsonl = f"{run_root}/metrics.jsonl"
    orch_state_p = f"{run_root}/orch_state.json"
    base_model = "/content/work/Qwen3-4B-Instruct-2507"
    os.makedirs(wave_dir, exist_ok=True)
    os.makedirs(state_dir, exist_ok=True)
    os.makedirs(drive_dir, exist_ok=True)

    stream = build_task_stream("/content/work/artifacts/awm_train_candidates.csv", pool_json=args.pool_json or None, seed=args.seed)
    print(f"[Orch {args.run_name}] Stream={len(stream)} | mode={args.mode} | target={args.target_steps} | "
          f"{args.prompts_per_step}xG={args.group_size} | wave={args.steps_per_wave} | lag_waves={args.lag_waves} | "
          f"lr={args.lr} l_norm={args.l_norm} beta={args.beta}")

    step_deque = deque()
    cursor = 0
    wave_id = 0
    policy_version = 0

    meta_p = os.path.join(state_dir, "meta.json")
    if os.path.exists(orch_state_p):
        ost = json.load(open(orch_state_p))
        cursor = int(ost.get("cursor", 0))
        wave_id = int(ost.get("wave_id", 0))
        policy_version = int(ost.get("policy_version", 0))
    if os.path.exists(meta_p):
        m0 = json.load(open(meta_p))
        policy_version = int(m0.get("global_step", policy_version))
        if not os.path.exists(orch_state_p):
            cursor = policy_version * args.prompts_per_step
        print(f"[Orch] Resuming from global_step={policy_version}, cursor={cursor}, wave_id={wave_id}")

    # If resuming from a LoRA checkpoint without merged HF weights yet, export merged HF first!
    if os.path.exists(os.path.join(state_dir, "lora_adapter/adapter_config.json")) and not os.path.exists(os.path.join(merged_dir, "config.json")):
        print("[Orch] Exporting merged HF weights from resumed LoRA adapter...")
        r = subprocess.run([
            VERL_PY, "-u", f"{EXP}/train_wave_worker.py",
            "--base_model", base_model,
            "--state_dir", state_dir,
            "--merged_out", merged_dir,
            "--batch_pts", "DUMMY",
            "--metrics_jsonl", metrics_jsonl,
            "--drive_run_dir", drive_dir,
            "--export_only",
        ])
        if r.returncode != 0:
            raise RuntimeError("export_only failed")

    def save_orch_state():
        with open(orch_state_p, "w") as f:
            json.dump({"cursor": cursor, "wave_id": wave_id, "policy_version": policy_version}, f)
        shutil.copy2(orch_state_p, os.path.join(drive_dir, "orch_state.json"))

    def run_rollout_wave(cur_model_path: str, p_ver: int):
        nonlocal cursor, wave_id
        wave_tasks = []
        for _ in range(args.steps_per_wave):
            for _ in range(args.prompts_per_step):
                wave_tasks.append(stream[cursor % len(stream)])
                cursor += 1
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
        save_orch_state()

    cur_model = merged_dir if os.path.exists(os.path.join(merged_dir, "config.json")) else base_model
    for w in range(args.lag_waves):
        print(f"\n=== [Orch] Warmup Deque wave {w+1}/{args.lag_waves} (policy_version={policy_version}) ===")
        run_rollout_wave(cur_model, policy_version)

    while policy_version < args.target_steps:
        n_take = min(args.steps_per_wave, args.target_steps - policy_version, len(step_deque))
        batch_pts = [step_deque.popleft() for _ in range(n_take)]
        print(f"\n=== [Orch] Train wave: consuming {len(batch_pts)} stale batches (step={policy_version} -> {policy_version+len(batch_pts)}) ===")
        cmd = [
            VERL_PY, "-u", f"{EXP}/train_wave_worker.py",
            "--base_model", base_model,
            "--state_dir", state_dir,
            "--merged_out", merged_dir,
            "--batch_pts", *batch_pts,
            "--metrics_jsonl", metrics_jsonl,
            "--drive_run_dir", drive_dir,
            "--orch_state_path", orch_state_p,
            "--mode", args.mode,
            "--beta", str(args.beta),
            "--beta0_sfc", str(args.beta0_sfc),
            "--lr", str(args.lr),
            "--min_lr", str(args.min_lr),
            "--l_norm", str(args.l_norm),
            "--total_steps", str(max(args.target_steps, 60)),
            "--save_drive_every", str(args.save_drive_every),
        ]
        if args.const_lr:
            cmd.append("--const_lr")
        if args.flat_drgrpo:
            cmd.append("--flat_drgrpo")
        if args.include_first_404:
            cmd.append("--include_first_404")
        r = subprocess.run(cmd)
        for bp in batch_pts:
            if os.path.exists(bp):
                os.remove(bp)
        if r.returncode == 42:
            print("[Orch] Stop-loss triggered cleanly! Exiting.")
            break
        if r.returncode != 0:
            raise RuntimeError(f"train_wave_worker failed rc={r.returncode}")

        meta_now = json.load(open(meta_p))
        policy_version = int(meta_now["global_step"])
        save_orch_state()
        cur_model = merged_dir

        if policy_version < args.target_steps:
            print(f"\n=== [Orch] Rollout wave (policy_version={policy_version}, deque_size={len(step_deque)}) ===")
            run_rollout_wave(cur_model, policy_version)

    print(f"\n=== [Orch {args.run_name}] FINISHED at global_step={policy_version} | Drive dir: {drive_dir} ===")

if __name__ == "__main__":
    main()
