import os, sys, csv, json, time, hashlib, random, shutil, subprocess, collections
import torch

EXP = "/content/work/colab_exp"
VERL_PY = "/content/venvs/verl/bin/python"
TRAIN_CSV = "/content/work/artifacts/awm_train_candidates.csv"
UNSEEN_CSV = "/content/work/artifacts/awm_unseen_250.csv"
BASE_MODEL = "/content/work/Qwen3-4B-Instruct-2507"
WORK_DIR = "/content/work/runs/screen_k4"
DRIVE_DIR = "/content/drive/MyDrive/AsyncMCP-RL/colab_validation/ds_arm1_dapo_tuned_l4"

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(65536), b""):
            h.update(b)
    return h.hexdigest()

def main():
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(DRIVE_DIR, exist_ok=True)

    # 1. Zero-leakage assertions
    train_sha = sha256_file(TRAIN_CSV)
    unseen_sha = sha256_file(UNSEEN_CSV)
    assert train_sha == "f590c2650e5dfb534837b29d9e0a07a4a8397e08df3bb74745700d51af158e89", f"train csv sha mismatch: {train_sha}"
    assert unseen_sha == "546c4634111a89181b02169341431c0e6d55e67eafd4510d40f3380f1b4f9cf8", f"unseen csv sha mismatch: {unseen_sha}"

    unseen_scenarios = {r["scenario"] for r in csv.DictReader(open(UNSEEN_CSV))}
    rows = [r for r in csv.DictReader(open(TRAIN_CSV)) if int(r["num_tools"]) <= 42]
    assert all(r["scenario"] not in unseen_scenarios for r in rows), "LEAKAGE DETECTED!"

    rng = random.Random(202602)
    rng.shuffle(rows)

    # Select 176 candidate prompts: 140 normal + 36 boundary (12 tool_missing, 12 param_missing, 12 state_deficient)
    candidates = []
    for i, r in enumerate(rows[:176]):
        if i < 140:
            mode = "normal"
        elif i < 152:
            mode = "tool_missing"
        elif i < 164:
            mode = "param_missing"
        else:
            mode = "state_deficient"
        candidates.append({
            "prompt_id": f"k4_{i:04d}_{r['scenario']}_{r['task_idx']}_{mode}",
            "scenario": r["scenario"],
            "task_idx": int(r["task_idx"]),
            "boundary_mode": mode,
        })
    rng.shuffle(candidates)

    # Run 4 chunks of 44 prompts x K=4 = 176 trajs/chunk (704 trajs total)
    chunk_pts = []
    chunk_size = 44
    for ci in range(4):
        sub = candidates[ci * chunk_size : (ci + 1) * chunk_size]
        t_json = f"{WORK_DIR}/chunk_{ci}_tasks.json"
        out_pt = f"{WORK_DIR}/chunk_{ci}.pt"
        json.dump(sub, open(t_json, "w"))
        print(f"\n=== [Screen K=4] Chunk {ci+1}/4: {len(sub)} prompts x K=4 = {len(sub)*4} trajs ===", flush=True)
        cmd = [
            VERL_PY, "-u", f"{EXP}/rollout_wave_worker.py",
            "--model_path", BASE_MODEL,
            "--tasks_json", t_json,
            "--out_pt", out_pt,
            "--policy_version", "0",
            "--group_size", "4",
            "--max_turns", "6",
            "--max_model_len", "8192",
            "--max_turn_tokens", "448",
            "--gpu_util", "0.72",
            "--seed_base", str(900000 + ci * 10000),
        ]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            raise RuntimeError(f"Chunk {ci} failed rc={r.returncode}")
        chunk_pts.append(out_pt)

    # Analyze K=4 pass counts per prompt
    by_pid = collections.defaultdict(list)
    spec_by_pid = {c["prompt_id"]: c for c in candidates}
    for pt in chunk_pts:
        d = torch.load(pt, weights_only=False)
        for t in d["trajectories"]:
            if not t.get("is_infra_5xx", False):
                by_pid[t["prompt_id"]].append(float(t.get("r_task", 0.0)))

    mixed_normal = []
    mixed_bound_by_type = collections.defaultdict(list)
    stats_by_mode = collections.defaultdict(lambda: collections.Counter())

    for pid, rlist in by_pid.items():
        sp = spec_by_pid[pid]
        mode = sp["boundary_mode"]
        n_val = len(rlist)
        n_pass = sum(1 for x in rlist if x > 0)
        stats_by_mode[mode][f"{n_pass}/{n_val}"] += 1
        if n_val >= 3 and 0 < n_pass < n_val:
            entry = dict(sp)
            entry["k4_pass"] = n_pass
            entry["k4_valid"] = n_val
            if mode == "normal":
                mixed_normal.append(entry)
            else:
                mixed_bound_by_type[mode].append(entry)

    # Balance boundary prompts to ~16% of final pool (preserving all 3 subtypes)
    target_bnd = max(6, round(len(mixed_normal) * 0.16 / 0.84))
    mixed_bound = []
    # Round-robin across 3 boundary subtypes so all 3 are represented
    subtypes = ["tool_missing", "param_missing", "state_deficient"]
    idx = {st: 0 for st in subtypes}
    while len(mixed_bound) < target_bnd:
        added = False
        for st in subtypes:
            lst = mixed_bound_by_type[st]
            if idx[st] < len(lst) and len(mixed_bound) < target_bnd:
                mixed_bound.append(lst[idx[st]])
                idx[st] += 1
                added = True
        if not added:
            break

    final_prompts = mixed_normal + mixed_bound
    # Verify zero overlap with unseen
    assert all(p["scenario"] not in unseen_scenarios for p in final_prompts)

    pool_obj = {
        "source_csv": "awm_train_candidates.csv",
        "source_csv_sha256": train_sha,
        "zero_unseen_overlap_verified": True,
        "k_rollouts": 4,
        "n_candidates_screened": len(candidates),
        "n_mixed_normal": len(mixed_normal),
        "n_mixed_boundary": len(mixed_bound),
        "boundary_share": len(mixed_bound) / max(len(final_prompts), 1),
        "n_total_pool": len(final_prompts),
        "screening_hist_by_mode": {k: dict(v) for k, v in stats_by_mode.items()},
        "prompts": final_prompts,
    }
    local_pool = f"{WORK_DIR}/screened_k4_pool_arm1.json"
    drive_pool = f"{DRIVE_DIR}/screened_k4_pool_arm1.json"
    json.dump(pool_obj, open(local_pool, "w"), indent=2)
    shutil.copy2(local_pool, drive_pool)
    pool_sha = sha256_file(drive_pool)
    print(f"\n=== [Screen K=4] SAVED POOL: {len(final_prompts)} prompts ({len(mixed_normal)} normal + {len(mixed_bound)} boundary = {pool_obj['boundary_share']*100:.1f}%) ===")
    print(f"Pool SHA256: {pool_sha}")
    print("Hist by mode:", json.dumps(pool_obj["screening_hist_by_mode"], indent=2))

    # Run T0 telemetry audit on all 704 clean fixed-parser trajectories!
    t0_out = f"{DRIVE_DIR}/t0_audit_k4_704.json"
    print(f"\n=== [Screen K=4] Running T0 Telemetry Audit (704 trajs) -> {t0_out} ===", flush=True)
    subprocess.run([
        VERL_PY, f"{EXP}/t0_telemetry_audit.py",
        "--wave_pts", f"{WORK_DIR}/chunk_*.pt",
        "--out_json", t0_out,
    ], check=True)
    print("\n=== [Screen K=4] ALL DONE! ===", flush=True)

if __name__ == "__main__":
    main()
