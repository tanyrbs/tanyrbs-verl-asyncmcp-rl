import os, sys, gc, json, time, math, shutil, argparse
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel

sys.path.insert(0, "/content/work/colab_exp_v2")
from gvpo_taca_adv import (
    ToolCallRecord, TurnSpan, TrajectoryRecord, compute_gvpo_taca_advantages
)
from rsc_tis_loss import compute_rsc_or_sfc_loss_for_sequence


def to_traj_record(raw: dict) -> TrajectoryRecord:
    turns = []
    for sp in raw.get("turns", []):
        recs = [ToolCallRecord(**r) for r in sp.get("tool_records", [])]
        turns.append(TurnSpan(
            turn_idx=sp["turn_idx"],
            start_tok=sp["start_tok"],
            end_tok=sp["end_tok"],
            is_tool_turn=sp["is_tool_turn"],
            tool_records=recs,
        ))
    return TrajectoryRecord(
        prompt_id=raw["prompt_id"],
        traj_id=raw["traj_id"],
        boundary_mode=raw.get("boundary_mode", "normal"),
        r_task=float(raw.get("r_task", 0.0)),
        is_infra_5xx=bool(raw.get("is_infra_5xx", False)),
        response_len=len(raw.get("resp_ids", [])),
        response_mask=raw.get("response_mask", []),
        tool_token_mask=raw.get("tool_token_mask", []),
        turns=turns,
        ever_mutated_db=bool(raw.get("ever_mutated_db", False)),
        final_answer=raw.get("final_answer", ""),
    )


def compute_behavior_telemetry(raw_trajs: list) -> dict:
    valid = [t for t in raw_trajs if not t.get("is_infra_5xx", False)]
    normals = [t for t in valid if t.get("boundary_mode") == "normal"]
    bounds = [t for t in valid if t.get("boundary_mode") != "normal"]

    total_calls = hard_4xx = first_404 = repeat_404 = dup_noop = halluc_tool = 0
    self_heal_opp = self_heal_ok = 0
    turns_cnt = []

    for t in valid:
        turns = t.get("turns", [])
        turns_cnt.append(len(turns))
        seen_404 = set()
        prev_had_4xx = False
        for sp in turns:
            recs = sp.get("tool_records", [])
            turn_4xx = False
            turn_2xx = False
            for r in recs:
                total_calls += 1
                rt = r.get("reward_type", "ok")
                if rt == "tool_not_found":
                    halluc_tool += 1
                    turn_4xx = True
                elif rt in ("invalid_args", "http_4xx"):
                    hard_4xx += 1
                    turn_4xx = True
                elif rt == "http_404":
                    k = (r.get("tool_name"), r.get("args_hash"))
                    if k in seen_404:
                        repeat_404 += 1
                    else:
                        first_404 += 1
                        seen_404.add(k)
                    turn_4xx = True
                elif rt == "ok":
                    turn_2xx = True
                if r.get("is_dup_noop"):
                    dup_noop += 1
            if prev_had_4xx and recs:
                self_heal_opp += 1
                if turn_2xx and not turn_4xx:
                    self_heal_ok += 1
            prev_had_4xx = turn_4xx

    return {
        "n_valid_trajs": len(valid),
        "n_5xx_trajs": len(raw_trajs) - len(valid),
        "r_task_mean": float(np.mean([t["r_task"] for t in valid])) if valid else 0.0,
        "normal_pass_rate": float(np.mean([1.0 if t["r_task"] > 0 else 0.0 for t in normals])) if normals else 0.0,
        "boundary_pass_rate": float(np.mean([1.0 if t["r_task"] > 0 else 0.0 for t in bounds])) if bounds else 0.0,
        "boundary_mut_rate": float(np.mean([1.0 if t.get("ever_mutated_db") else 0.0 for t in bounds])) if bounds else 0.0,
        "avg_turns": float(np.mean(turns_cnt)) if turns_cnt else 0.0,
        "total_tool_calls": total_calls,
        "hard_4xx_rate": hard_4xx / max(total_calls, 1),
        "first_404_rate": first_404 / max(total_calls, 1),
        "repeat_404_rate": repeat_404 / max(total_calls, 1),
        "dup_noop_rate": dup_noop / max(total_calls, 1),
        "halluc_tool_rate": halluc_tool / max(total_calls, 1),
        "self_heal_rate": self_heal_ok / max(self_heal_opp, 1),
        "self_heal_opp": self_heal_opp,
    }


def get_lr(step: int, base_lr: float, min_lr: float, warmup: int, total_steps: int, const_lr: bool = False) -> float:
    if const_lr:
        return base_lr
    if step < warmup:
        return base_lr * float(step + 1) / max(warmup, 1)
    prog = min(1.0, max(0.0, (step - warmup) / max(total_steps - warmup, 1)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def sync_latest_to_drive(adapter_dir: str, opt_path: str, meta_path: str, drive_run_dir: str, orch_state_path: str = None):
    ac_p = os.path.join(adapter_dir, "adapter_config.json")
    ac = json.load(open(ac_p))
    assert ac.get("lora_alpha") == 32, f"verl#6380 lora_alpha corrupted: {ac.get('lora_alpha')}"
    latest_tmp = os.path.join(drive_run_dir, "latest_lora_tmp")
    latest_dst = os.path.join(drive_run_dir, "latest_lora")
    if os.path.exists(latest_tmp):
        shutil.rmtree(latest_tmp)
    shutil.copytree(adapter_dir, latest_tmp)
    shutil.copy2(opt_path, os.path.join(latest_tmp, "optimizer.pt"))
    shutil.copy2(meta_path, os.path.join(latest_tmp, "meta.json"))
    if orch_state_path and os.path.exists(orch_state_path):
        shutil.copy2(orch_state_path, os.path.join(latest_tmp, "orch_state.json"))
    if os.path.exists(latest_dst):
        shutil.rmtree(latest_dst)
    os.rename(latest_tmp, latest_dst)
    shutil.copy2(meta_path, os.path.join(drive_run_dir, "meta.json"))
    with open(os.path.join(drive_run_dir, "LATEST"), "w") as f:
        f.write("latest_lora\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--state_dir", required=True)
    ap.add_argument("--merged_out", required=True)
    ap.add_argument("--batch_pts", nargs="+", required=True)
    ap.add_argument("--metrics_jsonl", required=True)
    ap.add_argument("--drive_run_dir", required=True)
    ap.add_argument("--orch_state_path", default=None)
    ap.add_argument("--mode", default="rsc_tis", choices=["rsc_tis", "sfc_kl", "dapo_tis"])
    ap.add_argument("--flat_drgrpo", action="store_true")
    ap.add_argument("--include_first_404", action="store_true")
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--beta0_sfc", type=float, default=0.08)
    ap.add_argument("--tis_cap", type=float, default=2.0)
    ap.add_argument("--lambda_leak", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--min_lr", type=float, default=5.0e-6)
    ap.add_argument("--warmup_steps", type=int, default=5)
    ap.add_argument("--total_steps", type=int, default=60)
    ap.add_argument("--const_lr", action="store_true")
    ap.add_argument("--l_norm", type=float, default=512.0)
    ap.add_argument("--chunk_size", type=int, default=512)
    ap.add_argument("--save_drive_every", type=int, default=6)
    ap.add_argument("--export_only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.state_dir, exist_ok=True)
    os.makedirs(args.drive_run_dir, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "L4"
    is_t4 = "T4" in gpu_name.upper()
    model_dtype = torch.float16 if is_t4 else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda") if is_t4 else None

    meta_path = os.path.join(args.state_dir, "meta.json")
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
    else:
        meta = {
            "global_step": 0, "kl_0": None, "baseline_entropy": None,
            "hard_kill_streak": 0, "coupled_kill_streak": 0,
            "reward_peak": -999.0, "recent_rewards": []
        }
    meta.setdefault("baseline_entropy", None)
    meta.setdefault("hard_kill_streak", 0)
    meta.setdefault("coupled_kill_streak", 0)

    t_load = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=model_dtype, attn_implementation="sdpa", device_map="cuda"
    )
    base.gradient_checkpointing_enable()
    base.config.use_cache = False
    w_ref = base.model.layers[0].self_attn.q_proj.weight.detach().float().cpu().clone()

    adapter_dir = os.path.join(args.state_dir, "lora_adapter")
    if os.path.exists(os.path.join(adapter_dir, "adapter_config.json")):
        ac = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
        assert ac.get("lora_alpha") == 32, f"verl#6380 lora_alpha invalid on resume: {ac.get('lora_alpha')}"
        model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=True)
        print(f"[Train {gpu_name} {model_dtype}] Resumed LoRA adapter from {adapter_dir} in {time.perf_counter()-t_load:.1f}s")
    else:
        lora_cfg = LoraConfig(
            r=32, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base, lora_cfg)
        print(f"[Train {gpu_name} {model_dtype}] Initialized fresh All-Linear LoRA r=32,a=32 in {time.perf_counter()-t_load:.1f}s")

    if args.export_only:
        t_m = time.perf_counter()
        merged = model.merge_and_unload()
        w_now = merged.model.layers[0].self_attn.q_proj.weight.detach().float().cpu()
        max_delta = float((w_now - w_ref).abs().max().item())
        tmp_out = args.merged_out + "_tmp"
        if os.path.exists(tmp_out):
            shutil.rmtree(tmp_out)
        os.makedirs(tmp_out, exist_ok=True)
        merged.save_pretrained(tmp_out, safe_serialization=True)
        AutoTokenizer.from_pretrained(args.base_model).save_pretrained(tmp_out)
        if os.path.exists(args.merged_out):
            shutil.rmtree(args.merged_out)
        os.rename(tmp_out, args.merged_out)
        print(f"[Train export_only] Exported merged HF weights ({args.merged_out}) in {time.perf_counter()-t_m:.1f}s | max|W-W0|={max_delta:.3e}")
        return

    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.0)
    opt_path = os.path.join(args.state_dir, "optimizer.pt")
    if os.path.exists(opt_path):
        opt.load_state_dict(torch.load(opt_path, map_location="cuda"))

    # Patch A handles: backbone + lm_head
    backbone = model.base_model.model.model
    lm_head = model.base_model.model.lm_head

    model.train()
    stop_triggered = False
    wave_probed_grad_ratio = False

    for b_pt in args.batch_pts:
        t_step = time.perf_counter()
        payload = torch.load(b_pt, weights_only=False)
        raw_trajs = payload["trajectories"]
        b_ver = int(payload["policy_version"])
        g_step = int(meta["global_step"])
        staleness_age = max(0, g_step - b_ver)

        beh = compute_behavior_telemetry(raw_trajs)
        raw_map = {t["traj_id"]: t for t in raw_trajs}
        traj_objs = [to_traj_record(t) for t in raw_trajs]

        kept_objs, kept_advs, adv_m = compute_gvpo_taca_advantages(
            traj_objs,
            b_exec=0.20, c_hard=0.25, b_max=0.20, a_clip=2.5,
            include_first_404=args.include_first_404,
            flat_drgrpo=args.flat_drgrpo,
        )

        if args.mode == "sfc_kl":
            eff_beta = 0.0 if staleness_age == 0 else (args.beta0_sfc / math.sqrt(float(staleness_age)))
        else:
            eff_beta = args.beta

        cur_lr = get_lr(g_step, args.lr, args.min_lr, args.warmup_steps, args.total_steps, const_lr=args.const_lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad()
        agg_stats = {}
        n_used = 0
        grad_norm = 0.0
        grad_kl_pg_ratio = None

        if len(kept_objs) > 0:
            denom_seqs = float(len(kept_objs))
            for tr_obj, adv_1d in zip(kept_objs, kept_advs):
                raw = raw_map[tr_obj.traj_id]
                p_ids = raw["prompt_ids"]
                r_ids = raw["resp_ids"]
                if not r_ids or int(sum(raw["response_mask"])) == 0:
                    continue
                full_ids = torch.tensor([p_ids + r_ids], device="cuda", dtype=torch.long)
                P, R = len(p_ids), len(r_ids)
                resp_mask = torch.tensor(raw["response_mask"], device="cuda", dtype=torch.bool)
                n_asst = int(resp_mask.sum().item())
                if n_asst != len(raw["asst_sampled_lp"]):
                    continue

                # Patch A: Backbone -> slice hidden states at assistant shift positions -> lm_head
                shift_pos = torch.nonzero(resp_mask, as_tuple=False).squeeze(-1) + (P - 1)
                bb_out = backbone(input_ids=full_ids, use_cache=False)
                h_asst = bb_out.last_hidden_state[0, shift_pos, :]
                v_logits = lm_head(h_asst)

                K = raw["asst_head_ids"].shape[1]
                s_lp_full = torch.zeros(R, device="cuda", dtype=torch.float32)
                h_ids_full = torch.zeros((R, K), device="cuda", dtype=torch.int32)
                h_lp_full = torch.full((R, K), -math.log(K), device="cuda", dtype=torch.float32)
                comp_full = torch.ones(R, device="cuda", dtype=torch.bool)

                s_lp_full[resp_mask] = torch.tensor(raw["asst_sampled_lp"], device="cuda", dtype=torch.float32)
                h_ids_full[resp_mask] = torch.tensor(raw["asst_head_ids"], device="cuda", dtype=torch.int32)
                h_lp_full[resp_mask] = torch.tensor(raw["asst_head_lp"], device="cuda", dtype=torch.float32)
                comp_full[resp_mask] = torch.tensor(raw["asst_complete"], device="cuda", dtype=torch.bool)

                want_probe = (not wave_probed_grad_ratio) and (n_used == 0) and (abs(eff_beta) > 0)
                (pg_i, kl_i), st_i = compute_rsc_or_sfc_loss_for_sequence(
                    logits=v_logits,
                    sampled_ids=torch.tensor(r_ids, device="cuda", dtype=torch.long),
                    sampler_sampled_lp=s_lp_full,
                    sampler_head_ids=h_ids_full,
                    sampler_head_lp=h_lp_full,
                    support_complete=comp_full,
                    response_mask=resp_mask,
                    advantages=adv_1d.to("cuda"),
                    mode=args.mode,
                    beta=eff_beta,
                    tis_cap=args.tis_cap,
                    lambda_leak=args.lambda_leak,
                    chunk_size=args.chunk_size,
                    l_norm=args.l_norm,
                    return_components=True,
                    asst_only_logits=True,
                )
                if want_probe:
                    g_pg = torch.autograd.grad(pg_i, lora_params, retain_graph=True, allow_unused=True)
                    g_kl = torch.autograd.grad(kl_i, lora_params, retain_graph=True, allow_unused=True)
                    pg_n = math.sqrt(sum(float((g.float() ** 2).sum().item()) for g in g_pg if g is not None))
                    kl_n = math.sqrt(sum(float((g.float() ** 2).sum().item()) for g in g_kl if g is not None))
                    grad_kl_pg_ratio = kl_n / max(pg_n, 1e-12)
                    wave_probed_grad_ratio = True
                    del g_pg, g_kl

                loss_i = (pg_i + kl_i) / denom_seqs
                if scaler is not None:
                    scaler.scale(loss_i).backward()
                else:
                    loss_i.backward()
                del bb_out, h_asst, v_logits, full_ids, pg_i, kl_i, loss_i
                for k, v in st_i.items():
                    agg_stats[k] = agg_stats.get(k, 0.0) + v
                n_used += 1

            if n_used > 0:
                for k in list(agg_stats.keys()):
                    if k != "n_valid":
                        agg_stats[k] /= n_used
                if scaler is not None:
                    scaler.unscale_(opt)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
                if math.isfinite(grad_norm):
                    if scaler is not None:
                        scaler.step(opt)
                        scaler.update()
                    else:
                        opt.step()
                else:
                    print(f"[WARN Step {g_step}] Non-finite grad_norm={grad_norm}! Skipping opt.step()")
                    stop_triggered = True

        k3_val = agg_stats.get("k3_kl", 0.0)
        if meta["kl_0"] is None and n_used > 0:
            meta["kl_0"] = k3_val
        if meta["baseline_entropy"] is None and n_used > 0:
            meta["baseline_entropy"] = agg_stats.get("entropy_s", 0.2)
        k3_adj = max(0.0, k3_val - float(meta["kl_0"] or 0.0))

        meta["recent_rewards"] = (meta["recent_rewards"] + [beh["r_task_mean"]])[-5:]
        roll5_r = float(np.mean(meta["recent_rewards"]))
        if roll5_r > meta["reward_peak"]:
            meta["reward_peak"] = roll5_r

        if g_step >= 10 and n_used > 0:
            rkl_val = agg_stats.get("d_kl_rev_in", 0.0)
            ent_val = agg_stats.get("entropy_s", 0.2)
            base_ent = float(meta["baseline_entropy"] or 0.2)
            hard_bad = (
                k3_adj > 0.25
                or rkl_val > 0.20
                or (not math.isfinite(grad_norm))
                or agg_stats.get("tis_clip_rate", 0.0) > 0.35
                or agg_stats.get("sc_train_head_mass", 1.0) < 0.80
            )
            meta["hard_kill_streak"] = meta["hard_kill_streak"] + 1 if hard_bad else 0
            drawdown_bad = (meta["reward_peak"] > -0.5) and ((meta["reward_peak"] - roll5_r) > 0.30 * max(abs(meta["reward_peak"]), 0.2))
            coupled_bad = (k3_adj > 0.10) and (drawdown_bad or ent_val < 0.05 or ent_val > 2.0 * max(base_ent, 0.1))
            meta["coupled_kill_streak"] = meta["coupled_kill_streak"] + 1 if coupled_bad else 0
            if meta["hard_kill_streak"] >= 3 or meta["coupled_kill_streak"] >= 3:
                stop_triggered = True

        peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        shm_cnt = len([x for x in os.listdir("/dev/shm") if x.startswith("openenv_awm_")])
        meta["global_step"] = g_step + 1

        row = {
            "step": meta["global_step"],
            "mode": args.mode,
            "flat_drgrpo": args.flat_drgrpo,
            "patch_a": True,
            "l_norm": args.l_norm,
            "batch_policy_version": b_ver,
            "staleness_age": staleness_age,
            "lr": cur_lr,
            "eff_beta": eff_beta,
            "n_used_trajs": n_used,
            "skipped_degenerate": (n_used == 0),
            "grad_norm": grad_norm,
            "kl_to_pg_loss_ratio": abs(agg_stats.get("kl_loss", 0.0)) / max(abs(agg_stats.get("pg_loss", 0.0)), 1e-8),
            "grad_kl_to_pg_ratio": grad_kl_pg_ratio,
            "k3_kl_raw": k3_val,
            "k3_kl_adj": k3_adj,
            "kl_0": meta["kl_0"],
            "peak_vram_gib": round(peak_gib, 3),
            "step_wall_sec": round(time.perf_counter() - t_step, 2),
            "dev_shm_stray_dirs": shm_cnt,
            "stop_triggered": stop_triggered,
            **{f"beh/{k}": v for k, v in beh.items()},
            **{f"adv/{k}": v for k, v in adv_m.items()},
            **{f"loss/{k}": v for k, v in agg_stats.items()},
        }
        with open(args.metrics_jsonl, "a") as f:
            f.write(json.dumps(row) + "\n")
        shutil.copy2(args.metrics_jsonl, os.path.join(args.drive_run_dir, "metrics.jsonl"))

        probe_s = f" | ||b*gKL||/||gPG||={grad_kl_pg_ratio:.4f}" if grad_kl_pg_ratio is not None else ""
        print(
            f"[Step {meta['global_step']:03d}] lag={staleness_age} used={n_used} kept_grp={int(adv_m['kept_groups'])}/{int(adv_m['total_groups'])} "
            f"| r_mean={beh['r_task_mean']:+.3f} norm_pass={beh['normal_pass_rate']:.2f} bnd_pass={beh['boundary_pass_rate']:.2f} "
            f"| 4xx={beh['hard_4xx_rate']:.3f} f404={beh['first_404_rate']:.3f} dup={beh['dup_noop_rate']:.3f} heal={beh['self_heal_rate']:.2f} "
            f"| k3_adj={k3_adj:.4f} rKL={agg_stats.get('d_kl_rev_in',0):.4f} pS={agg_stats.get('sc_train_head_mass',1):.5f} "
            f"aligned={agg_stats.get('sc_support_aligned',1):.3f} tis_clip={agg_stats.get('tis_clip_rate',0):.3f} "
            f"ent={agg_stats.get('entropy_s',0):.3f} gn={grad_norm:.3f} vram={peak_gib:.2f}G t={row['step_wall_sec']:.1f}s{probe_s}"
        )

        if meta["global_step"] % args.save_drive_every == 0:
            model.save_pretrained(adapter_dir)
            ac = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
            assert ac.get("lora_alpha") == 32, f"verl#6380 lora_alpha corrupted: {ac.get('lora_alpha')}"
            drive_ckpt = os.path.join(args.drive_run_dir, f"step_{meta['global_step']:03d}_lora")
            if os.path.exists(drive_ckpt):
                shutil.rmtree(drive_ckpt)
            shutil.copytree(adapter_dir, drive_ckpt)
            torch.save(opt.state_dict(), os.path.join(drive_ckpt, "optimizer.pt"))
            with open(os.path.join(drive_ckpt, "meta.json"), "w") as f:
                json.dump(meta, f, indent=2)
            print(f"  -> Archived step_{meta['global_step']:03d}_lora (lora_alpha=32 verified) to Drive")

        if stop_triggered:
            print("[STOP-LOSS] Triggered! Halting wave early.")
            break

    # Sync latest_lora + optimizer + meta to Drive EVERY WAVE
    model.save_pretrained(adapter_dir)
    torch.save(opt.state_dict(), opt_path)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    sync_latest_to_drive(adapter_dir, opt_path, meta_path, args.drive_run_dir, args.orch_state_path)
    print(f"[Train] Synced latest_lora (step={meta['global_step']}, lora_alpha=32) -> {args.drive_run_dir}/latest_lora")

    # Export full merged HF weights for next vLLM rollout wave
    t_m = time.perf_counter()
    merged = model.merge_and_unload()
    w_now = merged.model.layers[0].self_attn.q_proj.weight.detach().float().cpu()
    max_delta = float((w_now - w_ref).abs().max().item())
    tmp_out = args.merged_out + "_tmp"
    if os.path.exists(tmp_out):
        shutil.rmtree(tmp_out)
    os.makedirs(tmp_out, exist_ok=True)
    merged.save_pretrained(tmp_out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base_model).save_pretrained(tmp_out)
    if os.path.exists(args.merged_out):
        shutil.rmtree(args.merged_out)
    os.rename(tmp_out, args.merged_out)
    print(f"[Train] Exported merged HF weights ({args.merged_out}) in {time.perf_counter()-t_m:.1f}s | max|W-W0|={max_delta:.3e}")

    if stop_triggered:
        sys.exit(42)

if __name__ == "__main__":
    main()
