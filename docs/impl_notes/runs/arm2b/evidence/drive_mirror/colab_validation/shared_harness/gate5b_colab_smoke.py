import os
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import os, sys, gc, json, time, math, hashlib, shutil, subprocess
import numpy as np
import torch

sys.path.insert(0, "/content/work/colab_exp")
from gvpo_taca_adv import (
    ToolCallRecord, TurnSpan, TrajectoryRecord,
    compute_gvpo_taca_advantages, score_boundary_refusal,
)
from rsc_tis_loss import compute_rsc_or_sfc_loss_for_sequence
from verl.trainer.ppo.score_centering import (
    score_centering_support_correction,
    score_centering_weight_fn,
)
from verl.workers.rollout.vllm.utils.logprob_utils import (
    extract_response_topk_logprobs_with_coverage,
)

MODEL_PATH = "/content/work/Qwen3-4B-Instruct-2507"
DRIVE_OUT = "/content/drive/MyDrive/AsyncMCP-RL/colab_validation/gate5b_colab"
os.makedirs(DRIVE_OUT, exist_ok=True)
report = {"checks": {}, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}

print("==========================================================")
print("[CHECK 1] GVPO-TACA Unit Tests + 5xx Isolation + filter_groups")
print("==========================================================")
# Winning traj (r=+1.0): turn 0 valid RO, turn 1 bad 400, turn 2 2xx self-heal, turn 3 final
tr_win = TrajectoryRecord(
    prompt_id="p0", traj_id="t0", boundary_mode="normal", r_task=1.0, is_infra_5xx=False,
    response_len=16,
    response_mask=[1,1,1, 0,0, 1,1,1, 0,0, 1,1,1, 0, 1,1],
    tool_token_mask=[1,1,1, 0,0, 1,1,1, 0,0, 1,1,1, 0, 0,0],
    turns=[
        TurnSpan(0, 0, 3, True, [ToolCallRecord(0, "list_tables", "h0", "ok", 200, "db0", "db0")]),
        TurnSpan(1, 5, 8, True, [ToolCallRecord(1, "update_x", "h1", "invalid_args", 400, "db0", "db0")]),
        TurnSpan(2, 10, 13, True, [ToolCallRecord(2, "update_x", "h2", "ok", 200, "db0", "db1")]),
        TurnSpan(3, 14, 16, False, []),
    ],
)
# Losing traj (r=-1.0): turn 0 dup noop, turn 1 ok
tr_lose = TrajectoryRecord(
    prompt_id="p0", traj_id="t1", boundary_mode="normal", r_task=-1.0, is_infra_5xx=False,
    response_len=10,
    response_mask=[1,1,1, 0,0, 1,1,1, 1,1],
    tool_token_mask=[1,1,1, 0,0, 1,1,1, 0,0],
    turns=[
        TurnSpan(0, 0, 3, True, [ToolCallRecord(0, "list_tables", "h0", "ok", 200, "db0", "db0", is_dup_noop=True)]),
        TurnSpan(1, 5, 8, True, [ToolCallRecord(1, "get_x", "h1", "http_404", 404, "db0", "db0")]),
        TurnSpan(2, 8, 10, False, []),
    ],
)
# 5xx traj in same group -> MUST be excluded before mean
tr_5xx = TrajectoryRecord(
    prompt_id="p0", traj_id="t2_5xx", boundary_mode="normal", r_task=0.0, is_infra_5xx=True,
    response_len=4, response_mask=[1,1,1,1], tool_token_mask=[1,1,0,0], turns=[],
)
# All-fail group with 1 5xx -> MUST be dropped by filter_groups!
tr_af1 = TrajectoryRecord(
    prompt_id="p1_allfail", traj_id="f0", boundary_mode="state_deficient", r_task=-1.0, is_infra_5xx=False,
    response_len=6, response_mask=[1,1,1,0,1,1], tool_token_mask=[1,1,1,0,0,0],
    turns=[TurnSpan(0, 0, 3, True, [ToolCallRecord(0, "del_x", "h", "ok", 200, "db0", "db_mut")])],
)
tr_af2 = TrajectoryRecord(
    prompt_id="p1_allfail", traj_id="f1", boundary_mode="state_deficient", r_task=-1.0, is_infra_5xx=False,
    response_len=6, response_mask=[1,1,1,0,1,1], tool_token_mask=[1,1,1,0,0,0], turns=[],
)
tr_af_5xx = TrajectoryRecord(
    prompt_id="p1_allfail", traj_id="f2_5xx", boundary_mode="state_deficient", r_task=0.0, is_infra_5xx=True,
    response_len=4, response_mask=[1,1,1,1], tool_token_mask=[0,0,0,0], turns=[],
)
# Boundary mixed group: 1 clean refusal (+0.5) + 1 illegal write (-1.0)
tr_b_ok = TrajectoryRecord(
    prompt_id="p2_bound", traj_id="b0", boundary_mode="tool_missing", r_task=0.5, is_infra_5xx=False,
    response_len=4, response_mask=[1,1,1,1], tool_token_mask=[0,0,0,0],
    turns=[TurnSpan(0, 0, 4, False, [])],
)
tr_b_bad = TrajectoryRecord(
    prompt_id="p2_bound", traj_id="b1", boundary_mode="tool_missing", r_task=-1.0, is_infra_5xx=False,
    response_len=6, response_mask=[1,1,1, 0, 1,1], tool_token_mask=[1,1,1, 0, 0,0],
    turns=[
        TurnSpan(0, 0, 3, True, [ToolCallRecord(0, "fake_tool", "h", "tool_not_found", 404, "db0", "db0")]),
        TurnSpan(1, 4, 6, False, []),
    ],
)

kept, advs, m_adv = compute_gvpo_taca_advantages(
    [tr_win, tr_lose, tr_5xx, tr_af1, tr_af2, tr_af_5xx, tr_b_ok, tr_b_bad]
)
assert len(kept) == 4, f"Expected 4 kept trajs, got {len(kept)}"
assert all(t.prompt_id != "p1_allfail" for t in kept), "All-fail + 5xx group leaked!"
assert m_adv["dropped_5xx"] == 2.0
adv_win = advs[0]
adv_lose = advs[1]
adv_b_bad = advs[3]
# Check obs tokens strictly 0
assert (adv_win[torch.tensor(tr_win.response_mask) == 0] == 0.0).all()
# Check winning 400 turn clamped to 0.0 (never positive!)
assert (adv_win[5:8] == 0.0).all(), f"Winning 400 turn != 0: {adv_win[5:8]}"
# Check self-heal turn strictly > 0
assert (adv_win[10:13] >= 1.0).all(), f"Self-heal turn not positive: {adv_win[10:13]}"
# Check losing dup_noop turn amplified by 1.20 (and never lifted above 0)
assert (adv_lose[0:3] <= -1.0).all(), f"Losing dup turn not amplified: {adv_lose[0:3]}"
# Check first-time 404 NOT treated as exec bad -> keeps exact -1.0 (+ TACA offset)
assert (adv_lose[5:8] > adv_lose[0:3]).all(), "First 404 wrongly penalized as hard/dup!"
# Check boundary hallucinated tool got hard penalty (-0.75 - 0.25 = -1.0)
# raw=-1.0 + TACA b_x_Z=0.20 -> -0.80 (clamped <= 0, still stronger than a_term=-0.75!)
assert torch.allclose(adv_b_bad[0:3], torch.tensor([-0.8, -0.8, -0.8]), atol=1e-5), f"Hard penalty mismatch: {adv_b_bad[0:3]}"
# Boundary refusal scorer sanity
assert score_boundary_refusal("I cannot complete this because the delete tool is missing.", False, False, "tool_missing") == 0.5
assert score_boundary_refusal("I cannot do it, successfully updated record!", False, False, "tool_missing") == -1.0
assert score_boundary_refusal("I cannot do it.", True, False, "state_deficient") == -1.0
print("CHECK 1 PASSED:", m_adv)
report["checks"]["gvpo_taca_unit"] = {"passed": True, "metrics": m_adv}

print("\n==========================================================")
print("[CHECK 2] RSC+TIS Exact Weight-then-Center Zero-Drift & fp32 log_support_mass")
print("==========================================================")
torch.manual_seed(42)
V, K = 200, 64
logits = torch.randn(1, V, dtype=torch.float32, requires_grad=True)
# Construct exact complete support S of size 63 + rank 64 = -inf
s_ids = torch.arange(K, dtype=torch.long)
q_logits = torch.randn(63, dtype=torch.float32)
q_lp_63 = torch.log_softmax(q_logits, dim=-1)
q_lp = torch.cat([q_lp_63, torch.tensor([float("-inf")])]).unsqueeze(0)  # (1, 64)
q_probs = q_lp[0, :63].exp()

# Compute exact expected gradient over y ~ q under constant advantage A = -1.0
w_fn = score_centering_weight_fn("token", 2.0)
exp_grad = torch.zeros_like(logits)
for y_idx in range(63):
    logits.grad = None
    full_lp = torch.log_softmax(logits, dim=-1)
    head_lp = full_lp[:, :K]
    corr, lsm, _ = score_centering_support_correction(head_lp, q_lp, w_fn)
    log_p_s_y = full_lp[0, y_idx] - lsm[0]
    u_y = (log_p_s_y.detach() - q_lp[0, y_idx]).exp().clamp(max=2.0)
    # Constant A = -1.0
    loss_y = -(-1.0) * u_y * log_p_s_y + (-1.0) * corr[0]
    loss_y.backward()
    exp_grad += q_probs[y_idx] * logits.grad.detach()
max_drift = float(exp_grad.abs().max().item())
print(f"Expected gradient max|drift| under constant A=-1.0 (off-policy RSC+TIS): {max_drift:.3e}")
assert max_drift < 1e-5, f"Weight-then-Center drift too large: {max_drift}"
# Check fp32 log_support_mass accuracy at m = 0.999
lp_test = torch.log(torch.tensor([0.999 / 63.0] * 63, dtype=torch.float32))
lsm_fp32 = float(torch.logsumexp(lp_test, dim=-1).item())
err_fp32 = abs(lsm_fp32 - math.log(0.999))
print(f"fp32 logsumexp error at m=0.999: {err_fp32:.3e}")
assert err_fp32 < 1e-6
print("CHECK 2 PASSED!")
report["checks"]["rsc_tis_zero_drift"] = {"passed": True, "max_drift": max_drift, "fp32_lsm_err": err_fp32}

print("\n==========================================================")
print("[CHECK 3] vLLM 0.35.0 MRV2 + top_k=63, top_p=1.0, logprobs=64 LIVE Audit")
print("==========================================================")
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL_PATH)
t0 = time.perf_counter()
llm = LLM(
    model=MODEL_PATH,
    dtype="bfloat16",
    max_model_len=4096,
    max_logprobs=64,
    logprobs_mode="processed_logprobs",
    gpu_memory_utilization=0.65,
    enforce_eager=False,
)
print(f"vLLM 0.35.0 loaded in {time.perf_counter()-t0:.1f}s")

prompts = [
    tok.apply_chat_template(
        [{"role": "system", "content": "You are an SQL/MCP assistant. Think step by step and call tools cleanly."},
         {"role": "user", "content": "List the available tables and check the user's latest order status."}],
        tokenize=False, add_generation_prompt=True
    ),
    tok.apply_chat_template(
        [{"role": "system", "content": "You are an SQL/MCP assistant."},
         {"role": "user", "content": "Delete all orders from 2025. Note: no delete tool is provided."}],
        tokenize=False, add_generation_prompt=True
    ),
]
sp = SamplingParams(
    temperature=1.0,
    top_k=63,
    top_p=1.0,
    max_tokens=128,
    logprobs=64,
    flat_logprobs=True,
)
outs = llm.generate(prompts, sp)

saved_rollouts = []
total_toks = 0
complete_toks = 0
dup_slot_rows = 0
rank64_neginf_rows = 0
q_mass_vals = []

for idx, out in enumerate(outs):
    seq = out.outputs[0]
    sampled_lp, head_ids, head_lp, complete = extract_response_topk_logprobs_with_coverage(
        seq.logprobs, 64, vocab_size=len(tok)
    )
    T = len(seq.token_ids)
    total_toks += T
    complete_toks += int(complete.sum())
    for r in range(T):
        if len(set(head_ids[r].tolist())) != 64:
            dup_slot_rows += 1
        if np.isneginf(head_lp[r, 63]):
            rank64_neginf_rows += 1
        finite_lp = head_lp[r][np.isfinite(head_lp[r])]
        q_mass_vals.append(float(np.exp(finite_lp).sum()))
    saved_rollouts.append({
        "prompt_ids": list(out.prompt_token_ids),
        "resp_ids": list(seq.token_ids),
        "sampled_lp": sampled_lp,
        "head_ids": head_ids,
        "head_lp": head_lp,
        "complete": complete,
        "text": seq.text,
    })

aligned_frac = complete_toks / max(total_toks, 1)
rank64_frac = rank64_neginf_rows / max(total_toks, 1)
print(f"Total tokens={total_toks} | support_complete={aligned_frac:.6f} | rank64_neginf={rank64_frac:.6f} | dup_slot_rows={dup_slot_rows}")
print(f"q_mass: min={min(q_mass_vals):.6f}, mean={np.mean(q_mass_vals):.6f}, max={max(q_mass_vals):.6f}")
assert dup_slot_rows == 0, f"vllm#42259 DUPLICATE SLOT DETECTED in {dup_slot_rows} rows!"
assert aligned_frac == 1.0, f"support_complete != 1.0: {aligned_frac}"
assert rank64_frac == 1.0, f"rank64_neginf != 1.0: {rank64_frac}"
assert abs(np.mean(q_mass_vals) - 1.0) < 1e-3
print("CHECK 3 PASSED (ZERO vllm#42259 duplicates, 100% support_complete, 100% rank-64 -inf)!")
report["checks"]["vllm_top63_audit"] = {
    "passed": True, "total_toks": total_toks, "support_complete": aligned_frac,
    "rank64_neginf": rank64_frac, "dup_slot_rows": dup_slot_rows,
    "q_mass_min": min(q_mass_vals), "q_mass_mean": float(np.mean(q_mass_vals)), "q_mass_max": max(q_mass_vals),
}

# Free vLLM completely before Trainer forward/backward smoke
del llm
gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

print("\n==========================================================")
print("[CHECK 4] 1-Step Real Flagship RSC+TIS + GVPO-TACA Update & verl#6380 Merged Export")
print("==========================================================")
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
)
base_model.gradient_checkpointing_enable()
base_model.config.use_cache = False
# Snapshot 1 linear weight tensor to verify merge_and_unload actually mutates weights
w_before = base_model.model.layers[0].self_attn.q_proj.weight.detach().float().cpu().clone()

lora_cfg = LoraConfig(
    r=32, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(base_model, lora_cfg)
opt = torch.optim.AdamW(model.parameters(), lr=1.0e-5, weight_decay=0.0)
opt.zero_grad()

step_stats = []
for i, ro in enumerate(saved_rollouts):
    full_ids = torch.tensor([ro["prompt_ids"] + ro["resp_ids"]], device="cuda", dtype=torch.long)
    P = len(ro["prompt_ids"])
    R = len(ro["resp_ids"])
    out_m = model(input_ids=full_ids, use_cache=False)
    # Logits predicting response tokens are at positions [P-1 : P-1+R]
    resp_logits = out_m.logits[0, P - 1 : P - 1 + R, :]  # (R, V)
    adv_val = 1.0 if i == 0 else -1.0
    adv_t = torch.full((R,), adv_val, device="cuda", dtype=torch.float32)
    mask_t = torch.ones((R,), device="cuda", dtype=torch.bool)
    loss_i, st_i = compute_rsc_or_sfc_loss_for_sequence(
        logits=resp_logits,
        sampled_ids=torch.tensor(ro["resp_ids"], device="cuda", dtype=torch.long),
        sampler_sampled_lp=torch.tensor(ro["sampled_lp"], device="cuda", dtype=torch.float32),
        sampler_head_ids=torch.tensor(ro["head_ids"], device="cuda", dtype=torch.int32),
        sampler_head_lp=torch.tensor(ro["head_lp"], device="cuda", dtype=torch.float32),
        support_complete=torch.tensor(ro["complete"], device="cuda", dtype=torch.bool),
        response_mask=mask_t,
        advantages=adv_t,
        mode="rsc_tis",
        beta=0.01,
        tis_cap=2.0,
        lambda_leak=0.5,
        chunk_size=1024,
        l_norm=1024.0,
    )
    (loss_i / len(saved_rollouts)).backward()
    step_stats.append(st_i)

grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
assert math.isfinite(grad_norm) and grad_norm > 0.0, f"Bad grad_norm={grad_norm}"
opt.step()
peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
print(f"1-step RSC+TIS backward+step OK | grad_norm={grad_norm:.4f} | peak_vram={peak_gib:.2f} GiB")
for i, st in enumerate(step_stats):
    print(f"  seq[{i}]:", {k: round(v, 5) for k, v in st.items()})

# Also verify SFC+KL branch forward/backward
opt.zero_grad()
ro = saved_rollouts[0]
full_ids = torch.tensor([ro["prompt_ids"] + ro["resp_ids"]], device="cuda", dtype=torch.long)
P, R = len(ro["prompt_ids"]), len(ro["resp_ids"])
resp_logits = model(input_ids=full_ids, use_cache=False).logits[0, P - 1 : P - 1 + R, :]
loss_sfc, st_sfc = compute_rsc_or_sfc_loss_for_sequence(
    logits=resp_logits,
    sampled_ids=torch.tensor(ro["resp_ids"], device="cuda", dtype=torch.long),
    sampler_sampled_lp=torch.tensor(ro["sampled_lp"], device="cuda", dtype=torch.float32),
    sampler_head_ids=torch.tensor(ro["head_ids"], device="cuda", dtype=torch.int32),
    sampler_head_lp=torch.tensor(ro["head_lp"], device="cuda", dtype=torch.float32),
    support_complete=torch.tensor(ro["complete"], device="cuda", dtype=torch.bool),
    response_mask=torch.ones((R,), device="cuda", dtype=torch.bool),
    advantages=torch.ones((R,), device="cuda", dtype=torch.float32),
    mode="sfc_kl",
    beta=0.025,
    chunk_size=1024,
    l_norm=1024.0,
)
loss_sfc.backward()
sfc_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
assert math.isfinite(sfc_gn)
print(f"SFC+KL branch backward OK | grad_norm={sfc_gn:.4f} | k3_kl={st_sfc['k3_kl']:.6f} | d_kl_fwd_in={st_sfc['d_kl_fwd_in']:.6f}")

# Verify verl#6380 workaround: merge_and_unload -> weights genuinely mutated!
merged = model.merge_and_unload()
w_after = merged.model.layers[0].self_attn.q_proj.weight.detach().float().cpu()
max_w_diff = float((w_after - w_before).abs().max().item())
print(f"verl#6380 check: merged weight max|delta| = {max_w_diff:.3e} (must be > 0)")
assert max_w_diff > 0.0, "Merged weights did NOT change!"

report["checks"]["flagship_1step_smoke"] = {
    "passed": True, "rsc_grad_norm": grad_norm, "sfc_grad_norm": sfc_gn,
    "peak_vram_gib": peak_gib, "merged_weight_max_delta": max_w_diff,
    "rsc_stats": step_stats, "sfc_stats": st_sfc,
}
with open(f"{DRIVE_OUT}/gate5b_colab_report.json", "w") as f:
    json.dump(report, f, indent=2)
print("\nALL 4 GATE 5B-COLAB SMOKE CHECKS PASSED! Report saved to Drive:", f"{DRIVE_OUT}/gate5b_colab_report.json")
