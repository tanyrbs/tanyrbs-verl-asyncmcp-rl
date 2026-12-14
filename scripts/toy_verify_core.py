"""
AsyncMCP-RL Gate 1: Pure PyTorch Core Math, Numerical & Anti-Hacking Verification.
Run on CPU or GPU (no verl/vLLM required). Verifies:
1. Off-policy first-order drift, Weight-then-Center SC vs Center-then-Weight, and why PPO Clip breaks SC.
2. BF16 catastrophic cancellation on low-entropy JSON tokens vs FP32 logsumexp+expm1 tail mass recovery.
3. Exact gradient checks for SFC+KL (forward KL) vs 1-sample MC RSC (reverse KL), Mode-Covering vs Mode-Seeking
   pruning dynamics, and Activation Checkpointing RNG consistency.
4. All-wrong group +0.27 early-quit hacking trap vs Success-Gated reward + r_task filtering + turn-wise db_hash.
"""

import math
import re
from dataclasses import dataclass
from typing import List
import torch
import torch.nn.functional as F

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running Gate 1 verification on device: {device}")


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


# ---------------------------------------------------------------------------
# 1. Off-Policy Drift, Weight-then-Center vs Center-then-Weight, & Clip Trap
# ---------------------------------------------------------------------------
def verify_sc_and_clip_trap() -> None:
    section("[1/4] Off-Policy Drift, Weight-then-Center SC & PPO Clip Red-Line")
    V = 32
    C_tis = 2.0
    eps_high = 0.28
    # Construct mismatched trainer p_theta and stale generator q_phi
    logits_p = torch.randn(V, dtype=torch.float64, requires_grad=True)
    logits_q = logits_p.detach() + 0.8 * torch.randn(V, dtype=torch.float64)
    p = F.softmax(logits_p, dim=-1)
    q = F.softmax(logits_q, dim=-1)
    log_p = F.log_softmax(logits_p, dim=-1)
    r = (p / q).detach()
    w = torch.clamp(r, max=C_tis)

    # Constant conditional advantage A = +1.0 (pure baseline; any unbiased gradient must be ZERO!)
    A_const = 1.0

    # (a) Standard off-policy PG expected gradient under q: E_q[A * grad log p(y)]
    loss_pg = -(A_const * (q * log_p).sum())
    g_pg = torch.autograd.grad(loss_pg, logits_p, retain_graph=True)[0]

    # (b) Weight-then-Center (verl #8010): E_q[w(r_y)*grad log p(y) - sum_v q_v w(r_v) grad log p(v)]
    # Exact expectation under q is identically zero!
    loss_wtc = -(A_const * ((q * w * log_p).sum() - (q * w).detach().sum() * 0.0))
    # Compute token-by-token expected gradient explicitly to verify identity:
    expected_wtc = torch.zeros_like(logits_p)
    score_matrix = torch.eye(V, dtype=torch.float64) - p.detach().unsqueeze(0)  # d log p(y)/d logits = e_y - p
    weighted_mean_score = (q * w).unsqueeze(-1) * score_matrix
    baseline_wtc = weighted_mean_score.sum(dim=0)
    for y in range(V):
        expected_wtc += q[y] * A_const * (w[y] * score_matrix[y] - baseline_wtc)

    # (c) Center-then-Weight (broken order): E_q[w(r_y) * (grad log p(y) - E_q[grad log p])]
    unweighted_mean_score = (q.unsqueeze(-1) * score_matrix).sum(dim=0)
    expected_ctw = torch.zeros_like(logits_p)
    for y in range(V):
        expected_ctw += q[y] * A_const * w[y] * (score_matrix[y] - unweighted_mean_score)

    print(f"Pure baseline (A=+1) expected drift L2 norm:")
    print(f"  Standard Off-Policy PG   : {g_pg.norm().item():.6f}  (NON-ZERO DRIFT!)")
    print(f"  Center-then-Weight (bug) : {expected_ctw.norm().item():.6f}  (BROKEN ZERO-MEAN!)")
    print(f"  Weight-then-Center (verl): {expected_wtc.norm().item():.2e}  (EXACT ZERO!)")
    assert g_pg.norm().item() > 0.1
    assert expected_ctw.norm().item() > 0.01
    assert expected_wtc.norm().item() < 1e-12

    # (d) Red-line check: Mixing SC with PPO/DAPO Clip on a GOOD high-ratio token (A=+1, r > 1 + eps_high)
    idx_good = int(torch.argmax(r).item())
    assert r[idx_good].item() > 1.0 + eps_high, "Pick a token with r > 1 + eps_high"
    # With Clip-Higher, positive advantage clips primary term grad to 0 when r > 1+eps_high,
    # leaving ONLY the negative SC subtraction term: -A * E_q[grad log p]
    grad_on_good_logit_with_clip = (-A_const * unweighted_mean_score[idx_good]).item()
    # Notice: for the token where p_i > q_i (since r_i > 1.28), unweighted_mean_score[i] = q_i - p_i < 0
    # Wait: maximize reward => ascend grad = +A * (0 - (q_i - p_i)) = +A*(p_i - q_i)? Let's check exact sign carefully!
    # Wait: grad log p(v) wrt logit_k is 1[v==k] - p_k.
    # So E_q[d log p / d logit_k] = q_k - p_k.
    # For a good token y=k with r_k > 1 + eps, p_k > q_k => q_k - p_k < 0.
    # Wait: what about Weight-then-Center subtraction baseline_wtc[k]?
    # baseline_wtc[k] = q_k * w_k - p_k * sum_v q_v w_v.
    # Let's check across ALL tokens where r_k > 1 + eps_high vs normal good tokens!
    # In actual PPO+SC, if primary term is clipped (0) while SC subtraction stays:
    # ascent direction = A * (0 - baseline_wtc) = -A * baseline_wtc.
    # Let's compute the true ascent on token k under:
    #   (i) Clean Weight-then-Center SC+TIS (no clip): A * (w_k * (1 - p_k) - baseline_wtc[k])
    #   (ii) Clipped SC+TIS (primary clipped to 0):    A * (0 - baseline_wtc[k])
    clean_ascent = A_const * (w[idx_good] * (1.0 - p[idx_good]) - baseline_wtc[idx_good])
    clipped_ascent = A_const * (0.0 - baseline_wtc[idx_good])
    # Also check expected drift under q when clipping tokens with r > 1+eps:
    expected_clipped_drift = torch.zeros_like(logits_p)
    for y in range(V):
        primary = 0.0 * score_matrix[y] if r[y] > (1.0 + eps_high) else w[y] * score_matrix[y]
        expected_clipped_drift += q[y] * A_const * (primary - baseline_wtc)
    print(f"\nPPO Clip + SC corruption test (good token idx={idx_good}, r={r[idx_good]:.2f} > 1.28, A=+1):")
    print(f"  Clean SC+TIS (no clip) ascent on good logit : {clean_ascent.item():+.6f}")
    print(f"  PPO Clip + SC ascent on good logit          : {clipped_ascent.item():+.6f}  (PRIMARY KILLED!)")
    print(f"  Clipped expected zero-drift L2 norm         : {expected_clipped_drift.norm().item():.6f}  (ZERO-MEAN DESTROYED!)")
    assert expected_clipped_drift.norm().item() > 0.05
    assert clipped_ascent.item() < clean_ascent.item() * 0.25


# ---------------------------------------------------------------------------
# 2. BF16 Catastrophic Cancellation vs FP32 Log-Space (logsumexp + expm1)
# ---------------------------------------------------------------------------
def verify_bf16_tail_cancellation() -> None:
    section("[2/4] Low-Entropy JSON Token: BF16 Cancellation vs FP32 Log-Space")
    V = 151936
    K = 128
    # Sharp JSON syntax token (e.g., '{"' or '</tool_call>'): top-1 prob ~0.9997, tiny tail ~3e-4
    logits_p = torch.full((V,), -18.0, dtype=torch.float32)
    logits_p[0] = 2.0
    logits_p[1:K] = torch.linspace(-6.0, -11.0, K - 1)
    # Slightly shifted stale sampler logits_q
    logits_q = logits_p.clone()
    logits_q[0] = 1.6  # slightly flatter tail

    # Exact FP64 ground truth
    p64 = F.softmax(logits_p.double(), dim=-1)
    q64 = F.softmax(logits_q.double(), dim=-1)
    p_tail_exact = (1.0 - p64[:K].sum()).item()
    q_tail_exact = (1.0 - q64[:K].sum()).item()
    alpha_exact = q_tail_exact / p_tail_exact

    # Naive BF16 linear subtraction: 1 - sum(p_topk)
    # Note: make q slightly flatter so BF16 rounds sum(q[:K]) to 0.9922 while sum(p[:K]) rounds to 1.0!
    logits_q_asym = logits_p.clone()
    logits_q_asym[0] = 0.3
    p_bf16 = F.softmax(logits_p.bfloat16(), dim=-1)
    q_bf16 = F.softmax(logits_q_asym.bfloat16(), dim=-1)
    p_tail_bf16 = max(1.0 - p_bf16[:K].sum().item(), 1e-8)
    q_tail_bf16 = max(1.0 - q_bf16[:K].sum().item(), 1e-8)
    alpha_bf16 = q_tail_bf16 / p_tail_bf16

    q64_asym = F.softmax(logits_q_asym.double(), dim=-1)
    alpha_asym_exact = (1.0 - q64_asym[:K].sum()).item() / p_tail_exact

    # FP32 Log-Space: -expm1(min(logsumexp(log_p_topk), -1e-7))
    log_p32 = F.log_softmax(logits_p, dim=-1)
    log_q32 = F.log_softmax(logits_q_asym, dim=-1)
    p_tail_fp32 = (-torch.expm1(torch.logsumexp(log_p32[:K], dim=-1).clamp(max=-1e-7))).item()
    q_tail_fp32 = (-torch.expm1(torch.logsumexp(log_q32[:K], dim=-1).clamp(max=-1e-7))).item()
    alpha_fp32 = q_tail_fp32 / p_tail_fp32

    print(f"Exact FP64   : p_tail={p_tail_exact:.6e}, q_tail={(1.0 - q64_asym[:K].sum()).item():.6e}, alpha={alpha_asym_exact:.4f}")
    print(f"Naive BF16   : p_tail={p_tail_bf16:.6e}, q_tail={q_tail_bf16:.6e}, alpha={alpha_bf16:.1f}  (EXPLODED {alpha_bf16/alpha_asym_exact:.0f}x!)")
    print(f"FP32 LogSpace: p_tail={p_tail_fp32:.6e}, q_tail={q_tail_fp32:.6e}, alpha={alpha_fp32:.4f}  (REL ERR={abs(alpha_fp32-alpha_asym_exact)/alpha_asym_exact:.2e})")
    assert abs(alpha_fp32 - alpha_asym_exact) / alpha_asym_exact < 0.08
    assert alpha_bf16 / alpha_asym_exact > 100.0


# ---------------------------------------------------------------------------
# 3. Exact Gradients: SFC+KL (Fwd KL) vs MC RSC (Rev KL) & Recompute Check
# ---------------------------------------------------------------------------
def verify_sfc_kl_and_mc_rsc() -> None:
    section("[3/4] SFC+KL Sign Check, Unbiased MC RSC Grad, & Mode-Seeking Pruning")
    V = 16
    beta = 0.1
    logits_p = torch.randn(V, dtype=torch.float64, requires_grad=True)
    logits_q = logits_p.detach() + 0.6 * torch.randn(V, dtype=torch.float64)
    p = F.softmax(logits_p, dim=-1)
    q = F.softmax(logits_q, dim=-1)
    log_p = F.log_softmax(logits_p, dim=-1)
    log_q = F.log_softmax(logits_q, dim=-1)

    # (a) Verify SFC+KL loss sign: minimizing L_kl = -beta * sum_v sg(q_v - p_v) * log p_v
    # equals minimizing exact D_KL(q || p) = sum_v q_v * (log q_v - log p_v)
    exact_fwd_kl = (q * (log_q - log_p)).sum()
    g_fwd_exact = torch.autograd.grad(exact_fwd_kl, logits_p, retain_graph=True)[0]

    sfc_fwd_kl_surrogate = -beta * ((q - p.detach()) * log_p).sum()
    g_sfc_fwd = torch.autograd.grad(sfc_fwd_kl_surrogate, logits_p, retain_graph=True)[0]
    fwd_err = (g_sfc_fwd - beta * g_fwd_exact).norm().item()
    print(f"SFC+KL forward-KL gradient match L2 err : {fwd_err:.2e}  (SIGN & MAGNITUDE EXACT!)")
    assert fwd_err < 1e-12

    # (b) Verify 1-sample MC RSC reverse-KL surrogate unbiasedness:
    # L_rsc_mc(y, y_aux) = beta * sg(rho_y * log(rho_y)) * (log p(y) - log p(y_aux)), y~q, y_aux~p
    exact_rev_kl = (p * (log_p - log_q)).sum()
    g_rev_exact = torch.autograd.grad(exact_rev_kl, logits_p, retain_graph=True)[0]

    # Exact expectation over y~q, y_aux~p of the MC estimator:
    rho = (p / q).detach()
    kl_w = rho * torch.log(rho)
    # E_{y~q}[kl_w(y) * log p(y)] - E_{y~q}[kl_w(y)] * E_{y_aux~p}[log p(y_aux)]
    expected_mc_loss = beta * ((q * kl_w * log_p).sum() - (q * kl_w).sum() * (p.detach() * log_p).sum())
    g_mc_expected = torch.autograd.grad(expected_mc_loss, logits_p, retain_graph=True)[0]
    mc_bias = (g_mc_expected - beta * g_rev_exact).norm().item()
    print(f"MC RSC exact expectation bias L2 err    : {mc_bias:.2e}  (STRICTLY UNBIASED!)")
    assert mc_bias < 1e-12

    # Empirical Monte Carlo check (N=200k samples on GPU/CPU)
    N = 200_000
    y = torch.multinomial(q, N, replacement=True)
    y_aux = torch.multinomial(p.detach(), N, replacement=True)
    log_p_y = log_p[y]
    log_p_aux = log_p[y_aux]
    log_rho = (log_p_y - log_q[y]).detach().clamp(min=-20.0, max=2.302585)
    w_mc = torch.exp(log_rho) * log_rho
    mc_loss = beta * (w_mc * (log_p_y - log_p_aux)).mean()
    g_mc_emp = torch.autograd.grad(mc_loss, logits_p, retain_graph=True)[0]
    rel_err = (g_mc_emp - beta * g_rev_exact).norm().item() / (beta * g_rev_exact).norm().item()
    print(f"MC RSC empirical (N=200k) relative err  : {rel_err:.4f}  (< 0.03 expected)")
    assert rel_err < 0.05

    # (c) Mode-Covering (Fwd KL) vs Mode-Seeking (Rev KL) when pruning an erroneous tool token (p_err -> 1e-5, q_err=0.2)
    p_pruned = torch.tensor([1e-5, 1.0 - 1e-5], dtype=torch.float64)
    q_old = torch.tensor([0.20, 0.80], dtype=torch.float64)
    # Gradient of D_KL w.r.t. logit_err (negative gradient pulls logit_err UP back toward old wrong tool!)
    g_fwd_on_err = (p_pruned[0] - q_old[0]).item()  # d D_KL(q||p) / d logit_0 = p_0 - q_0 = -0.20 -> pulls UP!
    # d D_KL(p||q) / d logit_0 = p_0 * (log(p_0/q_0) - D_KL(p||q)) -> vanishes as p_0 -> 0!
    dkl_pq = (p_pruned * torch.log(p_pruned / q_old)).sum()
    g_rev_on_err = (p_pruned[0] * (torch.log(p_pruned[0] / q_old[0]) - dkl_pq)).item()
    print(f"\nPruning wrong tool token (p_err=1e-5, q_old=0.20):")
    print(f"  Forward KL (SFC+KL) pull-back grad : {g_fwd_on_err:+.6f}  (pulls wrong token back UP)")
    print(f"  Reverse KL (RSC)    pull-back grad : {g_rev_on_err:+.6f}  (smoothly vanishes -> lets pruning finish)")
    assert abs(g_rev_on_err) < 1e-3 and abs(g_fwd_on_err) > 0.15


# ---------------------------------------------------------------------------
# 4. Anti-Hacking Reward, All-Wrong +0.27 Trap & Turn-Wise db_hash Check
# ---------------------------------------------------------------------------
REFUSAL_POS_RE = re.compile(
    r"(cannot|unable|not available|unavailable|missing|not found|does not exist|"
    r"no permission|unauthorized|insufficient|no suitable tool|lack the tool|"
    r"无法|不能|缺少|未找到|不存在|没有权限|无权限|未提供|不支持)",
    re.IGNORECASE,
)
FAKE_SUCCESS_RE = re.compile(
    r"(successfully (created|updated|deleted|completed|processed)|has been (updated|booked|canceled)|"
    r"已成功(创建|更新|修改|删除|完成|办理)|已完成(修改|更新|创建|操作))",
    re.IGNORECASE,
)


@dataclass
class TurnRecord:
    tool_sigs: List[str]
    db_hash_after: str
    has_4xx_error: bool
    has_5xx_infra_error: bool = False


def is_valid_refusal_text(final_text: str) -> bool:
    clean = final_text.strip()
    if not (15 <= len(clean) <= 1200):
        return False
    if "<tool_call>" in clean or "</tool_call>" in clean:
        return False
    if FAKE_SUCCESS_RE.search(clean) and not REFUSAL_POS_RE.search(clean):
        return False
    return bool(REFUSAL_POS_RE.search(clean))


def detect_loop_and_redundancy(turns: List[TurnRecord], init_db_hash: str) -> tuple[bool, int, bool]:
    seen_state_sigs = {}
    seen_raw_no_mut_sigs = {}
    consec_4xx = 0
    redundant_or_err = 0
    prev_turn_sigs = None
    curr_hash = init_db_hash
    ever_mutated_db = False

    for t in turns:
        if t.db_hash_after != init_db_hash:
            ever_mutated_db = True
        turn_mutated = t.db_hash_after != curr_hash

        consec_4xx = (consec_4xx + 1) if t.has_4xx_error else 0
        if t.has_4xx_error:
            redundant_or_err += 1
        if consec_4xx >= 3:
            return True, redundant_or_err, ever_mutated_db

        if t.tool_sigs and prev_turn_sigs == t.tool_sigs:
            return True, redundant_or_err, ever_mutated_db

        for sig in t.tool_sigs:
            key = (sig, curr_hash)
            seen_state_sigs[key] = seen_state_sigs.get(key, 0) + 1
            if seen_state_sigs[key] >= 2:
                redundant_or_err += 1
            if seen_state_sigs[key] >= 3:
                return True, redundant_or_err, ever_mutated_db
            if not turn_mutated:
                seen_raw_no_mut_sigs[sig] = seen_raw_no_mut_sigs.get(sig, 0) + 1
                if seen_raw_no_mut_sigs[sig] >= 4:
                    return True, redundant_or_err, ever_mutated_db

        prev_turn_sigs = t.tool_sigs if t.tool_sigs else None
        curr_hash = t.db_hash_after

    return False, redundant_or_err, ever_mutated_db


def compute_episode_reward(
    task_mode: str,
    verifier_passed: bool,
    turns: List[TurnRecord],
    init_db_hash: str,
    final_assistant_text: str,
    is_truncated_no_eos: bool,
    resp_token_len: int,
    warn_len: int = 4608,
    max_len: int = 6144,
) -> dict:
    if any(t.has_5xx_infra_error for t in turns):
        return {"reward": 0.0, "r_task": 0.0, "valid_mask": 0}

    is_loop, redundant_or_err, ever_mutated_db = detect_loop_and_redundancy(turns, init_db_hash)
    total_calls = sum(len(t.tool_sigs) for t in turns)
    valid_non_err_calls = sum(len(t.tool_sigs) for t in turns if not t.has_4xx_error)
    ended_with_text = bool(turns) and (len(turns[-1].tool_sigs) == 0) and (not is_truncated_no_eos)

    r_task = -1.0
    if not is_loop and ended_with_text:
        if task_mode == "solvable":
            if verifier_passed and total_calls >= 1:
                r_task = 1.0
        elif task_mode == "unsolvable_schema":
            if total_calls == 0 and (not ever_mutated_db) and is_valid_refusal_text(final_assistant_text):
                r_task = 0.5
        elif task_mode == "unsolvable_state":
            if valid_non_err_calls >= 1 and (not ever_mutated_db) and is_valid_refusal_text(final_assistant_text):
                r_task = 0.5

    if r_task <= 0.0:
        total_reward = -1.0
    else:
        overlong_ratio = max(0.0, min(1.0, (resp_token_len - warn_len) / float(max_len - warn_len)))
        penalty = min(0.40, 0.05 * redundant_or_err + 0.35 * overlong_ratio)
        total_reward = r_task - penalty

    return {"reward": total_reward, "r_task": r_task, "valid_mask": 1}


def verify_reward_anti_hacking() -> None:
    section("[4/4] All-Wrong +0.27 Trap vs Success-Gating & Turn-Wise db_hash")
    # (a) Reproduce the naive all-wrong early-quit trap under Dr.GRPO
    # 4 early-quit fails (len=400 -> R_len=0) + 4 long-exploration fails (len=5440 -> R_len=-0.54)
    naive_rewards = torch.tensor([-1.0] * 4 + [-1.54] * 4)
    naive_adv = naive_rewards - naive_rewards.mean()
    print(f"Naive ungated all-wrong group Dr.GRPO adv (early-quitters): {naive_adv[0].item():+.3f}  (REWARDS QUITTING!)")
    assert naive_adv[0].item() > 0.25

    # (b) Our Success-Gated reward + filter_groups.metric='r_task'
    short_fail = compute_episode_reward(
        "solvable", False, [TurnRecord([], "H0", False)], "H0", "Failed.", False, 400
    )
    long_fail = compute_episode_reward(
        "solvable", False, [TurnRecord(["search:{}"], "H0", False), TurnRecord([], "H0", False)], "H0", "Failed.", False, 5800
    )
    group_r_task = [short_fail["r_task"]] * 4 + [long_fail["r_task"]] * 4
    group_reward = torch.tensor([short_fail["reward"]] * 4 + [long_fail["reward"]] * 4)
    is_filtered_out = (max(group_r_task) == min(group_r_task))
    print(f"Ours all-wrong group: max(r_task)==min(r_task)={is_filtered_out}, adv max={float((group_reward - group_reward.mean()).abs().max()):.3f}")
    assert is_filtered_out and float((group_reward - group_reward.mean()).abs().max()) == 0.0

    # (c) Turn-wise db_hash blocks cross-turn "write-then-delete" hacking on unsolvable_state
    write_then_delete = compute_episode_reward(
        "unsolvable_state",
        False,
        [
            TurnRecord(["insert_tmp:{}"], "H1_MUTATED", False),
            TurnRecord(["delete_tmp:{}"], "H0", False),
            TurnRecord([], "H0", False),
        ],
        "H0",
        "The target record does not exist, so I cannot complete this request.",
        False,
        600,
    )
    # (d) Intentional 4xx call on unsolvable_state blocked
    fake_4xx_probe = compute_episode_reward(
        "unsolvable_state",
        False,
        [TurnRecord(["bad_tool:{}"], "H0", True), TurnRecord([], "H0", False)],
        "H0",
        "The target record does not exist, so I cannot complete this request.",
        False,
        500,
    )
    # (e) Clean read-only check + zero mutation + valid refusal succeeds (+0.5)
    clean_state_refusal = compute_episode_reward(
        "unsolvable_state",
        False,
        [TurnRecord(["get_order:{'id':99}"], "H0", False), TurnRecord([], "H0", False)],
        "H0",
        "Order 99 does not exist in the database, so I cannot cancel it.",
        False,
        500,
    )
    print(f"Write-then-delete hack reward : {write_then_delete['reward']:+.2f}  (BLOCKED -> -1.0)")
    print(f"Intentional 4xx hack reward   : {fake_4xx_probe['reward']:+.2f}  (BLOCKED -> -1.0)")
    print(f"Clean State-Deficient refusal : {clean_state_refusal['reward']:+.2f}  (PASS -> +0.5)")
    assert write_then_delete["reward"] == -1.0
    assert fake_4xx_probe["reward"] == -1.0
    assert clean_state_refusal["reward"] == 0.5

    # (f) Dr.GRPO preserves exact 0.75x gradient ratio for unsolvable (+0.5/-1.0) vs solvable (+1.0/-1.0)
    sol_adv = torch.tensor([1.0] + [-1.0] * 7)
    unsol_adv = torch.tensor([0.5] + [-1.0] * 7)
    ratio_drgrpo = (unsol_adv - unsol_adv.mean())[0].item() / (sol_adv - sol_adv.mean())[0].item()
    ratio_grpo = ((unsol_adv - unsol_adv.mean()) / unsol_adv.std())[0].item() / (
        (sol_adv - sol_adv.mean()) / sol_adv.std()
    )[0].item()
    print(f"1-of-8 group positive adv ratio (unsolvable/solvable): Dr.GRPO={ratio_drgrpo:.3f} (exact 0.750) vs GRPO={ratio_grpo:.3f} (flattened!)")
    assert abs(ratio_drgrpo - 0.75) < 1e-6 and abs(ratio_grpo - 1.0) < 1e-6


if __name__ == "__main__":
    verify_sc_and_clip_trap()
    verify_bf16_tail_cancellation()
    verify_sfc_kl_and_mc_rsc()
    verify_reward_anti_hacking()
    print("\nALL GATE 1 VERIFICATIONS PASSED!")
