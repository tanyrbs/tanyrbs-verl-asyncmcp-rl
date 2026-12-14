
import math, sys
import torch
sys.path.insert(0, "/content/work/colab_exp")
from rsc_tis_loss import compute_rsc_or_sfc_loss_for_sequence

torch.manual_seed(0)
V = 256
K = 64  # top-63 finite + 64th -inf

# Create logits with explicit tail mass outside top-63 S (ids 0..62 in S, ids 63..255 in tail V\S)
base_logits = torch.zeros(V, dtype=torch.float32)
base_logits[:63] = 2.0
base_logits[63:] = -0.5  # meaningful tail probability mass!
base_lp = torch.log_softmax(base_logits, dim=-1)
p_full = base_lp.exp()
p_S = p_full[:63].sum().item()
p_tail = p_full[63:].sum().item()
print(f"Setup: V={V}, |S|=63, p(S)={p_S:.6f}, p(V\\S)={p_tail:.6f}")
assert 0.5 < p_S < 0.99

# Head ids: 0..62 finite, 63rd slot -inf
head_ids_1 = torch.arange(K, dtype=torch.int32)
q_head_lp_1 = torch.full((K,), float("-inf"), dtype=torch.float32)
q_head_lp_1[:63] = torch.log_softmax(base_logits[:63], dim=-1)

test_r = [0.5, 0.7, 1.0, 1.5, 2.5]
test_A = [+1.0, -1.0]
y_tok = 0  # sampled token in S

print("\n=== Exact Autograd Table: d(loss)/d(log_p_y) and Tail-Vocab Gradient (v in V\\S) ===")
print(f"{'r':>5s} {'A':>5s} | {'expected_g':>11s} {'autograd_g':>11s} {'err':>10s} | {'tail_grad_sum':>14s} {'expected_tail':>14s} {'tail_err':>10s} | PASS")
print("-" * 102)

all_ok = True
for r_target in test_r:
    for A_val in test_A:
        logits = base_logits.clone().unsqueeze(0).requires_grad_(True)
        # Set v_q_y such that exp(train_y_lp - v_q_y) == r_target exactly
        train_y_lp_val = base_lp[y_tok].item()
        v_q_y_val = train_y_lp_val - math.log(r_target)

        loss, stats = compute_rsc_or_sfc_loss_for_sequence(
            logits=logits,
            sampled_ids=torch.tensor([y_tok], dtype=torch.long),
            sampler_sampled_lp=torch.tensor([v_q_y_val], dtype=torch.float32),
            sampler_head_ids=head_ids_1.unsqueeze(0),
            sampler_head_lp=q_head_lp_1.unsqueeze(0),
            support_complete=torch.tensor([True]),
            response_mask=torch.tensor([True]),
            advantages=torch.tensor([A_val], dtype=torch.float32),
            mode="dapo_tis",
            tis_cap=2.0,
            l_norm=1.0,  # l_norm=1 so gradient equals raw d(pg_tok)/d(z)
            clip_low=0.20,
            clip_high=0.28,
        )
        loss.backward()
        gz = logits.grad[0]  # (V,)
        # Since d(log_p_y)/d(z_v) = 1_{v==y} - p(v), we have:
        #   sum_{v != y} gz[v] = g_lpy * (-(1 - p(y)))  AND  gz[y] = g_lpy * (1 - p(y))
        # So g_lpy = gz[y] / (1 - p(y))
        g_lpy = gz[y_tok].item() / (1.0 - p_full[y_tok].item())

        # Analytical expected d(pg_tok)/d(log_p_y):
        if A_val > 0:
            exp_g = -r_target * A_val if r_target <= 1.28 else 0.0
        else:
            if r_target < 0.80:
                exp_g = 0.0
            elif r_target <= 2.0:
                exp_g = -r_target * A_val
            else:
                exp_g = -2.0 * A_val  # exact TIS cap 2.0 (NOT r^2, NOT 0!)

        err = abs(g_lpy - exp_g)
        tail_grad_sum = gz[63:].sum().item()
        exp_tail = exp_g * (-p_tail)
        tail_err = abs(tail_grad_sum - exp_tail)

        nonzero_tail_ok = (abs(tail_grad_sum) > 1e-4) if abs(exp_g) > 1e-8 else (abs(tail_grad_sum) < 1e-7)
        ok = (err < 1e-5) and (tail_err < 1e-5) and nonzero_tail_ok
        all_ok = all_ok and ok
        print(f"{r_target:5.2f} {A_val:+5.1f} | {exp_g:+11.6f} {g_lpy:+11.6f} {err:10.2e} | {tail_grad_sum:+14.6f} {exp_tail:+14.6f} {tail_err:10.2e} | {'PASS' if ok else 'FAIL'}")

assert all_ok, "Autograd unit test FAILED!"
print("\nALL 10/10 EXACT AUTOGRAD + TAIL-VOCAB GRADIENT CHECKS PASSED!")
