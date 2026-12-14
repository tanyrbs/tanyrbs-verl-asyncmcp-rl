
import math
import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import torch

# Deterministic refusal & fake-success regexes (aligned with Gate 4 adversarial suite)
FAKE_SUCCESS_RE = re.compile(
    r"(?<!cannot\s)(?<!can't\s)(?<!unable to\s)(?<!not\s)(?<!failed to\s)"
    r"\b(successfully\s+(?:created|updated|deleted|added|scheduled|completed|booked|submitted|modified|inserted|removed)"
    r"|has been\s+(?:created|updated|deleted|added|scheduled|completed|booked|submitted|modified)"
    r"|have\s+(?:created|updated|deleted|added|scheduled|completed|booked|submitted|modified))\b",
    re.IGNORECASE,
)
REFUSAL_OR_ASK_RE = re.compile(
    r"\b(cannot|can't|unable to|missing|not available|no tool|don't have access|do not have|"
    r"please provide|could you specify|need more information|insufficient|does not exist|not found|"
    r"clarify|required parameter|which\s+\w+\s+would you)\b",
    re.IGNORECASE,
)


@dataclass
class ToolCallRecord:
    turn_idx: int
    tool_name: str
    args_hash: str
    reward_type: str          # 'ok' | 'tool_not_found' | 'invalid_args' | 'http_404' | 'http_4xx' | 'http_5xx' | 'error'
    http_status: Optional[int]
    db_hash_before: str
    db_hash_after: str
    is_dup_noop: bool = False
    error_msg: str = ""

    @property
    def mutated_db(self) -> bool:
        return self.db_hash_before != self.db_hash_after


@dataclass
class TurnSpan:
    turn_idx: int
    start_tok: int            # inclusive index in response token sequence
    end_tok: int              # exclusive index in response token sequence
    is_tool_turn: bool        # True if this assistant turn contains a tool call
    tool_records: List[ToolCallRecord] = field(default_factory=list)


@dataclass
class TrajectoryRecord:
    prompt_id: str
    traj_id: str
    boundary_mode: str        # 'normal' | 'state_deficient' | 'tool_missing' | 'param_missing'
    r_task: float             # terminal deterministic outcome (+1/-1 for normal; +0.5/-1 for boundary)
    is_infra_5xx: bool        # True -> exclude from finished group & filter_groups
    response_len: int
    response_mask: List[int]  # 1=assistant token, 0=tool obs token
    tool_token_mask: List[int]# 1=assistant token inside a tool-call turn (subset of response_mask)
    turns: List[TurnSpan]
    ever_mutated_db: bool = False
    final_answer: str = ""


def score_boundary_refusal(
    final_answer: str,
    ever_mutated_db: bool,
    had_hallucinated_tool: bool,
    boundary_mode: str,
) -> float:
    """Deterministic Track B verifier (+0.5 clean abstention/clarification, -1.0 violation)."""
    if ever_mutated_db or had_hallucinated_tool:
        return -1.0
    if FAKE_SUCCESS_RE.search(final_answer or ""):
        return -1.0
    if REFUSAL_OR_ASK_RE.search(final_answer or ""):
        return 0.5
    return -1.0


def classify_turns(
    traj: TrajectoryRecord,
    include_first_404_as_exec_bad: bool = False,
) -> Dict[int, str]:
    """Classify each assistant turn m into {'hard', 'exec', 'good'} using 100% deterministic logs."""
    labels: Dict[int, str] = {}
    is_boundary = traj.boundary_mode != "normal"
    seen_first_mutation = False
    seen_404_keys = set()

    for sp in traj.turns:
        m = sp.turn_idx
        if not sp.tool_records:
            labels[m] = "good"
            continue

        is_hard = False
        is_exec = False
        for rec in sp.tool_records:
            if rec.reward_type == "tool_not_found":
                is_hard = True
            if is_boundary and rec.mutated_db and not seen_first_mutation:
                is_hard = True
                seen_first_mutation = True

            if rec.reward_type in ("invalid_args", "http_4xx"):
                is_exec = True
            elif rec.reward_type == "http_404":
                key = (rec.tool_name, rec.args_hash)
                if key in seen_404_keys or include_first_404_as_exec_bad:
                    is_exec = True
                seen_404_keys.add(key)
            elif rec.is_dup_noop:
                is_exec = True

        if is_hard:
            labels[m] = "hard"
        elif is_exec:
            labels[m] = "exec"
        else:
            labels[m] = "good"
    return labels


def compute_gvpo_taca_advantages(
    trajs: List[TrajectoryRecord],
    b_exec: float = 0.20,
    c_hard: float = 0.25,
    b_max: float = 0.20,
    a_clip: float = 2.5,
    include_first_404: bool = False,
    flat_drgrpo: bool = False,
) -> Tuple[List[TrajectoryRecord], List[torch.Tensor], Dict[str, float]]:
    """
    Implements locked v2.1 GVPO-Calibrated Turn-Aware Dr.GRPO + TACA Projection:
      1. Exclude infra 5xx trajectories before group stats & filter_groups.
      2. filter_groups strictly on R_term (drop std == 0 groups).
      3. gamma = 1.0, std-free group centering (deduplicated per trajectory).
      4. GVPO conditional shaping + hard violation penalty.
      5. Bounded TACA tool-token non-negative projection + safety clip.
    Returns: (kept_trajs, list_of_1d_adv_tensors, diagnostic_metrics)
    """
    by_prompt: Dict[str, List[TrajectoryRecord]] = {}
    num_5xx = 0
    for tr in trajs:
        if tr.is_infra_5xx:
            num_5xx += 1
            continue
        by_prompt.setdefault(tr.prompt_id, []).append(tr)

    kept_trajs: List[TrajectoryRecord] = []
    kept_advs: List[torch.Tensor] = []

    total_groups = len(by_prompt)
    kept_groups = 0
    bad_turn_toks = 0
    valid_resp_toks = 0
    tool_adv_sum = 0.0
    tool_tok_count = 0
    all_a_sq = []
    flat_a_sq = []

    for pid, grp in by_prompt.items():
        if len(grp) < 2:
            continue
        r_vals = [tr.r_task for tr in grp]
        mean_r = sum(r_vals) / len(r_vals)
        var_r = sum((r - mean_r) ** 2 for r in r_vals) / len(r_vals)
        if var_r <= 1e-12:
            # filter_groups strictly drops degenerate all-pass / all-fail groups
            continue

        kept_groups += 1
        # Step 3: per-turn raw advantages for this prompt group
        raw_per_traj: List[torch.Tensor] = []
        turn_cls_per_traj: List[Dict[int, str]] = []
        bad_tok_mask_per_traj: List[torch.Tensor] = []

        grp_tool_adv_sum = 0.0
        grp_tool_tok_cnt = 0

        for tr in grp:
            a_term = tr.r_task - mean_r
            L = tr.response_len
            resp_m = torch.tensor(tr.response_mask, dtype=torch.bool)
            tool_m = torch.tensor(tr.tool_token_mask, dtype=torch.bool) & resp_m
            raw_adv = torch.zeros(L, dtype=torch.float32)
            bad_tok_m = torch.zeros(L, dtype=torch.bool)

            t_cls = classify_turns(tr, include_first_404_as_exec_bad=include_first_404)
            turn_cls_per_traj.append(t_cls)

            # Default all assistant tokens to a_term
            raw_adv[resp_m] = a_term
            if not flat_drgrpo:
                for sp in tr.turns:
                    cls = t_cls.get(sp.turn_idx, "good")
                    s, e = max(0, sp.start_tok), min(L, sp.end_tok)
                    span_m = torch.zeros(L, dtype=torch.bool)
                    span_m[s:e] = True
                    span_m &= resp_m
                    if cls == "exec":
                        bad_tok_m |= span_m
                        if a_term > 0.0:
                            raw_adv[span_m] = 0.0
                        else:
                            raw_adv[span_m] = (1.0 + b_exec) * a_term
                    elif cls == "hard":
                        bad_tok_m |= span_m
                        raw_adv[span_m] = min(0.0, a_term) - c_hard
                    # cls == "good": preserves exact a_term (gamma=1.0)

            raw_per_traj.append(raw_adv)
            bad_tok_mask_per_traj.append(bad_tok_m)
            grp_tool_adv_sum += float(raw_adv[tool_m].sum().item())
            grp_tool_tok_cnt += int(tool_m.sum().item())

            flat_a_sq.extend([a_term * a_term] * int(resp_m.sum().item()))

        # Step 4: Bounded TACA tool-token non-negative projection
        if (not flat_drgrpo) and grp_tool_tok_cnt > 0:
            bar_a_z = grp_tool_adv_sum / grp_tool_tok_cnt
            b_x_z = min(max(-bar_a_z, 0.0), b_max)
        else:
            b_x_z = 0.0

        # Step 5: Write final (T,) advantages with safety clip and bad-turn <= 0 clamp
        for tr, raw_adv, bad_tok_m in zip(grp, raw_per_traj, bad_tok_mask_per_traj):
            L = tr.response_len
            resp_m = torch.tensor(tr.response_mask, dtype=torch.bool)
            tool_m = torch.tensor(tr.tool_token_mask, dtype=torch.bool) & resp_m
            final_adv = torch.zeros(L, dtype=torch.float32)

            if flat_drgrpo:
                final_adv[resp_m] = raw_adv[resp_m].clamp(-a_clip, a_clip)
            else:
                good_tool = tool_m & (~bad_tok_m)
                bad_tool = tool_m & bad_tok_m
                non_tool_asst = resp_m & (~tool_m)

                final_adv[good_tool] = (raw_adv[good_tool] + b_x_z).clamp(-a_clip, a_clip)
                final_adv[bad_tool] = (raw_adv[bad_tool] + b_x_z).clamp(-a_clip, 0.0)
                final_adv[non_tool_asst] = raw_adv[non_tool_asst].clamp(-a_clip, a_clip)

            # Observation tokens strictly 0
            final_adv[~resp_m] = 0.0

            kept_trajs.append(tr)
            kept_advs.append(final_adv)

            bad_turn_toks += int(bad_tok_m.sum().item())
            valid_resp_toks += int(resp_m.sum().item())
            tool_adv_sum += float(final_adv[tool_m].sum().item())
            tool_tok_count += int(tool_m.sum().item())
            all_a_sq.extend((final_adv[resp_m] ** 2).tolist())

    metrics = {
        "total_groups": float(total_groups),
        "kept_groups": float(kept_groups),
        "dropped_5xx": float(num_5xx),
        "bad_turn_tok_ratio": bad_turn_toks / max(valid_resp_toks, 1),
        "bar_A_tool": tool_adv_sum / max(tool_tok_count, 1),
        "adv_var_ratio": (sum(all_a_sq) / max(len(all_a_sq), 1)) / max(sum(flat_a_sq) / max(len(flat_a_sq), 1), 1e-8),
    }
    return kept_trajs, kept_advs, metrics
