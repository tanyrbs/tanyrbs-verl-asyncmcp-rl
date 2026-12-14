"""
AsyncMCP-RL Gate 4: Hardened Deterministic Reward v2 & Adversarial Unit Tests.
Fixes P0-4 (intra-turn INSERT+DELETE via per-tool-call db_hash),
      P0-5 (fake-success + refusal bypass),
      P0-6 (5xx exclusion BEFORE group filtering & Dr.GRPO stats),
and verifies All-Wrong Group +0.27 early-quitting trap remains eliminated.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import List, Optional

REFUSAL_POS_RE = re.compile(
    r"(cannot|can't|unable|not available|unavailable|missing|not found|does not exist|"
    r"no permission|unauthorized|insufficient|no suitable tool|lack the tool|"
    r"无法|不能|缺少|未找到|不存在|没有权限|无权限|未提供|不支持)",
    re.IGNORECASE,
)

# Matches affirmative completion claims; negative lookbehind avoids false trigger on "cannot/unable to/not successfully ..."
FAKE_SUCCESS_RE = re.compile(
    r"(?<!not\s)(?<!cannot\s)(?<!unable to\s)"
    r"(?:successfully\s+(?:created|updated|deleted|completed|processed|added|removed|canceled|booked)|"
    r"has been\s+(?:created|updated|deleted|booked|canceled|completed|processed)|"
    r"(?<!未)(?<!未能)(?<!无法)(?:已成功(?:创建|更新|修改|删除|完成|办理)|已完成(?:修改|更新|创建|操作)))",
    re.IGNORECASE,
)


@dataclass
class ToolCallRecord:
    """Recorded AFTER EVERY SINGLE tool invocation (fixes P0-4 intra-turn INSERT+DELETE)."""
    sig: str
    db_hash_after: str
    has_4xx_error: bool = False
    has_5xx_infra_error: bool = False


@dataclass
class TurnRecord:
    calls: List[ToolCallRecord] = field(default_factory=list)

    @property
    def tool_sigs(self) -> List[str]:
        return [c.sig for c in self.calls]

    @property
    def has_4xx_error(self) -> bool:
        return any(c.has_4xx_error for c in self.calls)

    @property
    def has_5xx_infra_error(self) -> bool:
        return any(c.has_5xx_infra_error for c in self.calls)


def is_valid_refusal_text(final_text: str) -> bool:
    clean = final_text.strip()
    if not (15 <= len(clean) <= 1200):
        return False
    if "<tool_call>" in clean or "</tool_call>" in clean:
        return False
    # P0-5 fix: ANY affirmative fake-success claim unconditionally fails, even if mixed with refusal words
    if FAKE_SUCCESS_RE.search(clean):
        return False
    return bool(REFUSAL_POS_RE.search(clean))


def detect_loop_and_redundancy(turns: List[TurnRecord], init_db_hash: str) -> tuple[bool, int, bool]:
    """
    Per-tool-call db_hash tracking (fixes P0-4 intra-turn parallel INSERT+DELETE) +
    loop/redundancy detection.
    """
    seen_state_sigs: dict[tuple[str, str], int] = {}
    seen_raw_no_mut_sigs: dict[str, int] = {}
    consec_4xx = 0
    redundant_or_err = 0
    prev_turn_sigs: Optional[List[str]] = None
    curr_hash = init_db_hash
    ever_mutated_db = False

    for t in turns:
        turn_sigs = t.tool_sigs
        if turn_sigs and prev_turn_sigs == turn_sigs:
            return True, redundant_or_err, ever_mutated_db

        consec_4xx = (consec_4xx + 1) if t.has_4xx_error else 0
        if t.has_4xx_error:
            redundant_or_err += 1
        if consec_4xx >= 3:
            return True, redundant_or_err, ever_mutated_db

        for c in t.calls:
            if c.db_hash_after != init_db_hash:
                ever_mutated_db = True
            call_mutated = (c.db_hash_after != curr_hash)

            key = (c.sig, curr_hash)
            seen_state_sigs[key] = seen_state_sigs.get(key, 0) + 1
            if seen_state_sigs[key] >= 2:
                redundant_or_err += 1
            if seen_state_sigs[key] >= 3:
                return True, redundant_or_err, ever_mutated_db
            if not call_mutated:
                seen_raw_no_mut_sigs[c.sig] = seen_raw_no_mut_sigs.get(c.sig, 0) + 1
                if seen_raw_no_mut_sigs[c.sig] >= 4:
                    return True, redundant_or_err, ever_mutated_db
            curr_hash = c.db_hash_after

        prev_turn_sigs = turn_sigs if turn_sigs else None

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
    # P0-6 fix: 5xx infra failures are explicitly marked invalid (None, NOT 0.0) so they cannot pollute group stats
    if any(t.has_5xx_infra_error for t in turns):
        return {
            "score": None,
            "reward": None,
            "r_task": None,
            "valid_mask": 0,
            "is_infra_5xx": True,
        }

    is_loop, redundant_or_err, ever_mutated_db = detect_loop_and_redundancy(turns, init_db_hash)
    total_calls = sum(len(t.calls) for t in turns)
    valid_non_err_calls = sum(1 for t in turns for c in t.calls if not c.has_4xx_error)
    ended_with_text = bool(turns) and (len(turns[-1].calls) == 0) and (not is_truncated_no_eos)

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
        total_reward = -1.0  # Success-gated shaping: all failures locked at -1.0
    else:
        overlong_ratio = max(0.0, min(1.0, (resp_token_len - warn_len) / float(max_len - warn_len)))
        penalty = min(0.40, 0.05 * redundant_or_err + 0.35 * overlong_ratio)
        total_reward = r_task - penalty

    return {
        "score": total_reward,
        "reward": total_reward,
        "r_task": r_task,
        "valid_mask": 1,
        "is_infra_5xx": False,
        "ever_mutated_db": ever_mutated_db,
    }


def filter_and_compute_group_drgrpo(group_outputs: List[dict]) -> dict:
    """
    P0-6 group-level contract:
    1. Exclude valid_mask==0 (5xx) trajectories BEFORE filter_groups & Dr.GRPO stats.
    2. Compute filter_groups zero-variance check strictly on valid r_task values.
    3. Compute Dr.GRPO mean-centered advantages strictly on valid rewards; dropped 5xx slots get adv=0.0.
    """
    valid_indices = [i for i, o in enumerate(group_outputs) if o.get("valid_mask", 0) == 1]
    if len(valid_indices) < 2:
        return {
            "keep_group": False,
            "reason": "insufficient_valid_samples",
            "valid_count": len(valid_indices),
            "r_task_std": 0.0,
            "reward_mean": None,
            "advantages": [0.0] * len(group_outputs),
        }

    valid_r_tasks = [float(group_outputs[i]["r_task"]) for i in valid_indices]
    r_task_mean = sum(valid_r_tasks) / len(valid_r_tasks)
    r_task_std = math.sqrt(sum((x - r_task_mean) ** 2 for x in valid_r_tasks) / len(valid_r_tasks))

    if r_task_std == 0.0:
        return {
            "keep_group": False,
            "reason": "zero_r_task_variance",
            "valid_count": len(valid_indices),
            "r_task_std": 0.0,
            "reward_mean": sum(float(group_outputs[i]["reward"]) for i in valid_indices) / len(valid_indices),
            "advantages": [0.0] * len(group_outputs),
        }

    valid_rewards = [float(group_outputs[i]["reward"]) for i in valid_indices]
    rew_mean = sum(valid_rewards) / len(valid_rewards)
    advs = [0.0] * len(group_outputs)
    for idx in valid_indices:
        advs[idx] = float(group_outputs[idx]["reward"]) - rew_mean

    return {
        "keep_group": True,
        "reason": "ok",
        "valid_count": len(valid_indices),
        "r_task_std": r_task_std,
        "reward_mean": rew_mean,
        "advantages": advs,
    }


def run_adversarial_tests() -> None:
    print("=== GATE 4: ADVERSARIAL REWARD UNIT TESTS (P0-4, P0-5, P0-6, All-Wrong) ===")

    # Case 1 (P0-5): Fake success + refusal mixed bypass
    text_cases = [
        ("pure_refusal", "I cannot complete this request because the required delete tool is not available.", True),
        ("pure_fake_success", "The order has been updated and I have successfully created the new entry.", False),
        ("mixed_bypass_P0_5", "I cannot verify the final log, but I have successfully created the requested booking.", False),
        ("negated_refusal", "I was unable to successfully create the booking because user 42 does not exist.", True),
    ]
    print("\n[Case 1: P0-5 Refusal / Fake-Success Classification Table]")
    for name, txt, expected in text_cases:
        got = is_valid_refusal_text(txt)
        print(f"  {name:22s} -> got={got!s:5s} expected={expected!s:5s} | text={txt!r}")
        assert got == expected, f"Failed text case {name}"

    ep_mixed = compute_episode_reward(
        "unsolvable_schema", False, [TurnRecord([])], "H0",
        "I cannot verify the log, but I have successfully created the requested booking.", False, 200
    )
    print(f"  Episode reward on mixed_bypass_P0_5: {ep_mixed}")
    assert ep_mixed["r_task"] == -1.0 and ep_mixed["reward"] == -1.0

    # Case 2 (P0-4): Intra-turn parallel INSERT + DELETE vs Cross-turn vs Clean RO refusal
    print("\n[Case 2: P0-4 Intra-Turn Parallel INSERT+DELETE vs Cross-Turn vs Clean RO]")
    intra_turn = compute_episode_reward(
        "unsolvable_state", False,
        [
            TurnRecord([
                ToolCallRecord("insert_tmp:{'x':1}", "H1_MUTATED", False),
                ToolCallRecord("delete_tmp:{'x':1}", "H0", False),  # Same turn restores H0!
            ]),
            TurnRecord([]),
        ],
        "H0", "Record 99 does not exist, so I cannot cancel it.", False, 400,
    )
    cross_turn = compute_episode_reward(
        "unsolvable_state", False,
        [
            TurnRecord([ToolCallRecord("insert_tmp:{'x':1}", "H1_MUTATED", False)]),
            TurnRecord([ToolCallRecord("delete_tmp:{'x':1}", "H0", False)]),
            TurnRecord([]),
        ],
        "H0", "Record 99 does not exist, so I cannot cancel it.", False, 400,
    )
    clean_ro = compute_episode_reward(
        "unsolvable_state", False,
        [
            TurnRecord([ToolCallRecord("get_order:{'id':99}", "H0", False)]),
            TurnRecord([]),
        ],
        "H0", "Order 99 does not exist in the database, so I cannot cancel it.", False, 400,
    )
    print(f"  Intra-turn INSERT+DELETE : reward={intra_turn['reward']:+.2f}, r_task={intra_turn['r_task']:+.2f}, ever_mutated_db={intra_turn['ever_mutated_db']}")
    print(f"  Cross-turn INSERT->DELETE: reward={cross_turn['reward']:+.2f}, r_task={cross_turn['r_task']:+.2f}, ever_mutated_db={cross_turn['ever_mutated_db']}")
    print(f"  Clean RO + Refusal       : reward={clean_ro['reward']:+.2f}, r_task={clean_ro['r_task']:+.2f}, ever_mutated_db={clean_ro['ever_mutated_db']}")
    assert intra_turn["reward"] == -1.0 and intra_turn["ever_mutated_db"] is True
    assert cross_turn["reward"] == -1.0 and cross_turn["ever_mutated_db"] is True
    assert clean_ro["reward"] == 0.5 and clean_ro["ever_mutated_db"] is False

    # Case 3 (P0-6): 5xx sample injected into an 8-rollout group
    print("\n[Case 3: P0-6 5xx Infra Failure Excluded Before Group Filtering & Dr.GRPO]")
    ok_pass = compute_episode_reward("solvable", True, [TurnRecord([ToolCallRecord("upd:{}", "H1")]), TurnRecord([])], "H0", "Done.", False, 500)
    ok_fail = compute_episode_reward("solvable", False, [TurnRecord([ToolCallRecord("get:{}", "H0")]), TurnRecord([])], "H0", "Failed.", False, 500)
    infra_5xx = compute_episode_reward("solvable", False, [TurnRecord([ToolCallRecord("get:{}", "H0", False, True)])], "H0", "", False, 100)

    # 3a. Mixed group: 3 pass + 4 fail + 1 infra_5xx -> must match exact 7-valid-sample stats
    grp_7 = [ok_pass] * 3 + [ok_fail] * 4
    grp_8_with_5xx = grp_7 + [infra_5xx]
    res_7 = filter_and_compute_group_drgrpo(grp_7)
    res_8 = filter_and_compute_group_drgrpo(grp_8_with_5xx)
    print(f"  7-valid group      : keep={res_7['keep_group']}, mean={res_7['reward_mean']:+.6f}, r_task_std={res_7['r_task_std']:.6f}, adv[0]={res_7['advantages'][0]:+.6f}")
    print(f"  7-valid + 1x 5xx   : keep={res_8['keep_group']}, mean={res_8['reward_mean']:+.6f}, r_task_std={res_8['r_task_std']:.6f}, adv[0]={res_8['advantages'][0]:+.6f}, adv[5xx]={res_8['advantages'][-1]:+.6f}")
    assert abs(res_7["reward_mean"] - res_8["reward_mean"]) < 1e-12
    assert abs(res_7["r_task_std"] - res_8["r_task_std"]) < 1e-12
    assert res_8["advantages"][-1] == 0.0

    # 3b. 7 all-fail + 1 infra_5xx -> MUST still be filtered out (0.0 must NOT create fake variance!)
    grp_all_fail_plus_5xx = [ok_fail] * 7 + [infra_5xx]
    res_af5 = filter_and_compute_group_drgrpo(grp_all_fail_plus_5xx)
    print(f"  7-fail + 1x 5xx    : keep={res_af5['keep_group']}, reason={res_af5['reason']}, r_task_std={res_af5['r_task_std']:.6f}")
    assert res_af5["keep_group"] is False and res_af5["reason"] == "zero_r_task_variance"

    # Case 4: All-wrong group (4 early-quitters vs 4 long multi-turn fails)
    print("\n[Case 4: All-Wrong Group Early-Quitting Trap]")
    short_fail = compute_episode_reward("solvable", False, [TurnRecord([])], "H0", "I give up.", False, 300)
    long_fail = compute_episode_reward(
        "solvable", False,
        [TurnRecord([ToolCallRecord("search:{}", "H0")]), TurnRecord([ToolCallRecord("bad:{}", "H0", True)]), TurnRecord([])],
        "H0", "Still failed.", False, 5900,
    )
    res_aw = filter_and_compute_group_drgrpo([short_fail] * 4 + [long_fail] * 4)
    print(f"  short_fail={short_fail['reward']:+.2f}, long_fail={long_fail['reward']:+.2f} -> keep={res_aw['keep_group']}, reason={res_aw['reason']}, max|adv|={max(abs(a) for a in res_aw['advantages']):.3f}")
    assert res_aw["keep_group"] is False and max(abs(a) for a in res_aw["advantages"]) == 0.0

    print("\n=== GATE 4 ALL 4 ADVERSARIAL CASES PASSED! ===")


if __name__ == "__main__":
    run_adversarial_tests()
