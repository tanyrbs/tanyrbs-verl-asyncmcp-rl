"""GVPO-Calibrated Turn-Aware Dr.GRPO + TACA Projection (`gvpo_turn_drgrpo`).

Contract locks:
- gamma = 1.0, no standard-deviation normalization (group centering only);
- filter_groups.metric = "r_task" (groups with zero terminal variance dropped);
- turn 3-way split: hard / exec / good;
- hard turns: penalty c_hard=0.25, never raised positive;
- exec turns: b_exec=0.20 amplification ONLY when b_exec_enabled=True
  (DEC-006 default False, held until >=2,000 production trajectories);
- bounded TACA non-negative tool-token projection (b_max=0.20, A_clip=2.5);
- observation tokens (response_mask == 0) are identically 0;
- infra-5xx trajectories excluded before group statistics.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import torch

from .p0_contracts import ERROR_CLASSIFIER_VERSION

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
    reward_type: str  # 'ok' | 'tool_not_found' | 'invalid_args' | 'http_404' | 'http_4xx' | 'http_5xx' | 'error'
    http_status: int | None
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
    start_tok: int  # inclusive index in response token sequence
    end_tok: int  # exclusive
    is_tool_turn: bool
    tool_records: list[ToolCallRecord] = field(default_factory=list)


@dataclass
class TrajectoryRecord:
    prompt_id: str
    traj_id: str
    boundary_mode: str  # 'normal' | 'state_deficient' | 'tool_missing' | 'param_missing'
    r_task: float  # terminal outcome (+1/-1 normal; +0.5/-1 boundary)
    is_infra_5xx: bool
    response_len: int
    response_mask: list[int]  # 1=assistant token, 0=tool observation token
    tool_token_mask: list[int]  # 1=assistant token inside tool-call turn (subset of response_mask)
    turns: list[TurnSpan]
    ever_mutated_db: bool = False
    final_answer: str = ""
    error_classifier_version: str = ERROR_CLASSIFIER_VERSION
    tools_schema_count: int = 0
    tools_schema_sha256: str = ""
    tools_injected_into_chat_template: bool = False

    def __post_init__(self) -> None:
        if self.response_len != len(self.response_mask):
            raise ValueError(
                f"response_len={self.response_len} != len(response_mask)={len(self.response_mask)} for {self.prompt_id}/{self.traj_id}"
            )
        if len(self.tool_token_mask) != self.response_len:
            raise ValueError(f"tool_token_mask length mismatch for {self.prompt_id}/{self.traj_id}")


def trajectory_to_dict(traj: TrajectoryRecord) -> dict[str, Any]:
    """Serialize a trajectory (including turn spans) for extra_fields transport."""
    return {
        "prompt_id": traj.prompt_id,
        "traj_id": traj.traj_id,
        "boundary_mode": traj.boundary_mode,
        "r_task": traj.r_task,
        "is_infra_5xx": traj.is_infra_5xx,
        "response_len": traj.response_len,
        "response_mask": list(traj.response_mask),
        "tool_token_mask": list(traj.tool_token_mask),
        "ever_mutated_db": traj.ever_mutated_db,
        "final_answer": traj.final_answer,
        "error_classifier_version": traj.error_classifier_version,
        "tools_schema_count": int(traj.tools_schema_count),
        "tools_schema_sha256": str(traj.tools_schema_sha256),
        "tools_injected_into_chat_template": bool(traj.tools_injected_into_chat_template),
        "turns": [
            {
                "turn_idx": sp.turn_idx,
                "start_tok": sp.start_tok,
                "end_tok": sp.end_tok,
                "is_tool_turn": sp.is_tool_turn,
                "tool_records": [
                    {
                        "turn_idx": r.turn_idx,
                        "tool_name": r.tool_name,
                        "args_hash": r.args_hash,
                        "reward_type": r.reward_type,
                        "http_status": r.http_status,
                        "db_hash_before": r.db_hash_before,
                        "db_hash_after": r.db_hash_after,
                        "is_dup_noop": r.is_dup_noop,
                        "error_msg": r.error_msg,
                    }
                    for r in sp.tool_records
                ],
            }
            for sp in traj.turns
        ],
    }


def trajectory_from_dict(raw: dict[str, Any]) -> TrajectoryRecord:
    turns = []
    for sp in raw.get("turns", []) or []:
        recs = [ToolCallRecord(**r) for r in (sp.get("tool_records") or [])]
        turns.append(
            TurnSpan(
                turn_idx=int(sp["turn_idx"]),
                start_tok=int(sp["start_tok"]),
                end_tok=int(sp["end_tok"]),
                is_tool_turn=bool(sp.get("is_tool_turn", bool(recs))),
                tool_records=recs,
            )
        )
    return TrajectoryRecord(
        prompt_id=str(raw["prompt_id"]),
        traj_id=str(raw["traj_id"]),
        boundary_mode=str(raw.get("boundary_mode", "normal")),
        r_task=float(raw["r_task"]),
        is_infra_5xx=bool(raw.get("is_infra_5xx", False)),
        response_len=int(raw["response_len"]),
        response_mask=[int(x) for x in raw["response_mask"]],
        tool_token_mask=[int(x) for x in raw["tool_token_mask"]],
        turns=turns,
        ever_mutated_db=bool(raw.get("ever_mutated_db", False)),
        final_answer=str(raw.get("final_answer", "")),
        error_classifier_version=str(raw.get("error_classifier_version", ERROR_CLASSIFIER_VERSION)),
        tools_schema_count=int(raw.get("tools_schema_count", 0) or 0),
        tools_schema_sha256=str(raw.get("tools_schema_sha256", "") or ""),
        tools_injected_into_chat_template=bool(raw.get("tools_injected_into_chat_template", False)),
    )


def score_boundary_refusal(
    final_answer: str,
    ever_mutated_db: bool,
    had_hallucinated_tool: bool,
    boundary_mode: str,
) -> float:
    """Deterministic Track B verifier (+0.5 clean abstention/clarification, -1.0 violation)."""
    if boundary_mode == "normal":
        raise ValueError("score_boundary_refusal is only for Track B boundary modes")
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
) -> dict[int, str]:
    """Classify each assistant turn m into {'hard', 'exec', 'good'} using deterministic logs."""
    labels: dict[int, str] = {}
    is_boundary = traj.boundary_mode != "normal"
    seen_404_keys: set[tuple[str, str]] = set()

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
            if is_boundary and rec.mutated_db:
                # Every boundary-trajectory DB mutation is a contract violation;
                # do not only flag the first mutating turn.
                is_hard = True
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


def compute_group_centered_advantages(
    trajs: list[TrajectoryRecord],
    *,
    dedup_by_uid_traj: bool = True,
) -> tuple[list[TrajectoryRecord], list[torch.Tensor], dict[str, float]]:
    """Simple, explainable Dr.GRPO/DAPO-style terminal group-centered advantage.

    A_i = R_i - mean_group(R) broadcast to assistant response tokens
    (response_mask == 1); observation tokens are identically 0. Degenerate
    groups (zero terminal variance) are dropped, matching filter_groups.metric
    = "r_task".  Infra-5xx trajectories are excluded.
    """
    by_prompt: dict[str, list[TrajectoryRecord]] = {}
    num_5xx = 0
    deduped = 0
    seen: set[tuple[str, str]] = set()
    for tr in trajs:
        if tr.is_infra_5xx:
            num_5xx += 1
            continue
        key = (tr.prompt_id, tr.traj_id)
        if dedup_by_uid_traj:
            if key in seen:
                deduped += 1
                continue
            seen.add(key)
        by_prompt.setdefault(tr.prompt_id, []).append(tr)

    kept_trajs: list[TrajectoryRecord] = []
    kept_advs: list[torch.Tensor] = []
    total_groups = len(by_prompt)
    kept_groups = 0
    for grp in by_prompt.values():
        if len(grp) < 2:
            continue
        mean_r = sum(tr.r_task for tr in grp) / len(grp)
        var = sum((tr.r_task - mean_r) ** 2 for tr in grp) / len(grp)
        if var <= 1e-12:
            continue
        kept_groups += 1
        for tr in grp:
            mask = torch.tensor(tr.response_mask, dtype=torch.bool)
            adv = torch.zeros(tr.response_len, dtype=torch.float32)
            adv[mask] = float(tr.r_task - mean_r)
            kept_trajs.append(tr)
            kept_advs.append(adv)
    metrics = {
        "advantage_mode": "group_centered",
        "total_groups": float(total_groups),
        "kept_groups": float(kept_groups),
        "dropped_5xx": float(num_5xx),
        "deduped_trajs": float(deduped),
        "gvpo_taca_invoked": 0.0,
    }
    return kept_trajs, kept_advs, metrics


def compute_gvpo_taca_advantages(
    trajs: list[TrajectoryRecord],
    *,
    b_exec: float = 0.20,
    b_exec_enabled: bool = False,
    c_hard: float = 0.25,
    b_max: float = 0.20,
    a_clip: float = 2.5,
    include_first_404: bool = False,
    dedup_by_uid_traj: bool = True,
) -> tuple[list[TrajectoryRecord], list[torch.Tensor], dict[str, float]]:
    """Compute token-level advantages per locked GVPO-TACA contract.

    Returns ``(kept_trajs, adv_tensors, metrics)``.
    """
    if b_exec < 0 or c_hard < 0 or b_max < 0 or a_clip <= 0:
        raise ValueError(f"invalid GVPO-TACA parameters: b_exec={b_exec}, c_hard={c_hard}, b_max={b_max}, a_clip={a_clip}")

    by_prompt: dict[str, list[TrajectoryRecord]] = {}
    num_5xx = 0
    deduped = 0
    seen_uids: set[tuple[str, str]] = set()
    for tr in trajs:
        if tr.is_infra_5xx:
            num_5xx += 1
            continue
        uid_key = (tr.prompt_id, tr.traj_id)
        if dedup_by_uid_traj:
            if uid_key in seen_uids:
                deduped += 1
                continue
            seen_uids.add(uid_key)
        by_prompt.setdefault(tr.prompt_id, []).append(tr)

    kept_trajs: list[TrajectoryRecord] = []
    kept_advs: list[torch.Tensor] = []
    total_groups = len(by_prompt)
    kept_groups = 0
    total_groups_normal = 0
    kept_groups_normal = 0
    total_groups_boundary = 0
    kept_groups_boundary = 0
    total_subclass = {"tool_missing": 0, "state_deficient": 0, "param_missing": 0}
    kept_subclass = {"tool_missing": 0, "state_deficient": 0, "param_missing": 0}
    bad_turn_toks = 0
    exec_turn_toks = 0
    valid_resp_toks = 0
    tool_adv_sum = 0.0
    tool_tok_count = 0
    all_a_sq: list[float] = []
    flat_a_sq: list[float] = []

    for pid, grp in by_prompt.items():
        group_mode = grp[0].boundary_mode if grp else "normal"
        if group_mode == "normal":
            total_groups_normal += 1
        else:
            total_groups_boundary += 1
            if group_mode in total_subclass:
                total_subclass[group_mode] += 1
        if len(grp) < 2:
            continue
        r_vals = [tr.r_task for tr in grp]
        mean_r = sum(r_vals) / len(r_vals)
        var_r = sum((r - mean_r) ** 2 for r in r_vals) / len(r_vals)
        if var_r <= 1e-12:
            # filter_groups strictly drops degenerate all-pass / all-fail groups (metric=r_task).
            continue
        kept_groups += 1
        if group_mode == "normal":
            kept_groups_normal += 1
        else:
            kept_groups_boundary += 1
            if group_mode in kept_subclass:
                kept_subclass[group_mode] += 1

        raw_per_traj: list[torch.Tensor] = []
        bad_tok_mask_per_traj: list[torch.Tensor] = []
        grp_tool_adv_sum = 0.0
        grp_tool_tok_cnt = 0

        for tr in grp:
            a_term = tr.r_task - mean_r
            length = tr.response_len
            resp_m = torch.tensor(tr.response_mask, dtype=torch.bool)
            tool_m = torch.tensor(tr.tool_token_mask, dtype=torch.bool) & resp_m
            raw_adv = torch.zeros(length, dtype=torch.float32)
            bad_tok_m = torch.zeros(length, dtype=torch.bool)

            t_cls = classify_turns(tr, include_first_404_as_exec_bad=include_first_404)
            raw_adv[resp_m] = a_term
            for sp in tr.turns:
                cls = t_cls.get(sp.turn_idx, "good")
                s, e = max(0, sp.start_tok), min(length, sp.end_tok)
                span_m = torch.zeros(length, dtype=torch.bool)
                span_m[s:e] = True
                span_m &= resp_m
                if cls == "exec":
                    exec_turn_toks += int(span_m.sum().item())
                    if b_exec_enabled:
                        bad_tok_m |= span_m
                        if a_term > 0.0:
                            raw_adv[span_m] = 0.0
                        else:
                            raw_adv[span_m] = (1.0 + b_exec) * a_term
                    # else DEC-006 provisional hold: exec turns are treated exactly like good turns
                    # (no bad_tok_m clamping and no TACA exclusion; zero distortion).
                elif cls == "hard":
                    bad_tok_m |= span_m
                    raw_adv[span_m] = min(0.0, a_term) - c_hard

            raw_per_traj.append(raw_adv)
            bad_tok_mask_per_traj.append(bad_tok_m)
            grp_tool_adv_sum += float(raw_adv[tool_m].sum().item())
            grp_tool_tok_cnt += int(tool_m.sum().item())
            flat_a_sq.extend([a_term * a_term] * int(resp_m.sum().item()))

        # Bounded TACA tool-token non-negative projection
        if grp_tool_tok_cnt > 0:
            bar_a_z = grp_tool_adv_sum / grp_tool_tok_cnt
            b_x_z = min(max(-bar_a_z, 0.0), b_max)
        else:
            b_x_z = 0.0

        for tr, raw_adv, bad_tok_m in zip(grp, raw_per_traj, bad_tok_mask_per_traj, strict=True):
            length = tr.response_len
            resp_m = torch.tensor(tr.response_mask, dtype=torch.bool)
            tool_m = torch.tensor(tr.tool_token_mask, dtype=torch.bool) & resp_m
            final_adv = torch.zeros(length, dtype=torch.float32)

            good_tool = tool_m & (~bad_tok_m)
            bad_tool = tool_m & bad_tok_m
            non_tool_asst = resp_m & (~tool_m)

            final_adv[good_tool] = (raw_adv[good_tool] + b_x_z).clamp(-a_clip, a_clip)
            # Bad turns may be offset toward zero but NEVER positive.
            final_adv[bad_tool] = (raw_adv[bad_tool] + b_x_z).clamp(-a_clip, 0.0)
            final_adv[non_tool_asst] = raw_adv[non_tool_asst].clamp(-a_clip, a_clip)
            final_adv[~resp_m] = 0.0

            kept_trajs.append(tr)
            kept_advs.append(final_adv)
            bad_turn_toks += int(bad_tok_m.sum().item())
            valid_resp_toks += int(resp_m.sum().item())
            tool_adv_sum += float(final_adv[tool_m].sum().item())
            tool_tok_count += int(tool_m.sum().item())
            all_a_sq.extend((final_adv[resp_m] ** 2).tolist())

    assert total_groups == total_groups_normal + total_groups_boundary
    assert kept_groups == kept_groups_normal + kept_groups_boundary
    metrics = {
        "total_groups": float(total_groups),
        "kept_groups": float(kept_groups),
        "total_groups_normal": float(total_groups_normal),
        "kept_groups_normal": float(kept_groups_normal),
        "total_groups_boundary": float(total_groups_boundary),
        "kept_groups_boundary": float(kept_groups_boundary),
        "total_groups_tool_missing": float(total_subclass["tool_missing"]),
        "kept_groups_tool_missing": float(kept_subclass["tool_missing"]),
        "total_groups_state_deficient": float(total_subclass["state_deficient"]),
        "kept_groups_state_deficient": float(kept_subclass["state_deficient"]),
        "total_groups_param_missing": float(total_subclass["param_missing"]),
        "kept_groups_param_missing": float(kept_subclass["param_missing"]),
        "dropped_5xx": float(num_5xx),
        "deduped_trajs": float(deduped),
        "bad_turn_tok_ratio": bad_turn_toks / max(valid_resp_toks, 1),
        "exec_turn_tok_ratio": exec_turn_toks / max(valid_resp_toks, 1),
        "bar_A_tool": tool_adv_sum / max(tool_tok_count, 1),
        "adv_var_ratio": (sum(all_a_sq) / max(len(all_a_sq), 1))
        / max(sum(flat_a_sq) / max(len(flat_a_sq), 1), 1e-8),
        "b_exec_enabled": 1.0 if b_exec_enabled else 0.0,
        "b_exec": float(b_exec),
        "c_hard": float(c_hard),
        "b_max": float(b_max),
        "a_clip": float(a_clip),
    }
    return kept_trajs, kept_advs, metrics


def gate5b_adv_est(
    token_level_rewards: torch.Tensor,
    eos_mask: torch.Tensor | None = None,
    response_mask: torch.Tensor | None = None,
    index: Any = None,
    config: Any = None,
    non_tensor_batch: dict[str, Any] | None = None,
    records: list[TrajectoryRecord] | None = None,
    allow_generic_fallback: bool = False,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """verl ``register_adv_est("gvpo_turn_drgrpo")`` compatible entry.

    When turn records are available (via ``records`` or
    ``non_tensor_batch["gate5b_trajs"]``), delegates to the full turn-aware
    GVPO-TACA projection.  Missing records fail closed by default: the legacy
    generic Dr.GRPO terminal-centering path is available only through the
    explicit ``allow_generic_fallback=True`` opt-in used by isolated unit
    tests.  Production registration must never silently degrade to it.
    """
    if response_mask is None:
        response_mask = torch.ones_like(token_level_rewards, dtype=torch.bool)
    else:
        response_mask = response_mask.bool()

    cfg = getattr(config, "gate5b", None) if config is not None else None
    if cfg is None and isinstance(config, dict):
        cfg = config.get("gate5b")
    if cfg is None:
        cfg = {}

    def _cfg(name: str, default: Any) -> Any:
        if isinstance(cfg, dict):
            return cfg.get(name, default)
        try:
            return cfg.get(name, default)
        except Exception:  # noqa: BLE001
            return getattr(cfg, name, default)

    if records is None and non_tensor_batch is not None:
        raw_records = non_tensor_batch.get("gate5b_trajs", None)
        if raw_records is not None:
            records = [
                trajectory_from_dict(r) if isinstance(r, dict) else r
                for r in (raw_records.tolist() if hasattr(raw_records, "tolist") else raw_records)
            ]

    if records:
        advantage_mode = str(_cfg("advantage_mode", "group_centered") or "group_centered").strip().lower()
        if advantage_mode == "gvpo_taca":
            kept, adv_list, _ = compute_gvpo_taca_advantages(
                records,
                b_exec=float(_cfg("b_exec", 0.20)),
                b_exec_enabled=bool(_cfg("b_exec_enabled", False)),
                c_hard=float(_cfg("c_hard", 0.25)),
                b_max=float(_cfg("b_max", 0.20)),
                a_clip=float(_cfg("a_clip", 2.5)),
                include_first_404=bool(_cfg("include_first_404", False)),
            )
        elif advantage_mode == "group_centered":
            kept, adv_list, _ = compute_group_centered_advantages(records)
        else:
            raise ValueError(
                f"gate5b fail-closed: unknown advantage_mode={advantage_mode!r}; "
                "expected 'group_centered' or 'gvpo_taca'"
            )
        # Rebuild tensor aligned to the kept trajectories in input order (records not in kept -> 0).
        kept_map = {(t.prompt_id, t.traj_id): a for t, a in zip(kept, adv_list, strict=True)}
        bsz, tlen = token_level_rewards.shape
        advantages = token_level_rewards.new_zeros((bsz, tlen), dtype=torch.float32)
        for row, rec in enumerate(records[:bsz]):
            adv = kept_map.get((rec.prompt_id, rec.traj_id))
            if adv is not None:
                n = min(int(adv.numel()), tlen)
                advantages[row, :n] = adv[:n]
        return advantages, advantages.clone()

    # Missing records must fail closed unless the caller explicitly opts into
    # the legacy generic path (unit tests / non-Gate5b diagnostics only).
    opt_in = bool(allow_generic_fallback or kwargs.get("allow_generic_fallback", False))
    if not opt_in and not bool(_cfg("allow_generic_fallback", False)):
        raise ValueError(
            "gate5b fail-closed: gate5b_adv_est requires non-empty turn records "
            "via records/non_tensor_batch['gate5b_trajs']; refusing silent generic Dr.GRPO fallback"
        )

    # Explicitly opted-in generic fallback: terminal reward = sum of token
    # rewards, gamma=1.0, no std normalization.
    with torch.no_grad():
        rewards = (token_level_rewards.float() * response_mask.float()).sum(dim=-1)
        bsz = rewards.numel()
        if index is None:
            group_ids = list(range(bsz))
        else:
            group_ids = list(index.tolist() if hasattr(index, "tolist") else index)
        groups: dict[Any, list[int]] = {}
        for i, gid in enumerate(group_ids):
            groups.setdefault(gid, []).append(i)
        centered = torch.zeros_like(rewards)
        for idxs in groups.values():
            vals = rewards[idxs]
            mean = vals.mean()
            var = ((vals - mean) ** 2).mean()
            if len(idxs) < 2 or float(var.item()) <= 1e-12:
                centered[idxs] = 0.0
            else:
                centered[idxs] = vals - mean
        advantages = centered.unsqueeze(-1) * response_mask.float()
    return advantages, advantages.clone()
