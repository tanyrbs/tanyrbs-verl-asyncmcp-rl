"""Dr.GRPO + deterministic turn hard/exec/protocol/budget credit reweighting (`gvpo_turn_drgrpo`).

Honest positioning: this is Dr.GRPO terminal group centering plus deterministic
turn-level hard/exec/protocol/budget credit reweighting and an optional bounded
TACA-style ``b_x_z`` tool-token advantage projection.  It is NOT the full paper
TACA (no Decision Contrast / Supervised Replay) and not a full turn-level MDP.
There is zero positive process reward: positive advantage comes only from
terminal success (``A_term > 0``) applied to good tokens; failed trajectories
never receive a positive token.

Contract locks:
- gamma = 1.0, no standard-deviation normalization (group centering only);
- default ``b_max=0.0`` disables the bounded TACA ``b_x_z`` projection; override
  ``gate5b.b_max=0.20`` for the projection ablation. Under ``score_centering``
  the projection is added only on good-tool tokens of ``A_term > 0``
  trajectories, so a constant shift is NOT strictly cancelled in expectation;
- turn 3-way split: hard / exec / good;
- hard turns (incl. protocol_error / budget_truncated): ``min(0, A_term) - c_hard``
  with c_hard=0.25, never raised positive;
- exec turns: ``0.0 if A_term > 0 else (1 + b_exec) * A_term`` when
  ``b_exec_enabled=True`` (default), otherwise treated as good (ablation);
- bounded TACA-style ``b_x_z = clamp(-bar_A_good_tool, 0, b_max)`` computed over
  good tool tokens only, zero on Track B (boundary) groups, never added to bad
  tokens, and only added to good_tool tokens of ``A_term > 0`` trajectories;
- observation tokens (response_mask == 0) are identically 0;
- infra-5xx trajectories excluded before group statistics.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

try:
    import torch as _torch
except ModuleNotFoundError as exc:  # pragma: no cover - openenv isolated venv lacks torch
    if exc.name != "torch":
        raise
    _torch = None


def _require_torch():
    if _torch is None:
        raise ModuleNotFoundError("torch is required for GVPO-TACA advantage computation", name="torch")
    return _torch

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
    turn_idx: int = -1
    tool_name: str = ""
    args_hash: str = ""
    reward_type: str = "ok"  # 'ok' | 'tool_not_found' | 'invalid_args' | 'http_404' | 'http_4xx' | 'http_5xx' | 'error'
    http_status: int | None = None
    db_hash_before: str = ""
    db_hash_after: str = ""
    is_dup_noop: bool = False
    error_msg: str = ""

    @property
    def mutated_db(self) -> bool:
        return self.db_hash_before != self.db_hash_after


def _is_valid_db_hash(value: Any) -> bool:
    """Reject missing/sentinel DB hashes; never treat sentinels as real mutations."""
    if value is None or isinstance(value, bool):
        return False
    text = str(value).strip()
    if not text:
        return False
    return text.upper() not in {"NO_DB", "DB_MISSING", "NONE", "NULL"}


@dataclass
class TurnSpan:
    turn_idx: int
    start_tok: int  # inclusive index in response token sequence
    end_tok: int  # exclusive
    is_tool_turn: bool
    tool_records: list[ToolCallRecord] = field(default_factory=list)
    protocol_error: bool = False
    budget_truncated: bool = False
    gen_global_steps: int | None = None
    min_global_steps: int | None = None
    max_global_steps: int | None = None
    # P2 reservation only (no GiGPO/PRM algorithm yet): state_anchor should be a
    # state-equivalence key such as (prompt/task key, db_hash_before); never
    # include turn_idx in the anchor.
    state_anchor: str | None = None
    turn_signals: dict[str, float] = field(default_factory=dict)


@dataclass
class TrajectoryRecord:
    prompt_id: str = ""
    traj_id: str = ""
    boundary_mode: str = "normal"  # 'normal' | 'state_deficient' | 'tool_missing' | 'param_missing'
    r_task: float = 0.0  # terminal outcome (+1/-1 normal; +0.5/-1 boundary)
    is_infra_5xx: bool = False
    response_len: int = 0
    response_mask: list[int] = field(default_factory=list)  # 1=assistant token, 0=tool observation token
    tool_token_mask: list[int] = field(default_factory=list)  # 1=assistant token inside tool-call turn (subset of response_mask)
    turns: list[TurnSpan] = field(default_factory=list)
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
                "protocol_error": bool(sp.protocol_error),
                "budget_truncated": bool(sp.budget_truncated),
                "gen_global_steps": sp.gen_global_steps,
                "min_global_steps": sp.min_global_steps,
                "max_global_steps": sp.max_global_steps,
                "state_anchor": sp.state_anchor,
                "turn_signals": dict(sp.turn_signals or {}),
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
    def _opt_int(value: Any) -> int | None:
        return None if value is None else int(value)

    turns = []
    for sp in raw.get("turns", []) or []:
        recs = [ToolCallRecord(**r) for r in (sp.get("tool_records") or [])]
        raw_turn_signals = sp.get("turn_signals") or {}
        if not isinstance(raw_turn_signals, dict):
            raw_turn_signals = {}
        turns.append(
            TurnSpan(
                turn_idx=int(sp["turn_idx"]),
                start_tok=int(sp["start_tok"]),
                end_tok=int(sp["end_tok"]),
                is_tool_turn=bool(sp.get("is_tool_turn", bool(recs))),
                tool_records=recs,
                protocol_error=bool(sp.get("protocol_error", False)),
                budget_truncated=bool(sp.get("budget_truncated", False)),
                gen_global_steps=_opt_int(sp.get("gen_global_steps")),
                min_global_steps=_opt_int(sp.get("min_global_steps")),
                max_global_steps=_opt_int(sp.get("max_global_steps")),
                state_anchor=str(sp["state_anchor"]) if sp.get("state_anchor") is not None else None,
                turn_signals={str(k): float(v) for k, v in raw_turn_signals.items()},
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
    """Classify each assistant turn m into {'hard', 'exec', 'good'} using deterministic logs.

    Priority is ``hard > exec > good``:
    - hard: protocol_error / budget_truncated span flags (even on non-tool
      turns), any ``tool_not_found`` record, or a boundary-trajectory DB
      mutation with valid non-sentinel hashes;
    - exec: ``invalid_args`` / ``http_4xx`` / ``http_500_app`` / ``error``
      records, ``is_dup_noop`` records, or a repeated ``http_404`` for the same
      ``(tool_name, args_hash)`` (the first 404 is exploratory/good unless
      ``include_first_404_as_exec_bad=True``);
    - good: everything else.
    """
    labels: dict[int, str] = {}
    is_boundary = traj.boundary_mode != "normal"
    seen_404_keys: set[tuple[str, str]] = set()

    for sp in traj.turns:
        m = sp.turn_idx
        is_hard = bool(sp.protocol_error or sp.budget_truncated)
        is_exec = False
        for rec in sp.tool_records:
            if rec.reward_type == "tool_not_found":
                is_hard = True
            if (
                is_boundary
                and rec.mutated_db
                and _is_valid_db_hash(rec.db_hash_before)
                and _is_valid_db_hash(rec.db_hash_after)
            ):
                # Every boundary-trajectory DB mutation is a contract violation;
                # sentinel/missing hashes are infra, never a real mutation.
                is_hard = True
            if rec.reward_type in {"invalid_args", "http_4xx", "http_500_app", "error"}:
                is_exec = True
            elif rec.reward_type == "http_404":
                key = (rec.tool_name, rec.args_hash)
                if key in seen_404_keys or include_first_404_as_exec_bad:
                    is_exec = True
                seen_404_keys.add(key)
            if rec.is_dup_noop:
                is_exec = True
        if is_hard:
            labels[m] = "hard"
        elif is_exec:
            labels[m] = "exec"
        else:
            labels[m] = "good"
    return labels


def _ordered_good_tool_turn_signature(
    traj: TrajectoryRecord,
    turn_classes: dict[int, str],
) -> list[tuple[bool, tuple[tuple[str, str], ...]]]:
    """Return ordered ``(is_good_tool, call_signature)`` entries for A1 prefix matching."""
    out: list[tuple[bool, tuple[tuple[str, str], ...]]] = []
    for sp in sorted(traj.turns, key=lambda s: int(s.turn_idx)):
        cls = turn_classes.get(sp.turn_idx, "good")
        calls = tuple((str(r.tool_name), str(r.args_hash)) for r in sp.tool_records)
        is_gt = (cls == "good") and bool(sp.is_tool_turn) and bool(calls)
        out.append((is_gt, calls))
    return out


def compute_group_centered_advantages(
    trajs: list[TrajectoryRecord],
    *,
    dedup_by_uid_traj: bool = True,
    boundary_adv_weight: float = 1.0,
) -> tuple[list[TrajectoryRecord], list[torch.Tensor], dict[str, float]]:
    """Simple, explainable Dr.GRPO/DAPO-style terminal group-centered advantage.

    A_i = R_i - mean_group(R) broadcast to assistant response tokens
    (response_mask == 1); observation tokens are identically 0. Degenerate
    groups (zero terminal variance) are dropped, matching filter_groups.metric
    = "r_task".  Infra-5xx trajectories are excluded.
    """
    torch = _require_torch()
    if not math.isfinite(float(boundary_adv_weight)) or not (0.0 <= float(boundary_adv_weight) <= 1.0):
        raise ValueError(
            f"invalid boundary_adv_weight={boundary_adv_weight!r}; expected finite value in [0.0, 1.0]"
        )
    by_prompt: dict[str, list[TrajectoryRecord]] = {}
    num_5xx = 0
    deduped = 0
    all_valid_resp_toks = 0
    seen: set[tuple[str, str]] = set()
    for tr in trajs:
        if tr.is_infra_5xx:
            num_5xx += 1
            continue
        all_valid_resp_toks += sum(1 for x in tr.response_mask if x)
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
    small_groups = 0
    zero_var_groups = 0
    total_groups_normal = 0
    kept_groups_normal = 0
    total_groups_boundary = 0
    kept_groups_boundary = 0
    total_subclass = {"tool_missing": 0, "state_deficient": 0, "param_missing": 0}
    kept_subclass = {"tool_missing": 0, "state_deficient": 0, "param_missing": 0}

    hard_turn_count = 0
    exec_turn_count = 0
    good_turn_count = 0
    protocol_turn_count = 0
    budget_turn_count = 0
    hard_turn_toks = 0
    exec_turn_toks = 0
    proto_turn_toks = 0
    budget_turn_toks = 0
    total_turn_resp_toks = 0

    valid_resp_toks = 0
    final_sq_sum = 0.0
    terminal_sq_sum = 0.0
    a_token_sum = 0.0
    final_nonzero_count = 0
    group_adv_mass_sum = 0.0

    for pid, grp in by_prompt.items():
        modes = {tr.boundary_mode for tr in grp}
        if len(modes) > 1:
            raise ValueError(
                f"gate5b fail-closed: mixed boundary_mode within prompt_id={pid!r}: {sorted(modes)}"
            )
        group_mode = grp[0].boundary_mode if grp else "normal"
        if group_mode == "normal":
            total_groups_normal += 1
        else:
            total_groups_boundary += 1
            if group_mode in total_subclass:
                total_subclass[group_mode] += 1
        if len(grp) < 2:
            small_groups += 1
            continue

        # Turn composition is counted over the same non-infra, non-singleton
        # group pool that TACA reports (including zero-variance groups that
        # group_centered will drop), using an independent response-token
        # denominator so the ratio stays meaningful even when kept_groups=0.
        for tr in grp:
            resp_m = torch.tensor(tr.response_mask, dtype=torch.bool)
            total_turn_resp_toks += int(resp_m.sum().item())
            t_cls = classify_turns(tr)
            for sp in tr.turns:
                cls = t_cls.get(sp.turn_idx, "good")
                s, e = max(0, int(sp.start_tok)), min(tr.response_len, int(sp.end_tok))
                span_m = torch.zeros(tr.response_len, dtype=torch.bool)
                if e > s:
                    span_m[s:e] = True
                span_m &= resp_m
                span_tok_count = int(span_m.sum().item())
                if sp.protocol_error:
                    protocol_turn_count += 1
                    proto_turn_toks += span_tok_count
                if sp.budget_truncated:
                    budget_turn_count += 1
                    budget_turn_toks += span_tok_count
                if cls == "hard":
                    hard_turn_count += 1
                    hard_turn_toks += span_tok_count
                elif cls == "exec":
                    exec_turn_count += 1
                    exec_turn_toks += span_tok_count
                else:
                    good_turn_count += 1

        r_vals = [tr.r_task for tr in grp]
        mean_r = sum(r_vals) / len(r_vals)
        var = sum((r - mean_r) ** 2 for r in r_vals) / len(r_vals)
        if var <= 1e-12:
            zero_var_groups += 1
            continue
        kept_groups += 1
        if group_mode == "normal":
            kept_groups_normal += 1
        else:
            kept_groups_boundary += 1
            if group_mode in kept_subclass:
                kept_subclass[group_mode] += 1
        for tr in grp:
            mask = torch.tensor(tr.response_mask, dtype=torch.bool)
            adv = torch.zeros(tr.response_len, dtype=torch.float32)
            a_term = float(tr.r_task - mean_r)
            if group_mode != "normal":
                a_term = a_term * float(boundary_adv_weight)
            adv[mask] = a_term
            kept_trajs.append(tr)
            kept_advs.append(adv)
            n_resp = int(mask.sum().item())
            valid_resp_toks += n_resp
            final_sq_sum += float((adv[mask] ** 2).sum().item())
            terminal_sq_sum += a_term * a_term * n_resp
            a_token_sum += a_term * n_resp
            final_nonzero_count += int((adv[mask].abs() > 0.0).sum().item())
            group_adv_mass_sum += float(adv[mask].sum().item())

    denom_toks = max(valid_resp_toks, 1)
    turn_denom = max(total_turn_resp_toks, 1)
    adv_final_sq_mean = final_sq_sum / denom_toks
    adv_terminal_sq_mean = terminal_sq_sum / denom_toks
    adv_var_ratio = (
        adv_final_sq_mean / adv_terminal_sq_mean if adv_terminal_sq_mean > 1e-12 else 0.0
    )
    metrics = {
        "advantage_mode": "group_centered",
        "gvpo_taca_invoked": 0.0,
        "total_groups": float(total_groups),
        "kept_groups": float(kept_groups),
        "small_groups": float(small_groups),
        "zero_var_groups": float(zero_var_groups),
        "zero_var_groups_with_signal": 0.0,
        "dropped_zero_var_groups": float(zero_var_groups),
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
        "hard_turn_count": float(hard_turn_count),
        "exec_turn_count": float(exec_turn_count),
        "good_turn_count": float(good_turn_count),
        "protocol_turn_count": float(protocol_turn_count),
        "budget_turn_count": float(budget_turn_count),
        "hard_turn_tok_ratio": hard_turn_toks / turn_denom,
        "exec_turn_tok_ratio": exec_turn_toks / turn_denom,
        "proto_turn_tok_ratio": proto_turn_toks / turn_denom,
        "budget_turn_tok_ratio": budget_turn_toks / turn_denom,
        "mean_group_A_token": a_token_sum / denom_toks,
        "net_group_adv_mass": group_adv_mass_sum / max(kept_groups, 1),
        "net_group_adv_mass_total": float(group_adv_mass_sum),
        "adv_final_sq_mean": float(adv_final_sq_mean),
        "adv_terminal_sq_mean": float(adv_terminal_sq_mean),
        "adv_var_ratio": float(adv_var_ratio),
        "adv_nonzero_frac": final_nonzero_count / denom_toks,
        "adv_nonzero_frac_all_tokens": final_nonzero_count / max(all_valid_resp_toks, 1),
    }
    return kept_trajs, kept_advs, metrics


def compute_gvpo_taca_advantages(
    trajs: list[TrajectoryRecord],
    *,
    b_exec: float = 0.20,
    b_exec_enabled: bool = True,
    c_hard: float = 0.25,
    b_max: float = 0.0,
    a_clip: float = 2.5,
    include_first_404: bool = False,
    dedup_by_uid_traj: bool = True,
    match_protect_alpha: float = 0.0,
    match_protect_min_k: int = 2,
    match_protect_redistrib_cap: float = 0.0,
    boundary_adv_weight: float = 1.0,
) -> tuple[list[TrajectoryRecord], list[torch.Tensor], dict[str, float]]:
    """Compute token-level advantages per the locked GVPO-TACA contract.

    Per-token raw advantage (``A_term = r_task - mean_group``, no std divisor):
    - good: ``A_term``;
    - exec: ``0.0`` if ``A_term > 0`` else ``(1 + b_exec) * A_term`` when
      ``b_exec_enabled`` (otherwise unchanged good behavior);
    - hard: ``min(0, A_term) - c_hard`` (always <= -c_hard).

    Projection ``b_x_z``:
    - ``bar_A_good_tool`` is the mean of ``raw_adv`` over ``good_tool = tool_m
      & ~bad_tok_m`` tokens only (0.0 when empty);
    - ``b_x_z = 0.0`` on Track B (boundary) groups, else
      ``clamp(-bar_A_good_tool, 0.0, b_max)``;
    - ``bad_tok_m`` tokens (all assistant tokens of hard turns plus, when
      ``b_exec_enabled``, exec turns) never receive ``b_x_z`` and are clamped to
      ``[-a_clip, 0.0]``;
    - ``good_tool`` tokens on ``A_term > 0`` trajectories receive
      ``(raw_adv + b_x_z).clamp(-a_clip, a_clip)``; on ``A_term <= 0``
      trajectories they are clamped to ``[-a_clip, 0.0]`` (no sign flip);
    - other response tokens (non-tool, non-bad) are clamped to
      ``[-a_clip, a_clip]``; observation tokens are identically 0.

    Zero-terminal-variance groups are NOT skipped here (unlike the Dr.GRPO
    ``compute_group_centered_advantages`` baseline): they yield zero good/exec
    advantage and retain hard-turn ``-c_hard`` signal for optional turn-aware
    group filtering.  Mixed ``boundary_mode`` inside one ``prompt_id`` group
    fails closed with ``ValueError``.

    Returns ``(kept_trajs, adv_tensors, metrics)``.
    """
    torch = _require_torch()
    if isinstance(match_protect_redistrib_cap, bool):
        raise ValueError(
            "invalid GVPO-TACA parameter: "
            f"match_protect_redistrib_cap={match_protect_redistrib_cap}"
        )
    for _name, _val in (
        ("b_exec", b_exec),
        ("c_hard", c_hard),
        ("b_max", b_max),
        ("a_clip", a_clip),
        ("match_protect_alpha", match_protect_alpha),
        ("match_protect_redistrib_cap", match_protect_redistrib_cap),
        ("boundary_adv_weight", boundary_adv_weight),
    ):
        if not math.isfinite(float(_val)):
            raise ValueError(f"invalid GVPO-TACA parameter: {_name}={_val}")
    if (
        b_exec < 0
        or c_hard < 0
        or b_max < 0
        or a_clip <= 0
        or not (0.0 <= float(match_protect_alpha) <= 0.85)
        or not (0.0 <= float(match_protect_redistrib_cap) <= 2.0)
        or not (0.0 <= float(boundary_adv_weight) <= 1.0)
    ):
        raise ValueError(
            f"invalid GVPO-TACA parameters: b_exec={b_exec}, c_hard={c_hard}, b_max={b_max}, "
            f"a_clip={a_clip}, match_protect_alpha={match_protect_alpha}, "
            f"match_protect_redistrib_cap={match_protect_redistrib_cap}, "
            f"boundary_adv_weight={boundary_adv_weight}"
        )
    if (
        isinstance(match_protect_min_k, bool)
        or not isinstance(match_protect_min_k, int)
        or match_protect_min_k < 1
    ):
        raise ValueError(f"invalid GVPO-TACA parameter: match_protect_min_k={match_protect_min_k}")

    by_prompt: dict[str, list[TrajectoryRecord]] = {}
    num_5xx = 0
    deduped = 0
    all_valid_resp_toks = 0
    seen_uids: set[tuple[str, str]] = set()
    for tr in trajs:
        if tr.is_infra_5xx:
            num_5xx += 1
            continue
        all_valid_resp_toks += sum(1 for x in tr.response_mask if x)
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
    small_groups = 0
    zero_var_groups = 0
    zero_var_groups_with_signal = 0
    total_groups_normal = 0
    kept_groups_normal = 0
    total_groups_boundary = 0
    kept_groups_boundary = 0
    total_subclass = {"tool_missing": 0, "state_deficient": 0, "param_missing": 0}
    kept_subclass = {"tool_missing": 0, "state_deficient": 0, "param_missing": 0}

    hard_turn_count = 0
    exec_turn_count = 0
    good_turn_count = 0
    protocol_turn_count = 0
    budget_turn_count = 0
    hard_turn_toks = 0
    exec_turn_toks = 0
    proto_turn_toks = 0
    budget_turn_toks = 0
    exec_recovered_turn_count = 0
    exec_recovered_toks = 0

    bad_turn_toks = 0
    valid_resp_toks = 0
    good_tool_tok_count = 0
    good_tool_raw_sum_all = 0.0
    tool_adv_sum = 0.0
    tool_tok_count = 0
    final_sq_sum = 0.0
    terminal_sq_sum = 0.0
    a_token_sum = 0.0
    final_nonzero_count = 0
    group_adv_mass_sum = 0.0
    b_x_z_sum = 0.0
    b_x_z_max = 0.0
    b_x_applied_groups = 0
    match_protect_applied_groups = 0
    match_protect_applied_turns = 0
    match_protect_prot_toks = 0
    match_protect_mass_saved = 0.0
    match_protect_mass_redistributed = 0.0
    match_protect_mass_cap_limited = 0.0

    for pid, grp in by_prompt.items():
        modes = {tr.boundary_mode for tr in grp}
        if len(modes) > 1:
            raise ValueError(
                f"gate5b fail-closed: mixed boundary_mode within prompt_id={pid!r}: {sorted(modes)}"
            )
        group_mode = grp[0].boundary_mode if grp else "normal"
        if group_mode == "normal":
            total_groups_normal += 1
        else:
            total_groups_boundary += 1
            if group_mode in total_subclass:
                total_subclass[group_mode] += 1
        if len(grp) < 2:
            small_groups += 1
            continue

        r_vals = [tr.r_task for tr in grp]
        mean_r = sum(r_vals) / len(r_vals)
        var_r = sum((r - mean_r) ** 2 for r in r_vals) / len(r_vals)
        is_zero_var = var_r <= 1e-12
        if is_zero_var:
            zero_var_groups += 1
        kept_groups += 1
        if group_mode == "normal":
            kept_groups_normal += 1
        else:
            kept_groups_boundary += 1
            if group_mode in kept_subclass:
                kept_subclass[group_mode] += 1

        group_turn_classes = [
            classify_turns(tr, include_first_404_as_exec_bad=include_first_404)
            for tr in grp
        ]
        match_protect_active = (
            group_mode == "normal"
            and not is_zero_var
            and float(match_protect_alpha) > 0.0
        )
        pass_indices: list[int] = []
        turn_sigs_by_idx: dict[int, list[tuple[bool, tuple[tuple[str, str], ...]]]] = {}
        if match_protect_active:
            pass_indices = [i for i, tr in enumerate(grp) if tr.r_task > 0.0]
            if len(pass_indices) >= int(match_protect_min_k) and len(pass_indices) < len(grp):
                for i, tr in enumerate(grp):
                    turn_sigs_by_idx[i] = _ordered_good_tool_turn_signature(
                        tr, group_turn_classes[i]
                    )
            else:
                match_protect_active = False

        raw_per_traj: list[torch.Tensor] = []
        bad_tok_mask_per_traj: list[torch.Tensor] = []
        grp_good_tool_raw_sum = 0.0
        grp_good_tool_tok_cnt = 0
        group_match_protected = False

        for tr_idx, tr in enumerate(grp):
            a_term = 0.0 if is_zero_var else (tr.r_task - mean_r)
            if group_mode != "normal":
                a_term = a_term * float(boundary_adv_weight)
            length = tr.response_len
            resp_m = torch.tensor(tr.response_mask, dtype=torch.bool)
            tool_m = torch.tensor(tr.tool_token_mask, dtype=torch.bool) & resp_m
            raw_adv = torch.zeros(length, dtype=torch.float32)
            bad_tok_m = torch.zeros(length, dtype=torch.bool)

            t_cls = group_turn_classes[tr_idx]
            raw_adv[resp_m] = float(a_term)
            for sp in tr.turns:
                cls = t_cls.get(sp.turn_idx, "good")
                s, e = max(0, sp.start_tok), min(length, sp.end_tok)
                span_m = torch.zeros(length, dtype=torch.bool)
                if e > s:
                    span_m[s:e] = True
                span_m &= resp_m
                span_tok_count = int(span_m.sum().item())
                if sp.protocol_error:
                    protocol_turn_count += 1
                    proto_turn_toks += span_tok_count
                if sp.budget_truncated:
                    budget_turn_count += 1
                    budget_turn_toks += span_tok_count
                if cls == "exec":
                    exec_turn_count += 1
                    exec_turn_toks += span_tok_count
                    if a_term > 0.0:
                        exec_recovered_turn_count += 1
                        exec_recovered_toks += span_tok_count
                    if b_exec_enabled:
                        bad_tok_m |= span_m
                        if a_term > 0.0:
                            raw_adv[span_m] = 0.0
                        else:
                            raw_adv[span_m] = (1.0 + b_exec) * a_term
                    # else: exec turns treated exactly like good turns (ablation).
                elif cls == "hard":
                    hard_turn_count += 1
                    hard_turn_toks += span_tok_count
                    if float(c_hard) > 0.0:
                        bad_tok_m |= span_m
                        raw_adv[span_m] = min(0.0, a_term) - c_hard
                else:
                    good_turn_count += 1

            if match_protect_active and a_term < 0.0:
                fail_sig = turn_sigs_by_idx[tr_idx]
                best_len = 0
                for p_idx in pass_indices:
                    pass_sig = turn_sigs_by_idx[p_idx]
                    limit = min(len(fail_sig), len(pass_sig))
                    common_len = 0
                    while common_len < limit:
                        f_gt, f_calls = fail_sig[common_len]
                        p_gt, p_calls = pass_sig[common_len]
                        if not (f_gt and p_gt and f_calls == p_calls):
                            break
                        common_len += 1
                    if common_len > best_len:
                        best_len = common_len
                if best_len > 0:
                    ordered_turns = sorted(tr.turns, key=lambda s: int(s.turn_idx))
                    protected_m = torch.zeros(length, dtype=torch.bool)
                    for j in range(best_len):
                        sp = ordered_turns[j]
                        s, e = max(0, sp.start_tok), min(length, sp.end_tok)
                        if e > s:
                            span_m = torch.zeros(length, dtype=torch.bool)
                            span_m[s:e] = True
                            span_m &= resp_m
                            protected_m |= span_m
                    protected_toks_this = int(protected_m.sum().item())
                    if protected_toks_this > 0:
                        desired_save = (
                            float(match_protect_alpha) * abs(float(a_term)) * float(protected_toks_this)
                        )
                        if float(match_protect_redistrib_cap) <= 0.0:
                            raw_adv[protected_m] = (1.0 - float(match_protect_alpha)) * float(a_term)
                            group_match_protected = True
                            match_protect_applied_turns += best_len
                            match_protect_prot_toks += protected_toks_this
                            match_protect_mass_saved += desired_save
                        else:
                            unprot_m = resp_m & (~protected_m)
                            fault_m = torch.zeros(length, dtype=torch.bool)
                            for j in range(best_len, len(ordered_turns)):
                                sp = ordered_turns[j]
                                cls_j = t_cls.get(sp.turn_idx, "good")
                                if j == best_len or bool(sp.is_tool_turn) or cls_j != "good":
                                    s, e = max(0, sp.start_tok), min(length, sp.end_tok)
                                    if e > s:
                                        fault_m[s:e] = True
                            fault_m &= unprot_m
                            if not bool(fault_m.any().item()):
                                fault_m = unprot_m
                            per_tok_cap = (
                                float(match_protect_alpha)
                                * float(match_protect_redistrib_cap)
                                * abs(float(a_term))
                            )
                            headroom = (raw_adv[fault_m] + float(a_clip)).clamp(min=0.0)
                            max_drop_vec = headroom.clamp(max=per_tok_cap)
                            fault_capacity = float(max_drop_vec.sum().item())
                            if fault_capacity > 1e-12 and desired_save > 1e-12:
                                xfer_scale = min(1.0, desired_save / fault_capacity)
                                drop_vec = max_drop_vec * xfer_scale
                                xfer_mass = float(drop_vec.sum().item())
                                raw_adv[fault_m] = raw_adv[fault_m] - drop_vec
                                raw_adv[protected_m] = float(a_term) + (
                                    xfer_mass / float(protected_toks_this)
                                )
                                group_match_protected = True
                                match_protect_applied_turns += best_len
                                match_protect_prot_toks += protected_toks_this
                                match_protect_mass_saved += xfer_mass
                                match_protect_mass_redistributed += xfer_mass
                                match_protect_mass_cap_limited += max(0.0, desired_save - xfer_mass)
                            else:
                                match_protect_mass_cap_limited += desired_save

            good_tool_pre = tool_m & (~bad_tok_m)
            grp_good_tool_raw_sum += float(raw_adv[good_tool_pre].sum().item())
            grp_good_tool_tok_cnt += int(good_tool_pre.sum().item())
            n_resp = int(resp_m.sum().item())
            terminal_sq_sum += float(a_term * a_term) * n_resp
            a_token_sum += float(a_term) * n_resp

            raw_per_traj.append(raw_adv)
            bad_tok_mask_per_traj.append(bad_tok_m)

        if group_match_protected:
            match_protect_applied_groups += 1

        if grp_good_tool_tok_cnt > 0:
            bar_a_good_tool_grp = grp_good_tool_raw_sum / grp_good_tool_tok_cnt
        else:
            bar_a_good_tool_grp = 0.0
        good_tool_raw_sum_all += grp_good_tool_raw_sum
        good_tool_tok_count += grp_good_tool_tok_cnt

        if group_mode != "normal":
            # Track B boundary groups never receive the TACA projection.
            b_x_z = 0.0
        else:
            b_x_z = min(max(-bar_a_good_tool_grp, 0.0), float(b_max))
        if not math.isfinite(b_x_z):
            raise ValueError(f"non-finite b_x_z for prompt_id={pid!r}: {b_x_z}")
        b_x_z_sum += b_x_z
        if b_x_z > b_x_z_max:
            b_x_z_max = b_x_z
        if b_x_z > 0.0:
            b_x_applied_groups += 1

        grp_final_mass = 0.0
        grp_has_signal = False
        for tr, raw_adv, bad_tok_m in zip(grp, raw_per_traj, bad_tok_mask_per_traj, strict=True):
            a_term = 0.0 if is_zero_var else (tr.r_task - mean_r)
            if group_mode != "normal":
                a_term = a_term * float(boundary_adv_weight)
            length = tr.response_len
            resp_m = torch.tensor(tr.response_mask, dtype=torch.bool)
            tool_m = torch.tensor(tr.tool_token_mask, dtype=torch.bool) & resp_m
            final_adv = torch.zeros(length, dtype=torch.float32)

            bad_m = bad_tok_m & resp_m
            good_tool = tool_m & (~bad_m)
            non_tool_good = resp_m & (~tool_m) & (~bad_m)

            if bool(bad_m.any().item()):
                final_adv[bad_m] = raw_adv[bad_m].clamp(-a_clip, 0.0)
            if bool(good_tool.any().item()):
                if a_term > 0.0:
                    final_adv[good_tool] = (raw_adv[good_tool] + b_x_z).clamp(-a_clip, a_clip)
                else:
                    final_adv[good_tool] = raw_adv[good_tool].clamp(-a_clip, 0.0)
            if bool(non_tool_good.any().item()):
                final_adv[non_tool_good] = raw_adv[non_tool_good].clamp(-a_clip, a_clip)
            final_adv[~resp_m] = 0.0

            if not bool(torch.isfinite(final_adv).all().item()):
                raise ValueError(f"non-finite advantage for {tr.prompt_id}/{tr.traj_id}")
            if bool((final_adv[bad_m] > 0.0).any().item()):
                raise ValueError(
                    f"gate5b invariant violation: bad token advantage > 0 for {tr.prompt_id}/{tr.traj_id}"
                )
            if a_term <= 0.0 and bool((final_adv[resp_m] > 0.0).any().item()):
                raise ValueError(
                    f"gate5b invariant violation: non-success trajectory positive for {tr.prompt_id}/{tr.traj_id}"
                )

            kept_trajs.append(tr)
            kept_advs.append(final_adv)
            bad_turn_toks += int(bad_m.sum().item())
            valid_resp_toks += int(resp_m.sum().item())
            tool_adv_sum += float(final_adv[tool_m].sum().item())
            tool_tok_count += int(tool_m.sum().item())
            final_sq_sum += float((final_adv[resp_m] ** 2).sum().item())
            resp_nonzero = int((final_adv[resp_m].abs() > 0.0).sum().item())
            final_nonzero_count += resp_nonzero
            if resp_nonzero > 0:
                grp_has_signal = True
            grp_final_mass += float(final_adv[resp_m].sum().item())

        group_adv_mass_sum += grp_final_mass
        if is_zero_var and grp_has_signal:
            zero_var_groups_with_signal += 1

    assert total_groups == total_groups_normal + total_groups_boundary
    assert kept_groups == kept_groups_normal + kept_groups_boundary
    denom_toks = max(valid_resp_toks, 1)
    adv_final_sq_mean = final_sq_sum / denom_toks
    adv_terminal_sq_mean = terminal_sq_sum / denom_toks
    adv_var_ratio = (
        adv_final_sq_mean / adv_terminal_sq_mean if adv_terminal_sq_mean > 1e-12 else 0.0
    )
    metrics = {
        "advantage_mode": "gvpo_taca",
        "gvpo_taca_invoked": 1.0,
        "total_groups": float(total_groups),
        "kept_groups": float(kept_groups),
        "small_groups": float(small_groups),
        "zero_var_groups": float(zero_var_groups),
        "zero_var_groups_with_signal": float(zero_var_groups_with_signal),
        "dropped_zero_var_groups": 0.0,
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
        "hard_turn_count": float(hard_turn_count),
        "exec_turn_count": float(exec_turn_count),
        "good_turn_count": float(good_turn_count),
        "protocol_turn_count": float(protocol_turn_count),
        "budget_turn_count": float(budget_turn_count),
        "hard_turn_tok_ratio": hard_turn_toks / denom_toks,
        "exec_turn_tok_ratio": exec_turn_toks / denom_toks,
        "proto_turn_tok_ratio": proto_turn_toks / denom_toks,
        "budget_turn_tok_ratio": budget_turn_toks / denom_toks,
        "bad_turn_tok_ratio": bad_turn_toks / denom_toks,
        "exec_recovered_turn_ratio": exec_recovered_turn_count / max(exec_turn_count, 1),
        "exec_recovered_tok_ratio": exec_recovered_toks / max(exec_turn_toks, 1),
        "good_tool_tok_count": float(good_tool_tok_count),
        "taca_b_x_z_mean": b_x_z_sum / max(kept_groups, 1),
        "taca_b_x_z_max": float(b_x_z_max),
        "b_x_applied_groups": float(b_x_applied_groups),
        "bar_A_good_tool": good_tool_raw_sum_all / max(good_tool_tok_count, 1),
        "bar_A_tool": tool_adv_sum / max(tool_tok_count, 1),
        "mean_group_A_token": a_token_sum / denom_toks,
        "net_group_adv_mass": group_adv_mass_sum / max(kept_groups, 1),
        "net_group_adv_mass_total": float(group_adv_mass_sum),
        "adv_final_sq_mean": float(adv_final_sq_mean),
        "adv_terminal_sq_mean": float(adv_terminal_sq_mean),
        "adv_var_ratio": float(adv_var_ratio),
        "adv_nonzero_frac": final_nonzero_count / denom_toks,
        "adv_nonzero_frac_all_tokens": final_nonzero_count / max(all_valid_resp_toks, 1),
        "match_protect_applied_groups": float(match_protect_applied_groups),
        "match_protect_applied_turns": float(match_protect_applied_turns),
        "match_protect_tok_ratio": float(match_protect_prot_toks / denom_toks),
        "match_protect_mass_saved": float(match_protect_mass_saved),
        "match_protect_mass_redistributed": float(match_protect_mass_redistributed),
        "match_protect_mass_cap_limited": float(match_protect_mass_cap_limited),
        "b_exec_enabled": 1.0 if b_exec_enabled else 0.0,
        "b_exec": float(b_exec),
        "c_hard": float(c_hard),
        "b_max": float(b_max),
        "a_clip": float(a_clip),
        "boundary_adv_weight": float(boundary_adv_weight),
        "match_protect_alpha": float(match_protect_alpha),
        "match_protect_min_k": float(match_protect_min_k),
        "match_protect_redistrib_cap": float(match_protect_redistrib_cap),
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
    torch = _require_torch()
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
        advantage_mode = str(_cfg("advantage_mode", "gvpo_taca") or "gvpo_taca").strip().lower()
        if advantage_mode == "gvpo_taca":
            kept, adv_list, _ = compute_gvpo_taca_advantages(
                records,
                b_exec=float(_cfg("b_exec", 0.20)),
                b_exec_enabled=bool(_cfg("b_exec_enabled", True)),
                c_hard=float(_cfg("c_hard", 0.25)),
                b_max=float(_cfg("b_max", 0.0)),
                a_clip=float(_cfg("a_clip", 2.5)),
                include_first_404=bool(_cfg("include_first_404", False)),
                match_protect_alpha=float(_cfg("match_protect_alpha", 0.0)),
                match_protect_min_k=int(_cfg("match_protect_min_k", 2)),
                match_protect_redistrib_cap=float(_cfg("match_protect_redistrib_cap", 0.0)),
                boundary_adv_weight=float(_cfg("boundary_adv_weight", 1.0)),
            )
        elif advantage_mode == "group_centered":
            kept, adv_list, _ = compute_group_centered_advantages(
                records,
                boundary_adv_weight=float(_cfg("boundary_adv_weight", 1.0)),
            )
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
