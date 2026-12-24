"""GVPO turn-level credit reweighting (`gvpo_turn_drgrpo`) incl. TACA v3 (M1-M6).

Honest positioning: this module implements two turn-level credit schemes on
top of Dr.GRPO terminal group centering (``gamma = 1.0``, no std normalization),
neither of which is the full paper TACA (no Decision Contrast / Supervised
Replay, not a full turn-level MDP):
1. Legacy TACA-v1/v2 (``taca_v3_strength=0.0``): deterministic hard/exec/
   protocol/budget turn reweighting (``c_hard=0.25``, ``b_exec_enabled=True``),
   optional bounded ``b_x_z`` tool-token projection (default ``b_max=0.0``),
   and optional A1/A3c/P1-Fixed match protection.
2. TACA v3 (``taca_v3_strength>0.0``, mutually exclusive with legacy v1/v2
   penalties and match protection): K=8 intra-group causal write-history DAG
   ``H(m)`` (M6 ``valid_mutated`` HTTP 2xx lock), hierarchical Bayesian edge
   contrast (``kappa=2.0``), M1 reachable early-stop/protocol lock, M2
   post-write non-mutating read credit stripping, pass-trajectory recovered
   error guard (``cls in ("hard", "exec")`` -> ``pass_recovered_err`` with
   ``hi_m=1.0``), M3 exact box-constrained water-filling + fp32 conserved
   painting (zero sign flips, ``a_clip`` invariant), and M5 orthogonal
   zero-variance normal-all-fail fault budget (``zv_fault_budget_ratio``).

Shared invariants:
- zero positive process reward: positive advantage comes only from terminal
  success (``A_term > 0``); failed trajectories never receive a positive token;
- observation tokens (``response_mask == 0``) are identically 0;
- infra-5xx trajectories are excluded before group statistics;
- Track B (boundary) groups are untouched by TACA v3 / ``b_x_z`` / ``zv``.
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
    proto_fault_start_tok: int | None = None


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
                "proto_fault_start_tok": getattr(sp, "proto_fault_start_tok", None),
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
                proto_fault_start_tok=_opt_int(sp.get("proto_fault_start_tok")),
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


_DIRTY_WRITE_REWARD_TYPES = frozenset(
    {
        "tool_not_found",
        "invalid_args",
        "http_4xx",
        "http_500_app",
        "http_5xx",
        "error",
    }
)

# TACA v3 fixed internal constants (not exposed as new config keys).
_TACA_V3_KAPPA = 2.0
_TACA_V3_W_MIN = 0.15
_TACA_V3_R_MAX = 1.5
_TACA_V3_FAULT_BONUS = 0.60
_TACA_V3_ZV_C_ZV = 0.15


def _valid_mutated_record(rec: ToolCallRecord) -> bool:
    """Return True only for a real, successful DB mutation (M6 write lock).

    AWM runtime successful writes are recorded as ``reward_type ==
    "tool_call_ok"`` with HTTP 200.  Dirty/non-2xx mutations (for example
    ``http_500_app`` records whose DB hash happened to change) must never enter
    the causal state key ``H(m)``.  Legacy synthetic fixtures may use the
    dataclass default ``"ok"``.
    """
    if not isinstance(rec, ToolCallRecord):
        return False
    if not rec.mutated_db:
        return False
    if not (_is_valid_db_hash(rec.db_hash_before) and _is_valid_db_hash(rec.db_hash_after)):
        return False
    rtype = str(rec.reward_type or "").strip().lower()
    if (
        rtype in _DIRTY_WRITE_REWARD_TYPES
        or rtype.startswith("http_")
        or rtype.startswith("override")
        or rtype.startswith("infra")
    ):
        return False
    status = rec.http_status
    if status is not None:
        if isinstance(status, bool):
            return False
        try:
            status_int = int(status)
        except (TypeError, ValueError):
            return False
        if status_int < 200 or status_int >= 300:
            return False
    # AWM runtime success write reward_type is tool_call_ok; accept legacy "ok".
    if rtype not in ("tool_call_ok", "ok"):
        return False
    return True


def _is_valid_write_turn(recs: list[ToolCallRecord] | tuple[ToolCallRecord, ...]) -> bool:
    return any(_valid_mutated_record(r) for r in recs)


def _extract_taca_v3_turn_features(
    tr: TrajectoryRecord,
    labels: dict[int, str],
) -> list[dict[str, Any]]:
    """Per-turn causal features with H(m) built from M6-locked valid writes."""
    ordered = sorted(tr.turns, key=lambda s: int(s.turn_idx))
    write_hist: list[tuple[str, str]] = []
    seen_sa: set[tuple[Any, ...]] = set()
    feats: list[dict[str, Any]] = []
    for sp in ordered:
        recs = list(sp.tool_records or [])
        calls = tuple((str(r.tool_name), str(r.args_hash)) for r in recs)
        h_before = tuple(write_hist)
        valid_write_calls = [
            (str(r.tool_name), str(r.args_hash)) for r in recs if _valid_mutated_record(r)
        ]
        mutated = bool(valid_write_calls)
        is_tool = bool(sp.is_tool_turn) and bool(calls)
        s = max(0, int(sp.start_tok))
        e = min(tr.response_len, int(sp.end_tok))
        tokens = sum(1 for x in tr.response_mask[s:e] if x) if e > s else 0
        has_proto = bool(sp.protocol_error)
        has_trunc = bool(sp.budget_truncated)
        has_tnf = any(
            str(r.reward_type or "").strip().lower() == "tool_not_found" for r in recs
        )
        has_dup_noop = any(bool(r.is_dup_noop) for r in recs)
        has_exec_err = any(
            str(r.reward_type or "").strip().lower()
            in {"invalid_args", "http_4xx", "http_500_app", "error"}
            for r in recs
        )
        sa_key = (h_before, calls) if is_tool else None
        is_repeat_h = bool(is_tool and sa_key in seen_sa)
        if is_tool:
            seen_sa.add(sa_key)
        feats.append(
            {
                "turn_idx": int(sp.turn_idx),
                "start_tok": s,
                "end_tok": e,
                "tokens": tokens,
                "cls": labels.get(sp.turn_idx, "good"),
                "is_tool_turn": bool(sp.is_tool_turn),
                "has_calls": bool(calls),
                "calls": calls,
                "h_before": h_before,
                "mutated": mutated,
                "has_proto": has_proto,
                "has_trunc": has_trunc,
                "has_tnf": has_tnf,
                "has_dup_noop": has_dup_noop,
                "has_exec_err": has_exec_err,
                "is_repeat_h": is_repeat_h,
            }
        )
        if valid_write_calls:
            write_hist.extend(valid_write_calls)
    return feats


def _solve_conserved_multipliers(
    lengths: list[int],
    scores: list[float],
    lows: list[float],
    highs: list[float],
) -> list[float]:
    """Exact fp64 piecewise-linear solver for box-constrained water-filling.

    Finds positive lambda with ``sum_m L_m * clip(lambda * u_m, l_m, U_m) ==
    sum_m L_m``.  O(M log M), deterministic and independent of torch dtype.
    """
    n = len(lengths)
    target = float(sum(lengths))
    if n == 0 or target <= 0.0:
        return [1.0] * n
    for i in range(n):
        if (
            not math.isfinite(float(lows[i]))
            or not math.isfinite(float(highs[i]))
            or not math.isfinite(float(scores[i]))
            or lows[i] > highs[i] + 1e-12
        ):
            raise ValueError(
                f"invalid TACA v3 water-filling inputs at turn {i}: "
                f"lo={lows[i]!r}, hi={highs[i]!r}, score={scores[i]!r}"
            )
    lo_sum = sum(l * lo for l, lo in zip(lengths, lows))
    hi_sum = sum(l * hi for l, hi in zip(lengths, highs))
    if target <= lo_sum + 1e-12:
        return [float(x) for x in lows]
    if target >= hi_sum - 1e-12:
        return [float(x) for x in highs]
    u = [max(float(s), 1e-12) for s in scores]

    def eval_f(lam: float) -> float:
        tot = 0.0
        for l, um, lo, hi in zip(lengths, u, lows, highs):
            w = lam * um
            if w < lo:
                w = lo
            elif w > hi:
                w = hi
            tot += l * w
        return tot

    bps = sorted({0.0} | {lo / um for lo, um in zip(lows, u)} | {hi / um for hi, um in zip(highs, u)})
    lam_star = 1.0
    found = False
    prev_bp = bps[0]
    prev_val = eval_f(prev_bp)
    for bp in bps[1:]:
        cur_val = eval_f(bp)
        if prev_val - 1e-12 <= target <= cur_val + 1e-12:
            if abs(cur_val - prev_val) <= 1e-15:
                lam_star = 0.5 * (prev_bp + bp)
            else:
                frac = (target - prev_val) / (cur_val - prev_val)
                lam_star = prev_bp + frac * (bp - prev_bp)
            found = True
            break
        prev_bp = bp
        prev_val = cur_val
    if not found:
        lam_star = bps[-1]
    # Final clamp guarantees the returned weights stay in [lo, hi].
    out = []
    for um, lo, hi in zip(u, lows, highs):
        out.append(min(max(lam_star * um, float(lo)), float(hi)))
    return out


def _nextafter_f32(value: float, toward_positive_inf: bool) -> float:
    torch = _require_torch()
    cur = torch.tensor([float(value)], dtype=torch.float32)
    direction = torch.tensor([math.inf if toward_positive_inf else -math.inf], dtype=torch.float32)
    return float(torch.nextafter(cur, direction).item())


def _paint_fp32_conserved_exact(
    tr: TrajectoryRecord,
    resp_m: torch.Tensor,
    feats: list[dict[str, Any]],
    ws: list[float],
    lows: list[float],
    highs: list[float],
    a_term: float,
    a_clip: float,
) -> torch.Tensor:
    """Paint TACA v3 per-turn multipliers with strict per-turn box bounds.

    M3: no global-box fallback (locked prose turns stay fixed); slice
    assignments instead of per-turn full-length masks; when the uniform
    per-turn fp32 absorption leaves |residual| > 5e-5, adjust the first r
    valid tokens of the same unlocked turn by +/-1 ULP so the full-sequence
    conservation error returns to <= 1e-6, always inside [t_lo, t_hi].
    """
    torch = _require_torch()
    length = tr.response_len
    adv = torch.zeros(length, dtype=torch.float32)
    adv[resp_m] = float(a_term)
    if not feats:
        return adv
    s_i = 1.0 if a_term > 0.0 else -1.0
    abs_a = abs(float(a_term))
    lo_tok = 0.0 if s_i > 0 else -float(a_clip)
    hi_tok = float(a_clip) if s_i > 0 else 0.0

    spans: list[list[Any]] = []  # [s, e, cnt, t_lo, t_hi, val_f32]
    for ft, w, lo_w, hi_w in zip(feats, ws, lows, highs):
        s = max(0, int(ft["start_tok"]))
        e = min(length, int(ft["end_tok"]))
        span_mask = resp_m[s:e] if e > s else None
        cnt = int(span_mask.sum().item()) if span_mask is not None else 0
        if s_i > 0:
            t_lo = max(lo_tok, float(lo_w) * abs_a)
            t_hi = min(hi_tok, float(hi_w) * abs_a)
        else:
            t_lo = max(lo_tok, -float(hi_w) * abs_a)
            t_hi = min(hi_tok, -float(lo_w) * abs_a)
        if t_lo > t_hi:
            # Degenerate float edge: keep a bounded sign-safe value.
            t_lo, t_hi = min(t_lo, t_hi), max(t_lo, t_hi)
        val = max(t_lo, min(t_hi, float(w) * float(a_term)))
        val_f32 = float(torch.tensor(val, dtype=torch.float32).item())
        spans.append([s, e, cnt, float(t_lo), float(t_hi), val_f32])

    union_mask = torch.zeros(length, dtype=torch.bool)
    for s, e, cnt, *_ in spans:
        if e > s:
            union_mask[s:e] = True
    union_mask &= resp_m
    target_sum = float(adv[union_mask].double().sum().item())
    cur_sum = sum(sp[2] * sp[5] for sp in spans)
    residual = target_sum - cur_sum
    chosen_idx = -1
    if abs(residual) > 1e-8:
        chosen_cnt = 10**9
        for idx, sp in enumerate(spans):
            _, _, cnt, t_lo, t_hi, val_f32 = sp
            if cnt <= 0 or (t_hi - t_lo) <= 1e-9:
                continue
            cap = cnt * (
                max(0.0, t_hi - val_f32) if residual > 0 else max(0.0, val_f32 - t_lo)
            )
            if cap >= abs(residual) - 1e-15 and cnt < chosen_cnt:
                chosen_idx = idx
                chosen_cnt = cnt
        if chosen_idx >= 0:
            sp = spans[chosen_idx]
            cnt = sp[2]
            new_v = max(sp[3], min(sp[4], sp[5] + residual / float(cnt)))
            sp[5] = float(torch.tensor(new_v, dtype=torch.float32).item())

    # Paint per-turn slices only (no full-length mask per turn).
    for s, e, cnt, _t_lo, _t_hi, val_f32 in spans:
        if cnt > 0 and e > s:
            seg = adv[s:e]
            seg[resp_m[s:e]] = val_f32

    if abs(residual) > 0.0 and spans:
        cur_after = float(adv[union_mask].double().sum().item())
        residual = target_sum - cur_after
        if abs(residual) > 5e-5:
            order = list(range(len(spans)))
            if chosen_idx >= 0:
                order = [chosen_idx] + [i for i in order if i != chosen_idx]
            else:
                order = sorted(order, key=lambda i: spans[i][2])
            for idx in order:
                if abs(residual) <= 1e-6:
                    break
                s, e, cnt, t_lo, t_hi, _val_f32 = spans[idx]
                if cnt <= 0 or e <= s or (t_hi - t_lo) <= 1e-9:
                    continue
                sub_mask = resp_m[s:e]
                tok_positions = torch.nonzero(sub_mask, as_tuple=False).flatten().tolist()
                for rel in tok_positions:
                    if abs(residual) <= 1e-6:
                        break
                    pos = s + int(rel)
                    cur_v = float(adv[pos].item())
                    nxt_v = _nextafter_f32(cur_v, residual > 0.0)
                    if nxt_v < t_lo - 1e-9 or nxt_v > t_hi + 1e-9:
                        continue
                    delta = nxt_v - cur_v
                    if delta == 0.0:
                        continue
                    # Keep explicit sign safety inside [0, a_clip] / [-a_clip, 0].
                    if nxt_v > 0.0 and s_i < 0:
                        continue
                    if nxt_v < 0.0 and s_i > 0:
                        continue
                    adv[pos] = nxt_v
                    residual -= delta
            # Recompute residual once against the actual tensor sum.
            residual = target_sum - float(adv[union_mask].double().sum().item())
    adv[~resp_m] = 0.0
    return adv


def _good_tool_token_mask(
    tr: TrajectoryRecord,
    labels: dict[int, str],
    tool_m: torch.Tensor,
    feats: list[dict[str, Any]] | None = None,
) -> torch.Tensor:
    """Mask of tool tokens on turns classified ``good`` (risk-audit good_tool)."""
    torch = _require_torch()
    mask = torch.zeros(tr.response_len, dtype=torch.bool)
    if feats is not None:
        for ft in feats:
            if (
                ft["is_tool_turn"]
                and ft["has_calls"]
                and ft["cls"] == "good"
                and ft["end_tok"] > ft["start_tok"]
            ):
                mask[ft["start_tok"] : ft["end_tok"]] = True
    else:
        for sp in tr.turns:
            if (
                bool(sp.is_tool_turn)
                and bool(sp.tool_records)
                and labels.get(sp.turn_idx, "good") == "good"
            ):
                s = max(0, int(sp.start_tok))
                e = min(tr.response_len, int(sp.end_tok))
                if e > s:
                    mask[s:e] = True
    return mask & tool_m


def _new_taca_v3_nm_acc() -> dict[str, float]:
    return {
        "groups": 0.0,
        "applied_groups": 0.0,
        "l1_all": 0.0,
        "l1_tool": 0.0,
        "pass_l1": 0.0,
        "fail_l1": 0.0,
        "s0_abs": 0.0,
        "s0_signed": 0.0,
        "v3_abs": 0.0,
        "v3_signed": 0.0,
        "amp_all": 0.0,
        "amp_tool": 0.0,
        "s0_sq": 0.0,
        "v3_sq": 0.0,
        "good_s0_signed": 0.0,
        "good_s0_abs": 0.0,
        "good_v3_signed": 0.0,
        "good_v3_abs": 0.0,
    }


def _add_taca_v3_nm_trajectory(
    acc: dict[str, float],
    tr: TrajectoryRecord,
    a_term: float,
    adv: torch.Tensor,
    resp_m: torch.Tensor,
    tool_m: torch.Tensor,
    good_tool_m: torch.Tensor,
) -> float:
    torch = _require_torch()
    base_val = float(torch.tensor(float(a_term), dtype=torch.float32).item())
    base_t = torch.zeros(tr.response_len, dtype=torch.float32)
    base_t[resp_m] = base_val
    diff = (adv - base_t).abs()
    d_all = float(diff[resp_m].sum().item())
    d_tool = float(diff[tool_m].sum().item())
    acc["l1_all"] += d_all
    acc["l1_tool"] += d_tool
    if tr.r_task > 0.0:
        acc["pass_l1"] += d_all
    else:
        acc["fail_l1"] += d_all
    acc["s0_abs"] += float(base_t[resp_m].abs().sum().item())
    acc["s0_signed"] += float(base_t[resp_m].sum().item())
    acc["v3_abs"] += float(adv[resp_m].abs().sum().item())
    acc["v3_signed"] += float(adv[resp_m].sum().item())
    amp = (adv.abs() - base_t.abs()).clamp(min=0.0)
    acc["amp_all"] += float(amp[resp_m].sum().item())
    acc["amp_tool"] += float(amp[tool_m].sum().item())
    acc["s0_sq"] += float((base_t[resp_m] ** 2).sum().item())
    acc["v3_sq"] += float((adv[resp_m] ** 2).sum().item())
    if bool(good_tool_m.any().item()):
        acc["good_s0_signed"] += float(base_t[good_tool_m].sum().item())
        acc["good_s0_abs"] += float(base_t[good_tool_m].abs().sum().item())
        acc["good_v3_signed"] += float(adv[good_tool_m].sum().item())
        acc["good_v3_abs"] += float(adv[good_tool_m].abs().sum().item())
    return d_all


def _finalize_taca_v3_nm_metrics(acc: dict[str, float]) -> dict[str, float]:
    s0_abs = float(acc["s0_abs"])
    denom = max(s0_abs, 1e-9)
    l1_all = float(acc["l1_all"])
    amp_all = float(acc["amp_all"])
    s0_sq = float(acc["s0_sq"])
    v3_abs = float(acc["v3_abs"])
    good_v3_abs = float(acc["good_v3_abs"])
    good_s0_abs = float(acc["good_s0_abs"])
    drift_diff_pp = 0.0
    if s0_abs > 0.0 and v3_abs > 0.0:
        drift_diff_pp = abs(
            100.0 * float(acc["v3_signed"]) / max(v3_abs, 1e-9)
            - 100.0 * float(acc["s0_signed"]) / denom
        )
    groups = int(acc["groups"])
    applied = int(acc["applied_groups"])
    return {
        "taca_v3_nm_groups": float(groups),
        "taca_v3_nm_applied_groups": float(applied),
        "taca_v3_nm_cov_ratio": (applied / groups) if groups > 0 else 0.0,
        "taca_v3_nm_moved_ratio": (0.5 * l1_all / denom) if s0_abs > 0.0 else 0.0,
        "taca_v3_nm_pass_moved_ratio": (0.5 * float(acc["pass_l1"]) / denom) if s0_abs > 0.0 else 0.0,
        "taca_v3_nm_fail_moved_ratio": (0.5 * float(acc["fail_l1"]) / denom) if s0_abs > 0.0 else 0.0,
        "taca_v3_nm_tool_l1_share": (float(acc["l1_tool"]) / l1_all) if l1_all > 0.0 else 0.0,
        "taca_v3_nm_tool_amp_share": (float(acc["amp_tool"]) / amp_all) if amp_all > 0.0 else 0.0,
        "taca_v3_nm_good_tool_bias": (float(acc["good_v3_signed"]) / good_v3_abs) if good_v3_abs > 0.0 else 0.0,
        "taca_v3_nm_good_tool_s0_bias": (float(acc["good_s0_signed"]) / good_s0_abs) if good_s0_abs > 0.0 else 0.0,
        "taca_v3_nm_l2_var_ratio": (float(acc["v3_sq"]) / s0_sq) if s0_sq > 0.0 else 0.0,
        "taca_v3_nm_drift_diff_pp": float(drift_diff_pp),
        "taca_v3_nm_s0_abs_mass": s0_abs,
        "taca_v3_nm_s0_signed_mass": float(acc["s0_signed"]),
        "taca_v3_nm_v3_abs_mass": v3_abs,
        "taca_v3_nm_v3_signed_mass": float(acc["v3_signed"]),
        "taca_v3_nm_l1_abs_delta": l1_all,
        "taca_v3_nm_l1_tool_delta": float(acc["l1_tool"]),
    }


def _compute_taca_v3_group(
    grp: list[TrajectoryRecord],
    mean_r: float,
    *,
    strength: float,
    text_weight: float,
    a_clip: float,
    include_first_404: bool = False,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Closed TACA v3 group computation for normal mixed (non-zero-var) groups."""
    torch = _require_torch()
    G = len(grp)
    k_pass = sum(1 for tr in grp if tr.r_task > 0.0)
    p0 = float(k_pass) / float(max(G, 1))
    labels_list = [
        classify_turns(tr, include_first_404_as_exec_bad=include_first_404) for tr in grp
    ]
    grp_feats = [_extract_taca_v3_turn_features(tr, labels) for tr, labels in zip(grp, labels_list)]
    any_pass_mutated = any(
        bool(ft["mutated"])
        for tr, feats in zip(grp, grp_feats)
        if tr.r_task > 0.0
        for ft in feats
    )
    is_readonly_grp = not any_pass_mutated

    state_stats: dict[tuple[Any, ...], list[int]] = {}
    edge_stats: dict[tuple[Any, ...], list[int]] = {}

    def _stat_add(table: dict[tuple[Any, ...], list[int]], key: tuple[Any, ...], is_pass: int) -> None:
        entry = table.get(key)
        if entry is None:
            table[key] = [is_pass, 1]
        else:
            entry[0] += is_pass
            entry[1] += 1

    for tr, feats in zip(grp, grp_feats):
        is_pass = 1 if tr.r_task > 0.0 else 0
        seen_st: set[tuple[Any, ...]] = set()
        seen_ed: set[tuple[Any, ...]] = set()
        for ft in feats:
            u = ft["h_before"]
            if u not in seen_st:
                seen_st.add(u)
                _stat_add(state_stats, u, is_pass)
            if ft["is_tool_turn"] and ft["has_calls"]:
                if not ft["is_repeat_h"] and not ft["has_dup_noop"]:
                    e = (u, "TOOL", ft["calls"])
                    if e not in seen_ed:
                        seen_ed.add(e)
                        _stat_add(edge_stats, e, is_pass)
            else:
                tag = "PROTO" if ft["has_proto"] else "STOP"
                e = (u, tag)
                if e not in seen_ed:
                    seen_ed.add(e)
                    _stat_add(edge_stats, e, is_pass)

    advs: list[torch.Tensor] = []
    turn_diag_all: list[list[dict[str, Any]]] = []
    any_moved_group = False
    eff_tw = 1.0 if is_readonly_grp else float(text_weight)
    kappa = _TACA_V3_KAPPA
    w_min = _TACA_V3_W_MIN
    r_max = _TACA_V3_R_MAX
    fault_bonus = _TACA_V3_FAULT_BONUS

    for tr, feats in zip(grp, grp_feats):
        a_term = float(tr.r_task - mean_r)
        s_i = 1.0 if a_term > 0.0 else -1.0
        abs_a = abs(float(a_term))
        resp_m = torch.tensor(tr.response_mask, dtype=torch.bool)
        w_high_traj = min(1.0 + r_max, float(a_clip) / max(abs_a, 1e-12))
        lengths = [int(ft["tokens"]) for ft in feats]
        if len(feats) <= 1 or w_high_traj <= 1.0 + 1e-12 or sum(lengths) <= 0:
            adv = torch.zeros(tr.response_len, dtype=torch.float32)
            clamped_a = max(-float(a_clip), min(float(a_clip), float(a_term)))
            adv[resp_m] = clamped_a
            advs.append(adv)
            turn_diag_all.append(
                [
                    {
                        "turn_idx": int(ft["turn_idx"]),
                        "role": "unchanged_single_turn",
                        "w": 1.0,
                    }
                    for ft in feats
                ]
            )
            continue

        scores: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        roles: list[str] = []
        for ft in feats:
            u = ft["h_before"]
            ku, nu = state_stats.get(u, [0, 0])
            p_tilde_u = (float(ku) + kappa * p0) / (float(nu) + kappa) if (nu + kappa) > 0 else p0
            if ft["is_tool_turn"] and ft["has_calls"]:
                is_loop = bool(ft["is_repeat_h"] or ft["has_dup_noop"])
                if is_loop:
                    if s_i < 0.0:
                        phi = (p_tilde_u + p0) / (1.0 + kappa) + fault_bonus
                        role = "fail_fault_loop"
                    else:
                        phi = -((1.0 - p_tilde_u) + (1.0 - p0)) / (1.0 + kappa) - 0.5 * fault_bonus
                        role = "pass_redundant_loop"
                else:
                    e = (u, "TOOL", ft["calls"])
                    ke, ne = edge_stats.get(e, [0, 0])
                    denom = float(ne) + kappa
                    d_loc = (float(ke) - float(ne) * p_tilde_u) / denom if denom > 0.0 else 0.0
                    d_glob = (float(ke) - float(ne) * p0) / denom if denom > 0.0 else 0.0
                    if s_i > 0.0 and len(u) > 0 and not ft["mutated"]:
                        # M2: strip ancestor global credit from post-write non-mutating
                        # read calls on successful trajectories.
                        phi = s_i * d_loc
                    else:
                        phi = s_i * (d_loc + d_glob)
                    if s_i < 0.0:
                        if ft["cls"] in ("hard", "exec"):
                            phi = max(phi, 0.0) + fault_bonus
                            role = "fail_fault_err"
                        elif ke == 0:
                            role = "fail_divergent_tool"
                        elif 0 < ke < ne:
                            role = "fail_shared_tool"
                        else:
                            role = "fail_other_tool"
                    else:
                        if ft["cls"] in ("hard", "exec"):
                            phi = min(phi, 0.0) - 0.5 * fault_bonus
                            role = "pass_recovered_err"
                        elif ke == ne and phi > 0.05:
                            role = "pass_decisive_tool"
                        elif 0 < ke < ne:
                            role = "pass_shared_tool"
                        else:
                            role = "pass_other_tool"
                score_m = math.exp(strength * phi)
                lo_m = w_min
                hi_m = (
                    1.0
                    if role in ("pass_recovered_err", "pass_redundant_loop")
                    else w_high_traj
                )
            else:
                tag = "PROTO" if ft["has_proto"] else "STOP"
                e = (u, tag)
                ke, ne = edge_stats.get(e, [0, 0])
                denom = float(ne) + kappa
                d_loc = (float(ke) - float(ne) * p_tilde_u) / denom if denom > 0.0 else 0.0
                d_glob = (float(ke) - float(ne) * p0) / denom if denom > 0.0 else 0.0
                phi = s_i * (d_loc + d_glob)
                # M1: reachable early-stop / protocol-fault lock.  A dead-end
                # state u never reached by any successful trajectory (k(u)==0)
                # must keep post-wrong-write prose in fail_postfault_prose.
                reachable_lower_stop = bool(ku > 0 and ke * nu < ku * ne)
                if s_i < 0.0 and (
                    ft["has_proto"] or ft["cls"] == "hard" or reachable_lower_stop
                ):
                    if ft["has_proto"] or ft["cls"] == "hard":
                        phi = max(phi, 0.0) + fault_bonus
                    score_m = math.exp(strength * phi)
                    lo_m = w_min
                    hi_m = w_high_traj
                    role = "fail_premature_stop_or_proto"
                else:
                    if eff_tw >= 1.0 - 1e-9:
                        score_m = lo_m = hi_m = 1.0
                    else:
                        score_m = lo_m = eff_tw
                        hi_m = 1.0
                    role = "pass_summary_prose" if s_i > 0.0 else "fail_postfault_prose"
            scores.append(float(score_m))
            lows.append(float(lo_m))
            highs.append(float(hi_m))
            roles.append(role)

        ws = _solve_conserved_multipliers(lengths, scores, lows, highs)
        if any(abs(w - 1.0) > 1e-4 for w in ws):
            any_moved_group = True
        adv = _paint_fp32_conserved_exact(
            tr, resp_m, feats, ws, lows, highs, a_term, float(a_clip)
        )
        # Runtime conservation / sign / clip invariants (M3).
        if not bool(torch.isfinite(adv).all().item()):
            raise ValueError(
                f"gate5b TACA v3 invariant violation: non-finite advantage for "
                f"{tr.prompt_id}/{tr.traj_id}"
            )
        base_val = float(torch.tensor(float(a_term), dtype=torch.float32).item())
        n_resp = int(resp_m.sum().item())
        target_sum = base_val * float(n_resp)
        target_abs = abs(base_val) * float(n_resp)
        got_sum = float(adv[resp_m].double().sum().item())
        got_abs = float(adv[resp_m].abs().double().sum().item())
        if abs(got_sum - target_sum) > 1e-4:
            raise ValueError(
                "gate5b TACA v3 invariant violation: post-clip sum error "
                f"{abs(got_sum - target_sum):.3e} > 1e-4 for {tr.prompt_id}/{tr.traj_id}"
            )
        if abs(got_abs - target_abs) > 1e-4:
            raise ValueError(
                "gate5b TACA v3 invariant violation: L1 conservation error "
                f"{abs(got_abs - target_abs):.3e} > 1e-4 for {tr.prompt_id}/{tr.traj_id}"
            )
        if bool((adv > float(a_clip) + 1e-6).any().item()) or bool(
            (adv < -float(a_clip) - 1e-6).any().item()
        ):
            raise ValueError(
                f"gate5b TACA v3 invariant violation: a_clip penetration for {tr.prompt_id}/{tr.traj_id}"
            )
        if a_term <= 0.0 and bool((adv[resp_m] > 0.0).any().item()):
            raise ValueError(
                f"gate5b TACA v3 invariant violation: fail trajectory sign flip for {tr.prompt_id}/{tr.traj_id}"
            )
        if a_term > 0.0 and bool((adv[resp_m] < 0.0).any().item()):
            raise ValueError(
                f"gate5b TACA v3 invariant violation: pass trajectory negative token for {tr.prompt_id}/{tr.traj_id}"
            )
        advs.append(adv)
        turn_diag_all.append(
            [
                {"turn_idx": int(ft["turn_idx"]), "role": role, "w": float(w)}
                for ft, role, w in zip(feats, roles, ws)
            ]
        )

    return advs, {
        "applied": bool(any_moved_group),
        "is_readonly_grp": bool(is_readonly_grp),
        "turn_diag": turn_diag_all,
        "labels": labels_list,
        "feats": grp_feats,
    }


def _zv_fault_token_mask(tr: TrajectoryRecord) -> torch.Tensor:
    """Response tokens on turns with protocol_error / tool_not_found / is_dup_noop.

    For ``too_many_tool_calls`` protocol errors that carry ``proto_fault_start_tok``
    strictly inside ``[start_tok, end_tok)``, mask only the excess suffix
    ``[proto_fault_start_tok, end_tok)`` so the first valid tool call is protected.
    """
    torch = _require_torch()
    mask = torch.zeros(tr.response_len, dtype=torch.bool)
    for sp in tr.turns:
        is_proto = bool(sp.protocol_error)
        has_tool_fault = False
        for rec in sp.tool_records:
            if str(rec.reward_type or "").strip().lower() == "tool_not_found" or bool(rec.is_dup_noop):
                has_tool_fault = True
                break
        if is_proto or has_tool_fault:
            s = max(0, int(sp.start_tok))
            e = min(tr.response_len, int(sp.end_tok))
            if is_proto and not has_tool_fault:
                p_start = getattr(sp, "proto_fault_start_tok", None)
                if p_start is not None and not isinstance(p_start, bool):
                    cand = int(p_start)
                    if s < cand < e:
                        s = cand
            if e > s:
                mask[s:e] = True
    resp_m = torch.tensor(tr.response_mask, dtype=torch.bool)
    return mask & resp_m


def compute_group_centered_advantages(
    trajs: list[TrajectoryRecord],
    *,
    dedup_by_uid_traj: bool = True,
    boundary_adv_weight: float = 1.0,
    normalize_by_std: bool = False,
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
    nm_acc = _new_taca_v3_nm_acc()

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
        std_r = math.sqrt(var) if normalize_by_std else 1.0
        for tr in grp:
            mask = torch.tensor(tr.response_mask, dtype=torch.bool)
            adv = torch.zeros(tr.response_len, dtype=torch.float32)
            a_term = float((tr.r_task - mean_r) / std_r)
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
            if group_mode == "normal":
                tool_m = torch.tensor(tr.tool_token_mask, dtype=torch.bool) & mask
                good_tool_m = _good_tool_token_mask(
                    tr, classify_turns(tr), tool_m
                )
                _add_taca_v3_nm_trajectory(
                    nm_acc, tr, float(tr.r_task - mean_r), adv, mask, tool_m, good_tool_m
                )
        if group_mode == "normal":
            nm_acc["groups"] += 1.0

    denom_toks = max(valid_resp_toks, 1)
    turn_denom = max(total_turn_resp_toks, 1)
    adv_final_sq_mean = final_sq_sum / denom_toks
    adv_terminal_sq_mean = terminal_sq_sum / denom_toks
    adv_var_ratio = (
        adv_final_sq_mean / adv_terminal_sq_mean if adv_terminal_sq_mean > 1e-12 else 0.0
    )
    metrics = {
        "advantage_mode": "grpo_std" if normalize_by_std else "group_centered",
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
    metrics.update(_finalize_taca_v3_nm_metrics(nm_acc))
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
    taca_v3_strength: float = 0.0,
    taca_v3_text_weight: float = 1.0,
    zv_fault_budget_ratio: float = 0.0,
    zv_fault_c_zv: float = _TACA_V3_ZV_C_ZV,
    diag_out: dict[Any, Any] | None = None,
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

    def _strict_taca_v3_number(name: str, value: Any, lo: float, hi: float) -> float:
        if value is None or isinstance(value, bool):
            raise ValueError(
                f"gate5b fail-closed: gate5b.{name} must be a finite number in [{lo}, {hi}], got {value!r}"
            )
        try:
            out = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"gate5b fail-closed: gate5b.{name} must be numeric, got {value!r}"
            ) from exc
        if not math.isfinite(out) or out < lo or out > hi:
            raise ValueError(
                f"gate5b fail-closed: gate5b.{name} must be finite and in [{lo}, {hi}], got {value!r}"
            )
        return out

    taca_v3_strength = _strict_taca_v3_number("taca_v3_strength", taca_v3_strength, 0.0, 3.0)
    taca_v3_text_weight = _strict_taca_v3_number(
        "taca_v3_text_weight", taca_v3_text_weight, 0.1, 1.0
    )
    zv_fault_budget_ratio = _strict_taca_v3_number(
        "zv_fault_budget_ratio", zv_fault_budget_ratio, 0.0, 0.20
    )
    zv_fault_c_zv = _strict_taca_v3_number(
        "zv_fault_c_zv", zv_fault_c_zv, 0.0, 0.50
    )
    if zv_fault_budget_ratio > 0.0 and zv_fault_c_zv <= 0.0:
        raise ValueError(
            "gate5b fail-closed: zv_fault_budget_ratio > 0 requires zv_fault_c_zv > 0 "
            f"(got ratio={zv_fault_budget_ratio}, zv_fault_c_zv={zv_fault_c_zv})"
        )
    if (
        taca_v3_strength > 0.0 or zv_fault_budget_ratio > 0.0
    ) and float(match_protect_redistrib_cap) > 0.0:
        raise ValueError(
            "gate5b fail-closed: match_protect_redistrib_cap > 0 cannot be combined with "
            "taca_v3_strength > 0 or zv_fault_budget_ratio > 0"
        )
    if taca_v3_strength > 0.0 and (
        float(match_protect_alpha) > 0.0
        or float(c_hard) > 0.0
        or bool(b_exec_enabled)
        or float(b_max) > 0.0
    ):
        raise ValueError(
            "gate5b fail-closed: taca_v3_strength > 0 requires legacy TACA-v1/v2 switches "
            "disabled: match_protect_alpha=0.0, c_hard=0.0, b_exec_enabled=false, b_max=0.0; "
            f"got alpha={match_protect_alpha}, c_hard={c_hard}, "
            f"b_exec_enabled={b_exec_enabled}, b_max={b_max}"
        )
    if zv_fault_budget_ratio > 0.0 and (float(c_hard) > 0.0 or bool(b_exec_enabled)):
        raise ValueError(
            "gate5b fail-closed: zv_fault_budget_ratio > 0 requires c_hard=0.0 and "
            f"b_exec_enabled=false; got c_hard={c_hard}, b_exec_enabled={b_exec_enabled}"
        )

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
    nm_acc = _new_taca_v3_nm_acc()

    # M5 two-pass zero-variance budget: first scan all groups to obtain the
    # strict step-level normal-mixed absolute mass (normal & nonzero-var only,
    # Track B excluded) and the raw eligible zero-var fault tokens.
    step_normal_mixed_abs = 0.0
    zv_raw_toks = 0
    zv_groups_with_fault = 0
    if zv_fault_budget_ratio > 0.0:
        for _pid, _grp in by_prompt.items():
            if len(_grp) < 2:
                continue
            _modes = {tr.boundary_mode for tr in _grp}
            if len(_modes) > 1:
                continue
            _mode = _grp[0].boundary_mode
            _rs = [tr.r_task for tr in _grp]
            _mean = sum(_rs) / len(_rs)
            _var = sum((r - _mean) ** 2 for r in _rs) / len(_rs)
            _is_zv = _var <= 1e-12
            if _mode == "normal" and not _is_zv:
                for _tr in _grp:
                    _rm = torch.tensor(_tr.response_mask, dtype=torch.bool)
                    _a = torch.zeros(_tr.response_len, dtype=torch.float32)
                    _a[_rm] = float(_tr.r_task - _mean)
                    step_normal_mixed_abs += float(_a[_rm].abs().sum().item())
            elif _mode == "normal" and _is_zv and _mean < 0.0:
                _cnt = 0
                for _tr in _grp:
                    _cnt += int(_zv_fault_token_mask(_tr).sum().item())
                if _cnt > 0:
                    zv_raw_toks += _cnt
                    zv_groups_with_fault += 1
    if zv_fault_budget_ratio > 0.0 and step_normal_mixed_abs > 1e-9:
        zv_budget_mass = float(zv_fault_budget_ratio) * step_normal_mixed_abs
    else:
        zv_budget_mass = 0.0
    zv_raw_mass = float(zv_fault_c_zv) * float(zv_raw_toks) if zv_fault_budget_ratio > 0.0 else 0.0
    if zv_budget_mass > 0.0 and zv_raw_mass > 0.0:
        zv_scale = min(1.0, zv_budget_mass / zv_raw_mass)
        zv_penalty_val = float(zv_fault_c_zv) * zv_scale
    else:
        zv_scale = 0.0
        zv_penalty_val = 0.0
    zv_penalty_tokens = 0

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

        if taca_v3_strength > 0.0 and group_mode == "normal" and not is_zero_var:
            # M3: TACA v3 normal-mixed groups return independently here; legacy
            # bad_tok_m / b_x_z / post-clamp processing is completely bypassed.
            v3_advs, v3_info = _compute_taca_v3_group(
                grp,
                mean_r,
                strength=float(taca_v3_strength),
                text_weight=float(taca_v3_text_weight),
                a_clip=float(a_clip),
                include_first_404=include_first_404,
            )
            for tr_idx, (tr, adv) in enumerate(zip(grp, v3_advs)):
                resp_m = torch.tensor(tr.response_mask, dtype=torch.bool)
                tool_m = torch.tensor(tr.tool_token_mask, dtype=torch.bool) & resp_m
                a_term = float(tr.r_task - mean_r)
                feats = v3_info["feats"][tr_idx]
                labels = v3_info["labels"][tr_idx]
                for ft in feats:
                    tok = int(ft["tokens"])
                    cls = ft["cls"]
                    if ft["has_proto"]:
                        protocol_turn_count += 1
                        proto_turn_toks += tok
                    if ft["has_trunc"]:
                        budget_turn_count += 1
                        budget_turn_toks += tok
                    if cls == "hard":
                        hard_turn_count += 1
                        hard_turn_toks += tok
                    elif cls == "exec":
                        exec_turn_count += 1
                        exec_turn_toks += tok
                        if a_term > 0.0:
                            exec_recovered_turn_count += 1
                            exec_recovered_toks += tok
                    else:
                        good_turn_count += 1
                n_resp = int(resp_m.sum().item())
                valid_resp_toks += n_resp
                n_tool = int(tool_m.sum().item())
                tool_tok_count += n_tool
                tool_adv_sum += float(adv[tool_m].sum().item())
                final_sq_sum += float((adv[resp_m] ** 2).sum().item())
                final_nonzero_count += int((adv[resp_m].abs() > 0.0).sum().item())
                group_adv_mass_sum += float(adv[resp_m].sum().item())
                a_token_sum += a_term * n_resp
                terminal_sq_sum += a_term * a_term * n_resp
                good_tool_m = _good_tool_token_mask(tr, labels, tool_m, feats=feats)
                n_good_tool = int(good_tool_m.sum().item())
                good_tool_tok_count += n_good_tool
                if n_good_tool > 0:
                    good_tool_raw_sum_all += float(adv[good_tool_m].sum().item())
                _add_taca_v3_nm_trajectory(
                    nm_acc, tr, a_term, adv, resp_m, tool_m, good_tool_m
                )
                kept_trajs.append(tr)
                kept_advs.append(adv)
            nm_acc["groups"] += 1.0
            if v3_info["applied"]:
                nm_acc["applied_groups"] += 1.0
            if diag_out is not None:
                for tr, td in zip(grp, v3_info["turn_diag"]):
                    diag_out[(tr.prompt_id, tr.traj_id)] = td
            continue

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
        zv_group_active = bool(
            zv_penalty_val > 0.0
            and group_mode == "normal"
            and is_zero_var
            and mean_r < 0.0
        )
        group_moved_legacy = False
        for tr_idx, (tr, raw_adv, bad_tok_m) in enumerate(
            zip(grp, raw_per_traj, bad_tok_mask_per_traj, strict=True)
        ):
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

            if zv_group_active:
                pen_mask = _zv_fault_token_mask(tr)
                if bool(pen_mask.any().item()):
                    final_adv[pen_mask] = (
                        final_adv[pen_mask] - float(zv_penalty_val)
                    ).clamp(-float(a_clip), 0.0)
                    zv_penalty_tokens += int(pen_mask.sum().item())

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
            if group_mode == "normal" and not is_zero_var:
                good_tool_m = _good_tool_token_mask(
                    tr, group_turn_classes[tr_idx], tool_m
                )
                d_all = _add_taca_v3_nm_trajectory(
                    nm_acc,
                    tr,
                    float(tr.r_task - mean_r),
                    final_adv,
                    resp_m,
                    tool_m,
                    good_tool_m,
                )
                if d_all > 1e-4:
                    group_moved_legacy = True

        if group_mode == "normal" and not is_zero_var:
            nm_acc["groups"] += 1.0
            if group_moved_legacy:
                nm_acc["applied_groups"] += 1.0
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
    nm_metrics = _finalize_taca_v3_nm_metrics(nm_acc)
    step_abs_metric = (
        float(step_normal_mixed_abs)
        if zv_fault_budget_ratio > 0.0
        else float(nm_acc["s0_abs"])
    )
    zv_penalty_mass = float(zv_penalty_tokens) * float(zv_penalty_val)
    if zv_fault_budget_ratio > 0.0 and zv_penalty_mass > zv_budget_mass + 1e-5:
        raise ValueError(
            "gate5b fail-closed: zero-var fault penalty mass "
            f"{zv_penalty_mass:.6f} exceeds budget {zv_budget_mass:.6f} "
            f"(ratio={zv_fault_budget_ratio}, step_normal_mixed_abs={step_normal_mixed_abs:.6f})"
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
        "taca_v3_strength": float(taca_v3_strength),
        "taca_v3_text_weight": float(taca_v3_text_weight),
        "zv_fault_budget_ratio": float(zv_fault_budget_ratio),
        "step_normal_mixed_abs": float(step_abs_metric),
        "zv_fault_c_zv": float(zv_fault_c_zv),
        "zv_fault_step_normal_mixed_abs": float(step_normal_mixed_abs),
        "zv_fault_budget_mass": float(zv_budget_mass),
        "zv_fault_raw_toks": float(zv_raw_toks),
        "zv_fault_raw_mass": float(zv_raw_mass),
        "zv_fault_scale": float(zv_scale),
        "zv_fault_penalty_per_token": float(zv_penalty_val),
        "zv_fault_applied_tokens": float(zv_penalty_tokens),
        "zv_fault_applied_groups": float(zv_groups_with_fault if zv_penalty_val > 0.0 else 0),
        "zv_fault_penalty_mass": float(zv_penalty_mass),
        "zv_fault_penalty_share": (
            float(zv_penalty_mass / step_normal_mixed_abs)
            if step_normal_mixed_abs > 1e-9
            else 0.0
        ),
        "zv_fault_zero_budget_guard": (
            1.0 if (zv_fault_budget_ratio > 0.0 and step_normal_mixed_abs <= 1e-9) else 0.0
        ),
    }
    metrics.update(nm_metrics)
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
                taca_v3_strength=_cfg("taca_v3_strength", 0.0),
                taca_v3_text_weight=_cfg("taca_v3_text_weight", 1.0),
                zv_fault_budget_ratio=_cfg("zv_fault_budget_ratio", 0.0),
                zv_fault_c_zv=_cfg("zv_fault_c_zv", _TACA_V3_ZV_C_ZV),
            )
        elif advantage_mode in ("group_centered", "grpo_std"):
            raw_v3_strength = _cfg("taca_v3_strength", 0.0)
            raw_zv_ratio = _cfg("zv_fault_budget_ratio", 0.0)
            raw_zv_c = _cfg("zv_fault_c_zv", _TACA_V3_ZV_C_ZV)
            if (
                isinstance(raw_v3_strength, bool)
                or isinstance(raw_zv_ratio, bool)
                or isinstance(raw_zv_c, bool)
                or raw_zv_c is None
            ):
                raise ValueError(
                    "gate5b fail-closed: taca_v3_strength/zv_fault_budget_ratio/zv_fault_c_zv invalid "
                    f"for advantage_mode={advantage_mode} (got {raw_v3_strength!r}, {raw_zv_ratio!r}, {raw_zv_c!r})"
                )
            try:
                zv_c_val = float(raw_zv_c)
                if not math.isfinite(zv_c_val) or zv_c_val < 0.0 or zv_c_val > 0.50:
                    raise ValueError
                v3_active = (
                    float(raw_v3_strength) > 0.0
                    or float(raw_zv_ratio) > 0.0
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "gate5b fail-closed: invalid taca_v3_strength/zv_fault_budget_ratio/zv_fault_c_zv "
                    f"for advantage_mode={advantage_mode}"
                ) from exc
            if v3_active:
                raise ValueError(
                    "gate5b fail-closed: taca_v3_strength/zv_fault_budget_ratio require "
                    f"advantage_mode='gvpo_taca' ({advantage_mode} would silently ignore them)"
                )
            kept, adv_list, _ = compute_group_centered_advantages(
                records,
                boundary_adv_weight=float(_cfg("boundary_adv_weight", 1.0)),
                normalize_by_std=(advantage_mode == "grpo_std"),
            )
        else:
            raise ValueError(
                f"gate5b fail-closed: unknown advantage_mode={advantage_mode!r}; "
                "expected 'group_centered', 'grpo_std', or 'gvpo_taca'"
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
