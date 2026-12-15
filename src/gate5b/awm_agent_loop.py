"""Real multi-turn AWM OpenEnv agent loop for verl@9cd40aa (awm_mcp_agent).

Matches verl@9cd40aa AgentLoopBase / AgentLoopOutput signatures and config
schema (``agent_loop_config_path`` YAML list item with ``name`` and
``_target_``).  Opens AWMEnvClient under /dev/shm inside ``try ... finally:
env.close()``, executes real AWM tool calls through the OpenEnv HTTP/mock
transport, accumulates multi-turn top-k heads with dummy_rollout_topk rows on
observation spans, and emits complete gate5b metadata (gate5b_traj,
tool_records, verifier_invoked, error_classifier_version, ...).
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import math
import os
from dataclasses import asdict, is_dataclass
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import numpy as np

try:  # Real verl@9cd40aa integration path
    from verl.experimental.agent_loop.agent_loop import (
        AgentLoopBase as _VerlAgentLoopBase,
        AgentLoopMetrics as _VerlAgentLoopMetrics,
        AgentLoopOutput as _VerlAgentLoopOutput,
        register as _verl_register,
    )
except Exception:  # CPU/unit-test path without verl installed
    _VerlAgentLoopBase = None
    _VerlAgentLoopMetrics = None
    _VerlAgentLoopOutput = None
    _verl_register = None

from .awm_prompt import (
    SYSTEM_PROMPT,
    canonicalize_qwen3_messages,
    clean_assistant_content,
    compact_tool_schemas as _shared_compact_tool_schemas,
    format_hermes_chat_prompt,
    format_hermes_tools_block,
    make_openai_tool_schema,
    normalize_tool_schemas,
    parse_hermes_tool_calls,
    resolve_prompt_budget,
    tool_schema_fingerprint,
)
from .env_adapter import AWMEnvClient
from .gvpo_taca import ToolCallRecord, TurnSpan, trajectory_to_dict
from .p0_contracts import ERROR_CLASSIFIER_VERSION

logger = logging.getLogger(__name__)


def _dummy_topk_row(k: int = 64) -> tuple[list[int], list[float]]:
    return list(range(int(k))), [-math.log(int(k))] * int(k)


def _unwrap_cfg(obj: Any) -> Any:
    return getattr(obj, "config", obj)


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        val = obj.get(key, default)
        if val is not None:
            return val
    except Exception:  # noqa: BLE001
        pass
    return getattr(obj, key, default)


def _register_agent(name: str):
    if _verl_register is not None:
        try:
            return _verl_register(name)
        except Exception:  # noqa: BLE001
            pass

    def _dec(cls):
        return cls

    return _dec


_Base = _VerlAgentLoopBase if _VerlAgentLoopBase is not None else object


@_register_agent("awm_mcp_agent")
class AWMMCPAgentLoop(_Base):
    """Multi-turn AWM MCP agent loop compatible with verl@9cd40aa."""

    merges_context_messages = True

    def __init__(
        self,
        *args: Any,
        max_assistant_turns: int = 8,
        max_parallel_calls: int = 1,
        env_client_factory: Any = None,
        generator: Any = None,
        shm_root: Any = None,
        base_url: str | None = None,
        transport: Any = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._awm_max_assistant_turns_cfg = max_assistant_turns
        self._awm_max_parallel_calls_cfg = max_parallel_calls
        if _VerlAgentLoopBase is not None:
            # tolerantly drop our custom config keys before AgentLoopBase.__init__
            for key in ("name",):
                kwargs.pop(key, None)
            super().__init__(*args, **kwargs)
        else:
            trainer_config = _unwrap_cfg(kwargs.get("trainer_config"))
            self.config = trainer_config
            rollout = None
            if trainer_config is not None:
                arr = _cfg_get(trainer_config, "actor_rollout_ref", None)
                if arr is not None:
                    rollout = _cfg_get(arr, "rollout", None)
            self.rollout_config = rollout or SimpleNamespace(
                prompt_length=None,
                response_length=2048,
                full_determinism=False,
                multi_turn=SimpleNamespace(max_assistant_turns=6, max_parallel_calls=1),
            )
            self.server_manager = kwargs.get("server_manager")
            self.tokenizer = kwargs.get("tokenizer")
            self.processor = kwargs.get("processor")
            self.dataset_cls = kwargs.get("dataset_cls")
            self.data_config = _unwrap_cfg(kwargs.get("data_config")) or {}

        self.config = getattr(self, "config", _unwrap_cfg(kwargs.get("trainer_config")))
        self.server_manager = getattr(self, "server_manager", kwargs.get("server_manager"))
        self.tokenizer = getattr(self, "tokenizer", kwargs.get("tokenizer"))
        self.processor = getattr(self, "processor", kwargs.get("processor"))
        self.data_config = getattr(self, "data_config", _unwrap_cfg(kwargs.get("data_config")) or {})
        rollout_cfg = getattr(self, "rollout_config", None)
        if rollout_cfg is not None:
            mt = _cfg_get(rollout_cfg, "multi_turn", None)
            cfg_turns = _cfg_get(mt, "max_assistant_turns", None) if mt is not None else None
            cfg_parallel = _cfg_get(mt, "max_parallel_calls", None) if mt is not None else None
            cfg_tool_resp_len = _cfg_get(mt, "max_tool_response_length", None) if mt is not None else None
        else:
            cfg_turns = None
            cfg_parallel = None
            cfg_tool_resp_len = None
        self.max_assistant_turns = int(max_assistant_turns or cfg_turns or 8)
        self.max_parallel_calls = int(max_parallel_calls or cfg_parallel or 1)
        self.max_tool_response_length = int(cfg_tool_resp_len or 1200)
        budget = resolve_prompt_budget(self.config, rollout_cfg)
        self.prompt_length = int(budget["prompt_length"])
        self.response_length = int(
            _cfg_get(rollout_cfg, "response_length", None)
            or _cfg_get(_cfg_get(self.config, "data", None), "max_response_length", None)
            or 2048
        )
        self.prompt_token_cap = int(budget["prompt_token_cap"])
        self.prompt_token_cap_source = str(budget["prompt_token_cap_source"])
        self.prompt_length_source = str(budget["prompt_length_source"])
        self._last_prompt_compaction = {
            "prompt_token_cap": self.prompt_token_cap,
            "prompt_token_cap_source": self.prompt_token_cap_source,
            "prompt_length": self.prompt_length,
            "original_prompt_tokens": 0,
            "prompt_token_count": 0,
            "compaction_applied": False,
            "prompt_overflow": False,
            "schema_compaction_level": "none",
        }
        self.env_client_factory = env_client_factory or AWMEnvClient
        self.generator = generator
        self.shm_root = shm_root
        self.base_url = base_url
        self.transport = transport
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.last_shm_clean: dict[str, Any] | None = None
        self._last_prompt_text: str = ""
        self._last_tools_injected: bool = False
        self._last_prompt_renderer: str = ""
        self._last_rendered_tools: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Config/tokenization helpers
    # ------------------------------------------------------------------
    def _gate5b_inject_5xx(self) -> bool:
        cfg = self.config
        gate5b = _cfg_get(cfg, "gate5b", None)
        if gate5b is None:
            return False
        return bool(_cfg_get(gate5b, "inject_fault_5xx", False))

    def _encode_text(self, text: str) -> list[int]:
        tok = self.tokenizer
        if tok is not None:
            encode = getattr(tok, "encode", None)
            if callable(encode):
                for call in (
                    lambda: encode(text, add_special_tokens=False),
                    lambda: encode(text),
                ):
                    try:
                        out = call()
                        if isinstance(out, dict):
                            out = out.get("input_ids", [])
                        if hasattr(out, "tolist"):
                            out = out.tolist()
                        if isinstance(out, list) and out and isinstance(out[0], list):
                            out = out[0]
                        ids = [int(x) for x in out]
                        if ids:
                            return ids
                    except Exception:  # noqa: BLE001
                        continue
        return [int(b) for b in text.encode("utf-8")] or [0]

    def _decode_ids(self, token_ids: list[int]) -> str:
        tok = self.tokenizer
        if tok is not None:
            decode = getattr(tok, "decode", None)
            if callable(decode):
                try:
                    out = decode(token_ids, skip_special_tokens=False)
                    if isinstance(out, str):
                        return out
                except Exception:  # noqa: BLE001
                    try:
                        out = decode(token_ids)
                        if isinstance(out, str):
                            return out
                    except Exception:  # noqa: BLE001
                        pass
        return "".join(chr((int(i) % 90) + 33) for i in token_ids)

    def _tools_rendered_in_text(self, text: str, tools: list[dict[str, Any]]) -> bool:
        if not tools:
            return True
        if "<tools>" not in text or "</tools>" not in text:
            return False
        for tool in tools:
            name = str((tool.get("function") or {}).get("name", "") or "")
            if name and name not in text:
                return False
        return True

    def _count_prompt_tokens(self, text: str) -> int:
        tok = self.tokenizer
        if tok is not None:
            enc = getattr(tok, "encode", None)
            if callable(enc):
                try:
                    return len(enc(text, add_special_tokens=False))
                except Exception:  # noqa: BLE001
                    pass
        return len(self._encode_text(text))

    def _compact_tool_schemas(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return _shared_compact_tool_schemas(tools, description_limit=48)

    def _render_once(
        self, messages: list[dict[str, Any]], tool_list: list[dict[str, Any]]
    ) -> tuple[str, bool, str]:
        tok = self.tokenizer
        if tok is not None:
            act = getattr(tok, "apply_chat_template", None)
            if callable(act):
                try:
                    rendered = act(messages, tools=tool_list or None, tokenize=False, add_generation_prompt=True)
                    if isinstance(rendered, str) and rendered.strip() and self._tools_rendered_in_text(rendered, tool_list):
                        return rendered, bool(tool_list), "tokenizer_apply_chat_template"
                except Exception:  # noqa: BLE001
                    logger.warning("apply_chat_template failed; using deterministic Hermes formatter", exc_info=True)
        text = format_hermes_chat_prompt(messages, tool_list)
        injected = bool(tool_list) and self._tools_rendered_in_text(text, tool_list)
        return text, injected, "deterministic_hermes_fallback"

    def _render_messages_text(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> tuple[str, bool, str]:
        """Render chat prompt with eval-aligned schema compaction + dynamic cap.

        Stage 1 uses the exact eval-aligned schema profile
        (``make_openai_tool_schema``: desc[:96] + compact nested schema desc[:48]).
        If the rendered prompt still exceeds ``prompt_token_cap``, stage 2 applies
        deterministic aggressive compaction (desc[:48] + stripped parameter
        descriptions) and re-measures.  Still-over-cap prompts fail closed; no
        silent truncation is ever allowed.
        """
        raw_tools = list(tools or [])
        canonical_tools = make_openai_tool_schema(raw_tools) if raw_tools else []
        text, injected, renderer = self._render_once(messages, canonical_tools)
        original_tokens = self._count_prompt_tokens(text)
        info: dict[str, Any] = {
            "prompt_token_cap": int(self.prompt_token_cap),
            "prompt_token_cap_source": str(self.prompt_token_cap_source),
            "prompt_length": int(self.prompt_length),
            "original_prompt_tokens": int(original_tokens),
            "prompt_token_count": int(original_tokens),
            "compaction_applied": False,
            "prompt_overflow": False,
            "schema_compaction_level": "eval_aligned" if canonical_tools else "none",
        }
        self._last_rendered_tools = canonical_tools
        if original_tokens > self.prompt_token_cap and canonical_tools:
            compacted = self._compact_tool_schemas(canonical_tools)
            text2, injected2, renderer2 = self._render_once(messages, compacted)
            compacted_tokens = self._count_prompt_tokens(text2)
            info["compaction_applied"] = True
            info["compacted_prompt_tokens"] = int(compacted_tokens)
            info["prompt_token_count"] = int(compacted_tokens)
            info["schema_compaction_level"] = "aggressive"
            if compacted_tokens <= self.prompt_token_cap:
                self._last_prompt_compaction = info
                self._last_rendered_tools = compacted
                return text2, injected2, f"{renderer2}:schema_compacted"
            info["prompt_overflow"] = True
            self._last_prompt_compaction = info
            raise RuntimeError(
                "gate5b fail-closed: prompt length "
                f"{compacted_tokens} exceeds dynamic_prompt_token_cap={self.prompt_token_cap} "
                "(derived from prompt_length="
                f"{self.prompt_length} minus margin; no silent truncation; "
                "contract/config length update requires anti/user decision)"
            )
        if original_tokens > self.prompt_token_cap:
            info["prompt_overflow"] = True
            self._last_prompt_compaction = info
            raise RuntimeError(
                "gate5b fail-closed: prompt length "
                f"{original_tokens} exceeds dynamic_prompt_token_cap={self.prompt_token_cap} "
                "(no silent truncation)"
            )
        self._last_prompt_compaction = info
        return text, injected, renderer

    def _encode_messages_fallback(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> list[int]:
        text, injected, renderer = self._render_messages_text(messages, tools)
        self._last_prompt_text = text
        self._last_tools_injected = bool(injected)
        self._last_prompt_renderer = renderer
        ids = self._encode_text(text)
        if len(ids) > self.prompt_token_cap:
            self._last_prompt_compaction["prompt_overflow"] = True
            raise RuntimeError(
                f"gate5b fail-closed: encoded prompt length {len(ids)} > cap {self.prompt_token_cap}"
            )
        return ids

    async def _build_initial_prompt(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[int]:
        if hasattr(self, "ct_build_initial_tokens"):
            preview_text, rendered_ok, renderer = self._render_messages_text(messages, tools)
            effective_tools = getattr(self, "_last_rendered_tools", tools)
            try:
                ids = await self.ct_build_initial_tokens(messages, tools=effective_tools)
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, RuntimeError) and "gate5b fail-closed" in str(exc):
                    raise
                raise RuntimeError(
                    "gate5b fail-closed: verl Continuous Token ct_build_initial_tokens failed; "
                    f"refusing silent fallback tokenization: {type(exc).__name__}: {exc}"
                ) from exc
            if len(ids) > self.prompt_token_cap:
                self._last_prompt_compaction["prompt_overflow"] = True
                raise RuntimeError(
                    f"gate5b fail-closed: ct_build_initial_tokens length {len(ids)} > cap "
                    f"{self.prompt_token_cap}"
                )
            self._last_prompt_text = preview_text
            self._last_tools_injected = bool(effective_tools) and bool(rendered_ok)
            self._last_prompt_renderer = f"verl_ct_build_initial_tokens:{renderer}"
            return [int(x) for x in ids]
        return self._encode_messages_fallback(messages, tools)

    # ------------------------------------------------------------------
    # Generation and top-k head accumulation
    # ------------------------------------------------------------------
    async def _call_generator(
        self, *, request_id: str, prompt_ids: list[int], sampling_params: dict[str, Any], priority: int
    ) -> Any:
        fn = self.generator
        if fn is not None and not callable(fn) and hasattr(fn, "generate"):
            fn = fn.generate
        if fn is None:
            fn = getattr(self.server_manager, "generate", None)
        if fn is None:
            raise RuntimeError("AWMMCPAgentLoop requires server_manager.generate or injectable generator")
        full_kwargs = {
            "request_id": request_id,
            "prompt_ids": list(prompt_ids),
            "sampling_params": dict(sampling_params),
            "image_data": None,
            "video_data": None,
            "mm_processor_output": None,
            "audio_data": None,
            "mm_processor_kwargs": None,
            "priority": int(priority),
        }
        call_kwargs = dict(full_kwargs)
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                call_kwargs = {k: v for k, v in full_kwargs.items() if k in params}
        except (TypeError, ValueError):
            pass
        try:
            res = fn(**call_kwargs)
        except TypeError:
            try:
                res = fn(prompt_ids=list(prompt_ids), sampling_params=dict(sampling_params), request_id=request_id)
            except TypeError:
                res = fn(list(prompt_ids), dict(sampling_params))
        if inspect.isawaitable(res):
            res = await res
        return res

    @staticmethod
    def _sampling_params_with_budget(
        sampling_params: dict[str, Any], remaining: int
    ) -> dict[str, Any]:
        """Return a per-call sampling-params copy capped to the remaining budget.

        The worker may share one sampling_params dict across concurrent sessions;
        never mutate it. Prefer an existing max_tokens key, then max_new_tokens,
        otherwise add max_tokens, and cap a positive existing limit with remaining.
        """
        remaining_i = int(remaining)
        if remaining_i <= 0:
            raise ValueError(f"remaining response budget must be positive, got {remaining!r}")
        call_params = dict(sampling_params or {})
        if "max_tokens" in call_params:
            limit_key = "max_tokens"
        elif "max_new_tokens" in call_params:
            limit_key = "max_new_tokens"
        else:
            limit_key = "max_tokens"
        raw_existing = call_params.get(limit_key)
        existing: int | None = None
        if raw_existing is not None and not isinstance(raw_existing, bool):
            try:
                parsed = int(raw_existing)
                if parsed > 0:
                    existing = parsed
            except (TypeError, ValueError):
                existing = None
        call_params[limit_key] = remaining_i if existing is None else min(existing, remaining_i)
        return call_params

    def _normalize_generation(self, res: Any) -> dict[str, Any]:
        if isinstance(res, dict):
            token_ids = list(res.get("token_ids") or [])
            log_probs = res.get("log_probs")
            extra = dict(res.get("extra_fields") or {})
            text = res.get("text")
        else:
            token_ids = list(getattr(res, "token_ids", None) or [])
            log_probs = getattr(res, "log_probs", None)
            extra = dict(getattr(res, "extra_fields", None) or {})
            text = getattr(res, "text", None)
        if text is None:
            text = extra.get("text")
        if text is None:
            text = self._decode_ids(token_ids)
        if log_probs is not None:
            log_probs = [float(x) for x in (log_probs.tolist() if hasattr(log_probs, "tolist") else log_probs)]
        return {
            "token_ids": [int(x) for x in token_ids],
            "log_probs": log_probs,
            "extra_fields": extra,
            "text": str(text),
        }

    def _extract_gen_head_rows(self, norm: dict[str, Any]) -> list[tuple[list[int], list[float], bool]]:
        extra = norm.get("extra_fields", {}) or {}
        ids_raw = extra.get("response_topk_ids")
        lp_raw = extra.get("response_topk_log_probs")
        if ids_raw is None or lp_raw is None:
            return []
        ids_arr = np.asarray(ids_raw)
        lp_arr = np.asarray(lp_raw, dtype=np.float32)
        if ids_arr.ndim == 1:
            ids_arr = ids_arr.reshape(1, -1)
            lp_arr = lp_arr.reshape(1, -1)
        if lp_arr.ndim == 1:
            lp_arr = lp_arr.reshape(1, -1)
        comp_raw = extra.get("response_support_complete")
        if comp_raw is None:
            comp_arr = np.zeros((ids_arr.shape[0],), dtype=np.bool_)
        else:
            comp_arr = np.asarray(comp_raw, dtype=np.bool_).reshape(-1)
        rows: list[tuple[list[int], list[float], bool]] = []
        for i in range(ids_arr.shape[0]):
            rows.append(
                (
                    [int(x) for x in ids_arr[i].tolist()],
                    [float(x) for x in lp_arr[i].tolist()],
                    bool(comp_arr[i]) if i < comp_arr.shape[0] else False,
                )
            )
        return rows

    def _topk_width(self, gen_rows: list[tuple[list[int], list[float], bool]] | None = None) -> int:
        if self._response_topk_ids:
            return len(self._response_topk_ids[0])
        if gen_rows:
            return len(gen_rows[0][0])
        return 64

    def _append_topk_for_slice(
        self,
        mask_slice: list[int],
        gen_rows: list[tuple[list[int], list[float], bool]] | None = None,
    ) -> None:
        rows = list(gen_rows or [])
        cursor = 0
        for bit in mask_slice:
            if not bit:
                ids_row, lp_row = _dummy_topk_row(self._topk_width(rows if cursor < len(rows) else None))
                self._response_topk_ids.append(ids_row)
                self._response_topk_log_probs.append(lp_row)
                self._response_support_complete.append(True)
                continue
            if cursor < len(rows):
                ids_row, lp_row, complete = rows[cursor]
                cursor += 1
                if self._response_topk_ids and len(ids_row) != len(self._response_topk_ids[0]):
                    raise ValueError("inconsistent top-k width across turns")
                self._response_topk_ids.append(list(ids_row))
                self._response_topk_log_probs.append(list(lp_row))
                self._response_support_complete.append(bool(complete))
            else:
                ids_row, lp_row = _dummy_topk_row(self._topk_width())
                self._response_topk_ids.append(ids_row)
                self._response_topk_log_probs.append(lp_row)
                self._response_support_complete.append(False)

    def _append_dummy_obs_topk(self, count: int) -> None:
        if count <= 0:
            return
        self._append_topk_for_slice([0] * int(count), [])

    def _assert_metadata_aligned(self, where: str) -> None:
        n = len(self._response_mask)
        arrays = (
            ("response_ids", self._response_ids),
            ("response_logprobs", self._response_logprobs),
            ("response_tool_token_mask", self._response_tool_token_mask),
            ("response_topk_ids", self._response_topk_ids),
            ("response_topk_log_probs", self._response_topk_log_probs),
            ("response_support_complete", self._response_support_complete),
        )
        for name, arr in arrays:
            if len(arr) != n:
                raise RuntimeError(
                    f"gate5b fail-closed: {where}: {name} length {len(arr)} != response_mask length {n}"
                )

    def _trim_removed_prefix_metadata(self, removed: int, *, where: str) -> int:
        """Mirror Continuous Token removed_prefix_token_count on response metadata.

        Returns the surviving response-prefix length before the new merge.
        """
        if removed < 0:
            raise RuntimeError(f"gate5b fail-closed: {where}: negative removed_prefix_token_count={removed}")
        if removed == 0:
            return len(self._response_mask)
        old_len = len(self._response_mask)
        if removed > old_len:
            raise RuntimeError(
                f"gate5b fail-closed: {where}: removed_prefix_token_count={removed} > response length {old_len}"
            )
        for name, arr in (
            ("response_topk_ids", self._response_topk_ids),
            ("response_topk_log_probs", self._response_topk_log_probs),
            ("response_support_complete", self._response_support_complete),
            ("response_tool_token_mask", self._response_tool_token_mask),
        ):
            if len(arr) < removed:
                raise RuntimeError(
                    f"gate5b fail-closed: {where}: {name} length {len(arr)} < removed_prefix_token_count={removed}"
                )
            del arr[-removed:]
        surviving = old_len - removed
        clipped_turns: list[TurnSpan] = []
        for sp in self._turns:
            if sp.start_tok >= surviving:
                continue
            clipped_turns.append(
                TurnSpan(
                    turn_idx=sp.turn_idx,
                    start_tok=min(sp.start_tok, surviving),
                    end_tok=min(sp.end_tok, surviving),
                    is_tool_turn=sp.is_tool_turn,
                    tool_records=sp.tool_records,
                )
            )
        self._turns = clipped_turns
        return surviving

    def _summarize_topk_check(self) -> dict[str, Any]:
        """Summarize assistant-token top-k support/head telemetry for evidence."""
        assistant_idx = [i for i, bit in enumerate(self._response_mask) if int(bit) == 1]
        n = len(assistant_idx)
        n_mask = len(self._response_mask)
        length_mismatch = (
            len(self._response_topk_ids) != n_mask
            or len(self._response_topk_log_probs) != n_mask
            or len(self._response_support_complete) != n_mask
        )
        if length_mismatch:
            return {
                "num_rows": float(n),
                "error": (
                    "top-k metadata length mismatch: "
                    f"mask={n_mask}, ids={len(self._response_topk_ids)}, "
                    f"log_probs={len(self._response_topk_log_probs)}, "
                    f"support_complete={len(self._response_support_complete)}"
                ),
                "dup_slot_rows": float("nan"),
                "rank64_neginf_frac": 0.0,
                "sc_support_aligned": 0.0,
                "sc_support_unknown": 1.0,
                "q_mass_mean": 0.0,
                "unaligned_token_count": int(n) if n else 1,
            }
        if n == 0:
            return {
                "num_rows": 0.0,
                "dup_slot_rows": 0.0,
                "rank64_neginf_frac": 1.0,
                "sc_support_aligned": 1.0,
                "sc_support_unknown": 0.0,
                "q_mass_mean": 1.0,
                "unaligned_token_count": 0,
            }
        ids = np.asarray([self._response_topk_ids[i] for i in assistant_idx], dtype=np.int64)
        lps = np.asarray([self._response_topk_log_probs[i] for i in assistant_idx], dtype=np.float32)
        comp = np.asarray([self._response_support_complete[i] for i in assistant_idx], dtype=np.bool_)
        try:
            from .p0_contracts import validate_topk_rows

            stats: dict[str, Any] = dict(validate_topk_rows(ids, lps, comp))
        except Exception as exc:  # noqa: BLE001
            stats = {
                "num_rows": float(n),
                "error": str(exc)[:200],
                "dup_slot_rows": float("nan"),
                "rank64_neginf_frac": 0.0,
                "sc_support_aligned": float(comp.mean()),
                "sc_support_unknown": float((~comp).mean()),
                "q_mass_mean": 0.0,
                "unaligned_token_count": int((~comp).sum()),
            }
        stats["unaligned_token_count"] = int((~comp).sum())
        return stats

    # ------------------------------------------------------------------
    # Trajectory assembly
    # ------------------------------------------------------------------
    def _truncate_response(self, limit: int) -> None:
        if len(self._response_mask) <= limit:
            return
        if limit <= 0:
            raise RuntimeError(
                "gate5b fail-closed: invalid response truncation limit="
                f"{limit} with response length={len(self._response_mask)}"
            )
        dropped_mask = self._response_mask[limit:]
        if any(int(bit) != 0 for bit in dropped_mask):
            raise RuntimeError(
                "gate5b fail-closed: refusing to truncate assistant response tokens "
                f"(response_length limit={limit}, response length={len(self._response_mask)})"
            )
        self._response_ids = self._response_ids[:limit]
        self._response_mask = self._response_mask[:limit]
        self._response_logprobs = (self._response_logprobs + [0.0] * limit)[:limit]
        self._response_tool_token_mask = self._response_tool_token_mask[:limit]
        self._response_topk_ids = self._response_topk_ids[:limit]
        self._response_topk_log_probs = self._response_topk_log_probs[:limit]
        self._response_support_complete = self._response_support_complete[:limit]
        clipped_turns: list[TurnSpan] = []
        for sp in self._turns:
            if sp.start_tok >= limit:
                continue
            clipped_turns.append(
                TurnSpan(
                    turn_idx=sp.turn_idx,
                    start_tok=min(sp.start_tok, limit),
                    end_tok=min(sp.end_tok, limit),
                    is_tool_turn=sp.is_tool_turn,
                    tool_records=sp.tool_records,
                )
            )
        self._turns = clipped_turns
        self._assert_metadata_aligned("truncate_response")

    async def _run_loop(self, sampling_params: dict[str, Any], priority: int, kwargs: dict[str, Any]) -> Any:
        extra_info = dict(kwargs.get("extra_info") or {})
        scenario = extra_info.get("scenario") or kwargs.get("scenario")
        task_idx = extra_info.get("task_idx", kwargs.get("task_idx", 0))
        boundary_mode = str(extra_info.get("boundary_mode", kwargs.get("boundary_mode", "normal")) or "normal")
        seed = int(extra_info.get("seed", kwargs.get("seed", 0)) or 0)
        if not scenario:
            raise ValueError("AWMMCPAgentLoop requires extra_info.scenario")
        raw_prompt = kwargs.get("raw_prompt")
        prompt_id = str(
            kwargs.get("prompt_id")
            or extra_info.get("prompt_id")
            or kwargs.get("uid")
            or f"{scenario}:{task_idx}"
        )
        traj_id = str(
            kwargs.get("traj_id")
            or extra_info.get("traj_id")
            or kwargs.get("session_id")
            or f"{scenario}:{task_idx}:0"
        )
        uid_raw = kwargs.get("uid") or extra_info.get("uid")
        uid = str(uid_raw) if uid_raw not in (None, "") else f"{prompt_id}:{traj_id}"
        # Rollout-level evidence key: never collapse n rollouts of one prompt
        # onto the prompt-level training uid.
        evidence_uid = f"{prompt_id}::{traj_id}"
        index_val = kwargs.get("index", extra_info.get("index", None))
        inject_5xx = bool(extra_info.get("force_5xx", False) or extra_info.get("inject_fault_5xx", False))
        if self._gate5b_inject_5xx() and (index_val is None or int(index_val) == 0):
            inject_5xx = True

        self._response_ids: list[int] = []
        self._response_mask: list[int] = []
        self._response_logprobs: list[float] = []
        self._response_tool_token_mask: list[int] = []
        self._response_topk_ids: list[list[int]] = []
        self._response_topk_log_probs: list[list[float]] = []
        self._response_support_complete: list[bool] = []
        self._turns: list[TurnSpan] = []
        self._tool_records: list[ToolCallRecord] = []
        prompt_ids: list[int] = []
        final_text = ""
        infra_flag = inject_5xx
        verifier_invoked = False
        verify_result: dict[str, Any] = {}
        traj_min_global_steps: int | None = None
        traj_max_global_steps: int | None = None
        traj_global_steps: int | None = None
        metrics: dict[str, Any] = {
            "generate_sequences": 0.0,
            "tool_calls": 0.0,
            "compute_score": 0.0,
            "num_preempted": -1,
        }
        env: AWMEnvClient | None = None
        output_obj: Any = None
        try:
            factory_kwargs: dict[str, Any] = {}
            for key, val in (
                ("shm_root", self.shm_root),
                ("base_url", self.base_url),
                ("transport", self.transport),
            ):
                if val is not None:
                    factory_kwargs[key] = val
            try:
                env = self.env_client_factory(**factory_kwargs)
            except TypeError:
                env = self.env_client_factory()
            if hasattr(env, "max_obs_chars") and self.max_tool_response_length > 0:
                env.max_obs_chars = int(self.max_tool_response_length)
            boundary_spec = (
                dict(extra_info.get("boundary_spec"))
                if isinstance(extra_info.get("boundary_spec"), dict)
                else {}
            )
            raw_prompt_task = ""
            if isinstance(raw_prompt, list):
                for msg in reversed(raw_prompt):
                    if isinstance(msg, dict) and str(msg.get("role", "")) == "user":
                        content = msg.get("content", "")
                        if isinstance(content, str) and content.strip():
                            raw_prompt_task = content
                            break
            boundary_task_variant = str(
                extra_info.get("task_variant")
                or extra_info.get("boundary_task_variant")
                or ""
            )
            if boundary_mode != "normal" and not boundary_task_variant:
                boundary_task_variant = raw_prompt_task
            offered_tools = extra_info.get("tools") if isinstance(extra_info.get("tools"), list) else None
            reset_kwargs: dict[str, Any] = {
                "scenario": str(scenario),
                "task_idx": int(task_idx),
                "boundary_mode": boundary_mode,
                "seed": seed,
                "boundary_spec": boundary_spec,
            }
            if boundary_task_variant:
                reset_kwargs["task_variant"] = boundary_task_variant
                reset_kwargs["task"] = boundary_task_variant
            if offered_tools:
                reset_kwargs["tools"] = list(offered_tools)
            try:
                reset_resp = env.reset(**reset_kwargs)
            except TypeError:
                # Backward compatibility with minimal injected test clients.
                fallback_kwargs = {
                    k: v
                    for k, v in reset_kwargs.items()
                    if k not in ("task_variant", "task", "tools")
                }
                try:
                    reset_resp = env.reset(**fallback_kwargs)
                except TypeError:
                    fallback_kwargs.pop("boundary_spec", None)
                    try:
                        reset_resp = env.reset(**fallback_kwargs)
                    except TypeError:
                        reset_resp = env.reset(str(scenario), int(task_idx))
            # Official OpenEnv protocol: reset() -> list_tools() schemas injected
            # into the Hermes chat template.  A failed/empty list_tools is
            # fail-closed except for the intentional tool_missing boundary.
            tools_schema: list[dict[str, Any]] = []
            tools_error: str | None = None
            list_tools_fn = getattr(env, "list_tools", None)
            if callable(list_tools_fn):
                try:
                    tools_schema = list(list_tools_fn() or [])
                except Exception as exc:  # noqa: BLE001
                    tools_error = f"{type(exc).__name__}: {exc}"
                    logger.warning("env.list_tools() failed", exc_info=True)
            if not tools_schema:
                tools_schema = list(reset_resp.get("tools") or extra_info.get("tools") or [])
            if not tools_schema and boundary_mode != "tool_missing":
                raise RuntimeError(
                    "gate5b fail-closed: list_tools/reset returned zero real AWM tool schemas"
                    + (f" ({tools_error})" if tools_error else "")
                )
            tools_schema = normalize_tool_schemas(tools_schema)
            task_text = str(reset_resp.get("task") or "")
            if boundary_mode != "normal" and (boundary_task_variant or raw_prompt_task):
                # Environment reset must not overwrite the Track-B task variant
                # (state_deficient / param_missing prompts) with the base task.
                task_text = boundary_task_variant or raw_prompt_task
            messages: list[dict[str, Any]] = [dict(m) for m in raw_prompt] if isinstance(raw_prompt, list) else []
            if not messages:
                messages = [{"role": "user", "content": task_text}]
            elif task_text:
                if messages[-1].get("role") == "user":
                    messages[-1] = {**messages[-1], "content": task_text}
                else:
                    messages.append({"role": "user", "content": task_text})
            if not any(m.get("role") == "system" for m in messages):
                messages.insert(0, {"role": "system", "content": self.system_prompt})
            self._last_prompt_text = ""
            self._last_tools_injected = False
            self._last_prompt_renderer = ""
            prompt_ids = await self._build_initial_prompt(messages, tools_schema)
            # Keep the exact rendered/compacted schema for CT context merges and
            # evidence fingerprints (not the pre-compaction raw schema).
            effective_tools_schema = list(getattr(self, "_last_rendered_tools", None) or tools_schema)
            tools_schema = effective_tools_schema
            tools_schema_count, tools_schema_sha256 = tool_schema_fingerprint(tools_schema)
            prompt_compaction = dict(self._last_prompt_compaction)
            prompt_token_count = len(prompt_ids)
            rendered_prompt_text = str(self._last_prompt_text or "")
            tools_injected = bool(tools_schema_count > 0 and self._last_tools_injected)
            if tools_schema_count > 0 and not tools_injected:
                raise RuntimeError(
                    "gate5b fail-closed: real AWM tool schemas from list_tools were not injected "
                    "into the chat template prompt"
                )
            rendered_prompt_preview = rendered_prompt_text[:1000]
            runtime_token_ids = list(prompt_ids)
            response_budget = int(self.response_length)

            if not infra_flag:
                for turn_idx in range(self.max_assistant_turns):
                    remaining = response_budget - len(self._response_mask)
                    if remaining <= 0:
                        break
                    request_id = f"gate5b-{prompt_id}-{traj_id}-{turn_idx}-{uuid4().hex[:8]}"
                    call_sampling_params = self._sampling_params_with_budget(sampling_params, remaining)
                    gen_res = await self._call_generator(
                        request_id=request_id,
                        prompt_ids=runtime_token_ids,
                        sampling_params=call_sampling_params,
                        priority=priority,
                    )
                    norm = self._normalize_generation(gen_res)
                    gen_extra = norm.get("extra_fields") or {}
                    gen_global_steps = gen_extra.get("global_steps")
                    gen_min_steps = gen_extra.get("min_global_steps", gen_global_steps)
                    gen_max_steps = gen_extra.get("max_global_steps", gen_global_steps)
                    if gen_global_steps is not None:
                        traj_global_steps = int(gen_global_steps)
                    if gen_min_steps is not None:
                        gen_min_int = int(gen_min_steps)
                        traj_min_global_steps = (
                            gen_min_int
                            if traj_min_global_steps is None
                            else min(traj_min_global_steps, gen_min_int)
                        )
                    if gen_max_steps is not None:
                        gen_max_int = int(gen_max_steps)
                        traj_max_global_steps = (
                            gen_max_int
                            if traj_max_global_steps is None
                            else max(traj_max_global_steps, gen_max_int)
                        )
                    token_ids = norm["token_ids"]
                    text = norm["text"]
                    if len(token_ids) > remaining:
                        raise RuntimeError(
                            "gate5b fail-closed: generator returned "
                            f"{len(token_ids)} tokens exceeding remaining response budget {remaining} "
                            f"(response_length={response_budget})"
                        )
                    if not token_ids:
                        if text:
                            messages.append({"role": "assistant", "content": text})
                        final_text = text or final_text
                        break
                    old_len = len(self._response_mask)
                    used_verl_merge = False
                    base_len = old_len
                    if hasattr(self, "ct_merge_assistant_token"):
                        try:
                            merge_result, new_mask, new_logprobs = await self.ct_merge_assistant_token(
                                runtime_token_ids,
                                token_ids,
                                self._response_mask,
                                self._response_logprobs if self._response_logprobs else None,
                                assistant_logprobs=norm["log_probs"],
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("ct_merge_assistant_token failed", exc_info=True)
                            raise RuntimeError(
                                "gate5b fail-closed: verl Continuous Token assistant merge failed; "
                                "refusing silent unaligned token append"
                            ) from exc
                        removed = int(getattr(merge_result, "removed_prefix_token_count", 0) or 0)
                        base_len = self._trim_removed_prefix_metadata(
                            removed, where="ct_merge_assistant_token"
                        )
                        runtime_token_ids = list(merge_result.token_ids)
                        self._response_mask = [int(x) for x in new_mask]
                        self._response_logprobs = (
                            [float(x) for x in new_logprobs] if new_logprobs is not None else [0.0] * len(new_mask)
                        )
                        used_verl_merge = True
                    if not used_verl_merge:
                        # CPU/unit-test path without verl's Continuous Token helper.
                        runtime_token_ids.extend(token_ids)
                        self._response_mask.extend([1] * len(token_ids))
                        lp = norm["log_probs"]
                        if lp is not None and len(lp) == len(token_ids):
                            self._response_logprobs.extend(float(x) for x in lp)
                        else:
                            self._response_logprobs.extend([0.0] * len(token_ids))
                    new_len = len(self._response_mask)
                    if new_len > response_budget:
                        raise RuntimeError(
                            "gate5b fail-closed: assistant merge exceeded response budget "
                            f"({new_len} > {response_budget})"
                        )
                    if new_len < base_len:
                        raise RuntimeError(
                            "gate5b fail-closed: assistant merge shrank response below surviving prefix "
                            f"({new_len} < {base_len})"
                        )
                    if len(runtime_token_ids) < new_len:
                        raise RuntimeError(
                            "gate5b fail-closed: runtime_token_ids shorter than response metadata after "
                            f"assistant merge ({len(runtime_token_ids)} < {new_len})"
                        )
                    added = new_len - base_len
                    if len(self._response_logprobs) < new_len:
                        self._response_logprobs.extend([0.0] * (new_len - len(self._response_logprobs)))
                    elif len(self._response_logprobs) > new_len:
                        self._response_logprobs = self._response_logprobs[:new_len]
                    self._response_ids = list(runtime_token_ids[-new_len:]) if new_len else []
                    self._response_tool_token_mask.extend([0] * added)
                    assistant_start = base_len
                    assistant_end = new_len
                    gen_rows = self._extract_gen_head_rows(norm)
                    self._append_topk_for_slice(self._response_mask[base_len:new_len], gen_rows)
                    self._assert_metadata_aligned("ct_merge_assistant_token")

                    budget_exhausted = new_len >= response_budget
                    calls, parse_errors = parse_hermes_tool_calls(text)
                    selected = calls[: self.max_parallel_calls] if self.max_parallel_calls > 0 else calls
                    assistant_msg: dict[str, Any] | None = None
                    if selected:
                        tool_calls_json: list[dict[str, Any]] = []
                        for j, (name, args) in enumerate(selected):
                            cid = f"call_{turn_idx}_{j}"
                            tool_calls_json.append(
                                {
                                    "id": cid,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": json.dumps(args, ensure_ascii=False, sort_keys=True),
                                    },
                                }
                            )
                        assistant_msg = {
                            "role": "assistant",
                            # Keep content free of raw <tool_call> tags: structured
                            # tool_calls carry the call; Qwen3's template renders them.
                            "content": clean_assistant_content(text),
                            "tool_calls": tool_calls_json,
                        }
                    if budget_exhausted:
                        if selected:
                            # Budget is exhausted after assistant merge: keep assistant tokens
                            # and message evidence, but do not execute tools or merge observations.
                            # No complete final answer exists within budget (task failure, not infra).
                            messages.append(assistant_msg)
                            self._turns.append(
                                TurnSpan(
                                    turn_idx=turn_idx,
                                    start_tok=assistant_start,
                                    end_tok=assistant_end,
                                    is_tool_turn=False,
                                    tool_records=[],
                                )
                            )
                            final_text = ""
                        else:
                            self._turns.append(
                                TurnSpan(
                                    turn_idx=turn_idx,
                                    start_tok=assistant_start,
                                    end_tok=assistant_end,
                                    is_tool_turn=False,
                                    tool_records=[],
                                )
                            )
                            if text:
                                messages.append(
                                    {"role": "assistant", "content": clean_assistant_content(text) or text}
                                )
                            final_text = text
                        break
                    turn_records: list[ToolCallRecord] = []
                    if selected:
                        for pos in range(assistant_start, assistant_end):
                            if self._response_mask[pos] == 1:
                                self._response_tool_token_mask[pos] = 1
                        messages.append(assistant_msg)
                        # Continuous Token must only append newly appended context
                        # (tool messages) after the generated assistant tokens that
                        # are already present in runtime_token_ids. Snapshot after
                        # appending the assistant message to avoid re-rendering and
                        # duplicating the assistant turn (TITO).
                        previous_messages = list(messages)
                        tool_messages: list[dict[str, Any]] = []
                        for j, (name, args) in enumerate(selected):
                            cid = f"call_{turn_idx}_{j}"
                            call_res = env.call_tool(name, args, turn_idx=turn_idx)
                            rec = call_res["record"]
                            turn_records.append(rec)
                            self._tool_records.append(rec)
                            if call_res.get("is_infra_5xx"):
                                infra_flag = True
                            obs_content = str(call_res.get("obs_text", ""))
                            if self.max_tool_response_length > 0 and len(obs_content) > self.max_tool_response_length:
                                obs_content = (
                                    obs_content[: self.max_tool_response_length] + "... [truncated]"
                                )
                            # Native Qwen3/Hermes protocol: tool observations stay
                            # role="tool" with raw content; the official chat template
                            # renders them as user <tool_response> turns exactly once.
                            tool_messages.append(
                                {
                                    "role": "tool",
                                    "content": obs_content,
                                    "tool_call_id": cid,
                                }
                            )
                        messages.extend(tool_messages)
                        obs_merged = False
                        if infra_flag:
                            break
                        if hasattr(self, "ct_merge_context_msg"):
                            try:
                                obs_prev_len = len(self._response_mask)
                                merge_result, new_mask, new_logprobs = await self.ct_merge_context_msg(
                                    previous_messages,
                                    messages,
                                    runtime_token_ids,
                                    self._response_mask,
                                    self._response_logprobs if self._response_logprobs else None,
                                    tools=tools_schema,
                                )
                                removed = int(getattr(merge_result, "removed_prefix_token_count", 0) or 0)
                                base_len = self._trim_removed_prefix_metadata(
                                    removed, where="ct_merge_context_msg"
                                )
                                runtime_token_ids = list(merge_result.token_ids)
                                self._response_mask = [int(x) for x in new_mask]
                                self._response_logprobs = (
                                    [float(x) for x in new_logprobs]
                                    if new_logprobs is not None
                                    else [0.0] * len(new_mask)
                                )
                                new_len = len(self._response_mask)
                                if base_len < 0 or new_len < base_len:
                                    raise RuntimeError(
                                        "gate5b fail-closed: context merge shrank response below surviving "
                                        f"prefix ({new_len} < {base_len})"
                                    )
                                if len(runtime_token_ids) < new_len:
                                    raise RuntimeError(
                                        "gate5b fail-closed: runtime_token_ids shorter than response metadata "
                                        f"after context merge ({len(runtime_token_ids)} < {new_len})"
                                    )
                                if any(int(bit) != 0 for bit in self._response_mask[base_len:new_len]):
                                    raise RuntimeError(
                                        "gate5b fail-closed: context merge appended non-observation mask bits"
                                    )
                                added_obs = new_len - base_len
                                self._response_tool_token_mask.extend([0] * added_obs)
                                self._response_ids = list(runtime_token_ids[-new_len:]) if new_len else []
                                self._append_dummy_obs_topk(added_obs)
                                if len(self._response_logprobs) < new_len:
                                    self._response_logprobs.extend(
                                        [0.0] * (new_len - len(self._response_logprobs))
                                    )
                                elif len(self._response_logprobs) > new_len:
                                    self._response_logprobs = self._response_logprobs[:new_len]
                                self._assert_metadata_aligned("ct_merge_context_msg")
                                obs_merged = True
                            except Exception as exc:  # noqa: BLE001
                                logger.warning("ct_merge_context_msg failed", exc_info=True)
                                raise RuntimeError(
                                    "gate5b fail-closed: Continuous Token context merge failed; "
                                    "refusing to append unformatted observation tokens"
                                ) from exc
                        if not obs_merged and not infra_flag:
                            # Fail closed: bare re-tokenization of observation text
                            # would desynchronize token-in-token-out prefixes.
                            raise RuntimeError(
                                "gate5b fail-closed: verl Continuous Token ct_merge_context_msg "
                                "is unavailable; refusing bare observation re-tokenization"
                            )
                        self._turns.append(
                            TurnSpan(
                                turn_idx=turn_idx,
                                start_tok=assistant_start,
                                end_tok=assistant_end,
                                is_tool_turn=True,
                                tool_records=turn_records,
                            )
                        )
                        final_text = ""
                        if infra_flag:
                            break
                        continue
                    self._turns.append(
                        TurnSpan(
                            turn_idx=turn_idx,
                            start_tok=assistant_start,
                            end_tok=assistant_end,
                            is_tool_turn=False,
                            tool_records=[],
                        )
                    )
                    if text:
                        messages.append({"role": "assistant", "content": clean_assistant_content(text) or text})
                    final_text = text
                    break

            self._truncate_response(response_budget)
            self._assert_metadata_aligned("pre_verify")
            verifier_mode = "code"
            verifier_spec = extra_info.get("verifier_spec")
            if isinstance(verifier_spec, dict) and verifier_spec.get("verifier_mode"):
                verifier_mode = str(verifier_spec["verifier_mode"])
            verify_attempted = False
            if not infra_flag:
                verify_attempted = True
                try:
                    verify_fn = getattr(env, "verify", None)
                    if callable(verify_fn):
                        verify_result = verify_fn(verifier_mode=verifier_mode, final_answer=final_text)
                    else:
                        verify_result = env.verify_terminal(final_answer=final_text)
                    verifier_invoked = bool(verify_result.get("verifier_invoked", True))
                    if verify_result.get("is_infra_5xx"):
                        infra_flag = True
                except Exception as exc:  # noqa: BLE001
                    logger.warning("verify failed: %s", exc)
                    infra_flag = True
                    verifier_invoked = False
                    verify_result = {}
            # Official OpenEnv lifecycle: verify() -> done(keep_session=False)
            # inside the outer try ... finally: env.close().
            if verify_attempted:
                done_fn = getattr(env, "done", None)
                if callable(done_fn):
                    try:
                        done_fn(keep_session=False)
                    except Exception:  # noqa: BLE001
                        logger.warning("env.done(keep_session=False) failed; finally close() still runs", exc_info=True)
            r_task_val = float(verify_result.get("r_task", 0.0)) if verify_result else 0.0
            ever_mutated = bool(
                verify_result.get("ever_mutated_db", getattr(env, "ever_mutated_db", False))
                if verify_result
                else getattr(env, "ever_mutated_db", False)
            )
            try:
                traj = env.record(
                    prompt_id=prompt_id,
                    traj_id=traj_id,
                    boundary_mode=boundary_mode,
                    response_len=len(self._response_ids),
                    response_mask=list(self._response_mask),
                    tool_token_mask=list(self._response_tool_token_mask),
                    turns=list(self._turns),
                    ever_mutated_db=ever_mutated,
                    final_answer=final_text,
                    r_task=r_task_val,
                    is_infra_5xx=infra_flag,
                    error_classifier_version=ERROR_CLASSIFIER_VERSION,
                )
            except Exception:  # noqa: BLE001
                from .gvpo_taca import TrajectoryRecord

                traj = TrajectoryRecord(
                    prompt_id=prompt_id,
                    traj_id=traj_id,
                    boundary_mode=boundary_mode,
                    r_task=r_task_val,
                    is_infra_5xx=infra_flag,
                    response_len=len(self._response_ids),
                    response_mask=list(self._response_mask),
                    tool_token_mask=list(self._response_tool_token_mask),
                    turns=list(self._turns),
                    ever_mutated_db=ever_mutated,
                    final_answer=final_text,
                    error_classifier_version=ERROR_CLASSIFIER_VERSION,
                )
            traj.tools_schema_count = int(tools_schema_count)
            traj.tools_schema_sha256 = str(tools_schema_sha256)
            traj.tools_injected_into_chat_template = bool(tools_injected)
            tool_records_payload = [asdict(r) if is_dataclass(r) else dict(r) for r in self._tool_records]
            had_halluc = bool(
                (verify_result.get("had_hallucinated_tool", False) if verify_result else False)
                or getattr(env, "had_hallucinated_tool", False)
                or any(getattr(r, "reward_type", "") == "tool_not_found" for r in self._tool_records)
            )
            verify_passed = False
            if verify_result:
                verify_passed = bool(
                    verify_result.get("verify_passed", verify_result.get("terminal_state_ok", r_task_val > 0.0))
                )
            inner_verify_result = verify_result.get("verify_result")
            verify_dump_payload = verify_result.get("verify_dump")
            if isinstance(inner_verify_result, dict) and inner_verify_result:
                verify_result_payload = dict(inner_verify_result)
            elif isinstance(verify_dump_payload, dict) and verify_dump_payload:
                verify_result_payload = dict(verify_dump_payload)
            elif isinstance(inner_verify_result, dict):
                verify_result_payload = dict(inner_verify_result)
            else:
                verify_result_payload = {}
            if (
                isinstance(verify_result_payload, dict)
                and verify_result.get("verifier_reward_type")
                and "reward_type" not in verify_result_payload
            ):
                verify_result_payload["reward_type"] = verify_result.get("verifier_reward_type")
            # Canonical Qwen3/Hermes messages: structured assistant tool_calls,
            # cleaned assistant content, role="tool" observations without a
            # pre-applied <tool_response> wrapper (template wraps exactly once).
            arm0_messages = canonicalize_qwen3_messages(messages)
            effective_boundary_spec = (
                dict(getattr(env, "boundary_spec", {}) or boundary_spec)
                if boundary_mode != "normal"
                else {}
            )
            extra_fields: dict[str, Any] = {
                "uid": uid,
                "evidence_uid": evidence_uid,
                "prompt_id": prompt_id,
                "traj_id": traj_id,
                "scenario": str(scenario),
                "task_idx": int(task_idx),
                "tool_records": tool_records_payload,
                "ever_mutated_db": bool(ever_mutated),
                "terminal_state_ok": bool(verify_result.get("terminal_state_ok", False)) if verify_result else False,
                "verify_passed": verify_passed,
                "verify_result": verify_result_payload,
                "verifier_invoked": bool(verifier_invoked),
                "awm_tool_calls_total": len(tool_records_payload),
                "infra_5xx": bool(infra_flag),
                "injected_5xx": bool(inject_5xx or extra_info.get("force_5xx", False)),
                "boundary_mode": boundary_mode,
                "boundary_spec": effective_boundary_spec,
                "task_variant": boundary_task_variant if boundary_mode != "normal" else None,
                "had_hallucinated_tool": had_halluc,
                "tools_schema_count": int(tools_schema_count),
                "tools_schema_sha256": str(tools_schema_sha256),
                "tools_injected_into_chat_template": bool(tools_injected),
                "rendered_prompt_preview": rendered_prompt_preview,
                "prompt_compaction": prompt_compaction,
                "messages": copy.deepcopy(messages),
                "arm0_messages": arm0_messages,
                "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                "gate5b_traj": trajectory_to_dict(traj),
                "turn_scores": [],
                "tool_rewards": [],
                "metrics": metrics,
            }
            if traj_min_global_steps is not None:
                extra_fields["min_global_steps"] = int(traj_min_global_steps)
            if traj_max_global_steps is not None:
                extra_fields["max_global_steps"] = int(traj_max_global_steps)
            if traj_global_steps is not None:
                extra_fields["global_steps"] = int(traj_global_steps)
            if self._response_topk_ids:
                extra_fields["response_topk_ids"] = np.asarray(self._response_topk_ids, dtype=np.int32)
                extra_fields["response_topk_log_probs"] = np.asarray(
                    self._response_topk_log_probs, dtype=np.float32
                )
                extra_fields["response_support_complete"] = np.asarray(
                    self._response_support_complete, dtype=np.bool_
                )
            topk_check_summary = self._summarize_topk_check()
            try:
                from .evidence_collector import append_trajectory_evidence

                append_trajectory_evidence(
                    {
                        "uid": uid,
                        "evidence_uid": evidence_uid,
                        "prompt_id": prompt_id,
                        "traj_id": traj_id,
                        "scenario": str(scenario),
                        "task_idx": int(task_idx),
                        "boundary_mode": boundary_mode,
                        "tool_calls_count": len(tool_records_payload),
                        "tool_records": tool_records_payload,
                        "gate5b_traj_present": isinstance(extra_fields.get("gate5b_traj"), dict),
                        "gate5b_traj": extra_fields.get("gate5b_traj"),
                        "verifier_invoked": bool(verifier_invoked),
                        "infra_5xx": bool(infra_flag),
                        "injected_5xx": bool(inject_5xx or extra_info.get("force_5xx", False)),
                        "r_task": float(verify_result["r_task"]) if verify_result and "r_task" in verify_result else None,
                        "tools_schema_count": int(tools_schema_count),
                        "tools_schema_sha256": str(tools_schema_sha256),
                        "tools_injected_into_chat_template": bool(tools_injected),
                        "rendered_prompt_preview": rendered_prompt_preview,
                        "prompt_compaction": prompt_compaction,
                        "boundary_spec": effective_boundary_spec,
                        "messages": copy.deepcopy(messages),
                        "arm0_messages": arm0_messages,
                        "topk_check": topk_check_summary,
                        "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                    }
                )
            except Exception:  # noqa: BLE001
                pass
            num_turns = len(self._turns) + 1
            response_logprobs = (
                list(self._response_logprobs)
                if any(abs(x) > 0.0 for x in self._response_logprobs)
                else None
            )
            if _VerlAgentLoopOutput is not None:
                # Real verl runtime: never swallow AgentLoopOutput/Metrics
                # construction errors into SimpleNamespace (AttributeError
                # later in AgentLoopWorkerTQ._agent_loop_postprocess).
                metrics_cls = _VerlAgentLoopMetrics
                if metrics_cls is None:
                    from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics as metrics_cls
                metrics_obj = metrics_cls(**metrics)
                return _VerlAgentLoopOutput(
                    prompt_ids=list(prompt_ids),
                    response_ids=list(self._response_ids),
                    response_mask=list(self._response_mask),
                    response_logprobs=response_logprobs,
                    multi_modal_data={},
                    mm_processor_kwargs=None,
                    mm_processor_output=None,
                    num_turns=num_turns,
                    metrics=metrics_obj,
                    extra_fields=extra_fields,
                )
            # CPU/unit-test path without verl installed.
            return SimpleNamespace(
                prompt_ids=list(prompt_ids),
                response_ids=list(self._response_ids),
                response_mask=list(self._response_mask),
                response_logprobs=response_logprobs,
                multi_modal_data={},
                num_turns=num_turns,
                metrics=metrics,
                extra_fields=extra_fields,
            )
        finally:
            if env is not None:
                try:
                    env.close()
                finally:
                    try:
                        self.last_shm_clean = env.assert_clean()
                    except Exception:  # noqa: BLE001
                        self.last_shm_clean = {"clean": False}

    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs: Any) -> Any:
        return await self._run_loop(sampling_params, priority, kwargs)


__all__ = [
    "AWMMCPAgentLoop",
    "SYSTEM_PROMPT",
    "_VerlAgentLoopMetrics",
    "_VerlAgentLoopOutput",
    "format_hermes_chat_prompt",
    "format_hermes_tools_block",
    "normalize_tool_schemas",
    "parse_hermes_tool_calls",
    "tool_schema_fingerprint",
]
