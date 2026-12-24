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

import asyncio
import copy
import hashlib
import inspect
import json
import logging
import math
import time
from dataclasses import asdict, is_dataclass
from functools import partial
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
except ModuleNotFoundError as exc:
    # CPU/unit-test path is only for a checkout where the pinned ``verl``
    # package is not on sys.path.  A missing dependency inside an installed
    # verl package must not silently degrade the runtime to fake CPU outputs.
    if not (exc.name == "verl" or (exc.name or "").startswith("verl.")):
        raise
    _VerlAgentLoopBase = None
    _VerlAgentLoopMetrics = None
    _VerlAgentLoopOutput = None
    _verl_register = None

from .awm_prompt import (
    SYSTEM_PROMPT,
    TOOL_CALL_RE,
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
from .tool_env import ensure_async_tool_env, truncate_obs_text

logger = logging.getLogger(__name__)


def _dummy_topk_row(k: int = 64) -> tuple[list[int], list[float]]:
    k_i = int(k)
    if k_i <= 0:
        raise RuntimeError(f"gate5b fail-closed: invalid top-k width {k!r}")
    return list(range(k_i)), [-math.log(k_i)] * k_i


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _json_safe_copy(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return copy.deepcopy(value)


def _json_safe_recursive(value: Any, depth: int = 0) -> Any:
    if depth > 20:
        return str(value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {
            str(k): _json_safe_recursive(v, depth + 1) for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe_recursive(v, depth + 1) for v in value]
    if hasattr(value, "item"):
        try:
            return _json_safe_recursive(value.item(), depth + 1)
        except Exception:  # noqa: BLE001
            pass
    if hasattr(value, "tolist"):
        try:
            return _json_safe_recursive(value.tolist(), depth + 1)
        except Exception:  # noqa: BLE001
            pass
    if is_dataclass(value):
        try:
            return _json_safe_recursive(asdict(value), depth + 1)
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def _json_safe_full(value: Any) -> Any:
    """Return a JSON-safe deep copy or None when value cannot be serialized."""
    safe = _json_safe_copy(value)
    if safe is not None or value is None:
        return safe
    try:
        return _json_safe_recursive(value)
    except Exception:  # noqa: BLE001
        return None


def _optional_int(value: Any) -> int | None:
    """Coerce optional turn metadata to int while preserving 0 (never use `or`)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _messages_digest(messages: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        messages,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _coerce_int_limit(name: str, raw: Any, *, min_value: int) -> int:
    if raw is None or isinstance(raw, bool):
        raise RuntimeError(
            f"gate5b fail-closed: {name} must be an integer >= {min_value}, got {raw!r}"
        )
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise RuntimeError(
                f"gate5b fail-closed: {name} must be an integer >= {min_value}, got {raw!r}"
            )
        value = int(raw)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise RuntimeError(
                f"gate5b fail-closed: {name} must be an integer >= {min_value}, got {raw!r}"
            )
        try:
            value = int(text)
        except ValueError as exc:
            raise RuntimeError(
                f"gate5b fail-closed: {name} must be an integer >= {min_value}, got {raw!r}"
            ) from exc
    else:
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"gate5b fail-closed: {name} must be an integer >= {min_value}, got {raw!r}"
            ) from exc
    if value < min_value:
        raise RuntimeError(
            f"gate5b fail-closed: {name} must be an integer >= {min_value}, got {raw!r}"
        )
    return value


def _call_kwargs_for(fn: Any, full_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return kwargs accepted by ``fn``; never retry calls on TypeError."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(full_kwargs)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(full_kwargs)
    return {k: v for k, v in full_kwargs.items() if k in params}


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
        return _verl_register(name)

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
        max_assistant_turns: int | None = None,
        max_parallel_calls: int | None = None,
        max_tool_response_length: int | None = None,
        env_client_factory: Any = None,
        env_executor: Any = None,
        generator: Any = None,
        shm_root: Any = None,
        base_url: str | None = None,
        transport: Any = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> None:
        if _VerlAgentLoopBase is not None:
            for key, explicit in (
                ("max_assistant_turns", max_assistant_turns),
                ("max_parallel_calls", max_parallel_calls),
                ("max_tool_response_length", max_tool_response_length),
            ):
                if explicit is not None:
                    raise RuntimeError(
                        "gate5b fail-closed: dual-source turn config: "
                        f"constructor/YAML passed {key}={explicit!r}; configure "
                        f"actor_rollout_ref.rollout.multi_turn.{key} instead"
                    )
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
            self.rollout_config = rollout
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
        mt = _cfg_get(rollout_cfg, "multi_turn", None) if rollout_cfg is not None else None

        def _resolve_loop_limit(
            name: str,
            explicit: Any,
            *,
            min_value: int,
            cpu_default: int | None = None,
        ) -> int:
            if explicit is not None:
                return _coerce_int_limit(name, explicit, min_value=min_value)
            if mt is not None:
                raw = _cfg_get(mt, name, None)
                if raw is not None:
                    return _coerce_int_limit(
                        f"actor_rollout_ref.rollout.multi_turn.{name}",
                        raw,
                        min_value=min_value,
                    )
            if cpu_default is not None and _VerlAgentLoopBase is None:
                return _coerce_int_limit(name, cpu_default, min_value=min_value)
            raise RuntimeError(
                "gate5b fail-closed: missing "
                f"actor_rollout_ref.rollout.multi_turn.{name}; refusing implicit default"
            )

        self.max_assistant_turns = _resolve_loop_limit(
            "max_assistant_turns", max_assistant_turns, min_value=1
        )
        self.max_parallel_calls = _resolve_loop_limit(
            "max_parallel_calls", max_parallel_calls, min_value=1
        )
        self.max_tool_response_length = _resolve_loop_limit(
            "max_tool_response_length",
            max_tool_response_length,
            min_value=0,
            cpu_default=1200,
        )
        budget = resolve_prompt_budget(self.config, rollout_cfg)
        self.prompt_length = int(budget["prompt_length"])
        self.response_length = int(
            _cfg_get(rollout_cfg, "response_length", None)
            or _cfg_get(_cfg_get(self.config, "data", None), "max_response_length", None)
            or 2048
        )
        gate5b_cfg = _cfg_get(self.config, "gate5b", None)
        raw_max_tokens_per_turn = (
            _cfg_get(gate5b_cfg, "max_tokens_per_turn", None)
            if gate5b_cfg is not None
            else None
        )
        if raw_max_tokens_per_turn is None:
            self.max_tokens_per_turn = 512
        else:
            self.max_tokens_per_turn = _coerce_int_limit(
                "gate5b.max_tokens_per_turn", raw_max_tokens_per_turn, min_value=1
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
        self.env_executor = env_executor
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
        self._last_truncation_receipt: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Config/tokenization helpers
    # ------------------------------------------------------------------
    def _gate5b_inject_5xx(self) -> bool:
        cfg = self.config
        gate5b = _cfg_get(cfg, "gate5b", None)
        if gate5b is None:
            return False
        return bool(_cfg_get(gate5b, "inject_fault_5xx", False))

    def _gate5b_include_first_404(self) -> bool:
        gate5b = _cfg_get(self.config, "gate5b", None)
        if gate5b is None:
            return False
        return bool(_cfg_get(gate5b, "include_first_404", False))

    def _require_tokenizer(self, where: str) -> Any:
        tok = self.tokenizer
        if tok is None:
            raise RuntimeError(
                f"gate5b fail-closed: {where}: tokenizer is required; refusing implicit fallback"
            )
        return tok

    def _encode_text(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise RuntimeError(
                f"gate5b fail-closed: _encode_text expects str, got {type(text).__name__}"
            )
        tok = self._require_tokenizer("_encode_text")
        encode = getattr(tok, "encode", None)
        if not callable(encode):
            raise RuntimeError("gate5b fail-closed: tokenizer.encode is missing or not callable")
        try:
            out = encode(text, add_special_tokens=False)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "gate5b fail-closed: tokenizer.encode failed; refusing byte/fallback tokenization: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if isinstance(out, dict):
            out = out.get("input_ids")
        if hasattr(out, "tolist"):
            out = out.tolist()
        if isinstance(out, list) and out and isinstance(out[0], list):
            out = out[0]
        if not isinstance(out, (list, tuple)) or not out:
            raise RuntimeError(
                "gate5b fail-closed: tokenizer.encode returned empty/non-list ids"
            )
        ids: list[int] = []
        for value in out:
            if isinstance(value, bool):
                raise RuntimeError("gate5b fail-closed: tokenizer.encode returned bool token id")
            try:
                ids.append(int(value))
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"gate5b fail-closed: tokenizer.encode returned non-integer id {value!r}"
                ) from exc
        return ids

    def _decode_ids(self, token_ids: list[int]) -> str:
        tok = self._require_tokenizer("_decode_ids")
        decode = getattr(tok, "decode", None)
        if not callable(decode):
            raise RuntimeError("gate5b fail-closed: tokenizer.decode is missing or not callable")
        clean_ids: list[int] = []
        for value in token_ids:
            if isinstance(value, bool):
                raise RuntimeError("gate5b fail-closed: _decode_ids received bool token id")
            try:
                clean_ids.append(int(value))
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"gate5b fail-closed: _decode_ids received non-integer id {value!r}"
                ) from exc
        try:
            out = decode(clean_ids, skip_special_tokens=False)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "gate5b fail-closed: tokenizer.decode failed; refusing fabricated text: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(out, str):
            raise RuntimeError(
                f"gate5b fail-closed: tokenizer.decode returned {type(out).__name__}, expected str"
            )
        return out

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
        return len(self._encode_text(text))

    def _compact_tool_schemas(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return _shared_compact_tool_schemas(tools, description_limit=48)

    def _render_once(
        self, messages: list[dict[str, Any]], tool_list: list[dict[str, Any]]
    ) -> tuple[str, bool, str]:
        tok = self._require_tokenizer("_render_once")
        act = getattr(tok, "apply_chat_template", None)
        if not callable(act):
            raise RuntimeError(
                "gate5b fail-closed: tokenizer.apply_chat_template is missing or not callable"
            )
        data_cfg = _cfg_get(self.config, "data", None)
        template_kwargs_raw = (
            _cfg_get(data_cfg, "apply_chat_template_kwargs", None)
            if data_cfg is not None
            else None
        )
        if template_kwargs_raw is None:
            template_kwargs: dict[str, Any] = {}
        elif isinstance(template_kwargs_raw, dict):
            template_kwargs = dict(template_kwargs_raw)
        elif hasattr(template_kwargs_raw, "items"):
            template_kwargs = {str(k): v for k, v in template_kwargs_raw.items()}
        else:
            raise RuntimeError(
                "gate5b fail-closed: data.apply_chat_template_kwargs must be a mapping, "
                f"got {type(template_kwargs_raw).__name__}"
            )
        try:
            rendered = act(
                messages,
                tools=tool_list or None,
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs,
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "gate5b fail-closed: tokenizer.apply_chat_template failed; refusing "
                f"deterministic Hermes runtime fallback: {type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(rendered, str) or not rendered.strip():
            raise RuntimeError(
                "gate5b fail-closed: tokenizer.apply_chat_template returned empty/non-string prompt"
            )
        if not self._tools_rendered_in_text(rendered, tool_list):
            raise RuntimeError(
                "gate5b fail-closed: tokenizer.apply_chat_template did not render all tools schemas "
                "into the prompt"
            )
        return rendered, bool(tool_list), "tokenizer_apply_chat_template"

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
        loop = asyncio.get_running_loop()
        if hasattr(self, "ct_build_initial_tokens"):
            preview_text, rendered_ok, renderer = await loop.run_in_executor(
                None, self._render_messages_text, messages, tools
            )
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
        return await loop.run_in_executor(None, self._encode_messages_fallback, messages, tools)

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
        call_kwargs = _call_kwargs_for(fn, full_kwargs)
        res = fn(**call_kwargs)
        if inspect.isawaitable(res):
            res = await res
        return res

    def _sampling_params_with_budget(
        self, sampling_params: dict[str, Any], remaining: int
    ) -> dict[str, Any]:
        """Return a per-call sampling-params copy capped to remaining + per-turn limit.

        The worker may share one sampling_params dict across concurrent sessions;
        never mutate it. Prefer an existing max_tokens key, then max_new_tokens,
        otherwise add max_tokens, and cap a positive existing limit with
        min(remaining, self.max_tokens_per_turn).
        """
        remaining_i = int(remaining)
        if remaining_i <= 0:
            raise ValueError(f"remaining response budget must be positive, got {remaining!r}")
        cap_i = min(remaining_i, int(self.max_tokens_per_turn))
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
        call_params[limit_key] = cap_i if existing is None else min(existing, cap_i)
        return call_params

    def _normalize_generation_parts(
        self, res: Any
    ) -> tuple[list[int], list[float], dict[str, Any], str | None, int | None]:
        missing = object()
        if isinstance(res, dict):
            raw_token_ids = res.get("token_ids", missing)
            log_probs = res.get("log_probs", missing)
            raw_extra = res.get("extra_fields", None)
            text = res.get("text", None)
            raw_num_preempted = res.get("num_preempted", None)
        else:
            raw_token_ids = getattr(res, "token_ids", missing)
            log_probs = getattr(res, "log_probs", missing)
            raw_extra = getattr(res, "extra_fields", None)
            text = getattr(res, "text", None)
            raw_num_preempted = getattr(res, "num_preempted", None)
        if raw_token_ids is missing or raw_token_ids is None:
            raise RuntimeError("gate5b fail-closed: generator output missing token_ids")
        if hasattr(raw_token_ids, "tolist"):
            raw_token_ids = raw_token_ids.tolist()
        if not isinstance(raw_token_ids, (list, tuple)) or not raw_token_ids:
            raise RuntimeError(
                "gate5b fail-closed: generator returned empty/non-list token_ids; refusing silent empty turn"
            )
        token_ids: list[int] = []
        for value in raw_token_ids:
            if isinstance(value, bool):
                raise RuntimeError("gate5b fail-closed: generator returned bool token id")
            try:
                token_ids.append(int(value))
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"gate5b fail-closed: generator returned non-integer token id {value!r}"
                ) from exc
        if log_probs is missing or log_probs is None:
            raise RuntimeError(
                "gate5b fail-closed: generator log_probs missing; refusing zero/None logprob fallback"
            )
        if hasattr(log_probs, "tolist"):
            log_probs = log_probs.tolist()
        if not isinstance(log_probs, (list, tuple)):
            raise RuntimeError(
                f"gate5b fail-closed: generator log_probs must be a sequence, got {type(log_probs).__name__}"
            )
        if len(log_probs) != len(token_ids):
            raise RuntimeError(
                "gate5b fail-closed: generator log_probs length mismatch "
                f"({len(log_probs)} != token_ids={len(token_ids)})"
            )
        clean_log_probs: list[float] = []
        for value in log_probs:
            parsed = _finite_float(value)
            if parsed is None:
                raise RuntimeError(
                    f"gate5b fail-closed: generator log_prob must be finite float, got {value!r}"
                )
            clean_log_probs.append(parsed)
        if raw_extra is None:
            extra: dict[str, Any] = {}
        elif isinstance(raw_extra, dict):
            extra = dict(raw_extra)
        else:
            raise RuntimeError(
                f"gate5b fail-closed: generator extra_fields must be dict, got {type(raw_extra).__name__}"
            )
        if text is None:
            text = extra.get("text")
        if not isinstance(text, str) and text is not None:
            raise RuntimeError(
                f"gate5b fail-closed: generation text must be str, got {type(text).__name__}"
            )
        num_preempted: int | None = None
        if (
            isinstance(raw_num_preempted, int)
            and not isinstance(raw_num_preempted, bool)
            and raw_num_preempted >= 0
        ):
            num_preempted = int(raw_num_preempted)
        return token_ids, clean_log_probs, extra, text, num_preempted

    def _normalize_generation(self, res: Any) -> dict[str, Any]:
        token_ids, clean_log_probs, extra, text, num_preempted = self._normalize_generation_parts(res)
        if text is None:
            text = self._decode_ids(token_ids)
        if not isinstance(text, str):
            raise RuntimeError(
                f"gate5b fail-closed: generation text must be str, got {type(text).__name__}"
            )
        return {
            "token_ids": token_ids,
            "log_probs": clean_log_probs,
            "extra_fields": extra,
            "text": text,
            "num_preempted": num_preempted,
        }

    async def _normalize_generation_async(self, res: Any) -> dict[str, Any]:
        token_ids, clean_log_probs, extra, text, num_preempted = self._normalize_generation_parts(res)
        if text is None:
            loop = asyncio.get_running_loop()
            text = await loop.run_in_executor(None, self._decode_ids, token_ids)
        if not isinstance(text, str):
            raise RuntimeError(
                f"gate5b fail-closed: generation text must be str, got {type(text).__name__}"
            )
        return {
            "token_ids": token_ids,
            "log_probs": clean_log_probs,
            "extra_fields": extra,
            "text": text,
            "num_preempted": num_preempted,
        }

    def _extract_gen_head_rows(
        self,
        norm: dict[str, Any],
        *,
        require_topk: bool = False,
    ) -> list[tuple[list[int], list[float], bool]]:
        extra = norm.get("extra_fields", {}) or {}
        ids_raw = extra.get("response_topk_ids")
        lp_raw = extra.get("response_topk_log_probs")
        if ids_raw is None and lp_raw is None:
            if require_topk:
                raise RuntimeError(
                    "gate5b fail-closed: sampler response_topk_ids/log_probs missing while "
                    "topk_log_probs was requested"
                )
            return []
        if ids_raw is None or lp_raw is None:
            raise RuntimeError(
                "gate5b fail-closed: sampler response_topk_ids and response_topk_log_probs "
                "must be provided together"
            )
        ids_arr = np.asarray(ids_raw)
        lp_arr = np.asarray(lp_raw, dtype=np.float32)
        if ids_arr.ndim == 1:
            ids_arr = ids_arr.reshape(1, -1)
        if lp_arr.ndim == 1:
            lp_arr = lp_arr.reshape(1, -1)
        if ids_arr.ndim != 2 or lp_arr.ndim != 2 or ids_arr.shape != lp_arr.shape:
            raise RuntimeError(
                "gate5b fail-closed: sampler top-k ids/log_probs shape mismatch "
                f"({tuple(ids_arr.shape)} vs {tuple(lp_arr.shape)})"
            )
        if ids_arr.shape[0] <= 0 or ids_arr.shape[1] <= 0:
            raise RuntimeError(
                f"gate5b fail-closed: invalid sampler top-k shape {tuple(ids_arr.shape)}"
            )
        if not np.issubdtype(ids_arr.dtype, np.integer):
            raise RuntimeError(
                f"gate5b fail-closed: sampler top-k ids dtype must be integer, got {ids_arr.dtype}"
            )
        if np.isnan(lp_arr).any() or np.isposinf(lp_arr).any():
            raise RuntimeError("gate5b fail-closed: sampler top-k log_probs contain NaN/+inf")
        comp_raw = extra.get("response_support_complete")
        if comp_raw is None:
            comp_arr = np.zeros((ids_arr.shape[0],), dtype=np.bool_)
        else:
            comp_arr = np.asarray(comp_raw, dtype=np.bool_).reshape(-1)
            if comp_arr.shape != (ids_arr.shape[0],):
                raise RuntimeError(
                    "gate5b fail-closed: response_support_complete length mismatch "
                    f"({comp_arr.shape[0]} != {ids_arr.shape[0]})"
                )
        rows: list[tuple[list[int], list[float], bool]] = []
        for i in range(ids_arr.shape[0]):
            rows.append(
                (
                    [int(x) for x in ids_arr[i].tolist()],
                    [float(x) for x in lp_arr[i].tolist()],
                    bool(comp_arr[i]),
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
        *,
        require_rows_for_mask1: bool = False,
    ) -> None:
        rows = list(gen_rows or [])
        widths = {len(row[0]) for row in rows}
        if len(widths) > 1:
            raise RuntimeError("gate5b fail-closed: inconsistent top-k width within generation rows")
        cursor = 0
        for bit in mask_slice:
            if not bit:
                ids_row, lp_row = _dummy_topk_row(
                    self._topk_width(rows if cursor < len(rows) else None)
                )
                self._response_topk_ids.append(ids_row)
                self._response_topk_log_probs.append(lp_row)
                self._response_support_complete.append(True)
                continue
            if cursor < len(rows):
                ids_row, lp_row, complete = rows[cursor]
                cursor += 1
                if self._response_topk_ids and len(ids_row) != len(self._response_topk_ids[0]):
                    raise RuntimeError("gate5b fail-closed: inconsistent top-k width across turns")
                self._response_topk_ids.append(list(ids_row))
                self._response_topk_log_probs.append(list(lp_row))
                self._response_support_complete.append(bool(complete))
            elif require_rows_for_mask1:
                raise RuntimeError(
                    "gate5b fail-closed: missing sampler top-k row for assistant response token "
                    f"(row_index={cursor}, mask_slice_len={len(mask_slice)})"
                )
            else:
                ids_row, lp_row = _dummy_topk_row(self._topk_width())
                self._response_topk_ids.append(ids_row)
                self._response_topk_log_probs.append(lp_row)
                self._response_support_complete.append(False)
        if rows and cursor != len(rows):
            raise RuntimeError(
                "gate5b fail-closed: sampler top-k rows do not match assistant tokens in merge slice "
                f"(rows={len(rows)}, consumed={cursor})"
            )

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
                    protocol_error=sp.protocol_error,
                    budget_truncated=sp.budget_truncated,
                    gen_global_steps=sp.gen_global_steps,
                    min_global_steps=sp.min_global_steps,
                    max_global_steps=sp.max_global_steps,
                    state_anchor=sp.state_anchor,
                    turn_signals=dict(sp.turn_signals or {}),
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
        self._assert_metadata_aligned("pre_truncate_response")
        old_len = len(self._response_mask)
        if old_len <= limit:
            return
        if limit <= 0:
            raise RuntimeError(
                "gate5b fail-closed: invalid response truncation limit="
                f"{limit} with response length={old_len}"
            )
        dropped_mask = self._response_mask[limit:]
        if any(int(bit) != 0 for bit in dropped_mask):
            raise RuntimeError(
                "gate5b fail-closed: refusing to truncate assistant response tokens "
                f"(response_length limit={limit}, response length={old_len})"
            )
        if len(self._response_logprobs) != old_len:
            raise RuntimeError(
                "gate5b fail-closed: response_logprobs length mismatch before truncation "
                f"({len(self._response_logprobs)} != {old_len})"
            )
        dropped = old_len - limit
        self._response_ids = self._response_ids[:limit]
        self._response_mask = self._response_mask[:limit]
        self._response_logprobs = self._response_logprobs[:limit]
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
                    protocol_error=sp.protocol_error,
                    budget_truncated=sp.budget_truncated,
                    gen_global_steps=sp.gen_global_steps,
                    min_global_steps=sp.min_global_steps,
                    max_global_steps=sp.max_global_steps,
                    state_anchor=sp.state_anchor,
                    turn_signals=dict(sp.turn_signals or {}),
                )
            )
        self._turns = clipped_turns
        self._assert_metadata_aligned("truncate_response")
        self._last_truncation_receipt = {
            "reason": "response_budget_tail_mask0_truncation",
            "limit": int(limit),
            "old_response_len": int(old_len),
            "new_response_len": int(limit),
            "dropped_tokens": int(dropped),
            "dropped_mask0_tokens": int(dropped),
        }

    async def _run_loop(self, sampling_params: dict[str, Any], priority: int, kwargs: dict[str, Any]) -> Any:
        loop = asyncio.get_running_loop()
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
        session_id_raw = kwargs.get("session_id")
        if session_id_raw is None:
            session_id_raw = extra_info.get("session_id")
        traj_id_raw = kwargs.get("traj_id")
        if traj_id_raw is None or traj_id_raw == "":
            traj_id_raw = extra_info.get("traj_id")
        if traj_id_raw is None or traj_id_raw == "":
            traj_id_raw = session_id_raw
        traj_id = (
            str(traj_id_raw)
            if traj_id_raw is not None and traj_id_raw != ""
            else f"{scenario}:{task_idx}:0"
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
        schema_sig = str(extra_info.get("schema_sig") or kwargs.get("schema_sig") or "")

        self._response_ids: list[int] = []
        self._response_mask: list[int] = []
        self._response_logprobs: list[float] = []
        self._response_tool_token_mask: list[int] = []
        self._response_topk_ids: list[list[int]] = []
        self._response_topk_log_probs: list[list[float]] = []
        self._response_support_complete: list[bool] = []
        self._turns: list[TurnSpan] = []
        self._tool_records: list[ToolCallRecord] = []
        self._last_truncation_receipt = None
        prompt_ids: list[int] = []
        final_text = ""
        task_used = ""
        tools_schema_for_evidence: list[dict[str, Any]] = []
        infra_flag = inject_5xx
        verifier_invoked = False
        verify_result: dict[str, Any] = {}
        verify_attempted = False
        state_check_attempted = False
        boundary_verify_skipped = False
        state_check_result: dict[str, Any] = {}
        protocol_errors: list[str] = []
        parse_errors_record: list[str] = []
        tool_calls_seen = 0
        budget_truncation: dict[str, Any] | None = None
        traj_min_global_steps: int | None = None
        traj_max_global_steps: int | None = None
        traj_global_steps: int | None = None
        turn_gen_global_steps: int | None = None
        turn_min_global_steps: int | None = None
        turn_max_global_steps: int | None = None
        num_preempted_acc: int | None = None
        # tool_calls accumulates call_tool + verify/state_check wall seconds.
        metrics: dict[str, Any] = {
            "generate_sequences": 0.0,
            "tool_calls": 0.0,
            "compute_score": 0.0,
            "num_preempted": -1,
        }
        env: Any = None
        try:
            factory_kwargs: dict[str, Any] = {}
            for key, val in (
                ("shm_root", self.shm_root),
                ("base_url", self.base_url),
                ("transport", self.transport),
            ):
                if val is not None:
                    factory_kwargs[key] = val
            env = self.env_client_factory(**_call_kwargs_for(self.env_client_factory, factory_kwargs))
            if hasattr(env, "max_obs_chars") and self.max_tool_response_length > 0:
                env.max_obs_chars = int(self.max_tool_response_length)
            env = ensure_async_tool_env(env, executor=self.env_executor)
            raw_env = getattr(env, "_env", env)
            is_wrapped_env = raw_env is not env

            async def _env_call(raw_name: str, async_name: str, *args: Any, **kwargs: Any) -> Any:
                afn = getattr(env, async_name, None)
                raw_fn = getattr(raw_env, raw_name, None)
                raw_supported = callable(raw_fn)
                if callable(afn) and (not is_wrapped_env or raw_supported):
                    return await afn(*args, **kwargs)
                if not raw_supported:
                    raise AttributeError(raw_name)
                fn = partial(raw_fn, **kwargs) if kwargs else raw_fn
                return await loop.run_in_executor(None, fn, *args)

            def _env_supports(raw_name: str, async_name: str) -> bool:
                if is_wrapped_env:
                    return callable(getattr(raw_env, raw_name, None))
                return callable(getattr(raw_env, raw_name, None)) or callable(
                    getattr(env, async_name, None)
                )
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
            raw_reset_fn = getattr(raw_env, "reset", None)
            if not callable(raw_reset_fn) and not is_wrapped_env:
                raw_reset_fn = getattr(raw_env, "areset", None)
            reset_kwargs_for_call = _call_kwargs_for(raw_reset_fn, reset_kwargs)
            reset_resp = await _env_call("reset", "areset", **reset_kwargs_for_call)
            if not isinstance(reset_resp, dict):
                raise RuntimeError(
                    "gate5b fail-closed: env.reset() must return a dict, got "
                    f"{type(reset_resp).__name__}"
                )
            # Official OpenEnv protocol: reset() -> list_tools() schemas injected
            # into the Hermes chat template.  A failed/empty list_tools is
            # fail-closed except for the intentional tool_missing boundary.
            tools_schema: list[dict[str, Any]] = []
            tools_error: str | None = None
            if _env_supports("list_tools", "alist_tools"):
                try:
                    tools_schema = list(await _env_call("list_tools", "alist_tools") or [])
                except Exception as exc:  # noqa: BLE001
                    tools_error = f"{type(exc).__name__}: {exc}"
                    logger.warning("env.list_tools() failed", exc_info=True)
                    if boundary_mode != "tool_missing":
                        raise RuntimeError(
                            "gate5b fail-closed: env.list_tools() failed; refusing stale/reset tool fallback"
                        ) from exc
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
            task_used = task_text if isinstance(task_text, str) and task_text.strip() else raw_prompt_task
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
            tools_schema_for_evidence = copy.deepcopy(tools_schema)
            tools_schema_count, tools_schema_sha256 = tool_schema_fingerprint(tools_schema_for_evidence)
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
            expect_topk = bool((sampling_params or {}).get("topk_log_probs"))
            max_turns_reached = False

            if not infra_flag:
                for turn_idx in range(self.max_assistant_turns):
                    remaining = response_budget - len(self._response_mask)
                    if remaining <= 0:
                        break
                    request_id = f"gate5b-{prompt_id}-{traj_id}-{turn_idx}-{uuid4().hex[:8]}"
                    call_sampling_params = self._sampling_params_with_budget(sampling_params, remaining)
                    gen_started = time.perf_counter()
                    try:
                        gen_res = await self._call_generator(
                            request_id=request_id,
                            prompt_ids=runtime_token_ids,
                            sampling_params=call_sampling_params,
                            priority=priority,
                        )
                    finally:
                        gen_elapsed = time.perf_counter() - gen_started
                        if math.isfinite(gen_elapsed) and gen_elapsed >= 0.0:
                            metrics["generate_sequences"] = (
                                float(metrics["generate_sequences"]) + gen_elapsed
                            )
                    norm = await self._normalize_generation_async(gen_res)
                    turn_preempted = norm.get("num_preempted")
                    if (
                        isinstance(turn_preempted, int)
                        and not isinstance(turn_preempted, bool)
                        and turn_preempted >= 0
                    ):
                        num_preempted_acc = (
                            int(turn_preempted)
                            if num_preempted_acc is None
                            else num_preempted_acc + int(turn_preempted)
                        )
                    gen_extra = norm.get("extra_fields") or {}
                    gen_global_steps_raw = _optional_int(gen_extra.get("global_steps"))
                    gen_min_steps_raw = _optional_int(gen_extra.get("min_global_steps"))
                    gen_max_steps_raw = _optional_int(gen_extra.get("max_global_steps"))
                    turn_gen_global_steps = (
                        gen_global_steps_raw
                        if gen_global_steps_raw is not None
                        else gen_max_steps_raw
                    )
                    turn_min_global_steps = gen_min_steps_raw
                    turn_max_global_steps = gen_max_steps_raw
                    gen_min_steps = (
                        gen_min_steps_raw
                        if gen_min_steps_raw is not None
                        else gen_global_steps_raw
                    )
                    gen_max_steps = (
                        gen_max_steps_raw
                        if gen_max_steps_raw is not None
                        else gen_global_steps_raw
                    )
                    if gen_global_steps_raw is not None:
                        traj_global_steps = int(gen_global_steps_raw)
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
                    old_len = len(self._response_mask)
                    used_verl_merge = False
                    base_len = old_len
                    if hasattr(self, "ct_merge_assistant_token"):
                        try:
                            merge_result, new_mask, new_logprobs = await self.ct_merge_assistant_token(
                                runtime_token_ids,
                                token_ids,
                                self._response_mask,
                                list(self._response_logprobs),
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
                        new_mask_list = [int(x) for x in new_mask]
                        if new_logprobs is None:
                            raise RuntimeError(
                                "gate5b fail-closed: ct_merge_assistant_token returned None logprobs; "
                                "refusing zero-fill fallback"
                            )
                        new_logprobs_list: list[float] = []
                        for value in new_logprobs:
                            parsed_lp = _finite_float(value)
                            if parsed_lp is None:
                                raise RuntimeError(
                                    "gate5b fail-closed: ct_merge_assistant_token returned non-finite "
                                    f"logprob {value!r}"
                                )
                            new_logprobs_list.append(parsed_lp)
                        if len(new_logprobs_list) != len(new_mask_list):
                            raise RuntimeError(
                                "gate5b fail-closed: ct_merge_assistant_token logprobs length mismatch "
                                f"({len(new_logprobs_list)} != mask_len={len(new_mask_list)})"
                            )
                        self._response_mask = new_mask_list
                        self._response_logprobs = new_logprobs_list
                        used_verl_merge = True
                    if not used_verl_merge:
                        # CPU/unit-test path without verl's Continuous Token helper.
                        lp = norm["log_probs"]
                        if lp is None or len(lp) != len(token_ids):
                            raise RuntimeError(
                                "gate5b fail-closed: non-CT assistant merge requires aligned logprobs"
                            )
                        runtime_token_ids.extend(token_ids)
                        self._response_mask.extend([1] * len(token_ids))
                        self._response_logprobs.extend(float(x) for x in lp)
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
                    if len(self._response_logprobs) != new_len:
                        raise RuntimeError(
                            "gate5b fail-closed: response_logprobs length mismatch after assistant merge "
                            f"({len(self._response_logprobs)} != {new_len})"
                        )
                    added = new_len - base_len
                    self._response_ids = list(runtime_token_ids[-new_len:]) if new_len else []
                    self._response_tool_token_mask.extend([0] * added)
                    assistant_start = base_len
                    assistant_end = new_len
                    gen_rows = self._extract_gen_head_rows(norm, require_topk=expect_topk)
                    self._append_topk_for_slice(
                        self._response_mask[base_len:new_len],
                        gen_rows,
                        require_rows_for_mask1=expect_topk,
                    )
                    self._assert_metadata_aligned("ct_merge_assistant_token")

                    budget_exhausted = new_len >= response_budget
                    calls, parse_errors = parse_hermes_tool_calls(text)
                    raw_open_tags = text.count("<tool_call>")
                    raw_close_tags = text.count("</tool_call>")
                    matched_blocks = len(TOOL_CALL_RE.findall(text))
                    tag_errors: list[str] = []
                    if raw_open_tags != matched_blocks or raw_close_tags != matched_blocks:
                        tag_errors.append(
                            "unmatched/unclosed tool_call tags: "
                            f"open={raw_open_tags}, close={raw_close_tags}, matched={matched_blocks}"
                        )
                    turn_protocol_errors = list(parse_errors) + tag_errors
                    if len(calls) > self.max_parallel_calls:
                        turn_protocol_errors.append(
                            "too_many_tool_calls: "
                            f"tool_calls_seen={len(calls)} > max_parallel_calls={self.max_parallel_calls}"
                        )
                    if turn_protocol_errors:
                        # Option A: model protocol failure, not an infra failure.
                        # Execute no tools, never feed malformed text to the verifier
                        # as a final answer, record raw malformed text only in evidence,
                        # then let the normal verifier score a task failure.
                        protocol_errors = list(turn_protocol_errors)
                        parse_errors_record = list(parse_errors) + list(tag_errors)
                        tool_calls_seen = len(calls)
                        proto_fault_start_tok: int | None = None
                        if assistant_end > assistant_start and self.max_parallel_calls >= 1:
                            try:
                                matches = list(TOOL_CALL_RE.finditer(text))
                                if len(matches) >= self.max_parallel_calls:
                                    prefix_end_char = matches[self.max_parallel_calls - 1].end()
                                    suffix_text = text[prefix_end_char:]
                                    if suffix_text.strip():
                                        prefix_calls, prefix_errs = parse_hermes_tool_calls(
                                            text[:prefix_end_char]
                                        )
                                        if (
                                            not prefix_errs
                                            and len(prefix_calls) == self.max_parallel_calls
                                        ):
                                            turn_tok_ids = self._response_ids[
                                                assistant_start:assistant_end
                                            ]
                                            lo, hi = 1, len(turn_tok_ids)
                                            found_k: int | None = None
                                            while lo <= hi:
                                                mid = (lo + hi) // 2
                                                prefix_dec = self._decode_ids(turn_tok_ids[:mid])
                                                if (
                                                    prefix_dec.count("</tool_call>")
                                                    >= self.max_parallel_calls
                                                ):
                                                    found_k = mid
                                                    hi = mid - 1
                                                else:
                                                    lo = mid + 1
                                            if found_k is not None:
                                                cand = assistant_start + found_k
                                                if (
                                                    assistant_start < cand < assistant_end
                                                    and any(self._response_mask[cand:assistant_end])
                                                ):
                                                    proto_fault_start_tok = cand
                            except Exception:  # noqa: BLE001
                                proto_fault_start_tok = None
                        self._turns.append(
                            TurnSpan(
                                turn_idx=turn_idx,
                                start_tok=assistant_start,
                                end_tok=assistant_end,
                                is_tool_turn=False,
                                tool_records=[],
                                protocol_error=True,
                                budget_truncated=False,
                                gen_global_steps=turn_gen_global_steps,
                                min_global_steps=turn_min_global_steps,
                                max_global_steps=turn_max_global_steps,
                                proto_fault_start_tok=proto_fault_start_tok,
                            )
                        )
                        if text:
                            messages.append({"role": "assistant", "content": text})
                        final_text = ""
                        break
                    selected = list(calls)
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
                        budget_truncation = {
                            "reason": "assistant_budget_exhausted",
                            "response_budget": int(response_budget),
                            "merged_response_len": int(new_len),
                            "remaining_tokens": int(max(0, response_budget - new_len)),
                            "selected_tool_calls": int(len(selected)),
                        }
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
                                    protocol_error=False,
                                    budget_truncated=True,
                                    gen_global_steps=turn_gen_global_steps,
                                    min_global_steps=turn_min_global_steps,
                                    max_global_steps=turn_max_global_steps,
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
                                    protocol_error=False,
                                    budget_truncated=True,
                                    gen_global_steps=turn_gen_global_steps,
                                    min_global_steps=turn_min_global_steps,
                                    max_global_steps=turn_max_global_steps,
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
                            call_started = time.perf_counter()
                            try:
                                call_res = await _env_call(
                                    "call_tool", "acall_tool", name, args, turn_idx=turn_idx
                                )
                            finally:
                                call_elapsed = time.perf_counter() - call_started
                                if math.isfinite(call_elapsed) and call_elapsed >= 0.0:
                                    metrics["tool_calls"] = (
                                        float(metrics["tool_calls"]) + call_elapsed
                                    )
                            rec = call_res["record"]
                            turn_records.append(rec)
                            self._tool_records.append(rec)
                            if call_res.get("is_infra_5xx"):
                                infra_flag = True
                            obs_content = str(call_res.get("obs_text", ""))
                            if self.max_tool_response_length > 0:
                                obs_content = truncate_obs_text(
                                    obs_content, int(self.max_tool_response_length)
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
                        budget_rollback_stop = False
                        if infra_flag:
                            break
                        if hasattr(self, "ct_merge_context_msg"):
                            pre_ctx_runtime_ids = list(runtime_token_ids)
                            pre_ctx_response_ids = list(self._response_ids)
                            pre_ctx_mask = list(self._response_mask)
                            pre_ctx_logprobs = list(self._response_logprobs)
                            pre_ctx_tool_token_mask = list(self._response_tool_token_mask)
                            pre_ctx_topk_ids = [list(row) for row in self._response_topk_ids]
                            pre_ctx_topk_lp = [list(row) for row in self._response_topk_log_probs]
                            pre_ctx_support = list(self._response_support_complete)
                            pre_ctx_turns = list(self._turns)
                            pre_ctx_len = len(self._response_mask)
                            try:
                                merge_result, new_mask, new_logprobs = await self.ct_merge_context_msg(
                                    previous_messages,
                                    messages,
                                    runtime_token_ids,
                                    self._response_mask,
                                    list(self._response_logprobs),
                                    tools=tools_schema,
                                )
                                removed = int(getattr(merge_result, "removed_prefix_token_count", 0) or 0)
                                base_len = self._trim_removed_prefix_metadata(
                                    removed, where="ct_merge_context_msg"
                                )
                                runtime_token_ids = list(merge_result.token_ids)
                                new_mask_list = [int(x) for x in new_mask]
                                if new_logprobs is None:
                                    raise RuntimeError(
                                        "gate5b fail-closed: ct_merge_context_msg returned None logprobs; "
                                        "refusing zero-fill fallback"
                                    )
                                new_logprobs_list: list[float] = []
                                for value in new_logprobs:
                                    parsed_lp = _finite_float(value)
                                    if parsed_lp is None:
                                        raise RuntimeError(
                                            "gate5b fail-closed: ct_merge_context_msg returned non-finite "
                                            f"logprob {value!r}"
                                        )
                                    new_logprobs_list.append(parsed_lp)
                                if len(new_logprobs_list) != len(new_mask_list):
                                    raise RuntimeError(
                                        "gate5b fail-closed: ct_merge_context_msg logprobs length mismatch "
                                        f"({len(new_logprobs_list)} != mask_len={len(new_mask_list)})"
                                    )
                                self._response_mask = new_mask_list
                                self._response_logprobs = new_logprobs_list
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
                                self._assert_metadata_aligned("ct_merge_context_msg")
                                if new_len > response_budget:
                                    if any(int(bit) != 0 for bit in self._response_mask[response_budget:]):
                                        raise RuntimeError(
                                            "gate5b fail-closed: observation budget overflow would drop "
                                            "assistant response tokens (mask1)"
                                        )
                                    # Roll back the whole observation append to the
                                    # pre-context boundary: messages/arm0_messages stay
                                    # aligned with response token/mask evidence.
                                    runtime_token_ids = pre_ctx_runtime_ids
                                    self._response_ids = pre_ctx_response_ids
                                    self._response_mask = pre_ctx_mask
                                    self._response_logprobs = pre_ctx_logprobs
                                    self._response_tool_token_mask = pre_ctx_tool_token_mask
                                    self._response_topk_ids = pre_ctx_topk_ids
                                    self._response_topk_log_probs = pre_ctx_topk_lp
                                    self._response_support_complete = pre_ctx_support
                                    self._turns = pre_ctx_turns
                                    messages = list(previous_messages)
                                    dropped_obs = max(0, new_len - pre_ctx_len)
                                    budget_truncation = {
                                        "reason": "observation_over_budget",
                                        "response_budget": int(response_budget),
                                        "merged_response_len": int(new_len),
                                        "rollback_boundary": int(pre_ctx_len),
                                        "dropped_observation_tokens": int(dropped_obs),
                                        "dropped_tokens": int(dropped_obs),
                                        "overflow_tokens": int(new_len - response_budget),
                                        "tool_records_kept": len(turn_records),
                                    }
                                    self._assert_metadata_aligned("context_merge_budget_rollback")
                                    obs_merged = True
                                    budget_rollback_stop = True
                                else:
                                    obs_merged = True
                            except Exception as exc:  # noqa: BLE001
                                if isinstance(exc, RuntimeError) and "gate5b fail-closed" in str(exc):
                                    raise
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
                                protocol_error=False,
                                budget_truncated=bool(budget_rollback_stop),
                                gen_global_steps=turn_gen_global_steps,
                                min_global_steps=turn_min_global_steps,
                                max_global_steps=turn_max_global_steps,
                            )
                        )
                        final_text = ""
                        if budget_rollback_stop or infra_flag:
                            break
                        if turn_idx == self.max_assistant_turns - 1:
                            max_turns_reached = True
                            break
                        continue
                    self._turns.append(
                        TurnSpan(
                            turn_idx=turn_idx,
                            start_tok=assistant_start,
                            end_tok=assistant_end,
                            is_tool_turn=False,
                            tool_records=[],
                            protocol_error=False,
                            budget_truncated=False,
                            gen_global_steps=turn_gen_global_steps,
                            min_global_steps=turn_min_global_steps,
                            max_global_steps=turn_max_global_steps,
                        )
                    )
                    if text:
                        messages.append({"role": "assistant", "content": clean_assistant_content(text) or text})
                    final_text = text
                    break

            self._truncate_response(response_budget)
            truncation_receipt = self._last_truncation_receipt
            self._assert_metadata_aligned("pre_verify")
            verifier_mode = "code"
            verifier_spec = extra_info.get("verifier_spec")
            if isinstance(verifier_spec, dict) and verifier_spec.get("verifier_mode"):
                verifier_mode = str(verifier_spec["verifier_mode"])
            verify_attempted = False
            if not infra_flag:
                if boundary_mode != "normal":
                    # Track B: never invoke the Track A task verifier; run only
                    # a read-only state_check for DB/session health.
                    boundary_verify_skipped = True
                    verifier_mode = "state_only"
                    verifier_invoked = False
                    verify_result = {}
                    state_check_attempted = True
                    has_state_check = _env_supports("state_check", "astate_check")
                    if has_state_check:
                        sc_started = time.perf_counter()
                        try:
                            sc_raw = await _env_call("state_check", "astate_check")
                            state_check_result = dict(sc_raw) if isinstance(sc_raw, dict) else {}
                            if state_check_result.get("is_infra_5xx"):
                                infra_flag = True
                                verify_result = {}
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("state_check failed: %s", exc)
                            infra_flag = True
                            verify_result = {}
                            state_check_result = {}
                        finally:
                            sc_elapsed = time.perf_counter() - sc_started
                            if math.isfinite(sc_elapsed) and sc_elapsed >= 0.0:
                                metrics["tool_calls"] = (
                                    float(metrics["tool_calls"]) + sc_elapsed
                                )
                else:
                    verify_attempted = True
                    boundary_verify_skipped = False
                    verify_started = time.perf_counter()
                    try:
                        raw_verify_fn = getattr(raw_env, "verify", None)
                        raw_verify_terminal_fn = getattr(raw_env, "verify_terminal", None)
                        env_averify_fn = getattr(env, "averify", None)
                        if callable(raw_verify_fn) or (
                            not is_wrapped_env and callable(env_averify_fn)
                        ):
                            verify_result = await _env_call(
                                "verify",
                                "averify",
                                verifier_mode=verifier_mode,
                                final_answer=final_text,
                            )
                        elif callable(raw_verify_terminal_fn):
                            vt_kwargs = _call_kwargs_for(
                                raw_verify_terminal_fn,
                                {"verifier_mode": verifier_mode, "final_answer": final_text},
                            )
                            verify_result = await loop.run_in_executor(
                                None, partial(raw_verify_terminal_fn, **vt_kwargs)
                            )
                        else:
                            raise AttributeError(
                                "env does not define verify/verify_terminal/averify"
                            )
                        if not isinstance(verify_result, dict):
                            raise RuntimeError(
                                "env.verify must return a dict, got "
                                f"{type(verify_result).__name__}"
                            )
                        verifier_invoked = bool(verify_result.get("verifier_invoked", True))
                        if verify_result.get("is_infra_5xx"):
                            infra_flag = True
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("verify failed: %s", exc)
                        infra_flag = True
                        verifier_invoked = False
                        verify_result = {}
                    finally:
                        verify_elapsed = time.perf_counter() - verify_started
                        if math.isfinite(verify_elapsed) and verify_elapsed >= 0.0:
                            metrics["tool_calls"] = (
                                float(metrics["tool_calls"]) + verify_elapsed
                            )
            # Official OpenEnv lifecycle: verify()/state_check() -> done(keep_session=False)
            # inside the outer try ... finally: env.aclose().
            if verify_attempted or state_check_attempted:
                if _env_supports("done", "adone"):
                    try:
                        await _env_call("done", "adone", keep_session=False)
                    except Exception:  # noqa: BLE001
                        logger.warning(
                            "env.done(keep_session=False) failed; finally aclose() still runs",
                            exc_info=True,
                        )
            r_task_evidence = _finite_float(verify_result.get("r_task")) if verify_result else None
            r_task_val = float(r_task_evidence) if r_task_evidence is not None else 0.0
            if verify_result:
                ever_mutated = bool(
                    verify_result.get("ever_mutated_db", getattr(env, "ever_mutated_db", False))
                )
            elif state_check_result:
                ever_mutated = bool(
                    state_check_result.get(
                        "ever_mutated_db", getattr(env, "ever_mutated_db", False)
                    )
                )
            else:
                ever_mutated = bool(getattr(env, "ever_mutated_db", False))
            if _env_supports("record", "arecord"):
                traj = await _env_call(
                    "record",
                    "arecord",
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
            else:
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
                or (
                    state_check_result.get("had_hallucinated_tool", False)
                    if state_check_result
                    else False
                )
                or getattr(env, "had_hallucinated_tool", False)
                or any(getattr(r, "reward_type", "") == "tool_not_found" for r in self._tool_records)
            )
            verify_passed = False
            if verify_result:
                verify_passed = bool(
                    verify_result.get("verify_passed", verify_result.get("terminal_state_ok", r_task_val > 0.0))
                )
            terminal_state_ok = bool(verify_result.get("terminal_state_ok", False)) if verify_result else False
            verifier_invoked_bool = bool(verifier_invoked)
            infra_5xx_bool = bool(infra_flag)
            injected_5xx_bool = bool(inject_5xx)
            verified = bool(
                boundary_mode == "normal"
                and verifier_invoked_bool
                and verify_passed
                and terminal_state_ok
                and r_task_evidence is not None
                and r_task_evidence > 0.0
                and not infra_5xx_bool
                and not injected_5xx_bool
                and not had_halluc
                and not protocol_errors
                and not budget_truncation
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
            safe_verify_result_payload = _json_safe_copy(verify_result_payload)
            if not isinstance(safe_verify_result_payload, dict):
                safe_verify_result_payload = {}
            raw_verify_result_safe = _json_safe_copy(verify_result) if verify_result else {}
            if not isinstance(raw_verify_result_safe, dict):
                raw_verify_result_safe = {}
            verify_result_for_evidence = (
                raw_verify_result_safe if raw_verify_result_safe else safe_verify_result_payload
            )
            raw_full_dump = (
                verify_result.get("verify_dump") if isinstance(verify_result, dict) else None
            )
            if isinstance(raw_full_dump, dict) and raw_full_dump:
                safe_full_dump = _json_safe_full(raw_full_dump)
            elif verify_result:
                safe_full_dump = _json_safe_full(verify_result)
            else:
                safe_full_dump = {}
            if not isinstance(safe_full_dump, dict):
                safe_full_dump = {}
            safe_state_check = _json_safe_full(state_check_result) if state_check_result else {}
            if not isinstance(safe_state_check, dict):
                safe_state_check = {}
            version_span = (
                int(traj_max_global_steps - traj_min_global_steps)
                if (traj_min_global_steps is not None and traj_max_global_steps is not None)
                else None
            )
            trajectory_spans = int(version_span + 1) if version_span is not None else None
            num_preempted_value = int(num_preempted_acc) if num_preempted_acc is not None else -1
            metrics["num_preempted"] = num_preempted_value
            session_id_safe = _json_safe_full(session_id_raw) if session_id_raw is not None else None
            if session_id_raw is not None and session_id_safe is None:
                session_id_safe = str(session_id_raw)
            # Canonical Qwen3/Hermes messages: structured assistant tool_calls,
            # cleaned assistant content, role="tool" observations without a
            # pre-applied <tool_response> wrapper (template wraps exactly once).
            arm0_messages = canonicalize_qwen3_messages(messages)
            messages_count = len(messages)
            arm0_messages_count = len(arm0_messages)
            messages_sha256 = _messages_digest(messages)
            arm0_messages_sha256 = _messages_digest(arm0_messages)
            alignment_receipt = {
                "response_len": len(self._response_ids),
                "response_mask_len": len(self._response_mask),
                "response_logprobs_len": len(self._response_logprobs),
                "response_tool_token_mask_len": len(self._response_tool_token_mask),
                "response_topk_len": len(self._response_topk_ids),
                "response_support_len": len(self._response_support_complete),
                "assistant_token_count": sum(1 for bit in self._response_mask if int(bit) == 1),
                "messages_count": messages_count,
                "arm0_messages_count": arm0_messages_count,
                "messages_sha256": messages_sha256,
                "arm0_messages_sha256": arm0_messages_sha256,
                "metadata_aligned": (
                    len(self._response_ids)
                    == len(self._response_mask)
                    == len(self._response_logprobs)
                    == len(self._response_tool_token_mask)
                    == len(self._response_topk_ids)
                    == len(self._response_topk_log_probs)
                    == len(self._response_support_complete)
                ),
                "budget_truncation_applied": bool(budget_truncation),
                "truncation_receipt": copy.deepcopy(truncation_receipt),
                "protocol_failure": bool(protocol_errors),
                "final_text_empty": final_text == "",
            }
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
                "session_id": session_id_safe,
                "scenario": str(scenario),
                "task_idx": int(task_idx),
                "task": task_used,
                "schema_sig": schema_sig,
                "r_task": r_task_evidence,
                "verified": verified,
                "tool_records": tool_records_payload,
                "ever_mutated_db": bool(ever_mutated),
                "terminal_state_ok": terminal_state_ok,
                "verify_passed": verify_passed,
                "verify_dump": copy.deepcopy(safe_full_dump),
                "verify_result": safe_verify_result_payload,
                "verifier_mode": verifier_mode,
                "verifier_invoked": verifier_invoked_bool,
                "boundary_verify_skipped": bool(boundary_verify_skipped),
                "state_check": copy.deepcopy(safe_state_check),
                "awm_tool_calls_total": len(tool_records_payload),
                "infra_5xx": infra_5xx_bool,
                "injected_5xx": injected_5xx_bool,
                "boundary_mode": boundary_mode,
                "boundary_spec": effective_boundary_spec,
                "task_variant": boundary_task_variant if boundary_mode != "normal" else None,
                "had_hallucinated_tool": had_halluc,
                "tools_schema_count": int(tools_schema_count),
                "tools_schema_sha256": str(tools_schema_sha256),
                "tools_injected_into_chat_template": bool(tools_injected),
                "rendered_prompt_preview": rendered_prompt_preview,
                "prompt_compaction": prompt_compaction,
                "messages_count": messages_count,
                "arm0_messages_count": arm0_messages_count,
                "messages_sha256": messages_sha256,
                "arm0_messages_sha256": arm0_messages_sha256,
                "evidence_alignment": alignment_receipt,
                "protocol_errors": list(protocol_errors),
                "parse_errors": list(parse_errors_record),
                "tool_calls_seen": int(tool_calls_seen),
                "max_parallel_calls": int(self.max_parallel_calls),
                "budget_truncation": copy.deepcopy(budget_truncation),
                "max_turns_reached": bool(max_turns_reached),
                "truncation_receipt": copy.deepcopy(truncation_receipt),
                "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                "include_first_404": bool(self._gate5b_include_first_404()),
                "gate5b_traj": trajectory_to_dict(traj),
                # Structured turn labels live in TurnSpan and reward_extra_info["turn_labels"]; keep legacy lists empty to avoid dual-source ambiguity.
                "turn_scores": [],
                "tool_rewards": [],
                "version_span": version_span,
                "num_preempted": int(num_preempted_value),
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
            topk_check_summary = await loop.run_in_executor(None, self._summarize_topk_check)
            try:
                from .evidence_collector import append_trajectory_evidence

                evidence_payload: dict[str, Any] = {
                    "uid": uid,
                    "evidence_uid": evidence_uid,
                    "prompt_id": prompt_id,
                    "traj_id": traj_id,
                    "session_id": session_id_safe,
                    "scenario": str(scenario),
                    "task_idx": int(task_idx),
                    "task": task_used,
                    "schema_sig": schema_sig,
                    "tools": copy.deepcopy(tools_schema_for_evidence),
                    "boundary_mode": boundary_mode,
                    "tool_calls_count": len(tool_records_payload),
                    "tool_records": tool_records_payload,
                    "gate5b_traj_present": isinstance(extra_fields.get("gate5b_traj"), dict),
                    "gate5b_traj": extra_fields.get("gate5b_traj"),
                    "verifier_invoked": verifier_invoked_bool,
                    "verify_passed": verify_passed,
                    "terminal_state_ok": terminal_state_ok,
                    "had_hallucinated_tool": had_halluc,
                    "verified": verified,
                    "infra_5xx": infra_5xx_bool,
                    "injected_5xx": injected_5xx_bool,
                    "r_task": r_task_evidence,
                    "verify_dump": copy.deepcopy(safe_full_dump),
                    "verifier_mode": verifier_mode,
                    "boundary_verify_skipped": bool(boundary_verify_skipped),
                    "state_check": copy.deepcopy(safe_state_check),
                    "verify_result": copy.deepcopy(verify_result_for_evidence),
                    "tools_schema_count": int(tools_schema_count),
                    "tools_schema_sha256": str(tools_schema_sha256),
                    "tools_injected_into_chat_template": bool(tools_injected),
                    "rendered_prompt_preview": rendered_prompt_preview,
                    "prompt_compaction": prompt_compaction,
                    "boundary_spec": effective_boundary_spec,
                    "messages": copy.deepcopy(messages),
                    "arm0_messages": arm0_messages,
                    "messages_count": messages_count,
                    "arm0_messages_count": arm0_messages_count,
                    "messages_sha256": messages_sha256,
                    "arm0_messages_sha256": arm0_messages_sha256,
                    "evidence_alignment": alignment_receipt,
                    "protocol_errors": list(protocol_errors),
                    "parse_errors": list(parse_errors_record),
                    "tool_calls_seen": int(tool_calls_seen),
                    "max_parallel_calls": int(self.max_parallel_calls),
                    "budget_truncation": copy.deepcopy(budget_truncation),
                    "max_turns_reached": bool(max_turns_reached),
                    "truncation_receipt": copy.deepcopy(truncation_receipt),
                    "topk_check": topk_check_summary,
                    "version_span": version_span,
                    "trajectory_spans": trajectory_spans,
                    "num_preempted": int(num_preempted_value),
                    "metrics": copy.deepcopy(metrics),
                    "error_classifier_version": ERROR_CLASSIFIER_VERSION,
                }
                if traj_min_global_steps is not None:
                    evidence_payload["min_global_steps"] = int(traj_min_global_steps)
                if traj_max_global_steps is not None:
                    evidence_payload["max_global_steps"] = int(traj_max_global_steps)
                if traj_global_steps is not None:
                    evidence_payload["global_steps"] = int(traj_global_steps)
                env_metrics_raw = getattr(env, "env_metrics", None)
                if isinstance(env_metrics_raw, dict):
                    safe_env_metrics = _json_safe_full(env_metrics_raw)
                    if isinstance(safe_env_metrics, dict):
                        evidence_payload["env_metrics"] = safe_env_metrics
                await loop.run_in_executor(None, append_trajectory_evidence, evidence_payload)
            except Exception:  # noqa: BLE001
                logger.warning("trajectory evidence append failed", exc_info=True)
            num_turns = len(self._turns) + 1
            if self._response_mask:
                if len(self._response_logprobs) != len(self._response_ids):
                    raise RuntimeError(
                        "gate5b fail-closed: response_logprobs length mismatch at output "
                        f"({len(self._response_logprobs)} != {len(self._response_ids)})"
                    )
                response_logprobs = list(self._response_logprobs)
            else:
                response_logprobs = None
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
                    aclose_fn = getattr(env, "aclose", None)
                    if callable(aclose_fn):
                        await aclose_fn()
                    else:
                        raw_close_fn = getattr(getattr(env, "_env", env), "close", None)
                        if callable(raw_close_fn):
                            await loop.run_in_executor(None, raw_close_fn)
                except Exception:  # noqa: BLE001
                    logger.warning("env cleanup aclose() failed", exc_info=True)
                try:
                    aassert_clean_fn = getattr(env, "aassert_clean", None)
                    if callable(aassert_clean_fn):
                        self.last_shm_clean = await aassert_clean_fn()
                    else:
                        raw_assert_clean_fn = getattr(
                            getattr(env, "_env", env), "assert_clean", None
                        )
                        if callable(raw_assert_clean_fn):
                            self.last_shm_clean = await loop.run_in_executor(
                                None, raw_assert_clean_fn
                            )
                        else:
                            self.last_shm_clean = {"clean": False}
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
