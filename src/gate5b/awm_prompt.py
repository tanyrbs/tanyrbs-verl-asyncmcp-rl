"""Shared AWM prompt, schema compaction, message canonicalization and budget helpers.

This module is intentionally dependency-free (stdlib only) so that the verl
agent loop, the offline evaluator / SFT data pipeline and local audits all use
the exact same Hermes/Qwen3 schema and message conventions.

Key conventions:
- Chat prompts use the native Qwen3/Hermes protocol: assistant tool calls are
  represented by structured ``tool_calls`` with a cleaned ``content`` field;
  tool observations use ``role="tool"`` with raw observation text.  Qwen3's
  official chat template wraps ``role="tool"`` as a user ``<tool_response>``
  turn when rendering, so callers must not pre-wrap the observation content
  (doing so would double-wrap it).
- Tool schemas are first rendered with the eval-aligned compaction profile
  (function description first line <= 96 chars; nested parameter schema
  descriptions <= 48 chars, dropping non-semantic JSON-schema metadata), then
  optionally with an aggressive profile (description <= 48 chars + stripped
  parameter descriptions) when a prompt exceeds the configured token cap.
- The prompt token cap is derived from the configured prompt length minus a
  configurable safety margin; explicit overrides are honoured but never hidden.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any, Mapping

SYSTEM_PROMPT = (
    "You are an accurate SQL/MCP database agent. Inspect schemas/records before modifying state. "
    "Avoid redundant identical tool calls. If required tools, parameters, or target records are missing, "
    "do NOT fabricate tools/placeholders or mutate the database — explain clearly or ask for clarification."
)

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
TOOL_RESPONSE_RE = re.compile(
    r"^\s*<tool_response>\s*(.*?)\s*</tool_response>\s*$", re.DOTALL
)

DEFAULT_PROMPT_LENGTH = 4096
DEFAULT_PROMPT_TOKEN_CAP_MARGIN = 256

MUTATING_TOOL_HINTS = (
    "create",
    "update",
    "delete",
    "remove",
    "add",
    "insert",
    "set",
    "schedule",
    "book",
    "submit",
    "cancel",
    "modify",
    "edit",
    "post",
    "put",
    "patch",
    "pay",
    "transfer",
    "assign",
    "approve",
    "close",
    "upgrade",
    "change",
    "enroll",
    "register",
    "order",
    "purchase",
    "complete",
    "write",
)


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    try:
        val = obj.get(key, default)
        if val is not None:
            return val
    except Exception:  # noqa: BLE001
        pass
    return getattr(obj, key, default)


# ---------------------------------------------------------------------------
# Tool schema normalization / compaction
# ---------------------------------------------------------------------------


def normalize_tool_schemas(tools: Any) -> list[dict[str, Any]]:
    """Canonicalize AWM/OpenAI tool schemas into ``{type,function}`` form."""
    out: list[dict[str, Any]] = []
    for t in tools or []:
        if isinstance(t, Mapping) and isinstance(t.get("function"), Mapping):
            fn = t["function"]
            name = str(fn.get("name", "") or "").strip()
            if not name:
                continue
            params = fn.get("parameters")
            if not isinstance(params, dict):
                params = {"type": "object", "properties": {}}
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": str(fn.get("description", "") or ""),
                        "parameters": params,
                    },
                }
            )
            continue
        if isinstance(t, Mapping):
            name = str(t.get("name", "") or "").strip()
            if not name:
                continue
            params = t.get("input_schema", t.get("parameters"))
            if not isinstance(params, dict):
                params = {"type": "object", "properties": {}}
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": str(t.get("description", "") or ""),
                        "parameters": params,
                    },
                }
            )
            continue
        # OpenEnv schema objects expose .name / .description / .input_schema.
        name = str(getattr(t, "name", "") or "").strip()
        if not name:
            continue
        params = getattr(t, "input_schema", None) or getattr(t, "parameters", None)
        if not isinstance(params, dict):
            params = {"type": "object", "properties": {}}
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(getattr(t, "description", "") or ""),
                    "parameters": params,
                },
            }
        )
    return out


def compact_json_schema(schema: Any, *, description_limit: int = 48) -> Any:
    """Recursive JSON-schema compaction aligned with the frozen eval harness."""
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    if "type" in schema:
        out["type"] = schema["type"]
    elif "anyOf" in schema:
        types = [
            x.get("type")
            for x in schema["anyOf"]
            if isinstance(x, dict) and x.get("type") != "null"
        ]
        if types:
            out["type"] = types[0]
    if "enum" in schema:
        out["enum"] = schema["enum"]
    if schema.get("description"):
        out["description"] = str(schema["description"]).split("\n")[0][:description_limit]
    if isinstance(schema.get("properties"), dict):
        out["properties"] = {
            k: compact_json_schema(v, description_limit=description_limit)
            for k, v in schema["properties"].items()
        }
    if "items" in schema:
        out["items"] = compact_json_schema(schema["items"], description_limit=description_limit)
    if schema.get("required"):
        out["required"] = schema["required"]
    return out


def make_openai_tool_schema(
    tools: Any,
    *,
    tool_description_limit: int = 96,
    schema_description_limit: int = 48,
) -> list[dict[str, Any]]:
    """Build eval-aligned OpenAI/Hermes tool schemas from raw AWM schemas.

    Mirrors ``eval_base_awm_unseen.make_openai_tool_schema``: first line of the
    tool description up to 96 chars and recursively compacted parameter schemas
    (description <= 48 chars).  Accepts OpenAI dicts, raw AWM dicts and objects.
    """
    out: list[dict[str, Any]] = []
    for item in normalize_tool_schemas(tools):
        fn = item["function"]
        desc = str(fn.get("description", "") or "").split("\n")[0][:tool_description_limit]
        params = compact_json_schema(
            fn.get("parameters", {"type": "object", "properties": {}}),
            description_limit=schema_description_limit,
        )
        out.append(
            {
                "type": "function",
                "function": {
                    "name": str(fn.get("name", "")),
                    "description": desc,
                    "parameters": params,
                },
            }
        )
    return out


def strip_schema_descriptions(value: Any) -> Any:
    """Remove descriptive/non-semantic JSON-schema metadata recursively."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key in {"description", "title", "examples", "additionalProperties", "$schema"}:
                continue
            out[key] = strip_schema_descriptions(item)
        return out
    if isinstance(value, list):
        return [strip_schema_descriptions(v) for v in value]
    return value


def compact_tool_schemas(
    tools: Any,
    *,
    description_limit: int = 48,
    strip_parameter_descriptions: bool = True,
) -> list[dict[str, Any]]:
    """Aggressive deterministic compaction used only when still over cap."""
    compacted: list[dict[str, Any]] = []
    for tool in normalize_tool_schemas(tools):
        item = copy.deepcopy(tool)
        fn = item.get("function") if isinstance(item, dict) else None
        if isinstance(fn, dict):
            fn["description"] = (
                str(fn.get("description", "") or "").split("\n")[0][:description_limit]
            )
            if isinstance(fn.get("parameters"), dict):
                if strip_parameter_descriptions:
                    fn["parameters"] = strip_schema_descriptions(fn["parameters"])
                else:
                    fn["parameters"] = compact_json_schema(
                        fn["parameters"], description_limit=description_limit
                    )
        compacted.append(item)
    return compacted


# ---------------------------------------------------------------------------
# Prompt budget
# ---------------------------------------------------------------------------


def derive_prompt_token_cap(
    prompt_length: Any,
    *,
    explicit_cap: Any = None,
    margin: Any = DEFAULT_PROMPT_TOKEN_CAP_MARGIN,
) -> int:
    """Derive the dynamic prompt cap from configured prompt length minus margin.

    An explicit cap (e.g. ``actor_rollout_ref.rollout.dynamic_prompt_token_cap``)
    wins over the derived value; invalid values fail closed at config parse time
    instead of silently truncating prompts.
    """
    if explicit_cap is not None and str(explicit_cap).strip() != "":
        try:
            cap = int(explicit_cap)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"dynamic_prompt_token_cap must be an integer, got {explicit_cap!r}") from exc
        if cap <= 0:
            raise ValueError(f"dynamic_prompt_token_cap must be positive, got {explicit_cap!r}")
        return cap
    try:
        plen = int(prompt_length)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"prompt_length must be a positive integer, got {prompt_length!r}") from exc
    if plen <= 0:
        raise ValueError(f"prompt_length must be positive, got {prompt_length!r}")
    try:
        margin_i = int(margin)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"prompt_token_cap_margin must be an integer, got {margin!r}") from exc
    # Keep the locked 4096->3840 margin (256) while scaling down gracefully for
    # shorter explicit test/validation prompt lengths.
    if margin_i == DEFAULT_PROMPT_TOKEN_CAP_MARGIN:
        margin_i = min(margin_i, max(1, plen // 16))
    if margin_i < 0 or margin_i >= plen:
        raise ValueError(
            f"prompt_token_cap_margin must satisfy 0 <= margin < prompt_length ({plen}), got {margin_i}"
        )
    return plen - margin_i


def resolve_prompt_budget(
    config: Any = None,
    rollout_cfg: Any = None,
    *,
    prompt_length: Any = None,
    explicit_cap: Any = None,
) -> dict[str, Any]:
    """Resolve prompt length / cap / source from trainer config."""
    cfg = config
    rollout = rollout_cfg if rollout_cfg is not None else _cfg_get(
        _cfg_get(cfg, "actor_rollout_ref", None), "rollout", None
    )
    data_cfg = _cfg_get(cfg, "data", None)
    gate5b_cfg = _cfg_get(cfg, "gate5b", None)

    plen = prompt_length
    if plen is None:
        plen = _cfg_get(rollout, "prompt_length", None)
    if plen is None:
        plen = _cfg_get(data_cfg, "max_prompt_length", None)
    if plen is None:
        plen = DEFAULT_PROMPT_LENGTH
    plen_i = int(plen)

    cap = explicit_cap
    source = "explicit_argument"
    if cap is None:
        cap = _cfg_get(rollout, "dynamic_prompt_token_cap", None)
        if cap is not None and str(cap).strip() != "":
            source = "rollout.dynamic_prompt_token_cap"
        else:
            cap = None
    if cap is None:
        for key in ("dynamic_prompt_token_cap", "prompt_token_cap"):
            val = _cfg_get(gate5b_cfg, key, None)
            if val is not None and str(val).strip() != "":
                cap = val
                source = f"gate5b.{key}"
                break
    margin = _cfg_get(gate5b_cfg, "prompt_token_cap_margin", DEFAULT_PROMPT_TOKEN_CAP_MARGIN)
    if cap is None:
        source = "derived_prompt_length_minus_margin"
        cap = derive_prompt_token_cap(plen_i, margin=margin)
    else:
        cap = derive_prompt_token_cap(plen_i, explicit_cap=cap)
    return {
        "prompt_length": plen_i,
        "prompt_token_cap": int(cap),
        "prompt_token_cap_source": source,
        "prompt_token_cap_margin": int(margin),
        "prompt_length_source": (
            "rollout.prompt_length" if _cfg_get(rollout, "prompt_length", None) is not None
            else ("data.max_prompt_length" if _cfg_get(data_cfg, "max_prompt_length", None) is not None else "default_4096")
        ),
    }


def resolve_prompt_token_cap(
    config: Any = None,
    rollout_cfg: Any = None,
    *,
    prompt_length: Any = None,
    explicit_cap: Any = None,
) -> int:
    return int(
        resolve_prompt_budget(
            config,
            rollout_cfg,
            prompt_length=prompt_length,
            explicit_cap=explicit_cap,
        )["prompt_token_cap"]
    )


# ---------------------------------------------------------------------------
# Message / tool-call helpers
# ---------------------------------------------------------------------------


def format_hermes_tools_block(tools: list[dict[str, Any]]) -> str:
    """Deterministic Hermes/Qwen3 ``<tools>...</tools>`` system block."""
    lines = ["<tools>"]
    for tool in tools:
        lines.append(json.dumps(tool, ensure_ascii=False, sort_keys=True))
    lines.append("</tools>")
    return "\n".join(lines)


def tool_schema_fingerprint(tools: list[dict[str, Any]]) -> tuple[int, str]:
    canon = json.dumps(tools, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return len(tools), hashlib.sha256(canon.encode("utf-8")).hexdigest()


def parse_hermes_tool_calls(text: str) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """Parse Hermes ``<tool_call>{"name":..., "arguments":...}</tool_call>`` blocks."""
    calls: list[tuple[str, dict[str, Any]]] = []
    errors: list[str] = []
    for raw in TOOL_CALL_RE.findall(text or ""):
        try:
            obj = json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"JSON decode error: {str(exc)[:120]}")
            continue
        if not isinstance(obj, dict) or "name" not in obj:
            errors.append(f"Missing 'name' key: {raw[:120]}")
            continue
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Non-JSON arguments string: {str(exc)[:120]}")
                continue
        if not isinstance(args, dict):
            errors.append(f"Arguments not dict: {type(args).__name__}")
            continue
        calls.append((str(obj["name"]), dict(args)))
    return calls, errors


def clean_assistant_content(text: Any) -> str:
    """Remove Hermes ``<tool_call>`` blocks from assistant text content."""
    cleaned = TOOL_CALL_RE.sub("", str(text or ""))
    return cleaned.strip()


def strip_tool_response_wrapper(content: Any) -> str:
    """Return raw tool observation text without a pre-applied wrapper."""
    s = str(content or "")
    m = TOOL_RESPONSE_RE.match(s)
    if m:
        return m.group(1).strip()
    stripped = s.strip()
    if stripped.startswith("<tool_response>") and stripped.endswith("</tool_response>"):
        return stripped[len("<tool_response>") : -len("</tool_response>")].strip()
    return s


def _normalize_structured_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw_calls, list):
        return out
    for idx, call in enumerate(raw_calls):
        if not isinstance(call, Mapping):
            continue
        fn = call.get("function") if isinstance(call.get("function"), Mapping) else {}
        name = str(fn.get("name", call.get("name", "")) or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments", call.get("arguments", {}))
        if isinstance(raw_args, str):
            args_str = raw_args
        else:
            args_str = json.dumps(raw_args if isinstance(raw_args, Mapping) else {}, ensure_ascii=False, sort_keys=True)
        cid = str(call.get("id") or f"call_{idx}")
        out.append(
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
    return out


def canonicalize_qwen3_messages(messages: Any) -> list[dict[str, Any]]:
    """Normalize messages into canonical Qwen3/Hermes multi-turn format.

    - Legacy assistant ``<tool_call>`` text is converted into structured
      ``tool_calls`` and stripped from ``content``.
    - Tool observations use ``role="tool"`` and raw content (no
      ``<tool_response>`` wrapper; Qwen3 template adds it exactly once).
    - Structured ``tool_calls`` / ``tool_call_id`` are preserved.
    """
    out: list[dict[str, Any]] = []
    if not isinstance(messages, list):
        return out
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role", "") or "")
        if role not in {"system", "user", "assistant", "tool"}:
            continue
        content_raw = msg.get("content", "")
        content = "" if content_raw is None else str(content_raw)
        item: dict[str, Any] = {"role": role, "content": content}
        if role == "assistant":
            calls = _normalize_structured_tool_calls(msg.get("tool_calls"))
            if not calls and "<tool_call>" in content and "</tool_call>" in content:
                parsed, _errors = parse_hermes_tool_calls(content)
                calls = [
                    {
                        "id": f"call_{idx}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(args, ensure_ascii=False, sort_keys=True),
                        },
                    }
                    for idx, (name, args) in enumerate(parsed)
                ]
            if calls:
                item["tool_calls"] = calls
                item["content"] = clean_assistant_content(content)
        elif role == "tool":
            item["content"] = strip_tool_response_wrapper(content)
            if msg.get("tool_call_id") is not None:
                item["tool_call_id"] = str(msg.get("tool_call_id"))
        out.append(item)
    return out


def message_has_tool_call(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, Mapping) or str(msg.get("role", "")) != "assistant":
            continue
        if _normalize_structured_tool_calls(msg.get("tool_calls")):
            return True
        content = str(msg.get("content", "") or "")
        if "<tool_call>" in content and "</tool_call>" in content:
            return True
    return False


def message_has_tool_response(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role", ""))
        content = str(msg.get("content", "") or "")
        if role == "tool" and content.strip():
            return True
        if role == "user" and "<tool_response>" in content and "</tool_response>" in content:
            return True
    return False


def format_hermes_chat_prompt(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> str:
    """Tokenizer-free deterministic Qwen3/Hermes chat prompt fallback."""
    msgs = [dict(m) for m in (messages or [])]
    tool_list = list(tools or [])
    if tool_list:
        block = format_hermes_tools_block(tool_list)
        sys_idx = next((i for i, m in enumerate(msgs) if str(m.get("role")) == "system"), None)
        if sys_idx is None:
            msgs.insert(0, {"role": "system", "content": block})
        else:
            content = str(msgs[sys_idx].get("content", "") or "")
            if "<tools>" not in content:
                msgs[sys_idx]["content"] = (content.rstrip() + "\n\n" + block).strip()
    lines: list[str] = []
    for m in msgs:
        role = str(m.get("role", "user") or "user")
        content = str(m.get("content", "") or "")
        if role == "tool":
            # Qwen3's official template renders role=tool as a user turn
            # containing a single <tool_response>...</tool_response> block.
            inner = strip_tool_response_wrapper(content)
            role = "user"
            content = f"<tool_response>\n{inner}\n</tool_response>"
        elif role == "assistant" and m.get("tool_calls"):
            rendered_calls: list[str] = []
            for call in _normalize_structured_tool_calls(m.get("tool_calls")):
                fn = call["function"]
                args_raw = fn["arguments"]
                try:
                    args_obj: Any = json.loads(args_raw)
                except Exception:  # noqa: BLE001
                    args_obj = args_raw
                rendered_calls.append(
                    "<tool_call>\n"
                    + json.dumps(
                        {"name": fn["name"], "arguments": args_obj},
                        ensure_ascii=False,
                    )
                    + "\n</tool_call>"
                )
            content = clean_assistant_content(content)
            if rendered_calls:
                content = "\n".join([c for c in (content, *rendered_calls) if c])
        lines.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    lines.append("<|im_start|>assistant\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Task/schema grounded tool selection (shared by boundary server / Arm 0)
# ---------------------------------------------------------------------------


def _tool_search_text(tool: Mapping[str, Any]) -> tuple[str, str]:
    fn = tool.get("function") if isinstance(tool.get("function"), Mapping) else tool
    name = str(fn.get("name", "") or "")
    desc = str(fn.get("description", "") or "")
    return name.lower(), desc.lower()


def _task_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9_]+", str(text or "").lower()) if len(w) >= 3}


def select_task_required_tool(
    task_text: str,
    tools: Any,
    *,
    preferred: list[str] | None = None,
) -> dict[str, Any] | None:
    """Deterministically pick the tool most likely required by the task.

    Grounded in the real runtime schema (names/descriptions) and the task text
    rather than lexicographic order.  Prefers mutating tools, then task-name
    verb/token overlap, then description overlap.  Returns ``None`` if no tool
    schemas are available.
    """
    normalized = normalize_tool_schemas(tools)
    if not normalized:
        return None
    names = []
    for t in normalized:
        name, _desc = _tool_search_text(t)
        if name:
            names.append(name)
    preferred_norm = [str(x).strip().lower() for x in (preferred or []) if str(x).strip()]
    for pref in preferred_norm:
        if pref in names:
            rec = next(t for t in normalized if _tool_search_text(t)[0] == pref)
            return {"name": pref, "score": 1e6, "reason": "preferred_requested_tool", "tools": rec}
    task_low = str(task_text or "").lower()
    words = _task_words(task_text)
    scored: list[tuple[float, str, str]] = []
    for t in normalized:
        name, desc = _tool_search_text(t)
        if not name:
            continue
        name_tokens = {p for p in re.split(r"[^a-z0-9]+", name) if len(p) >= 3}
        desc_tokens = _task_words(desc)
        score = 0.0
        reason_parts: list[str] = []
        if name in task_low:
            score += 8.0
            reason_parts.append("full_name_in_task")
        overlap = len(name_tokens & words)
        if overlap:
            score += 3.0 * overlap
            reason_parts.append(f"name_token_overlap={overlap}")
        desc_overlap = len(desc_tokens & words)
        if desc_overlap:
            score += min(3.0, 0.5 * desc_overlap)
            reason_parts.append(f"desc_token_overlap={desc_overlap}")
        for hint in MUTATING_TOOL_HINTS:
            if re.search(rf"\b{re.escape(hint)}(?:s|ed|ing)?\b", task_low) and (
                hint in name or hint in desc
            ):
                score += 4.0
                reason_parts.append(f"verb_hint={hint}")
                break
        if any(h in name for h in MUTATING_TOOL_HINTS) or any(
            h in desc for h in MUTATING_TOOL_HINTS
        ):
            score += 1.0
            reason_parts.append("mutating_hint")
        scored.append((score, name, ",".join(reason_parts) or "fallback_schema_order"))
    scored.sort(key=lambda x: (-x[0], x[1]))
    best_score, best_name, best_reason = scored[0]
    rec = next(t for t in normalized if _tool_search_text(t)[0] == best_name)
    return {
        "name": best_name,
        "score": float(best_score),
        "reason": best_reason or "fallback_schema_order",
        "tools": rec,
    }


__all__ = [
    "DEFAULT_PROMPT_LENGTH",
    "DEFAULT_PROMPT_TOKEN_CAP_MARGIN",
    "MUTATING_TOOL_HINTS",
    "SYSTEM_PROMPT",
    "TOOL_CALL_RE",
    "TOOL_RESPONSE_RE",
    "canonicalize_qwen3_messages",
    "clean_assistant_content",
    "compact_json_schema",
    "compact_tool_schemas",
    "derive_prompt_token_cap",
    "format_hermes_chat_prompt",
    "format_hermes_tools_block",
    "make_openai_tool_schema",
    "message_has_tool_call",
    "message_has_tool_response",
    "normalize_tool_schemas",
    "parse_hermes_tool_calls",
    "resolve_prompt_budget",
    "resolve_prompt_token_cap",
    "select_task_required_tool",
    "strip_schema_descriptions",
    "strip_tool_response_wrapper",
    "tool_schema_fingerprint",
]
