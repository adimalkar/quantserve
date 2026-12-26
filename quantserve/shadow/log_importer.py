"""Universal real-world LLM log importer for QuantServe Shadow & Replay.

Supports:
- OpenAI chat.completion logs (`{"messages": [...], "response": {<chat.completion>}}` or string response)
- Request/Response pairs (`{"request": {...}, "response": {...}, "latency_ms": ...}`)
- Anthropic Messages logs (`{"system": ..., "messages": [...], "tools": [...], "response": {<message>}}`)
- OpenAI Batch JSONL (auto-joins input + output lines by `custom_id`; clear error for output-only files)
- Native Claude Code session JSONL (`type: "user" | "assistant"` with `message` payloads)
- Native Codex rollout JSONL (`session_meta` / `turn_context` / `response_item` streams)
- Pretty-printed single JSON objects & JSON arrays (`.json`, including Hermes request dumps)
- Transcript-only JSONL (trailing `assistant` turn used as baseline)
- CSV (`prompt`/`input`/`user`, `response`/`expected_content`/`output`, optional `system`, `model`, `latency_ms`)
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from typing import Any, Dict, List, Optional, Tuple

from quantserve.shadow.anthropic import (
    anthropic_request_to_openai,
    extract_anthropic_response,
)
from quantserve.shadow.store import extract_forwarded_request_params

_FORWARDED_TOP_LEVEL_KEYS = (
    "response_format",
    "tool_choice",
    "stop",
    "top_p",
    "top_k",
    "seed",
    "parallel_tool_calls",
    "frequency_penalty",
    "presence_penalty",
    "reasoning_effort",
    "logit_bias",
    "max_tokens",
    "max_completion_tokens",
)


def _to_float_or_none(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if f >= 0.0 else None
    except (TypeError, ValueError):
        return None


def _to_int_nonneg(val: Any) -> int:
    if val is None or val == "":
        return 0
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return 0


def _is_anthropic_tools(tools: Any) -> bool:
    if not isinstance(tools, list) or not tools:
        return False
    return any(isinstance(t, dict) and "input_schema" in t and "function" not in t for t in tools)


def _has_anthropic_blocks(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    for m in messages:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("type") in {"tool_use", "tool_result", "thinking"}:
                    return True
                if isinstance(b, dict) and b.get("type") == "image" and isinstance(b.get("source"), dict):
                    return True
    return False


def _extract_baseline_from_response(
    raw_resp: Any,
) -> Tuple[str, List[Dict[str, Any]], Optional[str], int, int]:
    """Extract `(content, tool_calls, model, prompt_tokens, completion_tokens)` from any response object."""
    if raw_resp is None:
        return "", [], None, 0, 0

    if isinstance(raw_resp, str):
        return raw_resp, [], None, 0, 0

    # Anthropic content-block list directly
    if isinstance(raw_resp, list):
        text, tools, _, _ = extract_anthropic_response({"content": raw_resp})
        return text, tools, None, 0, 0

    if not isinstance(raw_resp, dict):
        return str(raw_resp), [], None, 0, 0

    # OpenAI Batch response wrapper: {"status_code": 200, "body": {<chat.completion>}}
    if "body" in raw_resp and isinstance(raw_resp["body"], dict):
        return _extract_baseline_from_response(raw_resp["body"])

    # OpenAI chat.completion object: {"choices": [{"message": {"content": ..., "tool_calls": ...}}], "usage": ...}
    if isinstance(raw_resp.get("choices"), list) and raw_resp["choices"]:
        ch0 = raw_resp["choices"][0] if isinstance(raw_resp["choices"][0], dict) else {}
        msg = ch0.get("message") if isinstance(ch0.get("message"), dict) else ch0
        content_raw = msg.get("content")
        if isinstance(content_raw, list):
            parts = [
                str(b.get("text") or "")
                for b in content_raw
                if isinstance(b, dict) and b.get("type") in {"text", "output_text"}
            ]
            content = "\n".join(p for p in parts if p)
        else:
            content = str(content_raw or "")
        tcalls = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []
        usage = raw_resp.get("usage") if isinstance(raw_resp.get("usage"), dict) else {}
        p_tok = _to_int_nonneg(usage.get("prompt_tokens") or usage.get("input_tokens"))
        c_tok = _to_int_nonneg(usage.get("completion_tokens") or usage.get("output_tokens"))
        model = str(raw_resp["model"]) if raw_resp.get("model") else None
        return content, tcalls, model, p_tok, c_tok

    # Anthropic message object: {"type": "message", "content": [...], "usage": {...}}
    if raw_resp.get("type") == "message" or (
        isinstance(raw_resp.get("content"), list)
        and any(isinstance(b, dict) and b.get("type") in {"text", "tool_use", "thinking"} for b in raw_resp["content"])
    ):
        text, tools, _in_tok, _out_tok = extract_anthropic_response(raw_resp)
        total_in, out_tok, _cr, _cc = _extract_anthropic_usage_totals(raw_resp.get("usage"))
        model = str(raw_resp["model"]) if raw_resp.get("model") else None
        return text, tools, model, total_in, out_tok

    # Single OpenAI assistant message dict: {"role": "assistant", "content": ..., "tool_calls": ...}
    if "content" in raw_resp or "tool_calls" in raw_resp:
        c = raw_resp.get("content")
        text = str(c or "") if not isinstance(c, list) else extract_anthropic_response({"content": c})[0]
        tcalls = raw_resp.get("tool_calls") if isinstance(raw_resp.get("tool_calls"), list) else []
        usage = raw_resp.get("usage") if isinstance(raw_resp.get("usage"), dict) else {}
        p_tok = _to_int_nonneg(usage.get("prompt_tokens") or usage.get("input_tokens"))
        c_tok = _to_int_nonneg(usage.get("completion_tokens") or usage.get("output_tokens"))
        model = str(raw_resp["model"]) if raw_resp.get("model") else None
        return text, tcalls, model, p_tok, c_tok

    return "", [], None, 0, 0


def _normalize_single_record(
    lineno: int,
    obj: Dict[str, Any],
    warnings: List[str],
) -> Optional[Dict[str, Any]]:
    """Normalize a single OpenAI, Anthropic, request/response, Hermes, or transcript record."""
    # Unwrap Hermes HTTP request dump: {"request": {"method", "url", "headers", "body": {...}}, "error": ...}
    req_obj: Dict[str, Any] = obj
    resp_obj: Any = None
    is_hermes_dump = False
    if isinstance(obj.get("request"), dict):
        raw_req = obj["request"]
        if isinstance(raw_req.get("body"), dict):
            req_obj = raw_req["body"]
            is_hermes_dump = True
        else:
            req_obj = raw_req
        resp_obj = obj.get("response")
    elif "response" in obj:
        resp_obj = obj.get("response")

    # Detect Anthropic-shaped request (top-level system, Anthropic content blocks, or Anthropic input_schema tools)
    is_anth_req = (
        ("system" in req_obj and req_obj.get("system") is not None)
        or _is_anthropic_tools(req_obj.get("tools"))
        or _has_anthropic_blocks(req_obj.get("messages"))
        or (isinstance(resp_obj, dict) and resp_obj.get("type") == "message")
    )

    tools: Optional[List[Dict[str, Any]]] = None
    extra_params: Dict[str, Any] = {}
    temperature = req_obj.get("temperature") if req_obj.get("temperature") is not None else obj.get("temperature")

    if is_anth_req and isinstance(req_obj.get("messages"), list):
        norm = anthropic_request_to_openai(req_obj)
        msgs = list(norm["messages"])
        tools = norm.get("tools")
        if norm.get("max_tokens") is not None:
            extra_params["max_tokens"] = norm["max_tokens"]
        if req_obj.get("top_p") is not None:
            extra_params["top_p"] = req_obj["top_p"]
        if req_obj.get("top_k") is not None:
            extra_params["top_k"] = req_obj["top_k"]
        if req_obj.get("stop_sequences"):
            extra_params["stop"] = req_obj["stop_sequences"]
        if norm.get("tool_choice") is not None:
            extra_params["tool_choice"] = norm["tool_choice"]
        if norm.get("parallel_tool_calls") is not None:
            extra_params["parallel_tool_calls"] = norm["parallel_tool_calls"]
        if norm.get("response_format") is not None:
            extra_params["response_format"] = norm["response_format"]
    elif isinstance(req_obj.get("messages"), list):
        msgs = list(req_obj["messages"])
        tools = req_obj.get("tools") if isinstance(req_obj.get("tools"), list) else None
    elif "prompt" in req_obj:
        msgs = [{"role": "user", "content": str(req_obj["prompt"])}]
        tools = req_obj.get("tools") if isinstance(req_obj.get("tools"), list) else None
    elif "input" in req_obj:
        raw_in = req_obj["input"]
        if isinstance(raw_in, list) and all(isinstance(x, dict) and "role" in x for x in raw_in):
            msgs = list(raw_in)
        else:
            msgs = [{"role": "user", "content": str(raw_in)}]
        tools = req_obj.get("tools") if isinstance(req_obj.get("tools"), list) else None
    else:
        warnings.append(f"Line {lineno}: missing 'messages', 'prompt', or 'input'")
        return None

    # Extract forwarded request params from nested extra_params, request object, and top-level object
    for src in (
        obj.get("extra_params") if isinstance(obj.get("extra_params"), dict) else None,
        req_obj if req_obj is not obj else None,
    ):
        if isinstance(src, dict):
            for k, v in extract_forwarded_request_params(src).items():
                if k not in {"id", "response", "request", "metadata", "expected_content", "expected_tool_calls", "primary_content", "primary_model", "output", "prompt", "input", "latency_ms", "e2e_ms", "primary_e2e_ms", "cost_usd", "primary_cost_usd", "error", "custom_id", "timestamp", "session_id", "reason", "output_config", "thinking", "stop_sequences"}:
                    extra_params.setdefault(k, v)
    for pkey in _FORWARDED_TOP_LEVEL_KEYS:
        if pkey in req_obj and req_obj[pkey] is not None and pkey not in extra_params:
            extra_params[pkey] = req_obj[pkey]
        elif pkey in obj and obj[pkey] is not None and pkey not in extra_params:
            extra_params[pkey] = obj[pkey]

    # Extract baseline content, tool calls, model, and usage tokens
    expected_content = ""
    expected_tool_calls: List[Dict[str, Any]] = []
    resp_model: Optional[str] = None
    p_tok = _to_int_nonneg(obj.get("prompt_tokens") or obj.get("primary_prompt_tokens"))
    c_tok = _to_int_nonneg(obj.get("completion_tokens") or obj.get("primary_completion_tokens"))

    if resp_obj is not None:
        r_content, r_tools, r_model, r_ptok, r_ctok = _extract_baseline_from_response(resp_obj)
        expected_content = r_content
        expected_tool_calls = r_tools
        resp_model = r_model
        if r_ptok > 0:
            p_tok = r_ptok
        if r_ctok > 0:
            c_tok = r_ctok
    elif isinstance(obj.get("primary"), dict):
        p_obj = obj["primary"]
        r_content, r_tools, r_model, r_ptok, r_ctok = _extract_baseline_from_response(p_obj)
        expected_content = r_content
        expected_tool_calls = r_tools
        resp_model = r_model
        p_tok = r_ptok or _to_int_nonneg(p_obj.get("prompt_tokens"))
        c_tok = r_ctok or _to_int_nonneg(p_obj.get("completion_tokens"))
    else:
        raw_exp = obj.get("expected_content")
        if raw_exp is None:
            raw_exp = obj.get("primary_content")
        if raw_exp is None:
            raw_exp = obj.get("output")
        if raw_exp is not None:
            expected_content, r_tools, r_model, r_ptok, r_ctok = _extract_baseline_from_response(raw_exp)
            if r_tools:
                expected_tool_calls = r_tools
            if r_model:
                resp_model = r_model
            if r_ptok > 0:
                p_tok = r_ptok
            if r_ctok > 0:
                c_tok = r_ctok

    if not expected_tool_calls:
        raw_tc = obj.get("expected_tool_calls") or obj.get("primary_tool_calls") or obj.get("tool_calls")
        if isinstance(raw_tc, list):
            expected_tool_calls = raw_tc

    # QA-19 / QA-45: Transcript-only records where the baseline is the trailing assistant turn
    trailing_asst_empty = False
    if not expected_content.strip() and not expected_tool_calls:
        if len(msgs) >= 2 and isinstance(msgs[-1], dict) and str(msgs[-1].get("role") or "").lower() == "assistant":
            last_asst = msgs[-1]
            asst_content, asst_tools, _, _, _ = _extract_baseline_from_response(last_asst)
            if asst_content.strip() or asst_tools:
                expected_content = asst_content
                expected_tool_calls = asst_tools
                msgs = msgs[:-1]
            else:
                trailing_asst_empty = True

    if not expected_content.strip() and not expected_tool_calls:
        if is_hermes_dump and obj.get("error"):
            reason = obj.get("reason") or "request error"
            warnings.append(
                f"Line {lineno}: Hermes error request dump ({reason}) has no baseline assistant response to compare against; skipped"
            )
        elif trailing_asst_empty:
            warnings.append(
                f"Line {lineno}: trailing 'assistant' turn is empty (truncated baseline?); skipped"
            )
        else:
            warnings.append(
                f"Line {lineno}: missing baseline response (provide 'response'/'expected_content' or end 'messages' with an 'assistant' turn); skipped"
            )
        return None

    p_dict = obj.get("primary") if isinstance(obj.get("primary"), dict) else {}
    primary_model = str(
        resp_model
        or p_dict.get("model")
        or req_obj.get("model")
        or obj.get("model")
        or obj.get("primary_model")
        or "uploaded-baseline"
    )
    latency_ms = _to_float_or_none(
        obj.get("primary_e2e_ms")
        if obj.get("primary_e2e_ms") is not None
        else (
            p_dict.get("e2e_ms")
            if p_dict.get("e2e_ms") is not None
            else (obj.get("latency_ms") if obj.get("latency_ms") is not None else obj.get("e2e_ms"))
        )
    )
    cost_usd = _to_float_or_none(
        obj.get("primary_cost_usd")
        if obj.get("primary_cost_usd") is not None
        else (p_dict.get("cost_usd") if p_dict.get("cost_usd") is not None else obj.get("cost_usd"))
    )

    return {
        "id": obj.get("id") or obj.get("custom_id"),
        "messages": msgs,
        "tools": tools,
        "temperature": temperature,
        "extra_params": extra_params or None,
        "expected_content": expected_content,
        "expected_tool_calls": expected_tool_calls,
        "primary_model": primary_model,
        "primary_e2e_ms": latency_ms,
        "primary_prompt_tokens": p_tok,
        "primary_completion_tokens": c_tok,
        "primary_cost_usd": cost_usd,
    }


_CLAUDE_CODE_BUILTIN_TOOLS: Dict[str, Dict[str, Any]] = {
    "Bash": {
        "description": "Execute a shell command.",
        "properties": {
            "command": {"type": "string"},
            "description": {"type": "string"},
            "timeout": {"type": "integer"},
            "run_in_background": {"type": "boolean"},
        },
        "required": ["command"],
    },
    "Read": {
        "description": "Read a file from the local filesystem.",
        "properties": {
            "file_path": {"type": "string"},
            "offset": {"type": "integer"},
            "limit": {"type": "integer"},
            "pages": {"type": "string"},
        },
        "required": ["file_path"],
    },
    "Edit": {
        "description": "Perform an exact string replacement in a file.",
        "properties": {
            "file_path": {"type": "string"},
            "old_string": {"type": "string"},
            "new_string": {"type": "string"},
            "replace_all": {"type": "boolean"},
        },
        "required": ["file_path", "old_string", "new_string"],
    },
    "Write": {
        "description": "Write content to a file on the local filesystem.",
        "properties": {
            "file_path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["file_path", "content"],
    },
    "MultiEdit": {
        "description": "Apply multiple string replacements to a single file.",
        "properties": {
            "file_path": {"type": "string"},
            "edits": {"type": "array"},
        },
        "required": ["file_path", "edits"],
    },
    "Glob": {
        "description": "Find files matching a glob pattern.",
        "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string"},
        },
        "required": ["pattern"],
    },
    "Grep": {
        "description": "Search file contents with a regular expression.",
        "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string"},
            "glob": {"type": "string"},
            "output_mode": {"type": "string"},
            "head_limit": {"type": "integer"},
        },
        "required": ["pattern"],
    },
    "LS": {
        "description": "List files and directories at a path.",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
    "WebFetch": {
        "description": "Fetch and process content from a URL.",
        "properties": {"url": {"type": "string"}, "prompt": {"type": "string"}},
        "required": ["url"],
    },
    "WebSearch": {
        "description": "Search the web.",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
    "Task": {
        "description": "Launch a subagent task.",
        "properties": {"description": {"type": "string"}, "prompt": {"type": "string"}, "subagent_type": {"type": "string"}},
        "required": ["prompt"],
    },
    "Agent": {
        "description": "Launch a subagent task.",
        "properties": {"description": {"type": "string"}, "prompt": {"type": "string"}, "subagent_type": {"type": "string"}},
        "required": ["prompt"],
    },
    "TodoWrite": {
        "description": "Update the task checklist.",
        "properties": {"todos": {"type": "array"}},
        "required": ["todos"],
    },
    "NotebookEdit": {
        "description": "Edit a Jupyter notebook cell.",
        "properties": {"notebook_path": {"type": "string"}, "new_source": {"type": "string"}},
        "required": ["notebook_path"],
    },
    "Skill": {
        "description": "Invoke a skill.",
        "properties": {"skill": {"type": "string"}, "args": {"type": "string"}},
        "required": ["skill"],
    },
}

_CODEX_BUILTIN_TOOLS: Dict[str, Dict[str, Any]] = {
    "shell": {
        "description": "Execute a shell command.",
        "properties": {"command": {"type": ["array", "string"]}, "workdir": {"type": "string"}, "timeout_ms": {"type": "integer"}},
    },
    "shell_command": {
        "description": "Execute a shell command.",
        "properties": {"command": {"type": "string"}, "workdir": {"type": "string"}, "timeout_ms": {"type": "integer"}},
        "required": ["command"],
    },
    "exec": {
        "description": "Execute a command.",
        "properties": {"input": {"type": "string"}, "command": {"type": "string"}},
    },
    "exec_command": {
        "description": "Execute a command in a session.",
        "properties": {"cmd": {"type": "string"}, "workdir": {"type": "string"}, "yield_time_ms": {"type": "integer"}},
        "required": ["cmd"],
    },
    "write_stdin": {
        "description": "Send input to a running command session.",
        "properties": {"session_id": {"type": "integer"}, "chars": {"type": "string"}},
    },
    "apply_patch": {
        "description": "Apply a file patch.",
        "properties": {"input": {"type": "string"}, "patch": {"type": "string"}},
    },
    "update_plan": {
        "description": "Update the execution plan.",
        "properties": {"explanation": {"type": "string"}, "plan": {"type": "array"}},
    },
    "read_file": {
        "description": "Read a file.",
        "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}},
    },
    "list_dir": {
        "description": "List directory contents.",
        "properties": {"path": {"type": "string"}},
    },
    "grep_files": {
        "description": "Search files for a pattern.",
        "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
    },
    "view_image": {
        "description": "Inspect a local image file.",
        "properties": {"path": {"type": "string"}},
    },
}


def _infer_json_type(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int):
        return "integer"
    if isinstance(val, float):
        return "number"
    if isinstance(val, str):
        return "string"
    if isinstance(val, list):
        return "array"
    if isinstance(val, dict):
        return "object"
    return "string"


def _build_session_tools(
    observed_tool_calls: List[Dict[str, Any]],
    *,
    harness: str = "generic",
) -> Optional[List[Dict[str, Any]]]:
    """Reconstruct OpenAI-format tool definitions from observed session tool calls & built-in harness schemas (QA-48)."""
    if not observed_tool_calls:
        return None

    builtins = (
        _CLAUDE_CODE_BUILTIN_TOOLS
        if harness == "claude_code"
        else (_CODEX_BUILTIN_TOOLS if harness == "codex" else {})
    )

    per_tool_prop_types: Dict[str, Dict[str, set[str]]] = {}
    per_tool_call_count: Dict[str, int] = {}
    per_tool_key_freq: Dict[str, Dict[str, int]] = {}

    for tc in observed_tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        name = str(fn["name"])
        per_tool_call_count[name] = per_tool_call_count.get(name, 0) + 1
        prop_map = per_tool_prop_types.setdefault(name, {})
        key_freq = per_tool_key_freq.setdefault(name, {})
        raw_args = fn.get("arguments")
        parsed: Any = None
        if isinstance(raw_args, dict):
            parsed = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                parsed = json.loads(raw_args)
            except json.JSONDecodeError:
                parsed = None
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                ks = str(k)
                prop_map.setdefault(ks, set()).add(_infer_json_type(v))
                key_freq[ks] = key_freq.get(ks, 0) + 1

    if not per_tool_call_count:
        return None

    tools_out: List[Dict[str, Any]] = []
    for name in sorted(per_tool_call_count.keys()):
        call_count = per_tool_call_count[name]
        key_freq = per_tool_key_freq.get(name) or {}
        b_def = builtins.get(name) or {}
        props: Dict[str, Any] = {k: dict(v) for k, v in (b_def.get("properties") or {}).items()}
        for k, types_set in sorted((per_tool_prop_types.get(name) or {}).items()):
            cleaned = set(types_set) - {"null"}
            if k in props:
                existing = props[k].get("type")
                existing_set = set(existing) if isinstance(existing, list) else ({str(existing)} if existing else set())
                merged = existing_set | cleaned
                if "integer" in merged and "number" in merged:
                    merged.discard("integer")
                if merged and merged != existing_set:
                    props[k]["type"] = next(iter(merged)) if len(merged) == 1 else sorted(merged)
                continue
            if not cleaned:
                props[k] = {"type": "string"}
            elif cleaned == {"integer", "number"}:
                props[k] = {"type": "number"}
            elif len(cleaned) == 1:
                props[k] = {"type": next(iter(cleaned))}
            else:
                props[k] = {"type": sorted(cleaned)}

        params: Dict[str, Any] = {
            "type": "object",
            "properties": props,
            "additionalProperties": True,
        }
        req = list(b_def.get("required") or [])
        if req:
            # Keep only required keys present in properties AND observed on every call in this session
            req_filtered = [r for r in req if r in props and key_freq.get(r, 0) == call_count]
            if req_filtered:
                params["required"] = req_filtered

        tools_out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(b_def.get("description") or f"Reconstructed tool '{name}' from imported session."),
                    "parameters": params,
                },
            }
        )
    return tools_out or None


def _extract_anthropic_usage_totals(usage: Any) -> Tuple[int, int, int, int]:
    """Return `(total_input_tokens, output_tokens, cache_read_tokens, cache_create_tokens)` from Anthropic usage."""
    if not isinstance(usage, dict):
        return 0, 0, 0, 0
    uncached = _to_int_nonneg(usage.get("input_tokens"))
    cache_read = _to_int_nonneg(usage.get("cache_read_input_tokens"))
    cache_create = _to_int_nonneg(usage.get("cache_creation_input_tokens"))
    out_tok = _to_int_nonneg(usage.get("output_tokens"))
    return uncached + cache_read + cache_create, out_tok, cache_read, cache_create


def _estimate_anthropic_session_cost(
    model: str,
    uncached_in: int,
    cache_read: int,
    cache_create: int,
    out_tok: int,
) -> Optional[float]:
    """Estimate Anthropic turn cost accounting for cache read (0.1x) & cache write (1.25x) when model price is known."""
    from quantserve.shadow.config import lookup_model_pricing

    rates, _src = lookup_model_pricing(model, "https://api.anthropic.com")
    if rates is None:
        return None
    in_rate, out_rate = rates
    eff_in = uncached_in + (cache_create * 1.25) + (cache_read * 0.10)
    return round((eff_in * in_rate + out_tok * out_rate) / 1_000_000.0, 6)


def _is_claude_code_session(items: List[Tuple[int, Dict[str, Any]]]) -> bool:
    """Detect native Claude Code session JSONL event streams."""
    cc_markers = {"file-history-snapshot", "last-prompt", "permission-mode", "session-owner", "cost-state", "api-request-route"}
    has_cc_meta = False
    has_msg_event = False
    for _, o in items[:30]:
        t = o.get("type")
        if t in cc_markers or ("parentUuid" in o and "uuid" in o):
            has_cc_meta = True
        if t in {"user", "assistant"} and isinstance(o.get("message"), dict):
            has_msg_event = True
    return has_cc_meta or (has_msg_event and not any("messages" in o for _, o in items[:10]))


def _parse_claude_code_session(
    items: List[Tuple[int, Dict[str, Any]]],
    warnings: List[str],
) -> List[Dict[str, Any]]:
    """Extract replayable user->assistant turns from a native Claude Code session JSONL (QA-48).

    - Skips `isMeta` and `isSidechain` events.
    - Merges split assistant lines sharing the same `message.id` into ONE API turn (combining text + all tool_use blocks).
    - Reads `input_tokens + cache_read_input_tokens + cache_creation_input_tokens` so cached sessions keep real usage & cost.
    - Reconstructs OpenAI tool definitions from observed tool calls + built-in Claude Code schemas and attaches them to every turn.
    """
    rows: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []
    all_tool_calls: List[Dict[str, Any]] = []
    session_id: Optional[str] = None
    turn_idx = 0

    # Precompute the last line index of each assistant message.id so interleaved streaming
    # tool_result lines never split a single API turn across multiple rows.
    last_idx_for_msg_id: Dict[str, int] = {}
    for idx, (_lineno, ev) in enumerate(items):
        if ev.get("isMeta") or ev.get("isSidechain") or ev.get("isApiErrorMessage"):
            continue
        if ev.get("type") != "assistant":
            continue
        msg = ev.get("message")
        if not isinstance(msg, dict) or str(msg.get("model") or "") == "<synthetic>":
            continue
        mid = str(msg.get("id") or "").strip()
        if mid:
            last_idx_for_msg_id[mid] = idx

    pending: Optional[Dict[str, Any]] = None
    deferred_users: List[Any] = []

    def _flush_pending() -> None:
        nonlocal pending, turn_idx
        if pending is None:
            return
        turn = pending
        pending = None
        merged_text = "\n".join(p for p in turn["texts"] if p).strip()
        merged_tools = list(turn["tool_calls"])
        if merged_text or merged_tools:
            total_in = turn["uncached_in"] + turn["cache_read"] + turn["cache_create"]
            out_tok = turn["out_tok"]
            model_name = turn["model"]
            cost_usd = _estimate_anthropic_session_cost(
                model_name, turn["uncached_in"], turn["cache_read"], turn["cache_create"], out_tok
            )
            if history:
                turn_idx += 1
                raw_ev_id = str(turn["msg_id"] or turn["uuid"] or "").strip()
                row_id = f"cc_{turn_idx}_{raw_ev_id[-16:]}" if raw_ev_id else f"cc_{turn_idx}"
                rows.append(
                    {
                        "id": row_id,
                        "session_id": session_id,
                        "messages": [dict(m) for m in history],
                        "tools": None,  # Populated below once all session tools are collected
                        "temperature": None,
                        "extra_params": None,
                        "expected_content": merged_text,
                        "expected_tool_calls": merged_tools,
                        "primary_model": model_name,
                        "primary_e2e_ms": None,
                        "primary_prompt_tokens": total_in,
                        "primary_completion_tokens": out_tok,
                        "primary_cost_usd": cost_usd,
                    }
                )
                all_tool_calls.extend(merged_tools)

            asst_msg: Dict[str, Any] = {"role": "assistant", "content": merged_text}
            if merged_tools:
                asst_msg["tool_calls"] = merged_tools
            history.append(asst_msg)

        if deferred_users:
            to_apply = list(deferred_users)
            deferred_users.clear()
            for raw_u in to_apply:
                norm_u = anthropic_request_to_openai({"messages": [{"role": "user", "content": raw_u}]})
                history.extend(norm_u["messages"])

    for idx, (_lineno, ev) in enumerate(items):
        if not session_id and ev.get("sessionId"):
            session_id = str(ev["sessionId"])
        if ev.get("isMeta") or ev.get("isSidechain") or ev.get("isApiErrorMessage"):
            continue
        ev_type = ev.get("type")
        if ev_type not in {"user", "assistant"}:
            continue
        msg = ev.get("message")
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or ev_type)
        raw_content = msg.get("content")

        if role == "user":
            if pending is not None and pending["msg_id"] and idx < last_idx_for_msg_id.get(pending["msg_id"], -1):
                deferred_users.append(raw_content)
                continue
            _flush_pending()
            norm = anthropic_request_to_openai({"messages": [{"role": "user", "content": raw_content}]})
            history.extend(norm["messages"])
        elif role == "assistant":
            if str(msg.get("model") or "") == "<synthetic>":
                continue
            text, tcalls, _in, _out = extract_anthropic_response(msg)
            usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
            uncached_in = _to_int_nonneg(usage.get("input_tokens"))
            cache_read = _to_int_nonneg(usage.get("cache_read_input_tokens"))
            cache_create = _to_int_nonneg(usage.get("cache_creation_input_tokens"))
            out_tok = _to_int_nonneg(usage.get("output_tokens"))
            msg_id = str(msg.get("id") or "").strip()
            model_name = str(msg.get("model") or "claude-code")

            if pending is not None and msg_id and pending["msg_id"] == msg_id:
                txt_clean = text.strip()
                if txt_clean and (not pending["texts"] or pending["texts"][-1] != txt_clean):
                    pending["texts"].append(txt_clean)
                seen_tc_ids = {tc.get("id") for tc in pending["tool_calls"] if tc.get("id")}
                for tc in tcalls:
                    tid = tc.get("id")
                    if tid and tid in seen_tc_ids:
                        continue
                    pending["tool_calls"].append(tc)
                    if tid:
                        seen_tc_ids.add(tid)
                pending["uncached_in"] = max(pending["uncached_in"], uncached_in)
                pending["cache_read"] = max(pending["cache_read"], cache_read)
                pending["cache_create"] = max(pending["cache_create"], cache_create)
                pending["out_tok"] = max(pending["out_tok"], out_tok)
                if model_name != "claude-code":
                    pending["model"] = model_name
            else:
                _flush_pending()
                pending = {
                    "msg_id": msg_id,
                    "uuid": str(ev.get("uuid") or ""),
                    "model": model_name,
                    "texts": [text.strip()] if text.strip() else [],
                    "tool_calls": list(tcalls),
                    "uncached_in": uncached_in,
                    "cache_read": cache_read,
                    "cache_create": cache_create,
                    "out_tok": out_tok,
                }
            if pending is not None and msg_id and idx == last_idx_for_msg_id.get(msg_id, -1) and deferred_users:
                _flush_pending()

    _flush_pending()

    # Reconstruct and attach session tool definitions so replayed candidates can invoke every session tool
    session_tools = _build_session_tools(all_tool_calls, harness="claude_code")
    if session_tools:
        for row in rows:
            row["tools"] = session_tools

    if not rows:
        warnings.append(
            "Claude Code session JSONL contained no assistant baseline turns to replay (only user/metadata events found)."
        )
    return rows


def _is_codex_rollout(items: List[Tuple[int, Dict[str, Any]]]) -> bool:
    """Detect native OpenAI Codex rollout JSONL streams."""
    codex_types = {"session_meta", "turn_context", "response_item", "event_msg", "token_usage_record"}
    hits = sum(1 for _, o in items[:20] if o.get("type") in codex_types and isinstance(o.get("payload"), dict))
    return hits >= 2


def _extract_codex_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")
    parts: List[str] = []
    for b in content:
        if isinstance(b, dict):
            if b.get("type") in {"input_text", "output_text", "text"} and b.get("text"):
                parts.append(str(b["text"]))
        elif isinstance(b, str):
            parts.append(b)
    return "\n".join(parts)


def _extract_codex_usage_delta(
    payload: Dict[str, Any],
    prev_total: Tuple[int, int],
) -> Tuple[Optional[Tuple[int, int]], Tuple[int, int]]:
    """Extract `(turn_input_tokens, turn_output_tokens)` from Codex `token_count` / `token_usage_record` events."""
    raw_info = payload.get("info")
    if isinstance(raw_info, dict):
        info = raw_info
    elif raw_info is None and "info" in payload and not any(
        k in payload for k in ("last_token_usage", "total_token_usage", "usage")
    ):
        return None, prev_total
    else:
        info = payload

    last_u = info.get("last_token_usage") if isinstance(info.get("last_token_usage"), dict) else None
    if last_u is None and isinstance(info.get("usage"), dict):
        last_u = info["usage"]
    total_u = info.get("total_token_usage") if isinstance(info.get("total_token_usage"), dict) else None

    def _toks(u: Dict[str, Any]) -> Tuple[int, int]:
        raw_in = _to_int_nonneg(u.get("input_tokens") or u.get("prompt_tokens"))
        cached_in = _to_int_nonneg(
            u.get("cached_input_tokens") or (u.get("input_tokens_details") or {}).get("cached_tokens")
        )
        # OpenAI Responses `input_tokens` normally includes cached tokens; if smaller than cached, sum them.
        tot_in = raw_in if raw_in >= cached_in else (raw_in + cached_in)
        raw_out = _to_int_nonneg(u.get("output_tokens") or u.get("completion_tokens"))
        reas_out = _to_int_nonneg(u.get("reasoning_output_tokens"))
        tot_out = max(raw_out, reas_out)
        return tot_in, tot_out

    new_total = _toks(total_u) if total_u else prev_total
    if total_u and new_total == prev_total:
        # Duplicate snapshot with identical cumulative totals — do not re-assign previous turn usage
        return None, prev_total
    if last_u:
        ti, to = _toks(last_u)
        if ti > 0 or to > 0:
            return (ti, to), new_total
    if total_u:
        di = max(0, new_total[0] - prev_total[0])
        do = max(0, new_total[1] - prev_total[1])
        if di > 0 or do > 0:
            return (di, do), new_total
    return None, new_total


def _parse_codex_rollout(
    items: List[Tuple[int, Dict[str, Any]]],
    warnings: List[str],
    filename: str = "",
) -> List[Dict[str, Any]]:
    """Extract replayable conversation & tool-calling turns from a native Codex rollout JSONL (QA-48, QA-71).

    - Coalesces commentary text + parallel tool calls within the same assistant turn into ONE row.
    - Reads token usage from `event_msg` (`token_count`) and `token_usage_record` events.
    - Reconstructs OpenAI tool definitions from observed calls + built-in Codex schemas and attaches them to every turn.
    - Scopes turn IDs with a per-session hash so importing multiple Codex rollouts never collides (QA-71).
    """
    rows: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []
    all_tool_calls: List[Dict[str, Any]] = []
    model_name = "codex"
    session_id: Optional[str] = None
    turn_idx = 0
    prev_total_usage: Tuple[int, int] = (0, 0)
    fallback_seed = f"{filename}:{json.dumps(items[0][1], sort_keys=True, default=str)[:512]}" if items else filename

    pending: Optional[Dict[str, Any]] = None

    def _flush_pending() -> None:
        nonlocal pending, turn_idx
        if pending is None:
            return
        turn = pending
        pending = None
        merged_text = "\n".join(p for p in turn["texts"] if p).strip()
        merged_tools = list(turn["tool_calls"])
        if not merged_text and not merged_tools:
            return
        if history:
            turn_idx += 1
            sess_key = session_id or fallback_seed
            sess_hash = hashlib.sha256(sess_key.encode("utf-8")).hexdigest()[:8]
            rid = str(turn["rid"] or f"turn_{turn_idx}")[:20]
            rows.append(
                {
                    "id": f"codex_{sess_hash}_{rid}_{turn_idx}",
                    "session_id": session_id,
                    "messages": [dict(m) for m in history],
                    "tools": None,  # Populated below once all session tools are collected
                    "temperature": None,
                    "extra_params": None,
                    "expected_content": merged_text,
                    "expected_tool_calls": merged_tools,
                    "primary_model": turn["model"],
                    "primary_e2e_ms": None,
                    "primary_prompt_tokens": turn["in_tok"],
                    "primary_completion_tokens": turn["out_tok"],
                    "primary_cost_usd": None,
                }
            )
            all_tool_calls.extend(merged_tools)
        asst_msg: Dict[str, Any] = {"role": "assistant", "content": merged_text}
        if merged_tools:
            asst_msg["tool_calls"] = merged_tools
        history.append(asst_msg)

    for _lineno, ev in items:
        etype = ev.get("type")
        payload = ev.get("payload")
        if not isinstance(payload, dict):
            continue
        if etype == "session_meta" and payload.get("id"):
            session_id = str(payload["id"])
            continue
        if etype == "turn_context" and payload.get("model"):
            model_name = str(payload["model"])
            continue
        if (etype == "event_msg" and payload.get("type") == "token_count") or etype == "token_usage_record":
            delta, prev_total_usage = _extract_codex_usage_delta(payload, prev_total_usage)
            if delta is not None:
                if pending is not None and pending["in_tok"] == 0 and pending["out_tok"] == 0:
                    pending["in_tok"], pending["out_tok"] = delta
                elif rows and rows[-1]["primary_prompt_tokens"] == 0 and rows[-1]["primary_completion_tokens"] == 0:
                    rows[-1]["primary_prompt_tokens"], rows[-1]["primary_completion_tokens"] = delta
            continue
        if etype != "response_item":
            continue

        ptype = payload.get("type")
        if ptype == "message":
            role = str(payload.get("role") or "user").lower()
            text = _extract_codex_text(payload.get("content"))
            if role in {"developer", "system"}:
                _flush_pending()
                if text.strip():
                    history.append({"role": "system", "content": text})
            elif role == "user":
                _flush_pending()
                if text.strip():
                    history.append({"role": "user", "content": text})
            elif role == "assistant":
                if not text.strip():
                    continue
                if pending is None:
                    pending = {"rid": str(payload.get("id") or ""), "model": model_name, "texts": [], "tool_calls": [], "in_tok": 0, "out_tok": 0}
                pending["texts"].append(text.strip())

        elif ptype in {"function_call", "custom_tool_call"}:
            name = str(payload.get("name") or "")
            if not name:
                continue
            call_id = str(payload.get("call_id") or payload.get("id") or f"call_{turn_idx + 1}")
            raw_args = payload.get("arguments") if "arguments" in payload else payload.get("input")
            if isinstance(raw_args, str):
                try:
                    json.loads(raw_args)
                    args_str = raw_args
                except json.JSONDecodeError:
                    args_str = json.dumps({"input": raw_args})
            elif isinstance(raw_args, dict):
                args_str = json.dumps(raw_args)
            else:
                args_str = json.dumps({"input": str(raw_args or "")})
            tc = {"id": call_id, "type": "function", "function": {"name": name, "arguments": args_str}}
            if pending is None:
                pending = {"rid": f"tc_{turn_idx + 1}", "model": model_name, "texts": [], "tool_calls": [], "in_tok": 0, "out_tok": 0}
            pending["tool_calls"].append(tc)

        elif ptype in {"function_call_output", "custom_tool_call_output"}:
            _flush_pending()
            call_id = str(payload.get("call_id") or "call_0")
            out_val = payload.get("output")
            out_str = out_val if isinstance(out_val, str) else json.dumps(out_val)
            history.append({"role": "tool", "tool_call_id": call_id, "content": out_str})

    _flush_pending()

    session_tools = _build_session_tools(all_tool_calls, harness="codex")
    if session_tools:
        for row in rows:
            row["tools"] = session_tools

    if not rows:
        warnings.append("Codex rollout JSONL contained no assistant/tool baseline turns to replay.")
    return rows


def _is_openai_batch_stream(items: List[Tuple[int, Dict[str, Any]]]) -> bool:
    if not items:
        return False
    return all("custom_id" in o and ("body" in o or isinstance(o.get("response"), dict)) for _, o in items[:10])


def _parse_openai_batch_stream(
    items: List[Tuple[int, Dict[str, Any]]],
    warnings: List[str],
) -> List[Dict[str, Any]]:
    """Parse OpenAI Batch JSONL, auto-joining matching `custom_id` input + output lines."""
    inputs: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    outputs: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    rows: List[Dict[str, Any]] = []

    for lineno, obj in items:
        cid = str(obj.get("custom_id") or "")
        has_req_body = isinstance(obj.get("body"), dict)
        has_resp = isinstance(obj.get("response"), dict)
        if has_req_body and has_resp:
            merged = {"id": cid or obj.get("id"), "request": obj["body"], "response": obj["response"]}
            rec = _normalize_single_record(lineno, merged, warnings)
            if rec:
                rows.append(rec)
        elif has_req_body:
            inputs[cid] = (lineno, obj["body"])
        elif has_resp:
            outputs[cid] = (lineno, obj["response"])

    for cid, (lineno, req_body) in inputs.items():
        if cid in outputs:
            _, resp_obj = outputs.pop(cid)
            merged = {"id": cid, "request": req_body, "response": resp_obj}
            rec = _normalize_single_record(lineno, merged, warnings)
            if rec:
                rows.append(rec)
        else:
            warnings.append(
                f"Line {lineno}: OpenAI Batch input '{cid}' has no matching output response line; include Batch output lines to compare."
            )

    for cid, (lineno, _resp_obj) in outputs.items():
        warnings.append(
            f"Line {lineno}: OpenAI Batch output '{cid}' contains only the response (no request messages); "
            "upload a merged request+response JSONL or include the matching Batch input lines with the same custom_id."
        )

    return rows


def parse_uploaded_logs_universal(
    raw_text: str,
    filename: str = "upload.jsonl",
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse real-world LLM logs (JSONL, pretty JSON, CSV, Batch, Anthropic, Claude Code, Codex, Hermes)."""
    text = raw_text.strip()
    if not text:
        return [], []

    rows: List[Dict[str, Any]] = []
    warnings: List[str] = []

    if filename.lower().endswith(".csv"):
        try:
            reader = csv.DictReader(io.StringIO(text))
            for idx, row in enumerate(reader, start=2):
                prompt = row.get("prompt") or row.get("input") or row.get("user") or ""
                expected = (
                    row.get("expected_content")
                    or row.get("response")
                    or row.get("output")
                    or row.get("primary_output")
                    or ""
                )
                if not prompt:
                    warnings.append(f"Row {idx}: missing prompt/input/user column")
                    continue
                if not str(expected).strip():
                    warnings.append(
                        f"Row {idx}: missing baseline response (response/expected_content/output column); skipped"
                    )
                    continue
                msgs = []
                if row.get("system"):
                    msgs.append({"role": "system", "content": row["system"]})
                msgs.append({"role": "user", "content": prompt})
                csv_extras: Dict[str, Any] = {}
                if row.get("max_tokens"):
                    mt = _to_int_nonneg(row.get("max_tokens"))
                    if mt > 0:
                        csv_extras["max_tokens"] = mt
                rows.append(
                    {
                        "id": row.get("id") or None,
                        "messages": msgs,
                        "tools": None,
                        "temperature": _to_float_or_none(row.get("temperature")),
                        "extra_params": csv_extras or None,
                        "expected_content": str(expected),
                        "expected_tool_calls": [],
                        "primary_model": (row.get("model") or "").strip() or "uploaded-baseline",
                        "primary_e2e_ms": _to_float_or_none(row.get("latency_ms") or row.get("e2e_ms")),
                        "primary_prompt_tokens": _to_int_nonneg(row.get("prompt_tokens")),
                        "primary_completion_tokens": _to_int_nonneg(row.get("completion_tokens")),
                        "primary_cost_usd": _to_float_or_none(row.get("cost_usd")),
                    }
                )
        except Exception as exc:
            warnings.append(f"CSV parse error: {exc}")
        return rows, warnings

    # Try whole-document JSON first (handles both JSON arrays `[...]` AND pretty-printed single JSON objects `{...}`)
    raw_items: List[Tuple[int, Dict[str, Any]]] = []
    parsed_whole = False
    if text[0] in "[{":
        try:
            whole = json.loads(text)
            parsed_whole = True
            if isinstance(whole, list):
                for i, item in enumerate(whole, start=1):
                    if isinstance(item, dict):
                        raw_items.append((i, item))
                    else:
                        warnings.append(f"Record {i}: expected JSON object")
            elif isinstance(whole, dict):
                # Support wrapper objects like {"records": [...]}, {"data": [...]}, or QuantServe {"captures": [...]}
                unwrapped = None
                for wrap_key in ("records", "items", "entries", "data", "captures"):
                    if isinstance(whole.get(wrap_key), list) and whole[wrap_key] and all(
                        isinstance(x, dict) for x in whole[wrap_key]
                    ):
                        unwrapped = whole[wrap_key]
                        break
                if unwrapped is not None:
                    raw_items = [(i, item) for i, item in enumerate(unwrapped, start=1)]
                else:
                    raw_items = [(1, whole)]
        except json.JSONDecodeError:
            # Fall back to line-delimited JSONL
            parsed_whole = False

    if not parsed_whole:
        for lineno, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                warnings.append(f"Line {lineno}: invalid JSON ({exc.msg})")
                continue
            if not isinstance(obj, dict):
                warnings.append(f"Line {lineno}: expected JSON object")
                continue
            raw_items.append((lineno, obj))

    if not raw_items:
        return [], warnings

    # Dispatch whole-stream agent/batch formats first
    if _is_claude_code_session(raw_items):
        return _parse_claude_code_session(raw_items, warnings), warnings
    if _is_codex_rollout(raw_items):
        return _parse_codex_rollout(raw_items, warnings, filename=filename), warnings
    if _is_openai_batch_stream(raw_items):
        return _parse_openai_batch_stream(raw_items, warnings), warnings

    for lineno, obj in raw_items:
        rec = _normalize_single_record(lineno, obj, warnings)
        if rec is not None:
            rows.append(rec)

    # QA-48 safeguard for generic uploads: if rows have baseline tool calls without declared `tools`,
    # synthesize tool definitions from observed calls so candidates can actually call them during replay.
    missing_tool_rows = [r for r in rows if r.get("expected_tool_calls") and not r.get("tools")]
    if missing_tool_rows:
        observed = [tc for r in missing_tool_rows for tc in (r.get("expected_tool_calls") or [])]
        inferred = _build_session_tools(observed, harness="generic")
        if inferred:
            for r in missing_tool_rows:
                r["tools"] = inferred

    return rows, warnings
