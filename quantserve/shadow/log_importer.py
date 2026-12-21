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
        text, tools, in_tok, out_tok = extract_anthropic_response(raw_resp)
        model = str(raw_resp["model"]) if raw_resp.get("model") else None
        return text, tools, model, _to_int_nonneg(in_tok), _to_int_nonneg(out_tok)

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
        raw_tc = obj.get("expected_tool_calls") or obj.get("tool_calls")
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

    primary_model = str(
        resp_model
        or req_obj.get("model")
        or obj.get("model")
        or obj.get("primary_model")
        or "uploaded-baseline"
    )
    latency_ms = _to_float_or_none(
        obj.get("primary_e2e_ms")
        if obj.get("primary_e2e_ms") is not None
        else (obj.get("latency_ms") if obj.get("latency_ms") is not None else obj.get("e2e_ms"))
    )
    cost_usd = _to_float_or_none(
        obj.get("primary_cost_usd") if obj.get("primary_cost_usd") is not None else obj.get("cost_usd")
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
    """Extract replayable user->assistant turns from a native Claude Code session JSONL."""
    rows: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []
    turn_idx = 0

    for _lineno, ev in items:
        ev_type = ev.get("type")
        if ev_type not in {"user", "assistant"}:
            continue
        msg = ev.get("message")
        if not isinstance(msg, dict):
            continue
        if ev.get("isMeta"):
            continue
        role = str(msg.get("role") or ev_type)
        raw_content = msg.get("content")

        if role == "user":
            norm = anthropic_request_to_openai({"messages": [{"role": "user", "content": raw_content}]})
            history.extend(norm["messages"])
        elif role == "assistant":
            text, tcalls, in_tok, out_tok = extract_anthropic_response(msg)
            if not text.strip() and not tcalls:
                continue
            if history:
                turn_idx += 1
                ev_id = str(ev.get("uuid") or "")[:12] or f"cc_turn_{turn_idx}"
                rows.append(
                    {
                        "id": f"cc_{ev_id}",
                        "messages": [dict(m) for m in history],
                        "tools": None,
                        "temperature": None,
                        "extra_params": None,
                        "expected_content": text,
                        "expected_tool_calls": tcalls,
                        "primary_model": str(msg.get("model") or "claude-code"),
                        "primary_e2e_ms": None,
                        "primary_prompt_tokens": _to_int_nonneg(in_tok),
                        "primary_completion_tokens": _to_int_nonneg(out_tok),
                        "primary_cost_usd": None,
                    }
                )
            asst_msg: Dict[str, Any] = {"role": "assistant", "content": text}
            if tcalls:
                asst_msg["tool_calls"] = tcalls
            history.append(asst_msg)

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


def _parse_codex_rollout(
    items: List[Tuple[int, Dict[str, Any]]],
    warnings: List[str],
) -> List[Dict[str, Any]]:
    """Extract replayable conversation & tool-calling turns from a native Codex rollout JSONL."""
    rows: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []
    model_name = "codex"
    turn_idx = 0

    for _lineno, ev in items:
        etype = ev.get("type")
        payload = ev.get("payload")
        if not isinstance(payload, dict):
            continue
        if etype == "turn_context" and payload.get("model"):
            model_name = str(payload["model"])
            continue
        if etype != "response_item":
            continue

        ptype = payload.get("type")
        if ptype == "message":
            role = str(payload.get("role") or "user").lower()
            text = _extract_codex_text(payload.get("content"))
            if role in {"developer", "system"}:
                if text.strip():
                    history.append({"role": "system", "content": text})
            elif role == "user":
                if text.strip():
                    history.append({"role": "user", "content": text})
            elif role == "assistant":
                if not text.strip():
                    continue
                if history:
                    turn_idx += 1
                    rid = str(payload.get("id") or f"turn_{turn_idx}")[:24]
                    rows.append(
                        {
                            "id": f"codex_{rid}_{turn_idx}",
                            "messages": [dict(m) for m in history],
                            "tools": None,
                            "temperature": None,
                            "extra_params": None,
                            "expected_content": text,
                            "expected_tool_calls": [],
                            "primary_model": model_name,
                            "primary_e2e_ms": None,
                            "primary_prompt_tokens": 0,
                            "primary_completion_tokens": 0,
                            "primary_cost_usd": None,
                        }
                    )
                history.append({"role": "assistant", "content": text})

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
            if history:
                turn_idx += 1
                rows.append(
                    {
                        "id": f"codex_tc_{turn_idx}",
                        "messages": [dict(m) for m in history],
                        "tools": None,
                        "temperature": None,
                        "extra_params": None,
                        "expected_content": "",
                        "expected_tool_calls": [tc],
                        "primary_model": model_name,
                        "primary_e2e_ms": None,
                        "primary_prompt_tokens": 0,
                        "primary_completion_tokens": 0,
                        "primary_cost_usd": None,
                    }
                )
            history.append({"role": "assistant", "content": "", "tool_calls": [tc]})

        elif ptype in {"function_call_output", "custom_tool_call_output"}:
            call_id = str(payload.get("call_id") or "call_0")
            out_val = payload.get("output")
            out_str = out_val if isinstance(out_val, str) else json.dumps(out_val)
            history.append({"role": "tool", "tool_call_id": call_id, "content": out_str})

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
                # Support wrapper objects like {"records": [...]} or {"data": [...]}
                unwrapped = None
                for wrap_key in ("records", "items", "entries", "data"):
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
        return _parse_codex_rollout(raw_items, warnings), warnings
    if _is_openai_batch_stream(raw_items):
        return _parse_openai_batch_stream(raw_items, warnings), warnings

    for lineno, obj in raw_items:
        rec = _normalize_single_record(lineno, obj, warnings)
        if rec is not None:
            rows.append(rec)

    return rows, warnings
