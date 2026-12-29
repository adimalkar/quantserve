"""Native Anthropic /v1/messages protocol adapter & SSE stream accumulator for QuantServe Shadow."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

ANTHROPIC_DEFAULT_VERSION = "2023-06-01"
ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com"


def is_anthropic_endpoint(base_url: str, protocol: str = "auto") -> bool:
    """Return True if an endpoint uses the Anthropic /v1/messages wire format."""
    proto = (protocol or "auto").strip().lower()
    if proto == "anthropic":
        return True
    if proto == "openai":
        return False
    host = (urlparse(base_url).hostname or "").lower()
    return "anthropic.com" in host


def anthropic_messages_url(base_url: str) -> str:
    """Normalize an Anthropic base URL into the exact POST /v1/messages endpoint."""
    url = base_url.strip().rstrip("/")
    if url.endswith("/v1/messages"):
        return url
    if url.endswith("/v1"):
        return f"{url}/messages"
    return f"{url}/v1/messages"


def anthropic_count_tokens_url(base_url: str) -> str:
    """Normalize an Anthropic base URL into the exact POST /v1/messages/count_tokens endpoint."""
    return f"{anthropic_messages_url(base_url)}/count_tokens"


def translate_anthropic_tool_choice(raw: Any) -> Tuple[Optional[Any], Optional[bool]]:
    """Translate Anthropic `tool_choice` into `(openai_tool_choice, parallel_tool_calls)`.

    Anthropic supports:
      - {"type": "auto", "disable_parallel_tool_use"?: bool}   -> "auto"
      - {"type": "any",  "disable_parallel_tool_use"?: bool}   -> "required"
      - {"type": "none"}                                       -> "none"
      - {"type": "tool", "name": "fn", "disable_parallel_tool_use"?: bool}
                                                               -> {"type": "function", "function": {"name": "fn"}}
    """
    if raw is None:
        return None, None
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val == "any":
            return "required", None
        if val in {"auto", "none", "required"}:
            return val, None
        return raw, None
    if not isinstance(raw, dict):
        return None, None

    parallel_tool_calls: Optional[bool] = None
    if raw.get("disable_parallel_tool_use") is True:
        parallel_tool_calls = False

    ttype = str(raw.get("type") or "").strip().lower()
    if ttype == "auto":
        return "auto", parallel_tool_calls
    if ttype == "any":
        return "required", parallel_tool_calls
    if ttype == "none":
        return "none", parallel_tool_calls
    if ttype == "tool" and raw.get("name"):
        return {"type": "function", "function": {"name": str(raw["name"])}}, parallel_tool_calls
    if ttype == "function" and isinstance(raw.get("function"), dict) and raw["function"].get("name"):
        return raw, parallel_tool_calls
    return None, parallel_tool_calls


def translate_anthropic_output_config(output_config: Any) -> Optional[Dict[str, Any]]:
    """Translate Anthropic `output_config.format` (`json_schema`) into OpenAI `response_format`."""
    if not isinstance(output_config, dict):
        return None
    fmt = output_config.get("format")
    if not isinstance(fmt, dict):
        return None
    if str(fmt.get("type") or "").strip().lower() != "json_schema":
        return None
    schema = fmt.get("schema")
    name = str(fmt.get("name") or "response")
    if not isinstance(schema, dict) and isinstance(fmt.get("json_schema"), dict):
        js = fmt["json_schema"]
        schema = js.get("schema")
        name = str(js.get("name") or name)
    if not isinstance(schema, dict):
        return None
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "schema": schema,
            "strict": bool(fmt.get("strict", True)),
        },
    }


def _anthropic_image_block_to_openai(block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Convert an Anthropic image block (base64 or url) to an OpenAI `image_url` content part."""
    src = block.get("source")
    if not isinstance(src, dict):
        return None
    stype = str(src.get("type") or "").strip().lower()
    if stype == "base64" and src.get("data"):
        media_type = str(src.get("media_type") or "image/png").strip()
        data = str(src["data"]).strip()
        return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}
    if stype == "url" and src.get("url"):
        return {"type": "image_url", "image_url": {"url": str(src["url"]).strip()}}
    return None


def _flatten_content_blocks(content: Any) -> Tuple[Any, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split Anthropic message content into (content_str_or_parts, tool_use_blocks, tool_result_blocks).

    Preserves image blocks as OpenAI `image_url` multimodal content parts when present, while
    keeping plain string content for text-only turns.
    """
    if isinstance(content, str):
        return content, [], []
    if not isinstance(content, list):
        return str(content or ""), [], []

    texts: List[str] = []
    parts: List[Dict[str, Any]] = []
    has_image = False
    tool_uses: List[Dict[str, Any]] = []
    tool_results: List[Dict[str, Any]] = []

    for block in content:
        if not isinstance(block, dict):
            s = str(block)
            texts.append(s)
            parts.append({"type": "text", "text": s})
            continue
        btype = block.get("type")
        if btype == "text":
            t = str(block.get("text") or "")
            texts.append(t)
            if t:
                parts.append({"type": "text", "text": t})
        elif btype == "image":
            img_part = _anthropic_image_block_to_openai(block)
            if img_part is not None:
                has_image = True
                parts.append(img_part)
        elif btype == "tool_use":
            tool_uses.append(
                {
                    "id": str(block.get("id") or "toolu_0"),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or ""),
                        "arguments": json.dumps(block.get("input") if block.get("input") is not None else {}),
                    },
                }
            )
        elif btype == "tool_result":
            raw_res = block.get("content", "")
            if isinstance(raw_res, list):
                res_txt = "\n".join(str(b.get("text", b)) if isinstance(b, dict) else str(b) for b in raw_res)
            else:
                res_txt = str(raw_res)
            tool_results.append(
                {
                    "role": "tool",
                    "tool_call_id": str(block.get("tool_use_id") or "toolu_0"),
                    "content": res_txt,
                }
            )

    if has_image:
        return parts, tool_uses, tool_results
    return "\n".join(t for t in texts if t), tool_uses, tool_results


def anthropic_request_to_openai(body: Dict[str, Any]) -> Dict[str, Any]:
    """Translate an Anthropic /v1/messages request into canonical OpenAI messages + tools."""
    messages: List[Dict[str, Any]] = []

    system_val = body.get("system")
    if isinstance(system_val, str) and system_val.strip():
        messages.append({"role": "system", "content": system_val})
    elif isinstance(system_val, list):
        sys_text = "\n".join(
            str(b.get("text", "")) for b in system_val if isinstance(b, dict) and b.get("type") == "text"
        ).strip()
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        content_val, tool_uses, tool_results = _flatten_content_blocks(msg.get("content"))

        if tool_results:
            messages.extend(tool_results)
            if content_val:
                messages.append({"role": role, "content": content_val})
        elif role == "assistant" and tool_uses:
            entry: Dict[str, Any] = {"role": "assistant", "content": content_val or "", "tool_calls": tool_uses}
            messages.append(entry)
        else:
            messages.append({"role": role, "content": content_val})

    tools: List[Dict[str, Any]] = []
    for t in body.get("tools") or []:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": str(t["name"]),
                    "description": str(t.get("description") or ""),
                    "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
        )

    tool_choice, parallel_tool_calls = translate_anthropic_tool_choice(body.get("tool_choice"))
    response_format = translate_anthropic_output_config(body.get("output_config"))

    return {
        "messages": messages,
        "tools": tools or None,
        "temperature": body.get("temperature"),
        "max_tokens": body.get("max_tokens"),
        "tool_choice": tool_choice,
        "parallel_tool_calls": parallel_tool_calls,
        "response_format": response_format,
    }


def openai_request_to_anthropic(
    messages: List[Dict[str, Any]],
    model: str,
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    extra_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Translate canonical OpenAI messages + tools into an Anthropic /v1/messages payload."""
    system_parts: List[str] = []
    anth_msgs: List[Dict[str, Any]] = []
    prev_is_tool_user = False

    for msg in messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content") or ""
        if role in {"system", "developer"}:
            if isinstance(content, list):
                sys_txt = "\n".join(
                    str(part.get("text") or "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ).strip()
                if sys_txt:
                    system_parts.append(sys_txt)
            elif content:
                system_parts.append(str(content))
            continue

        if role == "tool":
            if isinstance(content, list):
                res_txt = "\n".join(
                    str(b.get("text", b)) if isinstance(b, dict) else str(b) for b in content
                )
            else:
                res_txt = str(content)
            tool_result_block = {
                "type": "tool_result",
                "tool_use_id": str(msg.get("tool_call_id") or "toolu_0"),
                "content": res_txt,
            }
            if prev_is_tool_user and anth_msgs:
                anth_msgs[-1]["content"].append(tool_result_block)
            else:
                anth_msgs.append({"role": "user", "content": [tool_result_block]})
                prev_is_tool_user = True
            continue

        if role == "assistant" and msg.get("tool_calls"):
            blocks: List[Dict[str, Any]] = []
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                        blocks.append({"type": "text", "text": str(part["text"])})
            elif content:
                blocks.append({"type": "text", "text": str(content)})
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_in = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except json.JSONDecodeError:
                    parsed_in = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(tc.get("id") or "toolu_0"),
                        "name": str(fn.get("name") or ""),
                        "input": parsed_in if isinstance(parsed_in, dict) else {},
                    }
                )
            anth_msgs.append({"role": "assistant", "content": blocks})
            prev_is_tool_user = False
            continue

        target_role = "assistant" if role == "assistant" else "user"
        if isinstance(content, list):
            anth_blocks: List[Dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    anth_blocks.append({"type": "text", "text": str(part)})
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    anth_blocks.append({"type": "text", "text": str(part.get("text") or "")})
                elif ptype == "image_url":
                    img = part.get("image_url")
                    url = str(img.get("url") if isinstance(img, dict) else img or "").strip()
                    if url.startswith("data:") and ";base64," in url:
                        header, b64 = url.split(";base64,", 1)
                        media_type = header[5:] or "image/png"
                        anth_blocks.append(
                            {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}}
                        )
                    elif url:
                        anth_blocks.append({"type": "image", "source": {"type": "url", "url": url}})
            if target_role == "user" and prev_is_tool_user and anth_msgs:
                non_empty = [
                    b for b in anth_blocks if not (b.get("type") == "text" and not str(b.get("text") or "").strip())
                ]
                anth_msgs[-1]["content"].extend(non_empty)
            else:
                anth_msgs.append({"role": target_role, "content": anth_blocks or ""})
        else:
            text_val = str(content)
            if target_role == "user" and prev_is_tool_user and anth_msgs:
                if text_val.strip():
                    anth_msgs[-1]["content"].append({"type": "text", "text": text_val})
            else:
                anth_msgs.append({"role": target_role, "content": text_val})
        prev_is_tool_user = False

    extras = extra_params if isinstance(extra_params, dict) else {}
    effective_max_tokens = max_tokens or extras.get("max_tokens") or extras.get("max_completion_tokens") or 1024
    payload: Dict[str, Any] = {
        "model": model,
        "max_tokens": int(effective_max_tokens),
        "messages": anth_msgs or [{"role": "user", "content": ""}],
    }
    if system_parts:
        payload["system"] = "\n\n".join(system_parts)
    if temperature is not None:
        payload["temperature"] = temperature
    if extras.get("top_p") is not None:
        payload["top_p"] = extras["top_p"]
    if extras.get("top_k") is not None:
        payload["top_k"] = extras["top_k"]
    stop_val = extras.get("stop_sequences") or extras.get("stop")
    if isinstance(stop_val, str) and stop_val:
        payload["stop_sequences"] = [stop_val]
    elif isinstance(stop_val, list) and stop_val:
        payload["stop_sequences"] = [str(s) for s in stop_val]
    if tools:
        anth_tools: List[Dict[str, Any]] = []
        for t in tools:
            fn = t.get("function") if isinstance(t, dict) else None
            if not isinstance(fn, dict) or not fn.get("name"):
                continue
            anth_tools.append(
                {
                    "name": str(fn["name"]),
                    "description": str(fn.get("description") or ""),
                    "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                }
            )
        if anth_tools:
            payload["tools"] = anth_tools
            tc_val = extras.get("tool_choice")
            if tc_val == "auto":
                payload["tool_choice"] = {"type": "auto"}
            elif tc_val == "required":
                payload["tool_choice"] = {"type": "any"}
            elif tc_val == "none":
                payload["tool_choice"] = {"type": "none"}
            elif isinstance(tc_val, dict):
                if tc_val.get("type") == "function" and isinstance(tc_val.get("function"), dict) and tc_val["function"].get("name"):
                    payload["tool_choice"] = {"type": "tool", "name": str(tc_val["function"]["name"])}
                elif tc_val.get("type") in {"auto", "any", "none", "tool"}:
                    payload["tool_choice"] = tc_val
            if extras.get("parallel_tool_calls") is False and isinstance(payload.get("tool_choice"), dict):
                payload["tool_choice"] = {**payload["tool_choice"], "disable_parallel_tool_use": True}

    rf = extras.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_schema" and isinstance(rf.get("json_schema"), dict):
        js = rf["json_schema"]
        if isinstance(js.get("schema"), dict):
            payload["output_config"] = {
                "format": {"type": "json_schema", "schema": js["schema"]}
            }

    return payload


def extract_anthropic_response(data: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]], int, int]:
    """Extract (content_text, openai_tool_calls, input_tokens, output_tokens) from Anthropic response JSON."""
    text, tool_calls, _ = _flatten_content_blocks(data.get("content") or [])
    usage = data.get("usage") or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    return text, tool_calls, in_tok, out_tok


@dataclass
class AnthropicStreamAccumulator:
    """Reassembles Anthropic SSE events into canonical text, tool_calls, and token usage."""

    text_parts: List[str] = field(default_factory=list)
    tool_blocks: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    saw_first_output: bool = False

    def feed_data_json(self, event_data: Dict[str, Any]) -> bool:
        """Process one parsed SSE `data:` JSON event. Returns True when first output token arrives."""
        ev_type = event_data.get("type")
        is_first = False

        if ev_type == "message_start":
            usage = ((event_data.get("message") or {}).get("usage")) or {}
            self.input_tokens = int(usage.get("input_tokens") or self.input_tokens)
            self.output_tokens = int(usage.get("output_tokens") or self.output_tokens)

        elif ev_type == "content_block_start":
            idx = int(event_data.get("index", 0))
            block = event_data.get("content_block") or {}
            if block.get("type") == "tool_use":
                if not self.saw_first_output:
                    self.saw_first_output = True
                    is_first = True
                self.tool_blocks[idx] = {
                    "id": str(block.get("id") or f"toolu_{idx}"),
                    "name": str(block.get("name") or ""),
                    "input_json_parts": [],
                    "initial_input": block.get("input") if isinstance(block.get("input"), dict) and block.get("input") else None,
                }
            elif block.get("type") == "text" and block.get("text"):
                if not self.saw_first_output:
                    self.saw_first_output = True
                    is_first = True
                self.text_parts.append(str(block["text"]))

        elif ev_type == "content_block_delta":
            idx = int(event_data.get("index", 0))
            delta = event_data.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta" and delta.get("text"):
                if not self.saw_first_output:
                    self.saw_first_output = True
                    is_first = True
                self.text_parts.append(str(delta["text"]))
            elif dtype == "input_json_delta" and delta.get("partial_json") is not None:
                if idx in self.tool_blocks:
                    self.tool_blocks[idx]["input_json_parts"].append(str(delta["partial_json"]))

        elif ev_type == "message_delta":
            usage = event_data.get("usage") or {}
            if usage.get("output_tokens") is not None:
                self.output_tokens = int(usage["output_tokens"])

        return is_first

    def finalize(self) -> Tuple[str, List[Dict[str, Any]], int, int]:
        tool_calls: List[Dict[str, Any]] = []
        for idx in sorted(self.tool_blocks.keys()):
            tb = self.tool_blocks[idx]
            raw_json = "".join(tb["input_json_parts"]).strip()
            if not raw_json and tb["initial_input"] is not None:
                raw_json = json.dumps(tb["initial_input"])
            tool_calls.append(
                {
                    "id": tb["id"],
                    "type": "function",
                    "function": {
                        "name": tb["name"],
                        "arguments": raw_json or "{}",
                    },
                }
            )
        return "".join(self.text_parts), tool_calls, self.input_tokens, self.output_tokens
