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


def _flatten_content_blocks(content: Any) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split Anthropic message content into (text, tool_use_blocks, tool_result_blocks)."""
    if isinstance(content, str):
        return content, [], []
    if not isinstance(content, list):
        return str(content or ""), [], []

    texts: List[str] = []
    tool_uses: List[Dict[str, Any]] = []
    tool_results: List[Dict[str, Any]] = []

    for block in content:
        if not isinstance(block, dict):
            texts.append(str(block))
            continue
        btype = block.get("type")
        if btype == "text":
            texts.append(str(block.get("text") or ""))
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
        text, tool_uses, tool_results = _flatten_content_blocks(msg.get("content"))

        if tool_results:
            messages.extend(tool_results)
            if text:
                messages.append({"role": role, "content": text})
        elif role == "assistant" and tool_uses:
            entry: Dict[str, Any] = {"role": "assistant", "content": text or "", "tool_calls": tool_uses}
            messages.append(entry)
        else:
            messages.append({"role": role, "content": text})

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

    return {
        "messages": messages,
        "tools": tools or None,
        "temperature": body.get("temperature"),
        "max_tokens": body.get("max_tokens"),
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

    for msg in messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content") or ""
        if role == "system":
            if content:
                system_parts.append(str(content))
            continue

        if role == "tool":
            anth_msgs.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": str(msg.get("tool_call_id") or "toolu_0"),
                            "content": str(content),
                        }
                    ],
                }
            )
            continue

        if role == "assistant" and msg.get("tool_calls"):
            blocks: List[Dict[str, Any]] = []
            if content:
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
            continue

        anth_msgs.append({"role": "assistant" if role == "assistant" else "user", "content": str(content)})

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
