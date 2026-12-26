"""Zero-bloat third-party token & usage-quota saver primitives for multi-model coding harnesses.

Provides five pure-Python guardrails with zero external dependencies:
1. LoopGuard: stops runaway identical consecutive tool-call / retry spirals cleanly.
2. inject_prompt_cache_breakpoints: attaches up to 4 ephemeral cache_control markers
   on Anthropic /v1/messages and OpenRouter anthropic/* / google/* payloads.
3. PrefixStabilityTracker: detects dynamic system-prompt prefixes (timestamps/UUIDs)
   that silently bust provider KV-cache hit rates.
4. is_auxiliary_utility_turn: conservatively identifies zero-tool utility prompts
   (conversation title, commit-title, short tagging) eligible for cheap/local offload.
5. Synthetic OpenAI & Anthropic response/SSE builders for instant local cache replay
   and clean loop-guard halting.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
from difflib import SequenceMatcher
import hashlib
import json
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

_AUXILIARY_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b(?:generate|create|write|suggest|return|output)\b.{0,45}\b(?:concise|short|brief|3[-–]5\s*word)?\s*(?:chat|conversation|session|thread)?\s*title\b"),
    re.compile(r"(?i)\btitle\s+(?:for|of)\s+(?:this|the)\s+(?:chat|conversation|session|thread)\b"),
    re.compile(r"(?i)\b(?:generate|write)\s+(?:a\s+)?(?:short|concise|brief|one[- ]line)\s+(?:commit\s+message|pr\s+title|subject\s+line)\b"),
    re.compile(r"(?i)\bsummarize\s+(?:this|the)\s+(?:topic|conversation)\s+in\s+(?:\d+\s+words|one\s+sentence|a\s+few\s+words)\b"),
)


def estimate_prompt_tokens(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    system: Any = None,
) -> int:
    """Fast ~4 chars/token estimate for logging saved prompt tokens without a tokenizer dep."""
    total_chars = 0
    if system:
        total_chars += len(system if isinstance(system, str) else json.dumps(system, separators=(",", ":")))
    if messages:
        total_chars += len(json.dumps(messages, separators=(",", ":")))
    if tools:
        total_chars += len(json.dumps(tools, separators=(",", ":")))
    return max(1, total_chars // 4) if total_chars > 0 else 0


def _extract_system_prefix(messages: List[Dict[str, Any]], system: Any = None, limit: int = 256) -> str:
    if isinstance(system, str) and system.strip():
        return system.strip()[:limit]
    if isinstance(system, list):
        parts = [str(b.get("text") or "") for b in system if isinstance(b, dict) and b.get("type") == "text"]
        joined = "\n".join(p for p in parts if p).strip()
        if joined:
            return joined[:limit]
    for m in messages or []:
        if isinstance(m, dict) and m.get("role") == "system":
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                return c.strip()[:limit]
            if isinstance(c, list):
                parts = [str(b.get("text") or "") for b in c if isinstance(b, dict) and b.get("type") == "text"]
                joined = "\n".join(p for p in parts if p).strip()
                if joined:
                    return joined[:limit]
    return ""


_CACHEABLE_BLOCK_TYPES = frozenset({"text", "tool_use", "tool_result", "document", "image"})
_TURN_ID_KEYS = frozenset({"id", "tool_call_id", "tool_use_id"})


def _last_cacheable_block(blocks: Any) -> Optional[Dict[str, Any]]:
    """Return the last non-empty cacheable block, skipping thinking/redacted_thinking/empty text."""
    if not isinstance(blocks, list):
        return None
    for blk in reversed(blocks):
        if not isinstance(blk, dict):
            continue
        btype = blk.get("type")
        if btype not in _CACHEABLE_BLOCK_TYPES:
            continue
        if btype == "text" and not str(blk.get("text") or "").strip():
            continue
        return blk
    return None


def _strip_turn_ids(obj: Any) -> Any:
    """Recursively drop per-turn call/tool IDs so stuck retry loops still match."""
    if isinstance(obj, dict):
        return {k: _strip_turn_ids(v) for k, v in obj.items() if k not in _TURN_ID_KEYS}
    if isinstance(obj, list):
        return [_strip_turn_ids(item) for item in obj]
    return obj


def _has_existing_cache_control(obj: Any) -> bool:
    if isinstance(obj, dict):
        if "cache_control" in obj:
            return True
        return any(_has_existing_cache_control(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_existing_cache_control(item) for item in obj)
    return False


def _supports_openrouter_cache_control(base_url: str, model: str) -> bool:
    try:
        host = (urlparse(base_url).hostname or "").lower()
    except ValueError:
        return False
    if host != "openrouter.ai" and not host.endswith(".openrouter.ai"):
        return False
    m = (model or "").strip().lower()
    return m.startswith("anthropic/") or m.startswith("google/") or "claude" in m


def inject_prompt_cache_breakpoints(
    body: Dict[str, Any],
    protocol: str,
    base_url: str,
    model: str,
) -> Tuple[Dict[str, Any], int]:
    """Attach up to 4 ephemeral prompt-cache breakpoints when absent (never mutates input).

    Applies cleanly to:
    - Native Anthropic `/v1/messages` payloads (`protocol == "anthropic"`).
    - OpenRouter `/v1/chat/completions` calls targeting Anthropic or Gemini models.

    Returns `(updated_body, breakpoints_added)`.
    """
    proto = (protocol or "openai").strip().lower()
    if proto not in {"anthropic", "openai"}:
        return body, 0

    if proto == "openai" and not _supports_openrouter_cache_control(base_url, model):
        return body, 0

    if _has_existing_cache_control(body):
        return body, 0

    out = copy.deepcopy(body)
    added = 0
    max_breakpoints = 4

    if proto == "anthropic":
        # 1. Last tool schema entry (static across turns)
        tools = out.get("tools")
        if isinstance(tools, list) and tools and isinstance(tools[-1], dict) and added < max_breakpoints:
            tools[-1]["cache_control"] = {"type": "ephemeral"}
            added += 1

        # 2. System prompt block (when substantive >= 200 chars)
        sys_val = out.get("system")
        if isinstance(sys_val, str) and len(sys_val.strip()) >= 200 and added < max_breakpoints:
            out["system"] = [{"type": "text", "text": sys_val, "cache_control": {"type": "ephemeral"}}]
            added += 1
        elif isinstance(sys_val, list) and sys_val and added < max_breakpoints:
            total_sys = sum(len(str(b.get("text") or "")) for b in sys_val if isinstance(b, dict))
            target = _last_cacheable_block(sys_val)
            if total_sys >= 200 and target is not None:
                target["cache_control"] = {"type": "ephemeral"}
                added += 1

        # 3. Penultimate conversation message (stabilizes cumulative multi-turn history prefix)
        msgs = out.get("messages")
        if isinstance(msgs, list) and len(msgs) >= 2 and added < max_breakpoints:
            prefix_chars = len(json.dumps(msgs[:-1], separators=(",", ":")))
            penult = msgs[-2]
            if prefix_chars >= 200 and isinstance(penult, dict):
                content = penult.get("content")
                if isinstance(content, str) and content.strip():
                    penult["content"] = [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]
                    added += 1
                else:
                    target = _last_cacheable_block(content)
                    if target is not None:
                        target["cache_control"] = {"type": "ephemeral"}
                        added += 1

        return (out, added) if added > 0 else (body, 0)

    # OpenRouter OpenAI-compatible format for anthropic/* and google/* models
    msgs = out.get("messages")
    if isinstance(msgs, list) and msgs:
        # 1. Mark system message when >= 200 chars
        for m in msgs:
            if added >= max_breakpoints:
                break
            if isinstance(m, dict) and m.get("role") == "system":
                c = m.get("content")
                if isinstance(c, str) and len(c.strip()) >= 200:
                    m["content"] = [{"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}]
                    added += 1
                elif isinstance(c, list) and len(json.dumps(c, separators=(",", ":"))) >= 200:
                    target = _last_cacheable_block(c)
                    if target is not None:
                        target["cache_control"] = {"type": "ephemeral"}
                        added += 1
                break

        # 2. Mark penultimate non-system message when cumulative history is multi-turn
        if len(msgs) >= 3 and added < max_breakpoints:
            prefix_chars = len(json.dumps(msgs[:-1], separators=(",", ":")))
            penult = msgs[-2]
            if prefix_chars >= 200 and isinstance(penult, dict) and penult.get("role") in {"user", "assistant"}:
                c = penult.get("content")
                if isinstance(c, str) and c.strip():
                    penult["content"] = [{"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}]
                    added += 1
                else:
                    target = _last_cacheable_block(c)
                    if target is not None:
                        target["cache_control"] = {"type": "ephemeral"}
                        added += 1

    return (out, added) if added > 0 else (body, 0)


class PrefixStabilityTracker:
    """Detects dynamic system-prompt prefixes (e.g. per-second timestamps) that bust KV caches."""

    def __init__(self, max_keys: int = 64):
        self._lock = threading.Lock()
        self._last_prefix: OrderedDict[str, str] = OrderedDict()
        self._max_keys = max(4, max_keys)
        self.bust_count: int = 0
        self.last_bust_detail: Optional[str] = None

    def observe(self, model: str, messages: List[Dict[str, Any]], system: Any = None) -> Tuple[bool, Optional[str]]:
        prefix = _extract_system_prefix(messages, system=system, limit=256)
        if len(prefix) < 40:
            return False, None
        key = (model or "default").strip().lower()
        with self._lock:
            prev = self._last_prefix.get(key)
            self._last_prefix[key] = prefix
            self._last_prefix.move_to_end(key)
            while len(self._last_prefix) > self._max_keys:
                self._last_prefix.popitem(last=False)

            if prev is None or prev == prefix:
                return False, None

            # Similar static template (>=55% match) that mutates near the start -> classic timestamp/UUID cache-bust!
            ratio = SequenceMatcher(None, prev, prefix).ratio()
            if ratio >= 0.55:
                self.bust_count += 1
                self.last_bust_detail = (
                    f"System prompt prefix mutated on '{model}' (similarity {ratio:.0%}) — "
                    "dynamic timestamps/IDs at the top of system prompts bust provider prompt caches."
                )
                return True, self.last_bust_detail
            return False, None


class LoopGuard:
    """Sliding-window detector that halts runaway identical consecutive harness retry loops."""

    def __init__(self, window_s: float = 120.0, max_entries: int = 256):
        self.window_s = float(window_s)
        self.max_entries = max(16, max_entries)
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, List[float]] = OrderedDict()
        self._fp_session: Dict[str, str] = {}

    def reset_session(self, session_id: Optional[str]) -> int:
        """Clear prior loop streaks for a session when a fresh Turn-1 conversation begins (QA-64)."""
        sid = (session_id or "").strip()
        if not sid:
            return 0
        removed = 0
        with self._lock:
            to_drop = [fp for fp, owner in self._fp_session.items() if owner == sid]
            for fp in to_drop:
                self._buckets.pop(fp, None)
                self._fp_session.pop(fp, None)
                removed += 1
        return removed

    @staticmethod
    def _fingerprint(
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        system: Any = None,
        session_id: Optional[str] = None,
    ) -> str:
        # Hash model + session_id + system prefix + normalized last 2 messages + tool names so
        # rotating call/tool IDs cannot evade loop detection and distinct sessions stay isolated.
        tail = _strip_turn_ids(messages[-2:] if messages else [])
        sys_prefix = _extract_system_prefix(messages or [], system=system, limit=512)
        sys_hash = hashlib.sha256(sys_prefix.encode("utf-8")).hexdigest()[:16] if sys_prefix else ""
        tool_names = [
            ((t.get("function") or {}).get("name") or t.get("name") or "")
            for t in (tools or [])
            if isinstance(t, dict)
        ]
        blob = json.dumps(
            {
                "m": (model or "").strip().lower(),
                "sid": (session_id or "").strip(),
                "sys": sys_hash,
                "tail": tail,
                "tn": tool_names,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @staticmethod
    def _has_turn_history(messages: List[Dict[str, Any]]) -> bool:
        return len(messages) >= 3 or any(
            isinstance(m, dict) and m.get("role") in {"assistant", "tool"} for m in messages
        )

    def check_only(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        max_identical: int = 3,
        tools: Optional[List[Dict[str, Any]]] = None,
        now: Optional[float] = None,
        system: Any = None,
        session_id: Optional[str] = None,
    ) -> Tuple[bool, int]:
        """Check whether sending this turn would hit the loop limit WITHOUT recording it yet.

        Call `record()` only after upstream returns HTTP 200 so failed HTTP 4xx/5xx retries
        never falsely increment the loop streak.
        """
        if max_identical <= 0:
            return False, 0
        msgs = messages or []
        if not self._has_turn_history(msgs):
            self.reset_session(session_id)
            return False, 0
        ts = time.monotonic() if now is None else float(now)
        cutoff = ts - self.window_s
        fp = self._fingerprint(model, msgs, tools, system=system, session_id=session_id)
        with self._lock:
            hits = [t for t in self._buckets.get(fp, []) if t >= cutoff]
            if hits:
                self._buckets[fp] = hits
            elif fp in self._buckets:
                del self._buckets[fp]
            projected = len(hits) + 1
            return projected >= max_identical, projected

    def record(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        now: Optional[float] = None,
        system: Any = None,
        session_id: Optional[str] = None,
    ) -> int:
        """Record a successful (HTTP 200) multi-turn request in the sliding window."""
        msgs = messages or []
        if not self._has_turn_history(msgs):
            self.reset_session(session_id)
            return 0
        ts = time.monotonic() if now is None else float(now)
        cutoff = ts - self.window_s
        fp = self._fingerprint(model, msgs, tools, system=system, session_id=session_id)
        sid = (session_id or "").strip()
        with self._lock:
            hits = [t for t in self._buckets.get(fp, []) if t >= cutoff]
            hits.append(ts)
            self._buckets[fp] = hits
            self._fp_session[fp] = sid
            self._buckets.move_to_end(fp)
            while len(self._buckets) > self.max_entries:
                evicted_fp, _ = self._buckets.popitem(last=False)
                self._fp_session.pop(evicted_fp, None)
            return len(hits)

    def check_and_record(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        max_identical: int = 3,
        tools: Optional[List[Dict[str, Any]]] = None,
        now: Optional[float] = None,
        system: Any = None,
        session_id: Optional[str] = None,
    ) -> Tuple[bool, int]:
        """Record turn fingerprint and return `(is_loop_blocked, seen_count_in_window)`.

        Requires multi-turn history (>= 3 messages or an assistant/tool turn) so
        stateless single-turn [system, user] requests are never falsely halted.
        """
        if max_identical <= 0:
            return False, 0
        msgs = messages or []
        if not self._has_turn_history(msgs):
            self.reset_session(session_id)
            return False, 0
        count = self.record(model, msgs, tools=tools, now=now, system=system, session_id=session_id)
        return count >= max_identical, count


def is_auxiliary_utility_turn(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: Optional[int] = None,
    system: Any = None,
) -> Tuple[bool, str]:
    """Conservatively classify zero-tool utility turns (titles, short summaries) safe to offload.

    Tool-bearing turns and multi-turn (>4 message) sessions ALWAYS return (False, "").
    """
    if tools:
        return False, ""
    if not messages or len(messages) > 4:
        return False, ""

    # Gather system + user text (never classify huge prompts > 4000 chars as utility)
    chunks: List[str] = []
    if isinstance(system, str):
        chunks.append(system)
    elif isinstance(system, list):
        chunks.extend(str(b.get("text") or "") for b in system if isinstance(b, dict) and b.get("type") == "text")

    for m in messages:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, str):
            chunks.append(c)
        elif isinstance(c, list):
            chunks.extend(str(b.get("text") or "") for b in c if isinstance(b, dict) and b.get("type") == "text")

    combined = "\n".join(chunks)
    if len(combined) > 4000:
        return False, ""

    for pat in _AUXILIARY_PATTERNS:
        if pat.search(combined):
            return True, "title_or_summary_utility"

    if max_tokens is not None and 0 < int(max_tokens) <= 48 and len(combined) <= 1200:
        return True, "short_max_tokens_utility"

    return False, ""


def build_openai_chat_response(
    model: str,
    content: str,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    finish_reason: str = "stop",
) -> Dict[str, Any]:
    """Construct a valid OpenAI /v1/chat/completions JSON payload."""
    msg: Dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
        if finish_reason == "stop":
            finish_reason = "tool_calls"
    return {
        "id": f"chatcmpl-qs-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def build_openai_sse_chunks(
    model: str,
    content: str,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    finish_reason: str = "stop",
) -> List[bytes]:
    """Build valid OpenAI SSE stream frames for cached replay or clean loop-guard halting."""
    cid = f"chatcmpl-qs-{int(time.time() * 1000)}"
    created = int(time.time())
    chunks: List[bytes] = []
    if content:
        frame = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}],
        }
        chunks.append(f"data: {json.dumps(frame, separators=(',', ':'))}\n\n".encode("utf-8"))
    if tool_calls:
        indexed_tcs = [{**tc, "index": idx} for idx, tc in enumerate(tool_calls)]
        frame = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": indexed_tcs}, "finish_reason": None}],
        }
        chunks.append(f"data: {json.dumps(frame, separators=(',', ':'))}\n\n".encode("utf-8"))
        if finish_reason == "stop":
            finish_reason = "tool_calls"
    end_frame = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    chunks.append(f"data: {json.dumps(end_frame, separators=(',', ':'))}\n\n".encode("utf-8"))
    chunks.append(b"data: [DONE]\n\n")
    return chunks


def build_anthropic_message_response(
    model: str,
    content: str,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> Dict[str, Any]:
    """Construct a valid Anthropic /v1/messages JSON payload."""
    blocks: List[Dict[str, Any]] = []
    if content:
        blocks.append({"type": "text", "text": content})
    stop_reason = "end_turn"
    if tool_calls:
        stop_reason = "tool_use"
        for idx, tc in enumerate(tool_calls):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                parsed_args = {}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": str(tc.get("id") or f"toolu_qs_{idx}"),
                    "name": str(fn.get("name") or tc.get("name") or "tool"),
                    "input": parsed_args if isinstance(parsed_args, dict) else {},
                }
            )
    if not blocks:
        blocks.append({"type": "text", "text": ""})
    return {
        "id": f"msg_qs_{int(time.time() * 1000)}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


def build_anthropic_sse_chunks(
    model: str,
    content: str,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> List[bytes]:
    """Build valid Anthropic /v1/messages SSE stream events for cached replay or clean loop-guard halting."""
    msg_id = f"msg_qs_{int(time.time() * 1000)}"
    out: List[bytes] = []

    def _ev(name: str, data: Dict[str, Any]) -> bytes:
        return f"event: {name}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode("utf-8")

    out.append(
        _ev(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": input_tokens, "output_tokens": 0},
                },
            },
        )
    )
    block_idx = 0
    if content or not tool_calls:
        out.append(_ev("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "text", "text": ""}}))
        if content:
            out.append(_ev("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": content}}))
        out.append(_ev("content_block_stop", {"type": "content_block_stop", "index": block_idx}))
        block_idx += 1

    stop_reason = "end_turn"
    if tool_calls:
        stop_reason = "tool_use"
        for tc in tool_calls:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
            out.append(
                _ev(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": block_idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": str(tc.get("id") or f"toolu_qs_{block_idx}"),
                            "name": str(fn.get("name") or tc.get("name") or "tool"),
                            "input": {},
                        },
                    },
                )
            )
            out.append(
                _ev(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": block_idx,
                        "delta": {"type": "input_json_delta", "partial_json": args_str},
                    },
                )
            )
            out.append(_ev("content_block_stop", {"type": "content_block_stop", "index": block_idx}))
            block_idx += 1

    out.append(
        _ev(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": output_tokens},
            },
        )
    )
    out.append(_ev("message_stop", {"type": "message_stop"}))
    return out
