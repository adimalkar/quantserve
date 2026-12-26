"""Ultra-thin, zero-bloat stdio MCP server (JSON-RPC 2.0) exposing only 3 compact tools."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import ipaddress
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, TextIO
from urllib.parse import urlparse

from quantserve import __version__
from quantserve.shadow.config import EndpointTarget, ShadowConfig, is_local_url, load_shadow_config, resolve_db_path
from quantserve.shadow.replay import replay_captures
from quantserve.shadow.store import CaptureStore

SUPPORTED_PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
MCP_LOG_LEVELS = ("debug", "info", "notice", "warning", "error", "critical", "alert", "emergency")
MCP_SERVER_INSTRUCTIONS = (
    "Always call quantserve_summary first (~150 tokens) to inspect migration parity, quota_saved, and "
    "failure_clusters before calling quantserve_inspect on 1-2 failing sample_ids. Only invoke "
    "quantserve_replay after fixing prompts or selecting a candidate; primary responses stay cached in "
    "local SQLite and are never re-billed."
)


class _InvalidParamsError(ValueError):
    """Raised when JSON-RPC / MCP tool params violate declared inputSchema (maps to -32602)."""


def _check_allowed_keys(args: Dict[str, Any], allowed: set[str], tool_name: str) -> None:
    extra = sorted(set(args.keys()) - allowed)
    if extra:
        raise _InvalidParamsError(f"Unknown parameter(s) for {tool_name}: {', '.join(extra)}")


def _parse_strict_int(value: Any, name: str, *, minimum: int, maximum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _InvalidParamsError(f"Parameter '{name}' must be an integer")
    if value < minimum:
        raise _InvalidParamsError(f"Parameter '{name}' must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise _InvalidParamsError(f"Parameter '{name}' must be <= {maximum}")
    return value


def _validate_mcp_candidate_url(url: str, config: ShadowConfig) -> None:
    """Defend quantserve_replay against SSRF (scheme, metadata IPs, unconfigured remote hosts)."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("candidate_url must be a valid http:// or https:// URL with a hostname.")

    host = parsed.hostname.lower()
    # Always block cloud metadata / link-local / unspecified addresses
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_unspecified or ip.is_multicast:
            raise ValueError(f"Blocked disallowed IP address '{host}' in candidate_url.")
    except ValueError as exc:
        if "Blocked disallowed" in str(exc):
            raise

    if is_local_url(url):
        return

    configured_hosts = set()
    for ep in [config.primary, *config.candidates]:
        try:
            eh = (urlparse(ep.base_url).hostname or "").lower()
            if eh:
                configured_hosts.add(eh)
        except ValueError:
            pass
    if host in configured_hosts:
        return

    if os.environ.get("QUANTSERVE_MCP_ALLOW_REMOTE_URLS", "").strip().lower() in {"1", "true", "yes"}:
        return

    raise ValueError(
        f"Blocked unconfigured remote candidate_url host '{host}' to prevent SSRF. "
        "Add the endpoint to quantserve.yaml, target localhost, or set QUANTSERVE_MCP_ALLOW_REMOTE_URLS=1."
    )

_SUMMARY_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "candidate": {"type": ["string", "null"]},
        "all_candidates": {"type": "array", "items": {"type": "string"}},
        "verdict": {"type": "string"},
        "verdict_summary": {"type": "string"},
        "compared": {"type": "integer"},
        "untested": {"type": "integer"},
        "slow_matches": {"type": "integer"},
        "parity_pct": {"type": "number"},
        "est_monthly_savings_usd": {"type": "number"},
        "savings_pct": {"type": "number"},
        "pricing_unknown": {"type": "boolean"},
        "pricing_note": {"type": ["string", "null"]},
        "speedup_x": {"type": ["number", "null"]},
        "slowdown_x": {"type": ["number", "null"]},
        "latency_summary": {"type": ["string", "null"]},
        "today_spend_usd": {"type": "number"},
        "quota_saved": {"type": "object"},
        "canary_tasks": {"type": "object"},
        "ready_workflows": {"type": "object"},
        "failure_clusters": {"type": "array", "items": {"type": "object"}},
        "db_path": {"type": "string"},
        "db_exists": {"type": "boolean"},
        "hint": {"type": "string"},
    },
    "required": ["verdict", "compared", "parity_pct", "est_monthly_savings_usd", "failure_clusters"],
}

# Intentionally compact 3-tool schema with explicit MCP annotations, routing guidance & outputSchema.
MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "quantserve_summary",
        "title": "Get Shadow Migration Summary",
        "description": (
            "Read-only summary (~150 tokens) of live local SQLite shadow captures: verdict, parity %, projected monthly "
            "$ savings, P95 speedup, and grouped failure clusters with sample_ids. Call this FIRST before "
            "quantserve_inspect or quantserve_replay to discover candidate labels and failing capture IDs. "
            "Returns compared=0 when the database is empty; makes zero external API calls."
        ),
        "annotations": {
            "title": "Get Shadow Migration Summary",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "candidate": {
                    "type": "string",
                    "description": "Optional candidate label to summarize (defaults to active/first candidate in SQLite).",
                },
                "monthly_volume": {
                    "type": "integer",
                    "minimum": 100,
                    "description": "Monthly request volume used to project USD savings (defaults to quantserve.yaml monthly_request_volume, typically 100000).",
                },
            },
        },
        "outputSchema": _SUMMARY_OUTPUT_SCHEMA,
    },
    {
        "name": "quantserve_inspect",
        "title": "Inspect Captured Request Diff",
        "description": (
            "Read-only inspection (~200 tokens) of one captured request's prompt, Primary vs. Candidate outputs, "
            "deterministic JSON/tool-call diff, and cost delta from local SQLite. Call AFTER quantserve_summary using "
            "a sample_id from failure_clusters; use quantserve_replay (not this tool) to re-run prompts against an "
            "endpoint. Makes zero external network calls and returns isError=true if capture_id is not found."
        ),
        "annotations": {
            "title": "Inspect Captured Request Diff",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "capture_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Capture ID to inspect (from quantserve_summary failure_clusters[].sample_ids, e.g. 'vllm-manifest-json' or 'req_abcd1234').",
                },
                "id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional alias for capture_id.",
                },
                "candidate": {
                    "type": "string",
                    "description": "Optional candidate label from quantserve_summary.all_candidates (defaults to the first candidate stored for this capture).",
                },
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "prompt": {"type": "string"},
                "primary_model": {"type": "string"},
                "primary_output": {"type": "string"},
                "primary_tool_calls": {"type": "array", "items": {"type": "object"}},
                "candidate": {"type": ["string", "null"]},
                "candidate_output": {"type": ["string", "null"]},
                "candidate_tool_calls": {"type": "array", "items": {"type": "object"}},
                "failure_type": {"type": "string"},
                "latency_warning": {"type": "boolean"},
                "diff_details": {"type": "array", "items": {"type": "string"}},
                "json_diff": {"type": "object"},
                "tool_diff": {"type": "object"},
                "cost_delta_usd": {"type": "number"},
                "human_verdict": {"type": ["string", "null"]},
            },
            "required": ["id", "prompt", "primary_model", "primary_output", "failure_type"],
        },
    },
    {
        "name": "quantserve_replay",
        "title": "Replay Captured Prompts Against Candidate",
        "description": (
            "Re-runs previously captured prompts from local SQLite against a candidate LLM endpoint while reusing "
            "cached responses at $0 and enforcing max_daily_spend_usd (Primary is NEVER re-billed). Call AFTER "
            "quantserve_summary and quantserve_inspect to verify prompt or model fixes—do not use for read-only "
            "inspection. Returns {replayed, cache_hits, summary} with updated parity and failure clusters."
        ),
        "annotations": {
            "title": "Replay Captured Prompts Against Candidate",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "candidate_url": {
                    "type": "string",
                    "description": "Optional OpenAI-compatible or Anthropic base URL override (pass together with candidate_model; defaults to first candidate in quantserve.yaml).",
                },
                "candidate_model": {
                    "type": "string",
                    "description": "Optional candidate model ID override (pass together with candidate_url; defaults to first candidate in quantserve.yaml).",
                },
                "only_diverged": {
                    "type": "boolean",
                    "default": True,
                    "description": "When true (default), replays only previously diverged requests; set false to replay all captures.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "default": 20,
                    "description": "Maximum number of captured requests to replay (1–200, default 20).",
                },
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "replayed": {"type": "integer", "description": "Captures replayed against candidate"},
                "cache_hits": {"type": "integer", "description": "Captures served from $0 SHA256 SQLite cache"},
                "summary": {"type": "object", "description": "Updated compact summary digest matching quantserve_summary output"},
            },
            "required": ["replayed", "cache_hits", "summary"],
        },
    },
]


def format_compact_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Strip UI-only fields to produce an ultra-compact ~150-token digest for coding agents."""
    qs = summary.get("quota_saved") or {}
    out: Dict[str, Any] = {
        "candidate": summary.get("active_candidate"),
        "all_candidates": summary.get("candidate_labels", []),
        "verdict": summary.get("verdict"),
        "verdict_summary": summary.get("verdict_summary", ""),
        "compared": summary.get("compared", 0),
        "queued_count": int(summary.get("queued_count", 0)),
        "incompatible": summary.get("incompatible", 0),
        "untested": summary.get("untested", 0),
        "slow_matches": summary.get("slow_matches", 0),
        "parity_pct": summary.get("parity_pct", 0.0),
        "est_monthly_savings_usd": summary.get("est_monthly_savings_usd", 0.0),
        "savings_pct": summary.get("savings_pct", 0.0),
        "speedup_x": summary.get("speedup_x"),
        "slowdown_x": summary.get("slowdown_x"),
        "latency_summary": summary.get("latency_summary"),
        "today_spend_usd": summary.get("today_shadow_spend_usd", summary.get("today_spend_usd", 0.0)),
        "quota_saved": {
            "tokens": int(qs.get("total_tokens_saved", 0)),
            "cost_usd": round(float(qs.get("total_cost_saved_usd", 0.0)), 4),
            "loops": int(qs.get("loops_blocked", 0)),
            "cache_hits": int(qs.get("primary_cache_hits", 0)) + int(qs.get("prompt_cache_read_events", 0)),
            "prefix_bust": bool(qs.get("prefix_bust_warnings", 0)),
        },
        "failure_clusters": summary.get("failure_clusters", [])[:6],
    }
    if summary.get("needs_review", 0) > 0:
        out["needs_review"] = int(summary["needs_review"])
    sb = summary.get("self_baseline")
    if isinstance(sb, dict) and sb.get("compared", 0) > 0:
        out["self_baseline"] = {
            "parity_pct": sb["parity_pct"],
            "relative_pct": sb.get("relative_parity_pct"),
            "compared": sb["compared"],
        }
    ws = summary.get("workflow_split")
    if isinstance(ws, dict) and (ws.get("ready_count", 0) > 0 or ws.get("offloaded_count", 0) > 0):
        out["ready_workflows"] = {
            "ready": int(ws.get("ready_count", 0)),
            "offloaded": int(ws.get("offloaded_count", 0)),
            "savings_usd": float(
                ws.get("offloaded_monthly_savings_usd")
                if ws.get("offloaded_count", 0) > 0
                else ws.get("ready_monthly_savings_usd", 0.0)
            ),
            "traffic_pct": float(
                ws.get("offloaded_traffic_pct")
                if ws.get("offloaded_count", 0) > 0
                else ws.get("ready_traffic_pct", 0.0)
            ),
        }
    if summary.get("primary_pricing_unknown"):
        out["pricing_unknown"] = True
        out["pricing_note"] = summary.get("pricing_note")
    if summary.get("bridge_enabled"):
        out["bridge_enabled"] = True
    cbs = summary.get("circuit_breakers") or {}
    open_cbs = {k: v for k, v in cbs.items() if isinstance(v, dict) and v.get("state") in {"open", "half_open"}}
    if open_cbs:
        out["circuit_breakers_open"] = open_cbs
    sess = summary.get("sessions") or {}
    if int(sess.get("canary_sessions", 0)) > 0:
        out["canary_tasks"] = {
            "sessions": int(sess.get("canary_sessions", 0)),
            "passed": int(sess.get("canary_passed", 0)),
            "failed": int(sess.get("canary_failed", 0)),
            "unreviewed": int(sess.get("canary_unreviewed", 0)),
            "pass_rate_pct": sess.get("canary_pass_rate_pct"),
        }
    if summary.get("verdict") == "NO_DATA":
        if summary.get("db_path"):
            out["db_path"] = summary["db_path"]
        if "db_exists" in summary:
            out["db_exists"] = bool(summary["db_exists"])
        out["hint"] = (
            summary.get("db_hint")
            or "Pass --db <path> or --config <path> to point to another capture database."
        )
    return out


def _truncate_text(text: str, limit: int, *, full: bool = False) -> str:
    if full or len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "… (truncated; pass --full to view complete output)"


def _format_output_with_tools(content: str, tool_calls: Optional[List[Dict[str, Any]]], *, limit: int = 400, full: bool = False) -> str:
    parts: List[str] = []
    text = (content or "").strip()
    if text:
        parts.append(text)
    if tool_calls:
        parts.append(f"[tool_calls: {json.dumps(tool_calls, separators=(',', ':'))}]")
    combined = "\n".join(parts)
    return _truncate_text(combined, limit, full=full)


def format_compact_inspect(detail: Dict[str, Any], candidate_label: Optional[str] = None, *, full: bool = False) -> Dict[str, Any]:
    """Return a concise ~200-token diff for one capture so agents never drown in huge payloads."""
    cands = detail.get("candidates") or []
    chosen = next((c for c in cands if c["label"] == candidate_label), cands[0] if cands else None)
    msgs = (detail.get("request") or {}).get("messages") or []
    user_msg = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
    p_tools = detail["primary"].get("tool_calls") or []
    c_tools = (chosen.get("tool_calls") or []) if chosen else []
    diff_details_obj = (chosen.get("diff_details") or {}) if chosen else {}
    return {
        "id": detail["id"],
        "prompt": _truncate_text(str(user_msg), 300, full=full),
        "primary_model": detail["primary"]["model"],
        "primary_output": _format_output_with_tools(detail["primary"].get("content") or "", p_tools, limit=400, full=full),
        "primary_tool_calls": p_tools,
        "candidate": chosen["label"] if chosen else None,
        "candidate_output": (
            _format_output_with_tools(chosen.get("content") or "", c_tools, limit=400, full=full)
            if chosen
            else None
        ),
        "candidate_tool_calls": c_tools,
        "failure_type": chosen["failure_type"] if chosen else "pending",
        "latency_warning": bool(diff_details_obj.get("latency_warning", False)),
        "diff_details": diff_details_obj.get("details", []),
        "json_diff": diff_details_obj.get("json_diff", {}),
        "tool_diff": diff_details_obj.get("tool_diff", {}),
        "cost_delta_usd": round(
            float(detail["primary"].get("cost_usd") or 0.0) - float((chosen or {}).get("cost_usd") or 0.0), 6
        ),
        "human_verdict": chosen.get("human_verdict") if chosen else None,
    }


class QuantServeMCPServer:
    """Strict JSON-RPC 2.0 MCP handler decoupled from stdio for direct unit testing."""

    def __init__(
        self,
        config: Optional[ShadowConfig] = None,
        store: Optional[CaptureStore] = None,
        audit_stream: Optional[TextIO] = None,
        notify: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.config = config or load_shadow_config()
        self._active: Dict[Any, Optional[asyncio.Task]] = {}
        self._tool_lock = asyncio.Lock()
        self.store = store if store is not None else CaptureStore(self.config.db_path, create=False)
        self._log_level: Optional[str] = None  # Clients opt in with logging/setLevel.
        self._audit_stream = audit_stream
        self._notify = notify

    def _audit_log(self, event: Dict[str, Any]) -> None:
        stream = self._audit_stream if self._audit_stream is not None else sys.stderr
        try:
            stream.write(json.dumps(event, separators=(",", ":")) + "\n")
            stream.flush()
        except Exception:
            pass

        if self._notify is None or self._log_level is None:
            return
        if event["ok"]:
            level = "info"
        elif event.get("code") == -32602:
            level = "warning"
        else:
            level = "error"
        if MCP_LOG_LEVELS.index(level) < MCP_LOG_LEVELS.index(self._log_level):
            return

        # Only expose public tool names, outcome and timing. Never forward raw audit records.
        tool = next((t["name"] for t in MCP_TOOLS if t["name"] == event["tool"]), "unknown")
        data = {"event": "mcp_tool_call", "tool": tool, "ok": event["ok"], "ms": event["ms"]}
        with contextlib.suppress(Exception):  # A diagnostic failure must not change the tool result.
            self._notify({
                "jsonrpc": "2.0",
                "method": "notifications/message",
                "params": {"level": level, "logger": "quantserve", "data": data},
            })

    async def handle_request(self, msg: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(msg, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: JSON-RPC message must be an object"},
            }

        req_id = msg.get("id")
        has_id = "id" in msg and req_id is not None

        if "jsonrpc" in msg and msg.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": req_id if has_id else None,
                "error": {"code": -32600, "message": "Invalid Request: jsonrpc version must be '2.0'"},
            }

        method = msg.get("method")
        if not isinstance(method, str) or not method:
            return {
                "jsonrpc": "2.0",
                "id": req_id if has_id else None,
                "error": {"code": -32600, "message": "Invalid Request: method must be a non-empty string"},
            }

        # JSON-RPC 2.0 §4.1: notifications (no id / id is null) MUST NOT receive a response
        if not has_id:
            if method == "notifications/cancelled" and "id" not in msg:
                params = msg.get("params")
                if isinstance(params, dict) and isinstance(params.get("reason", ""), str):
                    target = params.get("requestId")
                    # False and 0 compare equal in Python. Only exact MCP IDs can cancel.
                    task = self._active.get(target) if type(target) in (int, str) else None
                    if task is not None:
                        self._active[target] = None  # Ignore repeats while cleanup runs.
                        task.cancel()
            return None

        raw_params = msg.get("params")
        if raw_params is None:
            params: Dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: params must be an object"},
            }

        if method != "tools/call":
            return await self._dispatch(method, req_id, params)

        if type(req_id) not in (int, str) or req_id in self._active:
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid or duplicate active tool request ID"},
            }
        self._active[req_id] = asyncio.current_task()
        try:
            # Serialize tools as before. Queued calls are cancellable too.
            async with self._tool_lock:
                response = await self._dispatch(method, req_id, params)
            return response if self._active[req_id] is not None else None
        except asyncio.CancelledError:
            if self._active[req_id] is not None:
                raise  # Preserve cancellation from the enclosing task.
            return None
        finally:
            del self._active[req_id]

    async def _dispatch(self, method: str, req_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        if method == "initialize":
            req_ver = str(params.get("protocolVersion") or "")
            proto = req_ver if req_ver in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[0]
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}, "logging": {}},
                    "serverInfo": {"name": "quantserve", "version": __version__},
                    "instructions": MCP_SERVER_INSTRUCTIONS,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "logging/setLevel":
            level = params.get("level")
            if level not in MCP_LOG_LEVELS:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: expected a standard MCP log level"},
                }
            self._log_level = level
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or not tool_name:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: tool 'name' must be a non-empty string"},
                }
            raw_args = params.get("arguments")
            if raw_args is None:
                args: Dict[str, Any] = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: 'arguments' must be an object"},
                }

            t0 = time.perf_counter()
            try:
                meta = params.get("_meta")
                token = meta.get("progressToken") if isinstance(meta, dict) else None
                payload = await self._call_tool(tool_name, args, progress_token=token)
                self._audit_log(
                    {
                        "event": "mcp_tool_call",
                        "tool": tool_name,
                        "ok": True,
                        "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                )
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, separators=(",", ":"))}],
                        "structuredContent": payload,
                        "isError": False,
                    },
                }
            except _InvalidParamsError as exc:
                self._audit_log(
                    {
                        "event": "mcp_tool_call",
                        "tool": tool_name,
                        "ok": False,
                        "code": -32602,
                        "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                )
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                }
            except Exception as exc:
                self._audit_log(
                    {
                        "event": "mcp_tool_call",
                        "tool": tool_name,
                        "ok": False,
                        "error_type": type(exc).__name__,
                        "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                )
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    async def _call_tool(
        self, name: str, args: Dict[str, Any], *, progress_token: Any = None
    ) -> Dict[str, Any]:
        if name == "quantserve_summary":
            _check_allowed_keys(args, {"candidate", "monthly_volume"}, name)
            cand_label = args.get("candidate")
            if cand_label is not None and not isinstance(cand_label, str):
                raise _InvalidParamsError("Parameter 'candidate' must be a string")
            if "monthly_volume" in args and args["monthly_volume"] is not None:
                vol = _parse_strict_int(args["monthly_volume"], "monthly_volume", minimum=100)
            else:
                vol = self.config.monthly_request_volume
            raw = self.store.get_summary(candidate_label=cand_label, monthly_volume=vol)
            wf_ov = self.store.get_workflow_breakdown(
                candidate_label=raw.get("active_candidate"),
                monthly_volume=vol,
                split_config=self.config.workflow_split,
            )
            raw["workflow_split"] = {
                "enabled": wf_ov["enabled"],
                "total_workflows": wf_ov["total_workflows"],
                "ready_count": wf_ov["ready_count"],
                "offloaded_count": wf_ov["offloaded_count"],
                "reverted_count": wf_ov["reverted_count"],
                "ready_traffic_pct": wf_ov["ready_traffic_pct"],
                "offloaded_traffic_pct": wf_ov["offloaded_traffic_pct"],
                "ready_monthly_savings_usd": wf_ov["ready_monthly_savings_usd"],
                "offloaded_monthly_savings_usd": wf_ov["offloaded_monthly_savings_usd"],
            }
            return format_compact_summary(raw)

        if name == "quantserve_inspect":
            _check_allowed_keys(args, {"capture_id", "id", "candidate"}, name)
            raw_cid = args.get("capture_id") if args.get("capture_id") is not None else args.get("id")
            if not isinstance(raw_cid, str) or not raw_cid.strip():
                raise _InvalidParamsError("capture_id (or id) must be a non-empty string")
            cid = raw_cid.strip()
            cand_label = args.get("candidate")
            if cand_label is not None and not isinstance(cand_label, str):
                raise _InvalidParamsError("Parameter 'candidate' must be a string")
            detail = self.store.get_capture_detail(cid)
            if not detail:
                if not self.store.exists:
                    raise ValueError(
                        f"Capture '{cid}' not found: database does not exist at {self.store.resolved_db_path}. "
                        "Pass --db <path> or --config <path> when starting the MCP server to point to another database."
                    )
                raise ValueError(
                    f"Capture '{cid}' not found in {self.store.resolved_db_path}. "
                    "Pass --db <path> or --config <path> to the MCP server if captures live in another database."
                )
            return format_compact_inspect(detail, candidate_label=cand_label)

        if name == "quantserve_replay":
            _check_allowed_keys(args, {"candidate_url", "candidate_model", "only_diverged", "limit"}, name)
            only_div_raw = args.get("only_diverged", True)
            if not isinstance(only_div_raw, bool):
                raise _InvalidParamsError("Parameter 'only_diverged' must be a boolean")
            only_div = only_div_raw

            if "limit" in args and args["limit"] is not None:
                limit = _parse_strict_int(args["limit"], "limit", minimum=1, maximum=200)
            else:
                limit = 20

            c_url = args.get("candidate_url")
            c_model = args.get("candidate_model")
            if (c_url is not None) != (c_model is not None):
                raise _InvalidParamsError("Pass both 'candidate_url' and 'candidate_model' together, or omit both.")
            if c_url is not None and c_model is not None:
                if not isinstance(c_url, str) or not c_url.strip():
                    raise _InvalidParamsError("Parameter 'candidate_url' must be a non-empty string")
                if not isinstance(c_model, str) or not c_model.strip():
                    raise _InvalidParamsError("Parameter 'candidate_model' must be a non-empty string")
                _validate_mcp_candidate_url(c_url, self.config)
                cand = EndpointTarget(
                    label=c_model.strip(),
                    base_url=c_url.strip(),
                    model=c_model.strip(),
                )
            elif self.config.candidates:
                cand = self.config.candidates[0]
            else:
                raise ValueError("No candidate configured. Run `quantserve init` or pass candidate_url & candidate_model.")
            # Tokens belong to one request. Zero is valid, but JSON booleans are not integers.
            notify = self._notify if type(progress_token) in (str, int) else None
            last_sent: Optional[float] = None

            def report(done: int, total: int, _capture_id: str, _outcome: Dict[str, Any]) -> None:
                nonlocal last_sent
                if notify is None:
                    return
                now = time.monotonic()
                # Send the first and final counts even for a burst of cache hits.
                if done != total and last_sent is not None and now - last_sent < 0.25:
                    return
                last_sent = now
                notify({
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {"progressToken": progress_token, "progress": done, "total": total},
                })

            try:
                res = await replay_captures(
                    store=self.store,
                    config=self.config,
                    candidate=cand,
                    only_diverged=only_div,
                    limit=limit,
                    on_progress=report if notify is not None else None,
                )
            finally:
                # Other rows in asyncio.gather can finish after a sibling fails.
                notify = None
            return {
                "replayed": res["replayed"],
                "cache_hits": res.get("cache_hits", 0),
                "summary": format_compact_summary(res["summary"]),
            }

        raise _InvalidParamsError(f"Unknown tool: {name}")


def run_stdio_mcp_server(
    config: Optional[ShadowConfig] = None,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    """Serve strict JSON-RPC 2.0 MCP messages over line-delimited stdio (stdout strictly isolated)."""
    def send(frame: Dict[str, Any]) -> None:
        stdout.write(json.dumps(frame, separators=(",", ":")) + "\n")
        stdout.flush()

    server = QuantServeMCPServer(config=config, audit_stream=stderr, notify=send)

    async def respond(msg: Any) -> None:
        resp = await server.handle_request(msg)
        if resp is not None:
            send(resp)

    async def serve() -> None:
        pending = set()
        failures = []

        def finished(task: asyncio.Task) -> None:
            pending.discard(task)
            if not task.cancelled() and task.exception() is not None:
                failures.append(task.exception())

        # Only the blocking read runs off-loop. SQLite and all writes stay on this thread.
        while line := await asyncio.to_thread(stdin.readline):
            if failures:
                raise failures[0]
            stripped = line.strip()
            if not stripped:
                continue
            try:
                msg = json.loads(stripped)
            except json.JSONDecodeError:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error: invalid JSON"},
                }
                send(err_resp)
                continue
            if isinstance(msg, dict) and msg.get("method") == "tools/call":
                task = asyncio.create_task(respond(msg))
                pending.add(task)
                task.add_done_callback(finished)
            else:
                await respond(msg)
        if pending:
            await asyncio.gather(*pending)
        if failures:
            raise failures[0]

    try:
        # stdout redirection is process-wide. Never nest it across concurrent calls.
        with contextlib.redirect_stdout(stderr):
            asyncio.run(serve())
    finally:
        server.store.close()
    return 0


def mcp_cli_main(argv: Optional[Sequence[str]] = None) -> int:
    """Standalone CLI entrypoint for `quantserve-mcp` supporting `--db` and `--config`."""
    parser = argparse.ArgumentParser(prog="quantserve-mcp", description="Run QuantServe's ultra-thin 3-tool stdio MCP server.")
    parser.add_argument("--db", type=str, default=None, help="Path to SQLite capture database")
    parser.add_argument("--config", type=str, default=None, help="Path to quantserve.yaml")
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = load_shadow_config(args.config)
    cfg.db_path = resolve_db_path(cfg, db_override=args.db, config_path=args.config)
    return run_stdio_mcp_server(config=cfg)
