"""Ultra-thin, zero-bloat stdio MCP server (JSON-RPC 2.0) exposing only 3 compact tools."""
from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, Dict, List, Optional, TextIO

from quantserve import __version__
from quantserve.shadow.config import EndpointTarget, ShadowConfig, load_shadow_config
from quantserve.shadow.replay import replay_captures
from quantserve.shadow.store import CaptureStore

_SUMMARY_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "candidate": {"type": ["string", "null"]},
        "all_candidates": {"type": "array", "items": {"type": "string"}},
        "verdict": {"type": "string"},
        "compared": {"type": "integer"},
        "parity_pct": {"type": "number"},
        "est_monthly_savings_usd": {"type": "number"},
        "savings_pct": {"type": "number"},
        "speedup_x": {"type": ["number", "null"]},
        "today_spend_usd": {"type": "number"},
        "quota_saved": {"type": "object"},
        "failure_clusters": {"type": "array", "items": {"type": "object"}},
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
                    "description": "Capture ID to inspect (from quantserve_summary failure_clusters[].sample_ids, e.g. 'demo_001' or 'req_abcd1234').",
                },
                "candidate": {
                    "type": "string",
                    "description": "Optional candidate label from quantserve_summary.all_candidates (defaults to the first candidate stored for this capture).",
                },
            },
            "required": ["capture_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "prompt": {"type": "string"},
                "primary_model": {"type": "string"},
                "primary_output": {"type": "string"},
                "candidate": {"type": ["string", "null"]},
                "candidate_output": {"type": ["string", "null"]},
                "failure_type": {"type": "string"},
                "diff_details": {"type": "array", "items": {"type": "string"}},
                "json_diff": {"type": "object"},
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
    return {
        "candidate": summary.get("active_candidate"),
        "all_candidates": summary.get("candidate_labels", []),
        "verdict": summary.get("verdict"),
        "compared": summary.get("compared", 0),
        "parity_pct": summary.get("parity_pct", 0.0),
        "est_monthly_savings_usd": summary.get("est_monthly_savings_usd", 0.0),
        "savings_pct": summary.get("savings_pct", 0.0),
        "speedup_x": summary.get("speedup_x"),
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


def format_compact_inspect(detail: Dict[str, Any], candidate_label: Optional[str] = None) -> Dict[str, Any]:
    """Return a concise ~200-token diff for one capture so agents never drown in huge payloads."""
    cands = detail.get("candidates") or []
    chosen = next((c for c in cands if c["label"] == candidate_label), cands[0] if cands else None)
    msgs = (detail.get("request") or {}).get("messages") or []
    user_msg = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
    return {
        "id": detail["id"],
        "prompt": str(user_msg)[:300],
        "primary_model": detail["primary"]["model"],
        "primary_output": (detail["primary"]["content"] or json.dumps(detail["primary"]["tool_calls"]))[:400],
        "candidate": chosen["label"] if chosen else None,
        "candidate_output": ((chosen["content"] or json.dumps(chosen["tool_calls"]))[:400] if chosen else None),
        "failure_type": chosen["failure_type"] if chosen else "pending",
        "diff_details": (chosen.get("diff_details") or {}).get("details", []) if chosen else [],
        "json_diff": (chosen.get("diff_details") or {}).get("json_diff", {}) if chosen else {},
        "cost_delta_usd": round(
            float(detail["primary"].get("cost_usd") or 0.0) - float((chosen or {}).get("cost_usd") or 0.0), 6
        ),
        "human_verdict": chosen.get("human_verdict") if chosen else None,
    }


class QuantServeMCPServer:
    """Minimal JSON-RPC 2.0 MCP handler decoupled from stdio for direct unit testing."""

    def __init__(self, config: Optional[ShadowConfig] = None, store: Optional[CaptureStore] = None):
        self.config = config or load_shadow_config()
        self.store = store or CaptureStore(self.config.db_path)

    async def handle_request(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications have no id and expect no response
        if req_id is None and method and method.startswith("notifications/"):
            return None

        if method == "initialize":
            req_ver = str(params.get("protocolVersion") or "")
            supported = ("2025-06-18", "2025-03-26", "2024-11-05")
            proto = req_ver if req_ver in supported else "2025-06-18"
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "quantserve", "version": __version__},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            tool_name = params.get("name")
            args = params.get("arguments") or {}
            try:
                payload = await self._call_tool(str(tool_name), args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, separators=(",", ":"))}],
                        "structuredContent": payload,
                        "isError": False,
                    },
                }
            except Exception as exc:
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

    async def _call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "quantserve_summary":
            vol = int(args.get("monthly_volume") or self.config.monthly_request_volume)
            raw = self.store.get_summary(candidate_label=args.get("candidate"), monthly_volume=vol)
            return format_compact_summary(raw)

        if name == "quantserve_inspect":
            cid = str(args.get("capture_id") or "").strip()
            if not cid:
                raise ValueError("capture_id is required")
            detail = self.store.get_capture_detail(cid)
            if not detail:
                raise ValueError(f"Capture '{cid}' not found")
            return format_compact_inspect(detail, candidate_label=args.get("candidate"))

        if name == "quantserve_replay":
            only_div = bool(args.get("only_diverged", True))
            limit = int(args.get("limit") or 20)
            if args.get("candidate_url") and args.get("candidate_model"):
                cand = EndpointTarget(
                    label=str(args["candidate_model"]),
                    base_url=str(args["candidate_url"]),
                    model=str(args["candidate_model"]),
                )
            elif self.config.candidates:
                cand = self.config.candidates[0]
            else:
                raise ValueError("No candidate configured. Run `quantserve init` or pass candidate_url & candidate_model.")
            res = await replay_captures(
                store=self.store,
                config=self.config,
                candidate=cand,
                only_diverged=only_div,
                limit=limit,
            )
            return {
                "replayed": res["replayed"],
                "cache_hits": res.get("cache_hits", 0),
                "summary": format_compact_summary(res["summary"]),
            }

        raise ValueError(f"Unknown tool: {name}")


def run_stdio_mcp_server(
    config: Optional[ShadowConfig] = None,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
) -> int:
    """Serve JSON-RPC 2.0 MCP messages over line-delimited stdio."""
    server = QuantServeMCPServer(config=config)
    loop = asyncio.new_event_loop()
    try:
        for line in stdin:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                msg = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            resp = loop.run_until_complete(server.handle_request(msg))
            if resp is not None:
                stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
                stdout.flush()
    finally:
        loop.close()
        server.store.close()
    return 0
