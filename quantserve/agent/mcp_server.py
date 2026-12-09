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

# Intentionally tiny tool schema (<350 tokens total) to avoid MCP context bloat!
MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "quantserve_summary",
        "description": "Return compact (~150-token) shadow migration summary: parity %, monthly $ savings, and failure clusters with sample IDs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "candidate": {"type": "string", "description": "Optional candidate label"},
                "monthly_volume": {"type": "integer", "description": "Monthly request volume for savings projection"},
            },
        },
    },
    {
        "name": "quantserve_inspect",
        "description": "Inspect one captured request ID (~200-token compact Primary vs Candidate diff). Use sample IDs from quantserve_summary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "capture_id": {"type": "string", "description": "Capture ID (e.g. demo_001 or req_abcd1234)"},
                "candidate": {"type": "string", "description": "Optional candidate label"},
            },
            "required": ["capture_id"],
        },
    },
    {
        "name": "quantserve_replay",
        "description": "Replay captured requests against a candidate model using $0 SQLite cache and spend limits. Returns compact delta digest.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "candidate_url": {"type": "string", "description": "Optional OpenAI-compatible base URL"},
                "candidate_model": {"type": "string", "description": "Optional candidate model ID"},
                "only_diverged": {"type": "boolean", "description": "Replay only previously diverged requests (default true)"},
                "limit": {"type": "integer", "description": "Max requests to replay (default 20)"},
            },
        },
    },
]


def format_compact_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Strip UI-only fields to produce an ultra-compact ~150-token digest for coding agents."""
    return {
        "candidate": summary.get("active_candidate"),
        "all_candidates": summary.get("candidate_labels", []),
        "verdict": summary.get("verdict"),
        "compared": summary.get("compared", 0),
        "parity_pct": summary.get("parity_pct", 0.0),
        "est_monthly_savings_usd": summary.get("est_monthly_savings_usd", 0.0),
        "savings_pct": summary.get("savings_pct", 0.0),
        "speedup_x": summary.get("speedup_x"),
        "today_spend_usd": summary.get("today_spend_usd", 0.0),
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
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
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
