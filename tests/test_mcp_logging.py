"""MCP logging negotiation, filtering and JSON-RPC framing with no live models."""
from __future__ import annotations

import io
import json
import unittest

from quantserve.agent.mcp_server import run_stdio_mcp_server
from quantserve.shadow.config import ShadowConfig


def exchange(*calls):
    requests = [
        {"jsonrpc": "2.0", "id": i, "method": method, "params": params}
        for i, (method, params) in enumerate(calls)
    ]
    src = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
    out, err = io.StringIO(), io.StringIO()
    run_stdio_mcp_server(ShadowConfig(db_path=":memory:"), src, out, err)
    frames = [json.loads(line) for line in out.getvalue().splitlines()]
    return frames, err.getvalue()


SUMMARY = ("tools/call", {"name": "quantserve_summary"})
INVALID = ("tools/call", {"name": "private-tool"})
MISSING = ("tools/call", {"name": "quantserve_inspect", "arguments": {"capture_id": "private-id"}})


class LoggingTest(unittest.TestCase):
    def test_capability_and_all_standard_levels(self):
        levels = ("debug", "info", "notice", "warning", "error", "critical", "alert", "emergency")
        frames, _ = exchange(("initialize", {}), *(("logging/setLevel", {"level": s}) for s in levels))
        self.assertEqual(frames[0]["result"]["capabilities"]["logging"], {})
        self.assertEqual(frames[1:], [
            {"jsonrpc": "2.0", "id": i, "result": {}} for i in range(1, 9)
        ])

    def test_invalid_levels_leave_previous_threshold_in_place(self):
        bad = [{}, {"level": "INFO"}, {"level": "warn"}, {"level": []}, {"level": 1}, {"level": None}]
        frames, _ = exchange(
            ("logging/setLevel", {"level": "error"}),
            *(("logging/setLevel", params) for params in bad),
            SUMMARY, MISSING,
        )
        self.assertEqual([f["error"]["code"] for f in frames[1:1 + len(bad)]], [-32602] * len(bad))
        self.assertEqual([f["params"]["level"] for f in frames if "method" in f], ["error"])

    def test_thresholds_filter_only_client_logs_and_exclude_private_details(self):
        frames, audit = exchange(
            ("logging/setLevel", {"level": "info"}), SUMMARY,
            ("logging/setLevel", {"level": "warning"}), SUMMARY, INVALID, MISSING,
            ("logging/setLevel", {"level": "critical"}), MISSING,
        )
        self.assertEqual([f["id"] for f in frames if "id" in f], list(range(8)))
        logs = [f for f in frames if "method" in f]
        self.assertEqual([f["params"]["level"] for f in logs], ["info", "warning", "error"])
        self.assertNotIn("private", json.dumps(logs))
        for log in logs:
            self.assertEqual(log["method"], "notifications/message")
            self.assertNotIn("id", log)
            self.assertEqual(log["params"]["logger"], "quantserve")
            self.assertEqual(set(log["params"]["data"]), {"event", "tool", "ok", "ms"})
        self.assertEqual(audit.count("mcp_tool_call"), 5)

    def test_logging_is_opt_in_per_session(self):
        exchange(("logging/setLevel", {"level": "debug"}), SUMMARY)
        frames, audit = exchange(SUMMARY, MISSING)
        self.assertEqual([f["id"] for f in frames], [0, 1])
        self.assertEqual(audit.count("mcp_tool_call"), 2)
