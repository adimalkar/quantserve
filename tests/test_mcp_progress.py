"""Exercise the real replay loop and stdio framing without contacting a model."""
from __future__ import annotations

import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from quantserve.agent.mcp_server import QuantServeMCPServer, run_stdio_mcp_server
from quantserve.shadow.config import ShadowConfig
from quantserve.shadow.demo_data import load_demo_dataset
from quantserve.shadow.store import CaptureStore


def replay(request_id, meta=None, limit=2):
    params = {"name": "quantserve_replay", "arguments": {"only_diverged": False, "limit": limit}}
    if meta is not None:
        params["_meta"] = meta
    return {"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": params}


def progress(token, done, total):
    return {
        "jsonrpc": "2.0",
        "method": "notifications/progress",
        "params": {"progressToken": token, "progress": done, "total": total},
    }


class ReplayProgressTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = ShadowConfig(db_path=str(Path(tmp.name) / "test.db"))
        store = CaptureStore(self.cfg.db_path)
        try:
            load_demo_dataset(store)
        finally:
            store.close()

    def exchange(self, *requests):
        src = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
        out, err = io.StringIO(), io.StringIO()

        async def mirror(**kwargs):
            await asyncio.sleep(0)
            print("diagnostic only")
            return [{"from_cache": False, "content": "private output"}]

        with patch("quantserve.shadow.replay.mirror_capture_to_candidates", mirror):
            self.assertEqual(run_stdio_mcp_server(self.cfg, src, out, err), 0)
        self.assertIn("mcp_tool_call", err.getvalue())
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_numeric_zero_token_and_one_final_response(self):
        frames = self.exchange(replay(9, {"progressToken": 0}))
        self.assertEqual(frames[:-1], [progress(0, 1, 2), progress(0, 2, 2)])
        self.assertEqual(frames[-1]["id"], 9)
        self.assertEqual(frames[-1]["result"]["structuredContent"]["replayed"], 2)

    def test_token_is_scoped_to_one_call(self):
        frames = self.exchange(replay(1, {"progressToken": "first"}, limit=1), replay(2))
        self.assertEqual(frames[0], progress("first", 1, 1))
        self.assertEqual([frame["id"] for frame in frames[1:]], [1, 2])

    def test_no_notifications_for_missing_or_invalid_tokens(self):
        meta = [None, {}, [], {"progressToken": False}, {"progressToken": {}}, {"progressToken": 2.5}]
        frames = self.exchange(*(replay(i, m) for i, m in enumerate(meta)))
        self.assertEqual([f["id"] for f in frames], list(range(len(meta))))
        self.assertTrue(all(f["result"]["isError"] is False for f in frames))

    def test_invalid_arguments_do_not_emit_progress(self):
        frames = self.exchange(replay(1, {"progressToken": "t"}, limit=201))
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["error"]["code"], -32602)


class ProgressLifetimeTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.frames = []
        store = CaptureStore(":memory:")
        self.addCleanup(store.close)
        self.server = QuantServeMCPServer(
            config=ShadowConfig(), store=store, audit_stream=io.StringIO(), notify=self.frames.append,
        )

    async def test_burst_is_throttled_but_final_count_is_sent(self):
        async def burst(*, on_progress, **kwargs):
            for i in range(1, 5):
                on_progress(i, 4, "private capture", {})
            return {"replayed": 4, "summary": {}}

        with patch("quantserve.agent.mcp_server.replay_captures", burst), patch(
            "quantserve.agent.mcp_server.time"
        ) as clock:
            clock.monotonic.side_effect = [0.0, 0.01, 0.5, 0.51]
            clock.perf_counter.return_value = 0.0
            reply = await self.server.handle_request(replay(9, {"progressToken": "a"}, limit=4))
        self.assertFalse(reply["result"]["isError"])
        self.assertEqual(self.frames, [progress("a", n, 4) for n in (1, 3, 4)])

    async def test_progress_stops_when_a_sibling_row_fails(self):
        callbacks = []

        async def failed(*, on_progress, **kwargs):
            callbacks.append(on_progress)
            on_progress(1, 2, "private capture", {})
            raise RuntimeError("simulated failure")

        with patch("quantserve.agent.mcp_server.replay_captures", failed):
            reply = await self.server.handle_request(replay(8, {"progressToken": "b"}))
        self.assertTrue(reply["result"]["isError"])
        callbacks[0](2, 2, "late capture", {})
        self.assertEqual(self.frames, [progress("b", 1, 2)])
