"""Exercise cancellation against an in-flight replay without calling a model."""
from __future__ import annotations

import asyncio
import io
import json
import threading
import unittest
from unittest.mock import patch

from quantserve.agent.mcp_server import QuantServeMCPServer, run_stdio_mcp_server
from quantserve.shadow.config import ShadowConfig


def replay(request_id):
    return {"jsonrpc": "2.0", "method": "tools/call", "id": request_id,
            "params": {"name": "quantserve_replay"}}


def cancel(request_id):
    return {"jsonrpc": "2.0", "method": "notifications/cancelled",
            "params": {"requestId": request_id}}


class CancellationTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = QuantServeMCPServer(config=ShadowConfig(db_path=":memory:"), audit_stream=io.StringIO())
        self.addCleanup(self.server.store.close)
        self.started = asyncio.Event()
        self.stopped = asyncio.Event()
        self.finish = asyncio.Event()

        async def block(**kwargs):
            self.started.set()
            try:
                await asyncio.wait_for(self.finish.wait(), 3)
            finally:
                self.stopped.set()
            return {"replayed": 1, "summary": {}}

        mock = patch("quantserve.agent.mcp_server.replay_captures", block)
        mock.start()
        self.addCleanup(mock.stop)
        self.handle = self.server.handle_request
        self.call = asyncio.create_task(self.handle(replay(0)))
        await asyncio.wait_for(self.started.wait(), 2)

    async def test_cancel_matching_request_only_and_release_id(self):
        for target in (None, "0", False, 0.0, [], {}, "other"):
            self.assertIsNone(await self.handle(cancel(target)))
        self.assertIsNone(await self.handle({**cancel(0), "params": {"requestId": 0, "reason": 42}}))
        self.assertIsNone(await self.handle({**cancel(0), "id": None}))
        duplicate = await self.handle(replay(0))
        self.assertEqual(duplicate["error"]["code"], -32600)
        await asyncio.sleep(0)
        self.assertFalse(self.stopped.is_set())
        self.assertIsNone(await self.handle(cancel(0)))
        self.assertIsNone(await asyncio.wait_for(self.call, 1))
        self.assertTrue(self.stopped.is_set())
        self.assertIsNone(await self.handle(cancel(0)))
        self.finish.set()
        self.assertFalse((await self.handle(replay(0)))["result"]["isError"])

    async def test_cancel_queued_call_without_interrupting_current_call(self):
        queued = asyncio.create_task(self.handle(replay("second")))
        await asyncio.sleep(0)
        await self.handle(cancel("second"))
        self.assertIsNone(await asyncio.wait_for(queued, 1))
        self.assertFalse(self.stopped.is_set())
        self.finish.set()
        self.assertFalse((await self.call)["result"]["isError"])

    async def test_external_task_cancellation_propagates(self):
        self.call.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await self.call
        self.assertTrue(self.stopped.is_set())


class StdioCancellationTest(unittest.TestCase):
    def test_stdio_reads_cancel_while_replay_is_blocked_and_drains_on_eof(self):
        started, stopped = threading.Event(), threading.Event()

        async def block(**kwargs):
            started.set()
            try:
                await asyncio.wait_for(asyncio.Event().wait(), 3)
            finally:
                stopped.set()

        class Input(io.StringIO):
            def readline(self, *args):
                if self.tell() and not started.wait(2):
                    raise AssertionError("replay never started")
                return super().readline(*args)

        summary = {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "quantserve_summary"}}
        messages = [replay("first"), {"jsonrpc": "2.0", "id": 2, "method": "ping"}, cancel("first"), summary]
        src = Input("".join(json.dumps(msg) + "\n" for msg in messages))
        out = io.StringIO()
        with patch("quantserve.agent.mcp_server.replay_captures", block):
            run_stdio_mcp_server(ShadowConfig(db_path=":memory:"), src, out, io.StringIO())
        self.assertTrue(stopped.is_set())
        frames = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([frame["id"] for frame in frames], [2, 3])
        self.assertFalse(frames[1]["result"]["isError"])

    def test_input_failure_cleans_up_in_flight_replay(self):
        started, stopped = threading.Event(), threading.Event()

        async def block(**kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        class BrokenInput(io.StringIO):
            def readline(self, *args):
                if not self.tell():
                    return super().readline(*args)
                if not started.wait(2):
                    raise AssertionError("replay never started")
                raise OSError("input disconnected")

        src = BrokenInput(json.dumps(replay(7)) + "\n")
        with patch("quantserve.agent.mcp_server.replay_captures", block):
            with self.assertRaisesRegex(OSError, "input disconnected"):
                run_stdio_mcp_server(ShadowConfig(db_path=":memory:"), src, io.StringIO(), io.StringIO())
        self.assertTrue(stopped.is_set())
