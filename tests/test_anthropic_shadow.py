"""Unit and live HTTP/SSE integration tests for native Anthropic /v1/messages shadow support."""
from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, Tuple

from aiohttp.test_utils import TestClient, TestServer
import pytest

from quantserve.shadow.anthropic import (
    AnthropicStreamAccumulator,
    anthropic_messages_url,
    anthropic_request_to_openai,
    extract_anthropic_response,
    is_anthropic_endpoint,
    openai_request_to_anthropic,
)
from quantserve.shadow.config import EndpointTarget, ShadowConfig
from quantserve.shadow.proxy import STATE_KEY, create_shadow_app
from quantserve.shadow.replay import call_candidate_once
from quantserve.shadow.store import CaptureStore


def test_anthropic_protocol_translation_and_stream_accumulator():
    assert is_anthropic_endpoint("https://api.anthropic.com") is True
    assert is_anthropic_endpoint("http://127.0.0.1:8000/v1") is False
    assert is_anthropic_endpoint("http://127.0.0.1:9000", protocol="anthropic") is True
    assert anthropic_messages_url("https://api.anthropic.com") == "https://api.anthropic.com/v1/messages"
    assert anthropic_messages_url("https://api.anthropic.com/v1") == "https://api.anthropic.com/v1/messages"

    anth_req = {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 256,
        "system": [{"type": "text", "text": "Be concise."}],
        "tools": [
            {
                "name": "lookup_order",
                "description": "Find order by id",
                "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
            }
        ],
        "messages": [
            {"role": "user", "content": "Check ORD-9"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup_order", "input": {"order_id": "ORD-9"}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"status":"shipped"}'}],
            },
        ],
    }
    oai = anthropic_request_to_openai(anth_req)
    assert oai["messages"][0] == {"role": "system", "content": "Be concise."}
    assert oai["messages"][2]["tool_calls"][0]["function"]["name"] == "lookup_order"
    assert oai["messages"][3] == {"role": "tool", "tool_call_id": "toolu_1", "content": '{"status":"shipped"}'}
    assert oai["tools"][0]["function"]["name"] == "lookup_order"

    # Round-trip back to Anthropic payload
    back = openai_request_to_anthropic(oai["messages"], model="claude-3-5-haiku", tools=oai["tools"], max_tokens=128)
    assert back["system"] == "Be concise."
    assert back["tools"][0]["name"] == "lookup_order"
    assert back["messages"][1]["content"][0]["type"] == "tool_use"
    assert back["messages"][2]["content"][0]["type"] == "tool_result"

    # Stream accumulator with text + incremental tool_use input_json_delta
    acc = AnthropicStreamAccumulator()
    assert acc.feed_data_json({"type": "message_start", "message": {"usage": {"input_tokens": 42, "output_tokens": 1}}}) is False
    assert acc.feed_data_json({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}) is False
    assert acc.feed_data_json({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Checking "}}) is True
    assert acc.feed_data_json({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_2", "name": "lookup_order", "input": {}}}) is False
    assert acc.feed_data_json({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"order_id":'}}) is False
    assert acc.feed_data_json({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '"ORD-9"}'}}) is False
    assert acc.feed_data_json({"type": "message_delta", "usage": {"output_tokens": 19}}) is False

    text, tcs, in_tok, out_tok = acc.finalize()
    assert text == "Checking "
    assert in_tok == 42 and out_tok == 19
    assert len(tcs) == 1
    assert tcs[0]["function"]["name"] == "lookup_order"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"order_id": "ORD-9"}


def _start_local_anthropic_server() -> Tuple[ThreadingHTTPServer, str, Dict[str, Any]]:
    state: Dict[str, Any] = {"calls": 0, "last_headers": {}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            if self.path != "/v1/messages":
                self.send_response(404)
                self.end_headers()
                return
            state["calls"] += 1
            state["last_headers"] = {k.lower(): v for k, v in self.headers.items()}
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            is_stream = bool(body.get("stream", False))
            has_tools = bool(body.get("tools"))

            if is_stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    ("message_start", {"type": "message_start", "message": {"id": "msg_1", "usage": {"input_tokens": 80, "output_tokens": 1}}}),
                ]
                if has_tools:
                    events.extend([
                        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_9", "name": "lookup_order", "input": {}}}),
                        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"order_id":'}}),
                        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '"ORD-77"}'}}),
                        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    ])
                else:
                    events.extend([
                        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": '{"invoice_id":"INV-9","discount":5,"total":95}'}}),
                        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    ])
                events.extend([
                    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 24}}),
                    ("message_stop", {"type": "message_stop"}),
                ])
                for ev_name, payload in events:
                    self.wfile.write(f"event: {ev_name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.002)
                return

            content = (
                [{"type": "tool_use", "id": "toolu_9", "name": "lookup_order", "input": {"order_id": "ORD-77"}}]
                if has_tools
                else [{"type": "text", "text": '{"invoice_id":"INV-9","discount":5,"total":95}'}]
            )
            raw = json.dumps(
                {
                    "id": "msg_nonstream",
                    "type": "message",
                    "role": "assistant",
                    "model": body.get("model", "claude-sonnet-4"),
                    "content": content,
                    "usage": {"input_tokens": 80, "output_tokens": 24},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}", state


def _start_openai_candidate_server() -> Tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if body.get("tools"):
                # Return matching tool_call in OpenAI format
                msg: Dict[str, Any] = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id":"ORD-77"}'}}
                    ],
                }
            else:
                # Drop "discount" key to prove Anthropic Primary vs OpenAI Candidate diff works!
                msg = {"role": "assistant", "content": '{"invoice_id":"INV-9","total":95}'}
            raw = json.dumps(
                {
                    "id": "chatcmpl-1",
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 20},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}/v1"


@pytest.mark.asyncio
async def test_anthropic_v1_messages_proxy_streaming_and_non_streaming(tmp_path: Path):
    anth_srv, anth_url, anth_state = _start_local_anthropic_server()
    oai_srv, oai_url = _start_openai_candidate_server()
    store = CaptureStore(tmp_path / "anth.db")

    try:
        cfg = ShadowConfig(
            primary=EndpointTarget(
                label="Claude Sonnet 4",
                base_url=anth_url,
                model="claude-sonnet-4",
                protocol="anthropic",
                input_price_per_1m=3.0,
                output_price_per_1m=15.0,
            ),
            candidates=[
                EndpointTarget(
                    label="Local Qwen3-32B",
                    base_url=oai_url,
                    model="Qwen/Qwen3-32B",
                    protocol="openai",
                )
            ],
            db_path=str(tmp_path / "anth.db"),
        )
        app = create_shadow_app(config=cfg, store=store)

        async with TestClient(TestServer(app)) as client:
            # 1. Non-streaming Anthropic JSON extraction -> OpenAI candidate drops "discount"
            r1 = await client.post(
                "/v1/messages",
                headers={"x-api-key": "sk-ant-test-secret", "anthropic-version": "2023-06-01"},
                json={
                    "model": "claude-sonnet-4",
                    "max_tokens": 256,
                    "system": "Return raw JSON.",
                    "messages": [{"role": "user", "content": "Extract INV-9"}],
                },
            )
            assert r1.status == 200
            cid1 = r1.headers["X-QuantServe-Capture-Id"]
            assert anth_state["last_headers"]["x-api-key"] == "sk-ant-test-secret"
            body1 = await r1.json()
            assert body1["type"] == "message"

            # 2. Streaming Anthropic tool_use -> OpenAI candidate matches tool call!
            r2 = await client.post(
                "/v1/messages",
                headers={"x-api-key": "sk-ant-test-secret", "anthropic-version": "2023-06-01"},
                json={
                    "model": "claude-sonnet-4",
                    "max_tokens": 256,
                    "stream": True,
                    "tools": [{"name": "lookup_order", "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}}}}],
                    "messages": [{"role": "user", "content": "Lookup ORD-77"}],
                },
            )
            assert r2.status == 200
            sse_text = await r2.text()
            assert "event: message_stop" in sse_text
            assert "ORD-77" in sse_text

            if app[STATE_KEY].bg_tasks:
                await asyncio.gather(*list(app[STATE_KEY].bg_tasks))

            # Verify SQLite diff results & secret hygiene
            det1 = store.get_capture_detail(cid1)
            assert det1["session_tag"] == "anthropic"
            assert det1["candidates"][0]["failure_type"] == "missing_json_key"
            assert "sk-ant-test-secret" not in json.dumps(det1)

            summary = store.get_summary("Local Qwen3-32B")
            assert summary["compared"] == 2
            assert summary["matched"] == 1  # Streaming tool_use matched!
            assert summary["diverged"] == 1  # JSON dropped discount key!
            assert summary["est_monthly_savings_usd"] > 0

        # 3. Also test Anthropic as Candidate with $0 SQLite cache verification
        anth_cand = EndpointTarget(label="Claude Haiku", base_url=anth_url, model="claude-3-5-haiku", protocol="anthropic")
        calls_before = anth_state["calls"]
        res_a = await call_candidate_once(
            target=anth_cand,
            messages=[{"role": "system", "content": "JSON only"}, {"role": "user", "content": "Invoice 9"}],
            store=store,
            use_cache=True,
        )
        assert res_a["ok"] is True and res_a["from_cache"] is False
        assert "INV-9" in res_a["content"]
        assert anth_state["calls"] == calls_before + 1

        # Second identical call hits SQLite cache ($0 upstream calls)
        res_b = await call_candidate_once(
            target=anth_cand,
            messages=[{"role": "system", "content": "JSON only"}, {"role": "user", "content": "Invoice 9"}],
            store=store,
            use_cache=True,
        )
        assert res_b["ok"] is True and res_b["from_cache"] is True
        assert anth_state["calls"] == calls_before + 1
    finally:
        store.close()
        anth_srv.shutdown()
        anth_srv.server_close()
        oai_srv.shutdown()
        oai_srv.server_close()
