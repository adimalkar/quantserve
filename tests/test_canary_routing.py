"""Live HTTP/SSE tests for gradual Canary traffic split and automatic fallback to Primary."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Dict, Tuple

from aiohttp.test_utils import TestClient, TestServer
import pytest

from quantserve.shadow.config import EndpointTarget, ShadowConfig
from quantserve.shadow.proxy import create_shadow_app
from quantserve.shadow.store import CaptureStore


def _start_server(tag: str, fail: bool = False) -> Tuple[ThreadingHTTPServer, str, Dict[str, int]]:
    counters = {"calls": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            counters["calls"] += 1
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if fail:
                raw = json.dumps({"error": {"message": f"{tag} overloaded"}}).encode("utf-8")
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                ev = {"id": f"cmpl-{tag}", "choices": [{"index": 0, "delta": {"content": f"hello-from-{tag}"}, "finish_reason": "stop"}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
                return

            raw = json.dumps(
                {
                    "id": f"cmpl-{tag}",
                    "model": body.get("model", tag),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": f"hello-from-{tag}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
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
    return srv, f"http://127.0.0.1:{port}/v1", counters


@pytest.mark.asyncio
async def test_canary_live_split_and_auto_fallback(tmp_path: Path):
    p_srv, p_url, p_cnt = _start_server("primary", fail=False)
    c_srv, c_url, c_cnt = _start_server("canary", fail=False)
    bad_srv, bad_url, bad_cnt = _start_server("broken_canary", fail=True)
    store = CaptureStore(tmp_path / "canary.db")

    try:
        cfg = ShadowConfig(
            primary=EndpointTarget(label="Primary", base_url=p_url, model="gpt-4o"),
            candidates=[EndpointTarget(label="Canary", base_url=c_url, model="qwen-fp8")],
            canary_weight=1.0,
            canary_fallback_to_primary=True,
            db_path=str(tmp_path / "canary.db"),
        )
        app = create_shadow_app(config=cfg, store=store)

        async with TestClient(TestServer(app)) as client:
            # 1. canary_weight=1.0 routes live non-streaming & streaming directly to Candidate
            r1 = await client.post("/v1/chat/completions", json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
            assert r1.status == 200
            assert r1.headers["X-QuantServe-Route"] == "canary"
            assert (await r1.json())["choices"][0]["message"]["content"] == "hello-from-canary"

            r2 = await client.post("/v1/chat/completions", json={"model": "gpt-4o", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
            assert r2.status == 200
            assert r2.headers["X-QuantServe-Route"] == "canary"
            assert "hello-from-canary" in await r2.text()
            assert c_cnt["calls"] == 2
            assert p_cnt["calls"] == 0

            # 2. Switch candidate to failing server via /api/config -> auto-fallback to Primary keeps 200 OK!
            await client.post(
                "/api/config",
                json={
                    "candidates": [{"label": "Broken Canary", "base_url": bad_url, "model": "bad"}],
                    "canary_weight": 1.0,
                    "canary_fallback_to_primary": True,
                },
            )
            r3 = await client.post("/v1/chat/completions", json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
            assert r3.status == 200
            assert r3.headers["X-QuantServe-Route"] == "canary-fallback-primary"
            assert (await r3.json())["choices"][0]["message"]["content"] == "hello-from-primary"
            assert bad_cnt["calls"] == 1
            assert p_cnt["calls"] == 1

            # 3. Streaming fallback also works seamlessly
            r4 = await client.post("/v1/chat/completions", json={"model": "gpt-4o", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
            assert r4.status == 200
            assert r4.headers["X-QuantServe-Route"] == "canary-fallback-primary"
            assert "hello-from-primary" in await r4.text()

            # 4. Summary reports active canary_weight
            summary = await (await client.get("/api/summary")).json()
            assert summary["canary_weight"] == 1.0
    finally:
        store.close()
        p_srv.shutdown(); p_srv.server_close()
        c_srv.shutdown(); c_srv.server_close()
        bad_srv.shutdown(); bad_srv.server_close()
