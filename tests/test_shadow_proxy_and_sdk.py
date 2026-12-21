"""End-to-end tests for aiohttp Shadow Proxy (streaming & non-streaming), Web UI APIs, cache, spend guard, and 1-line SDK."""
from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import csv
import io
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, Tuple

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import httpx
import pytest

from quantserve.shadow.config import EndpointTarget, ShadowConfig
from quantserve.shadow.proxy import STATE_KEY, create_shadow_app
from quantserve.shadow.replay import call_candidate_once
from quantserve.shadow.sdk import shadow
from quantserve.shadow.store import CaptureStore


def _start_upstream_llm(role: str = "primary") -> Tuple[ThreadingHTTPServer, str, Dict[str, int]]:
    """Spin up a lightweight local OpenAI-compatible server acting as Primary or Candidate."""
    counters = {"calls": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                raw = json.dumps({"object": "list", "data": [{"id": f"{role}-model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            counters["calls"] += 1
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            is_stream = bool(body.get("stream", False))

            if role == "primary":
                content = json.dumps({"invoice_id": "INV-42", "discount": 5.0, "total": 95.0})
            elif role == "candidate_good":
                content = json.dumps({"invoice_id": "INV-42", "discount": 5.0, "total": 95.0})
            else:
                # Candidate drops "discount" key!
                content = json.dumps({"invoice_id": "INV-42", "total": 95.0})

            if is_stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                half = len(content) // 2
                for part in (content[:half], content[half:]):
                    ev = {"id": "cmpl-1", "choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.005)
                usage_ev = {
                    "id": "cmpl-1",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                }
                self.wfile.write(f"data: {json.dumps(usage_ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            raw = json.dumps(
                {
                    "id": "cmpl-1",
                    "model": body.get("model", f"{role}-model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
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
async def test_shadow_proxy_streaming_and_non_streaming_and_web_api(tmp_path: Path):
    p_srv, p_url, p_cnt = _start_upstream_llm("primary")
    c_srv, c_url, c_cnt = _start_upstream_llm("candidate_diverged")
    store = CaptureStore(tmp_path / "proxy.db")

    try:
        cfg = ShadowConfig(
            primary=EndpointTarget(label="Primary", base_url=p_url, model="gpt-4o", input_price_per_1m=2.5, output_price_per_1m=10.0),
            candidates=[EndpointTarget(label="Local Q4", base_url=c_url, model="qwen-q4")],
            db_path=str(tmp_path / "proxy.db"),
            use_cache=True,
        )
        app = create_shadow_app(config=cfg, store=store, config_path=tmp_path / "quantserve.yaml")

        async with TestClient(TestServer(app)) as client:
            # 1. Verify Web UI assets serve cleanly (including Token & Quota Saver controls & harness snippets)
            r_idx = await client.get("/")
            assert r_idx.status == 200
            idx_html = await r_idx.text()
            assert "QuantServe" in idx_html
            for marker in (
                "cfg-auto-cache",
                "cfg-loop-guard",
                "cfg-primary-ttl",
                "cfg-aux-offload",
                "cfg-quota-fallback",
                'data-snip="opencode"',
                'data-snip="hermes"',
                'data-snip="cline"',
                "kpi-prefix-warn",
            ):
                assert marker in idx_html
            assert (await client.get("/static/app.js")).status == 200
            assert (await client.get("/static/styles.css")).status == 200

            # 1b. Round-trip Token & Quota Saver config via /api/config
            cfg_save = await client.post(
                "/api/config",
                json={
                    "auto_prompt_cache": False,
                    "loop_guard_max_identical": 5,
                    "primary_cache_ttl_s": 90,
                    "offload_auxiliary": True,
                    "quota_fallback_to_candidate": True,
                    "save_yaml": True,
                },
            )
            assert cfg_save.status == 200
            cfg_got = (await (await client.get("/api/config")).json())["config"]
            assert cfg_got["auto_prompt_cache"] is False
            assert cfg_got["loop_guard_max_identical"] == 5
            assert cfg_got["primary_cache_ttl_s"] == 90
            assert cfg_got["offload_auxiliary"] is True
            assert cfg_got["quota_fallback_to_candidate"] is True
            # Restore test defaults before proxy traffic tests
            await client.post(
                "/api/config",
                json={
                    "auto_prompt_cache": True,
                    "loop_guard_max_identical": 3,
                    "primary_cache_ttl_s": 0,
                    "offload_auxiliary": False,
                    "quota_fallback_to_candidate": False,
                },
            )

            # 2. Non-streaming pass-through through /v1/chat/completions
            r_non = await client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Extract invoice 42"}]},
            )
            assert r_non.status == 200
            cid_1 = r_non.headers["X-QuantServe-Capture-Id"]
            data_1 = await r_non.json()
            assert '"discount": 5.0' in data_1["choices"][0]["message"]["content"]

            # 3. Streaming SSE pass-through through /v1/chat/completions
            r_str = await client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o", "stream": True, "messages": [{"role": "user", "content": "Stream invoice 42"}]},
            )
            assert r_str.status == 200
            stream_body = await r_str.text()
            assert "data: [DONE]" in stream_body
            assert "INV-42" in stream_body

            # Wait for background mirror tasks to finish
            state = app[STATE_KEY]
            if state.bg_tasks:
                await asyncio.gather(*list(state.bg_tasks))

            assert p_cnt["calls"] == 2
            assert c_cnt["calls"] == 2

            # 4. Summary & detail APIs show the caught `missing_json_key` divergence!
            sum_resp = await (await client.get("/api/summary")).json()
            assert sum_resp["compared"] == 2
            assert sum_resp["diverged"] == 2
            assert sum_resp["failure_clusters"][0]["type"] == "missing_json_key"

            det = await (await client.get(f"/api/captures/{cid_1}")).json()
            assert det["candidates"][0]["failure_type"] == "missing_json_key"

            # 5. Full replay with cache enabled hits SQLite cache ($0 upstream calls!),
            # while only_diverged=True bypasses stale cache by default unless use_cache=True is passed.
            calls_before_replay = c_cnt["calls"]
            rep_resp = await (await client.post("/api/replay", json={"only_diverged": False})).json()
            assert rep_resp["replayed"] == 2
            assert rep_resp["cache_hits"] == 2
            assert c_cnt["calls"] == calls_before_replay

            rep_div = await (await client.post("/api/replay", json={"only_diverged": True})).json()
            assert rep_div["replayed"] == 2
            assert rep_div["cache_hits"] == 0
            assert c_cnt["calls"] == calls_before_replay + 2  # ZERO extra upstream calls!

            # 6. Playground endpoint runs live Primary + Candidate
            pg = await (await client.post("/api/playground", json={"prompt": "Test playground prompt"})).json()
            assert pg["ok"] is True and pg["capture_id"]

            # 7. Upload CSV logs & export Markdown/JSONL
            csv_text = 'prompt,response\n"Extract INV-42","{\\"invoice_id\\": \\"INV-42\\", \\"discount\\": 5.0, \\"total\\": 95.0}"\n'
            up = await (await client.post("/api/upload", json={"filename": "prod.csv", "content": csv_text, "run_replay": True})).json()
            assert up["imported"] == 1
            md_text = await (await client.get("/api/export/markdown")).text()
            assert "QuantServe Shadow Migration Report" in md_text
            jsonl_text = await (await client.get("/api/export/jsonl")).text()
            assert len(jsonl_text.strip().splitlines()) == 4
    finally:
        store.close()
        p_srv.shutdown()
        p_srv.server_close()
        c_srv.shutdown()
        c_srv.server_close()


@pytest.mark.asyncio
async def test_daily_spend_circuit_breaker_blocks_paid_calls(tmp_path: Path):
    store = CaptureStore(tmp_path / "spend.db")
    try:
        store.record_spend_usd(1.50)
        paid_target = EndpointTarget(
            label="Paid Cloud",
            base_url="https://api.openai.com/v1",
            model="gpt-4o-mini",
        )
        res = await call_candidate_once(
            target=paid_target,
            messages=[{"role": "user", "content": "hi"}],
            store=store,
            use_cache=False,
            max_daily_spend_usd=1.00,
        )
        assert res["ok"] is False
        assert res["status"] == 429
        assert "spend limit" in res["error"].lower()
    finally:
        store.close()


def test_one_line_python_sdk_shadow_wrapper(tmp_path: Path):
    c_srv, c_url, c_cnt = _start_upstream_llm("candidate_good")
    db_file = tmp_path / "sdk.db"
    try:
        class FakeCompletions:
            def create(self, **kwargs: Any) -> Dict[str, Any]:
                return {
                    "model": kwargs.get("model", "gpt-4o"),
                    "choices": [{"message": {"role": "assistant", "content": json.dumps({"invoice_id": "INV-42", "discount": 5.0, "total": 95.0})}}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 18},
                }

        class FakeOpenAI:
            base_url = "https://api.openai.com/v1"
            chat = type("Chat", (), {"completions": FakeCompletions()})()

        wrapped = shadow(FakeOpenAI(), candidate=c_url, model="qwen-fp8", label="Local FP8", db_path=str(db_file))
        out = wrapped.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "Invoice 42"}])
        assert "INV-42" in out["choices"][0]["message"]["content"]
        wrapped.wait_for_shadow(timeout=5.0)
        assert c_cnt["calls"] == 1

        store = CaptureStore(db_file)
        try:
            summary = store.get_summary("Local FP8")
            assert summary["compared"] == 1
            assert summary["matched"] == 1
            assert summary["parity_pct"] == 100.0
        finally:
            store.close()
    finally:
        c_srv.shutdown()
        c_srv.server_close()


@pytest.mark.asyncio
async def test_v1_models_fallback_exposes_primary_alias_and_candidates(tmp_path: Path):
    store = CaptureStore(tmp_path / "models.db")
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Primary", base_url="http://127.0.0.1:1/v1", model="anthropic/claude-sonnet-4"),
        candidates=[EndpointTarget(label="DeepSeek", base_url="http://127.0.0.1:1/v1", model="deepseek/deepseek-v3")],
        db_path=str(tmp_path / "models.db"),
    )
    app = create_shadow_app(config=cfg, store=store)
    try:
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/v1/models")
            assert resp.status == 200
            data = await resp.json()
            ids = [m["id"] for m in data["data"]]
            assert "anthropic/claude-sonnet-4" in ids
            assert "quantserve" in ids
            assert "deepseek/deepseek-v3" in ids
    finally:
        store.close()


@pytest.mark.asyncio
async def test_streamed_capture_survives_client_disconnect_after_done(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """Regression for #68: closing immediately after data: [DONE] must not drop captures or log tracebacks."""
    import logging
    import aiohttp

    def _start_tool_stream_primary() -> Tuple[ThreadingHTTPServer, str]:
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = json.loads(self.rfile.read(length).decode("utf-8"))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    {
                        "id": "cmpl-tool",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {"name": "terminal", "arguments": '{"cmd":"df -h"}'},
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "cmpl-tool",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                        "usage": {"prompt_tokens": 42, "completion_tokens": 12, "total_tokens": 54},
                    },
                ]
                for ev in events:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                # Small pause before closing upstream so a fast-closing client triggers write_eof on closing transport
                time.sleep(0.05)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, f"http://127.0.0.1:{port}/v1"

    p_srv, p_url = _start_tool_stream_primary()
    c_srv, c_url, c_cnt = _start_upstream_llm("candidate_good")
    store = CaptureStore(tmp_path / "disconnect.db")
    try:
        cfg = ShadowConfig(
            primary=EndpointTarget(label="Primary", base_url=p_url, model="deepseek-chat"),
            candidates=[EndpointTarget(label="Local Q4", base_url=c_url, model="qwen4-35b")],
            db_path=str(tmp_path / "disconnect.db"),
        )
        app = create_shadow_app(config=cfg, store=store)

        # 1. Deterministic test: force write_eof to raise ClientConnectionResetError (exact #68 failure mode)
        orig_write_eof = web.StreamResponse.write_eof

        async def _flaky_write_eof(self: web.StreamResponse, data: bytes = b"") -> None:
            raise aiohttp.ClientConnectionResetError("Cannot write to closing transport")

        monkeypatch.setattr(web.StreamResponse, "write_eof", _flaky_write_eof)
        caplog.set_level(logging.ERROR)

        async with TestServer(app) as server:
            # Use raw TCP socket and close right after seeing data: [DONE]
            reader, writer = await asyncio.open_connection(server.host, server.port)
            payload = json.dumps(
                {
                    "model": "quantserve",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Check disk space"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "terminal",
                                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                            },
                        }
                    ],
                }
            ).encode("utf-8")
            req_bytes = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {server.host}:{server.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("utf-8") + payload
            writer.write(req_bytes)
            await writer.drain()

            buf = b""
            while b"data: [DONE]" not in buf:
                chunk = await asyncio.wait_for(reader.read(4096), timeout=5.0)
                if not chunk:
                    break
                buf += chunk
            # Immediately hang up like Hermes does after seeing [DONE]
            writer.close()
            await writer.wait_closed()

            # Wait briefly for proxy handler & background shadow mirror to complete
            for _ in range(40):
                if store.list_captures(limit=5)["total"] >= 1 and c_cnt["calls"] >= 1:
                    break
                await asyncio.sleep(0.05)

            state = app[STATE_KEY]
            if state.bg_tasks:
                await asyncio.gather(*list(state.bg_tasks), return_exceptions=True)

        monkeypatch.setattr(web.StreamResponse, "write_eof", orig_write_eof)

        # Verify: zero ERROR logs/tracebacks, capture saved with tool call, shadow result recorded
        error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert not error_records, f"Unexpected error logs: {[r.getMessage() for r in error_records]}"
        listed = store.list_captures(limit=5)
        assert listed["total"] == 1
        cap = store.get_capture_detail(listed["items"][0]["id"])
        assert cap is not None
        assert cap["primary"]["tool_calls"]
        assert cap["primary"]["tool_calls"][0]["function"]["name"] == "terminal"
        assert c_cnt["calls"] == 1
        summary = store.get_summary("Local Q4")
        assert summary["compared"] == 1

        # 2. Also verify direct write_eof ClientConnectionResetError path (server logs no traceback and saves capture)
        monkeypatch.setattr(web.StreamResponse, "write_eof", _flaky_write_eof)
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": "quantserve", "stream": True, "messages": [{"role": "user", "content": "Check again"}]},
            )
            assert resp.status == 200
            try:
                _ = await resp.text()
            except aiohttp.ClientPayloadError:
                pass  # Expected because _flaky_write_eof intentionally omitted the final chunked EOF marker
            for _ in range(40):
                if store.list_captures(limit=5)["total"] >= 2 and c_cnt["calls"] >= 2:
                    break
                await asyncio.sleep(0.05)
            state = app[STATE_KEY]
            if state.bg_tasks:
                await asyncio.gather(*list(state.bg_tasks), return_exceptions=True)
        monkeypatch.setattr(web.StreamResponse, "write_eof", orig_write_eof)

        error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert not error_records, f"Unexpected error logs: {[r.getMessage() for r in error_records]}"
        assert store.list_captures(limit=5)["total"] == 2
        assert c_cnt["calls"] == 2
    finally:
        p_srv.shutdown()
        p_srv.server_close()
        c_srv.shutdown()
        c_srv.server_close()
        store.close()


@pytest.mark.asyncio
async def test_shadow_and_replay_forward_all_generation_params_and_cache_key(tmp_path: Path):
    """Regression for #70: response_format, stop, seed, top_p, etc. reach candidate in shadow & replay."""
    from quantserve.shadow.replay import replay_captures
    from quantserve.shadow.store import make_cache_key

    received_candidate_bodies: list[Dict[str, Any]] = []

    class CandidateHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_candidate_bodies.append(body)
            # Only return raw JSON when response_format is present (mirrors real Qwen4 behavior from #70)
            if body.get("response_format") == {"type": "json_object"}:
                content = json.dumps({"invoice_id": "INV-42", "discount": 5.0, "total": 95.0})
            else:
                content = '```json\n{"invoice_id": "INV-42", "discount": 5.0, "total": 95.0}\n```'
            raw = json.dumps(
                {
                    "id": "cmpl-c",
                    "model": body.get("model", "qwen4"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 12},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    p_srv, p_url, _ = _start_upstream_llm("primary")
    c_srv = ThreadingHTTPServer(("127.0.0.1", 0), CandidateHandler)
    c_url = f"http://127.0.0.1:{c_srv.server_address[1]}/v1"
    threading.Thread(target=c_srv.serve_forever, daemon=True).start()

    store = CaptureStore(tmp_path / "params.db")
    try:
        # 1. Verify cache key incorporates stop, seed, top_p, response_format
        msgs = [{"role": "user", "content": "Extract JSON"}]
        k1 = make_cache_key(c_url, "qwen4", msgs, extra_params={"response_format": {"type": "json_object"}, "seed": 7, "top_p": 0.9, "stop": ["END"]})
        k2 = make_cache_key(c_url, "qwen4", msgs, extra_params={"response_format": {"type": "json_object"}, "seed": 8, "top_p": 0.9, "stop": ["END"]})
        k3 = make_cache_key(c_url, "qwen4", msgs, extra_params={"response_format": {"type": "json_object"}, "seed": 7, "top_p": 0.5, "stop": ["END"]})
        k4 = make_cache_key(c_url, "qwen4", msgs, extra_params={"response_format": {"type": "json_object"}, "seed": 7, "top_p": 0.9, "stop": ["STOP"]})
        assert len({k1, k2, k3, k4}) == 4

        cfg = ShadowConfig(
            primary=EndpointTarget(label="Primary", base_url=p_url, model="deepseek-flash"),
            candidates=[EndpointTarget(label="Local Q4", base_url=c_url, model="qwen4")],
            db_path=str(tmp_path / "params.db"),
            use_cache=True,
        )
        app = create_shadow_app(config=cfg, store=store)

        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "quantserve",
                    "messages": msgs,
                    "response_format": {"type": "json_object"},
                    "stop": ["END"],
                    "seed": 42,
                    "top_p": 0.85,
                    "frequency_penalty": 0.1,
                    "presence_penalty": 0.2,
                    "parallel_tool_calls": False,
                    "reasoning_effort": "low",
                    "n": 1,
                    "user": "user-123",
                    "stream": False,
                },
            )
            assert resp.status == 200
            state = app[STATE_KEY]
            if state.bg_tasks:
                await asyncio.gather(*list(state.bg_tasks), return_exceptions=True)

        assert len(received_candidate_bodies) == 1
        sent = received_candidate_bodies[0]
        assert sent["response_format"] == {"type": "json_object"}
        assert sent["stop"] == ["END"]
        assert sent["seed"] == 42
        assert sent["top_p"] == 0.85
        assert sent["frequency_penalty"] == 0.1
        assert sent["presence_penalty"] == 0.2
        assert sent["parallel_tool_calls"] is False
        assert sent["reasoning_effort"] == "low"
        # Transport-only params must NOT be forwarded
        assert "user" not in sent
        assert "n" not in sent
        assert sent["stream"] is False

        # Candidate returned raw JSON (not fenced!) so diff must match with 0 broken_json
        summary = store.get_summary("Local Q4")
        assert summary["matched"] == 1
        assert summary["structural_issues"]["json_failures"] == 0

        # 2. Replay with --no-cache must also forward all stored extra_params from SQLite
        progress_events: list[tuple[int, int, str]] = []
        rep = await replay_captures(
            store=store,
            config=cfg,
            candidate=cfg.candidates[0],
            use_cache=False,
            on_progress=lambda done, total, cid, _out: progress_events.append((done, total, cid)),
        )
        assert rep["replayed"] == 1
        assert rep["cache_hits"] == 0
        assert len(progress_events) == 1
        assert len(received_candidate_bodies) == 2
        replayed_sent = received_candidate_bodies[1]
        assert replayed_sent["response_format"] == {"type": "json_object"}
        assert replayed_sent["stop"] == ["END"]
        assert replayed_sent["seed"] == 42
        assert replayed_sent["top_p"] == 0.85

        # 3. only_diverged=True bypasses stale cache by default
        cid = store.list_captures(limit=5)["items"][0]["id"]
        store.set_human_verdict(cid, "Local Q4", "regression")
        rep_div = await replay_captures(
            store=store,
            config=cfg,
            candidate=cfg.candidates[0],
            only_diverged=True,
        )
        assert rep_div["replayed"] == 1
        assert rep_div["cache_hits"] == 0
        assert len(received_candidate_bodies) == 3
    finally:
        p_srv.shutdown()
        p_srv.server_close()
        c_srv.shutdown()
        c_srv.server_close()
        store.close()


@pytest.mark.asyncio
async def test_shadow_concurrency_queue_retry_timeout_and_untested_exclusion(tmp_path: Path):
    """Regression for #67: 14 burst requests on 1-slot local server serialize cleanly; 429/timeouts are untested."""
    import threading as _th

    lock = _th.Lock()
    stats = {"in_flight": 0, "peak_in_flight": 0, "calls": 0, "429s": 0}

    class SingleSlotHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                stats["in_flight"] += 1
                stats["calls"] += 1
                stats["peak_in_flight"] = max(stats["peak_in_flight"], stats["in_flight"])
                overloaded = stats["in_flight"] > 1
            try:
                if overloaded:
                    with lock:
                        stats["429s"] += 1
                    raw = json.dumps({"error": {"code": "concurrency_limit"}}).encode("utf-8")
                    self.send_response(429)
                    self.send_header("Retry-After", "0.02")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                time.sleep(0.015)
                content = json.dumps({"invoice_id": "INV-42", "discount": 5.0, "total": 95.0})
                raw = json.dumps(
                    {
                        "id": "cmpl-1slot",
                        "model": body.get("model", "qwen4"),
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 12},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            finally:
                with lock:
                    stats["in_flight"] -= 1

    p_srv, p_url, _ = _start_upstream_llm("primary")
    c_srv = ThreadingHTTPServer(("127.0.0.1", 0), SingleSlotHandler)
    c_url = f"http://127.0.0.1:{c_srv.server_address[1]}/v1"
    threading.Thread(target=c_srv.serve_forever, daemon=True).start()

    store = CaptureStore(tmp_path / "conc.db")
    try:
        # 1. 14 concurrent live requests against a 1-slot local candidate (max_concurrency defaults to 1!)
        cfg = ShadowConfig(
            primary=EndpointTarget(label="Primary", base_url=p_url, model="deepseek-flash"),
            candidates=[EndpointTarget(label="Local 1-Slot", base_url=c_url, model="qwen4")],
            db_path=str(tmp_path / "conc.db"),
            use_cache=False,
        )
        assert cfg.candidates[0].resolved_max_concurrency() == 1
        app = create_shadow_app(config=cfg, store=store)

        async with TestClient(TestServer(app)) as client:
            reqs = [
                client.post(
                    "/v1/chat/completions",
                    json={"model": "quantserve", "messages": [{"role": "user", "content": f"Invoice #{i}"}]},
                )
                for i in range(14)
            ]
            resps = await asyncio.gather(*reqs)
            assert all(r.status == 200 for r in resps)
            state = app[STATE_KEY]
            if state.bg_tasks:
                await asyncio.gather(*list(state.bg_tasks), return_exceptions=True)

        assert stats["peak_in_flight"] == 1
        assert stats["429s"] == 0
        assert stats["calls"] == 14
        summary = store.get_summary("Local 1-Slot")
        assert summary["compared"] == 14
        assert summary["errors"] == 0
        assert summary["untested"] == 0

        # 2. Retry-After 429 backoff succeeds on transient 429
        retry_calls = {"n": 0}

        class Flaky429Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                retry_calls["n"] += 1
                if retry_calls["n"] == 1:
                    self.send_response(429)
                    self.send_header("Retry-After", "0.01")
                    self.end_headers()
                    self.wfile.write(b'{"error":"busy"}')
                    return
                raw = json.dumps(
                    {
                        "id": "cmpl-ok",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        f_srv = ThreadingHTTPServer(("127.0.0.1", 0), Flaky429Handler)
        f_url = f"http://127.0.0.1:{f_srv.server_address[1]}/v1"
        threading.Thread(target=f_srv.serve_forever, daemon=True).start()
        try:
            res_retry = await call_candidate_once(
                target=EndpointTarget(label="Retry", base_url=f_url, model="m"),
                messages=[{"role": "user", "content": "hello"}],
                store=store,
                use_cache=False,
                max_retries_429=2,
                retry_base_delay_s=0.01,
            )
            assert res_retry["ok"] is True
            assert retry_calls["n"] == 2
        finally:
            f_srv.shutdown()
            f_srv.server_close()

        # 3. Timeout produces clear message naming candidate_timeout_s AND counts as untested (never lowers parity!)
        class SlowHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                time.sleep(0.35)
                self.send_response(200)
                self.end_headers()

        s_srv = ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
        s_url = f"http://127.0.0.1:{s_srv.server_address[1]}/v1"
        threading.Thread(target=s_srv.serve_forever, daemon=True).start()
        try:
            from quantserve.shadow.replay import mirror_capture_to_candidates

            cid_slow = store.insert_capture(
                primary_label="Primary",
                primary_url=p_url,
                primary_model="deepseek-flash",
                messages=[{"role": "user", "content": "Parse ISO-8601 duration"}],
                primary_content="def parse(): pass",
                primary_e2e_ms=500.0,
            )
            slow_cfg = ShadowConfig(
                primary=cfg.primary,
                candidates=[EndpointTarget(label="Local 1-Slot", base_url=s_url, model="qwen4")],
                candidate_timeout_s=0.1,
                use_cache=False,
            )
            out_slow = await mirror_capture_to_candidates(
                store=store,
                config=slow_cfg,
                capture_id=cid_slow,
                messages=[{"role": "user", "content": "Parse ISO-8601 duration"}],
                primary_content="def parse(): pass",
                primary_tool_calls=[],
                primary_e2e_ms=500.0,
            )
            assert out_slow[0]["status"] == "untested"
            assert out_slow[0]["failure_type"] == "candidate_timeout"
            det = store.get_capture_detail(cid_slow)
            assert det is not None
            err_text = det["candidates"][0]["error"]
            assert "0.1s" in err_text
            assert "candidate_timeout_s" in err_text

            # Parity across the 14 compared requests must NOT be dragged down by the 1 timed-out untested row
            summary_after = store.get_summary("Local 1-Slot")
            assert summary_after["compared"] == 14
            assert summary_after["untested"] == 1
            assert summary_after["untested_reasons"].get("candidate_timeout") == 1
            assert summary_after["errors"] == 0
        finally:
            s_srv.shutdown()
            s_srv.server_close()
    finally:
        p_srv.shutdown()
        p_srv.server_close()
        c_srv.shutdown()
        c_srv.server_close()
        store.close()


@pytest.mark.asyncio
async def test_pricing_unknown_presets_test_connection_and_malformed_upload(tmp_path: Path):
    """Regression for #69, #46, #48 & finding #53: pricing unknown state, Studio presets/prices, test-connection, bad JSONL."""
    from quantserve.agent.mcp_server import format_compact_summary
    from quantserve.shadow.config import estimate_cost_usd, lookup_model_pricing

    # 1. Expanded catalog (#48): deepseek-flash, deepseek-v4-pro, gpt-5, o3, qwen3-30b
    assert estimate_cost_usd("deepseek-flash", "https://api.deepseek.com/v1", 1_000_000, 1_000_000) > 0
    assert estimate_cost_usd("deepseek-v4-pro", "https://api.deepseek.com/v1", 1_000_000, 1_000_000) > 0
    assert lookup_model_pricing("unknown-proprietary-v9", "https://api.example.com/v1") == (None, "unknown")
    assert lookup_model_pricing("qwen4-35b", "http://127.0.0.1:8081/v1") == ((0.0, 0.0), "local")

    # 2. Unknown primary pricing produces actionable pricing_unknown state (never misleading $0 savings)
    store = CaptureStore(tmp_path / "pricing.db")
    p_srv, p_url, _ = _start_upstream_llm("primary")
    try:
        cid = store.insert_capture(
            primary_label="Custom Cloud",
            primary_url="https://api.customcloud.example/v1",
            primary_model="mystery-model-x",
            messages=[{"role": "user", "content": "Hello"}],
            primary_content="Hi there",
            primary_e2e_ms=300.0,
            primary_prompt_tokens=100,
            primary_completion_tokens=50,
            primary_cost_usd=0.0,
        )
        store.upsert_shadow_result(
            capture_id=cid,
            candidate_label="Local Qwen",
            candidate_url="http://127.0.0.1:8081/v1",
            candidate_model="qwen4-35b",
            content="Hi there",
            e2e_ms=600.0,
            cost_usd=0.0,
            diff_status="match",
            failure_type="match",
            similarity_score=1.0,
            diff_details={"status": "match"},
        )
        summary = store.get_summary("Local Qwen")
        assert summary["primary_pricing_unknown"] is True
        assert "mystery-model-x" in (summary["pricing_note"] or "")
        assert summary["candidate_is_local"] is True
        compact = format_compact_summary(summary)
        assert compact["pricing_unknown"] is True
        assert "mystery-model-x" in compact["pricing_note"]

        # 3. Studio UI Configure presets, price fields, Test Connection, and malformed JSONL upload -> HTTP 400
        cfg = ShadowConfig(
            primary=EndpointTarget(label="DeepSeek", base_url=p_url, model="primary-model"),
            candidates=[EndpointTarget(label="Local Qwen", base_url=p_url, model="primary-model")],
            db_path=str(tmp_path / "pricing.db"),
        )
        app = create_shadow_app(config=cfg, store=store, config_path=tmp_path / "quantserve.yaml")
        async with TestClient(TestServer(app)) as client:
            idx = await (await client.get("/")).text()
            for marker in ("cfg-p-preset", "cfg-c-preset", "cfg-p-in-price", "cfg-c-in-price", "btn-test-primary", "btn-test-candidate"):
                assert marker in idx

            # Save custom prices via /api/config and verify round-trip
            save_r = await client.post(
                "/api/config",
                json={
                    "primary": {
                        "label": "DeepSeek",
                        "base_url": p_url,
                        "model": "mystery-model-x",
                        "api_key_env": "DEEPSEEK_API_KEY",
                        "input_price_per_1m": 0.50,
                        "output_price_per_1m": 1.50,
                    },
                    "save_yaml": True,
                },
            )
            assert save_r.status == 200
            got_cfg = (await (await client.get("/api/config")).json())
            assert got_cfg["config"]["primary"]["input_price_per_1m"] == 0.50
            assert got_cfg["config"]["primary"]["output_price_per_1m"] == 1.50
            assert "deepseek-flash" in got_cfg["pricing_catalog"]

            # Test Connection reaches live mock /v1/models and blocks non-*_API_KEY env probe
            tc_ok = await (
                await client.post("/api/test-connection", json={"base_url": p_url, "model": "primary-model", "api_key_env": ""})
            ).json()
            assert tc_ok["ok"] is True
            assert "primary-model" in tc_ok["models"]
            assert tc_ok["model_found"] is True

            tc_bad_env = await client.post("/api/test-connection", json={"base_url": p_url, "model": "m", "api_key_env": "PATH"})
            assert tc_bad_env.status == 400

            # Upload Logs: 1 valid line + 1 malformed line imports valid line and reports skipped line number (no HTTP 500!)
            mixed_jsonl = '{"prompt":"valid row","response":"ok"}\n{this is broken json\n'
            up_mix = await client.post("/api/upload", json={"filename": "mixed.jsonl", "content": mixed_jsonl, "run_replay": False})
            assert up_mix.status == 200
            up_mix_data = await up_mix.json()
            assert up_mix_data["imported"] == 1
            assert up_mix_data["skipped"] == 1
            assert any("Line 2" in w for w in up_mix_data["warnings"])

            # Upload Logs: completely malformed file returns HTTP 400 with line number (never HTTP 500!)
            up_bad = await client.post("/api/upload", json={"filename": "bad.jsonl", "content": "{broken json", "run_replay": False})
            assert up_bad.status == 400
            assert "Line 1" in (await up_bad.json())["error"]
    finally:
        p_srv.shutdown()
        p_srv.server_close()
        store.close()


@pytest.mark.asyncio
async def test_studio_live_sse_events_and_no_store_headers(tmp_path: Path):
    """Regression for QA-1: /api/events pushes live SSE updates and /api/* disables browser caching."""
    db_path = tmp_path / "live_sse.db"
    store = CaptureStore(db_path)
    cfg = ShadowConfig(db_path=str(db_path))
    app = create_shadow_app(config=cfg, store=store)

    try:
        async with TestClient(TestServer(app)) as client:
            # 1. /api/summary must send Cache-Control: no-store
            sum_r = await client.get("/api/summary")
            assert sum_r.status == 200
            assert "no-store" in sum_r.headers.get("Cache-Control", "").lower()

            # 2. app.js must subscribe to /api/events and use cache: "no-store"
            js_txt = await (await client.get("/static/app.js")).text()
            assert 'new EventSource("/api/events")' in js_txt
            assert 'cache: "no-store"' in js_txt

            # 3. /api/events receives live SSE push as soon as a capture is inserted
            async with client.get("/api/events") as ev_resp:
                assert ev_resp.status == 200
                first_line = await asyncio.wait_for(ev_resp.content.readline(), timeout=2.0)
                assert b": connected" in first_line
                # Consume blank line after SSE comment
                await asyncio.wait_for(ev_resp.content.readline(), timeout=2.0)

                # Trigger a store mutation (as happens when a proxied request completes)
                store.insert_capture(
                    primary_label="Primary",
                    primary_url="https://api.deepseek.com/v1",
                    primary_model="deepseek-flash",
                    messages=[{"role": "user", "content": "ping"}],
                    primary_content="pong",
                )

                ev_line = await asyncio.wait_for(ev_resp.content.readline(), timeout=2.0)
                data_line = await asyncio.wait_for(ev_resp.content.readline(), timeout=2.0)
                assert ev_line.strip() == b"event: update"
                assert b'"type":"capture"' in data_line
    finally:
        store.close()


@pytest.mark.asyncio
async def test_candidate_http_502_outage_is_untested_and_preserves_verdict(tmp_path: Path):
    """Regression for QA-2: candidate HTTP 502 crash marks rows untested/candidate_unavailable without flipping parity."""
    from quantserve.shadow.replay import mirror_capture_to_candidates

    c_state = {"down": False}

    class CrashableCandidateHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if c_state["down"]:
                self.send_response(502)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            raw = json.dumps({
                "id": "cmpl_ok",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    c_srv = ThreadingHTTPServer(("127.0.0.1", 0), CrashableCandidateHandler)
    threading.Thread(target=c_srv.serve_forever, daemon=True).start()
    c_url = f"http://127.0.0.1:{c_srv.server_address[1]}/v1"

    db_path = tmp_path / "qa2_outage.db"
    store = CaptureStore(db_path)
    cfg = ShadowConfig(
        primary=EndpointTarget(label="DeepSeek", base_url="https://api.deepseek.com/v1", model="deepseek-flash"),
        candidates=[EndpointTarget(label="Local Qwen4", base_url=c_url, model="qwen4-35b")],
        db_path=str(db_path),
    )

    try:
        # 5 clean matches while candidate is healthy (minimum sample size for READY_TO_SWITCH)
        for i in range(5):
            cid = store.insert_capture(
                primary_label="DeepSeek",
                primary_url="https://api.deepseek.com/v1",
                primary_model="deepseek-flash",
                messages=[{"role": "user", "content": f"ok {i}"}],
                primary_content='{"ok": true}',
                primary_e2e_ms=100.0,
            )
            await mirror_capture_to_candidates(
                store=store,
                config=cfg,
                capture_id=cid,
                messages=[{"role": "user", "content": f"ok {i}"}],
                primary_content='{"ok": true}',
                primary_tool_calls=[],
                primary_e2e_ms=100.0,
            )

        # Candidate crashes with empty HTTP 502 for the next 4 shadows
        c_state["down"] = True
        for i in range(4):
            cid = store.insert_capture(
                primary_label="DeepSeek",
                primary_url="https://api.deepseek.com/v1",
                primary_model="deepseek-flash",
                messages=[{"role": "user", "content": f"outage {i}"}],
                primary_content='{"ok": true}',
                primary_e2e_ms=100.0,
            )
            await mirror_capture_to_candidates(
                store=store,
                config=cfg,
                capture_id=cid,
                messages=[{"role": "user", "content": f"outage {i}"}],
                primary_content='{"ok": true}',
                primary_tool_calls=[],
                primary_e2e_ms=100.0,
            )

        summary = store.get_summary(candidate_label="Local Qwen4")
        assert summary["compared"] == 5
        assert summary["matched"] == 5
        assert summary["errors"] == 0
        assert summary["untested"] == 4
        assert summary["untested_reasons"].get("candidate_unavailable") == 4
        assert summary["consecutive_candidate_failures"] == 4
        assert summary["candidate_down_warning"] and "Candidate looks down" in summary["candidate_down_warning"]
        assert summary["parity_pct"] == 100.0
        assert summary["verdict"] == "READY_TO_SWITCH"
        # Verify descriptive error text on empty HTTP 502 (QA-3)
        latest_id = store.list_captures(limit=1)["items"][0]["id"]
        det = store.get_capture_detail(latest_id)
        err_msg = det["candidates"][0]["error"]
        assert "Candidate unreachable" in err_msg and "HTTP 502" in err_msg and "is the server running?" in err_msg

        # QA-21: Untested outage row MUST reject human correctness grading (store + HTTP API + defense-in-depth)
        with pytest.raises(ValueError, match="untested|incompatible|no-output"):
            store.set_human_verdict(latest_id, "Local Qwen4", "acceptable")

        app = create_shadow_app(config=cfg, store=store)
        async with TestClient(TestServer(app)) as client:
            resp_v = await client.post(
                f"/api/captures/{latest_id}/verdict",
                json={"candidate": "Local Qwen4", "verdict": "acceptable"},
            )
            assert resp_v.status == 400
            s_after = await (await client.get("/api/summary?candidate=Local+Qwen4")).json()
            assert s_after["compared"] == 5
            assert s_after["matched"] == 5
            assert s_after["untested"] == 4

        # Defense-in-depth: even if a legacy DB row has human_verdict='acceptable' on an untested row,
        # get_summary() must NOT promote it into a correctness match.
        store._conn.execute(
            "UPDATE shadow_results SET human_verdict = 'acceptable' WHERE capture_id = ?",
            (latest_id,),
        )
        store._conn.commit()
        s_legacy = store.get_summary(candidate_label="Local Qwen4")
        assert s_legacy["compared"] == 5
        assert s_legacy["matched"] == 5
        assert s_legacy["untested"] == 4
        assert store.set_human_verdict(latest_id, "Local Qwen4", None) is True
    finally:
        c_srv.shutdown()
        c_srv.server_close()
        store.close()


@pytest.mark.asyncio
async def test_http_400_request_incompatibility_separated_from_parity_but_blocks_readiness(tmp_path: Path):
    """Regression for QA-2 (reopened) + QA-21: HTTP 400 does not lower answer parity, blocks READY_TO_SWITCH, and cannot be graded."""
    from quantserve.cli import main as cli_main
    from quantserve.shadow.replay import mirror_capture_to_candidates

    c_state = {"mode": "ok"}

    class _CompatHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if c_state["mode"] == "400":
                payload = json.dumps({"error": {"message": "Unsupported option: reasoning_effort"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            payload = json.dumps(
                {
                    "id": "chatcmpl-c",
                    "object": "chat.completion",
                    "model": "qwen4-35b",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"ok": true}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    c_srv = ThreadingHTTPServer(("127.0.0.1", 0), _CompatHandler)
    threading.Thread(target=c_srv.serve_forever, daemon=True).start()
    c_url = f"http://127.0.0.1:{c_srv.server_address[1]}/v1"

    db_path = tmp_path / "compat.db"
    store = CaptureStore(db_path)
    cfg = ShadowConfig(
        db_path=str(db_path),
        use_cache=False,
        primary=EndpointTarget(label="DeepSeek", base_url="https://api.deepseek.com/v1", model="deepseek-flash"),
        candidates=[EndpointTarget(label="Local Qwen4", base_url=c_url, model="qwen4-35b")],
    )
    try:
        for i in range(5):
            cid = store.insert_capture(
                primary_label="DeepSeek",
                primary_url="https://api.deepseek.com/v1",
                primary_model="deepseek-flash",
                messages=[{"role": "user", "content": f"ok {i}"}],
                primary_content='{"ok": true}',
                primary_e2e_ms=100.0,
            )
            await mirror_capture_to_candidates(
                store=store,
                config=cfg,
                capture_id=cid,
                messages=[{"role": "user", "content": f"ok {i}"}],
                primary_content='{"ok": true}',
                primary_tool_calls=[],
                primary_e2e_ms=100.0,
            )

        c_state["mode"] = "400"
        cid_400 = store.insert_capture(
            primary_label="DeepSeek",
            primary_url="https://api.deepseek.com/v1",
            primary_model="deepseek-flash",
            messages=[{"role": "user", "content": "unsupported param request"}],
            primary_content='{"ok": true}',
            primary_e2e_ms=100.0,
        )
        await mirror_capture_to_candidates(
            store=store,
            config=cfg,
            capture_id=cid_400,
            messages=[{"role": "user", "content": "unsupported param request"}],
            primary_content='{"ok": true}',
            primary_tool_calls=[],
            primary_e2e_ms=100.0,
        )

        summary = store.get_summary(candidate_label="Local Qwen4")
        # Answer parity denominator stays 5/5 (100.0%), NOT 5/6!
        assert summary["compared"] == 5
        assert summary["matched"] == 5
        assert summary["parity_pct"] == 100.0
        assert summary["errors"] == 0
        assert summary["incompatible"] == 1
        # Readiness MUST NOT be hidden: HTTP 400 blocks READY_TO_SWITCH and appears in clusters
        assert summary["verdict"] == "REVIEW_DIVERGENCES"
        assert "1 incompatible" in summary["verdict_summary"]
        assert any(c["type"] == "request_incompatible" and c["count"] == 1 for c in summary["failure_clusters"])

        # CLI parity gate must also fail when incompatible requests exist
        assert cli_main(["status", "--db", str(db_path), "--candidate", "Local Qwen4", "--min-parity", "95", "--agent"]) == 1

        # Incompatible row cannot be marked acceptable
        with pytest.raises(ValueError, match="untested|incompatible|no-output"):
            store.set_human_verdict(cid_400, "Local Qwen4", "acceptable")
    finally:
        c_srv.shutdown()
        c_srv.server_close()
        store.close()


def test_cli_status_and_export_share_testing_queue_and_low_sample_readiness(tmp_path: Path, capsys):
    """Regression for QA-5 (reopened): CLI `quantserve status`, Markdown export, MCP, and Studio share TESTING/LOW_SAMPLE readiness."""
    from quantserve.agent.mcp_server import format_compact_summary
    from quantserve.cli import main as cli_main
    from quantserve.shadow.proxy import _render_shadow_markdown

    db_path = tmp_path / "unified_readiness.db"
    store = CaptureStore(db_path)
    try:
        # 1. With 3/3 matches (below 5-sample minimum), all surfaces report LOW_SAMPLE (not READY_TO_SWITCH)
        for i in range(3):
            cid = store.insert_capture(
                primary_label="DeepSeek",
                primary_url="https://api.deepseek.com/v1",
                primary_model="deepseek-flash",
                messages=[{"role": "user", "content": f"q {i}"}],
                primary_content='{"ok": true}',
                primary_e2e_ms=100.0,
            )
            store.upsert_shadow_result(
                capture_id=cid,
                candidate_label="Local Qwen4",
                candidate_url="http://127.0.0.1:8081/v1",
                candidate_model="qwen4-35b",
                content='{"ok": true}',
                diff_status="match",
                failure_type="match",
                similarity_score=1.0,
                diff_details={},
            )
        s3 = store.get_summary("Local Qwen4")
        assert s3["verdict"] == "LOW_SAMPLE"
        assert format_compact_summary(s3)["verdict"] == "LOW_SAMPLE"

        # 2. Add 2 more matches (5/5) + 3 queued captures -> CLI, MCP, and Markdown all report TESTING + 3 queued!
        for i in range(3, 5):
            cid = store.insert_capture(
                primary_label="DeepSeek",
                primary_url="https://api.deepseek.com/v1",
                primary_model="deepseek-flash",
                messages=[{"role": "user", "content": f"q {i}"}],
                primary_content='{"ok": true}',
                primary_e2e_ms=100.0,
            )
            store.upsert_shadow_result(
                capture_id=cid,
                candidate_label="Local Qwen4",
                candidate_url="http://127.0.0.1:8081/v1",
                candidate_model="qwen4-35b",
                content='{"ok": true}',
                diff_status="match",
                failure_type="match",
                similarity_score=1.0,
                diff_details={},
            )
        queued_cids = []
        for i in range(3):
            qcid = store.insert_capture(
                primary_label="DeepSeek",
                primary_url="https://api.deepseek.com/v1",
                primary_model="deepseek-flash",
                messages=[{"role": "user", "content": f"queued {i}"}],
                primary_content='{"ok": true}',
                primary_e2e_ms=100.0,
            )
            store.enqueue_shadow(qcid)
            queued_cids.append(qcid)

        s_queued = store.get_summary("Local Qwen4")
        assert s_queued["verdict"] == "TESTING"
        assert s_queued["queued_count"] == 3
        assert "3 queued" in s_queued["verdict_summary"]
        assert "3 queued" in _render_shadow_markdown(s_queued, "DeepSeek")
        assert format_compact_summary(s_queued)["queued_count"] == 3

        # CLI status (both --agent JSON and human table) reports TESTING + queued_count=3 and fails --min-parity
        rc = cli_main(["status", "--db", str(db_path), "--candidate", "Local Qwen4", "--min-parity", "95", "--agent"])
        assert rc == 1
        agent_out = json.loads(capsys.readouterr().out)
        assert agent_out["verdict"] == "TESTING"
        assert agent_out["queued_count"] == 3

        rc_human = cli_main(["status", "--db", str(db_path), "--candidate", "Local Qwen4"])
        assert rc_human == 0
        human_out = capsys.readouterr().out
        assert "TESTING" in human_out and "queued=3" in human_out

        # 3. Once queued shadows finish/dequeue, verdict transitions cleanly to READY_TO_SWITCH and gate passes
        for qcid in queued_cids:
            store.dequeue_shadow(qcid)
        assert store.get_summary("Local Qwen4")["verdict"] == "READY_TO_SWITCH"
        assert cli_main(["status", "--db", str(db_path), "--candidate", "Local Qwen4", "--min-parity", "95", "--agent"]) == 0
        capsys.readouterr()
    finally:
        store.close()


@pytest.mark.asyncio
async def test_successful_canary_traffic_clears_outage_warning_across_reload(tmp_path: Path):
    """Regression for QA-20: healthy HTTP 200 canary traffic clears the 'Candidate looks down' banner persistently."""
    import time as _time

    db_path = tmp_path / "canary_health.db"
    store = CaptureStore(db_path)
    try:
        # 1. Trigger 3 consecutive 502 outages -> banner appears
        for i in range(3):
            cid = store.insert_capture(
                primary_label="DeepSeek",
                primary_url="https://api.deepseek.com/v1",
                primary_model="deepseek-flash",
                messages=[{"role": "user", "content": f"down {i}"}],
                primary_content="ok",
                primary_e2e_ms=100.0,
            )
            store.upsert_shadow_result(
                capture_id=cid,
                candidate_label="Local Qwen4",
                candidate_url="http://127.0.0.1:8081/v1",
                candidate_model="qwen4-35b",
                content="",
                status=502,
                error="Candidate unreachable (HTTP 502 from proxy, 6 ms) — is the server running?",
                diff_status="untested",
                failure_type="candidate_unavailable",
                similarity_score=0.0,
                diff_details={},
            )
        s_down = store.get_summary("Local Qwen4")
        assert s_down["consecutive_candidate_failures"] == 3
        assert s_down["candidate_down_warning"] and "Candidate looks down" in s_down["candidate_down_warning"]

        # 2. Candidate recovers and serves live canary traffic (HTTP 200, 0% comparison rate -> no new shadow rows)
        _time.sleep(0.01)
        store.record_session_turn(
            session_id="sess-canary-1",
            route="canary",
            model="qwen4-35b",
            label="Local Qwen4",
            first_prompt="hello canary",
            is_error=False,
            e2e_ms=300.0,
        )
        s_recovered = store.get_summary("Local Qwen4")
        assert s_recovered["consecutive_candidate_failures"] == 0
        assert s_recovered["candidate_down_warning"] is None

        # Persists across store reopen / page reload
        store.close()
        store = CaptureStore(db_path)
        s_reloaded = store.get_summary("Local Qwen4")
        assert s_reloaded["candidate_down_warning"] is None

        # 3. If candidate crashes again later (3 new 502s after recovery), banner reappears
        _time.sleep(0.01)
        for i in range(3):
            cid = store.insert_capture(
                primary_label="DeepSeek",
                primary_url="https://api.deepseek.com/v1",
                primary_model="deepseek-flash",
                messages=[{"role": "user", "content": f"down again {i}"}],
                primary_content="ok",
                primary_e2e_ms=100.0,
            )
            store.upsert_shadow_result(
                capture_id=cid,
                candidate_label="Local Qwen4",
                candidate_url="http://127.0.0.1:8081/v1",
                candidate_model="qwen4-35b",
                content="",
                status=502,
                error="Candidate unreachable (HTTP 502)",
                diff_status="untested",
                failure_type="candidate_unavailable",
                similarity_score=0.0,
                diff_details={},
            )
        s_down_again = store.get_summary("Local Qwen4")
        assert s_down_again["candidate_down_warning"] and "Candidate looks down" in s_down_again["candidate_down_warning"]
    finally:
        store.close()


def test_upload_parser_extracts_transcript_assistant_baseline_and_rejects_empty_baseline():
    """Regression for QA-19: transcript-only JSONL uses trailing assistant turn as baseline; missing baselines are flagged."""
    from quantserve.shadow.replay import parse_uploaded_logs_with_errors

    jsonl = "\n".join(
        [
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "Name the largest planet."},
                        {"role": "assistant", "content": "Jupiter."},
                    ]
                }
            ),
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "Check weather in Tokyo."},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}}],
                        },
                    ]
                }
            ),
            json.dumps({"messages": [{"role": "user", "content": "Prompt without any baseline answer"}]}),
        ]
    )
    rows, warnings = parse_uploaded_logs_with_errors(jsonl, filename="transcripts.jsonl")
    assert len(rows) == 2
    assert rows[0]["messages"] == [{"role": "user", "content": "Name the largest planet."}]
    assert rows[0]["expected_content"] == "Jupiter."
    assert rows[1]["messages"] == [{"role": "user", "content": "Check weather in Tokyo."}]
    assert len(rows[1]["expected_tool_calls"]) == 1
    assert rows[1]["expected_tool_calls"][0]["function"]["name"] == "get_weather"
    assert len(warnings) == 1
    assert "Line 3" in warnings[0] and "missing baseline response" in warnings[0]


@pytest.mark.asyncio
async def test_studio_filtered_downloads_and_cleanup(tmp_path):
    from quantserve.shadow.demo_data import load_demo_dataset

    store = CaptureStore(tmp_path / "studio.db")
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Primary", base_url="http://127.0.0.1:1/v1", model="primary"),
        candidates=[EndpointTarget(label="Local", base_url="http://127.0.0.1:1/v1", model="local")],
        db_path=str(tmp_path / "studio.db"),
    )
    try:
        load_demo_dataset(store)
        app = create_shadow_app(config=cfg, store=store)
        async with TestClient(TestServer(app)) as client:
            params = {"candidate": "Qwen2.5-32B AWQ (4-bit)", "failure_type": "missing_json_key"}
            data = await client.get("/api/export/jsonl", params=params)
            assert json.loads(await data.text())["id"] == "demo_001"
            data = await client.get("/api/export/csv", params=params)
            assert data.content_type == "text/csv"
            assert [r["id"] for r in csv.DictReader(io.StringIO(await data.text()))] == ["demo_001"]
            for body in ([True], {"clear_cache": "false"}, {"clear_savings": 1},
                         {"session_tag": "demo", "clear_cache": True}):
                assert (await client.post("/api/clear", json=body)).status == 400
            done = asyncio.Event()
            task = app[STATE_KEY].spawn_shadow("demo_001", done.wait())
            try:
                assert (await client.delete("/api/captures/demo_001")).status == 409
            finally:
                done.set()
                await task
            assert (await client.delete("/api/captures/demo_001")).status == 200
            assert (await client.delete("/api/captures/demo_001")).status == 404
            assert (await client.get("/api/captures/demo_002")).status == 200
            store.put_cached_response("key", {"answer": 42})
            store.record_savings_event("primary_cache_hit", tokens_saved=17)
            cleared = await client.post("/api/clear", json={"clear_cache": True, "clear_savings": True})
            assert (await cleared.json())["deleted"] == 15
            assert store.get_cached_response("key") is None
            assert store.get_savings_summary()["total_tokens_saved"] == 0
    finally:
        store.close()
