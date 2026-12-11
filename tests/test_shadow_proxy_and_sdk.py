"""End-to-end tests for aiohttp Shadow Proxy (streaming & non-streaming), Web UI APIs, cache, spend guard, and 1-line SDK."""
from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

            # 5. Replay with cache enabled hits SQLite cache ($0 upstream calls!)
            calls_before_replay = c_cnt["calls"]
            rep_resp = await (await client.post("/api/replay", json={"only_diverged": True})).json()
            assert rep_resp["replayed"] == 2
            assert rep_resp["cache_hits"] == 2
            assert c_cnt["calls"] == calls_before_replay  # ZERO extra upstream calls!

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
