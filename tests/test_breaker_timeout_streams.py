"""Tests for PR #98 QA-22, QA-25, QA-33: Anthropic timeout parity, breaker shadow gating & incomplete SSE streams."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time

from aiohttp import web
import httpx
import pytest

from quantserve.shadow.config import EndpointTarget, ShadowConfig
from quantserve.shadow.proxy import create_shadow_app
from quantserve.shadow.store import CaptureStore


async def _start_app(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}"


@pytest.mark.asyncio
async def test_anthropic_canary_respects_configured_candidate_timeout_qa22(tmp_path: Path) -> None:
    """QA-22: Anthropic canary must honor candidate_timeout_s (no hidden 120s default or retry delay)."""

    async def primary_anth(_req: web.Request) -> web.Response:
        return web.json_response(
            {
                "id": "msg_p",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "fast-primary"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 4},
            }
        )

    async def slow_cand(_req: web.Request) -> web.Response:
        await asyncio.sleep(3.0)
        return web.json_response({"error": {"message": "too slow"}}, status=503)

    p_app = web.Application()
    p_app.router.add_post("/v1/messages", primary_anth)
    c_app = web.Application()
    c_app.router.add_post("/v1/chat/completions", slow_cand)

    p_runner, p_url = await _start_app(p_app)
    c_runner, c_url = await _start_app(c_app)
    store = CaptureStore(tmp_path / "qa22.db")
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Claude", base_url=p_url, model="claude-sonnet-4-5", protocol="anthropic"),
        candidates=[EndpointTarget(label="SlowCand", base_url=f"{c_url}/v1", model="qwen4", timeout_s=0.35)],
        canary_weight=1.0,
        canary_fallback_to_primary=True,
        candidate_timeout_s=0.35,
        sample_rate=0.0,
    )
    proxy_app = create_shadow_app(cfg, store)
    proxy_runner, proxy_url = await _start_app(proxy_app)

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            t0 = time.perf_counter()
            r = await client.post(
                f"{proxy_url}/v1/messages",
                json={"model": "claude-sonnet-4-5", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]},
            )
            elapsed = time.perf_counter() - t0
            assert r.status_code == 200
            assert r.headers["X-QuantServe-Route"] == "canary-fallback-primary"
            assert r.json()["content"][0]["text"] == "fast-primary"
            # Must fall back near the 0.35s timeout (well under 1.2s, never waiting 3.0s)
            assert elapsed < 1.2
    finally:
        await proxy_runner.cleanup()
        await p_runner.cleanup()
        await c_runner.cleanup()
        store.close()


@pytest.mark.asyncio
async def test_open_circuit_breaker_gates_background_shadow_requests_qa25(tmp_path: Path) -> None:
    """QA-25: When circuit breaker is open, background shadow mirroring must skip the dead candidate."""
    cand_hits = {"count": 0}

    async def primary_chat(_req: web.Request) -> web.Response:
        return web.json_response(
            {
                "id": "p1",
                "object": "chat.completion",
                "model": "gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "primary-ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        )

    async def dead_cand(_req: web.Request) -> web.Response:
        cand_hits["count"] += 1
        return web.json_response({"error": {"message": "server down"}}, status=503)

    p_app = web.Application()
    p_app.router.add_post("/v1/chat/completions", primary_chat)
    c_app = web.Application()
    c_app.router.add_post("/v1/chat/completions", dead_cand)

    p_runner, p_url = await _start_app(p_app)
    c_runner, c_url = await _start_app(c_app)
    store = CaptureStore(tmp_path / "qa25.db")
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Primary", base_url=f"{p_url}/v1", model="gpt-4o"),
        candidates=[EndpointTarget(label="DeadCand", base_url=f"{c_url}/v1", model="qwen4")],
        canary_weight=1.0,
        canary_fallback_to_primary=True,
        circuit_breaker_failures=2,
        circuit_breaker_cooldown_s=60.0,
        sample_rate=1.0,
    )
    proxy_app = create_shadow_app(cfg, store)
    proxy_runner, proxy_url = await _start_app(proxy_app)

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            payload = {"model": "gpt-4o", "messages": [{"role": "user", "content": "test"}]}
            # Trip breaker with 2 canary failures (shadow=off during setup so count is exact)
            for _ in range(2):
                r = await client.post(
                    f"{proxy_url}/v1/chat/completions",
                    headers={"X-QuantServe-Shadow": "off"},
                    json=payload,
                )
                assert r.headers["X-QuantServe-Route"] == "canary-fallback-primary"
            assert cand_hits["count"] == 2

            # Now breaker is OPEN; send normal request (sample_rate=1.0, shadow enabled!)
            r3 = await client.post(f"{proxy_url}/v1/chat/completions", json=payload)
            assert r3.status_code == 200
            assert r3.headers["X-QuantServe-Route"] == "canary-circuit-open"
            cid3 = r3.headers["X-QuantServe-Capture-Id"]
            await asyncio.sleep(0.25)

            # Dead candidate must NOT have been hit by live OR background shadow!
            assert cand_hits["count"] == 2
            detail = store.get_capture_detail(cid3)
            assert detail is not None
            shadow_row = detail["candidates"][0]
            assert shadow_row["diff_status"] == "untested"
            assert shadow_row["failure_type"] == "candidate_cooldown"
    finally:
        await proxy_runner.cleanup()
        await p_runner.cleanup()
        await c_runner.cleanup()
        store.close()


@pytest.mark.asyncio
async def test_incomplete_openai_canary_sse_stream_falls_back_and_trips_breaker_qa33(tmp_path: Path) -> None:
    """QA-33: Broken/truncated SSE streams must trip breaker and recover/signal instead of ending cleanly."""
    mode = {"type": "whitespace_only"}
    cand_hits = {"count": 0}

    async def primary_chat(_req: web.Request) -> web.Response:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(_req)
        ev = {"id": "p_sse", "choices": [{"index": 0, "delta": {"content": "from-primary-sse"}, "finish_reason": "stop"}]}
        await resp.write(f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n".encode("utf-8"))
        await resp.write_eof()
        return resp

    async def broken_cand_sse(req: web.Request) -> web.StreamResponse:
        cand_hits["count"] += 1
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        if mode["type"] == "whitespace_only":
            # Sends only whitespace chunk, then closes WITHOUT finish_reason or [DONE]
            ev = {"id": "c_cut", "choices": [{"index": 0, "delta": {"content": "  "}, "finish_reason": None}]}
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            await resp.write_eof()
            return resp
        # Partial real output, then abruptly closes without finish_reason or [DONE]
        ev = {"id": "c_mid", "choices": [{"index": 0, "delta": {"content": "partial answer"}, "finish_reason": None}]}
        await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
        await resp.write_eof()
        return resp

    p_app = web.Application()
    p_app.router.add_post("/v1/chat/completions", primary_chat)
    c_app = web.Application()
    c_app.router.add_post("/v1/chat/completions", broken_cand_sse)

    p_runner, p_url = await _start_app(p_app)
    c_runner, c_url = await _start_app(c_app)
    store = CaptureStore(tmp_path / "qa33.db")
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Primary", base_url=f"{p_url}/v1", model="gpt-4o"),
        candidates=[EndpointTarget(label="BrokenSSE", base_url=f"{c_url}/v1", model="qwen4")],
        canary_weight=1.0,
        canary_fallback_to_primary=True,
        circuit_breaker_failures=2,
        circuit_breaker_cooldown_s=60.0,
        sample_rate=0.0,
    )
    proxy_app = create_shadow_app(cfg, store)
    proxy_runner, proxy_url = await _start_app(proxy_app)

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            payload = {"model": "gpt-4o", "stream": True, "messages": [{"role": "user", "content": "hi"}]}

            # 1. Pre-output cut (whitespace only, no [DONE]/finish_reason) -> falls back cleanly to Primary & counts failure!
            r1 = await client.post(f"{proxy_url}/v1/chat/completions", json=payload)
            assert r1.status_code == 200
            assert r1.headers["X-QuantServe-Route"] == "canary-fallback-primary"
            assert "from-primary-sse" in r1.text
            session = store.list_sessions()[0]
            assert session["turns"] == 1 and session["fallback_count"] == 1

            # 2. Mid-stream cut after real content -> signals explicit SSE error event & trips breaker (2nd failure)!
            mode["type"] = "partial_cut"
            r2 = await client.post(f"{proxy_url}/v1/chat/completions", json=payload)
            assert r2.status_code == 200
            assert r2.headers["X-QuantServe-Route"] == "canary"
            assert "partial answer" in r2.text
            assert "event: error" in r2.text
            assert "stream_interrupted" in r2.text

            # 3. Breaker is now OPEN after the 2 broken streams -> skips candidate in 0ms!
            assert cand_hits["count"] == 2
            r3 = await client.post(f"{proxy_url}/v1/chat/completions", json=payload)
            assert r3.status_code == 200
            assert r3.headers["X-QuantServe-Route"] == "canary-circuit-open"
            assert cand_hits["count"] == 2
            health = (await client.get(f"{proxy_url}/api/health")).json()
            assert any(v["state"] == "open" for v in health["circuit_breakers"].values())
    finally:
        await proxy_runner.cleanup()
        await p_runner.cleanup()
        await c_runner.cleanup()
        store.close()
