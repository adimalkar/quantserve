"""Tests for Feature 1 proxy upgrades: Circuit Breaker, Anthropic count_tokens, Anthropic Canary, and Control Headers."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

from aiohttp import web
import httpx
import pytest

from quantserve.shadow.circuit_breaker import CandidateCircuitBreaker, is_outage_status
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


def test_circuit_breaker_state_transitions_and_half_open_single_probe() -> None:
    now = [100.0]
    cb = CandidateCircuitBreaker(clock=lambda: now[0])

    assert is_outage_status(None) is True
    assert is_outage_status(429) is True
    assert is_outage_status(502) is True
    assert is_outage_status(400) is False
    assert is_outage_status(401) is False
    assert is_outage_status(422) is False

    # Closed initially; takes 2 failures to trip when threshold=2
    assert cb.try_acquire("cand", failure_threshold=2, cooldown_s=30.0) == (True, "closed")
    assert cb.record_failure("cand", failure_threshold=2, cooldown_s=30.0, reason="HTTP 503") is False
    assert cb.try_acquire("cand", failure_threshold=2, cooldown_s=30.0) == (True, "closed")
    assert cb.record_failure("cand", failure_threshold=2, cooldown_s=30.0, reason="HTTP 503") is True

    # Open during cooldown
    assert cb.try_acquire("cand", failure_threshold=2, cooldown_s=30.0) == (False, "open")
    snap = cb.snapshot()["cand"]
    assert snap["state"] == "open"
    assert snap["total_trips"] == 1
    assert snap["cooldown_remaining_s"] == 30.0

    # After cooldown elapses: only 1 concurrent half-open probe allowed
    now[0] += 31.0
    assert cb.try_acquire("cand", failure_threshold=2, cooldown_s=30.0) == (True, "half_open")
    assert cb.try_acquire("cand", failure_threshold=2, cooldown_s=30.0) == (False, "open")

    # Half-open probe failure immediately re-opens
    assert cb.record_failure("cand", failure_threshold=2, cooldown_s=30.0, reason="timeout") is True
    assert cb.snapshot()["cand"]["total_trips"] == 2
    assert cb.try_acquire("cand", failure_threshold=2, cooldown_s=30.0) == (False, "open")

    # Next cooldown -> half-open probe succeeds -> closed
    now[0] += 31.0
    assert cb.try_acquire("cand", failure_threshold=2, cooldown_s=30.0) == (True, "half_open")
    cb.record_success("cand")
    assert cb.snapshot()["cand"]["state"] == "closed"
    assert cb.snapshot()["cand"]["consecutive_failures"] == 0


@pytest.mark.asyncio
async def test_openai_canary_circuit_breaker_skips_dead_candidate_and_resets_on_config_update(tmp_path: Path) -> None:
    hits = {"primary": 0, "candidate": 0}
    candidate_healthy = {"ok": False}

    async def primary_chat(_req: web.Request) -> web.Response:
        hits["primary"] += 1
        return web.json_response(
            {
                "id": "p1",
                "object": "chat.completion",
                "model": "gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "from-primary"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        )

    async def cand_chat(_req: web.Request) -> web.Response:
        hits["candidate"] += 1
        if not candidate_healthy["ok"]:
            return web.json_response({"error": {"message": "overloaded"}}, status=503)
        return web.json_response(
            {
                "id": "c1",
                "object": "chat.completion",
                "model": "qwen2.5",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "from-candidate"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        )

    p_app = web.Application()
    p_app.router.add_post("/v1/chat/completions", primary_chat)
    c_app = web.Application()
    c_app.router.add_post("/v1/chat/completions", cand_chat)

    p_runner, p_url = await _start_app(p_app)
    c_runner, c_url = await _start_app(c_app)
    store = CaptureStore(tmp_path / "cb.db")
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Primary", base_url=f"{p_url}/v1", model="gpt-4o"),
        candidates=[EndpointTarget(label="Cand", base_url=f"{c_url}/v1", model="qwen2.5")],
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
            payload = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]}
            r1 = await client.post(f"{proxy_url}/v1/chat/completions", json=payload)
            r2 = await client.post(f"{proxy_url}/v1/chat/completions", json=payload)
            assert r1.status_code == 200 and r1.headers["X-QuantServe-Route"] == "canary-fallback-primary"
            assert r2.status_code == 200 and r2.headers["X-QuantServe-Route"] == "canary-fallback-primary"
            assert hits["candidate"] == 2

            # 3rd request: circuit is open -> must skip candidate completely in 0ms!
            r3 = await client.post(f"{proxy_url}/v1/chat/completions", json=payload)
            assert r3.status_code == 200
            assert r3.headers["X-QuantServe-Route"] == "canary-circuit-open"
            assert hits["candidate"] == 2  # untouched!
            assert hits["primary"] == 3

            # Health & summary surface the open breaker
            health = (await client.get(f"{proxy_url}/api/health")).json()
            assert any(v["state"] == "open" for v in health["circuit_breakers"].values())
            summary = (await client.get(f"{proxy_url}/api/summary")).json()
            assert any(v["state"] == "open" for v in summary["circuit_breakers"].values())

            # Saving config resets the breaker immediately
            candidate_healthy["ok"] = True
            upd = await client.post(f"{proxy_url}/api/config", json={"canary_weight": 1.0})
            assert upd.status_code == 200
            r4 = await client.post(f"{proxy_url}/v1/chat/completions", json=payload)
            assert r4.status_code == 200
            assert r4.headers["X-QuantServe-Route"] == "canary"
            assert r4.json()["choices"][0]["message"]["content"] == "from-candidate"
    finally:
        await proxy_runner.cleanup()
        await p_runner.cleanup()
        await c_runner.cleanup()
        store.close()


@pytest.mark.asyncio
async def test_anthropic_count_tokens_forwards_and_falls_back_locally(tmp_path: Path) -> None:
    seen_headers: Dict[str, str] = {}
    upstream_ok = {"ok": True}

    async def mock_count_tokens(req: web.Request) -> web.Response:
        seen_headers["x-api-key"] = req.headers.get("x-api-key", "")
        seen_headers["anthropic-version"] = req.headers.get("anthropic-version", "")
        if not upstream_ok["ok"]:
            return web.json_response({"type": "error", "error": {"message": "not found"}}, status=404)
        return web.json_response({"input_tokens": 123})

    anth_app = web.Application()
    anth_app.router.add_post("/v1/messages/count_tokens", mock_count_tokens)
    anth_runner, anth_url = await _start_app(anth_app)

    store = CaptureStore(tmp_path / "ct.db")
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Claude", base_url=anth_url, model="claude-sonnet-4-5", protocol="anthropic"),
        candidates=[],
    )
    proxy_app = create_shadow_app(cfg, store)
    proxy_runner, proxy_url = await _start_app(proxy_app)

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            body = {
                "model": "claude-sonnet-4-5",
                "system": "You are a helpful coding assistant.",
                "messages": [{"role": "user", "content": "Count the tokens in this message please."}],
            }
            r_up = await client.post(
                f"{proxy_url}/v1/messages/count_tokens",
                headers={"x-api-key": "sk-ant-test", "anthropic-version": "2023-06-01"},
                json=body,
            )
            assert r_up.status_code == 200
            assert r_up.json() == {"input_tokens": 123}
            assert r_up.headers["X-QuantServe-Route"] == "primary"
            assert seen_headers["x-api-key"] == "sk-ant-test"

            # Upstream 404 -> transparent local token-estimator fallback
            upstream_ok["ok"] = False
            r_fb = await client.post(
                f"{proxy_url}/v1/messages/count_tokens",
                headers={"x-api-key": "sk-ant-test"},
                json=body,
            )
            assert r_fb.status_code == 200
            assert r_fb.headers["X-QuantServe-Route"] == "local-count-tokens"
            assert r_fb.json()["input_tokens"] > 0
            assert "X-QuantServe-Count-Note" not in r_up.headers
            assert r_fb.headers["X-QuantServe-Count-Note"] == "heuristic-estimate"

            url = f"{proxy_url}/v1/messages/count_tokens"
            for invalid in ({}, {"messages": []}, {"messages": "hello"}, {"messages": [None]}):
                response = await client.post(url, json=invalid)
                assert response.status_code == 400
                assert response.json()["error"]["type"] == "invalid_request_error"

            text = {"type": "text", "text": "Describe"}
            image = {"type": "image", "source": {"type": "url", "url": "https://example.org/a.png"}}
            counts = []
            for n in (0, 1, 4):
                payload = {"messages": [{"role": "user", "content": [text] + [image] * n}]}
                response = await client.post(url, json=payload)
                counts.append(response.json()["input_tokens"])
            assert counts[0] < counts[1] < counts[2]
            assert counts[2] - counts[0] == 4 * (counts[1] - counts[0])
    finally:
        await proxy_runner.cleanup()
        await anth_runner.cleanup()
        store.close()


@pytest.mark.asyncio
async def test_anthropic_canary_routing_streaming_and_fallback(tmp_path: Path) -> None:
    cand_fail = {"fail": False}

    async def primary_anth(_req: web.Request) -> web.Response:
        return web.json_response(
            {
                "id": "msg_p1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "claude-primary"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 4},
            }
        )

    async def cand_openai(_req: web.Request) -> web.Response:
        if cand_fail["fail"]:
            return web.json_response({"error": {"message": "down"}}, status=502)
        return web.json_response(
            {
                "id": "c_anth",
                "object": "chat.completion",
                "model": "qwen2.5:14b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "qwen-canary-reply"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 6},
            }
        )

    p_app = web.Application()
    p_app.router.add_post("/v1/messages", primary_anth)
    c_app = web.Application()
    c_app.router.add_post("/v1/chat/completions", cand_openai)

    p_runner, p_url = await _start_app(p_app)
    c_runner, c_url = await _start_app(c_app)
    store = CaptureStore(tmp_path / "anth_canary.db")
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Claude", base_url=p_url, model="claude-sonnet-4-5", protocol="anthropic"),
        candidates=[EndpointTarget(label="Local Qwen", base_url=f"{c_url}/v1", model="qwen2.5:14b")],
        canary_weight=1.0,
        canary_fallback_to_primary=True,
        sample_rate=0.0,
    )
    proxy_app = create_shadow_app(cfg, store)
    proxy_runner, proxy_url = await _start_app(proxy_app)

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            # Non-streaming Anthropic canary served via OpenAI candidate
            r_json = await client.post(
                f"{proxy_url}/v1/messages",
                json={"model": "claude-sonnet-4-5", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_json.status_code == 200
            assert r_json.headers["X-QuantServe-Route"] == "canary"
            body = r_json.json()
            assert body["type"] == "message"
            assert body["content"][0]["text"] == "qwen-canary-reply"

            # Streaming Anthropic canary
            r_sse = await client.post(
                f"{proxy_url}/v1/messages",
                json={"model": "claude-sonnet-4-5", "max_tokens": 64, "stream": True, "messages": [{"role": "user", "content": "hi stream"}]},
            )
            assert r_sse.status_code == 200
            assert r_sse.headers["X-QuantServe-Route"] == "canary"
            assert "event: message_start" in r_sse.text
            assert "qwen-canary-reply" in r_sse.text

            # Candidate outage -> transparent fallback to Anthropic Primary
            cand_fail["fail"] = True
            r_fb = await client.post(
                f"{proxy_url}/v1/messages",
                json={"model": "claude-sonnet-4-5", "max_tokens": 64, "messages": [{"role": "user", "content": "hi fallback"}]},
            )
            assert r_fb.status_code == 200
            assert r_fb.headers["X-QuantServe-Route"] == "canary-fallback-primary"
            assert r_fb.json()["content"][0]["text"] == "claude-primary"

            # Session tracking recorded canary turns
            sessions = store.list_sessions()
            assert any(s["route"] == "canary" for s in sessions)
    finally:
        await proxy_runner.cleanup()
        await p_runner.cleanup()
        await c_runner.cleanup()
        store.close()


@pytest.mark.asyncio
async def test_per_request_control_headers_tag_shadow_route_and_cache(tmp_path: Path) -> None:
    calls = {"primary": 0, "candidate": 0}

    async def primary_chat(_req: web.Request) -> web.Response:
        calls["primary"] += 1
        return web.json_response(
            {
                "id": f"p_{calls['primary']}",
                "object": "chat.completion",
                "model": "gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"primary-{calls['primary']}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        )

    async def cand_chat(_req: web.Request) -> web.Response:
        calls["candidate"] += 1
        return web.json_response(
            {
                "id": f"c_{calls['candidate']}",
                "object": "chat.completion",
                "model": "qwen2.5",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"cand-{calls['candidate']}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        )

    p_app = web.Application()
    p_app.router.add_post("/v1/chat/completions", primary_chat)
    c_app = web.Application()
    c_app.router.add_post("/v1/chat/completions", cand_chat)

    p_runner, p_url = await _start_app(p_app)
    c_runner, c_url = await _start_app(c_app)
    store = CaptureStore(tmp_path / "ctrl.db")
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Primary", base_url=f"{p_url}/v1", model="gpt-4o"),
        candidates=[EndpointTarget(label="Cand", base_url=f"{c_url}/v1", model="qwen2.5")],
        canary_weight=0.0,
        sample_rate=0.0,
        primary_cache_ttl_s=300,
    )
    proxy_app = create_shadow_app(cfg, store)
    proxy_runner, proxy_url = await _start_app(proxy_app)

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            payload = {"model": "gpt-4o", "temperature": 0.0, "messages": [{"role": "user", "content": "ping"}]}

            # 1. Force shadow mirroring even when sample_rate=0.0 + custom X-QuantServe-Tag
            r1 = await client.post(
                f"{proxy_url}/v1/chat/completions",
                headers={"X-QuantServe-Tag": "checkout-agent", "X-QuantServe-Shadow": "force"},
                json=payload,
            )
            assert r1.status_code == 200
            cid1 = r1.headers["X-QuantServe-Capture-Id"]
            await asyncio.sleep(0.25)
            detail1 = store.get_capture_detail(cid1)
            assert detail1 is not None
            assert detail1["session_tag"] == "checkout-agent"
            assert calls["candidate"] == 1

            # 2. Identical request normally hits primary TTL cache; X-QuantServe-Cache: bypass skips it
            r_hit = await client.post(f"{proxy_url}/v1/chat/completions", json=payload)
            assert r_hit.headers["X-QuantServe-Route"] == "primary-cache-hit"
            assert calls["primary"] == 1

            r_bypass = await client.post(
                f"{proxy_url}/v1/chat/completions",
                headers={"X-QuantServe-Cache": "bypass", "X-QuantServe-Shadow": "off"},
                json=payload,
            )
            assert r_bypass.headers["X-QuantServe-Route"] == "primary"
            assert calls["primary"] == 2
            await asyncio.sleep(0.15)
            assert calls["candidate"] == 1  # shadow=off kept candidate untouched

            # 3. X-QuantServe-Route-Override: canary forces candidate even when canary_weight=0.0
            r_can = await client.post(
                f"{proxy_url}/v1/chat/completions",
                headers={"X-QuantServe-Route-Override": "canary", "X-QuantServe-Cache": "bypass"},
                json=payload,
            )
            assert r_can.status_code == 200
            assert r_can.headers["X-QuantServe-Route"] == "canary"
            assert r_can.json()["choices"][0]["message"]["content"].startswith("cand-")
    finally:
        await proxy_runner.cleanup()
        await p_runner.cleanup()
        await c_runner.cleanup()
        store.close()
