"""End-to-end live proxy tests for Loop Guard, Primary TTL Cache, Aux Offload, Prompt Caching & 429 Failover."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from quantserve.shadow.config import EndpointTarget, ShadowConfig
from quantserve.shadow.proxy import create_shadow_app
from quantserve.shadow.store import CaptureStore


async def _start_mock_upstreams() -> tuple[web.AppRunner, int, Dict[str, Any]]:
    state: Dict[str, Any] = {
        "primary_calls": 0,
        "primary_status": 200,
        "primary_last_body": None,
        "anthropic_calls": 0,
        "anthropic_status": 200,
        "anthropic_last_body": None,
        "candidate_calls": 0,
    }

    async def primary_openai(request: web.Request) -> web.Response:
        state["primary_calls"] += 1
        body = await request.json()
        state["primary_last_body"] = body
        if state["primary_status"] != 200:
            return web.json_response({"error": {"message": "rate limited"}}, status=state["primary_status"])
        return web.json_response({
            "id": "cmpl-primary",
            "model": body.get("model", "gpt-4o"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "primary-answer"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 300}},
        })

    async def primary_anthropic(request: web.Request) -> web.Response:
        state["anthropic_calls"] += 1
        body = await request.json()
        state["anthropic_last_body"] = body
        if state["anthropic_status"] != 200:
            return web.json_response({"type": "error", "error": {"type": "rate_limit_error", "message": "429"}}, status=state["anthropic_status"])
        return web.json_response({
            "id": "msg_p",
            "type": "message",
            "role": "assistant",
            "model": body.get("model", "claude-sonnet-4"),
            "content": [{"type": "text", "text": "anthropic-primary-ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 400, "output_tokens": 40, "cache_read_input_tokens": 250},
        })

    async def candidate_openai(request: web.Request) -> web.Response:
        state["candidate_calls"] += 1
        body = await request.json()
        return web.json_response({
            "id": "cmpl-cand",
            "model": body.get("model", "qwen-local"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "candidate-saved-the-day"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 20},
        })

    app = web.Application()
    app.router.add_post("/primary/v1/chat/completions", primary_openai)
    app.router.add_post("/anthropic/v1/messages", primary_anthropic)
    app.router.add_post("/cand/v1/chat/completions", candidate_openai)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, port, state


@pytest.mark.asyncio
async def test_openai_proxy_loop_guard_primary_cache_aux_offload_and_429_failover(tmp_path: Path):
    runner, port, mock = await _start_mock_upstreams()
    store = CaptureStore(tmp_path / "quota_oa.db")
    try:
        cfg = ShadowConfig(
            primary=EndpointTarget(label="GPT-4o", base_url=f"http://127.0.0.1:{port}/primary/v1", model="gpt-4o"),
            candidates=[EndpointTarget(label="Local Qwen", base_url=f"http://127.0.0.1:{port}/cand/v1", model="qwen-local")],
            sample_rate=0.0,  # isolate quota-saver calls from shadow mirroring
            loop_guard_max_identical=3,
            primary_cache_ttl_s=300,
            offload_auxiliary=True,
            quota_fallback_to_candidate=True,
            db_path=str(tmp_path / "quota_oa.db"),
        )
        app = create_shadow_app(config=cfg, store=store)

        async with TestClient(TestServer(app)) as client:
            # 1. Auxiliary title generation offloads to local candidate (0 primary calls!)
            aux_r = await client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Generate a concise 3-5 word title for this conversation: fix proxy."}]},
            )
            assert aux_r.status == 200
            assert aux_r.headers["X-QuantServe-Route"] == "auxiliary-offload"
            assert (await aux_r.json())["choices"][0]["message"]["content"] == "candidate-saved-the-day"
            assert mock["primary_calls"] == 0
            assert mock["candidate_calls"] == 1

            # 2. Primary TTL cache serves identical deterministic retry at 0 upstream tokens (JSON & SSE)
            det_req = {"model": "gpt-4o", "temperature": 0.0, "messages": [{"role": "user", "content": "Explain WAL mode in SQLite."}]}
            r1 = await client.post("/v1/chat/completions", json=det_req)
            assert r1.status == 200 and r1.headers["X-QuantServe-Route"] == "primary"
            assert mock["primary_calls"] == 1

            r2 = await client.post("/v1/chat/completions", json={**det_req, "stream": True})
            assert r2.status == 200 and r2.headers["X-QuantServe-Route"] == "primary-cache-hit"
            assert "primary-answer" in await r2.text()
            assert mock["primary_calls"] == 1  # Primary was NOT called a second time!

            # 3. Runaway Loop Guard returns HTTP 429 error on 3rd identical stuck multi-turn loop
            # AND never counts failed HTTP 400 upstream responses toward the streak (#55).
            stuck_payload = {
                "model": "gpt-4o",
                "temperature": 0.7,  # bypass primary cache to exercise loop guard
                "messages": [
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "function": {"name": "edit", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "t1", "content": "SyntaxError line 42"},
                ],
            }
            mock["primary_status"] = 400
            for _ in range(3):
                err_r = await client.post("/v1/chat/completions", json=stuck_payload)
                assert err_r.status == 400  # failed retries must NEVER trip Loop Guard!
            mock["primary_status"] = 200

            for _ in range(2):
                ok_r = await client.post("/v1/chat/completions", json=stuck_payload)
                assert ok_r.status == 200 and ok_r.headers["X-QuantServe-Route"] == "primary"
            calls_before_block = mock["primary_calls"]
            blocked_r = await client.post("/v1/chat/completions", json=stuck_payload)
            assert blocked_r.status == 429
            assert blocked_r.headers["X-QuantServe-Route"] == "loop-guard-blocked"
            assert blocked_r.headers["X-QuantServe-Loop-Guard"] == "blocked"
            blocked_body = await blocked_r.json()
            assert blocked_body["error"]["type"] == "loop_guard_blocked"
            assert "Loop Guard" in blocked_body["error"]["message"]
            assert mock["primary_calls"] == calls_before_block  # 0 upstream tokens burned!

            # 4. Primary HTTP 429 quota hit seamlessly fails over to candidate (both JSON & streaming)
            mock["primary_status"] = 429
            fb_r = await client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o", "temperature": 0.7, "messages": [{"role": "user", "content": "Refactor auth module"}]},
            )
            assert fb_r.status == 200
            assert fb_r.headers["X-QuantServe-Route"] == "quota-fallback"
            assert (await fb_r.json())["choices"][0]["message"]["content"] == "candidate-saved-the-day"

            fb_sse = await client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o", "stream": True, "temperature": 0.7, "messages": [{"role": "user", "content": "Refactor billing module"}]},
            )
            assert fb_sse.status == 200
            assert fb_sse.headers["X-QuantServe-Route"] == "quota-fallback"
            assert "candidate-saved-the-day" in await fb_sse.text()

            # 5. Savings ledger recorded QuantServe-caused events accurately without inflating
            # provider-native automatic cache reads into QuantServe savings (#69)
            sav = store.get_savings_summary()
            assert sav["auxiliary_offloads"] == 1
            assert sav["primary_cache_hits"] == 1
            assert sav["loops_blocked"] == 1
            assert sav["quota_fallbacks"] == 2
            assert sav["provider_cached_tokens"] >= 120
            assert sav["prompt_cache_read_events"] == 0
            assert sav["total_tokens_saved"] > 0
    finally:
        store.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_anthropic_proxy_auto_prompt_cache_injection_and_429_failover(tmp_path: Path):
    runner, port, mock = await _start_mock_upstreams()
    store = CaptureStore(tmp_path / "quota_anth.db")
    try:
        cfg = ShadowConfig(
            primary=EndpointTarget(
                label="Claude Sonnet",
                base_url=f"http://127.0.0.1:{port}/anthropic",
                model="claude-sonnet-4",
                protocol="anthropic",
            ),
            candidates=[EndpointTarget(label="Local Qwen", base_url=f"http://127.0.0.1:{port}/cand/v1", model="qwen-local")],
            sample_rate=0.0,
            auto_prompt_cache=True,
            quota_fallback_to_candidate=True,
            db_path=str(tmp_path / "quota_anth.db"),
        )
        app = create_shadow_app(config=cfg, store=store)

        async with TestClient(TestServer(app)) as client:
            long_sys = "You are Claude Code editing a Python repository with strict type safety. " * 6
            r1 = await client.post(
                "/v1/messages",
                json={
                    "model": "claude-sonnet-4",
                    "max_tokens": 256,
                    "system": long_sys,
                    "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
                    "messages": [{"role": "user", "content": "Check tests."}],
                },
            )
            assert r1.status == 200
            # Verify cache_control breakpoints arrived at upstream Anthropic server!
            sent = mock["anthropic_last_body"]
            assert sent["tools"][-1]["cache_control"] == {"type": "ephemeral"}
            assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}

            # Verify HTTP 429 on Anthropic /v1/messages seamlessly translates candidate reply back to Anthropic format!
            mock["anthropic_status"] = 429
            r2 = await client.post(
                "/v1/messages",
                json={"model": "claude-sonnet-4", "max_tokens": 256, "messages": [{"role": "user", "content": "Fix bug"}]},
            )
            assert r2.status == 200
            assert r2.headers["X-QuantServe-Route"] == "quota-fallback"
            data = await r2.json()
            assert data["type"] == "message"
            assert data["content"][0]["text"] == "candidate-saved-the-day"

            sav = store.get_savings_summary()
            assert sav["prompt_cache_injections"] == 1
            assert sav["prompt_cache_read_events"] == 1
            assert sav["quota_fallbacks"] == 1
    finally:
        store.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_anthropic_system_prompt_is_not_double_counted_for_aux_offload_or_tokens(tmp_path: Path):
    runner, port, mock = await _start_mock_upstreams()
    store = CaptureStore(tmp_path / "quota_anth_sys.db")
    try:
        cfg = ShadowConfig(
            primary=EndpointTarget(
                label="Claude Sonnet",
                base_url=f"http://127.0.0.1:{port}/anthropic",
                model="claude-sonnet-4",
                protocol="anthropic",
            ),
            candidates=[EndpointTarget(label="Local Qwen", base_url=f"http://127.0.0.1:{port}/cand/v1", model="qwen-local")],
            sample_rate=0.0,
            offload_auxiliary=True,
            loop_guard_max_identical=2,
            db_path=str(tmp_path / "quota_anth_sys.db"),
        )
        app = create_shadow_app(config=cfg, store=store)

        async with TestClient(TestServer(app)) as client:
            # 2500-char system prompt: <4000 chars total, >4000 chars if double-counted!
            sys_2500 = "Project rules: " + ("x" * 2485)
            aux_r = await client.post(
                "/v1/messages",
                json={
                    "model": "claude-sonnet-4",
                    "max_tokens": 64,
                    "system": sys_2500,
                    "messages": [{"role": "user", "content": "Generate a concise 3-5 word title for this chat."}],
                },
            )
            assert aux_r.status == 200
            assert aux_r.headers["X-QuantServe-Route"] == "auxiliary-offload"
            assert mock["anthropic_calls"] == 0
            assert mock["candidate_calls"] == 1

            # Loop guard saved tokens on Anthropic path should count system once (~2500 chars -> ~640 tokens, not ~1280)
            loop_body = {
                "model": "claude-sonnet-4",
                "max_tokens": 256,
                "system": sys_2500,
                "messages": [
                    {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"cmd": "ls"}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "err"}]},
                ],
            }
            r1 = await client.post("/v1/messages", json=loop_body)
            assert r1.status == 200 and r1.headers["X-QuantServe-Route"] == "primary"
            loop_body_2 = {
                **loop_body,
                "messages": [
                    {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_2", "name": "bash", "input": {"cmd": "ls"}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_2", "content": "err"}]},
                ],
            }
            r2 = await client.post("/v1/messages", json=loop_body_2)
            assert r2.status == 429 and r2.headers["X-QuantServe-Route"] == "loop-guard-blocked"
            assert (await r2.json())["error"]["type"] == "loop_guard_blocked"
            loop_rows = store._conn.execute(
                "SELECT tokens_saved FROM savings_ledger WHERE event_type = 'loop_blocked'"
            ).fetchall()
            assert len(loop_rows) == 1
            assert loop_rows[0][0] < 800
    finally:
        store.close()
        await runner.cleanup()

