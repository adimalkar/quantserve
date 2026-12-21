"""Tests for PR #98 QA-23, QA-31, QA-32: Anthropic tool_choice, image blocks & output_config schema translation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from aiohttp import web
import httpx
import pytest

from quantserve.shadow.anthropic import (
    anthropic_request_to_openai,
    openai_request_to_anthropic,
    translate_anthropic_output_config,
    translate_anthropic_tool_choice,
)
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


def test_translate_anthropic_tool_choice_and_output_config_unit() -> None:
    assert translate_anthropic_tool_choice({"type": "auto"}) == ("auto", None)
    assert translate_anthropic_tool_choice({"type": "any"}) == ("required", None)
    assert translate_anthropic_tool_choice({"type": "none"}) == ("none", None)
    assert translate_anthropic_tool_choice({"type": "tool", "name": "lookup_order"}) == (
        {"type": "function", "function": {"name": "lookup_order"}},
        None,
    )
    assert translate_anthropic_tool_choice(
        {"type": "tool", "name": "lookup_order", "disable_parallel_tool_use": True}
    ) == ({"type": "function", "function": {"name": "lookup_order"}}, False)

    schema = {"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"]}
    rf = translate_anthropic_output_config({"format": {"type": "json_schema", "schema": schema}})
    assert rf == {"type": "json_schema", "json_schema": {"name": "response", "schema": schema, "strict": True}}


def test_anthropic_image_blocks_roundtrip_base64_and_url() -> None:
    anth_body = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 64,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What color is this?"},
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
                ],
            },
        ],
    }
    oai = anthropic_request_to_openai(anth_body)
    m0 = oai["messages"][0]["content"]
    assert isinstance(m0, list)
    assert m0[0] == {"type": "text", "text": "What color is this?"}
    assert m0[1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    # Image-only turn also preserved
    m1 = oai["messages"][1]["content"]
    assert m1 == [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]

    # Reverse translation OpenAI -> Anthropic keeps both images
    back = openai_request_to_anthropic(oai["messages"], model="claude-sonnet-4-5")
    assert back["messages"][0]["content"][1]["source"] == {
        "type": "base64",
        "media_type": "image/png",
        "data": "iVBORw0KGgo=",
    }
    assert back["messages"][1]["content"][0]["source"] == {"type": "url", "url": "https://example.com/a.png"}


@pytest.mark.asyncio
async def test_anthropic_canary_forwards_named_tool_choice_images_and_json_schema_to_openai(tmp_path: Path) -> None:
    received: List[Dict[str, Any]] = []

    async def cand_openai(req: web.Request) -> web.Response:
        body = await req.json()
        received.append(body)
        # Strict OpenAI candidate: reject untranslated Anthropic tool_choice dict!
        tc = body.get("tool_choice")
        if isinstance(tc, dict) and tc.get("type") == "tool":
            return web.json_response({"error": {"message": "Invalid tool_choice"}}, status=400)
        if tc == {"type": "function", "function": {"name": "lookup_order"}}:
            return web.json_response(
                {
                    "id": "c_tc",
                    "object": "chat.completion",
                    "model": "qwen4",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "lookup_order", "arguments": '{"id":"A-17"}'},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                }
            )
        return web.json_response(
            {
                "id": "c_ok",
                "object": "chat.completion",
                "model": "qwen4",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"color":"Red"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 6},
            }
        )

    c_app = web.Application()
    c_app.router.add_post("/v1/chat/completions", cand_openai)
    c_runner, c_url = await _start_app(c_app)

    store = CaptureStore(tmp_path / "fidelity.db")
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Claude", base_url="http://127.0.0.1:9", model="claude-sonnet-4-5", protocol="anthropic"),
        candidates=[EndpointTarget(label="Qwen4", base_url=f"{c_url}/v1", model="qwen4")],
        canary_weight=1.0,
        canary_fallback_to_primary=False,
        sample_rate=0.0,
    )
    proxy_app = create_shadow_app(cfg, store)
    proxy_runner, proxy_url = await _start_app(proxy_app)

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            # 1. QA-23: Named tool_choice + disable_parallel_tool_use
            r1 = await client.post(
                f"{proxy_url}/v1/messages",
                json={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 128,
                    "tools": [
                        {
                            "name": "lookup_order",
                            "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
                        }
                    ],
                    "tool_choice": {"type": "tool", "name": "lookup_order", "disable_parallel_tool_use": True},
                    "messages": [{"role": "user", "content": "Look up order A-17"}],
                },
            )
            assert r1.status_code == 200
            assert r1.headers["X-QuantServe-Route"] == "canary"
            assert received[-1]["tool_choice"] == {"type": "function", "function": {"name": "lookup_order"}}
            assert received[-1]["parallel_tool_calls"] is False
            assert any(b.get("type") == "tool_use" and b.get("name") == "lookup_order" for b in r1.json()["content"])

            # 2. QA-31 + QA-32: Image attachment + output_config.format json_schema (both JSON and SSE)
            schema = {"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"]}
            for stream_flag in (False, True):
                r2 = await client.post(
                    f"{proxy_url}/v1/messages",
                    json={
                        "model": "claude-sonnet-4-5",
                        "max_tokens": 128,
                        "stream": stream_flag,
                        "output_config": {"format": {"type": "json_schema", "schema": schema}},
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "Name the dominant color"},
                                    {
                                        "type": "image",
                                        "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
                                    },
                                ],
                            }
                        ],
                    },
                )
                assert r2.status_code == 200
                assert r2.headers["X-QuantServe-Route"] == "canary"
                sent = received[-1]
                assert sent["response_format"] == {
                    "type": "json_schema",
                    "json_schema": {"name": "response", "schema": schema, "strict": True},
                }
                user_parts = sent["messages"][-1]["content"]
                assert isinstance(user_parts, list)
                assert any(
                    p.get("type") == "image_url" and p["image_url"]["url"].startswith("data:image/png;base64,")
                    for p in user_parts
                )
    finally:
        await proxy_runner.cleanup()
        await c_runner.cleanup()
        store.close()
