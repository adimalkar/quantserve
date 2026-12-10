"""Tests for the reproducible 50-prompt JSON & tool-calling benchmark teardown kit."""
from __future__ import annotations

import json
from pathlib import Path
from aiohttp import web
import pytest

from benchmarks.run_teardown import (
    DEFAULT_PROMPTS,
    load_benchmark_prompts,
    parse_candidate_spec,
    render_markdown_report,
    run_audit,
    run_migration_teardown,
)
from quantserve.shadow.config import EndpointTarget
from quantserve.shadow.store import CaptureStore


def test_prompts_50_dataset_integrity():
    prompts = load_benchmark_prompts(DEFAULT_PROMPTS)
    assert len(prompts) == 50
    ids = [p["id"] for p in prompts]
    assert len(set(ids)) == 50
    categories = {p["category"] for p in prompts}
    assert {"json_extract", "tool_call", "schema_edge", "code_structured", "boundary_refusal"} == categories
    for p in prompts:
        assert isinstance(p["messages"], list) and len(p["messages"]) >= 2


@pytest.mark.asyncio
async def test_teardown_audit_and_migration_against_mock_servers(tmp_path: Path):
    async def handle_primary(request: web.Request) -> web.Response:
        body = await request.json()
        if body.get("tools"):
            tool_name = body["tools"][0]["function"]["name"]
            return web.json_response({
                "id": "chatcmpl-p",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": tool_name, "arguments": json.dumps({"order_id": "ORD-10394"})},
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40},
            })
        return web.json_response({
            "id": "chatcmpl-p",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps({
                        "customer": "Acme Corp",
                        "renewal_date": "2027-01-15",
                        "auto_renew": True,
                        "arr_usd": 24000,
                    }),
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 100, "completion_tokens": 35},
        })

    async def handle_degraded(request: web.Request) -> web.Response:
        body = await request.json()
        if body.get("tools"):
            return web.json_response({
                "id": "chatcmpl-c",
                "model": "cheap-4bit",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "<tool_call>lookup_order(ORD-10394)</tool_call>",
                    },
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 120, "completion_tokens": 25},
            })
        return web.json_response({
            "id": "chatcmpl-c",
            "model": "cheap-4bit",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps({
                        "customer": "Acme Corp",
                        "renewal_date": "2027-01-15",
                        "auto_renew": "true",
                    }),
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 100, "completion_tokens": 30},
        })

    app = web.Application()
    app.router.add_post("/primary/v1/chat/completions", handle_primary)
    app.router.add_post("/cand/v1/chat/completions", handle_degraded)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    store = CaptureStore(tmp_path / "bench.db")
    try:
        prompts = [load_benchmark_prompts(DEFAULT_PROMPTS)[0], load_benchmark_prompts(DEFAULT_PROMPTS)[12]]

        # 1. Single-model audit on healthy primary
        p_target = EndpointTarget(label="gpt-4o", base_url=f"http://127.0.0.1:{port}/primary/v1", model="gpt-4o")
        audit = await run_audit(p_target, prompts, store, concurrency=2)
        assert audit["passed"] == 2
        assert audit["pass_rate_pct"] == 100.0
        assert "100.0%" in render_markdown_report(audit)

        # 2. Migration teardown catches degraded candidate's missing JSON key + tool_markup_leak
        c_target = parse_candidate_spec(f"http://127.0.0.1:{port}/cand/v1::cheap-4bit::")
        teardown = await run_migration_teardown(p_target, [c_target], prompts, store, concurrency=2)
        assert teardown["candidates"][0]["parity_pct"] == 0.0
        fb = teardown["candidates"][0]["failure_breakdown"]
        assert "missing_json_key" in fb
        assert "tool_markup_leak" in fb
        md = render_markdown_report(teardown)
        assert "QuantServe LLM Migration Teardown" in md
        assert "tool_markup_leak" in md
    finally:
        store.close()
        await runner.cleanup()
