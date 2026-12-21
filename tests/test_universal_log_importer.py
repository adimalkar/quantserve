"""Tests for universal real-world log importer, real upload metrics, extra_params forwarding, live replay progress & breaker gating."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

from aiohttp import web
import httpx
import pytest

from quantserve.shadow.config import EndpointTarget, ShadowConfig
from quantserve.shadow.proxy import create_shadow_app
from quantserve.shadow.replay import parse_uploaded_logs_with_errors
from quantserve.shadow.store import CaptureStore


async def _start_app(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}"


def test_parse_openai_chat_completion_and_request_response_and_anthropic_logs() -> None:
    # 1. OpenAI chat.completion object inside "response" (with tool_calls + real usage + model)
    oai_row = {
        "id": "oai-1",
        "messages": [{"role": "user", "content": "Check order A-17"}],
        "tools": [
            {
                "type": "function",
                "function": {"name": "lookup_order", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}},
            }
        ],
        "max_tokens": 400,
        "response": {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "model": "gpt-4o",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"id":"A-17"}'}}
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30},
        },
    }
    rows, warns = parse_uploaded_logs_with_errors(json.dumps(oai_row), "oai.jsonl")
    assert len(rows) == 1 and not warns
    r = rows[0]
    assert r["expected_content"] == ""  # NOT a stringified Python dict!
    assert len(r["expected_tool_calls"]) == 1
    assert r["expected_tool_calls"][0]["function"]["name"] == "lookup_order"
    assert r["primary_model"] == "gpt-4o"
    assert r["primary_prompt_tokens"] == 120 and r["primary_completion_tokens"] == 30
    assert r["extra_params"] == {"max_tokens": 400}

    # 2. {"request": ..., "response": ..., "latency_ms": ...} pair
    rr_row = {
        "id": "rr-1",
        "latency_ms": 6801,
        "request": {
            "model": "deepseek-flash",
            "max_tokens": 350,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "Triage this log"}],
        },
        "response": {
            "id": "resp-1",
            "model": "deepseek-flash",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"severity":"warning"}'}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 80},
        },
    }
    rows_rr, warns_rr = parse_uploaded_logs_with_errors(json.dumps(rr_row), "rr.jsonl")
    assert len(rows_rr) == 1 and not warns_rr
    assert rows_rr[0]["expected_content"] == '{"severity":"warning"}'
    assert rows_rr[0]["primary_model"] == "deepseek-flash"
    assert rows_rr[0]["primary_e2e_ms"] == 6801.0
    assert rows_rr[0]["primary_prompt_tokens"] == 500 and rows_rr[0]["primary_completion_tokens"] == 80
    assert rows_rr[0]["extra_params"]["max_tokens"] == 350
    assert rows_rr[0]["extra_params"]["response_format"] == {"type": "json_object"}

    # 3. Anthropic-format row with system, input_schema tools, and message response with tool_use
    anth_row = {
        "id": "anth-1",
        "model": "claude-sonnet-4-5",
        "system": "You are a CLI coding agent.",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Run tests"}]}],
        "tools": [{"name": "Bash", "description": "Run shell", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}],
        "response": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [
                {"type": "text", "text": "Running pytest now."},
                {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "pytest"}},
            ],
            "usage": {"input_tokens": 210, "output_tokens": 45},
        },
    }
    rows_a, warns_a = parse_uploaded_logs_with_errors(json.dumps(anth_row), "anth.jsonl")
    assert len(rows_a) == 1 and not warns_a
    assert rows_a[0]["messages"][0] == {"role": "system", "content": "You are a CLI coding agent."}
    assert rows_a[0]["tools"][0]["type"] == "function"
    assert rows_a[0]["expected_content"] == "Running pytest now."
    assert len(rows_a[0]["expected_tool_calls"]) == 1
    assert rows_a[0]["expected_tool_calls"][0]["function"]["name"] == "Bash"
    assert rows_a[0]["primary_prompt_tokens"] == 210 and rows_a[0]["primary_completion_tokens"] == 45


def test_parse_pretty_json_hermes_batch_claude_code_and_codex_logs() -> None:
    # 1. Pretty-printed single JSON object (.json) — Hermes request dump with trailing assistant turn
    hermes_pretty = json.dumps(
        {
            "timestamp": "2026-12-20T00:00:00Z",
            "session_id": "s1",
            "request": {
                "method": "POST",
                "url": "https://api.anthropic.com/v1/messages",
                "headers": {},
                "body": {
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 400,
                    "system": "Be concise.",
                    "messages": [
                        {"role": "user", "content": "Summarize"},
                        {"role": "assistant", "content": "Done."},
                    ],
                },
            },
        },
        indent=2,
    )
    h_rows, h_warns = parse_uploaded_logs_with_errors(hermes_pretty, "hermes.json")
    assert len(h_rows) == 1 and not h_warns
    assert h_rows[0]["expected_content"] == "Done."
    assert h_rows[0]["extra_params"]["max_tokens"] == 400

    # Pretty-printed Hermes error dump (no baseline) gives clear actionable reason, NOT "invalid JSON"
    hermes_err = json.dumps(
        {
            "reason": "non_retryable_client_error",
            "error": {"status": 400},
            "request": {"body": {"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "Hi"}]}},
        },
        indent=2,
    )
    he_rows, he_warns = parse_uploaded_logs_with_errors(hermes_err, "hermes-err.json")
    assert len(he_rows) == 0
    assert any("Hermes error request dump" in w for w in he_warns)

    # 2. OpenAI Batch JSONL: auto-joins matching custom_id input + output, warns clearly on output-only
    batch_joined = "\n".join(
        [
            json.dumps({"custom_id": "req-1", "method": "POST", "url": "/v1/chat/completions", "body": {"model": "gpt-4o", "max_tokens": 200, "messages": [{"role": "user", "content": "Hi"}]}}),
            json.dumps({"id": "batch_1", "custom_id": "req-1", "response": {"status_code": 200, "body": {"model": "gpt-4o", "choices": [{"message": {"content": "Hello!"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 4}}}}),
            json.dumps({"id": "batch_2", "custom_id": "orphan-2", "response": {"status_code": 200, "body": {"model": "gpt-4o", "choices": [{"message": {"content": "No prompt"}}]}}}),
        ]
    )
    b_rows, b_warns = parse_uploaded_logs_with_errors(batch_joined, "batch.jsonl")
    assert len(b_rows) == 1
    assert b_rows[0]["id"] == "req-1" and b_rows[0]["expected_content"] == "Hello!"
    assert b_rows[0]["extra_params"]["max_tokens"] == 200
    assert any("OpenAI Batch output 'orphan-2'" in w for w in b_warns)

    # 3. Native Claude Code session JSONL
    cc_jsonl = "\n".join(
        [
            json.dumps({"type": "file-history-snapshot", "snapshot": {}}),
            json.dumps({"type": "user", "uuid": "u1", "message": {"role": "user", "content": "Check git status"}}),
            json.dumps(
                {
                    "type": "assistant",
                    "uuid": "a1",
                    "message": {
                        "role": "assistant",
                        "model": "claude-opus-5-5",
                        "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "git status"}}],
                        "usage": {"input_tokens": 80, "output_tokens": 22},
                    },
                }
            ),
        ]
    )
    cc_rows, cc_warns = parse_uploaded_logs_with_errors(cc_jsonl, "session.jsonl")
    assert len(cc_rows) == 1 and not cc_warns
    assert cc_rows[0]["primary_model"] == "claude-opus-5-5"
    assert cc_rows[0]["expected_tool_calls"][0]["function"]["name"] == "Bash"
    assert cc_rows[0]["primary_prompt_tokens"] == 80

    # 4. Native Codex rollout JSONL
    codex_jsonl = "\n".join(
        [
            json.dumps({"type": "session_meta", "payload": {"id": "s1"}}),
            json.dumps({"type": "turn_context", "payload": {"model": "gpt-5-codex"}}),
            json.dumps({"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Inspect repo"}]}}),
            json.dumps({"type": "response_item", "payload": {"type": "custom_tool_call", "call_id": "c1", "name": "exec", "input": "ls -la"}}),
            json.dumps({"type": "response_item", "payload": {"type": "custom_tool_call_output", "call_id": "c1", "output": "README.md"}}),
            json.dumps({"type": "response_item", "payload": {"type": "message", "role": "assistant", "id": "m1", "content": [{"type": "output_text", "text": "Found README.md."}]}}),
        ]
    )
    cx_rows, cx_warns = parse_uploaded_logs_with_errors(codex_jsonl, "rollout.jsonl")
    assert len(cx_rows) == 2 and not cx_warns
    assert cx_rows[0]["primary_model"] == "gpt-5-codex"
    assert cx_rows[0]["expected_tool_calls"][0]["function"]["name"] == "exec"
    assert cx_rows[1]["expected_content"] == "Found README.md."


@pytest.mark.asyncio
async def test_upload_real_metrics_max_tokens_forwarding_live_progress_and_breaker(tmp_path: Path) -> None:
    seen_payloads: List[Dict[str, Any]] = []
    cand_mode = {"fail": False, "delay": 0.15}

    async def cand_chat(req: web.Request) -> web.Response:
        body = await req.json()
        seen_payloads.append(body)
        if cand_mode["delay"] > 0:
            await asyncio.sleep(cand_mode["delay"])
        if cand_mode["fail"]:
            return web.json_response({"error": {"message": "llama-swap start failed"}}, status=503)
        return web.json_response(
            {
                "id": "c1",
                "object": "chat.completion",
                "model": "qwen4",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "fix: clean commit"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            }
        )

    c_app = web.Application()
    c_app.router.add_post("/v1/chat/completions", cand_chat)
    c_runner, c_url = await _start_app(c_app)

    store = CaptureStore(tmp_path / "upload_replay.db")
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Primary", base_url="https://api.openai.com/v1", model="gpt-4o"),
        candidates=[EndpointTarget(label="LocalQwen", base_url=f"{c_url}/v1", model="qwen4", max_concurrency=1)],
        circuit_breaker_failures=3,
        circuit_breaker_cooldown_s=60.0,
        use_cache=False,
    )
    proxy_app = create_shadow_app(cfg, store)
    proxy_runner, proxy_url = await _start_app(proxy_app)

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            # 1. Upload with max_tokens=400, NO latency_ms, NO tokens -> must NOT fabricate 500ms or $0.002!
            jsonl_ok = "\n".join(
                json.dumps(
                    {
                        "id": f"rec-{i}",
                        "model": "deepseek-flash",
                        "max_tokens": 400,
                        "messages": [
                            {"role": "user", "content": f"Write commit {i}"},
                            {"role": "assistant", "content": "fix: clean commit"},
                        ],
                    }
                )
                for i in range(3)
            )
            # Launch upload+replay concurrently and check live Studio progress mid-flight!
            upload_task = asyncio.create_task(
                client.post(f"{proxy_url}/api/upload", json={"filename": "t.jsonl", "content": jsonl_ok, "run_replay": True})
            )
            await asyncio.sleep(0.08)
            mid_summary = (await client.get(f"{proxy_url}/api/summary")).json()
            assert mid_summary["verdict"] == "TESTING"
            assert mid_summary["queued_count"] >= 1

            up_resp = await upload_task
            assert up_resp.status_code == 200
            up_data = up_resp.json()
            assert up_data["imported"] == 3
            assert len(seen_payloads) == 3
            # Confirm max_tokens=400 was forwarded on every replayed request!
            assert all(p.get("max_tokens") == 400 for p in seen_payloads)

            # Confirm zero fake placeholder metrics (e2e_ms is None, cost_usd is 0.0, real model kept)
            detail = store.get_capture_detail("rec-0")
            assert detail is not None
            assert detail["primary"]["model"] == "deepseek-flash"
            assert detail["primary"]["e2e_ms"] is None
            assert detail["primary"]["cost_usd"] == 0.0
            assert detail["request"]["extra_params"] == {"max_tokens": 400}

            # Re-uploading same IDs does not crash with IntegrityError
            up_again = await client.post(
                f"{proxy_url}/api/upload", json={"filename": "t.jsonl", "content": jsonl_ok, "run_replay": False}
            )
            assert up_again.status_code == 200

            # 2. Circuit breaker gates batch replay when candidate is down (8 rows -> stops after 3 outages!)
            seen_payloads.clear()
            cand_mode["fail"] = True
            cand_mode["delay"] = 0.01
            jsonl_many = "\n".join(
                json.dumps(
                    {
                        "id": f"down-{i}",
                        "messages": [{"role": "user", "content": f"Prompt {i}"}],
                        "response": "Baseline answer",
                    }
                )
                for i in range(8)
            )
            down_resp = await client.post(
                f"{proxy_url}/api/upload", json={"filename": "down.jsonl", "content": jsonl_many, "run_replay": True}
            )
            assert down_resp.status_code == 200
            down_data = down_resp.json()
            assert len(seen_payloads) == 3  # Stopped after 3 consecutive failures, NOT 8!
            assert down_data["replay"]["cooldown_skipped"] == 5
    finally:
        await proxy_runner.cleanup()
        await c_runner.cleanup()
        store.close()
