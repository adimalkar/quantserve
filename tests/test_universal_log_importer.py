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


def _make_honest_echo_app(expected_rows: List[Dict[str, Any]], seen_requests: List[Dict[str, Any]]) -> web.Application:
    """Honest candidate stub mirroring r3-live/evidence/echo_model.py.

    Returns the exact original baseline for each turn, but ONLY emits tool calls whose
    function names are offered in the incoming request's `tools` list.
    """
    def _msg_key(ms: List[Dict[str, Any]]) -> str:
        norm = [
            [m.get("role"), m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content"))]
            for m in ms
        ]
        return json.dumps(norm)[-3000:] + f"#{len(ms)}"

    lookup = {_msg_key(r["messages"]): r for r in expected_rows}

    async def chat_handler(req: web.Request) -> web.Response:
        q = await req.json()
        seen_requests.append(q)
        row = lookup.get(_msg_key(q.get("messages") or []))
        offered = {
            t["function"]["name"]
            for t in (q.get("tools") or [])
            if isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name")
        }
        want = (row or {}).get("expected_tool_calls") or []
        allowed = [
            tc for tc in want
            if ((tc.get("function") or {}).get("name") or "") in offered
        ]
        msg: Dict[str, Any] = {"role": "assistant", "content": (row or {}).get("expected_content") or None}
        fin = "stop"
        if allowed:
            msg["tool_calls"] = [
                {
                    "id": f"echo_{i}",
                    "type": "function",
                    "function": {
                        "name": (tc.get("function") or {})["name"],
                        "arguments": (
                            (tc.get("function") or {}).get("arguments")
                            if isinstance((tc.get("function") or {}).get("arguments"), str)
                            else json.dumps((tc.get("function") or {}).get("arguments") or {})
                        ),
                    },
                }
                for i, tc in enumerate(allowed)
            ]
            fin = "tool_calls"
        elif want:
            msg["content"] = "I have no tools available in this request."
        return web.json_response(
            {
                "id": "echo-resp",
                "object": "chat.completion",
                "model": "perfect-echo",
                "choices": [{"index": 0, "finish_reason": fin, "message": msg}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37},
            }
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat_handler)
    return app


@pytest.mark.asyncio
async def test_qa48_claude_code_merges_message_id_reads_cached_tokens_and_rebuilds_tools(tmp_path: Path) -> None:
    """QA-48: Claude Code JSONL merges split message.id blocks, reads cached tokens, rebuilds tools, and passes 100% on honest echo."""
    cc_events = [
        {"type": "file-history-snapshot", "sessionId": "cc-sess-48", "snapshot": {}},
        {"type": "user", "sessionId": "cc-sess-48", "isMeta": True, "uuid": "m0", "message": {"role": "user", "content": "<local-command-caveat/>"}},
        {"type": "user", "sessionId": "cc-sess-48", "uuid": "u1", "message": {"role": "user", "content": "Inspect app.py and check open issues."}},
        # Turn 1: single API turn split across thinking + text + 2 tool_use lines (with interleaved early tool_result!)
        {
            "type": "assistant", "sessionId": "cc-sess-48", "uuid": "a1a",
            "message": {
                "id": "msg_01QA48TURN000001", "role": "assistant", "model": "claude-sonnet-4-5",
                "content": [{"type": "thinking", "thinking": "Let me inspect app.py and run git status."}],
                "usage": {"input_tokens": 5, "cache_read_input_tokens": 50000, "cache_creation_input_tokens": 2000, "output_tokens": 10},
            },
        },
        {
            "type": "assistant", "sessionId": "cc-sess-48", "uuid": "a1b",
            "message": {
                "id": "msg_01QA48TURN000001", "role": "assistant", "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "Checking app.py and git status now."}],
                "usage": {"input_tokens": 5, "cache_read_input_tokens": 50000, "cache_creation_input_tokens": 2000, "output_tokens": 35},
            },
        },
        {
            "type": "assistant", "sessionId": "cc-sess-48", "uuid": "a1c",
            "message": {
                "id": "msg_01QA48TURN000001", "role": "assistant", "model": "claude-sonnet-4-5",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "app.py", "limit": 50}}],
                "usage": {"input_tokens": 5, "cache_read_input_tokens": 50000, "cache_creation_input_tokens": 2000, "output_tokens": 70},
            },
        },
        # Interleaved fast tool_result for toolu_1 before toolu_2 finishes streaming
        {
            "type": "user", "sessionId": "cc-sess-48", "uuid": "u1_tr1",
            "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "def main(): pass"}]},
        },
        {
            "type": "assistant", "sessionId": "cc-sess-48", "uuid": "a1d",
            "message": {
                "id": "msg_01QA48TURN000001", "role": "assistant", "model": "claude-sonnet-4-5",
                "content": [{"type": "tool_use", "id": "toolu_2", "name": "Bash", "input": {"command": "git status --short"}}],
                "usage": {"input_tokens": 5, "cache_read_input_tokens": 50000, "cache_creation_input_tokens": 2000, "output_tokens": 120},
            },
        },
        # Sidechain subagent event + synthetic API error (both MUST be skipped)
        {
            "type": "assistant", "sessionId": "cc-sess-48", "isSidechain": True, "uuid": "sc1",
            "message": {"id": "msg_sidechain", "role": "assistant", "model": "claude-sonnet-4-5", "content": [{"type": "text", "text": "Subagent output"}]},
        },
        {
            "type": "assistant", "sessionId": "cc-sess-48", "isApiErrorMessage": True, "uuid": "err1",
            "message": {"id": "msg_err", "role": "assistant", "model": "<synthetic>", "content": [{"type": "text", "text": "API Error: 529"}]},
        },
        {
            "type": "user", "sessionId": "cc-sess-48", "uuid": "u1_tr2",
            "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_2", "content": "M app.py"}]},
        },
        # Turn 2: custom MCP tool call (split text + tool_use sharing msg_id)
        {
            "type": "assistant", "sessionId": "cc-sess-48", "uuid": "a2a",
            "message": {
                "id": "msg_01QA48TURN000002", "role": "assistant", "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "Listing open GitHub issues."}],
                "usage": {"input_tokens": 8, "cache_read_input_tokens": 55000, "cache_creation_input_tokens": 500, "output_tokens": 20},
            },
        },
        {
            "type": "assistant", "sessionId": "cc-sess-48", "uuid": "a2b",
            "message": {
                "id": "msg_01QA48TURN000002", "role": "assistant", "model": "claude-sonnet-4-5",
                "content": [{"type": "tool_use", "id": "toolu_3", "name": "mcp__github__list_issues", "input": {"owner": "acme", "limit": 5, "open_only": True}}],
                "usage": {"input_tokens": 8, "cache_read_input_tokens": 55000, "cache_creation_input_tokens": 500, "output_tokens": 60},
            },
        },
        {
            "type": "user", "sessionId": "cc-sess-48", "uuid": "u2_tr",
            "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_3", "content": "[{\"number\": 12, \"title\": \"Fix auth\"}]"}]},
        },
        # Turn 3: text-only response
        {
            "type": "assistant", "sessionId": "cc-sess-48", "uuid": "a3",
            "message": {
                "id": "msg_01QA48TURN000003", "role": "assistant", "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "Found modified app.py and 1 open issue (#12: Fix auth)."}],
                "usage": {"input_tokens": 12, "cache_read_input_tokens": 58000, "cache_creation_input_tokens": 0, "output_tokens": 45},
            },
        },
        # Turn 4 & 5: second user turn with Grep + final summary (5 total turns -> eligible for READY_TO_SWITCH)
        {"type": "user", "sessionId": "cc-sess-48", "uuid": "u4", "message": {"role": "user", "content": "Search for TODOs."}},
        {
            "type": "assistant", "sessionId": "cc-sess-48", "uuid": "a4",
            "message": {
                "id": "msg_01QA48TURN000004", "role": "assistant", "model": "claude-sonnet-4-5",
                "content": [{"type": "tool_use", "id": "toolu_4", "name": "Grep", "input": {"pattern": "TODO", "path": "src"}}],
                "usage": {"input_tokens": 10, "cache_read_input_tokens": 60000, "cache_creation_input_tokens": 0, "output_tokens": 30},
            },
        },
        {
            "type": "user", "sessionId": "cc-sess-48", "uuid": "u4_tr",
            "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_4", "content": "No matches"}]},
        },
        {
            "type": "assistant", "sessionId": "cc-sess-48", "uuid": "a5",
            "message": {
                "id": "msg_01QA48TURN000005", "role": "assistant", "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "No TODOs remain in src/."}],
                "usage": {"input_tokens": 10, "cache_read_input_tokens": 61000, "cache_creation_input_tokens": 0, "output_tokens": 18},
            },
        },
    ]
    raw_jsonl = "\n".join(json.dumps(e) for e in cc_events)
    rows, warns = parse_uploaded_logs_with_errors(raw_jsonl, "claude_session.jsonl")
    assert not warns
    # 5 API turns total — NOT split into 8+ rows, sidechain/synthetic error skipped!
    assert len(rows) == 5
    # Turn 1 merged text + BOTH tool_use blocks (Read + Bash) into ONE turn!
    assert rows[0]["expected_content"] == "Checking app.py and git status now."
    assert [tc["function"]["name"] for tc in rows[0]["expected_tool_calls"]] == ["Read", "Bash"]
    # Turn 1 prompt tokens include cache_read + cache_create!
    assert rows[0]["primary_prompt_tokens"] == 5 + 50000 + 2000
    assert rows[0]["primary_completion_tokens"] == 120
    assert rows[0]["primary_cost_usd"] is not None and rows[0]["primary_cost_usd"] > 0.0
    assert rows[0]["session_id"] == "cc-sess-48"
    # Turn 2 merged text + custom MCP tool
    assert [tc["function"]["name"] for tc in rows[1]["expected_tool_calls"]] == ["mcp__github__list_issues"]
    # Every row carries reconstructed tool definitions covering ALL observed tools (built-in + MCP)
    for r in rows:
        assert r["tools"] is not None
        names = {t["function"]["name"] for t in r["tools"]}
        assert {"Read", "Bash", "Grep", "mcp__github__list_issues"}.issubset(names)
    # Unique capture IDs even when msg_id shares a long prefix
    assert len({r["id"] for r in rows}) == 5

    # End-to-end replay via /api/upload against an honest echo candidate stub -> 100% READY_TO_SWITCH!
    seen_reqs: List[Dict[str, Any]] = []
    echo_runner, echo_url = await _start_app(_make_honest_echo_app(rows, seen_reqs))
    store = CaptureStore(tmp_path / "qa48_cc.db")
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Claude", base_url="https://api.anthropic.com", model="claude-sonnet-4-5"),
        candidates=[EndpointTarget(label="HonestEcho", base_url=f"{echo_url}/v1", model="perfect-echo", max_concurrency=2)],
        use_cache=False,
    )
    proxy_runner, proxy_url = await _start_app(create_shadow_app(cfg, store))
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{proxy_url}/api/upload",
                json={"filename": "claude_session.jsonl", "content": raw_jsonl, "run_replay": True},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["imported"] == 5
            assert len(seen_reqs) == 5
            assert all(req.get("tools") for req in seen_reqs)

            summary = (await client.get(f"{proxy_url}/api/summary")).json()
            assert summary["compared"] == 5
            assert summary["matched"] == 5
            assert summary["parity_pct"] == 100.0
            assert summary["verdict"] == "READY_TO_SWITCH"
            assert summary["est_primary_monthly_usd"] > 0.0

            # Verify exported JSONL satisfies cmp2.py invariants: 0 tool-call rows missing `tools`, full cached tokens
            exported = [json.loads(line) for line in store.export_jsonl().splitlines() if line.strip()]
            assert len(exported) == 5
            assert sum(1 for r in exported if r["expected_tool_calls"] and not r["tools"]) == 0
            assert sum(r["primary_meta"]["prompt_tokens"] for r in exported) == (
                52005 + 55508 + 58012 + 60010 + 61010
            )
            assert sum(r["primary_meta"]["cost_usd"] for r in exported) > 0.0
    finally:
        await proxy_runner.cleanup()
        await echo_runner.cleanup()
        store.close()


@pytest.mark.asyncio
async def test_qa48_codex_coalesces_turns_reads_token_counts_and_rebuilds_tools(tmp_path: Path) -> None:
    """QA-48: Codex rollout coalesces commentary+tool turns, reads token_count usage, rebuilds tools, and passes 100% on honest echo."""
    codex_events = [
        {"type": "session_meta", "payload": {"id": "codex-sess-48"}},
        {"type": "turn_context", "payload": {"model": "gpt-5-codex"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Fix bug in util.py"}]}},
        # Turn 1: reasoning + commentary text + parallel function_call + custom_tool_call -> ONE turn
        {"type": "response_item", "payload": {"type": "reasoning", "summary": []}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant", "id": "m1", "content": [{"type": "output_text", "text": "Inspecting util.py first."}]}},
        {"type": "response_item", "payload": {"type": "function_call", "call_id": "c1", "name": "exec_command", "arguments": '{"cmd":"cat util.py"}'}},
        {"type": "response_item", "payload": {"type": "function_call", "call_id": "c2", "name": "exec_command", "arguments": '{"cmd":"git status --short"}'}},
        {"type": "event_msg", "payload": {"type": "token_count", "info": None}},
        {
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "last_token_usage": {"input_tokens": 12400, "cached_input_tokens": 10000, "output_tokens": 95},
                    "total_token_usage": {"input_tokens": 12400, "cached_input_tokens": 10000, "output_tokens": 95},
                },
            },
        },
        # Duplicate token_count snapshot with identical total_token_usage (must be ignored!)
        {
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "last_token_usage": {"input_tokens": 12400, "cached_input_tokens": 10000, "output_tokens": 95},
                    "total_token_usage": {"input_tokens": 12400, "cached_input_tokens": 10000, "output_tokens": 95},
                },
            },
        },
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c1", "output": "def add(a,b): return a-b"}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c2", "output": "M util.py"}},
        # Turn 2: custom_tool_call apply_patch
        {"type": "response_item", "payload": {"type": "custom_tool_call", "call_id": "c3", "name": "apply_patch", "input": "*** Update File: util.py\n-return a-b\n+return a+b"}},
        {
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {"input_tokens": 26000, "cached_input_tokens": 22000, "output_tokens": 180},
                },
            },
        },
        {"type": "response_item", "payload": {"type": "custom_tool_call_output", "call_id": "c3", "output": "Success"}},
        # Turn 3: run tests
        {"type": "response_item", "payload": {"type": "function_call", "call_id": "c4", "name": "exec_command", "arguments": '{"cmd":"pytest -q"}'}},
        {"type": "token_usage_record", "payload": {"usage": {"input_tokens": 14100, "output_tokens": 42}}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c4", "output": "1 passed"}},
        # Turn 4: update_plan
        {"type": "response_item", "payload": {"type": "function_call", "call_id": "c5", "name": "update_plan", "arguments": '{"plan":[{"step":"Fix add","status":"completed"}]}'}},
        {"type": "token_usage_record", "payload": {"usage": {"input_tokens": 14500, "output_tokens": 30}}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c5", "output": "Plan updated"}},
        # Turn 5: final assistant summary
        {"type": "response_item", "payload": {"type": "message", "role": "assistant", "id": "m5", "content": [{"type": "output_text", "text": "Fixed add() in util.py and verified tests pass."}]}},
        {"type": "token_usage_record", "payload": {"usage": {"input_tokens": 14900, "output_tokens": 25}}},
    ]
    raw_jsonl = "\n".join(json.dumps(e) for e in codex_events)
    rows, warns = parse_uploaded_logs_with_errors(raw_jsonl, "codex_rollout.jsonl")
    assert not warns
    assert len(rows) == 5
    # Turn 1 coalesced commentary text + both parallel exec_command calls
    assert rows[0]["expected_content"] == "Inspecting util.py first."
    assert len(rows[0]["expected_tool_calls"]) == 2
    assert rows[0]["primary_prompt_tokens"] == 12400 and rows[0]["primary_completion_tokens"] == 95
    # Turn 2 got delta from total_token_usage (26000 - 12400 = 13600, 180 - 95 = 85)
    assert rows[1]["primary_prompt_tokens"] == 13600 and rows[1]["primary_completion_tokens"] == 85
    assert rows[2]["primary_prompt_tokens"] == 14100 and rows[2]["primary_completion_tokens"] == 42
    assert rows[4]["primary_prompt_tokens"] == 14900 and rows[4]["primary_completion_tokens"] == 25
    assert rows[0]["session_id"] == "codex-sess-48"
    # Every row has reconstructed Codex tool definitions
    for r in rows:
        assert r["tools"] is not None
        names = {t["function"]["name"] for t in r["tools"]}
        assert {"exec_command", "apply_patch", "update_plan"}.issubset(names)

    # End-to-end replay against honest echo stub -> 100% READY_TO_SWITCH!
    seen_reqs: List[Dict[str, Any]] = []
    echo_runner, echo_url = await _start_app(_make_honest_echo_app(rows, seen_reqs))
    store = CaptureStore(tmp_path / "qa48_codex.db")
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Codex", base_url="https://api.openai.com/v1", model="gpt-5-codex"),
        candidates=[EndpointTarget(label="HonestEcho", base_url=f"{echo_url}/v1", model="perfect-echo", max_concurrency=2)],
        use_cache=False,
    )
    proxy_runner, proxy_url = await _start_app(create_shadow_app(cfg, store))
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{proxy_url}/api/upload",
                json={"filename": "codex_rollout.jsonl", "content": raw_jsonl, "run_replay": True},
            )
            assert resp.status_code == 200
            assert resp.json()["imported"] == 5
            assert len(seen_reqs) == 5
            assert all(req.get("tools") for req in seen_reqs)

            summary = (await client.get(f"{proxy_url}/api/summary")).json()
            assert summary["compared"] == 5
            assert summary["matched"] == 5
            assert summary["parity_pct"] == 100.0
            assert summary["verdict"] == "READY_TO_SWITCH"

            exported = [json.loads(line) for line in store.export_jsonl().splitlines() if line.strip()]
            assert len(exported) == 5
            assert sum(1 for r in exported if r["expected_tool_calls"] and not r["tools"]) == 0
            assert sum(r["primary_meta"]["prompt_tokens"] for r in exported) == (12400 + 13600 + 14100 + 14500 + 14900)
    finally:
        await proxy_runner.cleanup()
        await echo_runner.cleanup()
        store.close()


def test_qa48_generic_upload_synthesizes_missing_tools() -> None:
    """Generic uploaded rows with baseline tool_calls but no `tools` schema synthesize tools without falsely counting skipped rows."""
    generic_row = {
        "id": "gen-1",
        "messages": [{"role": "user", "content": "Search docs for auth"}],
        "expected_tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "search_docs", "arguments": '{"query":"auth","top_k":5}'}}
        ],
    }
    rows, warns = parse_uploaded_logs_with_errors(json.dumps(generic_row), "generic.jsonl")
    assert len(rows) == 1
    assert not warns
    assert rows[0]["tools"] is not None
    assert rows[0]["tools"][0]["function"]["name"] == "search_docs"
    assert rows[0]["tools"][0]["function"]["parameters"]["properties"]["top_k"] == {"type": "integer"}
