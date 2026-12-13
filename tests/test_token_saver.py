"""Unit tests for QuantServe token & quota saver core primitives and SQLite ledger."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from quantserve.shadow.config import ShadowConfig
from quantserve.shadow.store import CaptureStore
from quantserve.shadow.token_saver import (
    LoopGuard,
    PrefixStabilityTracker,
    build_anthropic_message_response,
    build_anthropic_sse_chunks,
    build_openai_chat_response,
    build_openai_sse_chunks,
    estimate_prompt_tokens,
    inject_prompt_cache_breakpoints,
    is_auxiliary_utility_turn,
)


def test_shadow_config_safe_token_saver_defaults():
    cfg = ShadowConfig()
    assert cfg.auto_prompt_cache is True
    assert cfg.loop_guard_max_identical == 3
    assert cfg.primary_cache_ttl_s == 0
    assert cfg.offload_auxiliary is False
    assert cfg.quota_fallback_to_candidate is False


def test_loop_guard_halts_identical_turns_and_ignores_progress():
    guard = LoopGuard(window_s=60.0)
    stuck_msgs = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "edit_file", "arguments": '{"path":"a.py"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "Error: patch mismatch"},
    ]
    blocked_1, cnt_1 = guard.check_and_record("claude-sonnet-4", stuck_msgs, max_identical=3, now=100.0)
    blocked_2, cnt_2 = guard.check_and_record("claude-sonnet-4", stuck_msgs, max_identical=3, now=110.0)
    blocked_3, cnt_3 = guard.check_and_record("claude-sonnet-4", stuck_msgs, max_identical=3, now=120.0)
    assert (blocked_1, cnt_1) == (False, 1)
    assert (blocked_2, cnt_2) == (False, 2)
    assert (blocked_3, cnt_3) == (True, 3)

    # Progress (different tool output) does NOT trip the guard
    progress_msgs = [
        stuck_msgs[0],
        {"role": "tool", "tool_call_id": "c1", "content": "OK: updated a.py"},
    ]
    blocked_p, cnt_p = guard.check_and_record("claude-sonnet-4", progress_msgs, max_identical=3, now=125.0)
    assert (blocked_p, cnt_p) == (False, 1)

    # Window expiration resets streak
    blocked_late, cnt_late = guard.check_and_record("claude-sonnet-4", stuck_msgs, max_identical=3, now=500.0)
    assert (blocked_late, cnt_late) == (False, 1)

    # Disabled when max_identical == 0
    assert guard.check_and_record("claude-sonnet-4", stuck_msgs, max_identical=0, now=501.0) == (False, 0)


def test_prompt_cache_breakpoint_injection_anthropic_and_openrouter():
    long_sys = "You are a senior software engineer working in a large monorepo. " * 6
    long_hist = "Here is the complete context of auth.py and tests.py for review. " * 6

    # 1. Native Anthropic /v1/messages gets up to 3 breakpoints (tools[-1], system, messages[-2])
    anth_body = {
        "model": "claude-sonnet-4",
        "system": long_sys,
        "tools": [{"name": "read_file", "input_schema": {"type": "object"}}],
        "messages": [
            {"role": "user", "content": long_hist},
            {"role": "assistant", "content": "Checked."},
            {"role": "user", "content": "Fix auth.py"},
        ],
    }
    patched, added = inject_prompt_cache_breakpoints(anth_body, "anthropic", "https://api.anthropic.com", "claude-sonnet-4")
    assert added == 3
    assert patched["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert patched["system"][0]["cache_control"] == {"type": "ephemeral"}
    # Original dict is NOT mutated
    assert isinstance(anth_body["system"], str)

    # Re-running on already-marked payload is a clean no-op (never overwrites caller cache_control)
    patched2, added2 = inject_prompt_cache_breakpoints(patched, "anthropic", "https://api.anthropic.com", "claude-sonnet-4")
    assert added2 == 0 and patched2 is patched

    # 2. OpenRouter OpenAI-compatible payload targeting anthropic/* gets cache_control blocks
    or_body = {
        "model": "anthropic/claude-sonnet-4",
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": long_hist},
            {"role": "assistant", "content": long_hist},
            {"role": "user", "content": "Next step"},
        ],
    }
    or_patched, or_added = inject_prompt_cache_breakpoints(or_body, "openai", "https://openrouter.ai/api/v1", "anthropic/claude-sonnet-4")
    assert or_added == 2
    assert or_patched["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert or_patched["messages"][-2]["content"][0]["cache_control"] == {"type": "ephemeral"}

    # 3. Direct OpenAI / local llama.cpp endpoints are left untouched
    local_patched, local_added = inject_prompt_cache_breakpoints(or_body, "openai", "http://127.0.0.1:8081/v1", "qwen3.6-35b")
    assert local_added == 0 and local_patched is or_body


def test_prefix_stability_tracker_detects_dynamic_timestamp_bust():
    tracker = PrefixStabilityTracker()
    base = "You are a helpful coding assistant. Always run tests before finishing. Current local time: "
    b1, _ = tracker.observe("claude-sonnet-4", [{"role": "system", "content": base + "2026-12-10 10:00:01"}])
    b2, detail = tracker.observe("claude-sonnet-4", [{"role": "system", "content": base + "2026-12-10 10:00:02"}])
    assert b1 is False
    assert b2 is True
    assert detail and "mutated" in detail.lower()
    # Identical static prompt does not trigger bust
    b3, _ = tracker.observe("claude-sonnet-4", [{"role": "system", "content": base + "2026-12-10 10:00:02"}])
    assert b3 is False


def test_auxiliary_utility_classifier_is_conservative():
    # Title generation with zero tools -> eligible
    ok, reason = is_auxiliary_utility_turn(
        [{"role": "user", "content": "Generate a concise 3-5 word title for this conversation: fixing pytest."}],
        tools=None,
    )
    assert ok is True and reason == "title_or_summary_utility"

    # Tool-bearing request -> NEVER offloaded even if prompt mentions title
    ok_tools, _ = is_auxiliary_utility_turn(
        [{"role": "user", "content": "Generate a concise title and write it to README.md"}],
        tools=[{"type": "function", "function": {"name": "write_file"}}],
    )
    assert ok_tools is False

    # Normal coding prompt -> NEVER offloaded
    ok_code, _ = is_auxiliary_utility_turn(
        [{"role": "user", "content": "Refactor the async SSE proxy in proxy.py to handle 429 retries."}],
        tools=None,
    )
    assert ok_code is False


def test_synthetic_builders_and_sqlite_ttl_cache_and_savings_ledger(tmp_path: Path):
    oa_json = build_openai_chat_response("gpt-4o", "Loop paused.", prompt_tokens=100, completion_tokens=5)
    assert oa_json["choices"][0]["finish_reason"] == "stop"
    oa_sse = b"".join(build_openai_sse_chunks("gpt-4o", "Loop paused."))
    assert b"Loop paused." in oa_sse and b"data: [DONE]" in oa_sse

    an_json = build_anthropic_message_response("claude-sonnet-4", "Loop paused.", input_tokens=100, output_tokens=5)
    assert an_json["stop_reason"] == "end_turn"
    an_sse = b"".join(build_anthropic_sse_chunks("claude-sonnet-4", "Loop paused."))
    assert b"event: message_start" in an_sse and b"event: message_stop" in an_sse

    assert estimate_prompt_tokens([{"role": "user", "content": "hello world" * 20}]) > 30

    store = CaptureStore(tmp_path / "ledger.db")
    try:
        # TTL cache returns fresh entry and expires stale entry
        store.put_cached_response("k1", {"content": "cached!"})
        assert store.get_cached_response("k1", max_age_s=60.0) == {"content": "cached!"}
        old_ts = (datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat()
        store._conn.execute("UPDATE response_cache SET created_at = ? WHERE cache_key = 'k1'", (old_ts,))
        store._conn.commit()
        assert store.get_cached_response("k1", max_age_s=60.0) is None
        assert store.get_cached_response("k1") == {"content": "cached!"}

        # Savings ledger aggregates cleanly
        store.record_savings_event("loop_blocked", tokens_saved=12000, cost_saved_usd=0.036, model="claude-sonnet-4")
        store.record_savings_event("primary_cache_hit", tokens_saved=4500, cost_saved_usd=0.011, model="gpt-4o")
        store.record_savings_event("prefix_bust_warning", tokens_saved=0, cost_saved_usd=0.0, model="claude-sonnet-4", detail="timestamp bust")
        sav = store.get_savings_summary()
        assert sav["total_tokens_saved"] == 16500
        assert sav["loops_blocked"] == 1
        assert sav["primary_cache_hits"] == 1
        assert sav["prefix_bust_warnings"] == 1
        assert "timestamp bust" in (sav["last_prefix_bust_detail"] or "")
        assert store.get_summary()["quota_saved"]["total_tokens_saved"] == 16500
    finally:
        store.close()


def test_prompt_cache_skips_thinking_and_empty_blocks():
    long_sys = "You are a careful coding assistant working in a large repository. " * 6
    long_hist = "Context about module structure and edge cases in token_saver.py. " * 6

    body = {
        "model": "claude-sonnet-4",
        "system": [
            {"type": "text", "text": long_sys},
            {"type": "text", "text": ""},
        ],
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": long_hist},
                    {"type": "thinking", "thinking": "step by step"},
                    {"type": "redacted_thinking", "data": "abc"},
                    {"type": "text", "text": ""},
                ],
            },
            {"role": "user", "content": "Continue."},
        ],
    }
    patched, added = inject_prompt_cache_breakpoints(body, "anthropic", "https://api.anthropic.com", "claude-sonnet-4")
    assert added == 2
    assert patched["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in patched["system"][1]
    penult_blocks = patched["messages"][0]["content"]
    assert penult_blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in penult_blocks[1]
    assert "cache_control" not in penult_blocks[2]
    assert "cache_control" not in penult_blocks[3]

    # Message with only thinking/empty blocks gets no cache_control breakpoint
    only_thinking = {
        "model": "claude-sonnet-4",
        "messages": [
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "x" * 250}]},
            {"role": "user", "content": "Go on."},
        ],
    }
    unchanged, none_added = inject_prompt_cache_breakpoints(
        only_thinking, "anthropic", "https://api.anthropic.com", "claude-sonnet-4"
    )
    assert none_added == 0 and unchanged is only_thinking


def test_loop_guard_strips_tool_ids_skips_stateless_and_isolates_sessions():
    guard = LoopGuard(window_s=60.0)

    # 1. Stateless [system, user] requests (even with tools) are never halted
    stateless = [
        {"role": "system", "content": "You are a helpful classifier."},
        {"role": "user", "content": "Classify: hello"},
    ]
    tools = [{"type": "function", "function": {"name": "emit"}}]
    for idx in range(5):
        blocked, _ = guard.check_and_record("claude-sonnet-4", stateless, max_identical=3, tools=tools, now=10.0 + idx)
        assert blocked is False

    # 2. Rotating tool_call_id / tool_use_id / id on identical tool loops still triggers LoopGuard
    for idx in range(3):
        loop_msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"call_{idx}", "function": {"name": "read_file", "arguments": '{"path":"x.py"}'}}],
            },
            {"role": "tool", "tool_call_id": f"call_{idx}", "content": "FileNotFoundError"},
        ]
        blocked, count = guard.check_and_record("claude-sonnet-4", loop_msgs, max_identical=3, now=20.0 + idx)
        assert (blocked, count) == (idx == 2, idx + 1)

    # 3. Distinct system prefixes keep separate buckets for the same tail turns
    sess_a = [
        {"role": "system", "content": "Session A project instructions"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a1", "function": {"name": "run", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a1", "content": "timeout"},
    ]
    sess_b = [
        {"role": "system", "content": "Session B project instructions"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "b1", "function": {"name": "run", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "b1", "content": "timeout"},
    ]
    assert guard.check_and_record("claude-sonnet-4", sess_a, max_identical=3, now=50.0) == (False, 1)
    assert guard.check_and_record("claude-sonnet-4", sess_a, max_identical=3, now=51.0) == (False, 2)
    assert guard.check_and_record("claude-sonnet-4", sess_b, max_identical=3, now=52.0) == (False, 1)

