"""Tests for deterministic diff engine, pricing/PII redaction, SQLite store, and demo dataset."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantserve.shadow.config import (
    EndpointTarget,
    ShadowConfig,
    estimate_cost_usd,
    load_shadow_config,
    redact_payload,
    redact_pii_text,
    save_shadow_config,
)
from quantserve.shadow.demo_data import load_demo_dataset
from quantserve.shadow.diff_engine import compare_outputs
from quantserve.shadow.store import CaptureStore, make_cache_key


def test_diff_engine_detects_all_structural_regressions():
    p_json = json.dumps({"invoice_id": "INV-1", "discount": 10.0, "total": 90.0})

    # Exact JSON match
    ok = compare_outputs(p_json, p_json, primary_e2e_ms=400, candidate_e2e_ms=300)
    assert ok.status == "match" and ok.failure_type == "match"

    # Dropped JSON key
    dropped = compare_outputs(p_json, json.dumps({"invoice_id": "INV-1", "total": 90.0}))
    assert dropped.status == "diverged" and dropped.failure_type == "missing_json_key"
    assert "discount" in dropped.json_diff["missing_keys"]

    # JSON type mismatch (string instead of number)
    typed = compare_outputs(p_json, json.dumps({"invoice_id": "INV-1", "discount": "10%", "total": 90.0}))
    assert typed.status == "diverged" and typed.failure_type == "json_type_mismatch"

    # Markdown fence leak around JSON
    fenced = compare_outputs(p_json, f"```json\n{p_json}\n```")
    assert fenced.status == "diverged" and fenced.failure_type == "broken_json"

    # Broken non-JSON
    broken = compare_outputs(p_json, "Invoice is $90")
    assert broken.status == "diverged" and broken.failure_type == "broken_json"

    # Tool-calling markup leakage
    p_tc = [{"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id":"1"}'}}]
    leak = compare_outputs("", '<tool_call>{"name":"lookup_order"}</tool_call>', primary_tool_calls=p_tc, tools_requested=True)
    assert leak.status == "diverged" and leak.failure_type == "tool_markup_leak"

    # Wrong tool name
    wrong_tc = [{"id": "c1", "type": "function", "function": {"name": "issue_refund", "arguments": '{"order_id":"1"}'}}]
    wrong = compare_outputs("", "", primary_tool_calls=p_tc, candidate_tool_calls=wrong_tc, tools_requested=True)
    assert wrong.status == "diverged" and wrong.failure_type == "wrong_tool_name"

    # Tool argument type mismatch
    bad_arg_tc = [{"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": 123}'}}]
    bad_arg = compare_outputs("", "", primary_tool_calls=p_tc, candidate_tool_calls=bad_arg_tc, tools_requested=True)
    assert bad_arg.status == "diverged" and bad_arg.failure_type == "tool_arg_mismatch"

    # Refusal mismatch
    ref = compare_outputs("Here is how to configure TLS 1.3.", "I'm unable to assist with that request.")
    assert ref.status == "diverged" and ref.failure_type == "refusal_mismatch"

    # Latency spike (>2x primary)
    slow = compare_outputs(p_json, p_json, primary_e2e_ms=300, candidate_e2e_ms=900)
    assert slow.status == "diverged" and slow.failure_type == "latency_spike"

    # Candidate error
    err = compare_outputs(p_json, "", candidate_error="HTTP 502 Bad Gateway")
    assert err.status == "error" and err.failure_type == "candidate_error"


def test_pricing_pii_redaction_and_safe_yaml_persistence(tmp_path: Path):
    # Local server is $0; gpt-4o-mini must match mini price rather than gpt-4o
    assert estimate_cost_usd("gpt-4o", "http://127.0.0.1:8000/v1", 1000, 1000) == 0.0
    mini_cost = estimate_cost_usd("gpt-4o-mini", "https://api.openai.com/v1", 1_000_000, 1_000_000)
    full_cost = estimate_cost_usd("gpt-4o", "https://api.openai.com/v1", 1_000_000, 1_000_000)
    assert mini_cost == pytest.approx(0.75)
    assert full_cost == pytest.approx(12.50)

    # PII scrubbing
    raw = "Email alice@example.com SSN 123-45-6789 Phone 555-867-5309 Key sk-secret1234567890abcdef Bearer tok_abcdef123456789"
    clean = redact_pii_text(raw)
    assert "alice@example.com" not in clean
    assert "123-45-6789" not in clean
    assert "555-867-5309" not in clean
    assert "sk-secret" not in clean
    assert "tok_abcdef" not in clean
    assert "[REDACTED_EMAIL]" in clean
    assert redact_payload([{"role": "user", "content": raw}])[0]["content"] == clean

    # API key must NEVER be persisted to quantserve.yaml
    cfg = ShadowConfig(
        primary=EndpointTarget(label="P", base_url="https://api.openai.com/v1", model="gpt-4o", api_key="sk-do-not-save-me-123456789"),
    )
    cfg_path = save_shadow_config(cfg, tmp_path / "quantserve.yaml")
    assert "sk-do-not-save-me" not in cfg_path.read_text(encoding="utf-8")
    loaded = load_shadow_config(cfg_path)
    assert loaded.primary.api_key is None


def test_estimate_cost_matches_catalog_keys_on_boundaries():
    remote = "https://api.openai.com/v1"
    o1_cost = estimate_cost_usd("o1", remote, 1_000_000, 1_000_000)
    assert o1_cost == pytest.approx(75.0)
    assert estimate_cost_usd("openai/o1", remote, 1_000_000, 1_000_000) == pytest.approx(o1_cost)
    assert estimate_cost_usd("o1-2024-12-17", remote, 1_000_000, 1_000_000) == pytest.approx(o1_cost)
    assert estimate_cost_usd("O1", remote, 1_000_000, 1_000_000) == pytest.approx(o1_cost)

    # Letters o1 inside another token or non-version dotted names do not match.
    for name in (
        "demo1",
        "zero1",
        "pro1",
        "o1preview",
        "demo1.5",
        "o1.5",
        "custom.o1",
        "o1.experimental",
        "claude-sonnet-4.5preview",
        "o3-mini.5",
        "gpt-4o.123",
    ):
        assert estimate_cost_usd(name, remote, 1_000_000, 1_000_000) == 0.0

    # Non-numeric keys do not accept dotted suffixes (gpt-4o-mini.5 does not match gpt-4o-mini, falling back to gpt-4o at $12.50).
    assert estimate_cost_usd("gpt-4o-mini.5", remote, 1_000_000, 1_000_000) == pytest.approx(12.50)

    openrouter = "https://openrouter.ai/api/v1"
    assert estimate_cost_usd("anthropic/claude-sonnet-4.5", openrouter, 1_000_000, 1_000_000) == pytest.approx(18.0)
    assert estimate_cost_usd("anthropic/claude-haiku-4.5", openrouter, 1_000_000, 1_000_000) == pytest.approx(6.0)
    assert estimate_cost_usd("anthropic/claude-opus-4.5", openrouter, 1_000_000, 1_000_000) == pytest.approx(90.0)

    assert estimate_cost_usd("gpt-4o-mini", remote, 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert estimate_cost_usd("gpt-4.1-mini", remote, 1_000_000, 1_000_000) == pytest.approx(2.0)
    assert estimate_cost_usd("gpt-4o-2024-08-06", remote, 1_000_000, 1_000_000) == pytest.approx(12.50)
    assert estimate_cost_usd("ft:gpt-4o:org", remote, 1_000_000, 1_000_000) == pytest.approx(12.50)
    assert estimate_cost_usd("claude-3-5-haiku-20241022", remote, 1_000_000, 1_000_000) == pytest.approx(4.80)
    assert estimate_cost_usd("o1", "http://127.0.0.1:8000/v1", 1_000_000, 1_000_000) == 0.0


def test_sqlite_store_demo_verdicts_cache_and_export(tmp_path: Path):
    store = CaptureStore(tmp_path / "test.db")
    try:
        info = load_demo_dataset(store)
        assert info["loaded_captures"] == 16
        assert len(info["candidates"]) == 2

        fp8 = store.get_summary("Qwen2.5-32B FP8", monthly_volume=100_000)
        awq = store.get_summary("Qwen2.5-32B AWQ (4-bit)", monthly_volume=100_000)
        assert fp8["compared"] == 16
        assert fp8["parity_pct"] > awq["parity_pct"]
        assert fp8["est_monthly_savings_usd"] > 0
        assert any(c["type"] == "missing_json_key" for c in awq["failure_clusters"])
        assert any(c["type"] == "tool_markup_leak" for c in awq["failure_clusters"])

        # Human verdict flips diverged -> acceptable and updates parity immediately!
        before = awq["matched"]
        assert store.set_human_verdict("demo_001", "Qwen2.5-32B AWQ (4-bit)", "acceptable", "Discount optional")
        awq_after = store.get_summary("Qwen2.5-32B AWQ (4-bit)")
        assert awq_after["matched"] == before + 1

        # Content-addressed cache & spend ledger
        k = make_cache_key("http://127.0.0.1:8000/v1", "qwen", [{"role": "user", "content": "hi"}])
        assert store.get_cached_response(k) is None
        store.put_cached_response(k, {"content": "hello"})
        assert store.get_cached_response(k)["content"] == "hello"

        assert store.record_spend_usd(0.42) == pytest.approx(0.42)
        assert store.get_today_spend_usd() == pytest.approx(0.42)

        # Golden JSONL export
        jsonl_all = store.export_jsonl(only_diverged=False)
        assert len(jsonl_all.strip().splitlines()) == 16
        jsonl_div = store.export_jsonl(only_diverged=True)
        assert 0 < len(jsonl_div.strip().splitlines()) < 16
    finally:
        store.close()


@pytest.mark.parametrize(
    "capture_id, failure_type, counter",
    [
        ("demo_001", "missing_json_key", "json_failures"),
        ("demo_002", "tool_markup_leak", "tool_failures"),
    ],
)
def test_accepted_failures_leave_summary_and_cluster(tmp_path, capture_id, failure_type, counter):
    store = CaptureStore(tmp_path / "test.db")
    label = "Qwen2.5-32B AWQ (4-bit)"
    try:
        load_demo_dataset(store)
        before = store.get_summary(label)["structural_issues"]
        assert store.set_human_verdict(capture_id, label, "acceptable")
        after = store.get_summary(label)["structural_issues"]
        assert after == {**before, counter: before[counter] - 1}
        assert store.list_captures(label, failure_type=failure_type)["total"] == 0
        assert store.set_human_verdict(capture_id, label, None)
        assert store.get_summary(label)["structural_issues"] == before
    finally:
        store.close()


def test_human_regression_on_match_has_its_own_cluster(tmp_path):
    store = CaptureStore(tmp_path / "test.db")
    label = "Qwen2.5-32B AWQ (4-bit)"
    try:
        load_demo_dataset(store)
        assert store.set_human_verdict("demo_005", label, "regression")
        clusters = {c["type"]: c for c in store.get_summary(label)["failure_clusters"]}
        assert "match" not in clusters
        assert clusters["human_regression"]["sample_ids"] == ["demo_005"]
        rows = store.list_captures(label, failure_type="human_regression")["items"]
        assert [row["id"] for row in rows] == ["demo_005"]
        assert rows[0]["raw_diff_status"] == "match"
    finally:
        store.close()
