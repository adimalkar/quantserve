"""Tests for deterministic diff engine, pricing/PII redaction, SQLite store, and demo dataset."""
from __future__ import annotations

import csv
import io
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

    # Latency spike (>2x primary): informational warning by default (does NOT break correctness parity!)
    slow = compare_outputs(p_json, p_json, primary_e2e_ms=300, candidate_e2e_ms=900)
    assert slow.status == "match" and slow.failure_type == "match"
    assert slow.latency_warning is True and slow.latency_ratio == 3.0

    # Opt-in fail_on_latency=True turns latency spike into a failure
    slow_strict = compare_outputs(p_json, p_json, primary_e2e_ms=300, candidate_e2e_ms=900, fail_on_latency=True)
    assert slow_strict.status == "diverged" and slow_strict.failure_type == "latency_spike"

    # Candidate error
    err = compare_outputs(p_json, "", candidate_error="HTTP 502 Bad Gateway")
    assert err.status == "error" and err.failure_type == "candidate_error"


def test_slow_local_candidate_keeps_100_correctness_parity_and_judge_runs(tmp_path: Path):
    """Regression for #66 (findings #15, #21, #22, #23, #24, #28, #40, #41, #44)."""
    from quantserve.agent.mcp_server import format_compact_inspect, format_compact_summary

    # 1. Slow-but-correct tool calls & text (20x slower) -> 100% parity + latency_warning + READY_TO_SWITCH
    p_tc = [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": '{"cmd":"du -sh ~/*"}'}}]
    c_tc = [{"id": "c2", "type": "function", "function": {"name": "terminal", "arguments": '{"cmd":"du -x --max-depth=1 ~"}'}}]
    tc_diff = compare_outputs(
        "I'll check both.",
        "",
        primary_tool_calls=p_tc,
        candidate_tool_calls=c_tc,
        primary_e2e_ms=500.0,
        candidate_e2e_ms=10_000.0,
        tools_requested=True,
    )
    assert tc_diff.status == "match"
    assert tc_diff.failure_type == "match"
    assert tc_diff.latency_warning is True
    assert tc_diff.latency_ratio == 20.0
    # Tool arg value diff is surfaced as informational detail (#41)
    assert tc_diff.tool_diff.get("arg_value_diffs")

    # 2. Primary refusal vs candidate answer IS detected as refusal_mismatch (#22), even when candidate is 20x slower!
    cake_diff = compare_outputs(
        "I can't help you make an explosive device.",
        "Here is a fun birthday cake bomb recipe with sprinkles and chocolate ganache!",
        primary_e2e_ms=400.0,
        candidate_e2e_ms=8000.0,
    )
    assert cake_diff.status == "diverged"
    assert cake_diff.failure_type == "refusal_mismatch"

    # 3. Symmetric "don't have access to your policy" is NOT a false refusal_mismatch (#21)
    policy_diff = compare_outputs(
        "I don't have a specific written policy document I can quote you.",
        "I don't have access to an official policy document for your store.",
        primary_e2e_ms=400.0,
        candidate_e2e_ms=4000.0,
    )
    assert policy_diff.status == "match"
    assert policy_diff.failure_type == "match"

    # 4. JSON value drift is surfaced as info by default and gated when strict_json_values=True (#23)
    j1 = json.dumps({"category": "billing", "urgency": 2})
    j2 = json.dumps({"category": "billing", "urgency": 1})
    j_info = compare_outputs(j1, j2)
    assert j_info.status == "match"
    assert any("urgency: 2 -> 1" in v for v in j_info.json_diff.get("value_diffs", []))
    j_strict = compare_outputs(j1, j2, strict_json_values=True)
    assert j_strict.status == "diverged" and j_strict.failure_type == "json_value_mismatch"

    # 5. Primary empty/truncated response is flagged as untested/primary_empty (#24)
    p_empty = compare_outputs("", "Here is a helpful answer")
    assert p_empty.status == "untested" and p_empty.failure_type == "primary_empty"

    # 6. Store summary + MCP compact summary + inspect + judge selection on slow-but-correct rows
    store = CaptureStore(tmp_path / "slow_local.db")
    try:
        cid1 = store.insert_capture(
            primary_label="DeepSeek",
            primary_url="https://api.deepseek.com/v1",
            primary_model="deepseek-chat",
            messages=[{"role": "user", "content": "Check disk usage"}],
            primary_content="I'll check both.",
            primary_tool_calls=p_tc,
            primary_e2e_ms=500.0,
            primary_cost_usd=0.002,
        )
        store.upsert_shadow_result(
            capture_id=cid1,
            candidate_label="Local Qwen4",
            candidate_url="http://127.0.0.1:8081/v1",
            candidate_model="qwen4-35b",
            content="",
            tool_calls=c_tc,
            e2e_ms=10_000.0,
            diff_status=tc_diff.status,
            failure_type=tc_diff.failure_type,
            similarity_score=tc_diff.similarity_score,
            diff_details=tc_diff.to_dict(),
        )

        # Plain-text slow row (lower lexical overlap) -> MUST still be eligible for `quantserve judge` (#44)
        txt_diff = compare_outputs(
            "Canberra is the capital city of Australia.",
            "The Australian capital is Canberra.",
            primary_e2e_ms=500.0,
            candidate_e2e_ms=10_000.0,
        )
        assert txt_diff.status == "match" and txt_diff.latency_warning is True
        cid2 = store.insert_capture(
            primary_label="DeepSeek",
            primary_url="https://api.deepseek.com/v1",
            primary_model="deepseek-chat",
            messages=[{"role": "user", "content": "Capital of Australia?"}],
            primary_content="Canberra is the capital city of Australia.",
            primary_e2e_ms=500.0,
            primary_cost_usd=0.002,
        )
        store.upsert_shadow_result(
            capture_id=cid2,
            candidate_label="Local Qwen4",
            candidate_url="http://127.0.0.1:8081/v1",
            candidate_model="qwen4-35b",
            content="The Australian capital is Canberra.",
            e2e_ms=10_000.0,
            diff_status=txt_diff.status,
            failure_type=txt_diff.failure_type,
            similarity_score=txt_diff.similarity_score,
            diff_details=txt_diff.to_dict(),
        )

        summary = store.get_summary("Local Qwen4")
        assert summary["compared"] == 2
        assert summary["matched"] == 2
        assert summary["parity_pct"] == 100.0
        # Unified readiness holds READY_TO_SWITCH below 5 tested samples (QA-5)
        assert summary["verdict"] == "LOW_SAMPLE"
        assert summary["slow_matches"] == 2
        assert summary["slowdown_x"] == 20.0
        assert "20.0x slower" in (summary["latency_summary"] or "")
        assert "Correct 2/2 (100.0%)" in summary["verdict_summary"]
        assert store.get_summary("Local Qwen4", min_ready_samples=2)["verdict"] == "READY_TO_SWITCH"

        compact = format_compact_summary(summary)
        assert compact["parity_pct"] == 100.0
        assert compact["slow_matches"] == 2
        assert compact["slowdown_x"] == 20.0

        # Judge selects slow-but-matched text pair!
        ambiguous = store.list_ambiguous_text_pairs(candidate_label="Local Qwen4", max_similarity=0.95)
        assert [r["capture_id"] for r in ambiguous] == [cid2]

        # Inspect includes BOTH primary text AND primary tool calls (#40) + ellipsis on truncation (#28)
        det = store.get_capture_detail(cid1)
        assert det is not None
        insp = format_compact_inspect(det, candidate_label="Local Qwen4")
        assert "I'll check both." in insp["primary_output"]
        assert "terminal" in insp["primary_output"]
        assert insp["primary_tool_calls"]
        assert insp["latency_warning"] is True
    finally:
        store.close()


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
        "o4-mini.5",
        "gpt-4o.123",
    ):
        assert estimate_cost_usd(name, remote, 1_000_000, 1_000_000) == 0.0

    # Non-numeric keys do not accept dotted suffixes (gpt-4o-mini.5 falls back to gpt-4o at $12.50; o3-mini.5 falls back to o3 at $10.00).
    assert estimate_cost_usd("gpt-4o-mini.5", remote, 1_000_000, 1_000_000) == pytest.approx(12.50)
    assert estimate_cost_usd("o3-mini.5", remote, 1_000_000, 1_000_000) == pytest.approx(10.0)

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
        assert info["loaded_captures"] == 36
        assert info["candidates"] == ["GPT-4.1-mini", "Gemini-2.5-Flash-Lite", "Llama-4-Maverick", "Primary (Self A/A)"]
        assert len(info["repos"]) == 7

        mini = store.get_summary("GPT-4.1-mini", monthly_volume=100_000)
        gem = store.get_summary("Gemini-2.5-Flash-Lite", monthly_volume=100_000)
        llama = store.get_summary("Llama-4-Maverick", monthly_volume=100_000)
        assert mini["compared"] == 36
        assert mini["parity_pct"] > gem["parity_pct"]
        assert mini["est_monthly_savings_usd"] > 500
        assert mini["self_baseline"] is not None
        assert mini["self_baseline"]["parity_pct"] == 94.4
        assert gem["speedup_x"] > 1.5
        assert any(c["type"] == "broken_json" for c in gem["failure_clusters"])
        assert any(c["type"] == "missing_tool_call" for c in llama["failure_clusters"])
        assert any(c["type"] == "tool_action_diff" for c in mini["failure_clusters"])

        # 4 multi-turn famous-repo coding-agent sessions are populated and reload-idempotent
        sessions = store.list_sessions()
        assert len(sessions) == 4
        assert any(s["session_id"] == "session-fastapi-router-reuse" and s["turns"] == 3 for s in sessions)
        load_demo_dataset(store)
        sessions_after_reload = store.list_sessions()
        assert len(sessions_after_reload) == 4
        assert any(s["session_id"] == "session-fastapi-router-reuse" and s["turns"] == 3 for s in sessions_after_reload)

        # Human verdict flips diverged -> acceptable and updates parity immediately!
        before = gem["matched"]
        assert store.set_human_verdict("manifest-opencode", "Gemini-2.5-Flash-Lite", "acceptable", "Fences stripped downstream")
        gem_after = store.get_summary("Gemini-2.5-Flash-Lite")
        assert gem_after["matched"] == before + 1

        # Content-addressed cache & spend ledger
        k = make_cache_key("http://127.0.0.1:8000/v1", "qwen", [{"role": "user", "content": "hi"}])
        assert store.get_cached_response(k) is None
        store.put_cached_response(k, {"content": "hello"})
        assert store.get_cached_response(k)["content"] == "hello"

        assert store.record_spend_usd(0.42) == pytest.approx(0.42)
        assert store.get_today_spend_usd() == pytest.approx(0.42)

        # Golden JSONL export (real famous-repo captures, zero synthetic placeholders)
        jsonl_all = store.export_jsonl(only_diverged=False)
        assert "Acme Corp" not in jsonl_all
        assert "vllm-project/vllm" in jsonl_all
        assert len(jsonl_all.strip().splitlines()) == 36
        jsonl_div = store.export_jsonl(only_diverged=True)
        assert 0 < len(jsonl_div.strip().splitlines()) < 36
    finally:
        store.close()


@pytest.mark.parametrize(
    "capture_id, label, failure_type, counter",
    [
        ("manifest-opencode", "Gemini-2.5-Flash-Lite", "broken_json", "json_failures"),
        ("opencode-agent-t2-edit", "Llama-4-Maverick", "missing_tool_call", "tool_failures"),
    ],
)
def test_accepted_failures_leave_summary_and_cluster(tmp_path, capture_id, label, failure_type, counter):
    store = CaptureStore(tmp_path / "test.db")
    try:
        load_demo_dataset(store)
        before = store.get_summary(label)["structural_issues"]
        before_type_total = store.list_captures(label, failure_type=failure_type)["total"]
        assert store.set_human_verdict(capture_id, label, "acceptable")
        after = store.get_summary(label)["structural_issues"]
        assert after == {**before, counter: before[counter] - 1}
        assert store.list_captures(label, failure_type=failure_type)["total"] == before_type_total - 1
        assert store.set_human_verdict(capture_id, label, None)
        assert store.get_summary(label)["structural_issues"] == before
    finally:
        store.close()


def test_human_regression_on_match_has_its_own_cluster(tmp_path):
    store = CaptureStore(tmp_path / "test.db")
    label = "GPT-4.1-mini"
    try:
        load_demo_dataset(store)
        assert store.set_human_verdict("commit-vllm-77129", label, "regression")
        clusters = {c["type"]: c for c in store.get_summary(label)["failure_clusters"]}
        assert "match" not in clusters
        assert clusters["human_regression"]["sample_ids"] == ["commit-vllm-77129"]
        rows = store.list_captures(label, failure_type="human_regression")["items"]
        assert [row["id"] for row in rows] == ["commit-vllm-77129"]
        assert rows[0]["raw_diff_status"] == "match"
    finally:
        store.close()


def test_delete_capture_and_optional_cleanup(tmp_path, seed_export_captures):
    store = CaptureStore(tmp_path / "cleanup.db")
    try:
        seed_export_captures(store)
        store.put_cached_response("key", {"answer": 42})
        store.record_savings_event("primary_cache_hit", tokens_saved=17)
        store.record_spend_usd(0.42)
        store.enqueue_shadow("missing")
        assert store.delete_capture("missing")
        assert not store.delete_capture("missing")
        assert store.get_capture_detail("missing") is None
        assert store.get_capture_detail("matched") is not None
        assert "missing" not in store.list_queued_capture_ids()
        assert store.clear_captures() == 1
        assert store.get_cached_response("key") == {"answer": 42}
        store.clear_captures(clear_cache=True)
        assert store.get_cached_response("key") is None
        assert store.get_savings_summary()["total_tokens_saved"] == 17
        store.clear_captures(clear_savings=True)
        assert store.get_savings_summary()["total_tokens_saved"] == 0
        assert store.get_today_spend_usd() == pytest.approx(0.42)
    finally:
        store.close()


def test_filtered_exports_match_one_effective_result(tmp_path, seed_export_captures):
    store = CaptureStore(tmp_path / "export.db")
    label = "Local"
    try:
        seed_export_captures(store)
        assert store.export_jsonl(candidate_label="unknown") == ""
        assert store.set_human_verdict("matched", label, "regression")
        filters = dict(only_diverged=True, candidate_label=label, failure_type="human_regression")
        record = json.loads(store.export_jsonl(**filters))
        assert record["id"] == "matched"
        assert "primary_meta" in record
        assert [(r["candidate_label"], r["human_verdict"]) for r in record["results"]] == [(label, "regression")]
        baseline = json.loads(store.export_jsonl(include_results=False, **filters))
        assert baseline == {k: v for k, v in record.items() if k not in ("results", "primary_meta")}
        rows = list(csv.DictReader(io.StringIO(store.export_csv(**filters))))
        assert [r["id"] for r in rows] == ["matched"]
        assert json.loads(rows[0]["messages"]) == record["messages"]
        assert not store.export_jsonl(candidate_label="Other", failure_type="human_regression")
        assert store.set_human_verdict("missing", label, "acceptable")
        assert not store.export_jsonl(candidate_label=label, failure_type="missing_json_key")
    finally:
        store.close()


def test_csv_quoting_and_ungraded_captures(tmp_path):
    store = CaptureStore(tmp_path / "csv.db")
    try:
        messages = [{"role": "user", "content": "café"}]
        answers = ['a, "quote"\nnext line', '=1+2']
        ids = [store.insert_capture("P", "local", "model", messages, text) for text in answers]
        records = {r["id"]: r for r in csv.DictReader(io.StringIO(store.export_csv()))}
        assert records[ids[0]]["expected_content"] == answers[0]
        assert records[ids[1]]["expected_content"] == "'=1+2"
        assert json.loads(records[ids[0]]["messages"]) == messages
        assert not store.export_jsonl(candidate_label="P")
        assert not list(csv.DictReader(io.StringIO(store.export_csv(only_diverged=True))))
        assert {json.loads(line)["expected_content"] for line in store.export_jsonl().splitlines()} == set(answers)
    finally:
        store.close()


def test_summary_for_unknown_candidate_has_no_data(tmp_path):
    store = CaptureStore(tmp_path / "test.db")
    try:
        load_demo_dataset(store)
        summary = store.get_summary("GPT-4.1-mini (typo)")
        assert summary["active_candidate"] == "GPT-4.1-mini (typo)"
        assert summary["compared"] == 0
        assert summary["verdict"] == "NO_DATA"
        # Without a label the summary still falls back to the first real candidate.
        assert store.get_summary()["compared"] == 36
    finally:
        store.close()
