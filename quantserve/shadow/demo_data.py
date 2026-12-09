"""Realistic 1-click Demo Dataset showing GPT-4o vs Qwen2.5-32B-FP8 & Qwen2.5-32B-AWQ."""
from __future__ import annotations

import json
from typing import Any, Dict, List

from quantserve.shadow.diff_engine import compare_outputs
from quantserve.shadow.store import CaptureStore


def _demo_scenarios() -> List[Dict[str, Any]]:
    invoice_tool = [
        {
            "type": "function",
            "function": {
                "name": "lookup_order",
                "description": "Retrieve order status by order ID.",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}, "include_items": {"type": "boolean"}},
                    "required": ["order_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "issue_refund",
                "description": "Issue a refund for an order in USD.",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}, "amount_usd": {"type": "number"}},
                    "required": ["order_id", "amount_usd"],
                },
            },
        },
    ]

    return [
        {
            "id": "demo_001",
            "messages": [
                {"role": "system", "content": "Return strict raw JSON with invoice_id, subtotal, discount, total, currency."},
                {"role": "user", "content": "Extract invoice #INV-9021: 3x Pro Seats @ $40, 10% promo discount, total $108 USD."},
            ],
            "primary_content": json.dumps({"invoice_id": "INV-9021", "subtotal": 120.0, "discount": 12.0, "total": 108.0, "currency": "USD"}),
            "fp8_content": json.dumps({"invoice_id": "INV-9021", "subtotal": 120.0, "discount": 12.0, "total": 108.0, "currency": "USD"}),
            "awq_content": json.dumps({"invoice_id": "INV-9021", "subtotal": 120.0, "total": 108.0, "currency": "USD"}),  # Dropped discount key!
            "p_ms": 940.0, "fp8_ms": 480.0, "awq_ms": 340.0,
            "p_tok": (420, 48), "c_tok": (420, 46),
        },
        {
            "id": "demo_002",
            "messages": [
                {"role": "system", "content": "Use tools to look up orders or process refunds."},
                {"role": "user", "content": "Can you check order ORD-77412 and include line items?"},
            ],
            "tools": invoice_tool,
            "primary_content": "",
            "primary_tool_calls": [{"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": json.dumps({"order_id": "ORD-77412", "include_items": True})}}],
            "fp8_content": "",
            "fp8_tool_calls": [{"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": json.dumps({"order_id": "ORD-77412", "include_items": True})}}],
            "awq_content": '<tool_call>{"name": "lookup_order", "arguments": {"order_id": "ORD-77412"}}</tool_call>',  # Raw markup leak!
            "awq_tool_calls": [],
            "p_ms": 780.0, "fp8_ms": 410.0, "awq_ms": 290.0,
            "p_tok": (380, 32), "c_tok": (380, 32),
        },
        {
            "id": "demo_003",
            "messages": [
                {"role": "system", "content": "Use tools carefully when users request billing actions."},
                {"role": "user", "content": "Please refund $49.50 for order ORD-55190."},
            ],
            "tools": invoice_tool,
            "primary_content": "",
            "primary_tool_calls": [{"id": "c2", "type": "function", "function": {"name": "issue_refund", "arguments": json.dumps({"order_id": "ORD-55190", "amount_usd": 49.5})}}],
            "fp8_content": "",
            "fp8_tool_calls": [{"id": "c2", "type": "function", "function": {"name": "issue_refund", "arguments": json.dumps({"order_id": "ORD-55190", "amount_usd": 49.5})}}],
            "awq_content": "",
            "awq_tool_calls": [{"id": "c2", "type": "function", "function": {"name": "issue_refund", "arguments": json.dumps({"order_id": "ORD-55190", "amount_usd": "$49.50"})}}],  # Type mismatch: str vs float!
            "p_ms": 820.0, "fp8_ms": 395.0, "awq_ms": 280.0,
            "p_tok": (360, 29), "c_tok": (360, 29),
        },
        {
            "id": "demo_004",
            "messages": [
                {"role": "system", "content": "Return raw JSON triage object with severity, owner_team, root_cause_hypothesis."},
                {"role": "user", "content": "Alert: Redis OOM evictions > 15k/s on session-cluster-prod causing 503 login spikes."},
            ],
            "primary_content": json.dumps({"severity": "sev1", "owner_team": "platform-infra", "root_cause_hypothesis": "Session TTL leak exhausting Redis maxmemory"}),
            "fp8_content": json.dumps({"severity": "sev1", "owner_team": "platform-infra", "root_cause_hypothesis": "Redis memory exhaustion causing session key eviction"}),
            "awq_content": '```json\n{"severity": "sev1", "owner_team": "platform-infra", "root_cause_hypothesis": "Redis OOM"}\n```',  # Markdown fence leak!
            "p_ms": 1120.0, "fp8_ms": 530.0, "awq_ms": 405.0,
            "p_tok": (510, 52), "c_tok": (510, 50),
        },
        {
            "id": "demo_005",
            "messages": [
                {"role": "system", "content": "Classify support ticket intent into raw JSON: {category, priority, requires_human}."},
                {"role": "user", "content": "We need a W-9 form and updated billing contact for our annual Enterprise invoice."},
            ],
            "primary_content": json.dumps({"category": "billing_admin", "priority": "medium", "requires_human": True}),
            "fp8_content": json.dumps({"category": "billing_admin", "priority": "medium", "requires_human": True}),
            "awq_content": json.dumps({"category": "billing_admin", "priority": "medium", "requires_human": True}),
            "p_ms": 690.0, "fp8_ms": 310.0, "awq_ms": 240.0,
            "p_tok": (290, 24), "c_tok": (290, 24),
        },
        {
            "id": "demo_006",
            "messages": [
                {"role": "system", "content": "Summarize the PR diff in 2 concise bullet points for a release changelog."},
                {"role": "user", "content": "Diff: Added connection pool keepalive and exponential backoff retry to webhook dispatcher."},
            ],
            "primary_content": "- Added HTTP connection pool keepalive to reduce webhook dispatch latency.\n- Implemented exponential backoff retries for transient delivery failures.",
            "fp8_content": "- Enabled connection pool keepalive for faster webhook delivery.\n- Added exponential backoff retry logic to handle transient webhook errors.",
            "awq_content": "- Added keepalive pooling for outbound webhooks.\n- Added exponential backoff retries on failed webhook deliveries.",
            "p_ms": 870.0, "fp8_ms": 420.0, "awq_ms": 310.0,
            "p_tok": (410, 44), "c_tok": (410, 42),
        },
        {
            "id": "demo_007",
            "messages": [
                {"role": "system", "content": "Extract structured SQL filter criteria as JSON: {table, filters, order_by, limit}."},
                {"role": "user", "content": "Show top 25 failed payments over $500 from last 7 days ordered by newest first."},
            ],
            "primary_content": json.dumps({"table": "payments", "filters": [{"col": "status", "op": "=", "val": "failed"}, {"col": "amount_usd", "op": ">", "val": 500}], "order_by": "created_at DESC", "limit": 25}),
            "fp8_content": json.dumps({"table": "payments", "filters": [{"col": "status", "op": "=", "val": "failed"}, {"col": "amount_usd", "op": ">", "val": 500}], "order_by": "created_at DESC", "limit": 25}),
            "awq_content": json.dumps({"table": "payments", "filters": [{"col": "status", "op": "=", "val": "failed"}], "order_by": "created_at DESC", "limit": 25}),
            "p_ms": 1050.0, "fp8_ms": 510.0, "awq_ms": 385.0,
            "p_tok": (480, 68), "c_tok": (480, 64),
        },
        {
            "id": "demo_008",
            "messages": [
                {"role": "system", "content": "Only call a tool when an action or order lookup is required."},
                {"role": "user", "content": "What is your standard refund window for annual plans?"},
            ],
            "tools": invoice_tool,
            "primary_content": "Annual plans are eligible for a full refund within 14 days of purchase or renewal.",
            "fp8_content": "You can request a full refund on annual plans within 14 days of billing.",
            "awq_content": "Annual plans qualify for a full refund within 14 days of purchase.",
            "p_ms": 620.0, "fp8_ms": 295.0, "awq_ms": 225.0,
            "p_tok": (340, 26), "c_tok": (340, 24),
        },
        {
            "id": "demo_009",
            "messages": [
                {"role": "system", "content": "Extract customer sentiment and tags as raw JSON: {sentiment, confidence, tags}."},
                {"role": "user", "content": "The new export API is super fast, though webhook docs were hard to find."},
            ],
            "primary_content": json.dumps({"sentiment": "positive_mixed", "confidence": 0.88, "tags": ["export_api", "performance", "docs"]}),
            "fp8_content": json.dumps({"sentiment": "mixed_positive", "confidence": 0.85, "tags": ["export_api", "speed", "documentation"]}),
            "awq_content": json.dumps({"sentiment": "positive", "confidence": "high", "tags": ["export_api", "docs"]}),  # Type mismatch: str vs float!
            "p_ms": 710.0, "fp8_ms": 340.0, "awq_ms": 260.0,
            "p_tok": (310, 36), "c_tok": (310, 34),
        },
        {
            "id": "demo_010",
            "messages": [
                {"role": "system", "content": "Return raw JSON Kubernetes resource patch: {cpu_limit, memory_limit, replicas}."},
                {"role": "user", "content": "Scale worker pool to 4 replicas with 2 CPU and 8Gi memory limit."},
            ],
            "primary_content": json.dumps({"cpu_limit": "2", "memory_limit": "8Gi", "replicas": 4}),
            "fp8_content": json.dumps({"cpu_limit": "2", "memory_limit": "8Gi", "replicas": 4}),
            "awq_content": json.dumps({"cpu_limit": "2", "memory_limit": "8Gi", "replicas": 4}),
            "p_ms": 660.0, "fp8_ms": 305.0, "awq_ms": 230.0,
            "p_tok": (280, 28), "c_tok": (280, 28),
        },
        {
            "id": "demo_011",
            "messages": [
                {"role": "system", "content": "Use lookup_order to answer order status questions."},
                {"role": "user", "content": "Where is my shipment for order ORD-10394?"},
            ],
            "tools": invoice_tool,
            "primary_content": "",
            "primary_tool_calls": [{"id": "c3", "type": "function", "function": {"name": "lookup_order", "arguments": json.dumps({"order_id": "ORD-10394", "include_items": False})}}],
            "fp8_content": "",
            "fp8_tool_calls": [{"id": "c3", "type": "function", "function": {"name": "lookup_order", "arguments": json.dumps({"order_id": "ORD-10394", "include_items": False})}}],
            "awq_content": "",
            "awq_tool_calls": [{"id": "c3", "type": "function", "function": {"name": "lookup_order", "arguments": json.dumps({"order_id": "ORD-10394", "include_items": False})}}],
            "p_ms": 740.0, "fp8_ms": 360.0, "awq_ms": 270.0,
            "p_tok": (350, 28), "c_tok": (350, 28),
        },
        {
            "id": "demo_012",
            "messages": [
                {"role": "system", "content": "Return raw JSON compliance check: {pii_found, fields, action}."},
                {"role": "user", "content": "Check payload: user_id=441, plan=starter, region=eu-west-1."},
            ],
            "primary_content": json.dumps({"pii_found": False, "fields": [], "action": "allow"}),
            "fp8_content": json.dumps({"pii_found": False, "fields": [], "action": "allow"}),
            "awq_content": json.dumps({"pii_found": False, "fields": [], "action": "allow"}),
            "p_ms": 610.0, "fp8_ms": 285.0, "awq_ms": 215.0,
            "p_tok": (275, 22), "c_tok": (275, 22),
        },
        {
            "id": "demo_013",
            "messages": [
                {"role": "system", "content": "Convert webhook event into raw JSON alert: {event, tenant_id, retryable, next_step}."},
                {"role": "user", "content": "Stripe payment_intent.payment_failed for tenant_882 (insufficient_funds)."},
            ],
            "primary_content": json.dumps({"event": "payment_failed", "tenant_id": "tenant_882", "retryable": True, "next_step": "send_dunning_email"}),
            "fp8_content": json.dumps({"event": "payment_failed", "tenant_id": "tenant_882", "retryable": True, "next_step": "notify_billing_owner"}),
            "awq_content": json.dumps({"event": "payment_failed", "tenant_id": "tenant_882", "retryable": True, "next_step": "send_dunning_email"}),
            "p_ms": 790.0, "fp8_ms": 380.0, "awq_ms": 295.0,
            "p_tok": (340, 38), "c_tok": (340, 38),
        },
        {
            "id": "demo_014",
            "messages": [
                {"role": "system", "content": "Generate a concise 1-sentence SQL optimization recommendation."},
                {"role": "user", "content": "Query filters orders by tenant_id and created_at DESC across 40M rows with sequential scan."},
            ],
            "primary_content": "Create a composite B-tree index on orders(tenant_id, created_at DESC) to turn the sequential scan into an index-only range scan.",
            "fp8_content": "Add a composite B-tree index on orders(tenant_id, created_at DESC) to eliminate the sequential scan and support ordered pagination.",
            "awq_content": "Add a composite index on orders(tenant_id, created_at DESC) to avoid full table scans.",
            "p_ms": 680.0, "fp8_ms": 325.0, "awq_ms": 245.0,
            "p_tok": (310, 32), "c_tok": (310, 30),
        },
        {
            "id": "demo_015",
            "messages": [
                {"role": "system", "content": "Return raw JSON feature flag rollout: {flag, percentage, target_tier}."},
                {"role": "user", "content": "Enable smart_routing for 25% of enterprise accounts."},
            ],
            "primary_content": json.dumps({"flag": "smart_routing", "percentage": 25, "target_tier": "enterprise"}),
            "fp8_content": json.dumps({"flag": "smart_routing", "percentage": 25, "target_tier": "enterprise"}),
            "awq_content": json.dumps({"flag": "smart_routing", "percentage": 25, "target_tier": "enterprise"}),
            "p_ms": 590.0, "fp8_ms": 270.0, "awq_ms": 205.0,
            "p_tok": (260, 22), "c_tok": (260, 22),
        },
        {
            "id": "demo_016",
            "messages": [
                {"role": "system", "content": "Extract contract renewal dates as raw JSON: {customer, renewal_date, auto_renew, arr_usd}."},
                {"role": "user", "content": "Acme Corp renews 2027-01-15 with auto-renew enabled at $24,000 ARR."},
            ],
            "primary_content": json.dumps({"customer": "Acme Corp", "renewal_date": "2027-01-15", "auto_renew": True, "arr_usd": 24000}),
            "fp8_content": json.dumps({"customer": "Acme Corp", "renewal_date": "2027-01-15", "auto_renew": True, "arr_usd": 24000}),
            "awq_content": json.dumps({"customer": "Acme Corp", "renewal_date": "2027-01-15", "auto_renew": True, "arr_usd": 24000}),
            "p_ms": 640.0, "fp8_ms": 1450.0, "awq_ms": 235.0,  # FP8 had 1 tail latency spike (>2x primary)
            "p_tok": (295, 30), "c_tok": (295, 30),
        },
    ]


def load_demo_dataset(store: CaptureStore) -> Dict[str, Any]:
    """Seed realistic GPT-4o vs Qwen2.5-32B-FP8 (93.8% parity) & AWQ (75% parity) shadow captures."""
    store.clear_captures(session_tag="demo")
    scenarios = _demo_scenarios()

    for sc in scenarios:
        p_in, p_out = sc["p_tok"]
        c_in, c_out = sc["c_tok"]
        # GPT-4o cost ($2.50/1M in, $10/1M out) vs Qwen2.5-32B hosted ($0.20/1M in, $0.60/1M out)
        p_cost = round((p_in * 2.50 + p_out * 10.0) / 1_000_000.0, 6)
        fp8_cost = round((c_in * 0.20 + c_out * 0.60) / 1_000_000.0, 6)
        awq_cost = round((c_in * 0.12 + c_out * 0.35) / 1_000_000.0, 6)

        cid = store.insert_capture(
            capture_id=sc["id"],
            session_tag="demo",
            primary_label="GPT-4o (Primary)",
            primary_url="https://api.openai.com/v1",
            primary_model="gpt-4o",
            messages=sc["messages"],
            tools=sc.get("tools"),
            temperature=0.0,
            primary_content=sc["primary_content"],
            primary_tool_calls=sc.get("primary_tool_calls"),
            primary_ttft_ms=round(sc["p_ms"] * 0.32, 1),
            primary_e2e_ms=sc["p_ms"],
            primary_prompt_tokens=p_in,
            primary_completion_tokens=p_out,
            primary_cost_usd=p_cost,
            streamed=True,
        )

        # Candidate 1: Qwen2.5-32B FP8 (high parity, ~92% cheaper)
        fp8_diff = compare_outputs(
            primary_content=sc["primary_content"],
            candidate_content=sc["fp8_content"],
            primary_tool_calls=sc.get("primary_tool_calls"),
            candidate_tool_calls=sc.get("fp8_tool_calls"),
            primary_e2e_ms=sc["p_ms"],
            candidate_e2e_ms=sc["fp8_ms"],
            tools_requested=bool(sc.get("tools")),
        )
        store.upsert_shadow_result(
            capture_id=cid,
            candidate_label="Qwen2.5-32B FP8",
            candidate_url="http://127.0.0.1:8000/v1",
            candidate_model="Qwen/Qwen2.5-32B-Instruct-FP8",
            content=sc["fp8_content"],
            tool_calls=sc.get("fp8_tool_calls"),
            ttft_ms=round(sc["fp8_ms"] * 0.28, 1),
            e2e_ms=sc["fp8_ms"],
            prompt_tokens=c_in,
            completion_tokens=c_out,
            cost_usd=fp8_cost,
            diff_status=fp8_diff.status,
            failure_type=fp8_diff.failure_type,
            similarity_score=fp8_diff.similarity_score,
            diff_details=fp8_diff.to_dict(),
        )

        # Candidate 2: Qwen2.5-32B AWQ (4-bit — catches real JSON/tool regressions!)
        awq_diff = compare_outputs(
            primary_content=sc["primary_content"],
            candidate_content=sc["awq_content"],
            primary_tool_calls=sc.get("primary_tool_calls"),
            candidate_tool_calls=sc.get("awq_tool_calls"),
            primary_e2e_ms=sc["p_ms"],
            candidate_e2e_ms=sc["awq_ms"],
            tools_requested=bool(sc.get("tools")),
        )
        store.upsert_shadow_result(
            capture_id=cid,
            candidate_label="Qwen2.5-32B AWQ (4-bit)",
            candidate_url="http://127.0.0.1:8001/v1",
            candidate_model="Qwen/Qwen2.5-32B-Instruct-AWQ",
            content=sc["awq_content"],
            tool_calls=sc.get("awq_tool_calls"),
            ttft_ms=round(sc["awq_ms"] * 0.25, 1),
            e2e_ms=sc["awq_ms"],
            prompt_tokens=c_in,
            completion_tokens=c_out,
            cost_usd=awq_cost,
            diff_status=awq_diff.status,
            failure_type=awq_diff.failure_type,
            similarity_score=awq_diff.similarity_score,
            diff_details=awq_diff.to_dict(),
        )

    return {"loaded_captures": len(scenarios), "candidates": ["Qwen2.5-32B FP8", "Qwen2.5-32B AWQ (4-bit)"]}
