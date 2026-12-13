"""Focused unit tests for deterministic quantization-canary probes."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantserve.probes.coding_canary import _execute_code_isolated, extract_python_code
from quantserve.probes.custom import evaluate_custom_assertions
from quantserve.probes.long_context import build_haystack_prompt
from quantserve.probes.registry import resolve_probe_names


def test_resolve_probe_names():
    assert resolve_probe_names(["all"]) == ["tool_calling", "json_schema", "long_context", "coding_canary"]
    assert resolve_probe_names(["none"]) == []
    assert resolve_probe_names(["tool_calling,json_schema"]) == ["tool_calling", "json_schema"]
    with pytest.raises(ValueError, match="Unknown probe"):
        resolve_probe_names(["nonexistent_probe"])


def test_long_context_haystack_depth_and_needle():
    prompt_early = build_haystack_prompt(2048, 0.10, "QS-TEST-1111")
    prompt_late = build_haystack_prompt(2048, 0.90, "QS-TEST-9999")
    assert "QS-TEST-1111" in prompt_early
    assert "QS-TEST-9999" in prompt_late
    assert prompt_early.index("QS-TEST-1111") < len(prompt_early) * 0.35
    assert prompt_late.index("QS-TEST-9999") > len(prompt_late) * 0.65


def test_coding_canary_extract_and_isolated_execution_and_timeout():
    fenced = "Here is the code:\n```python\ndef add(a, b):\n    return a + b\n```\n"
    code = extract_python_code(fenced)
    ok, err = _execute_code_isolated(code, "assert add(2, 3) == 5")
    assert ok is True and err == ""

    bad_ok, bad_err = _execute_code_isolated("def add(a, b):\n    return a - b", "assert add(2, 3) == 5")
    assert bad_ok is False
    assert "AssertionError" in bad_err

    # Infinite loop must be killed cleanly by timeout
    t_ok, t_err = _execute_code_isolated("while True:\n    pass", "", timeout_s=0.3)
    assert t_ok is False
    assert "timed out" in t_err.lower()


def test_custom_probe_assertions():
    row = {
        "contains": ["SELECT", "accounts"],
        "not_contains": ["DROP"],
        "regex": r"WHERE\s+status\s*=",
    }
    assert evaluate_custom_assertions("SELECT COUNT(*) FROM accounts WHERE status = 'active'", row) is None
    assert evaluate_custom_assertions("DROP TABLE accounts;", row) is not None

    json_row = {"valid_json": True, "required_keys": ["service", "healthy"]}
    assert evaluate_custom_assertions(json.dumps({"service": "api", "healthy": True}), json_row) is None
    assert evaluate_custom_assertions(json.dumps({"service": "api"}), json_row) is not None
    assert evaluate_custom_assertions("not json", json_row) is not None


@pytest.mark.asyncio
async def test_coding_canary_uses_1024_tokens_and_labels_length_truncation():
    from quantserve.bench.client import ChatResponse
    from quantserve.probes.coding_canary import CodingCanaryProbe

    seen_max_tokens = []

    class FakeClient:
        async def chat_complete(self, **kwargs):
            seen_max_tokens.append(kwargs.get("max_tokens"))
            return ChatResponse(
                ok=True,
                content="def merge_intervals(intervals):\n    '''Long docstring...",
                finish_reason="length",
                latency_ms=50.0,
            )

    res = await CodingCanaryProbe().run(FakeClient(), model="qwen4-35b", tier="fast")
    assert all(m == 1024 for m in seen_max_tokens)
    assert res.passed_cases == 0
    assert all("Output truncated" in (c.failure_reason or "") and "finish_reason=length" in (c.failure_reason or "") for c in res.cases)
