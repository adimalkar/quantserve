"""Tests for Feature 2: Deterministic Verified Workflow Split core fingerprinting & SQLite breakdown."""
from __future__ import annotations

from pathlib import Path

import pytest

from quantserve.shadow.demo_data import load_demo_dataset
from quantserve.shadow.store import CaptureStore
from quantserve.shadow.workflow_split import fingerprint_workflow


def test_workflow_fingerprinting_deterministic_and_phase_aware() -> None:
    # 1. Dynamic timestamps, UUIDs, repo paths, and numbers normalize to the exact same workflow_id
    fp1 = fingerprint_workflow(
        [
            {"role": "system", "content": "You are a coding agent inside /workspace/vllm (vllm-project/vllm) at 2026-12-24T12:00:00Z req 550e8400-e29b-41d4-a716-446655440000."},
            {"role": "user", "content": "Inspect cache.py"},
        ],
        tools=[
            {"type": "function", "function": {"name": "Bash"}},
            {"type": "function", "function": {"name": "Read"}},
        ],
    )
    fp2 = fingerprint_workflow(
        [
            {"role": "system", "content": "You are a coding agent inside /workspace/fastapi (fastapi/fastapi) at 2026-12-25T09:15:30Z req 11111111-2222-3333-4444-555555555555."},
            {"role": "user", "content": "Inspect routing.py"},
        ],
        tools=[
            {"type": "function", "function": {"name": "Read"}},
            {"type": "function", "function": {"name": "Bash"}},
        ],
    )
    assert fp1.workflow_id == fp2.workflow_id
    assert fp1.phase == "initial"
    assert fp1.tool_count == 2

    # 2. Agent turn phases separate initial vs post_read vs post_edit cleanly
    fp_post_read = fingerprint_workflow(
        [
            {"role": "system", "content": "You are a coding agent inside /workspace/vllm (vllm-project/vllm)."},
            {"role": "user", "content": "Fix bug"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "Read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "code"},
        ],
        tools=[
            {"type": "function", "function": {"name": "Read"}},
            {"type": "function", "function": {"name": "Bash"}},
        ],
    )
    fp_post_edit = fingerprint_workflow(
        [
            {"role": "system", "content": "You are a coding agent inside /workspace/vllm (vllm-project/vllm)."},
            {"role": "user", "content": "Fix bug"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "Edit", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "ok"},
        ],
        tools=[
            {"type": "function", "function": {"name": "Read"}},
            {"type": "function", "function": {"name": "Bash"}},
        ],
    )
    assert fp_post_read.phase == "post_read"
    assert fp_post_edit.phase == "post_edit"
    assert len({fp1.workflow_id, fp_post_read.workflow_id, fp_post_edit.workflow_id}) == 3

    # 3. Output contract separates json_object vs raw_json
    sys_json = [{"role": "system", "content": "Extract manifest metadata as strict JSON only."}, {"role": "user", "content": "pyproject"}]
    fp_jobj = fingerprint_workflow(sys_json, extra_params={"response_format": {"type": "json_object"}})
    fp_raw = fingerprint_workflow(sys_json, extra_params={})
    assert fp_jobj.contract == "json_object"
    assert fp_raw.contract == "raw_json"
    assert fp_jobj.workflow_id != fp_raw.workflow_id


def test_workflow_breakdown_on_famous_oss_demo(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path / "demo_wf.db")
    try:
        load_demo_dataset(store)
        wb = store.get_workflow_breakdown(candidate_label="GPT-4.1-mini", monthly_volume=100_000)
        assert wb["total_workflows"] == 8
        assert wb["ready_count"] == 4
        assert wb["ready_traffic_pct"] == pytest.approx(47.2, abs=0.5)
        assert wb["ready_monthly_savings_usd"] > 250.0

        ready_wfs = [w for w in wb["workflows"] if w["status"] == "ready"]
        assert all(w["parity_pct"] == 100.0 and w["compared"] >= 4 for w in ready_wfs)

        # Filtering captures by workflow_id returns only that workflow's captures
        target_wf = ready_wfs[0]
        filtered = store.list_captures(candidate_label="GPT-4.1-mini", workflow_id=target_wf["workflow_id"])
        assert filtered["total"] == target_wf["total_requests"]
        assert all(item["workflow_id"] == target_wf["workflow_id"] for item in filtered["items"])
    finally:
        store.close()
