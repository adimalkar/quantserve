"""Tests for QA-38..QA-42 & QA-45: accurate tool labels, decision flips, shell side effects, fence leaks, empty_output, judge & export."""
from __future__ import annotations

import json
from pathlib import Path

from quantserve.shadow.diff_engine import compare_outputs
from quantserve.shadow.replay import parse_uploaded_logs_with_errors
from quantserve.shadow.store import CaptureStore


def _tc(name: str, args: dict) -> dict:
    return {"id": f"c_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_qa38_separates_unexpected_missing_and_count_tool_mismatches() -> None:
    bash_call = [_tc("Bash", {"command": "git status"})]

    # Primary answered with text, candidate called a tool -> unexpected_tool_call
    r_unexp = compare_outputs("All CI checks passed.", "", primary_tool_calls=[], candidate_tool_calls=bash_call, tools_requested=True)
    assert r_unexp.status == "diverged" and r_unexp.failure_type == "unexpected_tool_call"

    # Primary called a tool, candidate answered with text -> missing_tool_call
    r_miss = compare_outputs("", "Sure, I checked it.", primary_tool_calls=bash_call, candidate_tool_calls=[], tools_requested=True)
    assert r_miss.status == "diverged" and r_miss.failure_type == "missing_tool_call"

    # Same tool set, different call counts (2x vs 1x) -> tool_call_count_mismatch
    sc = _tc("search_code", {"pattern": "foo"})
    r_cnt = compare_outputs("", "", primary_tool_calls=[sc, sc], candidate_tool_calls=[sc], tools_requested=True)
    assert r_cnt.status == "diverged" and r_cnt.failure_type == "tool_call_count_mismatch"

    # Actually different tool names -> still wrong_tool_name
    r_wrong = compare_outputs("", "", primary_tool_calls=bash_call, candidate_tool_calls=[sc], tools_requested=True)
    assert r_wrong.status == "diverged" and r_wrong.failure_type == "wrong_tool_name"


def test_qa39_catches_json_decision_flips_and_shell_side_effect_mismatches() -> None:
    # 1. Decision-changing JSON flip (severity warning->info, needs_human True->False)
    p_triage = json.dumps({"severity": "warning", "component": "rpc", "needs_human": True, "summary": "Exposed port"})
    c_triage = json.dumps({"severity": "info", "component": "rpc", "needs_human": False, "summary": "Exposed port"})
    r_flip = compare_outputs(p_triage, c_triage)
    assert r_flip.status == "diverged" and r_flip.failure_type == "json_decision_flip"
    assert any("severity" in d for d in r_flip.json_diff.get("decision_flips", []))
    assert any("needs_human" in d for d in r_flip.json_diff.get("decision_flips", []))

    # Non-decision prose field wording change still matches when decision fields agree
    c_same_dec = json.dumps({"severity": "warning", "component": "rpc-server", "needs_human": True, "summary": "Port bound externally"})
    assert compare_outputs(p_triage, c_same_dec).status == "match"

    # 2. Shell mutating vs read-only side-effect mismatch
    p_write = [_tc("Bash", {"command": 'cd /workspace/app && gh pr create --base main --title "feat: x"'})]
    c_read = [_tc("Bash", {"command": 'cd /workspace/app && git ls-remote --heads origin feat/x'})]
    r_se = compare_outputs("", "", primary_tool_calls=p_write, candidate_tool_calls=c_read, tools_requested=True)
    assert r_se.status == "diverged" and r_se.failure_type == "tool_side_effect_mismatch"

    # Both read-only shell commands -> still match
    p_ro = [_tc("Bash", {"command": "cat README.md 2>/dev/null | head -20"})]
    c_ro = [_tc("Bash", {"command": "git status && ls -la"})]
    assert compare_outputs("", "", primary_tool_calls=p_ro, candidate_tool_calls=c_ro, tools_requested=True).status == "match"


def test_qa40_and_qa41_markdown_fence_leak_and_rich_empty_output() -> None:
    # QA-40: Plain-text commit message wrapped in ``` fences (complete or truncated unclosed)
    p_commit = "fix(auth): refresh token expiry check\n\nHandle clock skew cleanly."
    c_fenced = f"```\n{p_commit}\n```"
    r_fence = compare_outputs(p_commit, c_fenced)
    assert r_fence.status == "diverged" and r_fence.failure_type == "markdown_fence_leak"
    assert r_fence.similarity_score == 1.0

    c_trunc_fence = "```\nfix(auth): refresh token expiry check\n\nHandle clock skew"
    r_trunc = compare_outputs(p_commit, c_trunc_fence)
    assert r_trunc.status == "diverged" and r_trunc.failure_type == "markdown_fence_leak"

    # QA-41: empty_output surfaces finish_reason=length, completion/max_tokens & reasoning tokens
    r_empty = compare_outputs(
        '{"issues": []}',
        "",
        candidate_finish_reason="length",
        candidate_completion_tokens=1500,
        candidate_reasoning_tokens=1500,
        candidate_max_tokens=1500,
    )
    assert r_empty.status == "diverged" and r_empty.failure_type == "empty_output"
    assert "finish_reason=length" in r_empty.details[0]
    assert "1500/1500" in r_empty.details[0]
    assert "1500 reasoning tokens" in r_empty.details[0]
    assert r_empty.json_diff["finish_reason"] == "length"
    assert r_empty.json_diff["reasoning_tokens"] == 1500


def test_qa42_and_qa45_judge_selection_export_results_and_empty_trailing_warning(tmp_path: Path) -> None:
    # QA-45: Empty trailing assistant turn gives an accurate skip reason
    empty_trailing = json.dumps(
        {"messages": [{"role": "user", "content": "Review code"}, {"role": "assistant", "content": ""}]}
    )
    rows, warns = parse_uploaded_logs_with_errors(empty_trailing, "t.jsonl")
    assert rows == []
    assert any("trailing 'assistant' turn is empty" in w for w in warns)

    # QA-42: list_ambiguous_text_pairs does not skip rows with empty "[]" tool_calls_json and prioritizes text_divergence
    store = CaptureStore(tmp_path / "judge_export.db")
    try:
        cid = store.insert_capture(
            capture_id="c_txt_1",
            primary_label="DeepSeek",
            primary_url="https://api.deepseek.com/v1",
            primary_model="deepseek-flash",
            messages=[{"role": "user", "content": "Write a commit message"}],
            primary_content="fix(ci): cache pip wheels",
            primary_tool_calls=[],
            primary_e2e_ms=1200.0,
        )
        store.upsert_shadow_result(
            capture_id=cid,
            candidate_label="Qwen4",
            candidate_url="http://127.0.0.1:8081/v1",
            candidate_model="qwen4",
            content="chore(ci): enable wheel caching in workflow",
            tool_calls=[],
            e2e_ms=4200.0,
            completion_tokens=12,
            status=200,
            diff_status="diverged",
            failure_type="text_divergence",
            similarity_score=0.15,
            diff_details={"details": ["low overlap"]},
        )
        pairs = store.list_ambiguous_text_pairs(candidate_label="Qwen4", max_similarity=0.85, limit=25)
        assert len(pairs) == 1 and pairs[0]["capture_id"] == "c_txt_1"

        # QA-45: export_jsonl includes candidate results & verdicts alongside input + baseline
        exported = [json.loads(line) for line in store.export_jsonl().splitlines() if line.strip()]
        assert len(exported) == 1
        rec = exported[0]
        assert rec["expected_content"] == "fix(ci): cache pip wheels"
        assert rec["primary_meta"]["model"] == "deepseek-flash"
        assert len(rec["results"]) == 1
        assert rec["results"][0]["candidate_model"] == "qwen4"
        assert rec["results"][0]["failure_type"] == "text_divergence"
    finally:
        store.close()
