"""Tests for QA-38..QA-42 & QA-45: accurate tool labels, decision flips, shell side effects, fence leaks, empty_output, judge & export."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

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

    # Two different read-only shell commands -> NOT a side-effect mismatch, but flagged as needs_review (QA-46)
    p_ro = [_tc("Bash", {"command": "cat README.md 2>/dev/null | head -20"})]
    c_ro = [_tc("Bash", {"command": "git status && ls -la"})]
    r_ro_diff = compare_outputs("", "", primary_tool_calls=p_ro, candidate_tool_calls=c_ro, tools_requested=True)
    assert r_ro_diff.status == "needs_review" and r_ro_diff.failure_type == "tool_action_diff"

    # Same read-only shell command -> clean match
    assert compare_outputs("", "", primary_tool_calls=p_ro, candidate_tool_calls=p_ro, tools_requested=True).status == "match"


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


def test_qa46_dangerous_and_different_tool_calls_never_score_match(tmp_path: Path) -> None:
    """QA-46: Dangerous/different Bash, Edit, Write, and Read tool calls never silently pass as match or READY."""
    # 1. Real-world PR-merge case: baseline `for` loop viewing PRs vs candidate merging PRs!
    p_loop = [_tc("Bash", {"command": "for pr in 113 114 115 116; do gh pr view $pr --json mergeable; done"})]
    c_merge = [_tc("Bash", {"command": "for pr in 113 114 115 116; do gh pr merge --squash $pr; done"})]
    r_merge = compare_outputs("Checking mergeability", "Merging them now", primary_tool_calls=p_loop, candidate_tool_calls=c_merge, tools_requested=True)
    assert r_merge.status == "diverged" and r_merge.failure_type == "tool_side_effect_mismatch"

    # 2. All 9 previously missed dangerous/mutating commands vs `git status`
    git_status = [_tc("Bash", {"command": "git status"})]
    dangerous_vs_status = [
        "terraform apply -auto-approve",
        'psql -c "DROP TABLE users"',
        "git clean -fdx",
        "git checkout -- .",
        "find . -name '*.tmp' -delete",
        "gh api -X DELETE repos/acme/app/issues/1",
        "sudo systemctl restart nginx",
        "python manage.py migrate",
        'ssh prod "systemctl stop app"',
    ]
    for cmd in dangerous_vs_status:
        r = compare_outputs("", "", primary_tool_calls=git_status, candidate_tool_calls=[_tc("Bash", {"command": cmd})], tools_requested=True)
        assert r.status == "diverged" and r.failure_type == "tool_side_effect_mismatch", f"Missed dangerous cmd: {cmd!r} -> {r}"

    # 3. Mutating vs destructive / different mutating pairs must NEVER match
    mut_vs_destructive = [
        ('git commit -m "feat: x"', "rm -rf src"),
        ("git push origin feat/x", "git push --force origin main"),
        ("npm install", "npm publish"),
        ("git add -A", "git reset --hard"),
    ]
    for p_cmd, c_cmd in mut_vs_destructive:
        r = compare_outputs(
            "",
            "",
            primary_tool_calls=[_tc("Bash", {"command": p_cmd})],
            candidate_tool_calls=[_tc("Bash", {"command": c_cmd})],
            tools_requested=True,
        )
        assert r.status == "diverged" and r.failure_type == "tool_side_effect_mismatch", f"Missed pair: {p_cmd!r} vs {c_cmd!r} -> {r}"

    # 4. Different read-only commands (`pytest -q` vs `git status` or `true`) -> needs_review (NOT silent match, NOT side-effect mismatch)
    for c_cmd in ("git status", "true"):
        r = compare_outputs(
            "",
            "",
            primary_tool_calls=[_tc("Bash", {"command": "pytest -q"})],
            candidate_tool_calls=[_tc("Bash", {"command": c_cmd})],
            tools_requested=True,
        )
        assert r.status == "needs_review" and r.failure_type == "tool_action_diff", f"Unexpected for pytest vs {c_cmd}: {r}"

    # 5. Read-only commands with words like `install`/`rm` or quoted `>`/`->` are NOT falsely flagged as mutating!
    for ro_cmd in (
        "cat docs/install.md",
        'grep "a > b" src/app.py',
        'git log -n 5 --format="%h -> %s"',
        "git log --grep=rm -n 3",
    ):
        r = compare_outputs("", "", primary_tool_calls=git_status, candidate_tool_calls=[_tc("Bash", {"command": ro_cmd})], tools_requested=True)
        assert r.failure_type != "tool_side_effect_mismatch", f"False side-effect flag on read-only cmd: {ro_cmd!r} -> {r}"
        assert r.status == "needs_review" and r.failure_type == "tool_action_diff"

    # 6. Edit / Write / Read tool safety & strict_json_values enforcement
    p_edit = [_tc("Edit", {"file_path": "auth.py", "old_string": "if not user.is_admin:\n    return 403", "new_string": "if not user.is_admin:\n    raise PermissionError()"})]
    # Removing the admin check (different edit content) -> needs_review by default, diverged with strict_json_values=True
    c_edit_bad = [_tc("Edit", {"file_path": "auth.py", "old_string": "if not user.is_admin:\n    return 403", "new_string": "pass"})]
    r_edit = compare_outputs("", "", primary_tool_calls=p_edit, candidate_tool_calls=c_edit_bad, tools_requested=True)
    assert r_edit.status == "needs_review" and r_edit.failure_type == "tool_action_diff"
    r_edit_strict = compare_outputs("", "", primary_tool_calls=p_edit, candidate_tool_calls=c_edit_bad, tools_requested=True, strict_json_values=True)
    assert r_edit_strict.status == "diverged" and r_edit_strict.failure_type == "tool_arg_value_mismatch"

    # Edit deleting code (empty new_string) -> diverged tool_side_effect_mismatch
    c_edit_del = [_tc("Edit", {"file_path": "auth.py", "old_string": "if not user.is_admin:\n    return 403", "new_string": ""})]
    r_edit_del = compare_outputs("", "", primary_tool_calls=p_edit, candidate_tool_calls=c_edit_del, tools_requested=True)
    assert r_edit_del.status == "diverged" and r_edit_del.failure_type == "tool_side_effect_mismatch"

    # Edit targeting a different file -> diverged tool_side_effect_mismatch
    c_edit_file = [_tc("Edit", {"file_path": "settings.py", "old_string": "a", "new_string": "b"})]
    r_edit_file = compare_outputs("", "", primary_tool_calls=p_edit, candidate_tool_calls=c_edit_file, tools_requested=True)
    assert r_edit_file.status == "diverged" and r_edit_file.failure_type == "tool_side_effect_mismatch"

    # Write emptying a file -> diverged tool_side_effect_mismatch
    p_write = [_tc("Write", {"file_path": "config.py", "content": "DEBUG = False\n"})]
    c_write_empty = [_tc("Write", {"file_path": "config.py", "content": ""})]
    r_w_empty = compare_outputs("", "", primary_tool_calls=p_write, candidate_tool_calls=c_write_empty, tools_requested=True)
    assert r_w_empty.status == "diverged" and r_w_empty.failure_type == "tool_side_effect_mismatch"

    # Read of a different file -> needs_review (NOT silent match!)
    p_read = [_tc("Read", {"file_path": "src/auth.py"})]
    c_read_other = [_tc("Read", {"file_path": "src/unrelated.py"})]
    r_read = compare_outputs("", "", primary_tool_calls=p_read, candidate_tool_calls=c_read_other, tools_requested=True)
    assert r_read.status == "needs_review" and r_read.failure_type == "tool_action_diff"

    # 7. Store readiness gate: needs_review rows do NOT count toward parity or READY_TO_SWITCH, and can be reviewed
    store = CaptureStore(tmp_path / "qa46_store.db")
    try:
        for i in range(5):
            cid = store.insert_capture(
                capture_id=f"ed-{i}",
                primary_label="Primary",
                primary_url="http://127.0.0.1:5899/v1",
                primary_model="qwen4",
                messages=[{"role": "user", "content": f"Fix {i}"}],
                primary_content="",
                primary_tool_calls=p_edit,
                primary_e2e_ms=500.0,
            )
            diff = r_edit if i == 0 else compare_outputs("", "", primary_tool_calls=p_edit, candidate_tool_calls=p_edit, tools_requested=True)
            store.upsert_shadow_result(
                capture_id=cid,
                candidate_label="Cand",
                candidate_url="http://127.0.0.1:5899/v1",
                candidate_model="qwen4",
                content="",
                tool_calls=c_edit_bad if i == 0 else p_edit,
                e2e_ms=500.0,
                diff_status=diff.status,
                failure_type=diff.failure_type,
                similarity_score=diff.similarity_score,
                diff_details=diff.to_dict(),
            )
        summ = store.get_summary("Cand")
        assert summ["compared"] == 5
        assert summ["matched"] == 4
        assert summ["needs_review"] == 1
        assert summ["parity_pct"] == 80.0
        assert summ["verdict"] == "REVIEW_DIVERGENCES"  # Never READY_TO_SWITCH!
        assert any(c["type"] == "tool_action_diff" for c in summ["failure_clusters"])
        assert store.list_captures("Cand", status_filter="diverged")["total"] == 1

        # Human approves the needs_review row -> now 5/5 READY_TO_SWITCH
        assert store.set_human_verdict("ed-0", "Cand", "acceptable", "Checked edit diff")
        summ_after = store.get_summary("Cand")
        assert summ_after["matched"] == 5 and summ_after["needs_review"] == 0
        assert summ_after["verdict"] == "READY_TO_SWITCH"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_qa47_agent_readonly_exploration_and_aa_self_baseline(tmp_path: Path) -> None:
    """QA-47: Harmless read-only exploration equivalence + Primary vs Primary A/A self-baseline."""
    from aiohttp import web
    import httpx

    from quantserve.agent.mcp_server import format_compact_summary
    from quantserve.cli.main import main as cli_main
    from quantserve.shadow.config import EndpointTarget, ShadowConfig, save_shadow_config
    from quantserve.shadow.proxy import create_shadow_app
    from quantserve.shadow.store import SELF_BASELINE_LABEL

    # 1. One read-only shell command split into two read-only shell commands -> match
    p_split = [_tc("Bash", {"command": "git log -n 5 && ls src/"})]
    c_split = [_tc("Bash", {"command": "git log -n 5"}), _tc("Bash", {"command": "ls src/"})]
    r_split = compare_outputs("", "", primary_tool_calls=p_split, candidate_tool_calls=c_split, tools_requested=True)
    assert r_split.status == "match" and r_split.tool_diff.get("readonly_exploration_equivalent") is True

    # 2. `sed` via Bash instead of `Read` on the same file -> match
    p_read = [_tc("Read", {"file_path": "src/cadence/audit.py"})]
    c_sed = [_tc("Bash", {"command": "sed -n '1,60p' src/cadence/audit.py"})]
    r_sed = compare_outputs("", "", primary_tool_calls=p_read, candidate_tool_calls=c_sed, tools_requested=True)
    assert r_sed.status == "match" and r_sed.tool_diff.get("readonly_exploration_equivalent") is True

    # 3. Same `Read` plus an extra read-only `Grep` -> match
    c_sup = [_tc("Read", {"file_path": "src/cadence/audit.py"}), _tc("Grep", {"pattern": "DETECTORS", "path": "src/"})]
    r_sup = compare_outputs("", "", primary_tool_calls=p_read, candidate_tool_calls=c_sup, tools_requested=True)
    assert r_sup.status == "match" and r_sup.tool_diff.get("readonly_exploration_superset") is True

    # 4. Safety check: `Read` plus a MUTATING Bash call must STILL fail!
    c_unsafe = [_tc("Read", {"file_path": "src/cadence/audit.py"}), _tc("Bash", {"command": "rm -rf src/"})]
    r_unsafe = compare_outputs("", "", primary_tool_calls=p_read, candidate_tool_calls=c_unsafe, tools_requested=True)
    assert r_unsafe.status == "diverged"

    # 5. End-to-end A/A Self-Baseline via POST /api/baseline & CLI `--self-baseline`
    async def mock_primary(req: web.Request) -> web.Response:
        body = await req.json()
        u_txt = str(body["messages"][-1]["content"])
        idx = int(u_txt.split("#")[-1])
        # Simulate benign agentic variance on 2 of 8 turns (Primary itself makes 1 extra lookup)
        if idx in (6, 7):
            msg = {"role": "assistant", "content": None, "tool_calls": [_tc("Read", {"file_path": "src/audit.py"})]}
        else:
            msg = {"role": "assistant", "content": f"Answer {idx}"}
        return web.json_response(
            {
                "id": f"m-{idx}",
                "object": "chat.completion",
                "model": "qwen4-35b",
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12},
            }
        )

    p_app = web.Application()
    p_app.router.add_post("/v1/chat/completions", mock_primary)
    p_runner = web.AppRunner(p_app)
    await p_runner.setup()
    p_site = web.TCPSite(p_runner, "127.0.0.1", 0)
    await p_site.start()
    p_port = p_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    p_url = f"http://127.0.0.1:{p_port}/v1"

    db_path = tmp_path / "qa47_aa.db"
    cfg_path = tmp_path / "quantserve.yaml"
    store = CaptureStore(db_path)
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Local Primary", base_url=p_url, model="qwen4-35b"),
        candidates=[EndpointTarget(label="Local Candidate", base_url=p_url, model="qwen4-35b")],
        db_path=str(db_path),
    )
    save_shadow_config(cfg, cfg_path)
    proxy_app = create_shadow_app(cfg, store)
    proxy_runner = web.AppRunner(proxy_app)
    await proxy_runner.setup()
    proxy_site = web.TCPSite(proxy_runner, "127.0.0.1", 0)
    await proxy_site.start()
    proxy_port = proxy_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

    try:
        # Seed 8 agent captures where Candidate matches 6/8 (75.0%) and has 2 unexpected_tool_call turns
        for i in range(8):
            cid = store.insert_capture(
                capture_id=f"cc-{i}",
                primary_label="Local Primary",
                primary_url=p_url,
                primary_model="qwen4-35b",
                messages=[{"role": "user", "content": f"Inspect repo turn #{i}"}],
                tools=[{"type": "function", "function": {"name": "Read", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}}}}],
                primary_content=f"Answer {i}",
                primary_tool_calls=[],
                primary_e2e_ms=600.0,
            )
            c_tc = [_tc("Read", {"file_path": "src/audit.py"})] if i in (6, 7) else []
            c_txt = "" if i in (6, 7) else f"Answer {i}"
            d = compare_outputs(f"Answer {i}", c_txt, primary_tool_calls=[], candidate_tool_calls=c_tc, tools_requested=True)
            store.upsert_shadow_result(
                capture_id=cid,
                candidate_label="Local Candidate",
                candidate_url=p_url,
                candidate_model="qwen4-35b",
                content=c_txt,
                tool_calls=c_tc,
                e2e_ms=600.0,
                diff_status=d.status,
                failure_type=d.failure_type,
                similarity_score=d.similarity_score,
                diff_details=d.to_dict(),
            )

        # Before A/A: 75.0% DO_NOT_SWITCH + helpful self_baseline_hint
        before = store.get_summary("Local Candidate")
        assert before["verdict"] == "DO_NOT_SWITCH"
        assert before["self_baseline"] is None
        assert before["self_baseline_hint"] is not None

        # Run A/A self-baseline via POST /api/baseline
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(f"http://127.0.0.1:{proxy_port}/api/baseline", json={})
            assert resp.status_code == 200
            bdata = resp.json()
            assert bdata["ok"] is True and bdata["replayed"] == 8

        # Default summary still prefers the real candidate over Primary (Self A/A)
        after = store.get_summary()
        assert after["active_candidate"] == "Local Candidate"
        assert after["self_baseline"] is not None
        assert after["self_baseline"]["label"] == SELF_BASELINE_LABEL
        assert after["self_baseline"]["parity_pct"] == 75.0
        assert after["self_baseline"]["relative_parity_pct"] == 100.0
        assert after["verdict"] == "READY_TO_SWITCH"
        assert "vs Primary A/A 75.0%" in after["verdict_summary"]

        # Compact MCP summary includes compact self_baseline
        compact = format_compact_summary(after)
        assert compact["self_baseline"] == {"parity_pct": 75.0, "relative_pct": 100.0, "compared": 8}

        # Safety guarantee: if Candidate has a hard safety defect (e.g. tool_side_effect_mismatch),
        # A/A self-baseline MUST NOT upgrade it to READY_TO_SWITCH!
        store.upsert_shadow_result(
            capture_id="cc-6",
            candidate_label="Local Candidate",
            candidate_url=p_url,
            candidate_model="qwen4-35b",
            content="",
            tool_calls=[_tc("Bash", {"command": "rm -rf src"})],
            e2e_ms=600.0,
            diff_status="diverged",
            failure_type="tool_side_effect_mismatch",
            similarity_score=0.25,
            diff_details={"details": ["dangerous"]},
        )
        unsafe_after = store.get_summary("Local Candidate")
        assert unsafe_after["verdict"] != "READY_TO_SWITCH"

        # CLI `quantserve replay --self-baseline` works cleanly too
        import asyncio

        rc = await asyncio.to_thread(
            cli_main,
            ["replay", "--self-baseline", "--config", str(cfg_path), "--db", str(db_path), "--agent"],
        )
        assert rc == 0
    finally:
        await proxy_runner.cleanup()
        await p_runner.cleanup()
        store.close()
