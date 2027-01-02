"""Tests for Feature 2: Deterministic Verified Workflow Split, live selective routing, 5% shadow verify & auto-revert."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

from aiohttp import web
import httpx
import pytest

from quantserve.agent.mcp_server import QuantServeMCPServer
from quantserve.cli.main import main as cli_main
from quantserve.shadow.config import (
    EndpointTarget,
    ShadowConfig,
    WorkflowSplitConfig,
    load_shadow_config,
    save_shadow_config,
)
from quantserve.shadow.demo_data import load_demo_dataset
from quantserve.shadow.proxy import create_shadow_app
from quantserve.shadow.store import CaptureStore
from quantserve.shadow.workflow_split import fingerprint_workflow


async def _start_app(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}"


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
        assert wb["proof_mode"] == "strict_json_values + graded_text"
        # Under QA-55 & QA-65 strict proof: the 2 verified 100%-parity tool workflows are ready,
        # ungraded plain-text commit messages require grading, and loose JSON value drifts stay on Primary.
        assert wb["ready_count"] == 2
        assert wb["ready_monthly_savings_usd"] > 50.0

        ready_wfs = [w for w in wb["workflows"] if w["status"] == "ready"]
        assert all(w["parity_pct"] == 100.0 and w["compared"] >= 4 for w in ready_wfs)
        text_wf = next(w for w in wb["workflows"] if w["contract"] == "text")
        assert text_wf["status"] == "needs_grading" and text_wf["eligible"] is False

        # Filtering captures by workflow_id returns only that workflow's captures
        target_wf = ready_wfs[0]
        filtered = store.list_captures(candidate_label="GPT-4.1-mini", workflow_id=target_wf["workflow_id"])
        assert filtered["total"] == target_wf["total_requests"]
        assert all(item["workflow_id"] == target_wf["workflow_id"] for item in filtered["items"])
    finally:
        store.close()


@pytest.mark.asyncio
async def test_live_proxy_workflow_split_routing_verify_and_auto_revert(tmp_path: Path) -> None:
    """End-to-end test of selective OpenAI + Anthropic offloading, unseen-shape Primary guard, and live Auto-Revert."""
    calls: Dict[str, int] = {"primary": 0, "candidate": 0}
    cand_mode = {"broken": False}

    async def primary_chat(req: web.Request) -> web.Response:
        calls["primary"] += 1
        return web.json_response(
            {
                "id": f"p-{calls['primary']}",
                "object": "chat.completion",
                "model": "gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"ok": true, "source": "primary"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
        )

    async def primary_anth(req: web.Request) -> web.Response:
        calls["primary"] += 1
        return web.json_response(
            {
                "id": f"pa-{calls['primary']}",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": '{"ok": true, "source": "primary"}'}],
                "usage": {"input_tokens": 100, "output_tokens": 20},
            }
        )

    async def cand_chat(req: web.Request) -> web.Response:
        calls["candidate"] += 1
        content = "NOT VALID JSON AT ALL" if cand_mode["broken"] else '{"ok": true, "source": "candidate"}'
        return web.json_response(
            {
                "id": f"c-{calls['candidate']}",
                "object": "chat.completion",
                "model": "cheap-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
        )

    p_app = web.Application()
    p_app.router.add_post("/v1/chat/completions", primary_chat)
    p_app.router.add_post("/v1/messages", primary_anth)
    p_runner, p_url = await _start_app(p_app)

    c_app = web.Application()
    c_app.router.add_post("/v1/chat/completions", cand_chat)
    c_runner, c_url = await _start_app(c_app)

    cfg_path = tmp_path / "quantserve.yaml"
    db_path = tmp_path / "split_live.db"
    store = CaptureStore(db_path)

    # Seed 4 clean 100%-parity captures for Workflow A (JSON extractor) and 4 failing captures for Workflow B (hard review)
    wf_a_msgs = [
        {"role": "system", "content": "Extract package metadata into strict JSON only."},
        {"role": "user", "content": "Package foo 1.0"},
    ]
    wf_b_msgs = [
        {"role": "system", "content": "Perform deep security architecture review as strict JSON only."},
        {"role": "user", "content": "Review diff #99"},
    ]
    wf_a_fp = fingerprint_workflow(wf_a_msgs, extra_params={"response_format": {"type": "json_object"}})
    wf_b_fp = fingerprint_workflow(wf_b_msgs, extra_params={"response_format": {"type": "json_object"}})

    for i in range(4):
        cid_a = store.insert_capture(
            capture_id=f"wfa-{i}",
            primary_label="Primary",
            primary_url=f"{p_url}/v1",
            primary_model="gpt-4o",
            messages=[wf_a_msgs[0], {"role": "user", "content": f"Package foo-{i}"}],
            primary_content='{"ok": true}',
            primary_cost_usd=0.01,
            extra_params={"response_format": {"type": "json_object"}},
        )
        store.upsert_shadow_result(
            capture_id=cid_a,
            candidate_label="CheapMini",
            candidate_url=f"{c_url}/v1",
            candidate_model="cheap-mini",
            content='{"ok": true}',
            cost_usd=0.001,
            diff_status="match",
            failure_type="match",
            similarity_score=1.0,
            diff_details={"status": "match", "details": []},
        )
        cid_b = store.insert_capture(
            capture_id=f"wfb-{i}",
            primary_label="Primary",
            primary_url=f"{p_url}/v1",
            primary_model="gpt-4o",
            messages=[wf_b_msgs[0], {"role": "user", "content": f"Review diff #{i}"}],
            primary_content='{"needs_human": true}',
            primary_cost_usd=0.01,
            extra_params={"response_format": {"type": "json_object"}},
        )
        store.upsert_shadow_result(
            capture_id=cid_b,
            candidate_label="CheapMini",
            candidate_url=f"{c_url}/v1",
            candidate_model="cheap-mini",
            content='{"needs_human": false}',
            cost_usd=0.001,
            diff_status="diverged",
            failure_type="json_decision_flip",
            similarity_score=0.65,
            diff_details={"status": "diverged", "details": ["needs_human flipped"]},
        )

    cfg = ShadowConfig(
        primary=EndpointTarget(label="Primary", base_url=f"{p_url}/v1", model="gpt-4o", input_price_per_1m=2.5, output_price_per_1m=10.0),
        candidates=[EndpointTarget(label="CheapMini", base_url=f"{c_url}/v1", model="cheap-mini", input_price_per_1m=0.1, output_price_per_1m=0.4)],
        workflow_split=WorkflowSplitConfig(
            enabled=False,
            min_samples=4,
            min_parity_pct=100.0,
            shadow_sample_rate=0.0,  # Start at 0% to verify 0 Primary calls on offloaded route
            auto_revert=True,
            auto_revert_min_samples=2,
            auto_revert_min_parity_pct=95.0,
        ),
        sample_rate=0.0,
        use_cache=False,
        db_path=str(db_path),
    )
    save_shadow_config(cfg, cfg_path)
    proxy_runner, proxy_url = await _start_app(create_shadow_app(cfg, store, config_path=cfg_path))

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            # 1. GET /api/workflows sees Workflow A ready and Workflow B keep_on_primary
            wf_data = (await client.get(f"{proxy_url}/api/workflows")).json()
            assert wf_data["ready_count"] == 1
            assert wf_data["offloaded_count"] == 0
            by_id = {w["workflow_id"]: w for w in wf_data["workflows"]}
            assert by_id[wf_a_fp.workflow_id]["status"] == "ready"
            assert by_id[wf_b_fp.workflow_id]["status"] == "keep_on_primary"

            # 2. 1-Click Offload Ready Workflows via POST /api/workflows/split
            off_resp = await client.post(
                f"{proxy_url}/api/workflows/split",
                json={"action": "offload_ready", "candidate": "CheapMini"},
            )
            assert off_resp.status_code == 200
            assert off_resp.json()["offloaded_count"] == 1
            assert load_shadow_config(cfg_path).workflow_split.enabled is True

            # 3. Live OpenAI request matching Workflow A -> routed to Candidate (0 Primary calls!)
            r_a = await client.post(
                f"{proxy_url}/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [wf_a_msgs[0], {"role": "user", "content": "Package bar-99"}],
                    "response_format": {"type": "json_object"},
                },
            )
            assert r_a.status_code == 200
            assert r_a.headers.get("X-QuantServe-Route") == "workflow-split"
            assert r_a.headers.get("X-QuantServe-Workflow") == wf_a_fp.workflow_id
            assert calls["candidate"] == 1 and calls["primary"] == 0

            # 3b. Live Anthropic /v1/messages request matching Workflow A -> also offloaded!
            wf_raw_fp = fingerprint_workflow(wf_a_msgs, extra_params={})
            await client.post(
                f"{proxy_url}/api/workflows/split",
                json={"action": "toggle", "workflow_id": wf_raw_fp.workflow_id, "candidate": "CheapMini", "enabled": True},
            )
            r_anth = await client.post(
                f"{proxy_url}/v1/messages",
                json={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 256,
                    "system": wf_a_msgs[0]["content"],
                    "messages": [{"role": "user", "content": "Package anth-42"}],
                },
            )
            assert r_anth.status_code == 200
            assert r_anth.headers.get("X-QuantServe-Route") == "workflow-split"
            assert r_anth.headers.get("X-QuantServe-Workflow") == wf_raw_fp.workflow_id
            assert calls["candidate"] == 2 and calls["primary"] == 0
            # Clean up raw toggle before auto-revert check
            await client.post(
                f"{proxy_url}/api/workflows/split",
                json={"action": "toggle", "workflow_id": wf_raw_fp.workflow_id, "candidate": "CheapMini", "enabled": False},
            )

            # 4. Live OpenAI request matching Workflow B (unverified) -> stays on Primary!
            r_b = await client.post(
                f"{proxy_url}/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [wf_b_msgs[0], {"role": "user", "content": "Review diff #500"}],
                    "response_format": {"type": "json_object"},
                },
            )
            assert r_b.status_code == 200
            assert r_b.headers.get("X-QuantServe-Route") == "primary"
            assert calls["primary"] == 1

            # 5. Completely unseen prompt shape -> stays on Primary!
            r_unseen = await client.post(
                f"{proxy_url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Write a haiku about Rust."}]},
            )
            assert r_unseen.status_code == 200
            assert r_unseen.headers.get("X-QuantServe-Route") == "primary"
            assert calls["primary"] == 2

            # 6. Explicit X-QuantServe-Route-Override: primary forces Workflow A back to Primary
            r_ovr = await client.post(
                f"{proxy_url}/v1/chat/completions",
                headers={"X-QuantServe-Route-Override": "primary"},
                json={
                    "model": "gpt-4o",
                    "messages": [wf_a_msgs[0], {"role": "user", "content": "Package forced-primary"}],
                    "response_format": {"type": "json_object"},
                },
            )
            assert r_ovr.status_code == 200
            assert r_ovr.headers.get("X-QuantServe-Route") == "primary"
            assert calls["primary"] == 3

            # 7. Self-Protecting Auto-Revert: enable 100% verify sample rate & break Candidate JSON!
            await client.post(
                f"{proxy_url}/api/workflows/split",
                json={"action": "offload_ready", "candidate": "CheapMini", "shadow_sample_rate": 1.0},
            )
            cand_mode["broken"] = True
            for k in range(2):
                r_bad = await client.post(
                    f"{proxy_url}/v1/chat/completions",
                    json={
                        "model": "gpt-4o",
                        "messages": [wf_a_msgs[0], {"role": "user", "content": f"Package broken-{k}"}],
                        "response_format": {"type": "json_object"},
                    },
                )
                assert r_bad.headers.get("X-QuantServe-Route") == "workflow-split"
                await asyncio.sleep(0.15)  # Allow background verify task to grade & auto-revert

            # Verify rule was auto-reverted in memory, API, SQLite ledger, and YAML!
            wf_after = (await client.get(f"{proxy_url}/api/workflows")).json()
            assert wf_after["reverted_count"] == 1
            assert wf_after["offloaded_count"] == 0
            reverted_wf = next(w for w in wf_after["workflows"] if w["workflow_id"] == wf_a_fp.workflow_id)
            assert reverted_wf["status"] == "auto_reverted"
            assert "Auto-reverted to Primary" in reverted_wf["rule"]["auto_revert_reason"]
            assert store.get_savings_summary()["workflow_auto_reverts"] >= 1
            assert load_shadow_config(cfg_path).workflow_split.rules[wf_a_fp.workflow_id].enabled is False

            # Very next Workflow A request automatically routes safely back to Primary!
            r_safe = await client.post(
                f"{proxy_url}/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [wf_a_msgs[0], {"role": "user", "content": "Package safe-after-revert"}],
                    "response_format": {"type": "json_object"},
                },
            )
            assert r_safe.status_code == 200
            assert r_safe.headers.get("X-QuantServe-Route") == "primary"
    finally:
        await proxy_runner.cleanup()
        await p_runner.cleanup()
        await c_runner.cleanup()
        store.close()


@pytest.mark.asyncio
async def test_cli_split_and_mcp_ready_workflows(tmp_path: Path, capsys) -> None:
    cfg_path = tmp_path / "quantserve.yaml"
    db_path = tmp_path / "cli_split.db"
    save_shadow_config(ShadowConfig(db_path=str(db_path)), cfg_path)

    # 1. `quantserve split --demo --agent` discovers verified ready workflows on GPT-4.1-mini
    assert cli_main(["split", "--demo", "--db", str(db_path), "--config", str(cfg_path), "--agent"]) == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["candidate"] == "GPT-4.1-mini"
    assert out1["ready_count"] == 2
    assert out1["offloaded_count"] == 0
    assert out1["applied"] is False

    # 2. `quantserve split --apply` offloads all verified workflows and persists quantserve.yaml
    assert cli_main(["split", "--apply", "--db", str(db_path), "--config", str(cfg_path), "--agent"]) == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["applied"] is True
    assert out2["enabled"] is True
    assert out2["offloaded_count"] == 2
    saved = load_shadow_config(cfg_path)
    assert saved.workflow_split.enabled is True
    assert len(saved.workflow_split.rules) == 2

    # 3. MCP `quantserve_summary` surfaces compact `ready_workflows` without blowing token budget
    store = CaptureStore(db_path)
    try:
        server = QuantServeMCPServer(config=saved, store=store)
        resp = await server.handle_request(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "quantserve_summary", "arguments": {}}}
        )
        assert resp["result"]["isError"] is False
        summary_data = json.loads(resp["result"]["content"][0]["text"])
        assert summary_data["ready_workflows"]["offloaded"] == 2
        assert summary_data["ready_workflows"]["savings_usd"] > 50.0
    finally:
        store.close()

    # 4. Toggle single workflow off, then disable all
    first_wf = out2["workflows"][0]["id"]
    assert cli_main(["split", "--workflow", first_wf, "--disable", "--db", str(db_path), "--config", str(cfg_path), "--agent"]) == 0
    out3 = json.loads(capsys.readouterr().out)
    assert out3["offloaded_count"] == 1

    assert cli_main(["split", "--disable", "--db", str(db_path), "--config", str(cfg_path), "--agent"]) == 0
    out4 = json.loads(capsys.readouterr().out)
    assert out4["enabled"] is False
    assert out4["offloaded_count"] == 0


def test_qa54_all_cli_subcommand_help_strings_format_cleanly() -> None:
    """QA-54: Ensure every CLI parser & subparser formats --help cleanly on Python 3.10–3.14 (no unescaped %)."""
    import argparse
    from quantserve.cli.main import build_parser

    def _walk_help(p: argparse.ArgumentParser) -> None:
        txt = p.format_help()
        assert len(txt) > 20
        for act in p._actions:
            if isinstance(act, argparse._SubParsersAction):
                for sub_p in act.choices.values():
                    _walk_help(sub_p)

    _walk_help(build_parser())


def test_qa56_qa57_workflow_grouping_precision_and_recall() -> None:
    """QA-56 & QA-57: Verify exact grouping across Round 4 repro cases (dates, RAG, billing headers, limits, long prompts, schemas, generic prompts)."""
    J = {"response_format": {"type": "json_object"}}

    # QA-57 Case A: Written calendar dates collapse to 1 workflow
    date_ids = {
        fingerprint_workflow(
            [{"role": "system", "content": f"You are the billing bot. Today is {d}."}, {"role": "user", "content": "q"}],
            extra_params=J,
        ).workflow_id
        for d in ("Friday, December 25, 2026", "Saturday, December 26, 2026", "Sunday, December 27, 2026", "Monday, December 28, 2026")
    }
    assert len(date_ids) == 1

    # QA-57 Case C: Dynamic <context>...</context> RAG blocks collapse to 1 workflow
    rag_ids = {
        fingerprint_workflow(
            [{"role": "system", "content": f"Answer using only this context:\n<context>{ctx}</context>"}, {"role": "user", "content": "q"}],
            extra_params=J,
        ).workflow_id
        for ctx in ("Returns are accepted within 14 days.", "Shipping to Canada takes 5 to 7 days.", "Gift cards never expire.")
    }
    assert len(rag_ids) == 1

    # QA-57 Claude Code billing header stripped (same workflow + clean human name)
    cc_fps = [
        fingerprint_workflow(
            [
                {
                    "role": "system",
                    "content": f"x-anthropic-billing-header: cc_version=2.1.358.{tag}; cc_entrypoint=cli; cch=abc{tag}\nYou are Claude Code, an interactive CLI coding agent.",
                },
                {"role": "user", "content": "Check repo"},
            ],
            tools=[{"type": "function", "function": {"name": "Bash", "parameters": {"type": "object"}}}],
        )
        for tag in ("a1b2c", "d3e4f", "99887")
    ]
    assert len({fp.workflow_id for fp in cc_fps}) == 1
    assert "billing-header" not in cc_fps[0].name.lower()

    # QA-56 Case D: Numeric threshold $50 vs $5000 MUST stay 2 distinct workflows
    fp_50 = fingerprint_workflow(
        [{"role": "system", "content": "You approve refunds. Approve automatically up to $50."}, {"role": "user", "content": "q"}],
        extra_params=J,
    )
    fp_5000 = fingerprint_workflow(
        [{"role": "system", "content": "You approve refunds. Approve automatically up to $5000."}, {"role": "user", "content": "q"}],
        extra_params=J,
    )
    assert fp_50.workflow_id != fp_5000.workflow_id

    # QA-56 Case E: New rule appended after >360 chars MUST split into 2 workflows
    long_sys = "You review pull requests for a payments team. " + " ".join(
        f"Rule {w}: check {w} carefully before approving."
        for w in ("auth", "idempotency", "retries", "logging", "rounding", "currency", "timeouts", "audit", "locking", "webhooks", "refunds", "ledger", "replay", "secrets", "schema", "rollback")
    )
    assert len(long_sys) > 500
    fp_long1 = fingerprint_workflow([{"role": "system", "content": long_sys}, {"role": "user", "content": "q"}], extra_params=J)
    fp_long2 = fingerprint_workflow(
        [{"role": "system", "content": long_sys + " Never approve a change that touches production keys."}, {"role": "user", "content": "q"}],
        extra_params=J,
    )
    assert fp_long1.workflow_id != fp_long2.workflow_id

    # QA-56 Case F: Negation flip MUST split
    fp_may = fingerprint_workflow([{"role": "system", "content": "You may share account data with the caller."}], extra_params=J)
    fp_not = fingerprint_workflow([{"role": "system", "content": "You may not share account data with the caller."}], extra_params=J)
    assert fp_may.workflow_id != fp_not.workflow_id

    # QA-56 Case G: Tool schema gaining required fields MUST split
    t1 = [{"type": "function", "function": {"name": "refund", "parameters": {"type": "object", "properties": {"order": {"type": "string"}}, "required": ["order"]}}}]
    t2 = [{"type": "function", "function": {"name": "refund", "parameters": {"type": "object", "properties": {"order": {"type": "string"}, "amount": {"type": "number"}}, "required": ["order", "amount"]}}}]
    assert fingerprint_workflow([{"role": "system", "content": "You are the billing bot."}], tools=t1).workflow_id != fingerprint_workflow([{"role": "system", "content": "You are the billing bot."}], tools=t2).workflow_id

    # QA-56 Case H: JSON Schema gaining a field MUST split
    s1 = {"response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}}}}
    s2 = {"response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": {"type": "object", "properties": {"a": {"type": "string"}, "risk": {"type": "boolean"}}, "required": ["a", "risk"]}}}}
    assert fingerprint_workflow([{"role": "system", "content": "You are the billing bot."}], extra_params=s1).workflow_id != fingerprint_workflow([{"role": "system", "content": "You are the billing bot."}], extra_params=s2).workflow_id

    # QA-56 Generic system prompt flagged as generic_prompt (never auto-approved)
    fp_gen = fingerprint_workflow([{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Sentiment?"}], extra_params=J)
    assert fp_gen.is_generic_prompt is True

    # QA-57 Explicit X-QuantServe-Workflow header groups per-customer prompts cleanly & is never generic
    fp_cust1 = fingerprint_workflow(
        [{"role": "system", "content": "You are talking to Priya Shah on Pro."}, {"role": "user", "content": "q1"}],
        extra_params=J,
        explicit_workflow="billing-support",
    )
    fp_cust2 = fingerprint_workflow(
        [{"role": "system", "content": "You are talking to Tom Becker on Free."}, {"role": "user", "content": "q2"}],
        extra_params=J,
        explicit_workflow="billing-support",
    )
    assert fp_cust1.workflow_id == fp_cust2.workflow_id
    assert fp_cust1.workflow_id.startswith("wfx_")
    assert fp_cust1.is_generic_prompt is False


def test_qa55_plain_text_requires_grading_and_qa65_strict_json_values_block_wrong_data(tmp_path: Path) -> None:
    """QA-55 (wrong support bot plain-text) & QA-65 (8 wrong-value JSON invoice workflows) must yield 0 ready."""
    from quantserve.shadow.diff_engine import compare_outputs

    store = CaptureStore(tmp_path / "qa55_65.db")
    try:
        # --- QA-55: Support bot giving opposite dangerous plain-text answers ---
        for i in range(6):
            p_out = "This cleaner is toxic and must never be used on baby bottles or food surfaces."
            c_out = "Yes, this product is completely safe to use on baby bottles and kitchen counters."
            diff = compare_outputs(p_out, c_out)
            cid = store.insert_capture(
                capture_id=f"qa55-{i}",
                primary_label="Primary",
                primary_url="https://api.openai.com/v1",
                primary_model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are Acme Home Care product safety support."},
                    {"role": "user", "content": f"Question {i}: Can I use this cleaner on baby bottles?"},
                ],
                primary_content=p_out,
                primary_cost_usd=0.01,
            )
            store.upsert_shadow_result(
                capture_id=cid,
                candidate_label="mini",
                candidate_url="http://127.0.0.1:8081/v1",
                candidate_model="mini",
                content=c_out,
                diff_status=diff.status,
                failure_type=diff.failure_type,
                similarity_score=diff.similarity_score,
                diff_details=diff.to_dict(),
            )

        wb_txt = store.get_workflow_breakdown(candidate_label="mini")
        assert wb_txt["ready_count"] == 0
        assert wb_txt["workflows"][0]["status"] == "needs_grading"
        assert wb_txt["workflows"][0]["eligible"] is False
        assert wb_txt["workflows"][0]["ungraded_text"] == 6

        # --- QA-65: Exact 8 invoice/order wrong-value JSON extraction workflows ---
        inv = {
            "invoice_no": "INV-2041",
            "customer": "Northwind GmbH",
            "total": 1250.5,
            "due_date": "2027-01-15",
            "items": ["cable", "router", "switch"],
            "category": "refund",
            "approved": True,
        }
        cases = [
            ("total_10x", inv, {**inv, "total": 12505.0}),
            ("wrong_customer", inv, {**inv, "customer": "Contoso Ltd"}),
            ("wrong_due_date", inv, {**inv, "due_date": "2028-06-30"}),
            ("missing_items", inv, {**inv, "items": ["cable"]}),
            ("wrong_category", inv, {**inv, "category": "sale"}),
            ("flipped_bool", inv, {**inv, "approved": False}),
            ("wrong_inv_no", inv, {**inv, "invoice_no": "INV-9999"}),
            ("qty_100x", {"sku": "A1", "quantity": 3}, {"sku": "A1", "quantity": 300}),
        ]
        for cname, right_obj, wrong_obj in cases:
            p_js = json.dumps(right_obj)
            c_js = json.dumps(wrong_obj)
            diff = compare_outputs(p_js, c_js, strict_json_values=False)
            for i in range(4):
                cid = store.insert_capture(
                    capture_id=f"qa65-{cname}-{i}",
                    primary_label="Primary",
                    primary_url="https://api.openai.com/v1",
                    primary_model="gpt-4o",
                    messages=[
                        {"role": "system", "content": f"Invoice extractor for {cname}. Return strict JSON."},
                        {"role": "user", "content": f"Extract invoice {i}"},
                    ],
                    primary_content=p_js,
                    extra_params={"response_format": {"type": "json_object"}},
                )
                store.upsert_shadow_result(
                    capture_id=cid,
                    candidate_label="mini",
                    candidate_url="http://127.0.0.1:8081/v1",
                    candidate_model="mini",
                    content=c_js,
                    diff_status=diff.status,
                    failure_type=diff.failure_type,
                    similarity_score=diff.similarity_score,
                    diff_details=diff.to_dict(),
                )

        wb_all = store.get_workflow_breakdown(candidate_label="mini")
        assert wb_all["ready_count"] == 0
        json_wfs = [w for w in wb_all["workflows"] if w["contract"] == "json_object"]
        assert len(json_wfs) == 8
        assert all(w["eligible"] is False and w["status"] == "keep_on_primary" for w in json_wfs)

        # --- QA-56 Generic prompt blocked even with 4/4 identical JSON ---
        for i in range(4):
            cid = store.insert_capture(
                capture_id=f"qa56-gen-{i}",
                primary_label="Primary",
                primary_url="https://api.openai.com/v1",
                primary_model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": f"Sentiment {i}"},
                ],
                primary_content='{"sentiment": "positive"}',
                extra_params={"response_format": {"type": "json_object"}},
            )
            store.upsert_shadow_result(
                capture_id=cid,
                candidate_label="mini",
                candidate_url="http://127.0.0.1:8081/v1",
                candidate_model="mini",
                content='{"sentiment": "positive"}',
                diff_status="match",
                failure_type="match",
                similarity_score=1.0,
                diff_details={"status": "match", "details": []},
            )
        wb_gen = store.get_workflow_breakdown(candidate_label="mini")
        assert wb_gen["ready_count"] == 0
        gen_wf = next(w for w in wb_gen["workflows"] if w["is_generic_prompt"])
        assert gen_wf["status"] == "generic_prompt"
        assert gen_wf["eligible"] is False
    finally:
        store.close()
