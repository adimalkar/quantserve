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

    # 1. `quantserve split --demo --agent` discovers 4 ready workflows on GPT-4.1-mini
    assert cli_main(["split", "--demo", "--db", str(db_path), "--config", str(cfg_path), "--agent"]) == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["candidate"] == "GPT-4.1-mini"
    assert out1["ready_count"] == 4
    assert out1["offloaded_count"] == 0
    assert out1["applied"] is False

    # 2. `quantserve split --apply` offloads all 4 verified workflows and persists quantserve.yaml
    assert cli_main(["split", "--apply", "--db", str(db_path), "--config", str(cfg_path), "--agent"]) == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["applied"] is True
    assert out2["enabled"] is True
    assert out2["offloaded_count"] == 4
    saved = load_shadow_config(cfg_path)
    assert saved.workflow_split.enabled is True
    assert len(saved.workflow_split.rules) == 4

    # 3. MCP `quantserve_summary` surfaces compact `ready_workflows` without blowing token budget
    store = CaptureStore(db_path)
    try:
        server = QuantServeMCPServer(config=saved, store=store)
        resp = await server.handle_request(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "quantserve_summary", "arguments": {}}}
        )
        assert resp["result"]["isError"] is False
        summary_data = json.loads(resp["result"]["content"][0]["text"])
        assert summary_data["ready_workflows"]["offloaded"] == 4
        assert summary_data["ready_workflows"]["savings_usd"] > 250.0
    finally:
        store.close()

    # 4. Toggle single workflow off, then disable all
    first_wf = out2["workflows"][0]["id"]
    assert cli_main(["split", "--workflow", first_wf, "--disable", "--db", str(db_path), "--config", str(cfg_path), "--agent"]) == 0
    out3 = json.loads(capsys.readouterr().out)
    assert out3["offloaded_count"] == 3

    assert cli_main(["split", "--disable", "--db", str(db_path), "--config", str(cfg_path), "--agent"]) == 0
    out4 = json.loads(capsys.readouterr().out)
    assert out4["enabled"] is False
    assert out4["offloaded_count"] == 0
