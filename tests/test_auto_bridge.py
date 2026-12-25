"""Unit and end-to-end integration tests for 1-Click Auto-Bridge (#94)."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
import pytest

from quantserve.cli import main as cli_main
from quantserve.shadow.bridge import (
    apply_bridge_to_request,
    apply_bridge_to_response,
    extract_leaked_tool_calls,
    heal_json_output,
    infer_json_schema_from_samples,
    prove_bridge_profile,
    synthesize_bridge_profile,
)
from quantserve.shadow.config import BridgeProfile, EndpointTarget, ShadowConfig, load_shadow_config, save_shadow_config
from quantserve.shadow.demo_data import load_demo_dataset
from quantserve.shadow.proxy import create_shadow_app
from quantserve.shadow.replay import mirror_capture_to_candidates
from quantserve.shadow.store import CaptureStore


def test_infer_json_schema_single_vs_heterogeneous_endpoints():
    # Consistent single-endpoint JSON samples -> strict merged schema
    schema = infer_json_schema_from_samples(
        [
            {"order_id": 1, "total": 42.5, "paid": True},
            {"order_id": 2, "total": 10, "paid": False, "note": "vip"},
        ]
    )
    assert schema is not None
    assert schema["type"] == "object"
    assert schema["required"] == ["order_id", "paid", "total"]
    assert schema["properties"]["order_id"]["type"] == "integer"
    assert schema["properties"]["total"]["type"] == "number"
    assert schema["properties"]["paid"]["type"] == "boolean"
    assert schema["properties"]["note"]["type"] == "string"

    # Heterogeneous unrelated endpoints -> returns None (never forces Endpoint A's schema onto Endpoint B)
    assert infer_json_schema_from_samples([{"order_id": 1, "total": 9}, {"city": "Tokyo", "temp_c": 22}]) is None


def test_wire_healers_tool_markup_and_json_fences_and_type_coercion():
    # 1. Qwen/Hermes <tool_call> XML leak
    cleaned, calls = extract_leaked_tool_calls(
        'Checking now...\n<tool_call>{"name": "lookup_order", "arguments": {"id": "ORD-1"}}</tool_call>',
        allowed_tool_names={"lookup_order"},
    )
    assert cleaned == "Checking now..."
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "lookup_order"
    assert json.loads(calls[0]["function"]["arguments"]) == {"id": "ORD-1"}

    # 2. Llama <function=...> leak
    cleaned2, calls2 = extract_leaked_tool_calls('<function=get_weather>{"city": "Paris"}</function>')
    assert cleaned2 == ""
    assert calls2[0]["function"]["name"] == "get_weather"
    assert json.loads(calls2[0]["function"]["arguments"]) == {"city": "Paris"}

    # 3. Mistral [TOOL_CALLS] leak
    cleaned3, calls3 = extract_leaked_tool_calls('[TOOL_CALLS] [{"name": "search", "arguments": {"q": "llm"}}]')
    assert cleaned3 == ""
    assert calls3[0]["function"]["name"] == "search"

    # 4. Markdown JSON fence + preamble + safe scalar coercion
    schema = {
        "type": "object",
        "properties": {"count": {"type": "integer"}, "price": {"type": "number"}, "active": {"type": "boolean"}},
        "required": ["count", "price", "active"],
    }
    raw = 'Here is the extracted JSON:\n```json\n{"count": "42", "price": "19.95", "active": "true"}\n```'
    healed, repairs = heal_json_output(raw, expected_schema=schema, strip_fences=True, coerce_types=True)
    assert "stripped_json_fence" in repairs
    assert "coerced_json_types" in repairs
    assert json.loads(healed) == {"count": 42, "price": 19.95, "active": True}


def test_request_bridge_shims_never_mutate_primary_inputs():
    bridge = BridgeProfile(
        enabled=True,
        drop_params=["reasoning_effort", "store"],
        min_max_tokens=2048,
        inject_json_schema=True,
        inferred_json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
        system_overlay="Output strict JSON only.",
    )
    orig_msgs = [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Return status"}]
    orig_extra = {"reasoning_effort": "high", "store": True, "max_tokens": 512, "top_p": 0.9}

    new_msgs, new_extra, new_mt, new_rf, applied = apply_bridge_to_request(
        bridge, orig_msgs, orig_extra, max_tokens=512
    )
    # Original Primary inputs untouched
    assert orig_msgs[0]["content"] == "Be concise."
    assert orig_extra["reasoning_effort"] == "high"
    assert orig_extra["max_tokens"] == 512

    # Candidate inputs properly bridged
    assert "reasoning_effort" not in new_extra and "store" not in new_extra
    assert new_extra["top_p"] == 0.9
    assert new_mt == 2048 and new_extra["max_tokens"] == 2048
    assert new_rf["type"] == "json_schema"
    assert "Output strict JSON only." in new_msgs[0]["content"]
    assert "drop_param:reasoning_effort" in applied
    assert "inject_json_schema" in applied


@pytest.mark.asyncio
async def test_auto_bridge_end_to_end_live_replay_proof_canary_and_cli(tmp_path: Path, capsys):
    """End-to-end proof: live mock candidate with 4 real failure classes jumps from DO_NOT_SWITCH -> 100% READY_TO_SWITCH."""
    seen_requests: list[dict[str, Any]] = []

    class _QuirkyCandidateHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_requests.append(body)

            # 1. Rejects reasoning_effort with HTTP 400 (QA-2 style)
            if "reasoning_effort" in body:
                err = json.dumps({"error": {"message": "Unsupported option: reasoning_effort"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            user_txt = str((body.get("messages") or [{}])[-1].get("content") or "")
            mt = body.get("max_tokens")

            # 2. Thinking model exhausts small max_tokens (<2048) with empty output (QA-16 style)
            if "reasoning_budget" in user_txt and (mt is not None and int(mt) < 2048):
                payload = {
                    "id": "c-empty",
                    "object": "chat.completion",
                    "model": "qwen4-35b",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 512, "total_tokens": 522},
                }
            # 3. Leaks <tool_call> XML markup instead of native tool_calls
            elif body.get("tools"):
                payload = {
                    "id": "c-tool",
                    "object": "chat.completion",
                    "model": "qwen4-35b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": '<tool_call>{"name": "get_order", "arguments": {"order_id": "ORD-9"}}</tool_call>',
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 15, "completion_tokens": 12, "total_tokens": 27},
                }
            # 4. Wraps JSON in fences with stringified int/bool
            elif "extract_invoice" in user_txt:
                payload = {
                    "id": "c-json",
                    "object": "chat.completion",
                    "model": "qwen4-35b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": 'Sure!\n```json\n{"id": "101", "total": "49.5", "ok": "true"}\n```',
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 15, "completion_tokens": 18, "total_tokens": 33},
                }
            else:
                payload = {
                    "id": "c-ok",
                    "object": "chat.completion",
                    "model": "qwen4-35b",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Paris is the capital of France."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
                }

            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    c_srv = ThreadingHTTPServer(("127.0.0.1", 0), _QuirkyCandidateHandler)
    threading.Thread(target=c_srv.serve_forever, daemon=True).start()
    c_url = f"http://127.0.0.1:{c_srv.server_address[1]}/v1"

    db_path = tmp_path / "bridge_e2e.db"
    cfg_path = tmp_path / "quantserve.yaml"
    store = CaptureStore(db_path)
    cfg = ShadowConfig(
        db_path=str(db_path),
        use_cache=False,
        canary_weight=1.0,
        canary_fallback_to_primary=False,
        primary=EndpointTarget(label="DeepSeek", base_url="https://api.deepseek.com/v1", model="deepseek-flash"),
        candidates=[EndpointTarget(label="Local Qwen4", base_url=c_url, model="qwen4-35b")],
    )
    save_shadow_config(cfg, cfg_path)

    try:
        # Seed 2 clean matches + 4 distinct compatibility failures (6 total captures)
        cases = [
            ("clean 1", "Paris is the capital of France.", [], None, {}),
            ("clean 2", "Paris is the capital of France.", [], None, {}),
            ("needs_reasoning_effort", "Paris is the capital of France.", [], None, {"reasoning_effort": "high"}),
            ("reasoning_budget test", "Paris is the capital of France.", [], None, {"max_tokens": 512}),
            (
                "call order tool",
                "",
                [{"id": "call_1", "type": "function", "function": {"name": "get_order", "arguments": '{"order_id":"ORD-9"}'}}],
                [{"type": "function", "function": {"name": "get_order", "parameters": {"type": "object"}}}],
                {},
            ),
            ("extract_invoice", '{"id": 101, "total": 49.5, "ok": true}', [], None, {}),
        ]
        for prompt, p_content, p_tools, tools_def, extras in cases:
            cid = store.insert_capture(
                primary_label="DeepSeek",
                primary_url="https://api.deepseek.com/v1",
                primary_model="deepseek-flash",
                messages=[{"role": "user", "content": prompt}],
                tools=tools_def,
                extra_params=extras,
                primary_content=p_content,
                primary_tool_calls=p_tools,
                primary_e2e_ms=120.0,
            )
            await mirror_capture_to_candidates(
                store=store,
                config=cfg,
                capture_id=cid,
                messages=[{"role": "user", "content": prompt}],
                primary_content=p_content,
                primary_tool_calls=p_tools,
                primary_e2e_ms=120.0,
                tools=tools_def,
                extra_params=extras,
            )

        before = store.get_summary("Local Qwen4")
        assert before["verdict"] == "DO_NOT_SWITCH"
        assert before["matched"] == 2
        assert before["compared"] == 5
        assert before["incompatible"] == 1

        # Exercise Studio REST API: POST /api/bridge/prove + POST /api/bridge/apply + live Canary with Bridge!
        app = create_shadow_app(config=cfg, store=store, config_path=cfg_path)
        async with TestClient(TestServer(app)) as client:
            proof_resp = await client.post("/api/bridge/prove", json={"candidate": "Local Qwen4"})
            assert proof_resp.status == 200
            proof = await proof_resp.json()
            assert proof["ok"] is True
            assert proof["mode"] == "live_replay"
            assert proof["before"]["verdict"] == "DO_NOT_SWITCH"
            assert proof["after"]["matched"] == 6
            assert proof["after"]["compared"] == 6
            assert proof["after"]["incompatible"] == 0
            assert proof["after"]["parity_pct"] == 100.0
            assert proof["after"]["verdict"] == "READY_TO_SWITCH"
            assert proof["fixed_count"] == 4
            assert "reasoning_effort" in proof["profile"]["drop_params"]
            assert proof["profile"]["min_max_tokens"] >= 2048
            assert proof["profile"]["parse_tool_markup"] is True
            assert proof["profile"]["strip_json_fences"] is True
            assert proof["profile"]["coerce_json_types"] is True

            # Dry-run proof MUST NOT mutate SQLite captures
            assert store.get_summary("Local Qwen4")["matched"] == 2

            # Enable Bridge Live via /api/bridge/apply
            apply_resp = await client.post(
                "/api/bridge/apply",
                json={"candidate": "Local Qwen4", "enabled": True, "profile": proof["profile"], "save_yaml": True},
            )
            assert apply_resp.status == 200
            apply_data = await apply_resp.json()
            assert apply_data["enabled"] is True

            # Persisted in quantserve.yaml & exposed on /api/summary
            reloaded_cfg = load_shadow_config(cfg_path)
            assert reloaded_cfg.candidates[0].bridge is not None
            assert reloaded_cfg.candidates[0].bridge.is_active() is True
            summ = await (await client.get("/api/summary?candidate=Local+Qwen4")).json()
            assert summ["bridge_enabled"] is True

            # Live Canary call through /v1/chat/completions with unsupported reasoning_effort + leaked tool markup!
            live_resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "quantserve",
                    "reasoning_effort": "high",
                    "messages": [{"role": "user", "content": "Check order ORD-9"}],
                    "tools": [{"type": "function", "function": {"name": "get_order", "parameters": {"type": "object"}}}],
                },
            )
            assert live_resp.status == 200
            assert live_resp.headers.get("X-QuantServe-Route") == "canary"
            assert live_resp.headers.get("X-QuantServe-Bridge") == "active"
            live_body = await live_resp.json()
            msg0 = live_body["choices"][0]["message"]
            assert msg0["content"] == ""
            assert msg0["tool_calls"][0]["function"]["name"] == "get_order"
            assert live_body["choices"][0]["finish_reason"] == "tool_calls"
    finally:
        c_srv.shutdown()
        c_srv.server_close()
        store.close()


def test_cli_bridge_demo_offline_apply_and_disable(tmp_path: Path, capsys):
    """CLI `quantserve bridge` proves real 50% -> 100% lift on demo DeepSeek-V3 (--offline --agent), --apply, and --disable."""
    cfg_path = tmp_path / "quantserve.yaml"
    demo_db = tmp_path / "demo_bridge.db"
    cfg = ShadowConfig(
        db_path=str(demo_db),
        candidates=[
            EndpointTarget(
                label="DeepSeek-V3",
                base_url="https://openrouter.ai/api/v1",
                model="deepseek/deepseek-chat-v3-0324",
            )
        ],
    )
    save_shadow_config(cfg, cfg_path)
    dstore = CaptureStore(demo_db)
    try:
        load_demo_dataset(dstore)
    finally:
        dstore.close()

    # 1. Offline wire-repair proof on real famous-repo demo dataset (DeepSeek-V3: 50.0% -> 100.0% READY_TO_SWITCH)
    assert (
        cli_main(
            [
                "bridge",
                "--db",
                str(demo_db),
                "--config",
                str(cfg_path),
                "--candidate",
                "DeepSeek-V3",
                "--offline",
                "--agent",
            ]
        )
        == 0
    )
    demo_out = json.loads(capsys.readouterr().out)
    assert demo_out["mode"] == "wire_preview"
    assert demo_out["fixed_count"] == 10
    assert demo_out["before"]["parity_pct"] == 50.0
    assert demo_out["after"]["parity_pct"] == 100.0
    assert demo_out["after"]["verdict"] == "READY_TO_SWITCH"
    assert demo_out["applied"] is False

    # 2. --apply enables bridge and persists to quantserve.yaml
    assert (
        cli_main(
            [
                "bridge",
                "--db",
                str(demo_db),
                "--config",
                str(cfg_path),
                "--candidate",
                "DeepSeek-V3",
                "--offline",
                "--apply",
                "--json",
            ]
        )
        == 0
    )
    apply_out = json.loads(capsys.readouterr().out)
    assert apply_out["applied"] is True
    assert load_shadow_config(cfg_path).candidates[0].bridge.is_active() is True

    # 3. --disable turns bridge off cleanly
    assert cli_main(["bridge", "--config", str(cfg_path), "--candidate", "DeepSeek-V3", "--disable", "--json"]) == 0
    dis_out = json.loads(capsys.readouterr().out)
    assert dis_out["enabled"] is False
    assert load_shadow_config(cfg_path).candidates[0].bridge.enabled is False
