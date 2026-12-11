"""MCP JSON-RPC 2.0 protocol conformance, SSRF defense, stdout isolation & real stdio subprocess tests."""
from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys

import pytest

from quantserve.agent.mcp_server import QuantServeMCPServer, _validate_mcp_candidate_url, run_stdio_mcp_server
from quantserve.shadow.config import EndpointTarget, ShadowConfig
from quantserve.shadow.demo_data import load_demo_dataset
from quantserve.shadow.store import CaptureStore


@pytest.mark.asyncio
async def test_mcp_jsonrpc_strict_errors_validation_and_protocol_negotiation(tmp_path: Path):
    db = tmp_path / "mcp_conf.db"
    store = CaptureStore(db)
    load_demo_dataset(store)
    audit_buf = io.StringIO()
    server = QuantServeMCPServer(config=ShadowConfig(db_path=str(db)), store=store, audit_stream=audit_buf)

    try:
        # 1. Protocol negotiation (2025-11-25 + legacy 2025-06-18) + instructions present
        init_latest = await server.handle_request(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}
        )
        assert init_latest["result"]["protocolVersion"] == "2025-11-25"
        assert "quantserve_summary" in init_latest["result"]["instructions"]

        init_prev = await server.handle_request(
            {"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}
        )
        assert init_prev["result"]["protocolVersion"] == "2025-06-18"

        # 2. Notifications MUST NOT return a response (whether notifications/* or arbitrary notification without id)
        assert await server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
        assert await server.handle_request({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}}) is None
        assert await server.handle_request({"jsonrpc": "2.0", "method": "custom/ping_no_id"}) is None

        # 3. Non-dict / invalid jsonrpc / missing method return -32600 Invalid Request
        r_arr = await server.handle_request([1, 2, 3])
        assert r_arr["error"]["code"] == -32600
        r_ver = await server.handle_request({"jsonrpc": "1.0", "id": 3, "method": "ping"})
        assert r_ver["error"]["code"] == -32600
        r_nom = await server.handle_request({"jsonrpc": "2.0", "id": 4})
        assert r_nom["error"]["code"] == -32600

        # 4. Strict parameter validation returns -32602 (additionalProperties: false, bounds, paired args, unknown tool)
        r_extra = await server.handle_request(
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "quantserve_summary", "arguments": {"bogus": 1}}}
        )
        assert r_extra["error"]["code"] == -32602

        r_vol = await server.handle_request(
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "quantserve_summary", "arguments": {"monthly_volume": 10}}}
        )
        assert r_vol["error"]["code"] == -32602

        r_lim0 = await server.handle_request(
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "quantserve_replay", "arguments": {"limit": 0}}}
        )
        assert r_lim0["error"]["code"] == -32602

        r_lim_big = await server.handle_request(
            {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "quantserve_replay", "arguments": {"limit": 500}}}
        )
        assert r_lim_big["error"]["code"] == -32602

        r_half = await server.handle_request(
            {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "quantserve_replay", "arguments": {"candidate_model": "foo"}}}
        )
        assert r_half["error"]["code"] == -32602

        r_unknown_tool = await server.handle_request(
            {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "does_not_exist", "arguments": {}}}
        )
        assert r_unknown_tool["error"]["code"] == -32602

        # 5. Domain error (capture not found) returns isError=True (model-recoverable)
        r_miss = await server.handle_request(
            {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "quantserve_inspect", "arguments": {"capture_id": "nonexistent_99"}}}
        )
        assert r_miss["result"]["isError"] is True
        assert "not found" in r_miss["result"]["content"][0]["text"].lower()
    finally:
        store.close()


def test_mcp_replay_ssrf_defense(monkeypatch):
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Primary", base_url="https://api.openai.com/v1", model="gpt-4o"),
        candidates=[EndpointTarget(label="OpenRouter", base_url="https://openrouter.ai/api/v1", model="deepseek/deepseek-v3")],
    )

    # Localhost and configured hosts are allowed
    _validate_mcp_candidate_url("http://127.0.0.1:11434/v1", cfg)
    _validate_mcp_candidate_url("http://localhost:8000/v1", cfg)
    _validate_mcp_candidate_url("https://openrouter.ai/api/v1", cfg)

    # Disallowed schemes, cloud metadata IPs, and unconfigured remote hosts are blocked
    for bad_url in (
        "file:///etc/passwd",
        "http://169.254.169.254/latest/meta-data/",
        "http://0.0.0.0:8080/v1",
        "https://evil-unconfigured.example/v1",
    ):
        with pytest.raises(ValueError):
            _validate_mcp_candidate_url(bad_url, cfg)

    # Explicit opt-in env var allows non-metadata remote URLs while still blocking link-local metadata IP
    monkeypatch.setenv("QUANTSERVE_MCP_ALLOW_REMOTE_URLS", "1")
    _validate_mcp_candidate_url("https://custom-vllm.example/v1", cfg)
    with pytest.raises(ValueError):
        _validate_mcp_candidate_url("http://169.254.169.254/latest/meta-data/", cfg)


def test_mcp_stdio_subprocess_end_to_end_and_parse_error(tmp_path: Path):
    db = tmp_path / "stdio_e2e.db"
    store = CaptureStore(db)
    load_demo_dataset(store)
    store.close()

    stdin_lines = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
            "{malformed json",
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "quantserve_summary", "arguments": {}}}),
        ]
    ) + "\n"

    proc = subprocess.run(
        [sys.executable, "-m", "quantserve", "mcp", "--db", str(db)],
        input=stdin_lines,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # Every single line on stdout MUST be valid single-line JSON-RPC 2.0 (zero log pollution)
    out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(out_lines) == 4  # initialize, ping, parse error, tools/call (notification emitted nothing)
    frames = [json.loads(ln) for ln in out_lines]
    assert frames[0]["id"] == 1 and frames[0]["result"]["protocolVersion"] == "2025-11-25"
    assert frames[1]["id"] == 2 and frames[1]["result"] == {}
    assert frames[2]["error"]["code"] == -32700
    assert frames[3]["id"] == 3 and frames[3]["result"]["isError"] is False
    assert frames[3]["result"]["structuredContent"]["compared"] == 16

    # Audit log written cleanly to stderr (never stdout)
    assert "mcp_tool_call" in proc.stderr
    assert "quantserve_summary" in proc.stderr
