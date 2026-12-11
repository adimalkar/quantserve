"""Tests for ultra-thin 3-tool MCP server, progressive-disclosure SKILL.md, and v2 CLI commands."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantserve.agent.mcp_server import MCP_TOOLS, QuantServeMCPServer
from quantserve.agent.skill import install_skill
from quantserve.cli.main import main as cli_main
from quantserve.shadow.config import ShadowConfig
from quantserve.shadow.demo_data import load_demo_dataset
from quantserve.shadow.store import CaptureStore


@pytest.mark.asyncio
async def test_mcp_server_is_ultra_thin_and_functional(tmp_path: Path):
    # Verify anti-bloat & high-quality MCP tool definitions (strictly 3 tools with annotations & outputSchema)
    assert len(MCP_TOOLS) == 3
    schema_chars = len(json.dumps(MCP_TOOLS))
    assert schema_chars < 6500, f"MCP tool schema too bloated ({schema_chars} chars)"
    for tool in MCP_TOOLS:
        assert "annotations" in tool and "readOnlyHint" in tool["annotations"]
        assert "outputSchema" in tool
        assert tool["inputSchema"].get("additionalProperties") is False

    db_path = tmp_path / "mcp.db"
    store = CaptureStore(db_path)
    load_demo_dataset(store)
    server = QuantServeMCPServer(config=ShadowConfig(db_path=str(db_path)), store=store)

    try:
        init_resp = await server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp["result"]["serverInfo"]["name"] == "quantserve"

        list_resp = await server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        assert tool_names == ["quantserve_summary", "quantserve_inspect", "quantserve_replay"]

        sum_resp = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "quantserve_summary", "arguments": {"candidate": "Qwen2.5-32B AWQ (4-bit)"}},
            }
        )
        assert sum_resp["result"]["isError"] is False
        sum_text = sum_resp["result"]["content"][0]["text"]
        # Token-efficiency assertion: summary digest stays tiny (~150 tokens / < 800 chars)
        assert len(sum_text) < 900
        sum_data = json.loads(sum_text)
        assert sum_data["compared"] == 16
        assert len(sum_data["failure_clusters"]) >= 2

        insp_resp = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "quantserve_inspect", "arguments": {"capture_id": "demo_001", "candidate": "Qwen2.5-32B AWQ (4-bit)"}},
            }
        )
        insp_data = json.loads(insp_resp["result"]["content"][0]["text"])
        assert insp_data["failure_type"] == "missing_json_key"
        assert "discount" in insp_data["json_diff"]["missing_keys"]
    finally:
        store.close()


def test_skill_installer_creates_valid_skill_md(tmp_path: Path, monkeypatch):
    from quantserve.agent.skill import TARGET_PATHS
    from quantserve.shadow.config import openrouter_extra_headers

    installed = install_skill("claude", dest_root=tmp_path)
    assert installed.is_file()
    text = installed.read_text(encoding="utf-8")
    assert text.startswith("---\nname: quantserve\n")
    assert "quantserve status --agent" in text

    # OpenCode project-local skill path
    oc_installed = install_skill("opencode", dest_root=tmp_path)
    assert oc_installed == tmp_path / ".opencode/skills/quantserve/SKILL.md"
    assert oc_installed.is_file()

    # Global OpenCode & Hermes target paths follow verified harness conventions
    assert TARGET_PATHS["global-opencode"].as_posix().endswith("/.config/opencode/skills/quantserve/SKILL.md")
    assert TARGET_PATHS["hermes"].as_posix().endswith("/.hermes/skills/quantserve/SKILL.md")

    # OpenRouter attribution headers trigger strictly on openrouter.ai
    hdrs = openrouter_extra_headers("https://openrouter.ai/api/v1")
    assert hdrs["X-Title"] == "QuantServe"
    assert "github.com/adimalkar/quantserve" in hdrs["HTTP-Referer"]
    assert openrouter_extra_headers("https://api.openai.com/v1") == {}
    assert openrouter_extra_headers("http://127.0.0.1:8080/v1") == {}


def test_v2_cli_init_status_inspect_and_parity_gate(tmp_path: Path, capsys):
    cfg_path = tmp_path / "quantserve.yaml"
    db_path = tmp_path / "cli.db"

    # 1. init
    assert cli_main(["init", "--config", str(cfg_path), "--primary-model", "gpt-4o", "--json"]) == 0
    init_out = json.loads(capsys.readouterr().out)
    assert Path(init_out["saved"]).is_file()

    # 2. status --demo --agent (compact ~150-token digest)
    assert cli_main(["status", "--db", str(db_path), "--demo", "--candidate", "Qwen2.5-32B AWQ (4-bit)", "--agent"]) == 0
    agent_raw = capsys.readouterr().out.strip()
    assert len(agent_raw) < 900
    agent_data = json.loads(agent_raw)
    assert agent_data["compared"] == 16

    # 3. status --min-parity 99 exits 1 (CI gate)
    assert cli_main(["status", "--db", str(db_path), "--candidate", "Qwen2.5-32B AWQ (4-bit)", "--min-parity", "99", "--agent"]) == 1
    capsys.readouterr()

    # 4. inspect demo_002 --agent catches tool_markup_leak
    assert cli_main(["inspect", "demo_002", "--db", str(db_path), "--candidate", "Qwen2.5-32B AWQ (4-bit)", "--agent"]) == 0
    insp_data = json.loads(capsys.readouterr().out)
    assert insp_data["failure_type"] == "tool_markup_leak"


def test_mcp_registry_server_json_and_readme_marker():
    from quantserve import __version__

    root = Path(__file__).resolve().parent.parent
    manifest = json.loads((root / "server.json").read_text(encoding="utf-8"))
    readme = (root / "README.md").read_text(encoding="utf-8")

    assert manifest["name"] == "io.github.adimalkar/quantserve"
    assert manifest["version"] == __version__
    assert len(manifest["description"]) <= 100
    assert f"<!-- mcp-name: {manifest['name']} -->" in readme
    assert manifest["packages"][0]["registryType"] == "pypi"
    assert manifest["packages"][0]["identifier"] == "quantserve"
    assert manifest["packages"][0]["transport"]["type"] == "stdio"
