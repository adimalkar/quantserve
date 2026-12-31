"""Tests for ultra-thin 3-tool MCP server, progressive-disclosure SKILL.md, and v2 CLI commands."""
from __future__ import annotations

import json
import re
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
                "params": {"name": "quantserve_summary", "arguments": {"candidate": "Gemini-2.5-Flash-Lite"}},
            }
        )
        assert sum_resp["result"]["isError"] is False
        sum_text = sum_resp["result"]["content"][0]["text"]
        # Token-efficiency assertion: summary digest stays compact (~250-300 tokens / < 1400 chars even with 4 clusters + A/A)
        assert len(sum_text) < 1400
        sum_data = json.loads(sum_text)
        assert sum_data["compared"] == 36
        assert len(sum_data["failure_clusters"]) >= 3
        assert sum_data["self_baseline"]["parity_pct"] == 94.4
        assert sum_data["quota_saved"] == {
            "tokens": 0,
            "cost_usd": 0.0,
            "loops": 0,
            "cache_hits": 0,
            "prefix_bust": False,
        }

        # Verify savings events surface compactly in MCP summary while staying < 1000 chars
        store.record_savings_event("loop_blocked", tokens_saved=4200, cost_saved_usd=0.0126, model="claude-sonnet-4")
        store.record_savings_event("prefix_bust_warning", model="claude-sonnet-4", detail="System prefix mutated")
        sum_resp2 = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 30,
                "method": "tools/call",
                "params": {"name": "quantserve_summary", "arguments": {"candidate": "Gemini-2.5-Flash-Lite"}},
            }
        )
        sum_text2 = sum_resp2["result"]["content"][0]["text"]
        assert len(sum_text2) < 1400
        qs_mcp = json.loads(sum_text2)["quota_saved"]
        assert qs_mcp["tokens"] == 4200
        assert qs_mcp["loops"] == 1
        assert qs_mcp["prefix_bust"] is True

        insp_resp = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "quantserve_inspect", "arguments": {"capture_id": "vllm-agent-t2-edit", "candidate": "GPT-4.1-mini"}},
            }
        )
        insp_data = json.loads(insp_resp["result"]["content"][0]["text"])
        assert insp_data["failure_type"] == "tool_action_diff"
        assert insp_data["tool_diff"]["issues"]

        # Friendly alias `id` works alongside `capture_id` (#52)
        insp_alias = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 41,
                "method": "tools/call",
                "params": {"name": "quantserve_inspect", "arguments": {"id": "vllm-agent-t2-edit", "candidate": "GPT-4.1-mini"}},
            }
        )
        assert insp_alias["result"]["isError"] is False
        assert json.loads(insp_alias["result"]["content"][0]["text"])["id"] == "vllm-agent-t2-edit"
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

    # 2. status --demo --agent (compact ~250-300 token digest)
    assert cli_main(["status", "--db", str(db_path), "--demo", "--candidate", "Gemini-2.5-Flash-Lite", "--agent"]) == 0
    agent_raw = capsys.readouterr().out.strip()
    assert len(agent_raw) < 1400
    agent_data = json.loads(agent_raw)
    assert agent_data["compared"] == 36
    assert "quota_saved" in agent_data
    assert agent_data["quota_saved"]["loops"] == 0

    # Record savings + prefix bust and verify human Rich output displays them
    s_tmp = CaptureStore(db_path)
    try:
        s_tmp.record_savings_event("loop_blocked", tokens_saved=1800, cost_saved_usd=0.0054, model="gpt-4o")
        s_tmp.record_savings_event("prefix_bust_warning", model="gpt-4o", detail="Timestamp changed in system prompt")
    finally:
        s_tmp.close()
    assert cli_main(["status", "--db", str(db_path), "--candidate", "Gemini-2.5-Flash-Lite"]) == 0
    human_out = capsys.readouterr().out
    assert "Quota & Token Savers" in human_out
    assert "1,800 tok" in human_out
    assert "Prefix Cache Warning" in human_out

    # 3. status --min-parity 99 exits 1 (CI gate)
    assert cli_main(["status", "--db", str(db_path), "--candidate", "Gemini-2.5-Flash-Lite", "--min-parity", "99", "--agent"]) == 1
    capsys.readouterr()

    # A mistyped --candidate must fail the gate, not pass on another candidate's results.
    assert cli_main(["status", "--db", str(db_path), "--candidate", "GPT-4.1-mini", "--min-parity", "75", "--agent"]) == 0
    assert cli_main(["status", "--db", str(db_path), "--candidate", "GPT-4.1-typo", "--min-parity", "50", "--agent"]) == 1
    capsys.readouterr()

    # 4. inspect vllm-agent-t2-edit --agent catches real tool_action_diff on GPT-4.1-mini
    assert cli_main(["inspect", "vllm-agent-t2-edit", "--db", str(db_path), "--candidate", "GPT-4.1-mini", "--agent"]) == 0
    insp_data = json.loads(capsys.readouterr().out)
    assert insp_data["failure_type"] == "tool_action_diff"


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


def test_skill_md_init_command_is_accepted_by_the_cli(tmp_path: Path, capsys):
    """Coding agents run SKILL.md commands literally, so the documented `init` must parse."""
    import shlex

    from quantserve.agent import skill

    skill_md = (Path(skill.__file__).parent / "SKILL.md").read_text(encoding="utf-8")
    [documented] = re.findall(r"^- `(quantserve init[^`]*)`", skill_md, flags=re.MULTILINE)
    args = shlex.split(documented)[1:]
    assert cli_main([*args, "--config", str(tmp_path / "quantserve.yaml"), "--json"]) == 0
    assert Path(json.loads(capsys.readouterr().out)["saved"]).is_file()


def test_init_auto_detects_provider_env_key_and_warns_when_missing(tmp_path: Path, monkeypatch, capsys):
    # Clear common provider keys first, then set only DEEPSEEK_API_KEY (#2)
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "TOGETHER_API_KEY", "FIREWORKS_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-deepseek")
    cfg1 = tmp_path / "ds.yaml"
    assert cli_main(["init", "--config", str(cfg1), "--json"]) == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["config"]["primary"]["api_key_env"] == "DEEPSEEK_API_KEY"
    assert out1["config"]["primary"]["base_url"] == "https://api.deepseek.com/v1"
    assert out1["warnings"] == []

    # With BOTH DEEPSEEK_API_KEY and OPENROUTER_API_KEY set, prefers direct/lower-cost DeepSeek over OpenRouter
    # AND lists all available providers; --primary-preset overrides explicitly (QA-12)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-or")
    cfg_both = tmp_path / "both.yaml"
    assert cli_main(["init", "--config", str(cfg_both), "--json"]) == 0
    out_both = json.loads(capsys.readouterr().out)
    assert out_both["config"]["primary"]["base_url"] == "https://api.deepseek.com/v1"
    assert "deepseek" in out_both["available_env_providers"] and "openrouter" in out_both["available_env_providers"]

    cfg_or = tmp_path / "or.yaml"
    assert cli_main(["init", "--config", str(cfg_or), "--primary-preset", "openrouter", "--json"]) == 0
    out_or = json.loads(capsys.readouterr().out)
    assert out_or["config"]["primary"]["base_url"] == "https://openrouter.ai/api/v1"
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    # When NO key is set, warn clearly that the primary API key env var is unset
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    cfg2 = tmp_path / "nokey.yaml"
    assert cli_main(["init", "--config", str(cfg2), "--json"]) == 0
    out2 = json.loads(capsys.readouterr().out)
    assert any("OPENAI_API_KEY" in w and "not set" in w for w in out2["warnings"])

    # Re-running init on an existing config writes a .bak backup before overwriting (QA-13)
    cfg2.write_text("# custom user edit\nport: 9090\n", encoding="utf-8")
    assert cli_main(["init", "--config", str(cfg2), "--json"]) == 0
    out_bak = json.loads(capsys.readouterr().out)
    bak_file = Path(out_bak["backup"])
    assert bak_file.is_file() and "# custom user edit" in bak_file.read_text(encoding="utf-8")


def test_reinit_preserves_previously_configured_candidate_model_as_default(tmp_path: Path, monkeypatch, capsys):
    """Regression for QA-18: confirmed re-init defaults to the previously selected candidate model if still served."""
    from quantserve.cli import commands as cli_commands
    from quantserve.shadow.config import load_shadow_config

    fake_servers = [
        {
            "name": "llama-swap",
            "base_url": "http://127.0.0.1:8081/v1",
            "models": ["qwen3.6-35b", "qwen4-35b", "gemma3-27b", "llama3-8b"],
        }
    ]

    async def _fake_discover():
        return fake_servers

    monkeypatch.setattr(cli_commands, "discover_local_servers", _fake_discover)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-dummy")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    cfg_path = tmp_path / "quantserve.yaml"
    # 1. First init selects model #2 (qwen4-35b)
    assert cli_main(["init", "--config", str(cfg_path), "--candidate-model", "qwen4-35b", "--json"]) == 0
    capsys.readouterr()
    assert load_shadow_config(cfg_path).candidates[0].model == "qwen4-35b"

    # 2. Re-init in interactive TTY: answer 'y' to overwrite, press Enter (default) at candidate model prompt
    prompts_seen = []
    answers = iter(["y", ""])
    monkeypatch.setattr("builtins.input", lambda p="": (prompts_seen.append(p), next(answers))[1])
    monkeypatch.setattr(cli_commands.os.sys.stdin, "isatty", lambda: True)

    assert cli_main(["init", "--config", str(cfg_path)]) == 0
    capsys.readouterr()
    assert any("default 2" in p for p in prompts_seen)
    assert load_shadow_config(cfg_path).candidates[0].model == "qwen4-35b"
    assert cfg_path.with_name("quantserve.yaml.bak").is_file()


@pytest.mark.parametrize("mode", ["human", "--json", "--agent"])
@pytest.mark.parametrize("case", ["mixed", "invalid", "empty", "prior_db", "db_only", "many", "session"])
def test_replay_reports_import_outcome(tmp_path, monkeypatch, capsys, mode, case):
    import quantserve.shadow.replay as replay

    monkeypatch.chdir(tmp_path)
    db = tmp_path / "replay.db"
    calls = []

    async def mirrored(**kwargs):
        calls.append(kwargs["capture_id"])
        return [{"status": "simulated", "from_cache": False}]

    # Real CLI, parser, SQLite and replay selection; never request a model.
    monkeypatch.setattr(replay, "mirror_capture_to_candidates", mirrored)
    valid = {"id": "fresh", "messages": [{"role": "user", "content": "2+2?"}], "response": "4"}
    invalid = {"messages": [{"role": "user", "content": "3+3?"}]}
    if case in {"prior_db", "db_only"}:
        store = CaptureStore(db)
        try:
            store.insert_capture(
                capture_id="old", session_tag="test", primary_label="stub",
                primary_url="uploaded://test", primary_model="stub",
                messages=valid["messages"], tools=None, temperature=None,
                extra_params=None, primary_content="4", primary_tool_calls=[],
                primary_e2e_ms=None, primary_prompt_tokens=0,
                primary_completion_tokens=0, primary_cost_usd=0,
            )
        finally:
            store.close()

    args = ["replay", "--db", str(db), "--candidate-url", "http://127.0.0.1:9/v1", "--candidate-model", "stub"]
    if case != "db_only":
        rows = {
            "mixed": [valid, invalid],
            "invalid": [invalid],
            "empty": [],
            "prior_db": [invalid],
            "many": [valid] + [invalid] * 12,
            "session": [
                {"type": "user", "message": {"role": "user", "content": "a"}},
                {"type": "user", "message": {"role": "user", "content": "b"}},
            ],
        }[case]
        upload = tmp_path / "logs.jsonl"
        upload.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        args += ["--file", str(upload)]
    if mode != "human":
        args.append(mode)

    code = cli_main(args)
    output = capsys.readouterr()
    ok = case in {"mixed", "db_only", "many"}
    assert code == (0 if ok else 1)
    assert calls == (["fresh"] if case in {"mixed", "many"} else ["old"] if case == "db_only" else [])
    if case in {"invalid", "empty", "session"}:
        assert not db.exists()

    if mode != "human":
        result = json.loads(output.out)
        if case == "db_only":
            assert result["replayed"] == 1 and "imported" not in result and "skipped" not in result
        else:
            assert result["imported"] == int(case in {"mixed", "many"})
            skipped = 0 if case == "empty" else 12 if case == "many" else 1
            assert result["skipped"] == skipped
            assert len(result["warnings"]) == min(skipped, 3 if mode == "--agent" else 10)
            if case in {"mixed", "many"}:
                assert "Line 2" in result["warnings"][0] and "missing baseline" in result["warnings"][0]
            if not ok:
                assert result["replayed"] == 0 and "no replay" in result["error"]
    else:
        if case == "db_only":
            assert "Imported" not in output.out
        else:
            assert "Imported" in output.out
            assert "skipped" in output.out
            if case in {"mixed", "many"}:
                assert "Line 2" in output.out and "missing baseline" in output.out
            if case == "many":
                assert "9 more warning(s)" in output.out
            if not ok:
                assert "no replay" in output.err
