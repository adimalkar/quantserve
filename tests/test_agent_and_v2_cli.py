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


def test_readonly_cli_does_not_create_missing_db_and_reports_path(tmp_path: Path, monkeypatch, capsys):
    """Regression for #124: read-only CLI commands in an empty folder report DB path/flags without creating a DB."""
    studio_dir = tmp_path / "studio"
    project_dir = tmp_path / "project"
    studio_dir.mkdir()
    project_dir.mkdir()

    # Seed Studio's capture store and config in studio_dir
    studio_db = studio_dir / ".quantserve" / "captures.db"
    studio_store = CaptureStore(studio_db)
    try:
        load_demo_dataset(studio_store)
    finally:
        studio_store.close()
    studio_cfg = studio_dir / "quantserve.yaml"
    studio_cfg.write_text("db_path: .quantserve/captures.db\n", encoding="utf-8")

    monkeypatch.chdir(project_dir)
    expected_missing_db = (project_dir / ".quantserve" / "captures.db").resolve()

    # 1. status --agent reports NO_DATA, resolved path, and --db/--config hint without creating .quantserve/
    assert cli_main(["status", "--agent"]) == 0
    agent_raw = capsys.readouterr().out.strip()
    assert len(agent_raw) < 900
    agent_data = json.loads(agent_raw)
    assert agent_data["verdict"] == "NO_DATA"
    assert agent_data["db_path"] == str(expected_missing_db)
    assert agent_data["db_exists"] is False
    assert "--db" in agent_data["hint"] and "--config" in agent_data["hint"]
    assert str(expected_missing_db) in agent_data["verdict_summary"]
    assert not (project_dir / ".quantserve").exists()

    # 2. human status output also names the full path (never truncated) and flags without creating a DB
    assert cli_main(["status"]) == 0
    human_out = capsys.readouterr().out
    assert "NO_DATA" in human_out
    assert str(expected_missing_db) in re.sub(r"[│\s]+", "", human_out)
    assert "--db" in human_out and "--config" in human_out
    assert not (project_dir / ".quantserve").exists()

    # 3. inspect fails cleanly with path and flags, and creates no DB
    assert cli_main(["inspect", "vllm-agent-t2-edit"]) == 1
    inspect_err = capsys.readouterr().err
    assert str(expected_missing_db) in inspect_err
    assert "--db" in inspect_err and "--config" in inspect_err
    assert not (project_dir / ".quantserve").exists()

    # 4. task list is also read-only and creates no DB
    assert cli_main(["task", "list"]) == 0
    task_out = capsys.readouterr().out
    assert str(expected_missing_db) in task_out
    assert not (project_dir / ".quantserve").exists()

    # 5. Pointing to Studio via --db or --config reads the 36 captures and still creates nothing in project_dir
    assert cli_main(["status", "--db", str(studio_db), "--agent"]) == 0
    by_db = json.loads(capsys.readouterr().out)
    assert by_db["compared"] == 36
    assert "db_path" not in by_db  # compact digest stays unchanged when data exists

    assert cli_main(["status", "--config", str(studio_cfg), "--agent"]) == 0
    by_cfg = json.loads(capsys.readouterr().out)
    assert by_cfg["compared"] == 36
    assert not (project_dir / ".quantserve").exists()


def test_mcp_stdio_from_empty_folder_does_not_create_db_and_reports_path(tmp_path: Path):
    """Regression for #124: stdio MCP summary/inspect in an empty folder report DB path/flags without creating a DB."""
    import subprocess
    import sys

    studio_dir = tmp_path / "studio"
    project_dir = tmp_path / "project"
    studio_dir.mkdir()
    project_dir.mkdir()

    studio_db = studio_dir / ".quantserve" / "captures.db"
    studio_store = CaptureStore(studio_db)
    try:
        load_demo_dataset(studio_store)
    finally:
        studio_store.close()
    studio_cfg = studio_dir / "quantserve.yaml"
    studio_cfg.write_text("db_path: .quantserve/captures.db\n", encoding="utf-8")

    stdin_lines = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "quantserve_summary", "arguments": {}}}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "quantserve_inspect", "arguments": {"capture_id": "vllm-agent-t2-edit"}}}),
        ]
    ) + "\n"

    # Run from project_dir with no database
    proc = subprocess.run(
        [sys.executable, "-m", "quantserve", "mcp"],
        cwd=str(project_dir),
        input=stdin_lines,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    frames = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(frames) == 3

    expected_missing_db = (project_dir / ".quantserve" / "captures.db").resolve()
    sum_res = frames[1]["result"]
    assert sum_res["isError"] is False
    sum_data = sum_res["structuredContent"]
    assert sum_data["verdict"] == "NO_DATA"
    assert sum_data["db_path"] == str(expected_missing_db)
    assert sum_data["db_exists"] is False
    assert "--db" in sum_data["hint"] and "--config" in sum_data["hint"]
    assert str(expected_missing_db) in sum_data["verdict_summary"]

    insp_res = frames[2]["result"]
    assert insp_res["isError"] is True
    insp_err = json.loads(insp_res["content"][0]["text"])["error"]
    assert str(expected_missing_db) in insp_err
    assert "--db" in insp_err and "--config" in insp_err

    # Crucially: no .quantserve directory or database file was created in project_dir
    assert not (project_dir / ".quantserve").exists()

    # Running MCP from project_dir with --config pointing to studio_dir reads Studio's DB cleanly
    proc_cfg = subprocess.run(
        [sys.executable, "-m", "quantserve", "mcp", "--config", str(studio_cfg)],
        cwd=str(project_dir),
        input=stdin_lines,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc_cfg.returncode == 0, proc_cfg.stderr
    cfg_frames = [json.loads(ln) for ln in proc_cfg.stdout.splitlines() if ln.strip()]
    assert cfg_frames[1]["result"]["structuredContent"]["compared"] == 36
    assert cfg_frames[2]["result"]["isError"] is False
    assert cfg_frames[2]["result"]["structuredContent"]["id"] == "vllm-agent-t2-edit"
    assert not (project_dir / ".quantserve").exists()


@pytest.mark.asyncio
async def test_mcp_server_observes_database_created_after_startup(tmp_path: Path):
    """A read-only MCP server started before Studio creates the DB sees captures once the DB appears."""
    db_path = tmp_path / ".quantserve" / "captures.db"
    server = QuantServeMCPServer(config=ShadowConfig(db_path=str(db_path)))
    try:
        r1 = await server.handle_request(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "quantserve_summary", "arguments": {}}}
        )
        assert r1["result"]["structuredContent"]["verdict"] == "NO_DATA"
        assert r1["result"]["structuredContent"]["db_exists"] is False
        assert not db_path.parent.exists()

        # Studio later creates and populates the DB
        writer = CaptureStore(db_path)
        try:
            load_demo_dataset(writer)
        finally:
            writer.close()

        r2 = await server.handle_request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "quantserve_summary", "arguments": {}}}
        )
        assert r2["result"]["structuredContent"]["compared"] == 36
    finally:
        server.store.close()


def test_status_on_existing_empty_db_reports_path_and_db_exists_true(tmp_path: Path, capsys):
    empty_db = tmp_path / "empty.db"
    store = CaptureStore(empty_db)
    store.close()

    assert cli_main(["status", "--db", str(empty_db), "--agent"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["verdict"] == "NO_DATA"
    assert data["db_path"] == str(empty_db.resolve())
    assert data["db_exists"] is True
    assert "--db" in data["hint"] and "--config" in data["hint"]
    assert str(empty_db.resolve()) in data["verdict_summary"]


def test_workflow_reads_leave_a_missing_database_absent(tmp_path: Path):
    db_path = tmp_path / "missing" / "captures.db"
    store = CaptureStore(db_path, create=False)
    try:
        assert store.get_workflow_breakdown()["total_workflows"] == 0
        assert store.get_workflow_live_verify_stats("workflow", "candidate")["compared"] == 0
        assert not db_path.parent.exists()
    finally:
        store.close()
