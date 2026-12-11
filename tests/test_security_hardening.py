"""Security hardening tests: CSRF, DNS rebinding, env-var allowlist, admin token, canary key isolation & CORS."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Tuple

from aiohttp.test_utils import TestClient, TestServer
import pytest

from quantserve.shadow.config import EndpointTarget, ShadowConfig
from quantserve.shadow.proxy import create_shadow_app
from quantserve.shadow.store import CaptureStore


def _start_header_spy_server() -> Tuple[ThreadingHTTPServer, str, List[Dict[str, str]]]:
    seen_headers: List[Dict[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            seen_headers.append({k.lower(): v for k, v in self.headers.items()})
            raw = json.dumps(
                {
                    "id": "cmpl-spy",
                    "model": "spy-model",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}/v1", seen_headers


@pytest.mark.asyncio
async def test_api_blocks_csrf_dns_rebinding_env_exfil_and_supports_admin_token(tmp_path: Path, monkeypatch):
    store = CaptureStore(tmp_path / "sec.db")
    cfg = ShadowConfig(db_path=str(tmp_path / "sec.db"), host="127.0.0.1")
    app = create_shadow_app(config=cfg, store=store)

    try:
        async with TestClient(TestServer(app)) as client:
            # 1. Cross-origin Origin header blocked on /api/*
            r_orig = await client.post(
                "/api/config",
                json={"sample_rate": 0.5},
                headers={"Origin": "https://evil.example"},
            )
            assert r_orig.status == 403

            # 2. Cross-site Sec-Fetch-Site blocked on /api/*
            r_sfs = await client.get("/api/summary", headers={"Sec-Fetch-Site": "cross-site"})
            assert r_sfs.status == 403

            # 3. text/plain no-cors JSON CSRF payload rejected with 415
            r_ct = await client.post(
                "/api/config",
                data=json.dumps({"sample_rate": 0.5}),
                headers={"Content-Type": "text/plain"},
            )
            assert r_ct.status == 415

            # 4. DNS rebinding Host header rejected with 403 when bound to loopback
            r_host = await client.get("/api/summary", headers={"Host": "attacker.example:8080"})
            assert r_host.status == 403

            # 5. OPTIONS on /api/* rejected (no permissive CORS on admin API)
            r_opt_api = await client.options("/api/config")
            assert r_opt_api.status == 403
            r_sum = await client.get("/api/summary")
            assert r_sum.status == 200
            assert "Access-Control-Allow-Origin" not in r_sum.headers

            # 6. Arbitrary host env vars rejected in /api/config (prevents AWS_SECRET_ACCESS_KEY exfil)
            for bad_env in ("AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "HOME", "SSH_AUTH_SOCK"):
                r_bad = await client.post(
                    "/api/config",
                    json={"primary": {"label": "P", "base_url": "https://api.openai.com/v1", "model": "gpt-4o", "api_key_env": bad_env}},
                )
                assert r_bad.status == 400, f"{bad_env} should have been rejected"

            # Valid *_API_KEY env var & empty env var succeed cleanly
            r_ok = await client.post(
                "/api/config",
                json={
                    "primary": {"label": "P", "base_url": "https://openrouter.ai/api/v1", "model": "openai/gpt-4o", "api_key_env": "OPENROUTER_API_KEY"},
                    "candidates": [{"label": "Local", "base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:14b", "api_key_env": ""}],
                },
            )
            assert r_ok.status == 200

            # Invalid Pydantic value returns HTTP 400 (not HTTP 500)
            r_val = await client.post("/api/config", json={"sample_rate": 99.0})
            assert r_val.status == 400

            # 7. Optional QUANTSERVE_ADMIN_TOKEN protects /api/* while keeping /api/health accessible
            monkeypatch.setenv("QUANTSERVE_ADMIN_TOKEN", "top-secret-admin-token")
            assert (await client.get("/api/health")).status == 200
            assert (await client.get("/api/summary")).status == 401
            assert (await client.get("/api/summary", headers={"Authorization": "Bearer wrong"})).status == 401
            assert (await client.get("/api/summary", headers={"Authorization": "Bearer top-secret-admin-token"})).status == 200
            assert (await client.get("/api/summary", headers={"X-QuantServe-Token": "top-secret-admin-token"})).status == 200
    finally:
        store.close()


@pytest.mark.asyncio
async def test_canary_does_not_leak_primary_auth_header_and_v1_cors_works(tmp_path: Path):
    srv, spy_url, seen_headers = _start_header_spy_server()
    store = CaptureStore(tmp_path / "canary_sec.db")
    # Primary uses `localhost` hostname while Canary uses `127.0.0.1` (distinct hostnames, no candidate key)
    primary_url = spy_url.replace("127.0.0.1", "localhost")
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Primary", base_url=primary_url, model="gpt-4o"),
        candidates=[EndpointTarget(label="Local Canary", base_url=spy_url, model="local-qwen")],
        canary_weight=1.0,
        canary_fallback_to_primary=False,
        db_path=str(tmp_path / "canary_sec.db"),
    )
    app = create_shadow_app(config=cfg, store=store)

    try:
        async with TestClient(TestServer(app)) as client:
            # 1. /v1/* supports OPTIONS CORS preflight cleanly
            opt = await client.options("/v1/chat/completions")
            assert opt.status == 204
            assert opt.headers.get("Access-Control-Allow-Origin") == "*"
            assert "Authorization" in opt.headers.get("Access-Control-Allow-Headers", "")

            # 2. Canary on a different host must NOT receive caller's Primary Authorization token!
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-primary-secret-do-not-leak"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status == 200
            assert resp.headers.get("Access-Control-Allow-Origin") == "*"
            assert resp.headers.get("X-QuantServe-Route") == "canary"
            assert len(seen_headers) == 1
            assert "authorization" not in seen_headers[0]
    finally:
        store.close()
        srv.shutdown()
        srv.server_close()


def test_action_yml_has_no_shell_interpolation_of_untrusted_inputs():
    import yaml

    root = Path(__file__).resolve().parent.parent
    action = yaml.safe_load((root / "action.yml").read_text(encoding="utf-8"))
    for step in action["runs"]["steps"]:
        run_script = step.get("run") or ""
        assert "${{ inputs." not in run_script, f"Unsafe input interpolation in step {step.get('name')}"
        assert "${{ steps." not in run_script, f"Unsafe step-output interpolation in step {step.get('name')}"
        assert "${{ github.event." not in run_script, f"Unsafe event interpolation in step {step.get('name')}"


def test_coding_canary_sandbox_scrubs_env_and_cli_requires_allow_code_exec(monkeypatch, capsys):
    from quantserve.cli.main import main as cli_main
    from quantserve.probes.coding_canary import _execute_code_isolated

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-must-not-leak-to-probe")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret-must-not-leak")

    ok, err = _execute_code_isolated(
        "import os\nassert 'OPENAI_API_KEY' not in os.environ\nassert 'AWS_SECRET_ACCESS_KEY' not in os.environ\n",
        "assert True",
    )
    assert ok is True, f"Sandbox leaked host env or failed: {err}"

    # Verify child cwd is an isolated temp dir (not the workspace repo)
    repo_cwd = str(Path.cwd())
    ok_cwd, err_cwd = _execute_code_isolated(
        f"import os\nassert os.getcwd() != {repo_cwd!r}\n",
        "assert True",
    )
    assert ok_cwd is True, f"Sandbox used host cwd: {err_cwd}"

    # CLI must refuse --probes coding_canary without explicit --allow-code-exec
    rc = cli_main(["bench", "http://127.0.0.1:1", "--probes", "coding_canary"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "--allow-code-exec" in captured.err


@pytest.mark.asyncio
async def test_pii_redaction_covers_cache_upload_playground_and_cache_key_params(tmp_path: Path):
    import asyncio
    import sqlite3

    from quantserve.shadow.proxy import STATE_KEY
    from quantserve.shadow.store import make_cache_key

    # 1. make_cache_key must distinguish max_tokens, response_format, and tool_choice
    msgs = [{"role": "user", "content": "hi"}]
    k_base = make_cache_key("http://x/v1", "m", msgs)
    k_mt = make_cache_key("http://x/v1", "m", msgs, max_tokens=100)
    k_rf = make_cache_key("http://x/v1", "m", msgs, response_format={"type": "json_object"})
    k_tc = make_cache_key("http://x/v1", "m", msgs, tool_choice="required")
    assert len({k_base, k_mt, k_rf, k_tc}) == 4

    # 2. Spin up a local mock server returning PII in both content and tool_calls
    pii_email = "alice.secret@example.com"
    pii_key = "sk-live-secret9876543210abcd"

    class PIIHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            raw = json.dumps(
                {
                    "id": "cmpl-pii",
                    "model": "pii-model",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": f"Contact {pii_email} with key {pii_key}",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "send_email",
                                            "arguments": json.dumps({"to": pii_email, "token": pii_key}),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 12},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), PIIHandler)
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    db_path = tmp_path / "pii.db"
    store = CaptureStore(db_path)
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Primary", base_url=url, model="gpt-4o"),
        candidates=[EndpointTarget(label="Cand", base_url=url, model="qwen")],
        db_path=str(db_path),
        redact_pii=True,
        use_cache=True,
        primary_cache_ttl_s=60,
    )
    app = create_shadow_app(config=cfg, store=store)

    try:
        async with TestClient(TestServer(app)) as client:
            # Live proxy request with PII (primary + shadow mirror + cache enabled)
            r1 = await client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": f"Email {pii_email}"}]},
            )
            assert r1.status == 200
            # Live caller still receives uncorrupted primary reply
            assert pii_email in (await r1.json())["choices"][0]["message"]["content"]

            state = app[STATE_KEY]
            if state.bg_tasks:
                await asyncio.gather(*list(state.bg_tasks))

            # Playground + Upload with PII
            assert (await client.post("/api/playground", json={"prompt": f"Check {pii_email}"})).status == 200
            jsonl_line = json.dumps(
                {
                    "messages": [{"role": "user", "content": f"Hi {pii_email}"}],
                    "expected_content": f"Reply for {pii_email} ({pii_key})",
                    "expected_tool_calls": [{"function": {"name": "notify", "arguments": json.dumps({"email": pii_email})}}],
                }
            )
            assert (
                await client.post("/api/upload", json={"filename": "p.jsonl", "content": jsonl_line, "run_replay": False})
            ).status == 200

        # Inspect EVERY row across captures, shadow_results, and response_cache directly in SQLite!
        conn = sqlite3.connect(str(db_path))
        try:
            for tbl in ("captures", "shadow_results", "response_cache"):
                dump = json.dumps(conn.execute(f"SELECT * FROM {tbl}").fetchall())
                assert pii_email not in dump, f"Raw email leaked into SQLite table '{tbl}'"
                assert pii_key not in dump, f"Raw API key leaked into SQLite table '{tbl}'"
        finally:
            conn.close()
    finally:
        store.close()
        srv.shutdown()
        srv.server_close()
