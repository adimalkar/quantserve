"""Live HTTP/SSE tests for gradual Canary traffic split and automatic fallback to Primary."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Dict, Tuple

from aiohttp.test_utils import TestClient, TestServer
import pytest

from quantserve.shadow.config import EndpointTarget, ShadowConfig
from quantserve.shadow.proxy import create_shadow_app
from quantserve.shadow.store import CaptureStore


def _start_server(tag: str, fail: bool = False) -> Tuple[ThreadingHTTPServer, str, Dict[str, int]]:
    counters = {"calls": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            counters["calls"] += 1
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if fail:
                raw = json.dumps({"error": {"message": f"{tag} overloaded"}}).encode("utf-8")
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                ev = {"id": f"cmpl-{tag}", "choices": [{"index": 0, "delta": {"content": f"hello-from-{tag}"}, "finish_reason": "stop"}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
                return

            raw = json.dumps(
                {
                    "id": f"cmpl-{tag}",
                    "model": body.get("model", tag),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": f"hello-from-{tag}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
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
    return srv, f"http://127.0.0.1:{port}/v1", counters


@pytest.mark.asyncio
async def test_canary_live_split_and_auto_fallback(tmp_path: Path):
    p_srv, p_url, p_cnt = _start_server("primary", fail=False)
    c_srv, c_url, c_cnt = _start_server("canary", fail=False)
    bad_srv, bad_url, bad_cnt = _start_server("broken_canary", fail=True)
    store = CaptureStore(tmp_path / "canary.db")

    try:
        cfg = ShadowConfig(
            primary=EndpointTarget(label="Primary", base_url=p_url, model="gpt-4o"),
            candidates=[EndpointTarget(label="Canary", base_url=c_url, model="qwen-fp8")],
            canary_weight=1.0,
            canary_fallback_to_primary=True,
            db_path=str(tmp_path / "canary.db"),
        )
        app = create_shadow_app(config=cfg, store=store)

        async with TestClient(TestServer(app)) as client:
            # 1. canary_weight=1.0 routes live non-streaming & streaming directly to Candidate
            r1 = await client.post("/v1/chat/completions", json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
            assert r1.status == 200
            assert r1.headers["X-QuantServe-Route"] == "canary"
            assert (await r1.json())["choices"][0]["message"]["content"] == "hello-from-canary"

            r2 = await client.post("/v1/chat/completions", json={"model": "gpt-4o", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
            assert r2.status == 200
            assert r2.headers["X-QuantServe-Route"] == "canary"
            assert "hello-from-canary" in await r2.text()
            assert c_cnt["calls"] == 2
            assert p_cnt["calls"] == 0

            # 2. Switch candidate to failing server via /api/config -> auto-fallback to Primary keeps 200 OK!
            await client.post(
                "/api/config",
                json={
                    "candidates": [{"label": "Broken Canary", "base_url": bad_url, "model": "bad"}],
                    "canary_weight": 1.0,
                    "canary_fallback_to_primary": True,
                },
            )
            r3 = await client.post("/v1/chat/completions", headers={"X-QuantServe-Session": "fallback"}, json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
            assert r3.status == 200
            assert r3.headers["X-QuantServe-Route"] == "canary-fallback-primary"
            assert (await r3.json())["choices"][0]["message"]["content"] == "hello-from-primary"
            row = next(s for s in store.list_sessions() if s["session_id"] == "fallback")
            assert row["turns"] == 1
            assert row["errors"] == 0
            assert row["fallback_count"] == 1
            assert row["route"] == "canary-fallback-primary"
            assert row["label"] == "Primary" and row["model"] == "gpt-4o"
            assert bad_cnt["calls"] == 1
            assert p_cnt["calls"] == 1

            # 3. Streaming fallback also works seamlessly
            r4 = await client.post("/v1/chat/completions", headers={"X-QuantServe-Session": "fallback"}, json={"model": "gpt-4o", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
            assert r4.status == 200
            assert r4.headers["X-QuantServe-Route"] == "canary-fallback-primary"
            assert "hello-from-primary" in await r4.text()

            row = next(s for s in store.list_sessions() if s["session_id"] == "fallback")
            assert row["turns"] == row["fallback_count"] == 2
            stats = store.get_session_summary()
            assert stats["fallback_count"] == 2
            assert stats["fallback_rate_pct"] == 50.0
            assert stats["canary_sessions"] == stats["fallback_sessions"] == 1

            # 4. Summary reports active canary_weight
            summary = await (await client.get("/api/summary")).json()
            assert summary["canary_weight"] == 1.0
    finally:
        store.close()
        p_srv.shutdown(); p_srv.server_close()
        c_srv.shutdown(); c_srv.server_close()
        bad_srv.shutdown(); bad_srv.server_close()


@pytest.mark.asyncio
async def test_session_sticky_canary_task_outcomes_and_agent_status(tmp_path: Path, capsys):
    """Regression for #71: sticky 30% session canary never mixes models; task outcomes flow to Studio & status --agent."""
    from quantserve.cli.main import main as cli_main

    p_srv, p_url, p_cnt = _start_server("primary", fail=False)
    c_srv, c_url, c_cnt = _start_server("canary", fail=False)
    db_path = tmp_path / "sticky_canary.db"
    store = CaptureStore(db_path)

    try:
        cfg = ShadowConfig(
            primary=EndpointTarget(label="Primary", base_url=p_url, model="deepseek-flash"),
            candidates=[EndpointTarget(label="Local Qwen4", base_url=c_url, model="qwen4-35b")],
            canary_weight=0.30,
            canary_sticky_sessions=True,
            canary_comparison_sample_rate=0.0,
            sample_rate=0.0,  # isolate primary vs canary call counts
            db_path=str(db_path),
        )
        app = create_shadow_app(config=cfg, store=store)

        async with TestClient(TestServer(app)) as client:
            # Verify Studio UI exposes Sessions tab & sticky canary controls
            idx = await (await client.get("/")).text()
            for marker in ("tab-sessions", "session-list", "cfg-canary-sticky", "cfg-canary-compare"):
                assert marker in idx

            # Run 30 distinct multi-turn sessions (3 turns each):
            # half using explicit X-QuantServe-Session, half derived implicitly from system + first user message
            session_routes: Dict[str, set[str]] = {}
            canary_sids: list[str] = []
            for i in range(30):
                base_msgs = [
                    {"role": "system", "content": "You are Hermes agent."},
                    {"role": "user", "content": f"Task #{i}: run diagnostics"},
                ]
                headers = {"X-QuantServe-Session": f"hermes_task_{i}"} if i < 15 else {}
                seen_sid = None
                for turn in range(3):
                    msgs = list(base_msgs)
                    if turn > 0:
                        msgs.append({"role": "assistant", "content": f"step {turn}"})
                        msgs.append({"role": "user", "content": f"continue step {turn}"})
                    resp = await client.post(
                        "/v1/chat/completions",
                        headers=headers,
                        json={"model": "quantserve", "messages": msgs},
                    )
                    assert resp.status == 200
                    sid = resp.headers["X-QuantServe-Session"]
                    rt = resp.headers["X-QuantServe-Route"]
                    if seen_sid is None:
                        seen_sid = sid
                    else:
                        assert sid == seen_sid
                    session_routes.setdefault(sid, set()).add(rt)
                assert seen_sid is not None
                if "canary" in session_routes[seen_sid]:
                    canary_sids.append(seen_sid)

            # ZERO sessions ever mixed primary and canary mid-session!
            assert len(session_routes) == 30
            for sid, routes in session_routes.items():
                assert len(routes) == 1, f"Session {sid} mixed routes: {routes}"

            # Roughly 30% of sessions routed to canary (out of 30 sessions, expect between 3 and 18)
            assert 3 <= len(canary_sids) <= 18
            # Primary was NEVER called for canary turns (canary_comparison_sample_rate=0.0)
            assert c_cnt["calls"] == len(canary_sids) * 3
            assert p_cnt["calls"] == (30 - len(canary_sids)) * 3

            # Verify /api/sessions lists all 30 sessions with turns=3
            sess_api = await (await client.get("/api/sessions?limit=50")).json()
            assert len(sess_api["sessions"]) == 30
            assert all(s["turns"] == 3 for s in sess_api["sessions"])

            # Mark outcomes: first canary session via Studio API, second via CLI `quantserve task mark`
            r_mark = await client.post(
                f"/api/sessions/{canary_sids[0]}/outcome",
                json={"outcome": "pass", "note": "Completed cleanly"},
            )
            assert r_mark.status == 200
            rc_mark = cli_main(["task", "mark", canary_sids[1], "fail", "--db", str(db_path)])
            assert rc_mark == 0
            capsys.readouterr()

            # Verify `quantserve status --agent` reports task-level canary success!
            rc_st = cli_main(["status", "--db", str(db_path), "--agent"])
            assert rc_st == 0
            agent_out = json.loads(capsys.readouterr().out)
            assert "canary_tasks" in agent_out
            ct = agent_out["canary_tasks"]
            assert ct["sessions"] == len(canary_sids)
            assert ct["passed"] == 1
            assert ct["failed"] == 1
            assert ct["pass_rate_pct"] == 50.0
    finally:
        store.close()
        p_srv.shutdown(); p_srv.server_close()
        c_srv.shutdown(); c_srv.server_close()


def test_mixed_session_is_not_a_canary_pass(tmp_path: Path):
    store = CaptureStore(tmp_path / "mixed.db")
    try:
        store.record_session_turn("mixed", "canary-fallback-primary", "primary-model")
        store.record_session_turn("mixed", "canary", "candidate-model")
        store.set_session_outcome("mixed", "pass")
        row = store.list_sessions()[0]
        assert row["turns"] == 2 and row["fallback_count"] == 1
        assert row["model"] == "candidate-model" and row["route"] == "canary"
        stats = store.get_session_summary()
        assert stats["fallback_sessions"] == 1
        assert stats["canary_passed"] == stats["canary_sessions"] == 0
    finally:
        store.close()
