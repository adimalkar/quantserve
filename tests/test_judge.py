"""Tests for opt-in AI Judge on ambiguous plain-text shadow diffs."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Dict, Tuple

from aiohttp.test_utils import TestClient, TestServer
import pytest

from quantserve.cli.main import main as cli_main
from quantserve.shadow.config import EndpointTarget, ShadowConfig
from quantserve.shadow.demo_data import load_demo_dataset
from quantserve.shadow.judge import parse_judge_json, run_judge_on_ambiguous
from quantserve.shadow.proxy import create_shadow_app
from quantserve.shadow.store import CaptureStore


def _start_judge_server() -> Tuple[ThreadingHTTPServer, str, Dict[str, int]]:
    counters = {"calls": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            counters["calls"] += 1
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = str(body["messages"][-1]["content"])
            if "refund window" in prompt.lower():
                verdict = {"verdict": "acceptable", "score": 0.95, "reason": "Both state the 14-day annual refund policy."}
            else:
                verdict = {"verdict": "regression", "score": 0.35, "reason": "Candidate omitted index-only range scan detail."}
            raw = json.dumps(
                {
                    "id": "judge-1",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(verdict)}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 25},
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


def test_parse_judge_json_handles_raw_and_fenced():
    raw = parse_judge_json('{"verdict": "acceptable", "score": 0.9, "reason": "Equivalent"}')
    assert raw["verdict"] == "acceptable" and raw["score"] == 0.9
    fenced = parse_judge_json('```json\n{"verdict": "regression", "score": 0.2, "reason": "Dropped constraint"}\n```')
    assert fenced["verdict"] == "regression"
    with pytest.raises(ValueError):
        parse_judge_json('{"verdict": "maybe", "score": 0.5}')


@pytest.mark.asyncio
async def test_judge_skips_json_and_tools_judges_text_and_caches(tmp_path: Path):
    srv, url, counters = _start_judge_server()
    db_path = tmp_path / "judge.db"
    store = CaptureStore(db_path)
    try:
        load_demo_dataset(store)
        # Only plain-text non-JSON non-tool rows with similarity <= 0.85 should be selected
        ambiguous = store.list_ambiguous_text_pairs(candidate_label="Qwen2.5-32B FP8", max_similarity=0.85, limit=20)
        assert len(ambiguous) > 0
        # Ensure strict JSON & tool rows (demo_001, demo_002) were skipped automatically!
        selected_ids = {r["capture_id"] for r in ambiguous}
        assert "demo_001" not in selected_ids
        assert "demo_002" not in selected_ids

        cfg = ShadowConfig(
            primary=EndpointTarget(label="Judge Primary", base_url=url, model="judge-model"),
            db_path=str(db_path),
            use_cache=True,
        )
        res = await run_judge_on_ambiguous(
            store=store,
            config=cfg,
            candidate_label="Qwen2.5-32B FP8",
            max_similarity=0.85,
            limit=10,
        )
        assert res["judged"] == len(ambiguous)
        assert res["acceptable"] >= 1
        assert res["regressions"] >= 1
        assert counters["calls"] == len(ambiguous)

        # Running judge a second time selects 0 because already-judged rows are skipped!
        res2 = await run_judge_on_ambiguous(
            store=store,
            config=cfg,
            candidate_label="Qwen2.5-32B FP8",
            max_similarity=0.85,
            limit=10,
        )
        assert res2["judged"] == 0
        assert counters["calls"] == len(ambiguous)

        # REST API /api/judge works cleanly too
        app = create_shadow_app(config=cfg, store=store)
        async with TestClient(TestServer(app)) as client:
            api_res = await (
                await client.post("/api/judge", json={"candidate": "Qwen2.5-32B AWQ (4-bit)", "limit": 5})
            ).json()
            assert api_res["ok"] is True and api_res["judged"] >= 1
    finally:
        store.close()
        srv.shutdown()
        srv.server_close()


def test_judge_cli_agent_command(tmp_path: Path, capsys):
    srv, url, _counters = _start_judge_server()
    db_path = tmp_path / "judge_cli.db"
    store = CaptureStore(db_path)
    load_demo_dataset(store)
    store.close()
    try:
        rc = cli_main(
            [
                "judge",
                "--db",
                str(db_path),
                "--candidate",
                "Qwen2.5-32B FP8",
                "--judge-url",
                url,
                "--judge-model",
                "judge-model",
                "--agent",
            ]
        )
        out = json.loads(capsys.readouterr().out)
        assert out["judged"] >= 1
        assert rc == (0 if out["regressions"] == 0 else 1)
    finally:
        srv.shutdown()
        srv.server_close()
