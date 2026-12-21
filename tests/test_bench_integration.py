"""Real end-to-end HTTP/SSE server integration tests for benchmarking, telemetry, and probes."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import threading
import time
from typing import Any, Dict, Tuple

import pytest

from quantserve.bench.runner import run_benchmark
from quantserve.bench.telemetry import parse_prometheus_metrics


def _start_local_openai_server(
    mode: str = "healthy",
    reject_stream_options: bool = False,
    token_delay_s: float = 0.005,
    fail_every_n: int = 0,
) -> Tuple[ThreadingHTTPServer, str]:
    """Spin up a real local HTTP/SSE OpenAI-compatible server for true network integration testing."""
    state = {"req_count": 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # Keep test output clean

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": "Qwen/Qwen2.5-7B-Instruct"}]})
                return
            if self.path == "/metrics":
                metrics = (
                    "# HELP vllm:kv_cache_usage_perc KV cache usage\n"
                    'vllm:kv_cache_usage_perc{model_name="qwen"} 0.42\n'
                    'vllm:gpu_prefix_cache_hit_rate{model_name="qwen"} 0.65\n'
                    'vllm:num_requests_waiting{model_name="qwen"} 3\n'
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(metrics)))
                self.end_headers()
                self.wfile.write(metrics)
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))

            if reject_stream_options and "stream_options" in body:
                self._send_json(400, {"error": "stream_options not supported"})
                return

            with lock:
                state["req_count"] += 1
                curr_n = state["req_count"]

            if fail_every_n > 0 and (curr_n % fail_every_n == 0):
                self._send_json(500, {"error": "simulated backend OOM"})
                return

            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                tokens = ["The", " billing", " ledger", " uses", " 24h", " Redis", " TTL", "."]
                time.sleep(token_delay_s * 2)  # Simulated prefill TTFT
                for tok in tokens:
                    chunk = {
                        "id": f"chatcmpl-{curr_n}",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(token_delay_s)

                usage_chunk = {
                    "id": f"chatcmpl-{curr_n}",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 95, "completion_tokens": len(tokens), "total_tokens": 95 + len(tokens)},
                }
                self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            # Non-streaming response tailored to probe prompts
            messages = body.get("messages", [])
            user_text = str(messages[-1].get("content", "")) if messages else ""
            tools = body.get("tools")

            if tools:
                if mode == "degraded":
                    # Simulate classic 4-bit / broken vLLM parser leaking raw markup into content
                    msg = {"role": "assistant", "content": '<tool_call>{"name": "query_orders"}</tool_call>'}
                elif "cust_8841" in user_text:
                    msg = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "query_orders",
                                    "arguments": json.dumps({"customer_id": "cust_8841", "status": "cancelled", "limit": 5}),
                                },
                            }
                        ],
                    }
                elif "billing-api" in user_text:
                    msg = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "create_incident",
                                    "arguments": json.dumps(
                                        {
                                            "service": "billing-api",
                                            "severity": "sev1",
                                            "summary": "Checkout latency spiked to 9s",
                                            "notify_oncall": True,
                                        }
                                    ),
                                },
                            }
                        ],
                    }
                else:
                    msg = {"role": "assistant", "content": "TCP is connection-oriented and reliable, while UDP is connectionless."}
            elif "INV-2026-042" in user_text:
                if mode == "degraded":
                    msg = {"role": "assistant", "content": '```json\n{"invoice_id": "INV-2026-042"}\n```'}
                else:
                    msg = {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "invoice_id": "INV-2026-042",
                                "currency": "USD",
                                "items": [
                                    {"sku": "GPU-HR", "qty": 2, "unit_price": 50.0},
                                    {"sku": "STORAGE", "qty": 5, "unit_price": 5.0},
                                ],
                                "total": 125.0,
                            }
                        ),
                    }
            elif 'timeout "upstream"' in user_text:
                if mode == "degraded":
                    msg = {"role": "assistant", "content": "not valid json"}
                else:
                    msg = {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "status": "degraded",
                                "error_message": 'upstream failed: timeout "upstream" after 30s',
                                "tags": ["api", "latency"],
                            }
                        ),
                    }
            elif "PRIMARY_SECRET" in user_text:
                if mode == "degraded":
                    msg = {"role": "assistant", "content": "QS-WRONG-0000"}
                else:
                    m = re.search(r"QS-[A-Z]+-\d+", user_text)
                    msg = {"role": "assistant", "content": m.group(0) if m else "UNKNOWN"}
            elif "merge_intervals" in user_text:
                if mode == "degraded":
                    msg = {"role": "assistant", "content": "def merge_intervals(intervals):\n    return intervals"}
                else:
                    msg = {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            "def merge_intervals(intervals):\n"
                            "    if not intervals:\n"
                            "        return []\n"
                            "    intervals = sorted(intervals)\n"
                            "    out = [intervals[0][:]]\n"
                            "    for s, e in intervals[1:]:\n"
                            "        if s <= out[-1][1]:\n"
                            "            out[-1][1] = max(out[-1][1], e)\n"
                            "        else:\n"
                            "            out.append([s, e])\n"
                            "    return out\n"
                            "```"
                        ),
                    }
            elif "decode_rle" in user_text:
                if mode == "degraded":
                    msg = {"role": "assistant", "content": "def decode_rle(s):\n    return s"}
                else:
                    msg = {
                        "role": "assistant",
                        "content": (
                            "def decode_rle(s):\n"
                            "    out, num = [], ''\n"
                            "    for ch in s:\n"
                            "        if ch.isdigit():\n"
                            "            num += ch\n"
                            "        else:\n"
                            "            out.append(ch * int(num))\n"
                            "            num = ''\n"
                            "    return ''.join(out)\n"
                        ),
                    }
            else:
                msg = {"role": "assistant", "content": "SELECT COUNT(*) FROM accounts WHERE status = 'active';"}

            self._send_json(
                200,
                {
                    "id": f"chatcmpl-{curr_n}",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 60, "completion_tokens": 25, "total_tokens": 85},
                },
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def test_parse_prometheus_metrics():
    sample = (
        "# comment\n"
        'vllm:kv_cache_usage_perc{engine="0"} 0.35\n'
        'vllm:kv_cache_usage_perc{engine="1"} 0.62\n'
        'vllm:num_requests_waiting{engine="0"} 5\n'
    )
    parsed = parse_prometheus_metrics(sample)
    assert parsed["vllm:kv_cache_usage_perc"] == pytest.approx(0.62)
    assert parsed["vllm:num_requests_waiting"] == 5.0


@pytest.mark.asyncio
async def test_live_bench_healthy_server_with_all_probes_and_prometheus():
    server, url = _start_local_openai_server(mode="healthy", token_delay_s=0.004)
    try:
        report = await run_benchmark(
            base_url=url,
            label="Qwen2.5-7B FP8",
            quantization="fp8",
            kv_cache_dtype="auto",
            profile="agentic",
            num_requests=6,
            warmup_requests=2,
            concurrency=3,
            hourly_rate_usd=1.15,
            probes=["all"],
            probe_tier="fast",
            collect_local_gpu=False,
            collect_prometheus=True,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert report.measurement_type == "measured_live"
    assert report.model == "Qwen/Qwen2.5-7B-Instruct"
    assert report.engine == "vllm"
    assert report.serving.warmup_requests_excluded == 2
    assert report.serving.total_requests == 6
    assert report.serving.successful_requests == 6
    assert report.serving.failed_requests == 0
    assert report.serving.ttft_p95_ms is not None and report.serving.ttft_p95_ms > 0
    assert report.serving.tpot_p95_ms is not None and report.serving.tpot_p95_ms > 0
    assert report.serving.output_tokens_per_s > 0
    assert report.serving.cost_per_1m_output_tokens_usd is not None and report.serving.cost_per_1m_output_tokens_usd > 0

    # Prometheus telemetry scraped cleanly
    assert report.telemetry.prometheus_scraped is True
    assert report.telemetry.kv_cache_usage_peak_pct == pytest.approx(42.0)
    assert report.telemetry.prefix_cache_hit_rate_pct == pytest.approx(65.0)
    assert report.telemetry.max_requests_waiting == 3

    # All 4 quantization canary probes executed and passed 100%
    assert report.quality is not None
    assert report.quality.overall_pass_rate == 1.0
    assert set(report.quality.suites.keys()) == {"tool_calling", "json_schema", "long_context", "coding_canary"}


@pytest.mark.asyncio
async def test_live_bench_catches_degraded_quant_and_stream_options_fallback():
    server, url = _start_local_openai_server(
        mode="degraded",
        reject_stream_options=True,
        token_delay_s=0.002,
    )
    try:
        report = await run_benchmark(
            base_url=url,
            label="Qwen2.5-7B Broken-Q4",
            quantization="awq",
            num_requests=4,
            warmup_requests=1,
            concurrency=2,
            probes=["all"],
            probe_tier="fast",
            collect_local_gpu=False,
            collect_prometheus=False,
        )
    finally:
        server.shutdown()
        server.server_close()

    # Streaming fallback worked cleanly even though stream_options was rejected
    assert report.serving.successful_requests == 4
    assert report.serving.failed_requests == 0

    # All 4 quality probes detected the degradation!
    assert report.quality is not None
    assert report.quality.overall_pass_rate == 0.0
    for suite in report.quality.suites.values():
        assert suite.pass_rate == 0.0


@pytest.mark.asyncio
async def test_live_bench_records_http_500_failures():
    server, url = _start_local_openai_server(mode="healthy", fail_every_n=2, token_delay_s=0.001)
    try:
        report = await run_benchmark(
            base_url=url,
            num_requests=4,
            warmup_requests=0,
            concurrency=1,
            probes=["none"],
            collect_local_gpu=False,
            collect_prometheus=False,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert report.serving.total_requests == 4
    assert report.serving.failed_requests == 2
    assert report.serving.error_rate_pct == 50.0
    # --probes none means quality was not measured, not that it scored 0%.
    assert report.quality is None


@pytest.mark.asyncio
async def test_live_bench_with_trace_replay_and_custom_dataset(tmp_path):
    dataset = tmp_path / "my_probes.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "sql_check",
                "prompt": "Return a SQL SELECT query counting active accounts.",
                "contains": ["SELECT", "accounts"],
                "not_contains": ["DROP"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    server, url = _start_local_openai_server(mode="healthy", token_delay_s=0.001)
    try:
        report = await run_benchmark(
            base_url=url,
            trace_file="traces/coding_assistant.jsonl",
            num_requests=3,
            warmup_requests=1,
            concurrency=2,
            probes=["none"],
            custom_probe_dataset=str(dataset),
            collect_local_gpu=False,
            collect_prometheus=False,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert report.serving.successful_requests == 3
    assert report.quality is not None
    assert "custom" in report.quality.suites
    assert report.quality.suites["custom"].pass_rate == 1.0

