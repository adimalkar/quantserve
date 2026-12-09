"""Tests for Pareto comparison, Markdown/HTML reporting, and CI/CD policy gating."""
from __future__ import annotations

from quantserve.gate.policy import evaluate_gate
from quantserve.reporting.compare import compare_reports
from quantserve.reporting.html_report import render_html_report
from quantserve.reporting.markdown import render_compare_markdown, render_gate_markdown
from quantserve.schemas import (
    BenchReport,
    GatePolicy,
    ProbeCaseResult,
    ProbeSuiteResult,
    QualitySummary,
    ServingMetrics,
    TelemetrySummary,
)


def _make_report(
    label: str,
    quant: str,
    ttft_p95: float,
    tpot_p95: float,
    out_tps: float,
    vram_gb: float,
    tool_rate: float,
    json_rate: float,
    error_rate: float = 0.0,
    ok_reqs: int = 20,
) -> BenchReport:
    tool_suite = ProbeSuiteResult(
        probe_name="tool_calling",
        total_cases=10,
        passed_cases=int(round(tool_rate * 10)),
        pass_rate=tool_rate,
        mean_score=tool_rate,
        cases=[
            ProbeCaseResult(
                case_id="tool_1",
                probe_name="tool_calling",
                passed=tool_rate >= 0.9,
                score=tool_rate,
                latency_ms=42.0,
                failure_reason=None if tool_rate >= 0.9 else "Raw markup leak",
            )
        ],
    )
    json_suite = ProbeSuiteResult(
        probe_name="json_schema",
        total_cases=10,
        passed_cases=int(round(json_rate * 10)),
        pass_rate=json_rate,
        mean_score=json_rate,
    )
    overall = (tool_suite.passed_cases + json_suite.passed_cases) / 20.0
    return BenchReport(
        label=label,
        base_url="http://localhost:8000",
        model="Qwen/Qwen2.5-32B-Instruct",
        quantization=quant,
        serving=ServingMetrics(
            total_requests=20,
            successful_requests=ok_reqs,
            failed_requests=20 - ok_reqs,
            error_rate_pct=error_rate,
            duration_seconds=5.0,
            request_throughput_rps=4.0,
            output_tokens_per_s=out_tps,
            total_tokens_per_s=out_tps * 2.0,
            ttft_p50_ms=ttft_p95 * 0.7,
            ttft_p95_ms=ttft_p95,
            ttft_p99_ms=ttft_p95 * 1.1,
            tpot_p50_ms=tpot_p95 * 0.8,
            tpot_p95_ms=tpot_p95,
            tpot_p99_ms=tpot_p95 * 1.1,
            slo_ttft_ms=500.0,
            slo_tpot_ms=35.0,
            slo_goodput_rps=3.8,
            slo_compliance_pct=95.0,
            cost_per_1m_output_tokens_usd=(
                round(1.15 / (out_tps * 3600) * 1_000_000, 4) if out_tps > 0 else None
            ),
        ),
        telemetry=TelemetrySummary(peak_vram_gb=vram_gb, avg_vram_gb=vram_gb - 0.5, gpu_samples_collected=10),
        quality=QualitySummary(
            overall_pass_rate=overall,
            total_cases=20,
            passed_cases=tool_suite.passed_cases + json_suite.passed_cases,
            suites={"tool_calling": tool_suite, "json_schema": json_suite},
        ),
    )


def test_pareto_frontier_and_reports():
    fp16 = _make_report("BF16 Baseline", "bf16", ttft_p95=320, tpot_p95=28, out_tps=120, vram_gb=42.0, tool_rate=1.0, json_rate=1.0)
    fp8 = _make_report("FP8 TensorCore", "fp8", ttft_p95=240, tpot_p95=19, out_tps=210, vram_gb=24.0, tool_rate=1.0, json_rate=1.0)
    bad_q4 = _make_report("Broken Q4 <script>", "awq", ttft_p95=380, tpot_p95=30, out_tps=150, vram_gb=14.0, tool_rate=0.6, json_rate=0.8)

    comp = compare_reports(fp16, [fp8, bad_q4])
    by_label = {e.label: e for e in comp.entries}
    # FP8 strictly dominates both BF16 and Broken Q4 on throughput, quality, and TTFT!
    assert by_label["FP8 TensorCore"].is_pareto_optimal is True
    assert by_label["BF16 Baseline"].is_pareto_optimal is False
    assert by_label["Broken Q4 <script>"].is_pareto_optimal is False

    md = render_compare_markdown(comp)
    assert "QuantServe Benchmark & Quantization Truth Report" in md
    assert "FP8 TensorCore" in md
    assert "★" in md

    html_doc = render_html_report(comp, raw_reports=[fp16, fp8, bad_q4])
    assert "<!DOCTYPE html>" in html_doc
    assert "<svg" in html_doc
    assert "Quantization Canary Drilldown" in html_doc
    # Ensure HTML escaping prevents raw <script> injection
    assert "<script>" not in html_doc
    assert "&lt;script&gt;" in html_doc


def test_gate_passes_healthy_candidate_and_blocks_tool_collapse():
    base = _make_report("BF16", "bf16", ttft_p95=300, tpot_p95=25, out_tps=150, vram_gb=40.0, tool_rate=1.0, json_rate=1.0)
    good_fp8 = _make_report("FP8", "fp8", ttft_p95=260, tpot_p95=20, out_tps=220, vram_gb=23.0, tool_rate=1.0, json_rate=1.0)
    fast_but_broken_tools = _make_report("Fast AWQ", "awq", ttft_p95=180, tpot_p95=15, out_tps=280, vram_gb=14.0, tool_rate=0.7, json_rate=1.0)

    res_pass = evaluate_gate(base, good_fp8, policy=GatePolicy())
    assert res_pass.passed is True
    assert "✅ PASS" in render_gate_markdown(res_pass)

    # Even though AWQ is almost 2x faster, gate MUST FAIL on tool_calling & overall quality collapse!
    res_fail = evaluate_gate(base, fast_but_broken_tools, policy=GatePolicy())
    assert res_fail.passed is False
    failed_rules = {c.rule for c in res_fail.checks if not c.passed}
    assert "probe:tool_calling" in failed_rules
    assert "overall_quality" in failed_rules
    assert "❌ FAIL" in render_gate_markdown(res_fail)


def test_gate_blocks_latency_vram_and_zero_success_runs():
    base = _make_report("Base", "fp8", ttft_p95=200, tpot_p95=20, out_tps=200, vram_gb=20.0, tool_rate=1.0, json_rate=1.0)
    slow_oom = _make_report("Slow", "fp8", ttft_p95=350, tpot_p95=32, out_tps=120, vram_gb=25.0, tool_rate=1.0, json_rate=1.0, error_rate=5.0)
    policy = GatePolicy(max_vram_increase_gb=2.0)

    res = evaluate_gate(base, slow_oom, policy=policy)
    assert res.passed is False
    failed = {c.rule for c in res.checks if not c.passed}
    assert {"ttft_p95_ms", "tpot_p95_ms", "output_tokens_per_s", "peak_vram_gb", "error_rate_pct"} <= failed

    zero_ok = _make_report("Dead", "fp8", ttft_p95=200, tpot_p95=20, out_tps=0.0, vram_gb=20.0, tool_rate=1.0, json_rate=1.0, error_rate=100.0, ok_reqs=0)
    res_zero = evaluate_gate(base, zero_ok, policy=policy)
    assert res_zero.passed is False
    assert any(c.rule == "measured_evidence" and not c.passed for c in res_zero.checks)
