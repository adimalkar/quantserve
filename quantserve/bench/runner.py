"""Async concurrent benchmark runner aggregating measured SLOs, goodput, and telemetry."""
from __future__ import annotations

import asyncio
import time
from typing import List, Optional

import httpx

from quantserve.bench.client import OpenAICompatClient
from quantserve.bench.telemetry import TelemetryCollector
from quantserve.bench.workloads import WORKLOAD_PROFILES, WorkloadItem, build_workload_items
from quantserve.schemas import BenchReport, QualitySummary, RequestTelemetry, ServingMetrics
from quantserve.workload.fingerprint import percentile


def aggregate_serving_metrics(
    records: List[RequestTelemetry],
    duration_seconds: float,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    hourly_rate_usd: Optional[float] = None,
) -> ServingMetrics:
    """Aggregate measured request telemetry into SLO percentiles, goodput, and $/1M tokens."""
    warmup_count = sum(1 for r in records if r.is_warmup)
    measured = [r for r in records if not r.is_warmup]
    total = len(measured)
    ok_recs = [r for r in measured if r.ok]
    failed = total - len(ok_recs)
    error_rate = (failed / total * 100.0) if total > 0 else 0.0

    dur = max(duration_seconds, 1e-6)
    total_out_tokens = sum(r.completion_tokens for r in ok_recs)
    total_in_tokens = sum(r.prompt_tokens for r in ok_recs)

    output_tps = total_out_tokens / dur
    total_tps = (total_in_tokens + total_out_tokens) / dur
    req_rps = len(ok_recs) / dur

    ttfts = [r.ttft_ms for r in ok_recs if r.ttft_ms is not None]
    tpots = [r.tpot_ms for r in ok_recs if r.tpot_ms is not None]
    e2es = [r.e2e_latency_ms for r in ok_recs if r.e2e_latency_ms is not None]

    slo_compliant = 0
    for r in ok_recs:
        ttft_ok = (r.ttft_ms is not None) and (r.ttft_ms <= slo_ttft_ms)
        tpot_ok = (r.tpot_ms is None) or (r.tpot_ms <= slo_tpot_ms)
        if ttft_ok and tpot_ok:
            slo_compliant += 1

    goodput_rps = slo_compliant / dur
    slo_pct = (slo_compliant / total * 100.0) if total > 0 else 0.0

    cost_per_1m: Optional[float] = None
    if hourly_rate_usd is not None and hourly_rate_usd > 0 and output_tps > 0:
        tokens_per_hour = output_tps * 3600.0
        cost_per_1m = round((hourly_rate_usd / tokens_per_hour) * 1_000_000.0, 4)

    return ServingMetrics(
        total_requests=total,
        warmup_requests_excluded=warmup_count,
        successful_requests=len(ok_recs),
        failed_requests=failed,
        error_rate_pct=round(error_rate, 2),
        duration_seconds=round(dur, 3),
        request_throughput_rps=round(req_rps, 3),
        output_tokens_per_s=round(output_tps, 2),
        total_tokens_per_s=round(total_tps, 2),
        ttft_p50_ms=round(percentile(ttfts, 50), 2) if ttfts else None,
        ttft_p95_ms=round(percentile(ttfts, 95), 2) if ttfts else None,
        ttft_p99_ms=round(percentile(ttfts, 99), 2) if ttfts else None,
        tpot_p50_ms=round(percentile(tpots, 50), 2) if tpots else None,
        tpot_p95_ms=round(percentile(tpots, 95), 2) if tpots else None,
        tpot_p99_ms=round(percentile(tpots, 99), 2) if tpots else None,
        e2e_p50_ms=round(percentile(e2es, 50), 2) if e2es else None,
        e2e_p95_ms=round(percentile(e2es, 95), 2) if e2es else None,
        slo_ttft_ms=slo_ttft_ms,
        slo_tpot_ms=slo_tpot_ms,
        slo_goodput_rps=round(goodput_rps, 3),
        slo_compliance_pct=round(slo_pct, 2),
        cost_per_1m_output_tokens_usd=cost_per_1m,
    )


async def run_benchmark(
    base_url: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    label: Optional[str] = None,
    profile: str = "agentic",
    trace_file: Optional[str] = None,
    num_requests: int = 16,
    warmup_requests: int = 2,
    concurrency: int = 4,
    max_tokens: Optional[int] = None,
    slo_ttft_ms: Optional[float] = None,
    slo_tpot_ms: Optional[float] = None,
    hourly_rate_usd: Optional[float] = None,
    quantization: Optional[str] = None,
    kv_cache_dtype: Optional[str] = None,
    probes: Optional[List[str]] = None,
    custom_probe_dataset: Optional[str] = None,
    probe_tier: str = "fast",
    collect_local_gpu: bool = True,
    collect_prometheus: bool = True,
    timeout_s: float = 120.0,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> BenchReport:
    """Execute a live serving benchmark + optional quantization-canary quality probes."""
    if num_requests <= 0:
        raise ValueError("num_requests must be positive")
    if concurrency <= 0:
        raise ValueError("concurrency must be positive")
    if warmup_requests < 0:
        raise ValueError("warmup_requests must be non-negative")

    prof_spec = WORKLOAD_PROFILES.get(profile.strip().lower(), WORKLOAD_PROFILES["agentic"])
    eff_slo_ttft = slo_ttft_ms if slo_ttft_ms is not None else prof_spec.default_slo_ttft_ms
    eff_slo_tpot = slo_tpot_ms if slo_tpot_ms is not None else prof_spec.default_slo_tpot_ms

    async with OpenAICompatClient(
        base_url=base_url,
        api_key=api_key,
        timeout_s=timeout_s,
        transport=transport,
    ) as client:
        resolved_model = model
        if not resolved_model:
            models = await client.list_models()
            if not models:
                raise RuntimeError(f"Server at {base_url} returned no models from /v1/models; pass --model explicitly.")
            resolved_model = models[0]

        engine_name = await client.detect_engine()

        all_items: List[WorkloadItem] = build_workload_items(
            profile=profile,
            num_requests=warmup_requests + num_requests,
            trace_file=trace_file,
            max_tokens_override=max_tokens,
        )
        warmup_items = all_items[:warmup_requests]
        measured_items = all_items[warmup_requests:]

        # 1. Warmup phase (excluded from measured latency/throughput)
        warmup_records: List[RequestTelemetry] = []
        for item in warmup_items:
            rec = await client.stream_chat_benchmark(
                request_id=f"warmup-{item.request_id}",
                model=resolved_model,
                messages=item.messages,
                max_tokens=min(item.max_tokens, 32),
                is_warmup=True,
            )
            warmup_records.append(rec)

        # 2. Measured concurrent load phase with live GPU & Prometheus telemetry
        telemetry_collector = TelemetryCollector(
            client=client,
            collect_local_gpu=collect_local_gpu,
            collect_prometheus=collect_prometheus,
        )
        sem = asyncio.Semaphore(concurrency)

        async def _bounded_run(item: WorkloadItem) -> RequestTelemetry:
            async with sem:
                return await client.stream_chat_benchmark(
                    request_id=item.request_id,
                    model=resolved_model,
                    messages=item.messages,
                    max_tokens=item.max_tokens,
                    is_warmup=False,
                )

        await telemetry_collector.start()
        t0 = time.perf_counter()
        measured_records = list(await asyncio.gather(*(_bounded_run(item) for item in measured_items)))
        duration_s = time.perf_counter() - t0
        telemetry_summary = await telemetry_collector.stop()

        serving = aggregate_serving_metrics(
            records=warmup_records + measured_records,
            duration_seconds=duration_s,
            slo_ttft_ms=eff_slo_ttft,
            slo_tpot_ms=eff_slo_tpot,
            hourly_rate_usd=hourly_rate_usd,
        )

        # 3. Deterministic quantization-canary quality probes (if requested)
        quality_summary: Optional[QualitySummary] = None
        from quantserve.probes.registry import resolve_probe_names, run_probe_suites

        probe_names = resolve_probe_names(probes or [])
        if probe_names or custom_probe_dataset:
            quality_summary = await run_probe_suites(
                client=client,
                model=resolved_model,
                probe_names=probe_names,
                tier=probe_tier,
                custom_dataset_path=custom_probe_dataset,
            )

    run_label = label or (f"{resolved_model} ({quantization})" if quantization else resolved_model)
    return BenchReport(
        label=run_label,
        base_url=base_url,
        model=resolved_model,
        engine=engine_name,
        quantization=quantization,
        kv_cache_dtype=kv_cache_dtype,
        profile=trace_file or profile,
        concurrency=concurrency,
        hourly_rate_usd=hourly_rate_usd,
        serving=serving,
        telemetry=telemetry_summary,
        quality=quality_summary,
    )
