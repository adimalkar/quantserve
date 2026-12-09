"""CLI command handlers with clean Rich terminal rendering and JSON output."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, List

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from quantserve.bench.runner import run_benchmark
from quantserve.gate.policy import evaluate_gate, load_gate_policy
from quantserve.hardware.catalog import list_gpu_keys
from quantserve.hardware.probe import probe_hardware
from quantserve.planner.exporters import (
    export_docker_compose,
    export_kubernetes_manifest,
    export_sglang_command,
    export_vllm_yaml,
)
from quantserve.planner.hf_config import resolve_model_spec
from quantserve.planner.sizing import build_plan
from quantserve.reporting.compare import compare_reports, load_bench_report
from quantserve.reporting.html_report import render_html_report
from quantserve.reporting.markdown import render_compare_markdown, render_gate_markdown
from quantserve.workload.drift import WorkloadDriftDetector
from quantserve.workload.fingerprint import WorkloadFingerprinter
from quantserve.workload.trace_parser import TraceParser

console = Console()


def cmd_hardware(args: Any) -> int:
    if args.list:
        keys = list_gpu_keys()
        if args.json:
            print(json.dumps({"gpus": keys}, indent=2))
            return 0
        console.print(Panel(", ".join(keys), title=f"QuantServe GPU Catalog ({len(keys)} presets)"))
        return 0

    spec = probe_hardware(preset=args.gpu, gpu_count=args.count)
    if args.json:
        print(spec.model_dump_json(indent=2))
        return 0

    table = Table(title="QuantServe Hardware Profile", show_header=False, box=None)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Device", f"{spec.name} (x{spec.gpu_count})")
    table.add_row("Source", spec.source)
    table.add_row("Architecture", f"{spec.arch} (CC {spec.compute_capability})")
    table.add_row("VRAM", f"{spec.total_vram_gb:.2f} GB ({spec.vram_gb:.2f} GB/GPU)")
    table.add_row("Memory Bandwidth", f"{spec.memory_bandwidth_gbs:.1f} GB/s")
    table.add_row("Peak FP16 / FP8", f"{spec.fp16_tflops:.1f} / {spec.fp8_tflops:.1f} TFLOP/s")
    table.add_row("Ridge Point", f"{spec.ridge_point_flops_per_byte:.1f} FLOPs/Byte")
    table.add_row("Native FP8 / BF16", f"{'Yes' if spec.supports_fp8 else 'No'} / {'Yes' if spec.supports_bf16 else 'No'}")
    if spec.hourly_rate_usd > 0:
        table.add_row("Ref Hourly Rate", f"${spec.hourly_rate_usd * spec.gpu_count:.2f}/hr")
    console.print(Panel(table, border_style="cyan"))
    return 0


def cmd_plan(args: Any) -> int:
    hardware = probe_hardware(preset=args.gpu, gpu_count=args.gpu_count)
    model = resolve_model_spec(
        model_id=args.model,
        config_path=args.model_config,
        allow_network=not args.offline,
    )
    plan = build_plan(
        model=model,
        hardware=hardware,
        context_len=args.context,
        target_concurrency=args.concurrency,
        gpu_memory_utilization=args.gpu_memory_utilization,
        preferred_quant=args.quant,
    )

    if args.export_output:
        out_path = Path(args.export_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fmt = args.export_format
        if fmt == "vllm":
            content = export_vllm_yaml(model.model_id, plan.recommended)
        elif fmt == "docker":
            content = export_docker_compose(model.model_id, plan.recommended)
        elif fmt == "k8s":
            content = export_kubernetes_manifest(model.model_id, plan.recommended)
        elif fmt == "sglang":
            content = export_sglang_command(model.model_id, plan.recommended) + "\n"
        else:
            content = plan.model_dump_json(indent=2) + "\n"
        out_path.write_text(content, encoding="utf-8")

    if args.json:
        print(plan.model_dump_json(indent=2))
        return 0

    rec = plan.recommended
    status = "[bold green]FITS[/bold green]" if rec.fits_hardware else "[bold red]DOES NOT FIT[/bold red]"
    info = Table(show_header=False, box=None)
    info.add_column("Key", style="bold cyan")
    info.add_column("Val")
    info.add_row("Model", f"{model.model_id} ({model.params_billion:.2f}B, {model.num_layers}L, KV heads={model.num_kv_heads}, source={model.source})")
    info.add_row("Hardware", f"{hardware.name} x{hardware.gpu_count} ({hardware.total_vram_gb:.1f} GB VRAM)")
    info.add_row("Status", status)
    info.add_row("Recommended", f"quant={rec.quantization} · kv={rec.kv_cache_dtype} · TP={rec.tensor_parallel_size} · max_seqs={rec.max_num_seqs} · ctx={rec.max_model_len}")
    info.add_row(
        "VRAM Breakdown",
        f"Weights {rec.weight_vram_gb:.2f} GB + KV {rec.kv_cache_vram_gb:.2f} GB + Overhead {rec.activation_overhead_gb:.2f} GB = "
        f"[bold]{rec.total_estimated_vram_gb:.2f} GB[/bold] (headroom: {rec.vram_headroom_gb:+.2f} GB)",
    )
    console.print(Panel(info, title="QuantServe Analytical Plan (Estimate — Verify Live with `quantserve bench`)", border_style="cyan"))
    console.print(f"[bold]vLLM command:[/bold]\n  {plan.vllm_command}\n")
    console.print(f"[bold]SGLang command:[/bold]\n  {plan.sglang_command}\n")
    if args.export_output:
        console.print(f"[green]Exported {args.export_format} artifact to {args.export_output}[/green]")
    return 0


def cmd_bench(args: Any) -> int:
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("QUANTSERVE_API_KEY")
    probe_list: List[str] = args.probes if args.probes is not None else ["all"]

    report = asyncio.run(
        run_benchmark(
            base_url=args.url,
            model=args.model,
            api_key=api_key,
            label=args.label,
            profile=args.profile,
            trace_file=args.trace,
            num_requests=args.requests,
            warmup_requests=args.warmup,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            slo_ttft_ms=args.slo_ttft,
            slo_tpot_ms=args.slo_tpot,
            hourly_rate_usd=args.hourly_rate,
            quantization=args.quant,
            kv_cache_dtype=args.kv_cache,
            probes=probe_list,
            custom_probe_dataset=args.dataset,
            probe_tier=args.probe_tier,
            collect_local_gpu=not args.no_gpu_telemetry,
            collect_prometheus=not args.no_prometheus,
            timeout_s=args.timeout,
        )
    )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(report.model_dump_json(indent=2))
        return 0 if report.serving.failed_requests == 0 else 2

    srv = report.serving
    tel = report.telemetry
    table = Table(title=f"QuantServe Live Benchmark — {report.label}", show_header=False, box=None)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Measured Value")
    table.add_row("Endpoint / Engine", f"{report.base_url} ({report.engine})")
    table.add_row("Model / Profile", f"{report.model} · profile={report.profile} · C={report.concurrency}")
    table.add_row("Requests (OK / Fail)", f"{srv.successful_requests} / {srv.failed_requests} (warmup excluded: {srv.warmup_requests_excluded})")
    table.add_row("TTFT (P50 / P95 / P99)", f"{srv.ttft_p50_ms} / {srv.ttft_p95_ms} / {srv.ttft_p99_ms} ms")
    table.add_row("TPOT (P50 / P95 / P99)", f"{srv.tpot_p50_ms} / {srv.tpot_p95_ms} / {srv.tpot_p99_ms} ms")
    table.add_row("Throughput", f"{srv.output_tokens_per_s:.1f} out tok/s · {srv.request_throughput_rps:.2f} req/s")
    table.add_row("SLO Goodput", f"{srv.slo_goodput_rps:.2f} req/s ({srv.slo_compliance_pct:.1f}% within TTFT<={srv.slo_ttft_ms}ms, TPOT<={srv.slo_tpot_ms}ms)")
    if srv.cost_per_1m_output_tokens_usd is not None:
        table.add_row("Cost / 1M Output Tok", f"${srv.cost_per_1m_output_tokens_usd:.4f}")
    if tel.peak_vram_gb is not None:
        table.add_row("Peak GPU VRAM", f"{tel.peak_vram_gb:.2f} GB (avg {tel.avg_vram_gb:.2f} GB, samples={tel.gpu_samples_collected})")
    if tel.kv_cache_usage_peak_pct is not None:
        table.add_row("Server KV Cache Peak", f"{tel.kv_cache_usage_peak_pct:.1f}%")
    if tel.prefix_cache_hit_rate_pct is not None:
        table.add_row("Prefix Cache Hit Rate", f"{tel.prefix_cache_hit_rate_pct:.1f}%")
    console.print(Panel(table, border_style="green" if srv.failed_requests == 0 else "yellow"))

    if report.quality is not None:
        q_table = Table(title=f"Quantization Canary Quality ({report.quality.overall_pass_rate * 100:.1f}% overall)")
        q_table.add_column("Probe", style="bold")
        q_table.add_column("Passed")
        q_table.add_column("Pass Rate")
        for name, suite in report.quality.suites.items():
            pct = suite.pass_rate * 100.0
            style = "green" if pct >= 90 else ("yellow" if pct >= 70 else "red")
            q_table.add_row(name, f"{suite.passed_cases}/{suite.total_cases}", f"[{style}]{pct:.1f}%[/{style}]")
        console.print(q_table)

    if args.output:
        console.print(f"[green]Saved measured report to {args.output}[/green]")
    return 0 if srv.failed_requests == 0 else 2


def cmd_compare(args: Any) -> int:
    baseline = load_bench_report(args.baseline)
    candidates = [load_bench_report(p) for p in args.candidates]
    comp = compare_reports(baseline, candidates)

    if args.html:
        html_path = Path(args.html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(render_html_report(comp, raw_reports=[baseline, *candidates]), encoding="utf-8")

    md = render_compare_markdown(comp)
    if args.markdown:
        md_path = Path(args.markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")

    if args.json:
        print(comp.model_dump_json(indent=2))
        return 0

    console.print(md)
    if args.html:
        console.print(f"[green]Saved interactive HTML Pareto report to {args.html}[/green]")
    if args.markdown:
        console.print(f"[green]Saved Markdown report to {args.markdown}[/green]")
    return 0


def cmd_gate(args: Any) -> int:
    baseline = load_bench_report(args.baseline)
    candidate = load_bench_report(args.candidate)
    policy = load_gate_policy(args.policy)

    updates = {}
    if args.max_ttft_increase is not None:
        updates["max_ttft_p95_increase_pct"] = args.max_ttft_increase
    if args.max_tpot_increase is not None:
        updates["max_tpot_p95_increase_pct"] = args.max_tpot_increase
    if args.max_quality_drop is not None:
        updates["max_overall_quality_drop_pp"] = args.max_quality_drop
    if args.max_error_rate is not None:
        updates["max_error_rate_pct"] = args.max_error_rate
    if updates:
        policy = policy.model_copy(update=updates)

    result = evaluate_gate(baseline, candidate, policy=policy)
    md = render_gate_markdown(result)

    if args.markdown:
        md_path = Path(args.markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")

    if args.json:
        print(result.model_dump_json(indent=2))
        return 0 if result.passed else 1

    console.print(md)
    return 0 if result.passed else 1


def cmd_analyze(args: Any) -> int:
    records = TraceParser.parse_file(args.trace_file)
    fp = WorkloadFingerprinter.analyze(records)
    drift = None
    if args.compare_baseline:
        base_records = TraceParser.parse_file(args.compare_baseline)
        drift = WorkloadDriftDetector.compare(base_records, records)

    if args.json:
        payload: dict[str, Any] = {"fingerprint": fp.to_dict()}
        if drift is not None:
            payload["drift"] = drift.to_dict()
        print(json.dumps(payload, indent=2))
        return 0

    table = Table(title="QuantServe Workload Fingerprint", show_header=False, box=None)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value")
    for k, v in fp.to_dict().items():
        table.add_row(k, str(v))
    console.print(Panel(table, border_style="cyan"))

    if drift is not None:
        style = "red" if drift.drift_detected else "green"
        console.print(Panel(drift.details, title=f"Workload Drift ({drift.severity})", border_style=style))
    return 0
