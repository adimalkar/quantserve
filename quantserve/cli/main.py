"""QuantServe v1 top-level CLI entrypoint."""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from quantserve import __version__
from quantserve.cli.commands import (
    cmd_analyze,
    cmd_bench,
    cmd_compare,
    cmd_gate,
    cmd_hardware,
    cmd_plan,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantserve",
        description="QuantServe: The Quantization & Serving Truth Engine for OpenAI-compatible LLM servers.",
    )
    parser.add_argument("--version", action="version", version=f"quantserve {__version__}")
    sub = parser.add_subparsers(dest="command", help="Available commands")

    # 1. hardware
    p_hw = sub.add_parser("hardware", help="Probe local GPU via nvidia-smi/sysctl or inspect GPU catalog")
    p_hw.add_argument("--gpu", type=str, default="auto", help="GPU preset key (e.g. h100, l40s, rtx_4090) or 'auto'")
    p_hw.add_argument("--count", type=int, default=None, help="Override GPU count")
    p_hw.add_argument("--list", action="store_true", help="List all 35+ GPU catalog presets")
    p_hw.add_argument("--json", action="store_true", help="Output JSON")
    p_hw.set_defaults(func=cmd_hardware)

    # 2. plan
    p_plan = sub.add_parser("plan", help="Analytically size VRAM & generate vLLM/SGLang/Docker/K8s configs")
    p_plan.add_argument("model", type=str, help="Hugging Face model ID or local path to config.json")
    p_plan.add_argument("--gpu", type=str, default="auto", help="Target GPU preset (e.g. h100, rtx_4090, a100_80gb) or 'auto'")
    p_plan.add_argument("--gpu-count", type=int, default=1, help="Number of GPUs (enables Tensor Parallel sizing)")
    p_plan.add_argument("--context", type=int, default=4096, help="Target max context length (tokens)")
    p_plan.add_argument("--concurrency", type=int, default=16, help="Target concurrent sequences")
    p_plan.add_argument("--quant", type=str, default=None, help="Preferred quantization (bf16, fp16, fp8, awq, gptq)")
    p_plan.add_argument("--gpu-memory-utilization", type=float, default=0.90, help="Target GPU memory utilization fraction")
    p_plan.add_argument("--model-config", type=str, default=None, help="Explicit local path to config.json")
    p_plan.add_argument("--offline", action="store_true", help="Do not query Hugging Face Hub; use local/catalog specs only")
    p_plan.add_argument("--export-format", choices=["vllm", "sglang", "docker", "k8s", "json"], default="vllm")
    p_plan.add_argument("--export-output", type=str, default=None, help="Write exported manifest/config to path")
    p_plan.add_argument("--json", action="store_true", help="Output JSON")
    p_plan.set_defaults(func=cmd_plan)

    # 3. bench
    p_bench = sub.add_parser("bench", help="Benchmark a live OpenAI-compatible server for serving SLOs + quality canaries")
    p_bench.add_argument("url", type=str, help="Server base URL (e.g. http://localhost:8000)")
    p_bench.add_argument("--model", type=str, default=None, help="Model ID (auto-discovered from /v1/models if omitted)")
    p_bench.add_argument("--api-key", type=str, default=None, help="Bearer API key (or set OPENAI_API_KEY)")
    p_bench.add_argument("--label", type=str, default=None, help="Human-friendly run label (e.g. 'Qwen3-32B FP8')")
    p_bench.add_argument("--profile", choices=["agentic", "coding", "rag", "chat", "batch"], default="agentic")
    p_bench.add_argument("--trace", type=str, default=None, help="Replay a JSONL request trace instead of built-in profile")
    p_bench.add_argument("--requests", type=int, default=16, help="Number of measured streaming requests")
    p_bench.add_argument("--warmup", type=int, default=2, help="Warmup requests excluded from measured metrics")
    p_bench.add_argument("--concurrency", type=int, default=4, help="Concurrent in-flight requests")
    p_bench.add_argument("--max-tokens", type=int, default=None, help="Override max output tokens per request")
    p_bench.add_argument("--slo-ttft", type=float, default=None, help="TTFT SLO ceiling in ms")
    p_bench.add_argument("--slo-tpot", type=float, default=None, help="TPOT SLO ceiling in ms")
    p_bench.add_argument("--hourly-rate", type=float, default=None, help="GPU hourly rate (USD/hr) for $/1M token cost")
    p_bench.add_argument("--quant", type=str, default=None, help="Quantization label recorded in report (e.g. fp16, fp8, awq)")
    p_bench.add_argument("--kv-cache", type=str, default=None, help="KV cache dtype label recorded in report (e.g. auto, fp8)")
    p_bench.add_argument(
        "--probes",
        nargs="*",
        default=None,
        help="Quality probes to run: all, none, tool_calling, json_schema, long_context, coding_canary",
    )
    p_bench.add_argument("--probe-tier", choices=["fast", "standard", "full"], default="fast")
    p_bench.add_argument("--dataset", type=str, default=None, help="Custom JSONL prompt + assertion probe dataset")
    p_bench.add_argument("--no-gpu-telemetry", action="store_true", help="Disable local nvidia-smi polling")
    p_bench.add_argument("--no-prometheus", action="store_true", help="Disable server /metrics Prometheus scraping")
    p_bench.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds")
    p_bench.add_argument("-o", "--output", type=str, default=None, help="Write BenchReport JSON to path")
    p_bench.add_argument("--json", action="store_true", help="Output BenchReport JSON to stdout")
    p_bench.set_defaults(func=cmd_bench)

    # 4. compare
    p_cmp = sub.add_parser("compare", help="Compare baseline vs 1+ candidate reports with Pareto frontier")
    p_cmp.add_argument("baseline", type=str, help="Baseline BenchReport JSON/YAML")
    p_cmp.add_argument("candidates", nargs="+", help="One or more candidate BenchReport JSON/YAML files")
    p_cmp.add_argument("--html", type=str, default=None, help="Write interactive self-contained HTML Pareto report")
    p_cmp.add_argument("--markdown", type=str, default=None, help="Write copy-paste Markdown table to path")
    p_cmp.add_argument("--json", action="store_true", help="Output CompareReport JSON")
    p_cmp.set_defaults(func=cmd_compare)

    # 5. gate
    p_gate = sub.add_parser("gate", help="CI/CD regression gate enforcing serving SLO & quality retention policies")
    p_gate.add_argument("--baseline", type=str, required=True, help="Baseline BenchReport JSON/YAML")
    p_gate.add_argument("--candidate", type=str, required=True, help="Candidate BenchReport JSON/YAML")
    p_gate.add_argument("--policy", type=str, default=None, help="Optional YAML policy file")
    p_gate.add_argument("--max-ttft-increase", type=float, default=None, help="Override max P95 TTFT increase %%")
    p_gate.add_argument("--max-tpot-increase", type=float, default=None, help="Override max P95 TPOT increase %%")
    p_gate.add_argument("--max-quality-drop", type=float, default=None, help="Override max overall quality drop (pp)")
    p_gate.add_argument("--max-error-rate", type=float, default=None, help="Override max candidate error rate %%")
    p_gate.add_argument("--markdown", type=str, default=None, help="Write Markdown PR comment summary to path")
    p_gate.add_argument("--json", action="store_true", help="Output GateResult JSON")
    p_gate.set_defaults(func=cmd_gate)

    # 6. analyze
    p_an = sub.add_parser("analyze", help="Fingerprint a JSONL request trace and detect workload drift")
    p_an.add_argument("trace_file", type=str, help="Path to JSONL trace file")
    p_an.add_argument("--compare-baseline", type=str, default=None, help="Baseline trace for JSD/PSI drift detection")
    p_an.add_argument("--json", action="store_true", help="Output JSON")
    p_an.set_defaults(func=cmd_analyze)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 1
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
