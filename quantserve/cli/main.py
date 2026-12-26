"""QuantServe v2 top-level CLI entrypoint (bare `quantserve` launches Studio UI + Shadow Proxy)."""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from quantserve import __version__
from quantserve.cli.commands import (
    cmd_analyze,
    cmd_bench,
    cmd_bridge,
    cmd_compare,
    cmd_gate,
    cmd_hardware,
    cmd_init,
    cmd_inspect,
    cmd_judge,
    cmd_mcp,
    cmd_plan,
    cmd_replay,
    cmd_scan,
    cmd_skill,
    cmd_split,
    cmd_status,
    cmd_task,
    cmd_ui,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantserve",
        description="QuantServe: LLM shadow proxy, replay diff Studio UI, and migration CLI.",
    )
    parser.add_argument("--version", action="version", version=f"quantserve {__version__}")
    # Top-level convenience flags so `quantserve`, `quantserve --demo`, `quantserve --port 8080` work directly
    parser.add_argument("--port", type=int, default=None, help="Port for Web UI + Shadow Proxy (default 8080)")
    parser.add_argument("--host", type=str, default=None, help="Bind host (default 127.0.0.1)")
    parser.add_argument("--db", type=str, default=None, help="SQLite capture database path")
    parser.add_argument("--config", type=str, default=None, help="Path to quantserve.yaml")
    parser.add_argument("--demo", action="store_true", help="Preload interactive demo dataset on launch")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser window")

    sub = parser.add_subparsers(dest="command", help="Available commands (omit to launch Studio UI + Shadow Proxy)")

    # 1. ui (alias for bare `quantserve`)
    p_ui = sub.add_parser("ui", aliases=["view", "studio"], help="Launch Local Web UI + Drop-In OpenAI/Anthropic Shadow Proxy")
    p_ui.add_argument("--port", type=int, default=None, help="Bind port (default: 8080)")
    p_ui.add_argument("--host", type=str, default=None, help="Bind host (default: 127.0.0.1)")
    p_ui.add_argument("--db", type=str, default=None, help="SQLite capture database path")
    p_ui.add_argument("--config", type=str, default=None, help="Path to quantserve.yaml")
    p_ui.add_argument("--demo", action="store_true", help="Preload interactive demo dataset")
    p_ui.add_argument("--no-open", action="store_true", help="Do not auto-open browser")
    p_ui.set_defaults(func=cmd_ui)

    # 2. init
    p_init = sub.add_parser("init", help="Auto-detect provider keys & local LLM servers to generate quantserve.yaml")
    p_init.add_argument("--config", type=str, default=None, help="Output path for quantserve.yaml")
    p_init.add_argument(
        "--primary-preset",
        choices=["deepseek", "groq", "openai", "anthropic", "together", "fireworks", "openrouter"],
        default=None,
        help="Select Primary cloud provider by preset name (e.g. deepseek, openai, anthropic, openrouter)",
    )
    p_init.add_argument("--primary-url", type=str, default=None, help="Primary provider base URL override")
    p_init.add_argument("--primary-model", type=str, default=None, help="Primary model ID override")
    p_init.add_argument("--candidate-url", type=str, default=None, help="Candidate endpoint base URL override")
    p_init.add_argument("--candidate-model", type=str, default=None, help="Candidate model ID override")
    p_init.add_argument("-y", "--force", action="store_true", help="Overwrite existing quantserve.yaml without confirmation (still writes .bak backup)")
    p_init.add_argument("--json", action="store_true", help="Emit JSON summary")
    p_init.set_defaults(func=cmd_init)

    # 3. status (supports ultra-compact `--agent` digest)
    p_st = sub.add_parser("status", help="Show shadow migration verdict, savings & failure clusters (--agent for ~150-tok digest)")
    p_st.add_argument("--candidate", type=str, default=None, help="Candidate label to summarize")
    p_st.add_argument("--monthly-volume", type=int, default=None, help="Monthly request volume for projected USD savings")
    p_st.add_argument("--min-parity", type=float, default=None, help="Exit 1 if parity %% is below threshold (CI gate)")
    p_st.add_argument("--db", type=str, default=None, help="SQLite capture database path")
    p_st.add_argument("--config", type=str, default=None, help="Path to quantserve.yaml")
    p_st.add_argument("--demo", action="store_true", help="Load demo dataset if DB is empty")
    p_st.add_argument("--agent", action="store_true", help="Compact ~150-token JSON digest for coding agents")
    p_st.add_argument("--json", action="store_true", help="Emit full JSON summary")
    p_st.set_defaults(func=cmd_status)

    # 4. inspect
    p_in = sub.add_parser("inspect", help="Inspect one captured request diff (--agent for ~200-tok output)")
    p_in.add_argument("capture_id", type=str, help="Capture ID from `quantserve status`")
    p_in.add_argument("--candidate", type=str, default=None, help="Candidate label to inspect")
    p_in.add_argument("--full", action="store_true", help="Print complete untruncated prompt and outputs")
    p_in.add_argument("--db", type=str, default=None, help="SQLite capture database path")
    p_in.add_argument("--config", type=str, default=None, help="Path to quantserve.yaml")
    p_in.add_argument("--agent", action="store_true", help="Compact ~200-token JSON diff for coding agents")
    p_in.add_argument("--json", action="store_true", help="Emit full JSON detail")
    p_in.set_defaults(func=cmd_inspect)

    # 5. replay
    p_rep = sub.add_parser("replay", help="Replay captured SQLite traffic or JSONL/CSV logs against a candidate ($0 primary re-bill)")
    p_rep.add_argument("--file", type=str, default=None, help="Optional JSONL/CSV log file to import before replaying")
    p_rep.add_argument("--candidate-url", type=str, default=None, help="Candidate OpenAI-compatible or Anthropic base URL override")
    p_rep.add_argument("--candidate-model", type=str, default=None, help="Candidate model ID override")
    p_rep.add_argument("--label", type=str, default=None, help="Display label for this candidate run")
    p_rep.add_argument("--api-key", type=str, default=None, help="Optional API key override for the candidate endpoint")
    p_rep.add_argument("--only-diverged", action="store_true", help="Replay only previously diverged requests (bypasses cache by default)")
    p_rep.add_argument("--limit", type=int, default=None, help="Max requests to replay")
    p_rep.add_argument("--concurrency", type=int, default=None, help="Concurrent candidate requests (default: 1 for local URLs, 4 for cloud)")
    p_rep.add_argument("--no-cache", action="store_true", help="Bypass local SQLite response cache and force fresh candidate calls")
    p_rep.add_argument(
        "--self-baseline",
        "--aa",
        dest="self_baseline",
        action="store_true",
        help="Compare Primary against itself (A/A self-consistency baseline; bypasses cache)",
    )
    p_rep.add_argument("--db", type=str, default=None, help="SQLite capture database path")
    p_rep.add_argument("--config", type=str, default=None, help="Path to quantserve.yaml")
    p_rep.add_argument("--agent", action="store_true", help="Emit compact JSON digest for coding agents")
    p_rep.add_argument("--json", action="store_true", help="Emit full JSON output")
    p_rep.set_defaults(func=cmd_replay)

    # 5a. scan (Codebase Auto-Scan: Mode 1 traces/sessions + Mode 2 full-scale repo benchmarks)
    p_scan = sub.add_parser(
        "scan",
        help="Auto-scan a codebase for LLM traces/agent sessions ($0 Primary) & full-scale repo benchmarks across models",
    )
    p_scan.add_argument("path", nargs="?", default=".", help="Local repository directory OR public GitHub/Git URL (e.g. fastapi/fastapi or https://github.com/owner/repo)")
    p_scan.add_argument("--ref", type=str, default=None, help="Optional branch or tag when scanning a remote Git URL")
    p_scan.add_argument(
        "--import-traces",
        action="store_true",
        help="Mode 1 ($0 Primary): import discovered LLM traces & Claude Code/Codex sessions and replay against candidates",
    )
    p_scan.add_argument(
        "--run",
        action="store_true",
        help="Mode 1 + Mode 2: import traces AND run live Primary vs selected Candidates on full-scale repo files & git diffs",
    )
    p_scan.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip interactive cost confirmation prompt when --run incurs Primary API spend",
    )
    p_scan.add_argument(
        "--candidates",
        type=str,
        default=None,
        help="Comma-separated candidate labels or model IDs to compare (default: all configured candidates)",
    )
    p_scan.add_argument("--candidate-url", type=str, default=None, help="Optional ad-hoc candidate endpoint base URL")
    p_scan.add_argument("--candidate-model", type=str, default=None, help="Optional ad-hoc candidate model ID")
    p_scan.add_argument("--label", type=str, default=None, help="Optional display label for --candidate-url/--candidate-model")
    p_scan.add_argument("--api-key", type=str, default=None, help="Optional API key for ad-hoc candidate")
    p_scan.add_argument(
        "--self-baseline",
        "--aa",
        dest="self_baseline",
        action="store_true",
        help="Also compare Primary against itself (A/A self-consistency ceiling)",
    )
    p_scan.add_argument("--max-files", type=int, default=24, help="Max substantial codebase files to fetch (default: 24)")
    p_scan.add_argument("--max-commits", type=int, default=6, help="Max recent multi-file git commit diffs (default: 6)")
    p_scan.add_argument(
        "--max-rows-per-trace",
        type=int,
        default=25,
        help="Max turns/rows imported per trace/session file (0 for unlimited; default: 25)",
    )
    p_scan.add_argument("--no-traces", action="store_true", help="Skip Mode 1 trace & agent-session discovery")
    p_scan.add_argument("--no-agent-sessions", action="store_true", help="Skip Claude Code & Codex session discovery")
    p_scan.add_argument("--no-code", action="store_true", help="Skip Mode 2 full-scale codebase file & git-diff scanning")
    p_scan.add_argument("--no-cache", action="store_true", help="Bypass local SQLite response cache")
    p_scan.add_argument("--db", type=str, default=None, help="SQLite capture database path")
    p_scan.add_argument("--config", type=str, default=None, help="Path to quantserve.yaml")
    p_scan.add_argument("--agent", action="store_true", help="Emit compact JSON digest for coding agents")
    p_scan.add_argument("--json", action="store_true", help="Emit full JSON output")
    p_scan.set_defaults(func=cmd_scan)

    # 6. mcp (compact 3-tool stdio MCP server)
    p_mcp = sub.add_parser("mcp", help="Run compact 3-tool stdio MCP server (~1.3K-tok schema, ~150-tok digests)")
    p_mcp.add_argument("--db", type=str, default=None, help="SQLite capture database path")
    p_mcp.add_argument("--config", type=str, default=None, help="Path to quantserve.yaml")
    p_mcp.set_defaults(func=cmd_mcp)

    # 7. skill
    p_sk = sub.add_parser("skill", help="Install QuantServe's progressive-disclosure SKILL.md for coding agents")
    p_sk.add_argument("action", choices=["install"], help="Action to perform")
    p_sk.add_argument(
        "--target",
        choices=["claude", "cursor", "gemini", "codex", "opencode", "global-claude", "global-gemini", "global-opencode", "hermes"],
        default="claude",
        help="Target coding agent harness (default: claude)",
    )
    p_sk.add_argument("--json", action="store_true", help="Emit JSON output")
    p_sk.set_defaults(func=cmd_skill)

    # 8. judge (opt-in semantic judge for ambiguous plain-text diffs only)
    p_jg = sub.add_parser("judge", help="Opt-in AI judge on ambiguous plain-text diffs (never runs by default)")
    p_jg.add_argument("--candidate", type=str, default=None, help="Candidate label to judge")
    p_jg.add_argument("--judge-url", type=str, default=None, help="OpenAI-compatible judge endpoint URL (defaults to primary)")
    p_jg.add_argument("--judge-model", type=str, default=None, help="Judge model ID (default: gpt-4o-mini or primary model)")
    p_jg.add_argument("--api-key", type=str, default=None, help="API key override for the judge endpoint")
    p_jg.add_argument("--max-similarity", type=float, default=0.85, help="Judge plain-text pairs with similarity <= threshold (default: 0.85)")
    p_jg.add_argument("--limit", type=int, default=10, help="Maximum number of ambiguous captures to grade (default: 10)")
    p_jg.add_argument("--db", type=str, default=None, help="SQLite capture database path")
    p_jg.add_argument("--config", type=str, default=None, help="Path to quantserve.yaml")
    p_jg.add_argument("--agent", action="store_true", help="Emit compact JSON for coding agents")
    p_jg.add_argument("--json", action="store_true", help="Emit full JSON output")
    p_jg.set_defaults(func=cmd_judge)

    # 8a. bridge (1-click Auto-Bridge self-healing compatibility adapter proven by $0 replay)
    p_br = sub.add_parser("bridge", help="Synthesize & prove a zero-code Candidate Auto-Bridge adapter from shadow failures ($0 Primary)")
    p_br.add_argument("--candidate", type=str, default=None, help="Candidate label to bridge")
    p_br.add_argument("--offline", action="store_true", help="Run offline wire-repair preview on captured outputs without calling candidate server")
    p_br.add_argument("--apply", action="store_true", help="Enable the synthesized BridgeProfile and save to quantserve.yaml")
    p_br.add_argument("--disable", action="store_true", help="Disable Auto-Bridge for the candidate in quantserve.yaml")
    p_br.add_argument("--limit", type=int, default=50, help="Maximum failing captures to test (default: 50)")
    p_br.add_argument("--db", type=str, default=None, help="SQLite capture database path")
    p_br.add_argument("--config", type=str, default=None, help="Path to quantserve.yaml")
    p_br.add_argument("--agent", action="store_true", help="Emit compact JSON for coding agents")
    p_br.add_argument("--json", action="store_true", help="Emit full JSON output")
    p_br.set_defaults(func=cmd_bridge)

    # 8a2. split (Verified Workflow Split — deterministic per-workflow offload + 5% shadow verify + auto-revert)
    p_sp = sub.add_parser("split", help="Inspect or enable Verified Workflow Split (offload only 100%%-parity workflows with 5%% shadow auto-revert)")
    p_sp.add_argument("--candidate", type=str, default=None, help="Candidate label to evaluate/offload")
    p_sp.add_argument("--apply", action="store_true", help="Offload all 100%%-parity verified workflows and save rules to quantserve.yaml")
    p_sp.add_argument("--disable", action="store_true", help="Disable Verified Workflow Split (route all workflows back to Primary)")
    p_sp.add_argument("--workflow", type=str, default=None, help="Single workflow ID (wf_...) to toggle")
    p_sp.add_argument("--enable", action="store_true", help="Enable the specified --workflow")
    p_sp.add_argument("--min-samples", type=int, default=None, help="Minimum compared samples required before offloading (default: 4)")
    p_sp.add_argument("--min-parity", type=float, default=None, help="Minimum parity %% required (default: 100.0)")
    p_sp.add_argument("--shadow-rate", type=float, default=None, help="Background shadow verification rate on offloaded workflows (default: 0.05)")
    p_sp.add_argument("--monthly-volume", type=int, default=None, help="Monthly request volume for savings projection")
    p_sp.add_argument("--demo", action="store_true", help="Preload interactive demo dataset if database is empty")
    p_sp.add_argument("--db", type=str, default=None, help="SQLite capture database path")
    p_sp.add_argument("--config", type=str, default=None, help="Path to quantserve.yaml")
    p_sp.add_argument("--agent", action="store_true", help="Emit compact JSON digest for coding agents")
    p_sp.add_argument("--json", action="store_true", help="Emit full JSON output")
    p_sp.set_defaults(func=cmd_split)

    # 8b. task (per-session canary & agent task outcomes)
    p_task = sub.add_parser("task", help="List agent sessions or mark task-level pass/fail outcomes")
    task_sub = p_task.add_subparsers(dest="task_action", required=True)
    p_tm = task_sub.add_parser("mark", help="Mark a captured agent session as pass, fail, or clear")
    p_tm.add_argument("session_id", type=str, help="Session ID (from X-QuantServe-Session header or `quantserve task list`)")
    p_tm.add_argument("outcome", choices=["pass", "fail", "clear"], help="Task-level outcome")
    p_tm.add_argument("--note", type=str, default=None, help="Optional review note")
    p_tm.add_argument("--db", type=str, default=None, help="SQLite capture database path")
    p_tm.add_argument("--config", type=str, default=None, help="Path to quantserve.yaml")
    p_tm.add_argument("--json", action="store_true", help="Emit JSON output")
    p_tm.set_defaults(func=cmd_task)

    p_tl = task_sub.add_parser("list", help="List tracked agent sessions (model, route, turns, tools, outcome)")
    p_tl.add_argument("--route", choices=["canary", "primary"], default=None, help="Filter by route")
    p_tl.add_argument("--limit", type=int, default=30, help="Max sessions to display")
    p_tl.add_argument("--db", type=str, default=None, help="SQLite capture database path")
    p_tl.add_argument("--config", type=str, default=None, help="Path to quantserve.yaml")
    p_tl.add_argument("--agent", action="store_true", help="Compact JSON for coding agents")
    p_tl.add_argument("--json", action="store_true", help="Emit full JSON output")
    p_tl.set_defaults(func=cmd_task)

    # --- v1 Power Tools (kept intact) ---
    p_hw = sub.add_parser("hardware", help="Probe local GPU via nvidia-smi/rocm-smi/sysctl or inspect GPU catalog")
    p_hw.add_argument("--gpu", type=str, default="auto", help="GPU preset key (e.g. h100, rtx_4050_laptop) or 'auto' to probe locally")
    p_hw.add_argument("--count", type=int, default=None, help="Override GPU count")
    p_hw.add_argument("--list", action="store_true", help="List all supported GPU presets in the catalog")
    p_hw.add_argument("--json", action="store_true", help="Emit JSON output")
    p_hw.set_defaults(func=cmd_hardware)

    p_plan = sub.add_parser("plan", help="Analytically size VRAM & export vLLM/SGLang/llama.cpp/Ollama/Docker/K8s configs")
    p_plan.add_argument("model", type=str, help="Hugging Face model ID or built-in model name")
    p_plan.add_argument("--gpu", type=str, default="auto", help="GPU preset key or 'auto' to detect local GPU")
    p_plan.add_argument("--gpu-count", type=int, default=None, help="Override the detected GPU count (presets default to 1)")
    p_plan.add_argument("--context", type=int, default=4096, help="Target max sequence length / context window (default: 4096)")
    p_plan.add_argument("--concurrency", type=int, default=16, help="Target concurrent sequences (default: 16)")
    p_plan.add_argument("--quant", type=str, default=None, help="Preferred quantization (bf16, fp8, awq, gptq, q4, gguf_q4_k_m)")
    p_plan.add_argument("--gpu-memory-utilization", type=float, default=0.90, help="Fraction of GPU VRAM reserved for model + KV cache (default: 0.90)")
    p_plan.add_argument("--model-config", type=str, default=None, help="Local path to a Hugging Face config.json file")
    p_plan.add_argument("--offline", action="store_true", help="Skip Hugging Face Hub network lookup; use built-in catalog/local config only")
    p_plan.add_argument("--export-format", choices=["vllm", "sglang", "llamacpp", "ollama", "docker", "k8s", "json"], default="vllm", help="Format written by --export-output (default: vllm)")
    p_plan.add_argument("--export-output", type=str, default=None, help="Optional file path to write exported server config/command")
    p_plan.add_argument("--json", action="store_true", help="Emit full analytical plan JSON")
    p_plan.set_defaults(func=cmd_plan)

    p_bench = sub.add_parser("bench", help="Benchmark a live OpenAI-compatible server for SLOs + quality probes")
    p_bench.add_argument("url", type=str, help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:8081/v1)")
    p_bench.add_argument("--model", type=str, default=None, help="Model ID to benchmark (auto-detected from /v1/models if omitted)")
    p_bench.add_argument("--api-key", type=str, default=None, help="API key (defaults to OPENAI_API_KEY / QUANTSERVE_API_KEY)")
    p_bench.add_argument("--label", type=str, default=None, help="Human-readable label for this benchmark report")
    p_bench.add_argument("--profile", choices=["agentic", "coding", "rag", "chat", "batch"], default="agentic", help="Synthetic workload profile (default: agentic)")
    p_bench.add_argument("--trace", type=str, default=None, help="Replay real prompt lengths from a JSONL workload trace")
    p_bench.add_argument("--requests", type=int, default=16, help="Total measured requests (default: 16)")
    p_bench.add_argument("--warmup", type=int, default=2, help="Warmup requests excluded from metrics (default: 2)")
    p_bench.add_argument("--concurrency", type=int, default=4, help="Concurrent streaming requests (default: 4; use 1 for single-slot local servers)")
    p_bench.add_argument("--max-tokens", type=int, default=None, help="Max output tokens per load request")
    p_bench.add_argument("--slo-ttft", type=float, default=None, help="TTFT SLO target in ms (default: profile-dependent, e.g. 500ms; raise for local GPUs)")
    p_bench.add_argument("--slo-tpot", type=float, default=None, help="TPOT SLO target in ms/tok (default: profile-dependent, e.g. 35ms; raise for local GPUs)")
    p_bench.add_argument("--hourly-rate", type=float, default=None, help="Optional GPU hourly USD rate to compute $/1M output tokens")
    p_bench.add_argument("--quant", type=str, default=None, help="Quantization tag recorded in report metadata (e.g. fp8, q4_k_m)")
    p_bench.add_argument("--kv-cache", type=str, default=None, help="KV-cache dtype tag recorded in report metadata (e.g. auto, fp8)")
    p_bench.add_argument("--probes", nargs="*", default=None, help="Quality canary probes (tool_calling, structured_json, long_context, coding_canary, none)")
    p_bench.add_argument("--probe-tier", choices=["fast", "standard", "full"], default="fast", help="Number of probe test cases per suite (default: fast)")
    p_bench.add_argument(
        "--allow-code-exec",
        action="store_true",
        help="Opt in to executing LLM-generated Python inside the sandboxed coding_canary probe",
    )
    p_bench.add_argument("--dataset", type=str, default=None, help="Custom JSONL prompt assertion dataset")
    p_bench.add_argument("--no-gpu-telemetry", action="store_true", help="Disable local nvidia-smi GPU sampling")
    p_bench.add_argument("--no-prometheus", action="store_true", help="Disable Prometheus /metrics scraping")
    p_bench.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds (default: 120)")
    p_bench.add_argument("-o", "--output", type=str, default=None, help="Save BenchReport JSON to path")
    p_bench.add_argument("--json", action="store_true", help="Emit BenchReport JSON to stdout")
    p_bench.set_defaults(func=cmd_bench)

    p_cmp = sub.add_parser("compare", help="Compare baseline vs 1+ BenchReport JSON files")
    p_cmp.add_argument("baseline", type=str, help="Baseline BenchReport JSON file")
    p_cmp.add_argument("candidates", nargs="+", help="One or more candidate BenchReport JSON files")
    p_cmp.add_argument("--html", type=str, default=None, help="Write interactive HTML Pareto report to path")
    p_cmp.add_argument("--markdown", type=str, default=None, help="Write Markdown comparison table to path")
    p_cmp.add_argument("--json", action="store_true", help="Emit JSON output")
    p_cmp.set_defaults(func=cmd_compare)

    p_gate = sub.add_parser("gate", help="CI/CD regression gate on measured BenchReports")
    p_gate.add_argument("--baseline", type=str, required=True, help="Baseline BenchReport JSON file")
    p_gate.add_argument("--candidate", type=str, required=True, help="Candidate BenchReport JSON file")
    p_gate.add_argument("--policy", type=str, default=None, help="Optional YAML gate policy file")
    p_gate.add_argument("--max-ttft-increase", type=float, default=None, help="Max allowed P95 TTFT increase %%")
    p_gate.add_argument("--max-tpot-increase", type=float, default=None, help="Max allowed P95 TPOT increase %%")
    p_gate.add_argument("--max-quality-drop", type=float, default=None, help="Max allowed overall quality drop (percentage points)")
    p_gate.add_argument("--max-error-rate", type=float, default=None, help="Max allowed error rate %%")
    p_gate.add_argument("--markdown", type=str, default=None, help="Write Markdown gate summary to path")
    p_gate.add_argument("--json", action="store_true", help="Emit JSON output")
    p_gate.set_defaults(func=cmd_gate)

    p_an = sub.add_parser("analyze", help="Fingerprint a JSONL trace and detect workload drift")
    p_an.add_argument("trace_file", type=str, help="JSONL workload trace file")
    p_an.add_argument("--compare-baseline", type=str, default=None, help="Optional baseline trace file for drift comparison")
    p_an.add_argument("--json", action="store_true", help="Emit JSON output")
    p_an.set_defaults(func=cmd_analyze)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        # Default bare `quantserve` launches the Studio Web UI + Shadow Proxy!
        return int(cmd_ui(args))
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
