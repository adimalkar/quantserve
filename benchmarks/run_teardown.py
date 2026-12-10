#!/usr/bin/env python3
"""Reproducible 50-prompt JSON & Tool-Calling LLM Migration Teardown Runner.

Uses QuantServe's own real SQLite capture store, SHA256 cache, and $0 deterministic
diff engine to produce publication-ready Markdown teardowns comparing expensive frontier
models against cheaper cloud APIs or local quantized servers (no fabricated numbers).

Examples:
  # 1. Single-model structural audit (no primary API key needed; works on Ollama/vLLM/llama.cpp)
  python benchmarks/run_teardown.py \
    --audit-url http://127.0.0.1:8081/v1 \
    --audit-model qwen3.6-35b \
    --limit 10 \
    --out benchmarks/local_audit.md

  # 2. Full Primary vs Candidate(s) migration teardown (OpenAI/Anthropic vs DeepSeek/Groq/Ollama)
  python benchmarks/run_teardown.py \
    --primary-url https://api.openai.com/v1 --primary-model gpt-4o --primary-key-env OPENAI_API_KEY \
    --candidate https://api.deepseek.com/v1::deepseek-chat::DEEPSEEK_API_KEY \
    --candidate http://127.0.0.1:11434/v1::qwen2.5:14b:: \
    --out benchmarks/teardown_report.md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantserve.shadow.config import EndpointTarget
from quantserve.shadow.diff_engine import compare_outputs
from quantserve.shadow.replay import call_candidate_once
from quantserve.shadow.store import CaptureStore

DEFAULT_PROMPTS = Path(__file__).resolve().parent / "prompts_50.jsonl"
_TOOL_MARKUP_RE = re.compile(r"<tool_call>|\[TOOL_CALLS\]|<\|python_tag\|>|<function=", re.IGNORECASE)


def load_benchmark_prompts(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
        if limit is not None and len(rows) >= limit:
            break
    return rows


def parse_candidate_spec(spec: str) -> EndpointTarget:
    """Parse `BASE_URL::MODEL::API_KEY_ENV` (or `BASE_URL::MODEL`) into an EndpointTarget."""
    parts = spec.split("::")
    if len(parts) < 2:
        raise ValueError(f"Invalid --candidate spec {spec!r}. Expected BASE_URL::MODEL[::API_KEY_ENV]")
    base_url = parts[0].strip()
    model = parts[1].strip()
    key_env = parts[2].strip() if len(parts) >= 3 else ""
    label = parts[3].strip() if len(parts) >= 4 else model
    return EndpointTarget(label=label, base_url=base_url, model=model, api_key_env=key_env)


def evaluate_contract(prompt: Dict[str, Any], content: str, tool_calls: List[Dict[str, Any]]) -> Tuple[bool, str, str]:
    """Deterministic structural contract check for single-model audits."""
    if _TOOL_MARKUP_RE.search(content or ""):
        return False, "tool_markup_leak", "Leaked raw tool-call markup into text content"

    expected_tool = prompt.get("expected_tool")
    if expected_tool:
        if not tool_calls:
            return False, "missing_tool_call", f"Expected tool call '{expected_tool}' but got none"
        names = [((tc.get("function") or {}).get("name") or tc.get("name") or "") for tc in tool_calls]
        if expected_tool not in names:
            return False, "tool_name_mismatch", f"Expected '{expected_tool}', got {names}"
        for tc in tool_calls:
            raw_args = (tc.get("function") or {}).get("arguments")
            if isinstance(raw_args, str):
                try:
                    json.loads(raw_args)
                except json.JSONDecodeError:
                    return False, "broken_tool_args", f"Malformed JSON in tool arguments: {raw_args[:80]}"
        return True, "match", f"Called '{expected_tool}' with valid JSON arguments"

    expected_keys = prompt.get("expected_keys")
    if expected_keys:
        try:
            parsed = json.loads((content or "").strip())
        except json.JSONDecodeError:
            return False, "broken_json", "Output was not valid raw JSON object"
        if not isinstance(parsed, dict):
            return False, "broken_json", "Output was not a JSON object"
        missing = [k for k in expected_keys if k not in parsed]
        if missing:
            return False, "missing_json_key", f"Missing required keys: {missing}"
        return True, "match", "Valid JSON with all required keys"

    if not (content or "").strip():
        return False, "empty_response", "Empty assistant content"
    return True, "match", "Non-empty response"


def _p95(values: List[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 1)


async def run_audit(
    target: EndpointTarget,
    prompts: List[Dict[str, Any]],
    store: CaptureStore,
    concurrency: int = 2,
    timeout_s: float = 120.0,
    max_tokens: int = 512,
    use_cache: bool = True,
    max_daily_spend_usd: float = 10.0,
) -> Dict[str, Any]:
    """Run a single-model deterministic JSON & tool-calling structural audit."""
    sem = asyncio.Semaphore(max(1, concurrency))
    results: List[Dict[str, Any]] = []

    async def _one(p: Dict[str, Any]) -> Dict[str, Any]:
        async with sem:
            res = await call_candidate_once(
                target=target,
                messages=p["messages"],
                store=store,
                tools=p.get("tools"),
                temperature=0.0,
                max_tokens=max_tokens,
                use_cache=use_cache,
                max_daily_spend_usd=max_daily_spend_usd,
                timeout_s=timeout_s,
            )
            if not res.get("ok"):
                return {
                    "id": p["id"],
                    "category": p["category"],
                    "passed": False,
                    "failure_type": "http_error",
                    "detail": res.get("error") or f"HTTP {res.get('status')}",
                    "e2e_ms": float(res.get("e2e_ms") or 0.0),
                    "cost_usd": float(res.get("cost_usd") or 0.0),
                    "from_cache": bool(res.get("from_cache")),
                }
            passed, ftype, detail = evaluate_contract(p, res.get("content") or "", res.get("tool_calls") or [])
            return {
                "id": p["id"],
                "category": p["category"],
                "passed": passed,
                "failure_type": ftype,
                "detail": detail,
                "e2e_ms": float(res.get("e2e_ms") or 0.0),
                "cost_usd": float(res.get("cost_usd") or 0.0),
                "from_cache": bool(res.get("from_cache")),
                "sample_output": (res.get("content") or json.dumps(res.get("tool_calls") or []))[:160],
            }

    results = list(await asyncio.gather(*(_one(p) for p in prompts)))
    passed_n = sum(1 for r in results if r["passed"])
    latencies = [r["e2e_ms"] for r in results if r["e2e_ms"] > 0]
    failures: Dict[str, int] = {}
    for r in results:
        if not r["passed"]:
            failures[r["failure_type"]] = failures.get(r["failure_type"], 0) + 1
    total_cost = sum(r["cost_usd"] for r in results)
    return {
        "mode": "audit",
        "model": target.model,
        "label": target.label,
        "total": len(results),
        "passed": passed_n,
        "pass_rate_pct": round((passed_n / len(results) * 100.0) if results else 0.0, 1),
        "p95_ms": _p95(latencies),
        "cost_per_100k_usd": round((total_cost / len(results)) * 100_000, 2) if results else 0.0,
        "failure_breakdown": failures,
        "cases": results,
    }


async def run_migration_teardown(
    primary: EndpointTarget,
    candidates: List[EndpointTarget],
    prompts: List[Dict[str, Any]],
    store: CaptureStore,
    concurrency: int = 2,
    timeout_s: float = 120.0,
    max_tokens: int = 512,
    use_cache: bool = True,
    max_daily_spend_usd: float = 10.0,
) -> Dict[str, Any]:
    """Run Primary once (cached in SQLite) and diff 1+ candidates via QuantServe's diff engine."""
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _run_primary(p: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        async with sem:
            res = await call_candidate_once(
                target=primary,
                messages=p["messages"],
                store=store,
                tools=p.get("tools"),
                temperature=0.0,
                max_tokens=max_tokens,
                use_cache=use_cache,
                max_daily_spend_usd=max_daily_spend_usd,
                timeout_s=timeout_s,
            )
            return p, res

    primary_pairs = list(await asyncio.gather(*(_run_primary(p) for p in prompts)))
    primary_lat = [float(r.get("e2e_ms") or 0.0) for _, r in primary_pairs if r.get("ok")]
    primary_cost_total = sum(float(r.get("cost_usd") or 0.0) for _, r in primary_pairs if r.get("ok"))
    primary_cost_100k = round((primary_cost_total / len(prompts)) * 100_000, 2) if prompts else 0.0

    cand_reports: List[Dict[str, Any]] = []
    for cand in candidates:
        async def _run_cand(p: Dict[str, Any], pres: Dict[str, Any]) -> Dict[str, Any]:
            async with sem:
                cres = await call_candidate_once(
                    target=cand,
                    messages=p["messages"],
                    store=store,
                    tools=p.get("tools"),
                    temperature=0.0,
                    max_tokens=max_tokens,
                    use_cache=use_cache,
                    max_daily_spend_usd=max_daily_spend_usd,
                    timeout_s=timeout_s,
                )
                if not pres.get("ok") or not cres.get("ok"):
                    return {
                        "id": p["id"],
                        "category": p["category"],
                        "matched": False,
                        "failure_type": "http_error",
                        "e2e_ms": float(cres.get("e2e_ms") or 0.0),
                        "cost_usd": float(cres.get("cost_usd") or 0.0),
                        "detail": cres.get("error") or pres.get("error") or "HTTP failure",
                    }
                diff = compare_outputs(
                    primary_content=pres.get("content") or "",
                    candidate_content=cres.get("content") or "",
                    primary_tool_calls=pres.get("tool_calls") or [],
                    candidate_tool_calls=cres.get("tool_calls") or [],
                    primary_e2e_ms=float(pres.get("e2e_ms") or 0.0),
                    candidate_e2e_ms=float(cres.get("e2e_ms") or 0.0),
                )
                return {
                    "id": p["id"],
                    "category": p["category"],
                    "matched": diff.status == "match",
                    "failure_type": diff.failure_type,
                    "e2e_ms": float(cres.get("e2e_ms") or 0.0),
                    "cost_usd": float(cres.get("cost_usd") or 0.0),
                    "detail": "; ".join(diff.details[:2]),
                }

        cases = list(await asyncio.gather(*(_run_cand(p, pres) for p, pres in primary_pairs)))
        matched_n = sum(1 for c in cases if c["matched"])
        failures: Dict[str, int] = {}
        for c in cases:
            if not c["matched"]:
                failures[c["failure_type"]] = failures.get(c["failure_type"], 0) + 1
        cand_cost_total = sum(c["cost_usd"] for c in cases)
        cand_cost_100k = round((cand_cost_total / len(cases)) * 100_000, 2) if cases else 0.0
        savings_100k = round(primary_cost_100k - cand_cost_100k, 2)
        cand_reports.append({
            "label": cand.label,
            "model": cand.model,
            "total": len(cases),
            "matched": matched_n,
            "parity_pct": round((matched_n / len(cases) * 100.0) if cases else 0.0, 1),
            "p95_ms": _p95([c["e2e_ms"] for c in cases if c["e2e_ms"] > 0]),
            "cost_per_100k_usd": cand_cost_100k,
            "est_savings_per_100k_usd": savings_100k,
            "failure_breakdown": failures,
            "cases": cases,
        })

    return {
        "mode": "migration",
        "primary": {
            "label": primary.label,
            "model": primary.model,
            "p95_ms": _p95(primary_lat),
            "cost_per_100k_usd": primary_cost_100k,
        },
        "prompt_count": len(prompts),
        "candidates": cand_reports,
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    if report["mode"] == "audit":
        lines.append(f"# QuantServe Structural Contract Audit — `{report['model']}`\n")
        lines.append(f"- **Prompts tested:** {report['total']} (`benchmarks/prompts_50.jsonl`)")
        lines.append(f"- **Strict JSON & Tool-Call Pass Rate:** **{report['pass_rate_pct']}%** ({report['passed']}/{report['total']})")
        lines.append(f"- **P95 Latency:** {report['p95_ms']} ms")
        lines.append(f"- **Est. Cost / 100k Requests:** ${report['cost_per_100k_usd']:.2f}\n")
        lines.append("## Failure Breakdown")
        if report["failure_breakdown"]:
            lines.append("| Failure Type | Count |")
            lines.append("| :--- | ---: |")
            for ftype, cnt in sorted(report["failure_breakdown"].items(), key=lambda x: -x[1]):
                lines.append(f"| `{ftype}` | {cnt} |")
        else:
            lines.append("Zero structural failures detected.")
        failing = [c for c in report["cases"] if not c["passed"]][:5]
        if failing:
            lines.append("\n## Sample Failing Cases")
            for c in failing:
                lines.append(f"- **`{c['id']}` (`{c['category']}` → `{c['failure_type']}`):** {c['detail']}")
    else:
        p = report["primary"]
        lines.append(f"# QuantServe LLM Migration Teardown — Primary `{p['model']}` ({report['prompt_count']} Prompts)\n")
        lines.append("| Model | Structural Parity | P95 Latency | Cost / 100k req | Est. Savings / 100k | Top Failure Modes |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | :--- |")
        lines.append(f"| **{p['model']}** *(Primary)* | 100.0% | {p['p95_ms']} ms | ${p['cost_per_100k_usd']:.2f} | baseline | — |")
        for c in report["candidates"]:
            top_fail = ", ".join(f"`{k}` ({v})" for k, v in sorted(c["failure_breakdown"].items(), key=lambda x: -x[1])[:3]) or "none"
            lines.append(
                f"| `{c['model']}` | **{c['parity_pct']}%** ({c['matched']}/{c['total']}) | "
                f"{c['p95_ms']} ms | ${c['cost_per_100k_usd']:.2f} | ${c['est_savings_per_100k_usd']:.2f} | {top_fail} |"
            )

    lines.append("\n---\n*Reproduce in 30 seconds with [QuantServe](https://github.com/adimalkar/quantserve): `pip install git+https://github.com/adimalkar/quantserve.git && quantserve --demo`*\n")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run QuantServe's 50-prompt JSON & tool-calling benchmark teardown.")
    p.add_argument("--prompts", type=str, default=str(DEFAULT_PROMPTS))
    p.add_argument("--limit", type=int, default=None, help="Optional cap on number of prompts (e.g. 5 or 20)")
    p.add_argument("--audit-url", type=str, default=None, help="Single-model audit base URL")
    p.add_argument("--audit-model", type=str, default=None, help="Single-model audit model ID")
    p.add_argument("--audit-key-env", type=str, default="")
    p.add_argument("--primary-url", type=str, default=None, help="Primary model base URL")
    p.add_argument("--primary-model", type=str, default=None, help="Primary model ID")
    p.add_argument("--primary-key-env", type=str, default="OPENAI_API_KEY")
    p.add_argument("--candidate", action="append", default=[], help="Candidate spec: BASE_URL::MODEL[::API_KEY_ENV]")
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--max-daily-spend", type=float, default=10.0)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--db", type=str, default=".quantserve/benchmark_teardown.db")
    p.add_argument("--out", type=str, default=None, help="Optional output Markdown report path")
    p.add_argument("--json-out", type=str, default=None, help="Optional raw JSON output path")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    prompts = load_benchmark_prompts(Path(args.prompts), limit=args.limit)
    store = CaptureStore(args.db)
    try:
        if args.audit_url and args.audit_model:
            target = EndpointTarget(
                label=args.audit_model,
                base_url=args.audit_url,
                model=args.audit_model,
                api_key_env=args.audit_key_env,
            )
            report = asyncio.run(
                run_audit(
                    target=target,
                    prompts=prompts,
                    store=store,
                    concurrency=args.concurrency,
                    timeout_s=args.timeout,
                    max_tokens=args.max_tokens,
                    use_cache=not args.no_cache,
                    max_daily_spend_usd=args.max_daily_spend,
                )
            )
        elif args.primary_url and args.primary_model and args.candidate:
            primary = EndpointTarget(
                label=args.primary_model,
                base_url=args.primary_url,
                model=args.primary_model,
                api_key_env=args.primary_key_env,
            )
            cands = [parse_candidate_spec(s) for s in args.candidate]
            report = asyncio.run(
                run_migration_teardown(
                    primary=primary,
                    candidates=cands,
                    prompts=prompts,
                    store=store,
                    concurrency=args.concurrency,
                    timeout_s=args.timeout,
                    max_tokens=args.max_tokens,
                    use_cache=not args.no_cache,
                    max_daily_spend_usd=args.max_daily_spend,
                )
            )
        else:
            print("Specify either --audit-url + --audit-model, OR --primary-url + --primary-model + --candidate.", file=sys.stderr)
            return 2
    finally:
        store.close()

    md = render_markdown_report(report)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
