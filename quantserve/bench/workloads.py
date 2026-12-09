"""Realistic workload profiles (agentic, rag, coding, chat, batch) and JSONL trace replay."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class WorkloadItem:
    request_id: str
    messages: List[Dict[str, str]]
    max_tokens: int


@dataclass(frozen=True)
class WorkloadProfileSpec:
    name: str
    description: str
    default_slo_ttft_ms: float
    default_slo_tpot_ms: float
    default_max_tokens: int
    prompt_target_words: int


WORKLOAD_PROFILES: Dict[str, WorkloadProfileSpec] = {
    "agentic": WorkloadProfileSpec(
        name="agentic",
        description="Multi-step agentic tool-use & planning prompts (tight TTFT & TPOT SLOs)",
        default_slo_ttft_ms=500.0,
        default_slo_tpot_ms=35.0,
        default_max_tokens=128,
        prompt_target_words=280,
    ),
    "coding": WorkloadProfileSpec(
        name="coding",
        description="Interactive IDE code completion and refactoring (low decode latency)",
        default_slo_ttft_ms=450.0,
        default_slo_tpot_ms=30.0,
        default_max_tokens=160,
        prompt_target_words=220,
    ),
    "rag": WorkloadProfileSpec(
        name="rag",
        description="Long-context retrieval augmented generation (prefill & KV-cache heavy)",
        default_slo_ttft_ms=1500.0,
        default_slo_tpot_ms=45.0,
        default_max_tokens=128,
        prompt_target_words=1400,
    ),
    "chat": WorkloadProfileSpec(
        name="chat",
        description="Short conversational assistant turns",
        default_slo_ttft_ms=600.0,
        default_slo_tpot_ms=40.0,
        default_max_tokens=128,
        prompt_target_words=80,
    ),
    "batch": WorkloadProfileSpec(
        name="batch",
        description="Offline summarization & extraction (throughput-focused, relaxed SLOs)",
        default_slo_ttft_ms=3000.0,
        default_slo_tpot_ms=80.0,
        default_max_tokens=256,
        prompt_target_words=600,
    ),
}

_RAG_CONTEXT_CHUNK = (
    "Service Architecture Note: The distributed billing ledger processes idempotent webhook "
    "events through a partitioned queue with at-least-once delivery semantics. Each worker "
    "validates HMAC-SHA256 signatures, checks Redis deduplication keys with a 24-hour TTL, "
    "and commits double-entry journal rows inside a serializable PostgreSQL transaction. "
)

_CODING_SNIPPETS = [
    "Refactor this Python retry decorator to support async functions, exponential backoff with jitter, and configurable exception tuples.",
    "Write a thread-safe LRU cache in Python with O(1) get and put operations and TTL expiration support.",
    "Review this SQL query for N+1 pitfalls and propose a composite index for filtering by tenant_id, status, and created_at DESC.",
    "Implement a streaming SSE parser in Python that handles multi-line data fields, heartbeat comments, and partial UTF-8 chunks cleanly.",
]

_AGENTIC_PROMPTS = [
    "You are an SRE incident triage agent. Analyze the alert payload, list the top 3 root-cause hypotheses ordered by likelihood, and propose the exact read-only diagnostic commands to run first.",
    "You are a CI build-failure agent. Given a failing pytest traceback in an async HTTP client, outline a minimal reproduction step and the exact patch plan.",
    "You are a data pipeline planner. Break down migrating a 400M-row table from nightly batch ETL to incremental CDC with zero downtime into concrete numbered stages.",
    "You are a security reviewer. Audit a FastAPI JWT middleware snippet for token confusion, clock skew, and key-rotation failure modes.",
]


def _pad_to_words(seed_text: str, target_words: int, variant_idx: int) -> str:
    words = seed_text.split()
    if len(words) >= target_words:
        return " ".join(words[:target_words])
    parts = [seed_text, f"\n\n[Document Context #{variant_idx + 1}]"]
    current = len(words) + 3
    block_idx = 0
    while current < target_words:
        snippet = f"Section {block_idx + 1}: {_RAG_CONTEXT_CHUNK}"
        parts.append(snippet)
        current += len(snippet.split())
        block_idx += 1
    return " ".join(" ".join(parts).split()[:target_words])


def build_workload_items(
    profile: str = "agentic",
    num_requests: int = 20,
    trace_file: Optional[str] = None,
    max_tokens_override: Optional[int] = None,
) -> List[WorkloadItem]:
    """Generate deterministic workload items from a built-in profile or a JSONL trace file."""
    if trace_file:
        path = Path(trace_file)
        if not path.is_file():
            raise FileNotFoundError(f"Trace file not found: {trace_file}")
        items: List[WorkloadItem] = []
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "messages" in rec and isinstance(rec["messages"], list):
                    msgs = rec["messages"]
                elif "prompt" in rec:
                    msgs = [{"role": "user", "content": str(rec["prompt"])}]
                else:
                    # Replay anonymized token-length trace (input_tokens, output_tokens)
                    in_tok = int(rec.get("input_tokens", rec.get("prompt_tokens", 128)))
                    target_words = max(12, int(in_tok * 0.72))
                    text = _pad_to_words(
                        f"Summarize the key operational constraints from the following context (trace item {idx + 1}).",
                        target_words=target_words,
                        variant_idx=idx,
                    )
                    msgs = [{"role": "user", "content": text}]
                out_tok = max_tokens_override or int(rec.get("output_tokens", rec.get("max_tokens", 128)))
                items.append(WorkloadItem(request_id=f"trace-{idx:04d}", messages=msgs, max_tokens=max(8, out_tok)))
                if len(items) >= num_requests:
                    break
        if not items:
            raise ValueError(f"Trace file {trace_file} contained no valid records")
        # Cycle if trace has fewer rows than num_requests
        base_len = len(items)
        while len(items) < num_requests:
            src = items[len(items) % base_len]
            items.append(
                WorkloadItem(
                    request_id=f"trace-{len(items):04d}",
                    messages=src.messages,
                    max_tokens=src.max_tokens,
                )
            )
        return items

    prof_key = profile.strip().lower()
    if prof_key not in WORKLOAD_PROFILES:
        valid = ", ".join(sorted(WORKLOAD_PROFILES))
        raise ValueError(f"Unknown workload profile '{profile}'. Valid profiles: {valid}")

    spec = WORKLOAD_PROFILES[prof_key]
    max_tok = max_tokens_override or spec.default_max_tokens
    items = []
    for i in range(num_requests):
        if prof_key == "coding":
            base = _CODING_SNIPPETS[i % len(_CODING_SNIPPETS)]
            sys_msg = "You are a concise senior software engineer. Respond directly with clean code and brief reasoning."
        elif prof_key == "rag":
            base = f"Based strictly on the architecture notes below, answer: what TTL and transaction isolation level protect billing item #{i + 1}?"
            sys_msg = "Answer concisely using only the provided context."
        elif prof_key == "chat":
            base = f"Explain in 4 concise bullet points how KV-cache paging affects request #{i + 1} latency under high concurrency."
            sys_msg = "You are a helpful, concise technical assistant."
        elif prof_key == "batch":
            base = f"Extract all system components, protocols, and failure-handling mechanisms from batch document #{i + 1} as concise bullet points."
            sys_msg = "Extract structured facts concisely."
        else:  # agentic
            base = _AGENTIC_PROMPTS[i % len(_AGENTIC_PROMPTS)]
            sys_msg = "You are a precise autonomous engineering agent. Be concise and actionable."

        prompt_text = _pad_to_words(base, spec.prompt_target_words, variant_idx=i)
        items.append(
            WorkloadItem(
                request_id=f"{prof_key}-{i:04d}",
                messages=[
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": prompt_text},
                ],
                max_tokens=max_tok,
            )
        )
    return items
