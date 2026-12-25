"""Full-scale real recorded Demo Dataset captured through QuantServe across 7 popular GitHub codebases.

All 36 prompts, nested JSON outputs (up to 3.6 KB), 4 multi-turn coding-agent sessions with full 6-tool
schemas, latencies, token counts, and USD costs in `demo_dataset.json` are real live captures from
public GitHub repositories:
- vllm-project/vllm (manifest, PR review, bug triage, commit, 3-turn coding-agent session)
- fastapi/fastapi (manifest, PR review, commit, 3-turn coding-agent session)
- BerriAI/litellm (manifest, PR review, bug triage, commit, 3-turn coding-agent session)
- langchain-ai/langchain (manifest, PR review, bug triage)
- pydantic/pydantic (manifest, PR review, bug triage)
- ggml-org/llama.cpp (manifest, PR review, 2 bug triages)
- anomalyco/opencode (manifest, PR review, commit, 3-turn coding-agent session)

Primary: GPT-4o (`openai/gpt-4o`)
Candidates: GPT-4.1-mini, Gemini-2.5-Flash-Lite, Llama-4-Maverick, Primary (Self A/A)
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict, List

from quantserve.shadow.diff_engine import compare_outputs
from quantserve.shadow.store import CaptureStore

DEMO_DATASET_PATH = Path(__file__).with_name("demo_dataset.json")


@lru_cache(maxsize=1)
def load_demo_raw() -> Dict[str, Any]:
    """Load the packaged real famous-repo demo JSON."""
    return json.loads(DEMO_DATASET_PATH.read_text(encoding="utf-8"))


def _first_user_prompt(messages: List[Dict[str, Any]]) -> str:
    for msg in messages:
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()[:240]
    return ""


def load_demo_dataset(store: CaptureStore) -> Dict[str, Any]:
    """Seed SQLite with real GPT-4o vs. DeepSeek-V3 / GPT-4.1-mini / Llama-3.3-70B captures."""
    store.clear_captures(session_tag="demo")
    dataset = load_demo_raw()
    captures: List[Dict[str, Any]] = list(dataset.get("captures") or [])
    candidate_labels: List[str] = list(dataset.get("candidates") or [])

    for row in captures:
        primary = row["primary"]
        messages = row["messages"]
        tools = row.get("tools")
        extra_params = row.get("extra_params")
        session_id = row.get("session_id")
        p_tools = primary.get("tool_calls") or []
        p_ms = primary.get("e2e_ms")

        cid = store.insert_capture(
            capture_id=row["id"],
            session_tag="demo",
            session_id=session_id,
            route="primary",
            primary_label=primary["label"],
            primary_url=primary["url"],
            primary_model=primary["model"],
            messages=messages,
            tools=tools,
            temperature=row.get("temperature", 0.0),
            extra_params=extra_params,
            primary_content=primary.get("content") or "",
            primary_tool_calls=p_tools,
            primary_ttft_ms=primary.get("ttft_ms"),
            primary_e2e_ms=p_ms,
            primary_prompt_tokens=int(primary.get("prompt_tokens") or 0),
            primary_completion_tokens=int(primary.get("completion_tokens") or 0),
            primary_cost_usd=float(primary.get("cost_usd") or 0.0),
            streamed=False,
        )

        if session_id:
            store.record_session_turn(
                session_id=session_id,
                route="primary",
                model=primary["model"],
                label=primary["label"],
                first_prompt=_first_user_prompt(messages),
                tool_calls=len(p_tools),
                e2e_ms=float(p_ms or 0.0),
            )

        response_format = (extra_params or {}).get("response_format") if isinstance(extra_params, dict) else None
        for cand in row.get("candidates") or []:
            c_tools = cand.get("tool_calls") or []
            c_ms = cand.get("e2e_ms")
            diff = compare_outputs(
                primary_content=primary.get("content") or "",
                candidate_content=cand.get("content") or "",
                primary_tool_calls=p_tools,
                candidate_tool_calls=c_tools,
                primary_e2e_ms=p_ms,
                candidate_e2e_ms=c_ms,
                tools_requested=bool(tools),
                tools_schema=tools,
                response_format=response_format,
            )
            store.upsert_shadow_result(
                capture_id=cid,
                candidate_label=cand["label"],
                candidate_url=cand["url"],
                candidate_model=cand["model"],
                content=cand.get("content") or "",
                tool_calls=c_tools,
                ttft_ms=cand.get("ttft_ms"),
                e2e_ms=c_ms,
                prompt_tokens=int(cand.get("prompt_tokens") or 0),
                completion_tokens=int(cand.get("completion_tokens") or 0),
                cost_usd=float(cand.get("cost_usd") or 0.0),
                diff_status=diff.status,
                failure_type=diff.failure_type,
                similarity_score=diff.similarity_score,
                diff_details=diff.to_dict(),
            )

    return {
        "loaded_captures": len(captures),
        "candidates": candidate_labels,
        "repos": list(dataset.get("repos") or []),
    }
