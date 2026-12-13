"""Zero-primary-cost replay engine, content-addressed caching, and JSONL/CSV log importer."""
from __future__ import annotations

import asyncio
import csv
import io
import json
import time
from typing import Any, Callable, Dict, List, Optional

import httpx

from quantserve.shadow.anthropic import (
    ANTHROPIC_DEFAULT_VERSION,
    anthropic_messages_url,
    extract_anthropic_response,
    is_anthropic_endpoint,
    openai_request_to_anthropic,
)
from quantserve.shadow.config import (
    EndpointTarget,
    ShadowConfig,
    estimate_cost_usd,
    is_local_url,
    normalize_v1_url,
    openrouter_extra_headers,
    redact_payload,
)
from quantserve.shadow.diff_engine import compare_outputs
from quantserve.shadow.store import CaptureStore, extract_forwarded_request_params, make_cache_key


async def call_candidate_once(
    target: EndpointTarget,
    messages: List[Dict[str, Any]],
    store: CaptureStore,
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    use_cache: bool = True,
    max_daily_spend_usd: float = 2.0,
    timeout_s: float = 90.0,
    fallback_api_key: Optional[str] = None,
    redact_pii: bool = False,
    cache_ttl_s: Optional[int] = None,
    response_format: Optional[Any] = None,
    tool_choice: Optional[Any] = None,
    extra_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Invoke a candidate OpenAI-compatible or Anthropic endpoint with SQLite caching and spend guard."""
    use_anthropic = is_anthropic_endpoint(target.base_url, target.protocol)
    target_url = anthropic_messages_url(target.base_url) if use_anthropic else normalize_v1_url(target.base_url)
    forwarded_params = extract_forwarded_request_params(extra_params)
    if max_tokens is not None:
        forwarded_params["max_tokens"] = max_tokens
    if response_format is not None:
        forwarded_params["response_format"] = response_format
    if tool_choice is not None:
        forwarded_params["tool_choice"] = tool_choice

    cache_key = make_cache_key(
        target_url,
        target.model,
        messages,
        tools,
        temperature,
        extra_params=forwarded_params,
    )

    if use_cache:
        cached = store.get_cached_response(cache_key, max_age_s=cache_ttl_s)
        if cached is not None:
            return {**cached, "from_cache": True}

    # Circuit-breaker: protect user's paid cloud API spend (local $0 servers are never blocked)
    is_paid = not is_local_url(target_url) or bool(target.input_price_per_1m or target.output_price_per_1m)
    if is_paid and max_daily_spend_usd >= 0 and store.get_today_spend_usd() >= max_daily_spend_usd:
        return {
            "ok": False,
            "status": 429,
            "content": "",
            "tool_calls": [],
            "ttft_ms": None,
            "e2e_ms": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "error": f"Daily shadow spend limit (${max_daily_spend_usd:.2f}) reached; paused to protect billing.",
            "from_cache": False,
        }

    headers: Dict[str, str] = {"Content-Type": "application/json", **openrouter_extra_headers(target_url)}
    api_key = target.resolved_api_key(fallback_header=fallback_api_key)
    if use_anthropic:
        headers["anthropic-version"] = ANTHROPIC_DEFAULT_VERSION
        if api_key:
            headers["x-api-key"] = api_key
        post_url = target_url
        payload = openai_request_to_anthropic(
            messages=messages,
            model=target.model,
            tools=tools,
            temperature=temperature,
            max_tokens=forwarded_params.get("max_tokens"),
            extra_params=forwarded_params,
        )
    else:
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        post_url = f"{target_url}/chat/completions"
        payload = {
            **forwarded_params,
            "model": target.model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        if temperature is not None:
            payload["temperature"] = temperature

    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=10.0)) as client:
            resp = await client.post(post_url, headers=headers, json=payload)
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if resp.status_code != 200:
            return {
                "ok": False,
                "status": resp.status_code,
                "content": "",
                "tool_calls": [],
                "ttft_ms": None,
                "e2e_ms": e2e_ms,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
                "error": f"HTTP {resp.status_code}: {resp.text[:240]}",
                "from_cache": False,
            }

        data = resp.json()
        if use_anthropic:
            content, tool_calls, prompt_tok, comp_tok = extract_anthropic_response(data)
        else:
            choices = data.get("choices") or []
            msg = choices[0].get("message") if choices and isinstance(choices[0], dict) else {}
            usage = data.get("usage") or {}
            prompt_tok = int(usage.get("prompt_tokens") or 0)
            comp_tok = int(usage.get("completion_tokens") or 0)
            content = str((msg or {}).get("content") or "")
            tool_calls = (msg or {}).get("tool_calls") or []
            if not isinstance(tool_calls, list):
                tool_calls = []

        cost_usd = estimate_cost_usd(
            model=target.model,
            base_url=target_url,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            input_price_per_1m=target.input_price_per_1m,
            output_price_per_1m=target.output_price_per_1m,
        )
        if cost_usd > 0:
            store.record_spend_usd(cost_usd)

        result = {
            "ok": True,
            "status": 200,
            "content": content,
            "tool_calls": tool_calls,
            "ttft_ms": round(e2e_ms * 0.35, 2),
            "e2e_ms": e2e_ms,
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "cost_usd": cost_usd,
            "error": None,
            "from_cache": False,
        }
        if use_cache:
            cached_payload = (
                {
                    **result,
                    "content": redact_payload(result["content"]),
                    "tool_calls": redact_payload(result["tool_calls"]),
                }
                if redact_pii
                else result
            )
            store.put_cached_response(cache_key, cached_payload)
        return result
    except Exception as exc:
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": False,
            "status": 502,
            "content": "",
            "tool_calls": [],
            "ttft_ms": None,
            "e2e_ms": e2e_ms,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
            "from_cache": False,
        }


async def mirror_capture_to_candidates(
    store: CaptureStore,
    config: ShadowConfig,
    capture_id: str,
    messages: List[Dict[str, Any]],
    primary_content: str,
    primary_tool_calls: Optional[List[Dict[str, Any]]],
    primary_e2e_ms: Optional[float],
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: Optional[float] = None,
    candidates: Optional[List[EndpointTarget]] = None,
    extra_params: Optional[Dict[str, Any]] = None,
    use_cache: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Run candidate(s) against a captured primary request and persist deterministic diffs."""
    targets = candidates if candidates is not None else config.candidates
    if not targets:
        return []
    effective_use_cache = config.use_cache if use_cache is None else use_cache

    async def _run_one(cand: EndpointTarget) -> Dict[str, Any]:
        res = await call_candidate_once(
            target=cand,
            messages=messages,
            store=store,
            tools=tools,
            temperature=temperature,
            use_cache=effective_use_cache,
            max_daily_spend_usd=config.max_daily_spend_usd,
            redact_pii=config.redact_pii,
            extra_params=extra_params,
        )
        content_to_store = redact_payload(res["content"]) if config.redact_pii else res["content"]
        tc_to_store = redact_payload(res["tool_calls"]) if config.redact_pii else res["tool_calls"]

        diff = compare_outputs(
            primary_content=primary_content,
            candidate_content=res["content"],
            primary_tool_calls=primary_tool_calls,
            candidate_tool_calls=res["tool_calls"],
            primary_e2e_ms=primary_e2e_ms,
            candidate_e2e_ms=res["e2e_ms"],
            candidate_error=res["error"],
            tools_requested=bool(tools),
        )
        store.upsert_shadow_result(
            capture_id=capture_id,
            candidate_label=cand.label,
            candidate_url=normalize_v1_url(cand.base_url),
            candidate_model=cand.model,
            content=content_to_store,
            tool_calls=tc_to_store,
            ttft_ms=res["ttft_ms"],
            e2e_ms=res["e2e_ms"],
            prompt_tokens=res["prompt_tokens"],
            completion_tokens=res["completion_tokens"],
            cost_usd=res["cost_usd"],
            status=res["status"],
            error=res["error"],
            from_cache=res["from_cache"],
            diff_status=diff.status,
            failure_type=diff.failure_type,
            similarity_score=diff.similarity_score,
            diff_details=diff.to_dict(),
        )
        return {
            "candidate": cand.label,
            "status": diff.status,
            "failure_type": diff.failure_type,
            "from_cache": res["from_cache"],
            "e2e_ms": res["e2e_ms"],
        }

    return list(await asyncio.gather(*(_run_one(c) for c in targets)))


async def replay_captures(
    store: CaptureStore,
    config: ShadowConfig,
    candidate: EndpointTarget,
    only_diverged: bool = False,
    source_candidate_label: Optional[str] = None,
    limit: Optional[int] = None,
    concurrency: int = 4,
    use_cache: Optional[bool] = None,
    on_progress: Optional[Callable[[int, int, str, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Replay captured production requests against a candidate model (primary is NEVER re-billed)."""
    rows = store.iter_captures_for_replay(
        only_diverged=only_diverged,
        candidate_label=source_candidate_label,
        limit=limit,
    )
    if not rows:
        return {"replayed": 0, "cache_hits": 0, "candidate": candidate.label, "summary": store.get_summary(candidate.label, config.monthly_request_volume)}

    # When replaying diverged cases (typically after a prompt/server/param fix), bypass stale cache
    # by default unless the caller explicitly asked to reuse cache.
    effective_use_cache = (False if only_diverged else config.use_cache) if use_cache is None else use_cache
    sem = asyncio.Semaphore(max(1, concurrency))
    total = len(rows)
    completed = 0

    async def _replay_row(row: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal completed
        async with sem:
            res = await mirror_capture_to_candidates(
                store=store,
                config=config,
                capture_id=row["id"],
                messages=row["messages"],
                primary_content=row["primary_content"],
                primary_tool_calls=row["primary_tool_calls"],
                primary_e2e_ms=row["primary_e2e_ms"],
                tools=row["tools"],
                temperature=row["temperature"],
                candidates=[candidate],
                extra_params=row.get("extra_params"),
                use_cache=effective_use_cache,
            )
            outcome = res[0]
            completed += 1
            if on_progress is not None:
                try:
                    on_progress(completed, total, str(row["id"]), outcome)
                except Exception:
                    pass
            return outcome

    outcomes = list(await asyncio.gather(*(_replay_row(r) for r in rows)))
    cache_hits = sum(1 for o in outcomes if o.get("from_cache"))
    return {
        "replayed": len(outcomes),
        "cache_hits": cache_hits,
        "candidate": candidate.label,
        "summary": store.get_summary(candidate.label, config.monthly_request_volume),
    }


def parse_uploaded_logs(raw_text: str, filename: str = "upload.jsonl") -> List[Dict[str, Any]]:
    """Parse user-uploaded JSONL or CSV prompt/response logs into normalized capture rows."""
    text = raw_text.strip()
    if not text:
        return []

    rows: List[Dict[str, Any]] = []
    if filename.lower().endswith(".csv"):
        reader = csv.DictReader(io.StringIO(text))
        for row in reader:
            prompt = row.get("prompt") or row.get("input") or row.get("user") or ""
            expected = row.get("expected_content") or row.get("response") or row.get("output") or row.get("primary_output") or ""
            if not prompt:
                continue
            msgs = []
            if row.get("system"):
                msgs.append({"role": "system", "content": row["system"]})
            msgs.append({"role": "user", "content": prompt})
            rows.append(
                {
                    "messages": msgs,
                    "expected_content": expected,
                    "primary_model": row.get("model") or "uploaded-baseline",
                }
            )
        return rows

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "messages" in obj and isinstance(obj["messages"], list):
            msgs = obj["messages"]
        elif "prompt" in obj:
            msgs = [{"role": "user", "content": str(obj["prompt"])}]
        elif "input" in obj:
            msgs = [{"role": "user", "content": str(obj["input"])}]
        else:
            continue

        expected = (
            obj.get("expected_content")
            or obj.get("primary_content")
            or obj.get("response")
            or obj.get("output")
            or ""
        )
        # Preserve forwarded generation params from uploaded JSONL (either nested extra_params or top-level)
        upload_extras = extract_forwarded_request_params(obj.get("extra_params") if isinstance(obj.get("extra_params"), dict) else None)
        for pkey in (
            "response_format",
            "tool_choice",
            "stop",
            "top_p",
            "seed",
            "parallel_tool_calls",
            "frequency_penalty",
            "presence_penalty",
            "reasoning_effort",
            "logit_bias",
            "max_tokens",
            "max_completion_tokens",
        ):
            if pkey in obj and obj[pkey] is not None and pkey not in upload_extras:
                upload_extras[pkey] = obj[pkey]
        rows.append(
            {
                "id": obj.get("id"),
                "messages": msgs,
                "tools": obj.get("tools"),
                "temperature": obj.get("temperature"),
                "extra_params": upload_extras or None,
                "expected_content": str(expected),
                "expected_tool_calls": obj.get("expected_tool_calls") or obj.get("tool_calls") or [],
                "primary_model": str(obj.get("model") or obj.get("primary_model") or "uploaded-baseline"),
            }
        )
    return rows
