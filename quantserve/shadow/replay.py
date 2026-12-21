"""Zero-primary-cost replay engine, content-addressed caching, and JSONL/CSV log importer."""
from __future__ import annotations

import asyncio
import csv
import io
import json
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from quantserve.shadow.anthropic import (
    ANTHROPIC_DEFAULT_VERSION,
    anthropic_messages_url,
    extract_anthropic_response,
    is_anthropic_endpoint,
    openai_request_to_anthropic,
)
from quantserve.shadow.config import (
    BridgeProfile,
    EndpointTarget,
    ShadowConfig,
    estimate_cost_usd,
    is_local_url,
    is_private_or_local_url,
    normalize_v1_url,
    openrouter_extra_headers,
    redact_payload,
)
from quantserve.shadow.bridge import _infer_value_schema, apply_bridge_to_request, apply_bridge_to_response
from quantserve.shadow.diff_engine import _try_parse_json, compare_outputs
from quantserve.shadow.store import CaptureStore, extract_forwarded_request_params, make_cache_key


class _CandidateSlot:
    def __init__(self, limit: int) -> None:
        self.limit = max(1, limit)
        self.sem = asyncio.Semaphore(self.limit)
        self.in_flight = 0
        self.waiting = 0


class CandidateConcurrencyLimiter:
    """Per-candidate-endpoint concurrency semaphore + bounded queue for live shadow mirroring.

    Prevents bursting single-slot local GPU servers (llama-swap, llama.cpp -np 1, Ollama) with
    concurrent shadow requests that cause spurious HTTP 429s and read timeouts.
    """

    def __init__(self) -> None:
        self._slots: Dict[str, _CandidateSlot] = {}

    def _slot_for(self, key: str, max_concurrency: int) -> _CandidateSlot:
        slot = self._slots.get(key)
        desired = max(1, int(max_concurrency))
        if slot is None or (slot.limit != desired and slot.in_flight == 0 and slot.waiting == 0):
            slot = _CandidateSlot(desired)
            self._slots[key] = slot
        return slot

    async def run(
        self,
        key: str,
        max_concurrency: int,
        max_queue: int,
        coro_factory: Callable[[], Any],
    ) -> Tuple[bool, Any]:
        """Run `coro_factory()` within the endpoint's concurrency limit.

        Returns `(True, result)` when executed, or `(False, None)` if the queue was full.
        """
        slot = self._slot_for(key, max_concurrency)
        if slot.in_flight >= slot.limit and slot.waiting >= max(0, int(max_queue)):
            return False, None

        slot.waiting += 1
        try:
            async with slot.sem:
                slot.waiting -= 1
                slot.in_flight += 1
                try:
                    return True, await coro_factory()
                finally:
                    slot.in_flight -= 1
        except BaseException:
            # If cancelled while still waiting for the semaphore
            if slot.waiting > 0:
                slot.waiting -= 1
            raise


def _parse_retry_after_s(raw_header: Optional[str], fallback_s: float) -> float:
    if not raw_header:
        return fallback_s
    try:
        val = float(raw_header.strip())
        if val >= 0:
            return min(30.0, val)
    except ValueError:
        pass
    return fallback_s


async def call_candidate_once(
    target: EndpointTarget,
    messages: List[Dict[str, Any]],
    store: CaptureStore,
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    use_cache: bool = True,
    max_daily_spend_usd: float = 2.0,
    timeout_s: float = 120.0,
    fallback_api_key: Optional[str] = None,
    redact_pii: bool = False,
    cache_ttl_s: Optional[int] = None,
    response_format: Optional[Any] = None,
    tool_choice: Optional[Any] = None,
    extra_params: Optional[Dict[str, Any]] = None,
    max_retries_429: int = 3,
    retry_base_delay_s: float = 0.5,
    bridge_override: Optional[BridgeProfile] = None,
    expected_json_schema: Optional[Dict[str, Any]] = None,
    expect_json: bool = False,
) -> Dict[str, Any]:
    """Invoke a candidate OpenAI-compatible or Anthropic endpoint with SQLite caching, 429 retry, and spend guard."""
    effective_timeout_s = target.resolved_timeout_s(timeout_s)
    use_anthropic = is_anthropic_endpoint(target.base_url, target.protocol)
    target_url = anthropic_messages_url(target.base_url) if use_anthropic else normalize_v1_url(target.base_url)
    forwarded_params = extract_forwarded_request_params(extra_params)
    if max_tokens is not None:
        forwarded_params["max_tokens"] = max_tokens
    if response_format is not None:
        forwarded_params["response_format"] = response_format
    if tool_choice is not None:
        forwarded_params["tool_choice"] = tool_choice

    active_bridge: Optional[BridgeProfile] = (
        bridge_override
        if bridge_override is not None
        else (target.bridge if (target.bridge and target.bridge.is_active()) else None)
    )
    eff_messages = messages
    eff_rf = forwarded_params.get("response_format")
    bridge_req_repairs: List[str] = []
    if active_bridge is not None and (bridge_override is not None or active_bridge.is_active()):
        eff_messages, forwarded_params, eff_max_tok, eff_rf, bridge_req_repairs = apply_bridge_to_request(
            active_bridge,
            messages,
            forwarded_params,
            tools=tools,
            max_tokens=forwarded_params.get("max_tokens"),
            response_format=forwarded_params.get("response_format"),
            force=True,
        )
        if eff_max_tok is not None:
            forwarded_params["max_tokens"] = eff_max_tok
        if eff_rf is not None:
            forwarded_params["response_format"] = eff_rf
        else:
            forwarded_params.pop("response_format", None)

    cache_extra = dict(forwarded_params)
    if active_bridge is not None and (bridge_override is not None or active_bridge.is_active()):
        cache_extra["_quantserve_bridge_fp"] = active_bridge.fingerprint()

    cache_key = make_cache_key(
        target_url,
        target.model,
        eff_messages,
        tools,
        temperature,
        extra_params=cache_extra,
    )

    if use_cache:
        cached = store.get_cached_response(cache_key, max_age_s=cache_ttl_s)
        if cached is not None:
            return {**cached, "from_cache": True}

    # Circuit-breaker: protect user's paid cloud API spend (local/private $0 servers are never blocked)
    is_paid = not is_private_or_local_url(target_url) or bool(target.input_price_per_1m or target.output_price_per_1m)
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
            "untested_reason": "spend_limit",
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
            messages=eff_messages,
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
            "messages": eff_messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        if temperature is not None:
            payload["temperature"] = temperature

    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(effective_timeout_s, connect=min(10.0, effective_timeout_s))) as client:
            resp: Optional[httpx.Response] = None
            attempts = max(0, int(max_retries_429)) + 1
            for attempt in range(attempts):
                resp = await client.post(post_url, headers=headers, json=payload)
                if resp.status_code != 429 or attempt + 1 >= attempts:
                    break
                delay_s = _parse_retry_after_s(
                    resp.headers.get("Retry-After"),
                    min(15.0, float(retry_base_delay_s) * (2 ** attempt)),
                )
                await asyncio.sleep(delay_s)
        assert resp is not None
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if resp.status_code != 200:
            body_excerpt = resp.text.strip()[:240]
            untested_reason: Optional[str] = None
            if resp.status_code == 429:
                untested_reason = "candidate_busy"
                detail = f": {body_excerpt[:180]}" if body_excerpt else ""
                err_msg = f"HTTP 429 (candidate busy/rate-limited after {max(0, int(max_retries_429))} retries){detail}"
            elif resp.status_code >= 500:
                untested_reason = "candidate_unavailable"
                reason_phrase = (resp.reason_phrase or "server error").strip()
                src_hint = "from proxy" if resp.status_code == 502 else reason_phrase
                detail = f" — {body_excerpt[:180]}" if body_excerpt else " — is the server running?"
                err_msg = f"Candidate unreachable (HTTP {resp.status_code} {src_hint}, {e2e_ms:.0f} ms){detail}"
            else:
                detail = f": {body_excerpt}" if body_excerpt else f" ({resp.reason_phrase or 'request error'})"
                err_msg = f"HTTP {resp.status_code}{detail}"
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
                "error": err_msg,
                "untested_reason": untested_reason,
                "from_cache": False,
            }

        data = resp.json()
        finish_reason: Optional[str] = None
        reasoning_tok = 0
        if use_anthropic:
            content, tool_calls, prompt_tok, comp_tok = extract_anthropic_response(data)
            stop_reason = data.get("stop_reason")
            finish_reason = "length" if stop_reason == "max_tokens" else (str(stop_reason) if stop_reason else None)
        else:
            choices = data.get("choices") or []
            c0 = choices[0] if choices and isinstance(choices[0], dict) else {}
            msg = c0.get("message") or {}
            fr_raw = c0.get("finish_reason")
            finish_reason = str(fr_raw) if fr_raw else None
            usage = data.get("usage") or {}
            prompt_tok = int(usage.get("prompt_tokens") or 0)
            comp_tok = int(usage.get("completion_tokens") or 0)
            comp_details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
            reasoning_tok = int(comp_details.get("reasoning_tokens") or 0)
            if reasoning_tok == 0 and isinstance(msg, dict):
                r_txt = msg.get("reasoning_content") or msg.get("reasoning") or ""
                if isinstance(r_txt, str) and r_txt.strip():
                    reasoning_tok = max(1, len(r_txt) // 4)
            content = str((msg or {}).get("content") or "")
            tool_calls = (msg or {}).get("tool_calls") or []
            if not isinstance(tool_calls, list):
                tool_calls = []

        bridge_resp_repairs: List[str] = []
        if active_bridge is not None and (bridge_override is not None or active_bridge.is_active()):
            content, tool_calls, bridge_resp_repairs = apply_bridge_to_response(
                active_bridge,
                content,
                tool_calls,
                tools=tools,
                expected_schema=expected_json_schema,
                response_format=eff_rf,
                expect_json=expect_json,
                force=True,
            )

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
            "reasoning_tokens": reasoning_tok,
            "finish_reason": finish_reason,
            "cost_usd": cost_usd,
            "error": None,
            "untested_reason": None,
            "from_cache": False,
            "bridge_repairs": bridge_req_repairs + bridge_resp_repairs,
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
    except httpx.TimeoutException as exc:
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": False,
            "status": 504,
            "content": "",
            "tool_calls": [],
            "ttft_ms": None,
            "e2e_ms": e2e_ms,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "error": (
                f"Candidate timed out after {effective_timeout_s:g}s ({type(exc).__name__} — "
                f"increase candidate_timeout_s in quantserve.yaml or Configure)"
            ),
            "untested_reason": "candidate_timeout",
            "from_cache": False,
        }
    except httpx.ConnectError as exc:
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
            "error": f"Candidate unreachable ({type(exc).__name__}: {exc or target_url})",
            "untested_reason": "candidate_unreachable",
            "from_cache": False,
        }
    except (httpx.HTTPError, OSError) as exc:
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        detail_msg = str(exc).strip() or target_url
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
            "error": f"Candidate unreachable ({type(exc).__name__}, {e2e_ms:.0f} ms): {detail_msg} — is the server running?",
            "untested_reason": "candidate_unavailable",
            "from_cache": False,
        }
    except Exception as exc:
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        detail_msg = str(exc).strip() or f"after {effective_timeout_s:g}s"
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
            "error": f"{type(exc).__name__}: {detail_msg}",
            "untested_reason": None,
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
    limiter: Optional[CandidateConcurrencyLimiter] = None,
    timeout_s: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Run candidate(s) against a captured primary request and persist deterministic diffs."""
    targets = candidates if candidates is not None else config.candidates
    if not targets:
        return []
    effective_use_cache = config.use_cache if use_cache is None else use_cache
    base_timeout = float(timeout_s) if timeout_s is not None else float(config.candidate_timeout_s)

    async def _run_one(cand: EndpointTarget) -> Dict[str, Any]:
        use_anth = is_anthropic_endpoint(cand.base_url, cand.protocol)
        t_url = anthropic_messages_url(cand.base_url) if use_anth else normalize_v1_url(cand.base_url)
        forwarded = extract_forwarded_request_params(extra_params)

        # Serve cache hits immediately without consuming a candidate concurrency slot
        cand_bridge = cand.bridge if (cand.bridge and cand.bridge.is_active()) else None
        p_parsed, _ = _try_parse_json(primary_content or "")
        row_schema = _infer_value_schema(p_parsed) if isinstance(p_parsed, dict) else None
        expect_json = p_parsed is not None

        res: Optional[Dict[str, Any]] = None
        if effective_use_cache:
            ck_messages = messages
            ck_extra = dict(forwarded)
            if cand_bridge is not None:
                ck_messages, ck_extra, ck_mt, ck_rf, _ = apply_bridge_to_request(
                    cand_bridge,
                    messages,
                    ck_extra,
                    tools=tools,
                    max_tokens=ck_extra.get("max_tokens"),
                    response_format=ck_extra.get("response_format"),
                    force=True,
                )
                if ck_mt is not None:
                    ck_extra["max_tokens"] = ck_mt
                if ck_rf is not None:
                    ck_extra["response_format"] = ck_rf
                else:
                    ck_extra.pop("response_format", None)
                ck_extra["_quantserve_bridge_fp"] = cand_bridge.fingerprint()
            ck = make_cache_key(t_url, cand.model, ck_messages, tools, temperature, extra_params=ck_extra)
            cached = store.get_cached_response(ck)
            if cached is not None:
                res = {**cached, "from_cache": True}

        if res is None:
            async def _invoke() -> Dict[str, Any]:
                return await call_candidate_once(
                    target=cand,
                    messages=messages,
                    store=store,
                    tools=tools,
                    temperature=temperature,
                    use_cache=effective_use_cache,
                    max_daily_spend_usd=config.max_daily_spend_usd,
                    timeout_s=cand.resolved_timeout_s(base_timeout),
                    redact_pii=config.redact_pii,
                    extra_params=extra_params,
                    expected_json_schema=row_schema,
                    expect_json=expect_json,
                )

            if limiter is not None:
                ran, maybe_res = await limiter.run(
                    key=t_url,
                    max_concurrency=cand.resolved_max_concurrency(),
                    max_queue=cand.max_queue,
                    coro_factory=_invoke,
                )
                if not ran:
                    res = {
                        "ok": False,
                        "status": 429,
                        "content": "",
                        "tool_calls": [],
                        "ttft_ms": None,
                        "e2e_ms": 0.0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "cost_usd": 0.0,
                        "error": f"Skipped shadow — candidate busy (queue full: max_queue={cand.max_queue})",
                        "untested_reason": "candidate_busy",
                        "from_cache": False,
                    }
                else:
                    res = maybe_res
            else:
                res = await _invoke()

        assert res is not None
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
            candidate_untested_reason=res.get("untested_reason"),
            latency_ratio_warn=config.latency_ratio_warn,
            latency_slo_ms=config.latency_slo_ms,
            fail_on_latency=config.fail_on_latency,
            strict_json_values=config.strict_json_values,
            candidate_finish_reason=res.get("finish_reason"),
            candidate_completion_tokens=int(res.get("completion_tokens") or 0),
            candidate_http_status=res.get("status"),
            candidate_reasoning_tokens=int(res.get("reasoning_tokens") or 0),
            candidate_max_tokens=forwarded.get("max_tokens") or forwarded.get("max_completion_tokens"),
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
    concurrency: Optional[int] = None,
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
    eff_concurrency = max(1, int(concurrency)) if concurrency is not None else candidate.resolved_max_concurrency()
    sem = asyncio.Semaphore(eff_concurrency)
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


def parse_uploaded_logs_with_errors(raw_text: str, filename: str = "upload.jsonl") -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse uploaded JSONL/JSON/CSV logs, skipping malformed lines and returning (rows, warnings)."""
    text = raw_text.strip()
    if not text:
        return [], []

    rows: List[Dict[str, Any]] = []
    warnings: List[str] = []
    if filename.lower().endswith(".csv"):
        try:
            reader = csv.DictReader(io.StringIO(text))
            for idx, row in enumerate(reader, start=2):
                prompt = row.get("prompt") or row.get("input") or row.get("user") or ""
                expected = row.get("expected_content") or row.get("response") or row.get("output") or row.get("primary_output") or ""
                if not prompt:
                    warnings.append(f"Row {idx}: missing prompt/input/user column")
                    continue
                if not str(expected).strip():
                    warnings.append(f"Row {idx}: missing baseline response (response/expected_content/output column); skipped")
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
        except Exception as exc:
            warnings.append(f"CSV parse error: {exc}")
        return rows, warnings

    # Support single JSON array files (e.g. .json) as well as line-delimited JSONL
    if text.startswith("["):
        try:
            arr = json.loads(text)
            if isinstance(arr, list):
                raw_items = [(i + 1, item) for i, item in enumerate(arr)]
            else:
                raw_items = []
        except json.JSONDecodeError as exc:
            return [], [f"Invalid JSON array: {exc}"]
    else:
        raw_items = []
        for lineno, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                warnings.append(f"Line {lineno}: invalid JSON ({exc.msg})")
                continue
            if not isinstance(obj, dict):
                warnings.append(f"Line {lineno}: expected JSON object")
                continue
            raw_items.append((lineno, obj))

    for lineno, obj in raw_items:
        if not isinstance(obj, dict):
            warnings.append(f"Record {lineno}: expected JSON object")
            continue
        if "messages" in obj and isinstance(obj["messages"], list):
            msgs = obj["messages"]
        elif "prompt" in obj:
            msgs = [{"role": "user", "content": str(obj["prompt"])}]
        elif "input" in obj:
            msgs = [{"role": "user", "content": str(obj["input"])}]
        else:
            warnings.append(f"Line {lineno}: missing 'messages', 'prompt', or 'input'")
            continue

        expected = (
            obj.get("expected_content")
            or obj.get("primary_content")
            or obj.get("response")
            or obj.get("output")
            or ""
        )
        expected_tool_calls = obj.get("expected_tool_calls") or obj.get("tool_calls") or []
        if not isinstance(expected_tool_calls, list):
            expected_tool_calls = []

        trailing_asst_empty = False
        # QA-19: Support transcript-only JSONL records where the baseline is the trailing assistant turn
        if not str(expected).strip() and not expected_tool_calls:
            if len(msgs) >= 2 and isinstance(msgs[-1], dict) and str(msgs[-1].get("role") or "").lower() == "assistant":
                last_asst = msgs[-1]
                asst_content = str(last_asst.get("content") or "")
                asst_tools = last_asst.get("tool_calls") or []
                if not isinstance(asst_tools, list):
                    asst_tools = []
                if asst_content.strip() or asst_tools:
                    expected = asst_content
                    expected_tool_calls = asst_tools
                    msgs = msgs[:-1]
                else:
                    trailing_asst_empty = True

        if not str(expected).strip() and not expected_tool_calls:
            if trailing_asst_empty:
                warnings.append(
                    f"Line {lineno}: trailing 'assistant' turn is empty (truncated baseline?); skipped"
                )
            else:
                warnings.append(
                    f"Line {lineno}: missing baseline response (provide 'response'/'expected_content' or end 'messages' with an 'assistant' turn); skipped"
                )
            continue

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
                "expected_tool_calls": expected_tool_calls,
                "primary_model": str(obj.get("model") or obj.get("primary_model") or "uploaded-baseline"),
            }
        )
    return rows, warnings


def parse_uploaded_logs(raw_text: str, filename: str = "upload.jsonl") -> List[Dict[str, Any]]:
    """Parse user-uploaded JSONL or CSV prompt/response logs into normalized capture rows."""
    rows, _warnings = parse_uploaded_logs_with_errors(raw_text, filename=filename)
    return rows
