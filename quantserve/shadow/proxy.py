"""Unified aiohttp server: Drop-in OpenAI Shadow Proxy (/v1/*) + REST API (/api/*) + Local Web UI (/)."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import aiohttp
from aiohttp import web
import httpx
from pydantic import ValidationError

from quantserve.shadow.anthropic import (
    ANTHROPIC_DEFAULT_BASE_URL,
    ANTHROPIC_DEFAULT_VERSION,
    AnthropicStreamAccumulator,
    anthropic_count_tokens_url,
    anthropic_messages_url,
    anthropic_request_to_openai,
    extract_anthropic_response,
    is_anthropic_endpoint,
)
from quantserve.shadow.bridge import (
    apply_bridge_to_request,
    apply_bridge_to_response,
    prove_bridge_profile,
    synthesize_bridge_profile,
)
from quantserve.shadow.circuit_breaker import CandidateCircuitBreaker, is_outage_status
from quantserve.shadow.config import (
    MODEL_PRICING_PER_1M,
    PROVIDER_PRESETS,
    BridgeProfile,
    EndpointTarget,
    ShadowConfig,
    WorkflowSplitConfig,
    WorkflowSplitRule,
    discover_local_servers,
    estimate_cost_usd,
    is_private_or_local_url,
    lookup_model_pricing,
    normalize_v1_url,
    openrouter_extra_headers,
    redact_payload,
    save_shadow_config,
)
from quantserve.shadow.workflow_split import fingerprint_workflow
from quantserve.shadow.demo_data import load_demo_dataset
from quantserve.shadow.judge import run_judge_on_ambiguous
from quantserve.shadow.replay import (
    CandidateConcurrencyLimiter,
    call_candidate_once,
    mirror_capture_to_candidates,
    parse_uploaded_logs,
    parse_uploaded_logs_with_errors,
    replay_captures,
)
from quantserve.shadow.repo_scanner import (
    DiscoveredTrace,
    browse_local_directory,
    clone_or_update_repo_url,
    discover_recent_agent_sessions,
    is_repo_url_like,
    run_codebase_scan_comparison,
    scan_codebase,
    serialize_scan_result,
)
from quantserve.shadow.store import CaptureStore, extract_forwarded_request_params, make_cache_key
from quantserve.shadow.token_saver import (
    LoopGuard,
    PrefixStabilityTracker,
    build_anthropic_message_response,
    build_anthropic_sse_chunks,
    build_openai_chat_response,
    build_openai_sse_chunks,
    estimate_prompt_tokens,
    inject_prompt_cache_breakpoints,
    is_auxiliary_utility_turn,
)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
logger = logging.getLogger(__name__)
_CLIENT_DISCONNECT_ERRORS = (ConnectionResetError, aiohttp.ClientConnectionResetError, RuntimeError)


async def _safe_write_chunk(stream_out: web.StreamResponse, chunk: bytes, label: str = "stream") -> bool:
    """Write a chunk to a StreamResponse; return False if the client already disconnected."""
    try:
        await stream_out.write(chunk)
        return True
    except _CLIENT_DISCONNECT_ERRORS as exc:
        logger.debug("Client disconnected during %s write: %s", label, exc)
        return False


async def _safe_write_eof(stream_out: web.StreamResponse, label: str = "stream") -> None:
    """Finish an SSE StreamResponse without raising if the client already closed the transport."""
    try:
        await stream_out.write_eof()
    except _CLIENT_DISCONNECT_ERRORS as exc:
        logger.debug("Client closed transport before %s write_eof: %s", label, exc)

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_SAFE_API_KEY_ENV_RE = re.compile(r"^[A-Z][A-Z0-9_]*_API_KEY$")
_V1_CORS_ALLOW_HEADERS = (
    "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta, "
    "HTTP-Referer, X-Title, X-QuantServe-Session, X-Session-Id, X-Hermes-Session, "
    "X-OpenCode-Session, X-Cline-Session, X-QuantServe-Tag, X-QuantServe-Shadow, "
    "X-QuantServe-Route-Override, X-QuantServe-Cache"
)
_SESSION_HEADERS = (
    "X-QuantServe-Session",
    "X-Session-Id",
    "X-Hermes-Session",
    "X-OpenCode-Session",
    "X-Cline-Session",
    "X-Conversation-Id",
)


def _parse_request_controls(request: web.Request) -> Dict[str, Any]:
    """Parse optional per-request proxy control headers (Portkey/Helicone-style ergonomics)."""
    raw_tag = (request.headers.get("X-QuantServe-Tag") or "").strip()
    tag = re.sub(r"[^A-Za-z0-9._:/ -]+", "_", raw_tag).strip()[:64] if raw_tag else None

    raw_shadow = (request.headers.get("X-QuantServe-Shadow") or "").strip().lower()
    if raw_shadow in {"off", "false", "0", "skip", "none"}:
        shadow_mode: Optional[str] = "off"
    elif raw_shadow in {"force", "on", "true", "1"}:
        shadow_mode = "force"
    else:
        shadow_mode = None

    raw_route = (request.headers.get("X-QuantServe-Route-Override") or "").strip().lower()
    route_override = raw_route if raw_route in {"primary", "canary"} else None

    raw_cache = (request.headers.get("X-QuantServe-Cache") or "").strip().lower()
    cache_bypass = raw_cache in {"bypass", "off", "false", "0", "no-cache"}

    return {
        "tag": tag or None,
        "shadow_mode": shadow_mode,
        "route_override": route_override,
        "cache_bypass": cache_bypass,
    }


def _candidate_circuit_key(cand: EndpointTarget) -> str:
    return f"{cand.label}|{normalize_v1_url(cand.base_url)}"


def _derive_session_id(
    request: web.Request,
    messages: List[Dict[str, Any]],
    system: Any = None,
) -> Tuple[str, str]:
    """Return `(session_id, first_user_prompt)` for sticky canary routing & task-level tracking."""
    first_user = ""
    sys_text = ""
    if isinstance(system, str):
        sys_text = system.strip()[:512]
    elif isinstance(system, list):
        sys_text = "\n".join(str(b.get("text") or "") for b in system if isinstance(b, dict) and b.get("type") == "text").strip()[:512]

    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        raw_c = m.get("content")
        c_str = raw_c if isinstance(raw_c, str) else json.dumps(raw_c, sort_keys=True, separators=(",", ":")) if raw_c else ""
        if role == "system" and not sys_text:
            sys_text = c_str.strip()[:512]
        elif role == "user" and not first_user and c_str.strip():
            first_user = c_str.strip()

    for hdr in _SESSION_HEADERS:
        val = (request.headers.get(hdr) or "").strip()
        if val:
            safe_id = re.sub(r"[^A-Za-z0-9._:-]+", "_", val)[:64]
            if safe_id:
                return safe_id, first_user[:180]

    seed = f"{sys_text}\n---\n{first_user[:512]}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
    return f"sess_{digest}", first_user[:180]


def _session_in_canary_bucket(session_id: str, canary_weight: float) -> bool:
    """Deterministically map a session ID into [0, 1) so an entire session sticks to one model."""
    if canary_weight <= 0.0:
        return False
    if canary_weight >= 1.0:
        return True
    digest = hashlib.sha256(f"canary:{session_id}".encode("utf-8")).hexdigest()[:8]
    return (int(digest, 16) / float(0xFFFFFFFF)) < canary_weight


def _is_loopback_host(host: str) -> bool:
    raw = (host or "").strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        hostname = raw[1:end] if end != -1 else raw
    else:
        hostname = raw.split(":", 1)[0]
    return hostname in _LOOPBACK_HOSTS


def _extract_host_and_port(netloc: str) -> Tuple[str, Optional[int]]:
    parsed = urlparse(f"http://{netloc}")
    return (parsed.hostname or "").lower(), parsed.port


def _is_same_origin(origin: str, request: web.Request) -> bool:
    try:
        o = urlparse(origin.strip())
    except ValueError:
        return False
    if o.scheme not in {"http", "https"} or not o.netloc:
        return False
    req_host, req_port = _extract_host_and_port(request.host)
    orig_host = (o.hostname or "").lower()
    orig_port = o.port
    if orig_host == req_host and orig_port == req_port:
        return True
    # Allow localhost <-> 127.0.0.1 on identical port during local Studio sessions
    if orig_host in _LOOPBACK_HOSTS and req_host in _LOOPBACK_HOSTS and orig_port == req_port:
        return True
    return False


def _validate_api_key_env_name(name: str) -> Optional[str]:
    cleaned = (name or "").strip()
    if not cleaned:
        return None
    if not _SAFE_API_KEY_ENV_RE.match(cleaned):
        return (
            f"Invalid api_key_env '{cleaned}'. For security, environment variable names set via /api/config "
            "must match *_API_KEY (e.g. OPENAI_API_KEY, OPENROUTER_API_KEY)."
        )
    return None


def _hosts_match(url_a: str, url_b: str) -> bool:
    try:
        ha = (urlparse(url_a).hostname or "").lower()
        hb = (urlparse(url_b).hostname or "").lower()
        return bool(ha and hb and ha == hb)
    except ValueError:
        return False


def _accumulate_stream_tool_calls(acc: Dict[int, Dict[str, Any]], deltas: List[Dict[str, Any]]) -> None:
    """Reassemble OpenAI streaming tool_calls chunks by index."""
    for d in deltas:
        idx = int(d.get("index", 0))
        entry = acc.setdefault(
            idx,
            {"id": d.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}},
        )
        if d.get("id"):
            entry["id"] = d["id"]
        fn = d.get("function") or {}
        if fn.get("name"):
            entry["function"]["name"] += str(fn["name"])
        if fn.get("arguments"):
            entry["function"]["arguments"] += str(fn["arguments"])


def _render_shadow_markdown(summary: Dict[str, Any], primary_label: str) -> str:
    lines = [
        "### QuantServe Shadow Migration Report",
        "",
        f"- **Primary:** `{primary_label}`",
        f"- **Candidate:** `{summary.get('active_candidate') or '—'}`",
        f"- **Verdict:** `{summary['verdict']}` (**{summary['parity_pct']}%** parity across {summary['compared']} real requests"
        + (f"; **{summary['queued_count']} queued**" if summary.get("queued_count") else "")
        + (f"; **{summary['incompatible']} incompatible**" if summary.get("incompatible") else "")
        + ")",
        f"- **Projected Monthly Savings ({summary['monthly_request_volume']:,} req/mo):** "
        f"**${summary['est_monthly_savings_usd']:,.2f}/mo** ({summary['savings_pct']}% reduction: "
        f"${summary['est_primary_monthly_usd']:,.2f} → ${summary['est_candidate_monthly_usd']:,.2f})",
    ]
    if summary.get("latency_summary"):
        lines.append(
            f"- **P95 Latency:** {summary['primary_p95_ms']} ms → {summary['candidate_p95_ms']} ms (**{summary['latency_summary']}**)"
        )
    elif summary.get("speedup_x"):
        lines.append(
            f"- **P95 Latency:** {summary['primary_p95_ms']} ms → {summary['candidate_p95_ms']} ms (**{summary['speedup_x']}x**)"
        )
    clusters = summary.get("failure_clusters") or []
    if clusters:
        lines.extend(["", "| Failure Cluster | Count | Sample Capture IDs |", "| --- | ---: | --- |"])
        for c in clusters:
            lines.append(f"| `{c['type']}` | {c['count']} | {', '.join(f'`{i}`' for i in c['sample_ids'])} |")
    lines.append("")
    return "\n".join(lines)


class ShadowServerState:
    """Mutable runtime state held by the unified aiohttp app."""

    def __init__(self, config: ShadowConfig, store: CaptureStore, config_path: Optional[Path] = None):
        self.config = config
        self.store = store
        self.config_path = config_path
        self.bg_tasks: Set[asyncio.Task[Any]] = set()
        self.loop_guard = LoopGuard(window_s=120.0)
        self.prefix_tracker = PrefixStabilityTracker()
        self.candidate_limiter = CandidateConcurrencyLimiter()
        self.circuit_breaker = CandidateCircuitBreaker()
        self._shadow_turn_counter = 0
        self.sse_clients: Set[asyncio.Queue[Optional[str]]] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._queued_captures: List[str] = []
        self._scan_cache: Dict[str, Dict[str, Any]] = {}
        self._recent_sessions_cache: Dict[str, Dict[str, Any]] = {}
        self.store.clear_stale_shadow_queue()

    def spawn_shadow(self, capture_id: str, coro: Any) -> asyncio.Task[Any]:
        """Track a queued/in-flight background shadow task so Studio, CLI, and MCP share live queue state."""
        if capture_id not in self._queued_captures:
            self._queued_captures.append(capture_id)
        self.store.enqueue_shadow(capture_id)
        self.notify_ui("queue")

        async def _wrapped() -> Any:
            try:
                return await coro
            finally:
                try:
                    self._queued_captures.remove(capture_id)
                except ValueError:
                    pass
                self.store.dequeue_shadow(capture_id)
                self.notify_ui("queue")

        return self.spawn_background(_wrapped())

    def queue_position(self, capture_id: str) -> Optional[int]:
        try:
            return self._queued_captures.index(capture_id)
        except ValueError:
            return None

    def notify_ui(self, event_type: str = "update") -> None:
        """Push a lightweight live-refresh signal to all open Studio SSE clients."""
        if not self.sse_clients:
            return

        def _dispatch() -> None:
            for q in list(self.sse_clients):
                try:
                    q.put_nowait(event_type)
                except asyncio.QueueFull:
                    pass

        loop = self._loop
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
                self._loop = loop
            except RuntimeError:
                return
        if loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            _dispatch()
        else:
            try:
                loop.call_soon_threadsafe(_dispatch)
            except RuntimeError:
                pass

    def close_sse_clients(self) -> None:
        for q in list(self.sse_clients):
            try:
                while not q.empty():
                    q.get_nowait()
            except asyncio.QueueEmpty:
                pass
            try:
                q.put_nowait(None)
            except asyncio.QueueFull:
                pass

    def should_mirror_turn(self) -> bool:
        cfg = self.config
        if not cfg.candidates or cfg.sample_rate <= 0.0:
            return False
        self._shadow_turn_counter += 1
        every_n = max(1, int(cfg.shadow_every_n))
        if every_n > 1 and ((self._shadow_turn_counter - 1) % every_n != 0):
            return False
        return random.random() <= cfg.sample_rate

    def spawn_background(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self.bg_tasks.add(task)
        task.add_done_callback(self.bg_tasks.discard)
        return task


STATE_KEY: web.AppKey[ShadowServerState] = web.AppKey("state", ShadowServerState)


def create_shadow_app(
    config: ShadowConfig,
    store: CaptureStore,
    config_path: Optional[Path] = None,
) -> web.Application:
    """Build the unified aiohttp app serving Shadow Proxy (/v1/*), REST API (/api/*), and Web UI (/)."""
    state = ShadowServerState(config=config, store=store, config_path=config_path)

    @web.middleware
    async def security_and_cors_middleware(request: web.Request, handler: Any) -> web.StreamResponse:
        path = request.path

        # 1. Drop-in OpenAI/Anthropic proxy (/v1/*): allow browser CORS preflight
        if path.startswith("/v1/"):
            if request.method == "OPTIONS":
                return web.Response(
                    status=204,
                    headers={
                        "Access-Control-Allow-Origin": "*",
                        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                        "Access-Control-Allow-Headers": _V1_CORS_ALLOW_HEADERS,
                        "Access-Control-Max-Age": "600",
                    },
                )
            return await handler(request)

        # 2. Local admin/UI REST API (/api/*): strict same-origin, anti-CSRF, anti-DNS-rebinding & optional token
        if path.startswith("/api/"):
            if request.method == "OPTIONS":
                return web.json_response({"error": "CORS preflight not permitted on /api/*"}, status=403)

            # Anti-DNS-rebinding when bound to loopback
            if _is_loopback_host(state.config.host) and request.host and not _is_loopback_host(request.host):
                return web.json_response({"error": "Invalid Host header for loopback admin API"}, status=403)

            # Anti-CSRF: reject cross-site Fetch metadata or cross-origin Origin headers
            sec_fetch_site = (request.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_fetch_site == "cross-site":
                return web.json_response({"error": "Cross-site request to /api/* blocked"}, status=403)

            origin = request.headers.get("Origin")
            if origin and not _is_same_origin(origin, request):
                return web.json_response({"error": "Cross-origin request to /api/* blocked"}, status=403)

            # Enforce strict JSON Content-Type on mutating requests with a body (blocks text/plain no-cors CSRF)
            if request.method in {"POST", "PUT", "PATCH", "DELETE"} and request.can_read_body:
                ctype = (request.content_type or "").lower()
                if ctype != "application/json":
                    return web.json_response(
                        {"error": "Content-Type must be application/json for /api/* mutations"},
                        status=415,
                    )

            # Optional bearer token protection (recommended whenever binding beyond localhost / Docker)
            admin_token = os.environ.get("QUANTSERVE_ADMIN_TOKEN", "").strip()
            if admin_token and path != "/api/health":
                auth_hdr = request.headers.get("Authorization", "")
                supplied = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else request.headers.get("X-QuantServe-Token", "").strip()
                if not supplied or not hmac.compare_digest(supplied, admin_token):
                    return web.json_response({"error": "Unauthorized: valid QUANTSERVE_ADMIN_TOKEN required"}, status=401)

        return await handler(request)

    app = web.Application(client_max_size=16 * 1024 * 1024, middlewares=[security_and_cors_middleware])
    app[STATE_KEY] = state

    async def _attach_response_headers(request: web.Request, response: web.StreamResponse) -> None:
        if request.path.startswith("/v1/"):
            response.headers.setdefault("Access-Control-Allow-Origin", "*")
            response.headers.setdefault(
                "Access-Control-Expose-Headers",
                "X-QuantServe-Capture-Id, X-QuantServe-Route, X-QuantServe-Session, X-QuantServe-Bridge, X-QuantServe-Workflow",
            )
        elif request.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store, no-cache, must-revalidate")
            response.headers.setdefault("Pragma", "no-cache")

    app.on_response_prepare.append(_attach_response_headers)

    def _on_store_change(kind: str) -> None:
        state.notify_ui(kind)

    state.store.add_change_listener(_on_store_change)

    async def on_startup(_app: web.Application) -> None:
        state._loop = asyncio.get_running_loop()

    async def on_shutdown(_app: web.Application) -> None:
        state.close_sse_clients()

    async def on_cleanup(_app: web.Application) -> None:
        state.store.remove_change_listener(_on_store_change)
        state.close_sse_clients()
        if state.bg_tasks:
            await asyncio.gather(*list(state.bg_tasks), return_exceptions=True)

    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    app.on_cleanup.append(on_cleanup)

    # =========================================================================
    # 1. Drop-In OpenAI-Compatible Shadow Proxy (/v1/*)
    # =========================================================================
    async def handle_v1_models(request: web.Request) -> web.Response:
        primary = state.config.primary
        v1_url = normalize_v1_url(primary.base_url)
        headers: Dict[str, str] = openrouter_extra_headers(v1_url)
        api_key = primary.resolved_api_key(fallback_header=request.headers.get("Authorization"))
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(f"{v1_url}/models", headers=headers)
            if resp.status_code == 200:
                return web.Response(status=200, body=resp.content, content_type="application/json")
        except Exception:
            pass
        seen: Set[str] = set()
        models_out: List[Dict[str, str]] = []
        for mid in [primary.model, "quantserve", *(c.model for c in state.config.candidates)]:
            if mid and mid not in seen:
                seen.add(mid)
                models_out.append({"id": mid, "object": "model", "owned_by": "quantserve-proxy"})
        return web.json_response({"object": "list", "data": models_out})

    async def _send_sse_chunks(
        request: web.Request,
        chunks: List[bytes],
        route_header: str,
        session_id: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> web.StreamResponse:
        sse_headers = {
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "X-QuantServe-Route": route_header,
        }
        if session_id:
            sse_headers["X-QuantServe-Session"] = session_id
        if extra_headers:
            sse_headers.update(extra_headers)
        stream_out = web.StreamResponse(status=200, headers=sse_headers)
        await stream_out.prepare(request)
        connected = True
        for chunk in chunks:
            if connected:
                connected = await _safe_write_chunk(stream_out, chunk, label="synthetic-sse")
        if connected:
            await _safe_write_eof(stream_out, label="synthetic-sse")
        return stream_out

    async def _serve_via_candidate(
        request: web.Request,
        protocol: str,
        route_header: str,
        event_type: Optional[str],
        req_model: str,
        primary_url: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        temperature: Optional[float],
        max_tokens: Optional[int],
        is_stream: bool,
        system: Any = None,
        detail: str = "",
        extra_params: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
        cache_bypass: bool = False,
        first_user_prompt: str = "",
        record_canary_session: bool = False,
        target_candidate: Optional[EndpointTarget] = None,
        extra_response_headers: Optional[Dict[str, str]] = None,
        on_served: Optional[Any] = None,
    ) -> Tuple[Optional[web.StreamResponse], str]:
        """Serve a turn via a candidate for workflow split, auxiliary offload, 429/529 failover, or Anthropic canary.

        Returns `(response_or_none, status_tag)` where `status_tag` is `"ok"`, `"circuit_open"`, or `"failed"`.
        """
        cfg = state.config
        if target_candidate is None and not cfg.candidates:
            return None, "failed"
        cand = target_candidate or cfg.candidates[0]
        cb_key = _candidate_circuit_key(cand)
        cb_allowed, _cb_state = state.circuit_breaker.try_acquire(
            cb_key,
            failure_threshold=cfg.circuit_breaker_failures,
            cooldown_s=cfg.circuit_breaker_cooldown_s,
        )
        if not cb_allowed:
            return None, "circuit_open"

        live_use_cache = (
            not cache_bypass
            and cfg.primary_cache_ttl_s > 0
            and not cfg.redact_pii
            and (temperature is None or float(temperature) <= 0.2)
        )
        res = await call_candidate_once(
            target=cand,
            messages=messages,
            store=state.store,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            use_cache=live_use_cache,
            cache_ttl_s=cfg.primary_cache_ttl_s if live_use_cache else None,
            max_daily_spend_usd=cfg.max_daily_spend_usd,
            timeout_s=cand.resolved_timeout_s(cfg.candidate_timeout_s),
            redact_pii=cfg.redact_pii,
            extra_params=extra_params,
            max_retries_429=0,
        )
        if not res.get("ok"):
            http_status = res.get("status")
            if is_outage_status(http_status if isinstance(http_status, int) else None):
                state.circuit_breaker.record_failure(
                    cb_key,
                    failure_threshold=cfg.circuit_breaker_failures,
                    cooldown_s=cfg.circuit_breaker_cooldown_s,
                    reason=str(res.get("error") or f"HTTP {http_status}"),
                )
            else:
                state.circuit_breaker.release_probe(cb_key)
            if record_canary_session and session_id:
                state.store.record_session_turn(
                    session_id=session_id,
                    route="canary",
                    model=cand.model,
                    label=cand.label,
                    first_prompt=first_user_prompt,
                    is_error=True,
                    e2e_ms=float(res.get("e2e_ms") or 0.0),
                )
            return None, "failed"

        state.circuit_breaker.record_success(cb_key)
        p_tok = int(res.get("prompt_tokens") or estimate_prompt_tokens(messages, tools, system=system))
        c_tok = int(res.get("completion_tokens") or 0)
        if event_type:
            est_primary_cost = estimate_cost_usd(
                req_model,
                primary_url,
                p_tok,
                c_tok,
                cfg.primary.input_price_per_1m,
                cfg.primary.output_price_per_1m,
            )
            saved_cost = max(0.0, est_primary_cost - float(res.get("cost_usd") or 0.0))
            state.store.record_savings_event(
                event_type=event_type,
                tokens_saved=p_tok + c_tok,
                cost_saved_usd=saved_cost,
                model=req_model,
                detail=detail or f"Served via {cand.model}",
            )
        content = str(res.get("content") or "")
        tcalls = res.get("tool_calls") or []
        if record_canary_session and session_id:
            state.store.record_session_turn(
                session_id=session_id,
                route="canary",
                model=cand.model,
                label=cand.label,
                first_prompt=first_user_prompt,
                tool_calls=len(tcalls) if isinstance(tcalls, list) else 0,
                e2e_ms=float(res.get("e2e_ms") or 0.0),
            )
        if callable(on_served):
            try:
                on_served(res)
            except Exception:
                pass
        resp_headers = {"X-QuantServe-Route": route_header}
        if session_id:
            resp_headers["X-QuantServe-Session"] = session_id
        if cand.bridge and cand.bridge.is_active():
            resp_headers["X-QuantServe-Bridge"] = "active"
        if extra_response_headers:
            resp_headers.update(extra_response_headers)
        stream_extra_hdrs: Dict[str, str] = {}
        if cand.bridge and cand.bridge.is_active():
            stream_extra_hdrs["X-QuantServe-Bridge"] = "active"
        if extra_response_headers:
            stream_extra_hdrs.update(extra_response_headers)
        if protocol == "anthropic":
            if is_stream:
                chunks = build_anthropic_sse_chunks(cand.model, content, tcalls, input_tokens=p_tok, output_tokens=c_tok)
                resp = await _send_sse_chunks(
                    request, chunks, route_header, session_id=session_id, extra_headers=stream_extra_hdrs or None
                )
                return resp, "ok"
            return (
                web.json_response(
                    build_anthropic_message_response(cand.model, content, tcalls, input_tokens=p_tok, output_tokens=c_tok),
                    headers=resp_headers,
                ),
                "ok",
            )
        if is_stream:
            chunks = build_openai_sse_chunks(cand.model, content, tcalls)
            resp = await _send_sse_chunks(
                request, chunks, route_header, session_id=session_id, extra_headers=stream_extra_hdrs or None
            )
            return resp, "ok"
        return (
            web.json_response(
                build_openai_chat_response(cand.model, content, tcalls, prompt_tokens=p_tok, completion_tokens=c_tok),
                headers=resp_headers,
            ),
            "ok",
        )

    def _spawn_workflow_verify(
        *,
        wf_rule: WorkflowSplitRule,
        wf_cand: EndpointTarget,
        primary_target: EndpointTarget,
        primary_url: str,
        req_model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        temperature: Optional[float],
        extra_params: Optional[Dict[str, Any]],
        session_id: Optional[str],
        is_stream: bool,
        fallback_api_key: Optional[str],
        cand_res: Dict[str, Any],
    ) -> None:
        """Background shadow verification (default 5%) with self-protecting auto-revert on regression."""
        cfg = state.config
        ws_cfg = cfg.workflow_split
        if ws_cfg.shadow_sample_rate <= 0.0 or random.random() >= ws_cfg.shadow_sample_rate:
            return

        async def _verify() -> None:
            p_res = await call_candidate_once(
                target=primary_target,
                messages=messages,
                store=state.store,
                tools=tools,
                temperature=temperature,
                use_cache=False,
                max_daily_spend_usd=1e9,
                fallback_api_key=fallback_api_key,
                redact_pii=cfg.redact_pii,
                extra_params=extra_params,
            )
            if not p_res.get("ok"):
                return
            from datetime import datetime, timezone
            from quantserve.shadow.diff_engine import compare_outputs

            cid_ver = state.store.insert_capture(
                session_tag="workflow-verify",
                session_id=session_id,
                route="workflow-split",
                primary_label=primary_target.label,
                primary_url=primary_url,
                primary_model=req_model,
                messages=redact_payload(messages) if cfg.redact_pii else messages,
                tools=tools,
                temperature=temperature,
                primary_content=redact_payload(p_res["content"]) if cfg.redact_pii else p_res["content"],
                primary_tool_calls=redact_payload(p_res["tool_calls"]) if cfg.redact_pii else p_res["tool_calls"],
                primary_ttft_ms=p_res["ttft_ms"],
                primary_e2e_ms=p_res["e2e_ms"],
                primary_prompt_tokens=int(p_res.get("prompt_tokens") or 0),
                primary_completion_tokens=int(p_res.get("completion_tokens") or 0),
                primary_cost_usd=float(p_res.get("cost_usd") or 0.0),
                streamed=is_stream,
                extra_params=extra_params,
            )
            c_content = str(cand_res.get("content") or "")
            c_tools = cand_res.get("tool_calls") or []
            diff = compare_outputs(
                primary_content=p_res["content"],
                candidate_content=c_content,
                primary_tool_calls=p_res["tool_calls"],
                candidate_tool_calls=c_tools,
                primary_e2e_ms=p_res["e2e_ms"],
                candidate_e2e_ms=cand_res.get("e2e_ms"),
                tools_requested=bool(tools),
                tools_schema=tools,
                response_format=(extra_params or {}).get("response_format") if isinstance(extra_params, dict) else None,
                latency_ratio_warn=cfg.latency_ratio_warn,
                latency_slo_ms=cfg.latency_slo_ms,
                fail_on_latency=cfg.fail_on_latency,
                strict_json_values=cfg.strict_json_values,
            )
            state.store.upsert_shadow_result(
                capture_id=cid_ver,
                candidate_label=wf_cand.label,
                candidate_url=wf_cand.base_url,
                candidate_model=wf_cand.model,
                content=redact_payload(c_content) if cfg.redact_pii else c_content,
                tool_calls=redact_payload(c_tools) if cfg.redact_pii else c_tools,
                ttft_ms=cand_res.get("ttft_ms"),
                e2e_ms=cand_res.get("e2e_ms"),
                prompt_tokens=int(cand_res.get("prompt_tokens") or 0),
                completion_tokens=int(cand_res.get("completion_tokens") or 0),
                cost_usd=float(cand_res.get("cost_usd") or 0.0),
                diff_status=diff.status,
                failure_type=diff.failure_type,
                similarity_score=diff.similarity_score,
                diff_details=diff.to_dict(),
            )
            if not ws_cfg.auto_revert or not wf_rule.enabled:
                return
            stats = state.store.get_workflow_live_verify_stats(
                wf_rule.workflow_id,
                wf_cand.label,
                since_iso=wf_rule.enabled_at,
            )
            immediate_danger = diff.failure_type == "tool_side_effect_mismatch"
            below_threshold = (
                stats["compared"] >= ws_cfg.auto_revert_min_samples
                and stats["parity_pct"] < ws_cfg.auto_revert_min_parity_pct
            )
            if immediate_danger or below_threshold:
                now_iso = datetime.now(timezone.utc).isoformat()
                wf_rule.enabled = False
                wf_rule.auto_reverted_at = now_iso
                wf_rule.auto_revert_reason = (
                    f"Auto-reverted to Primary: live shadow verification dropped to "
                    f"{stats['parity_pct']}% ({stats['matched']}/{stats['compared']}, {diff.failure_type})"
                )
                if state.config_path:
                    try:
                        save_shadow_config(state.config, state.config_path)
                    except Exception:
                        pass
                state.store.record_savings_event(
                    event_type="workflow_auto_reverted",
                    tokens_saved=0,
                    cost_saved_usd=0.0,
                    model=wf_cand.model,
                    detail=f"{wf_rule.workflow_id}: {wf_rule.auto_revert_reason}",
                )
                state.notify_ui("summary")

        state.spawn_background(_verify())

    async def handle_v1_chat_completions(request: web.Request) -> web.StreamResponse:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": {"message": "Invalid JSON body"}}, status=400)

        cfg = state.config
        primary = cfg.primary
        v1_url = normalize_v1_url(primary.base_url)
        req_model = str(body.get("model") or primary.model)
        # If client sends generic/proxy alias or omitted model, forward configured primary.model if set
        upstream_body = dict(body)
        if primary.model and req_model in {"quantserve", "default", "auto"}:
            upstream_body["model"] = primary.model
            req_model = primary.model

        messages = upstream_body.get("messages") or []
        tools = upstream_body.get("tools")
        temperature = upstream_body.get("temperature")
        max_tokens = upstream_body.get("max_tokens")
        extra_params = extract_forwarded_request_params(upstream_body)
        is_stream = bool(upstream_body.get("stream", False))
        session_id, first_user_prompt = _derive_session_id(request, messages)
        controls = _parse_request_controls(request)
        capture_tag = controls["tag"] or "live"

        # 0. Prefix stability / dynamic timestamp cache-bust check
        busted, bust_detail = state.prefix_tracker.observe(req_model, messages)
        if busted and bust_detail:
            state.store.record_savings_event("prefix_bust_warning", model=req_model, detail=bust_detail)

        # 1. Runaway Loop Guard (halts 3+ identical consecutive multi-turn/tool loops at 0 upstream tokens)
        # Check-only here; we record ONLY after upstream returns HTTP 200 so HTTP 4xx/5xx retries
        # never falsely trigger loop blocking.
        if cfg.loop_guard_max_identical > 0:
            blocked, streak = state.loop_guard.check_only(
                req_model,
                messages,
                max_identical=cfg.loop_guard_max_identical,
                tools=tools,
                session_id=session_id,
            )
            if blocked:
                est_tok = estimate_prompt_tokens(messages, tools)
                est_cost = estimate_cost_usd(
                    req_model, v1_url, est_tok, 0, primary.input_price_per_1m, primary.output_price_per_1m
                )
                state.store.record_savings_event(
                    "loop_blocked",
                    tokens_saved=est_tok,
                    cost_saved_usd=est_cost,
                    model=req_model,
                    detail=f"Blocked identical turn #{streak} within 120s",
                )
                state.store.record_session_turn(
                    session_id=session_id,
                    route="primary",
                    model=req_model,
                    label=primary.label,
                    first_prompt=first_user_prompt,
                    is_loop_hit=True,
                )
                halt_msg = (
                    f"[QuantServe Loop Guard] Blocked {streak} identical consecutive turns to protect your "
                    f"'{req_model}' token quota. Change approach, inspect the last tool error, or ask the user."
                )
                return web.json_response(
                    {
                        "error": {
                            "message": halt_msg,
                            "type": "loop_guard_blocked",
                            "code": "loop_guard",
                            "param": None,
                        }
                    },
                    status=429,
                    headers={
                        "X-QuantServe-Route": "loop-guard-blocked",
                        "X-QuantServe-Loop-Guard": "blocked",
                        "X-QuantServe-Session": session_id,
                    },
                )

        # 2. Opt-in Primary Exact-Match TTL Cache (0 upstream tokens on deterministic retries)
        # Skip persisting raw primary cache entries when redact_pii=True so unredacted PII never hits SQLite.
        primary_cache_key: Optional[str] = None
        if cfg.primary_cache_ttl_s > 0 and not cfg.redact_pii and (temperature is None or float(temperature) <= 0.2):
            primary_cache_key = make_cache_key(
                f"primary:openai:{v1_url}",
                req_model,
                messages,
                tools,
                temperature,
                extra_params=extra_params,
            )
            cached_primary = (
                None
                if controls["cache_bypass"]
                else state.store.get_cached_response(primary_cache_key, max_age_s=cfg.primary_cache_ttl_s)
            )
            if cached_primary is not None:
                c_ptok = int(cached_primary.get("prompt_tokens") or estimate_prompt_tokens(messages, tools))
                c_ctok = int(cached_primary.get("completion_tokens") or 0)
                c_cost = estimate_cost_usd(
                    req_model, v1_url, c_ptok, c_ctok, primary.input_price_per_1m, primary.output_price_per_1m
                )
                state.store.record_savings_event(
                    "primary_cache_hit",
                    tokens_saved=c_ptok + c_ctok,
                    cost_saved_usd=c_cost,
                    model=req_model,
                )
                c_content = str(cached_primary.get("content") or "")
                c_tools = cached_primary.get("tool_calls") or []
                if is_stream:
                    return await _send_sse_chunks(
                        request,
                        build_openai_sse_chunks(req_model, c_content, c_tools),
                        "primary-cache-hit",
                        session_id=session_id,
                    )
                return web.json_response(
                    build_openai_chat_response(req_model, c_content, c_tools, prompt_tokens=c_ptok, completion_tokens=c_ctok),
                    headers={"X-QuantServe-Route": "primary-cache-hit", "X-QuantServe-Session": session_id},
                )

        # 3. Opt-in Auxiliary Utility Offload (zero-tool title/summary calls -> cheap/local candidate)
        if cfg.offload_auxiliary and cfg.candidates and controls["route_override"] != "primary":
            is_aux, aux_reason = is_auxiliary_utility_turn(messages, tools=tools, max_tokens=max_tokens)
            if is_aux:
                aux_resp, _aux_st = await _serve_via_candidate(
                    request=request,
                    protocol="openai",
                    route_header="auxiliary-offload",
                    event_type="auxiliary_offload",
                    req_model=req_model,
                    primary_url=v1_url,
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    is_stream=is_stream,
                    detail=aux_reason,
                    session_id=session_id,
                    cache_bypass=controls["cache_bypass"],
                )
                if aux_resp is not None:
                    return aux_resp

        # 4. Auto Prompt-Cache Breakpoints (for OpenRouter anthropic/* and google/* models)
        openai_bp_injected = 0
        if cfg.auto_prompt_cache:
            upstream_body, openai_bp_injected = inject_prompt_cache_breakpoints(upstream_body, "openai", v1_url, req_model)
            if openai_bp_injected > 0:
                state.store.record_savings_event(
                    "prompt_cache_injected", tokens_saved=0, model=req_model, detail=f"{openai_bp_injected} OpenRouter breakpoints"
                )

        # Verified Workflow Split (Feature 2): route ONLY 100%-proven workflows to their verified candidate
        if cfg.workflow_split.enabled and cfg.candidates and controls["route_override"] not in {"primary", "canary"}:
            wf_fp = fingerprint_workflow(messages, tools=tools, extra_params=extra_params)
            wf_rule = cfg.workflow_split.active_rule_for(wf_fp.workflow_id)
            if wf_rule is not None:
                wf_cand = next((c for c in cfg.candidates if c.label == wf_rule.candidate_label), None)
                if wf_cand is not None:
                    wf_resp, _wf_st = await _serve_via_candidate(
                        request=request,
                        protocol="openai",
                        route_header="workflow-split",
                        event_type="workflow_split_offload",
                        req_model=req_model,
                        primary_url=v1_url,
                        messages=messages,
                        tools=tools,
                        temperature=temperature,
                        max_tokens=body.get("max_tokens"),
                        is_stream=is_stream,
                        detail=f"{wf_fp.workflow_id}: {wf_fp.name}",
                        extra_params=extra_params,
                        session_id=session_id,
                        cache_bypass=controls["cache_bypass"],
                        first_user_prompt=first_user_prompt,
                        target_candidate=wf_cand,
                        extra_response_headers={"X-QuantServe-Workflow": wf_fp.workflow_id},
                        on_served=lambda cand_res: _spawn_workflow_verify(
                            wf_rule=wf_rule,
                            wf_cand=wf_cand,
                            primary_target=primary,
                            primary_url=v1_url,
                            req_model=req_model,
                            messages=messages,
                            tools=tools,
                            temperature=temperature,
                            extra_params=extra_params,
                            session_id=session_id,
                            is_stream=is_stream,
                            fallback_api_key=request.headers.get("Authorization"),
                            cand_res=cand_res,
                        ),
                    )
                    if wf_resp is not None:
                        if cfg.loop_guard_max_identical > 0:
                            state.loop_guard.record(req_model, messages, tools=tools, session_id=session_id)
                        return wf_resp

        # Gradual Canary Traffic Split (session-sticky by default; supports per-request override & circuit breaker)
        if controls["route_override"] == "primary":
            use_canary = False
        elif controls["route_override"] == "canary" and bool(cfg.candidates):
            use_canary = True
        elif bool(cfg.candidates) and cfg.canary_weight > 0.0:
            use_canary = (
                _session_in_canary_bucket(session_id, cfg.canary_weight)
                if cfg.canary_sticky_sessions
                else (random.random() < cfg.canary_weight)
            )
        else:
            use_canary = False
        route_header = "primary"

        if use_canary:
            canary = cfg.candidates[0]
            cb_key = _candidate_circuit_key(canary)
            cb_allowed, _cb_state = state.circuit_breaker.try_acquire(
                cb_key,
                failure_threshold=cfg.circuit_breaker_failures,
                cooldown_s=cfg.circuit_breaker_cooldown_s,
            )
            if not cb_allowed:
                if not cfg.canary_fallback_to_primary:
                    return web.json_response(
                        {"error": {"message": f"Canary candidate '{canary.label}' circuit breaker open"}},
                        status=503,
                        headers={"X-QuantServe-Route": "canary-circuit-open", "X-QuantServe-Session": session_id},
                    )
                route_header = "canary-circuit-open"
                use_canary = False

        if use_canary:
            canary = cfg.candidates[0]
            cb_key = _candidate_circuit_key(canary)
            canary_v1 = normalize_v1_url(canary.base_url)
            canary_headers: Dict[str, str] = {"Content-Type": "application/json", **openrouter_extra_headers(canary_v1)}
            # Never forward Primary's Authorization token to a different third-party/local host!
            same_host_fallback = request.headers.get("Authorization") if _hosts_match(canary_v1, v1_url) else None
            c_key = canary.resolved_api_key(fallback_header=same_host_fallback)
            if c_key:
                canary_headers["Authorization"] = f"Bearer {c_key}"
            canary_body = {**upstream_body, "model": canary.model}
            canary_bridge_active = bool(canary.bridge and canary.bridge.is_active())
            if canary_bridge_active and canary.bridge is not None:
                b_msgs, b_extra, b_mt, b_rf, _b_steps = apply_bridge_to_request(
                    canary.bridge,
                    messages,
                    extract_forwarded_request_params(canary_body),
                    tools=tools,
                    max_tokens=canary_body.get("max_tokens"),
                    response_format=canary_body.get("response_format"),
                )
                for dp in canary.bridge.drop_params:
                    canary_body.pop(dp, None)
                canary_body["messages"] = b_msgs
                canary_body.update(b_extra)
                if b_mt is not None:
                    canary_body["max_tokens"] = b_mt
                if b_rf is not None:
                    canary_body["response_format"] = b_rf
                elif "response_format" in canary.bridge.drop_params:
                    canary_body.pop("response_format", None)
            t_canary_start = time.perf_counter()

            async def _maybe_sample_primary_comparison(c_content: str, c_tools: List[Dict[str, Any]], c_e2e_ms: float) -> None:
                if cfg.canary_comparison_sample_rate <= 0.0 or random.random() >= cfg.canary_comparison_sample_rate:
                    return
                p_res = await call_candidate_once(
                    target=primary,
                    messages=messages,
                    store=state.store,
                    tools=tools,
                    temperature=temperature,
                    use_cache=False,
                    max_daily_spend_usd=1e9,
                    fallback_api_key=request.headers.get("Authorization"),
                    redact_pii=cfg.redact_pii,
                    extra_params=extra_params,
                )
                if not p_res.get("ok"):
                    return
                from quantserve.shadow.diff_engine import compare_outputs

                cid_cmp = state.store.insert_capture(
                    session_tag="canary-compare",
                    session_id=session_id,
                    route="canary",
                    primary_label=primary.label,
                    primary_url=v1_url,
                    primary_model=req_model,
                    messages=redact_payload(messages) if cfg.redact_pii else messages,
                    tools=tools,
                    temperature=temperature,
                    primary_content=redact_payload(p_res["content"]) if cfg.redact_pii else p_res["content"],
                    primary_tool_calls=redact_payload(p_res["tool_calls"]) if cfg.redact_pii else p_res["tool_calls"],
                    primary_ttft_ms=p_res["ttft_ms"],
                    primary_e2e_ms=p_res["e2e_ms"],
                    primary_prompt_tokens=p_res["prompt_tokens"],
                    primary_completion_tokens=p_res["completion_tokens"],
                    primary_cost_usd=p_res["cost_usd"],
                    streamed=is_stream,
                    extra_params=extra_params,
                )
                diff = compare_outputs(
                    primary_content=p_res["content"],
                    candidate_content=c_content,
                    primary_tool_calls=p_res["tool_calls"],
                    candidate_tool_calls=c_tools,
                    primary_e2e_ms=p_res["e2e_ms"],
                    candidate_e2e_ms=c_e2e_ms,
                    tools_requested=bool(tools),
                    latency_ratio_warn=cfg.latency_ratio_warn,
                    latency_slo_ms=cfg.latency_slo_ms,
                    fail_on_latency=cfg.fail_on_latency,
                    strict_json_values=cfg.strict_json_values,
                    tools_schema=tools,
                    response_format=(extra_params or {}).get("response_format"),
                )
                state.store.upsert_shadow_result(
                    capture_id=cid_cmp,
                    candidate_label=canary.label,
                    candidate_url=canary_v1,
                    candidate_model=canary.model,
                    content=redact_payload(c_content) if cfg.redact_pii else c_content,
                    tool_calls=redact_payload(c_tools) if cfg.redact_pii else c_tools,
                    e2e_ms=c_e2e_ms,
                    cost_usd=estimate_cost_usd(canary.model, canary_v1, 0, 0, canary.input_price_per_1m, canary.output_price_per_1m),
                    status=200,
                    diff_status=diff.status,
                    failure_type=diff.failure_type,
                    similarity_score=diff.similarity_score,
                    diff_details=diff.to_dict(),
                )

            if is_stream:
                eff_timeout_s = canary.resolved_timeout_s(cfg.candidate_timeout_s)
                c_client = httpx.AsyncClient(
                    timeout=httpx.Timeout(eff_timeout_s, connect=min(10.0, eff_timeout_s))
                )
                try:
                    c_ctx = c_client.stream("POST", f"{canary_v1}/chat/completions", headers=canary_headers, json=canary_body)
                    c_resp = await c_ctx.__aenter__()
                    if c_resp.status_code == 200:
                        stream_headers = {
                            "Content-Type": "text/event-stream",
                            "Cache-Control": "no-cache",
                            "X-QuantServe-Route": "canary",
                            "X-QuantServe-Session": session_id,
                        }
                        if canary_bridge_active:
                            stream_headers["X-QuantServe-Bridge"] = "active"
                        stream_out = web.StreamResponse(status=200, headers=stream_headers)
                        stream_prepared = False
                        buffered_lines: List[bytes] = []
                        client_connected = True
                        c_parts: List[str] = []
                        c_tool_acc: Dict[int, Dict[str, Any]] = {}
                        saw_done = False
                        saw_finish_reason = False
                        stream_err: Optional[str] = None
                        try:
                            async for line in c_resp.aiter_lines():
                                stripped = line.strip()
                                has_usable_delta = False
                                if stripped.startswith("data:"):
                                    ds = stripped[5:].strip()
                                    if ds == "[DONE]":
                                        saw_done = True
                                        has_usable_delta = True
                                    elif ds:
                                        try:
                                            ev = json.loads(ds)
                                        except json.JSONDecodeError:
                                            ev = None
                                        if isinstance(ev, dict):
                                            chs = ev.get("choices") or []
                                            if chs and isinstance(chs[0], dict):
                                                if chs[0].get("finish_reason") is not None:
                                                    saw_finish_reason = True
                                                    has_usable_delta = True
                                                delta = chs[0].get("delta") or {}
                                                if delta.get("content"):
                                                    piece = str(delta["content"])
                                                    c_parts.append(piece)
                                                    if piece.strip():
                                                        has_usable_delta = True
                                                if delta.get("tool_calls"):
                                                    _accumulate_stream_tool_calls(c_tool_acc, delta["tool_calls"])
                                                    has_usable_delta = True
                                raw_line = (line + "\n").encode("utf-8")
                                if not stream_prepared:
                                    buffered_lines.append(raw_line)
                                    if has_usable_delta:
                                        await stream_out.prepare(request)
                                        stream_prepared = True
                                        for b_line in buffered_lines:
                                            if client_connected:
                                                client_connected = await _safe_write_chunk(
                                                    stream_out, b_line, label="canary-openai"
                                                )
                                        buffered_lines.clear()
                                elif client_connected:
                                    client_connected = await _safe_write_chunk(
                                        stream_out, raw_line, label="canary-openai"
                                    )
                                    if not client_connected and stripped and stripped != "data: [DONE]":
                                        break
                        except Exception as exc:
                            stream_err = f"{type(exc).__name__}: {exc}"
                        finally:
                            await asyncio.shield(c_ctx.__aexit__(None, None, None))
                            await asyncio.shield(c_client.aclose())

                        c_e2e_ms = round((time.perf_counter() - t_canary_start) * 1000.0, 2)
                        c_full_tools = [c_tool_acc[k] for k in sorted(c_tool_acc.keys())]
                        stream_complete = (saw_done or saw_finish_reason) and stream_err is None

                        if stream_complete:
                            state.circuit_breaker.record_success(cb_key)
                            if cfg.loop_guard_max_identical > 0:
                                state.loop_guard.record(req_model, messages, tools=tools, session_id=session_id)
                            if not stream_prepared:
                                await stream_out.prepare(request)
                                stream_prepared = True
                                for b_line in buffered_lines:
                                    if client_connected:
                                        client_connected = await _safe_write_chunk(
                                            stream_out, b_line, label="canary-openai"
                                        )
                            state.store.record_session_turn(
                                session_id=session_id,
                                route="canary",
                                model=canary.model,
                                label=canary.label,
                                first_prompt=first_user_prompt,
                                tool_calls=len(c_full_tools),
                                e2e_ms=c_e2e_ms,
                            )
                            if cfg.canary_comparison_sample_rate > 0.0:
                                state.spawn_background(
                                    _maybe_sample_primary_comparison("".join(c_parts), c_full_tools, c_e2e_ms)
                                )
                            if client_connected:
                                await _safe_write_eof(stream_out, label="canary-openai")
                            return stream_out

                        # Incomplete/interrupted stream: count against circuit breaker & recover/signal explicitly
                        fail_reason = stream_err or "Incomplete SSE stream (closed without finish_reason or [DONE])"
                        state.circuit_breaker.record_failure(
                            cb_key,
                            failure_threshold=cfg.circuit_breaker_failures,
                            cooldown_s=cfg.circuit_breaker_cooldown_s,
                            reason=fail_reason,
                        )
                        state.store.record_session_turn(
                            session_id=session_id,
                            route="canary",
                            model=canary.model,
                            label=canary.label,
                            first_prompt=first_user_prompt,
                            tool_calls=len(c_full_tools),
                            e2e_ms=c_e2e_ms,
                            is_error=True,
                        )
                        if stream_prepared:
                            # Partial output already sent: signal explicit SSE error instead of fabricating normal end
                            if client_connected:
                                err_frame = (
                                    f"event: error\ndata: {json.dumps({'error': {'message': fail_reason, 'type': 'stream_interrupted'}})}\n\n"
                                ).encode("utf-8")
                                await _safe_write_chunk(stream_out, err_frame, label="canary-openai-err")
                                await _safe_write_eof(stream_out, label="canary-openai")
                            return stream_out
                        if not cfg.canary_fallback_to_primary:
                            return web.json_response(
                                {"error": {"message": fail_reason, "type": "stream_interrupted"}},
                                status=502,
                                headers={"X-QuantServe-Route": "canary", "X-QuantServe-Session": session_id},
                            )
                        route_header = "canary-fallback-primary"
                    else:
                        err_bytes = await c_resp.aread()
                        await c_ctx.__aexit__(None, None, None)
                        await c_client.aclose()
                        if is_outage_status(c_resp.status_code):
                            state.circuit_breaker.record_failure(
                                cb_key,
                                failure_threshold=cfg.circuit_breaker_failures,
                                cooldown_s=cfg.circuit_breaker_cooldown_s,
                                reason=f"HTTP {c_resp.status_code}",
                            )
                        else:
                            state.circuit_breaker.release_probe(cb_key)
                        state.store.record_session_turn(
                            session_id=session_id,
                            route="canary",
                            model=canary.model,
                            label=canary.label,
                            first_prompt=first_user_prompt,
                            is_error=True,
                        )
                        if not cfg.canary_fallback_to_primary:
                            return web.Response(status=c_resp.status_code, body=err_bytes, content_type="application/json", headers={"X-QuantServe-Route": "canary", "X-QuantServe-Session": session_id})
                        route_header = "canary-fallback-primary"
                except Exception as exc:
                    await c_client.aclose()
                    state.circuit_breaker.record_failure(
                        cb_key,
                        failure_threshold=cfg.circuit_breaker_failures,
                        cooldown_s=cfg.circuit_breaker_cooldown_s,
                        reason=f"{type(exc).__name__}: {exc}",
                    )
                    state.store.record_session_turn(
                        session_id=session_id,
                        route="canary",
                        model=canary.model,
                        label=canary.label,
                        first_prompt=first_user_prompt,
                        is_error=True,
                    )
                    if not cfg.canary_fallback_to_primary:
                        return web.json_response({"error": {"message": "Canary candidate unavailable"}}, status=502, headers={"X-QuantServe-Route": "canary", "X-QuantServe-Session": session_id})
                    route_header = "canary-fallback-primary"
            else:
                try:
                    async with httpx.AsyncClient(timeout=httpx.Timeout(canary.resolved_timeout_s(cfg.candidate_timeout_s), connect=10.0)) as c_client:
                        c_resp = await c_client.post(f"{canary_v1}/chat/completions", headers=canary_headers, json=canary_body)
                    c_e2e_ms = round((time.perf_counter() - t_canary_start) * 1000.0, 2)
                    if c_resp.status_code == 200:
                        state.circuit_breaker.record_success(cb_key)
                        if cfg.loop_guard_max_identical > 0:
                            state.loop_guard.record(req_model, messages, tools=tools, session_id=session_id)
                        c_content = ""
                        c_tools: List[Dict[str, Any]] = []
                        resp_bytes = c_resp.content
                        try:
                            cdata = c_resp.json()
                            c0 = (cdata.get("choices") or [{}])[0]
                            cmsg = c0.get("message") or {}
                            c_content = str(cmsg.get("content") or "")
                            c_tools = cmsg.get("tool_calls") or []
                            if canary_bridge_active and canary.bridge is not None:
                                h_content, h_tools, h_repairs = apply_bridge_to_response(
                                    canary.bridge,
                                    c_content,
                                    c_tools,
                                    tools=tools,
                                    response_format=canary_body.get("response_format"),
                                )
                                if h_repairs:
                                    c_content = h_content
                                    c_tools = h_tools
                                    cmsg["content"] = h_content
                                    if h_tools:
                                        cmsg["tool_calls"] = h_tools
                                        if c0.get("finish_reason") == "stop":
                                            c0["finish_reason"] = "tool_calls"
                                    c0["message"] = cmsg
                                    resp_bytes = json.dumps(cdata).encode("utf-8")
                        except Exception:
                            pass
                        state.store.record_session_turn(
                            session_id=session_id,
                            route="canary",
                            model=canary.model,
                            label=canary.label,
                            first_prompt=first_user_prompt,
                            tool_calls=len(c_tools) if isinstance(c_tools, list) else 0,
                            e2e_ms=c_e2e_ms,
                        )
                        if cfg.canary_comparison_sample_rate > 0.0:
                            state.spawn_background(_maybe_sample_primary_comparison(c_content, c_tools, c_e2e_ms))
                        canary_resp_headers = {"X-QuantServe-Route": "canary", "X-QuantServe-Session": session_id}
                        if canary_bridge_active:
                            canary_resp_headers["X-QuantServe-Bridge"] = "active"
                        return web.Response(
                            status=200,
                            body=resp_bytes,
                            content_type="application/json",
                            headers=canary_resp_headers,
                        )
                    if is_outage_status(c_resp.status_code):
                        state.circuit_breaker.record_failure(
                            cb_key,
                            failure_threshold=cfg.circuit_breaker_failures,
                            cooldown_s=cfg.circuit_breaker_cooldown_s,
                            reason=f"HTTP {c_resp.status_code}",
                        )
                    else:
                        state.circuit_breaker.release_probe(cb_key)
                    state.store.record_session_turn(
                        session_id=session_id,
                        route="canary",
                        model=canary.model,
                        label=canary.label,
                        first_prompt=first_user_prompt,
                        is_error=True,
                        e2e_ms=c_e2e_ms,
                    )
                    if not cfg.canary_fallback_to_primary:
                        return web.Response(status=c_resp.status_code, body=c_resp.content, content_type="application/json", headers={"X-QuantServe-Route": "canary", "X-QuantServe-Session": session_id})
                    route_header = "canary-fallback-primary"
                except Exception as exc:
                    state.circuit_breaker.record_failure(
                        cb_key,
                        failure_threshold=cfg.circuit_breaker_failures,
                        cooldown_s=cfg.circuit_breaker_cooldown_s,
                        reason=f"{type(exc).__name__}: {exc}",
                    )
                    state.store.record_session_turn(
                        session_id=session_id,
                        route="canary",
                        model=canary.model,
                        label=canary.label,
                        first_prompt=first_user_prompt,
                        is_error=True,
                    )
                    if not cfg.canary_fallback_to_primary:
                        return web.json_response({"error": {"message": "Canary candidate unavailable"}}, status=502, headers={"X-QuantServe-Route": "canary", "X-QuantServe-Session": session_id})
                    route_header = "canary-fallback-primary"

        headers: Dict[str, str] = {"Content-Type": "application/json", **openrouter_extra_headers(v1_url)}
        api_key = primary.resolved_api_key(fallback_header=request.headers.get("Authorization"))
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        if controls["shadow_mode"] == "off":
            should_mirror = False
        elif controls["shadow_mode"] == "force":
            should_mirror = bool(cfg.candidates)
        else:
            should_mirror = state.should_mirror_turn()
        t_start = time.perf_counter()

        # --- Streaming pass-through (zero blocking delay to caller) ---
        if is_stream:
            upstream_client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
            try:
                req_ctx = upstream_client.stream("POST", f"{v1_url}/chat/completions", headers=headers, json=upstream_body)
                upstream_resp = await req_ctx.__aenter__()
            except Exception as exc:
                await upstream_client.aclose()
                return web.json_response({"error": {"message": f"Upstream primary error: {exc}"}}, status=502)

            if upstream_resp.status_code != 200:
                err_bytes = await upstream_resp.aread()
                status_code = upstream_resp.status_code
                await req_ctx.__aexit__(None, None, None)
                await upstream_client.aclose()
                if status_code in {429, 529} and cfg.quota_fallback_to_candidate and cfg.candidates:
                    fb_resp, _fb_st = await _serve_via_candidate(
                        request=request,
                        protocol="openai",
                        route_header="quota-fallback",
                        event_type="quota_fallback",
                        req_model=req_model,
                        primary_url=v1_url,
                        messages=messages,
                        tools=tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        is_stream=True,
                        detail=f"Primary HTTP {status_code} failover",
                        session_id=session_id,
                        cache_bypass=controls["cache_bypass"],
                    )
                    if fb_resp is not None:
                        return fb_resp
                return web.Response(status=status_code, body=err_bytes, content_type="application/json")

            if cfg.loop_guard_max_identical > 0:
                state.loop_guard.record(req_model, messages, tools=tools, session_id=session_id)

            stream_out = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    "X-QuantServe-Route": route_header,
                    "X-QuantServe-Session": session_id,
                },
            )
            await stream_out.prepare(request)

            content_parts: List[str] = []
            tool_acc: Dict[int, Dict[str, Any]] = {}
            first_token_t: Optional[float] = None
            prompt_tok = 0
            comp_tok = 0
            client_connected = True
            saw_done = False

            def _record_stream_capture() -> None:
                e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                ttft_ms = round(((first_token_t - t_start) * 1000.0), 2) if first_token_t else e2e_ms
                full_content = "".join(content_parts)
                full_tools = [tool_acc[k] for k in sorted(tool_acc.keys())]
                if not (full_content or full_tools or saw_done or client_connected):
                    return
                p_cost = estimate_cost_usd(
                    req_model, v1_url, prompt_tok, comp_tok, primary.input_price_per_1m, primary.output_price_per_1m
                )
                if primary_cache_key and (full_content or full_tools):
                    state.store.put_cached_response(
                        primary_cache_key,
                        {"content": full_content, "tool_calls": full_tools, "prompt_tokens": prompt_tok, "completion_tokens": comp_tok},
                    )

                stored_msgs = redact_payload(messages) if cfg.redact_pii else messages
                stored_content = redact_payload(full_content) if cfg.redact_pii else full_content
                stored_tools = redact_payload(full_tools) if cfg.redact_pii else full_tools

                cid = state.store.insert_capture(
                    session_tag=capture_tag,
                    primary_label=primary.label,
                    primary_url=v1_url,
                    primary_model=req_model,
                    messages=stored_msgs,
                    tools=tools,
                    temperature=temperature,
                    primary_content=stored_content,
                    primary_tool_calls=stored_tools,
                    primary_ttft_ms=ttft_ms,
                    primary_e2e_ms=e2e_ms,
                    primary_prompt_tokens=prompt_tok,
                    primary_completion_tokens=comp_tok,
                    primary_cost_usd=p_cost,
                    streamed=True,
                    extra_params=extra_params,
                    session_id=session_id,
                    route=route_header,
                )
                state.store.record_session_turn(
                    session_id=session_id,
                    route=route_header,
                    model=req_model,
                    label=primary.label,
                    first_prompt=first_user_prompt,
                    tool_calls=len(full_tools),
                    e2e_ms=e2e_ms,
                )
                if should_mirror:
                    state.spawn_shadow(
                        cid,
                        mirror_capture_to_candidates(
                            store=state.store,
                            config=cfg,
                            capture_id=cid,
                            messages=messages,
                            primary_content=full_content,
                            primary_tool_calls=full_tools,
                            primary_e2e_ms=e2e_ms,
                            tools=tools,
                            temperature=temperature,
                            extra_params=extra_params,
                            limiter=state.candidate_limiter,
                            circuit_breaker=state.circuit_breaker,
                        ),
                    )

            try:
                async for line in upstream_resp.aiter_lines():
                    stripped = line.strip()
                    if stripped.startswith("data:"):
                        data_str = stripped[5:].strip()
                        if data_str == "[DONE]":
                            saw_done = True
                        elif data_str:
                            try:
                                ev = json.loads(data_str)
                            except json.JSONDecodeError:
                                ev = None
                            if isinstance(ev, dict):
                                usage = ev.get("usage")
                                if isinstance(usage, dict):
                                    prompt_tok = int(usage.get("prompt_tokens") or prompt_tok)
                                    comp_tok = int(usage.get("completion_tokens") or comp_tok)
                                choices = ev.get("choices") or []
                                if choices and isinstance(choices[0], dict):
                                    delta = choices[0].get("delta") or {}
                                    if delta.get("content"):
                                        if first_token_t is None:
                                            first_token_t = time.perf_counter()
                                        content_parts.append(str(delta["content"]))
                                    if delta.get("tool_calls"):
                                        if first_token_t is None:
                                            first_token_t = time.perf_counter()
                                        _accumulate_stream_tool_calls(tool_acc, delta["tool_calls"])
                    if client_connected:
                        client_connected = await _safe_write_chunk(
                            stream_out,
                            (line + "\n").encode("utf-8"),
                            label="openai-stream",
                        )
                        if not client_connected and not saw_done and stripped:
                            break
            finally:
                # Persist capture & schedule shadow BEFORE closing/write_eof so client disconnects
                # (ClientConnectionResetError or CancelledError after [DONE]) never drop a capture.
                try:
                    _record_stream_capture()
                except Exception as rec_exc:
                    logger.debug("Failed to record streamed OpenAI capture: %s", rec_exc)
                await asyncio.shield(req_ctx.__aexit__(None, None, None))
                await asyncio.shield(upstream_client.aclose())
            if client_connected:
                await _safe_write_eof(stream_out, label="openai-stream")
            return stream_out

        # --- Non-streaming pass-through ---
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
                upstream_resp = await client.post(f"{v1_url}/chat/completions", headers=headers, json=upstream_body)
        except Exception as exc:
            return web.json_response({"error": {"message": f"Upstream primary error: {exc}"}}, status=502)

        e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        if upstream_resp.status_code != 200:
            if upstream_resp.status_code in {429, 529} and cfg.quota_fallback_to_candidate and cfg.candidates:
                fb_resp, _fb_st = await _serve_via_candidate(
                    request=request,
                    protocol="openai",
                    route_header="quota-fallback",
                    event_type="quota_fallback",
                    req_model=req_model,
                    primary_url=v1_url,
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    is_stream=False,
                    detail=f"Primary HTTP {upstream_resp.status_code} failover",
                    session_id=session_id,
                    cache_bypass=controls["cache_bypass"],
                )
                if fb_resp is not None:
                    return fb_resp
            return web.Response(status=upstream_resp.status_code, body=upstream_resp.content, content_type="application/json")

        if cfg.loop_guard_max_identical > 0:
            state.loop_guard.record(req_model, messages, tools=tools, session_id=session_id)
        data = upstream_resp.json()
        choices = data.get("choices") or []
        msg = choices[0].get("message") if choices and isinstance(choices[0], dict) else {}
        usage = data.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens") or 0)
        comp_tok = int(usage.get("completion_tokens") or 0)
        cached_tok = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        if cached_tok > 0:
            # Only attribute cache-read tokens to QuantServe savings when QuantServe injected breakpoints.
            ev_type = "prompt_cache_read" if openai_bp_injected > 0 else "provider_cache_read"
            state.store.record_savings_event(ev_type, tokens_saved=cached_tok, model=req_model)
        full_content = str((msg or {}).get("content") or "")
        full_tools = (msg or {}).get("tool_calls") or []
        if not isinstance(full_tools, list):
            full_tools = []
        p_cost = estimate_cost_usd(req_model, v1_url, prompt_tok, comp_tok, primary.input_price_per_1m, primary.output_price_per_1m)
        if primary_cache_key:
            state.store.put_cached_response(
                primary_cache_key,
                {"content": full_content, "tool_calls": full_tools, "prompt_tokens": prompt_tok, "completion_tokens": comp_tok},
            )

        stored_msgs = redact_payload(messages) if cfg.redact_pii else messages
        stored_content = redact_payload(full_content) if cfg.redact_pii else full_content
        stored_tools = redact_payload(full_tools) if cfg.redact_pii else full_tools

        cid = state.store.insert_capture(
            session_tag=capture_tag,
            primary_label=primary.label,
            primary_url=v1_url,
            primary_model=req_model,
            messages=stored_msgs,
            tools=tools,
            temperature=temperature,
            primary_content=stored_content,
            primary_tool_calls=stored_tools,
            primary_ttft_ms=round(e2e_ms * 0.35, 2),
            primary_e2e_ms=e2e_ms,
            primary_prompt_tokens=prompt_tok,
            primary_completion_tokens=comp_tok,
            primary_cost_usd=p_cost,
            streamed=False,
            extra_params=extra_params,
            session_id=session_id,
            route=route_header,
        )
        state.store.record_session_turn(
            session_id=session_id,
            route=route_header,
            model=req_model,
            label=primary.label,
            first_prompt=first_user_prompt,
            tool_calls=len(full_tools),
            e2e_ms=e2e_ms,
        )
        if should_mirror:
            state.spawn_shadow(
                cid,
                mirror_capture_to_candidates(
                    store=state.store,
                    config=cfg,
                    capture_id=cid,
                    messages=messages,
                    primary_content=full_content,
                    primary_tool_calls=full_tools,
                    primary_e2e_ms=e2e_ms,
                    tools=tools,
                    temperature=temperature,
                    extra_params=extra_params,
                    limiter=state.candidate_limiter,
                    circuit_breaker=state.circuit_breaker,
                ),
            )
        return web.Response(
            status=200,
            body=upstream_resp.content,
            content_type="application/json",
            headers={"X-QuantServe-Capture-Id": cid, "X-QuantServe-Route": route_header, "X-QuantServe-Session": session_id},
        )

    async def handle_v1_messages(request: web.Request) -> web.StreamResponse:
        """Drop-in Anthropic /v1/messages shadow proxy (streaming & non-streaming)."""
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid JSON body"}}, status=400)

        cfg = state.config
        primary = cfg.primary
        # Use configured primary URL if it's custom/local/Anthropic, else default to api.anthropic.com
        if is_anthropic_endpoint(primary.base_url, primary.protocol) or "openai.com" not in primary.base_url.lower():
            primary_base = primary.base_url
        else:
            primary_base = ANTHROPIC_DEFAULT_BASE_URL
        post_url = anthropic_messages_url(primary_base)

        req_model = str(body.get("model") or primary.model)
        is_stream = bool(body.get("stream", False))

        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "anthropic-version": request.headers.get("anthropic-version", ANTHROPIC_DEFAULT_VERSION),
        }
        incoming_key = request.headers.get("x-api-key") or request.headers.get("Authorization")
        api_key = primary.resolved_api_key(fallback_header=incoming_key)
        if api_key:
            headers["x-api-key"] = api_key
        if request.headers.get("anthropic-beta"):
            headers["anthropic-beta"] = request.headers["anthropic-beta"]

        normalized = anthropic_request_to_openai(body)
        messages = normalized["messages"]
        tools = normalized["tools"]
        temperature = normalized["temperature"]
        max_tokens = body.get("max_tokens")
        session_id, first_user_prompt = _derive_session_id(request, messages, system=body.get("system"))
        controls = _parse_request_controls(request)
        capture_tag = controls["tag"] or "anthropic"
        anth_extra_params: Dict[str, Any] = {}
        if max_tokens is not None:
            anth_extra_params["max_tokens"] = max_tokens
        if body.get("top_p") is not None:
            anth_extra_params["top_p"] = body["top_p"]
        if body.get("top_k") is not None:
            anth_extra_params["top_k"] = body["top_k"]
        if body.get("stop_sequences"):
            anth_extra_params["stop"] = body["stop_sequences"]
        if normalized.get("tool_choice") is not None:
            anth_extra_params["tool_choice"] = normalized["tool_choice"]
        if normalized.get("parallel_tool_calls") is not None:
            anth_extra_params["parallel_tool_calls"] = normalized["parallel_tool_calls"]
        if normalized.get("response_format") is not None:
            anth_extra_params["response_format"] = normalized["response_format"]
        if controls["shadow_mode"] == "off":
            should_mirror = False
        elif controls["shadow_mode"] == "force":
            should_mirror = bool(cfg.candidates)
        else:
            should_mirror = state.should_mirror_turn()
        route_header = "primary"
        t_start = time.perf_counter()

        # 0. Prefix stability check
        busted, bust_detail = state.prefix_tracker.observe(req_model, messages, system=body.get("system"))
        if busted and bust_detail:
            state.store.record_savings_event("prefix_bust_warning", model=req_model, detail=bust_detail)

        # 1. Runaway Loop Guard (Anthropic wire format; records only on HTTP 200)
        if cfg.loop_guard_max_identical > 0:
            blocked, streak = state.loop_guard.check_only(
                req_model,
                messages,
                max_identical=cfg.loop_guard_max_identical,
                tools=tools,
                system=body.get("system"),
                session_id=session_id,
            )
            if blocked:
                est_tok = estimate_prompt_tokens(messages, tools)
                est_cost = estimate_cost_usd(
                    req_model, primary_base, est_tok, 0, primary.input_price_per_1m, primary.output_price_per_1m
                )
                state.store.record_savings_event(
                    "loop_blocked",
                    tokens_saved=est_tok,
                    cost_saved_usd=est_cost,
                    model=req_model,
                    detail=f"Blocked identical Anthropic turn #{streak} within 120s",
                )
                state.store.record_session_turn(
                    session_id=session_id,
                    route="primary",
                    model=req_model,
                    label=f"{req_model} (Anthropic)",
                    first_prompt=first_user_prompt,
                    is_loop_hit=True,
                )
                halt_msg = (
                    f"[QuantServe Loop Guard] Blocked {streak} identical consecutive turns to protect your "
                    f"'{req_model}' token quota. Change approach, inspect the last tool error, or ask the user."
                )
                return web.json_response(
                    {"type": "error", "error": {"type": "loop_guard_blocked", "message": halt_msg}},
                    status=429,
                    headers={
                        "X-QuantServe-Route": "loop-guard-blocked",
                        "X-QuantServe-Loop-Guard": "blocked",
                        "X-QuantServe-Session": session_id,
                    },
                )

        # 2. Opt-in Primary Exact-Match TTL Cache (Anthropic)
        anth_cache_key: Optional[str] = None
        if cfg.primary_cache_ttl_s > 0 and not cfg.redact_pii and (temperature is None or float(temperature) <= 0.2):
            anth_cache_key = make_cache_key(
                f"primary:anthropic:{post_url}",
                req_model,
                messages,
                tools,
                temperature,
                extra_params=anth_extra_params,
            )
            cached_anth = (
                None
                if controls["cache_bypass"]
                else state.store.get_cached_response(anth_cache_key, max_age_s=cfg.primary_cache_ttl_s)
            )
            if cached_anth is not None:
                c_in = int(cached_anth.get("prompt_tokens") or estimate_prompt_tokens(messages, tools))
                c_out = int(cached_anth.get("completion_tokens") or 0)
                c_cost = estimate_cost_usd(
                    req_model, primary_base, c_in, c_out, primary.input_price_per_1m, primary.output_price_per_1m
                )
                state.store.record_savings_event(
                    "primary_cache_hit", tokens_saved=c_in + c_out, cost_saved_usd=c_cost, model=req_model
                )
                c_content = str(cached_anth.get("content") or "")
                c_tools = cached_anth.get("tool_calls") or []
                if is_stream:
                    return await _send_sse_chunks(
                        request,
                        build_anthropic_sse_chunks(req_model, c_content, c_tools, c_in, c_out),
                        "primary-cache-hit",
                        session_id=session_id,
                    )
                return web.json_response(
                    build_anthropic_message_response(req_model, c_content, c_tools, c_in, c_out),
                    headers={"X-QuantServe-Route": "primary-cache-hit", "X-QuantServe-Session": session_id},
                )

        # 3. Opt-in Auxiliary Utility Offload (Anthropic)
        if cfg.offload_auxiliary and cfg.candidates and controls["route_override"] != "primary":
            is_aux, aux_reason = is_auxiliary_utility_turn(
                messages, tools=tools, max_tokens=max_tokens
            )
            if is_aux:
                aux_resp, _aux_st = await _serve_via_candidate(
                    request=request,
                    protocol="anthropic",
                    route_header="auxiliary-offload",
                    event_type="auxiliary_offload",
                    req_model=req_model,
                    primary_url=primary_base,
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    is_stream=is_stream,
                    detail=aux_reason,
                    session_id=session_id,
                    cache_bypass=controls["cache_bypass"],
                )
                if aux_resp is not None:
                    return aux_resp

        # 3a. Verified Workflow Split (Anthropic parity with OpenAI, deterministic fingerprint + 5% verify + auto-revert)
        if cfg.workflow_split.enabled and cfg.candidates and controls["route_override"] not in {"primary", "canary"}:
            wf_fp_a = fingerprint_workflow(messages, tools=tools, extra_params=anth_extra_params)
            wf_rule_a = cfg.workflow_split.active_rule_for(wf_fp_a.workflow_id)
            if wf_rule_a is not None:
                wf_cand_a = next((c for c in cfg.candidates if c.label == wf_rule_a.candidate_label), None)
                if wf_cand_a is not None:
                    wf_resp_a, _wf_st_a = await _serve_via_candidate(
                        request=request,
                        protocol="anthropic",
                        route_header="workflow-split",
                        event_type="workflow_split_offload",
                        req_model=req_model,
                        primary_url=primary_base,
                        messages=messages,
                        tools=tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        is_stream=is_stream,
                        system=body.get("system"),
                        detail=f"{wf_fp_a.workflow_id}: {wf_fp_a.name}",
                        extra_params=anth_extra_params,
                        session_id=session_id,
                        cache_bypass=controls["cache_bypass"],
                        first_user_prompt=first_user_prompt,
                        target_candidate=wf_cand_a,
                        extra_response_headers={"X-QuantServe-Workflow": wf_fp_a.workflow_id},
                        on_served=lambda cand_res: _spawn_workflow_verify(
                            wf_rule=wf_rule_a,
                            wf_cand=wf_cand_a,
                            primary_target=primary,
                            primary_url=primary_base,
                            req_model=req_model,
                            messages=messages,
                            tools=tools,
                            temperature=temperature,
                            extra_params=anth_extra_params,
                            session_id=session_id,
                            is_stream=is_stream,
                            fallback_api_key=request.headers.get("x-api-key") or request.headers.get("Authorization"),
                            cand_res=cand_res,
                        ),
                    )
                    if wf_resp_a is not None:
                        if cfg.loop_guard_max_identical > 0:
                            state.loop_guard.record(
                                req_model, messages, tools=tools, system=body.get("system"), session_id=session_id
                            )
                        return wf_resp_a

        # 3b. Gradual Canary Traffic Split (Anthropic parity with OpenAI, session-sticky + circuit breaker)
        if controls["route_override"] == "primary":
            use_anth_canary = False
        elif controls["route_override"] == "canary" and bool(cfg.candidates):
            use_anth_canary = True
        elif bool(cfg.candidates) and cfg.canary_weight > 0.0:
            use_anth_canary = (
                _session_in_canary_bucket(session_id, cfg.canary_weight)
                if cfg.canary_sticky_sessions
                else (random.random() < cfg.canary_weight)
            )
        else:
            use_anth_canary = False

        if use_anth_canary:
            canary_resp, canary_st = await _serve_via_candidate(
                request=request,
                protocol="anthropic",
                route_header="canary",
                event_type=None,
                req_model=req_model,
                primary_url=primary_base,
                messages=messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                is_stream=is_stream,
                system=body.get("system"),
                extra_params=anth_extra_params,
                session_id=session_id,
                cache_bypass=controls["cache_bypass"],
                first_user_prompt=first_user_prompt,
                record_canary_session=True,
            )
            if canary_resp is not None:
                if cfg.loop_guard_max_identical > 0:
                    state.loop_guard.record(
                        req_model, messages, tools=tools, system=body.get("system"), session_id=session_id
                    )
                return canary_resp
            if not cfg.canary_fallback_to_primary:
                if canary_st == "circuit_open":
                    return web.json_response(
                        {"type": "error", "error": {"type": "overloaded_error", "message": "Canary candidate circuit breaker open"}},
                        status=503,
                        headers={"X-QuantServe-Route": "canary-circuit-open", "X-QuantServe-Session": session_id},
                    )
                return web.json_response(
                    {"type": "error", "error": {"type": "api_error", "message": "Canary candidate unavailable"}},
                    status=502,
                    headers={"X-QuantServe-Route": "canary", "X-QuantServe-Session": session_id},
                )
            route_header = "canary-circuit-open" if canary_st == "circuit_open" else "canary-fallback-primary"

        # 4. Auto Prompt-Cache Breakpoints (native Anthropic ephemeral cache_control)
        upstream_anth_body = body
        anth_bp_injected = 0
        if cfg.auto_prompt_cache:
            upstream_anth_body, anth_bp_injected = inject_prompt_cache_breakpoints(body, "anthropic", primary_base, req_model)
            if anth_bp_injected > 0:
                state.store.record_savings_event(
                    "prompt_cache_injected", tokens_saved=0, model=req_model, detail=f"{anth_bp_injected} Anthropic breakpoints"
                )

        # --- Anthropic SSE Streaming pass-through ---
        if is_stream:
            upstream_client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
            try:
                req_ctx = upstream_client.stream("POST", post_url, headers=headers, json=upstream_anth_body)
                upstream_resp = await req_ctx.__aenter__()
            except Exception as exc:
                await upstream_client.aclose()
                return web.json_response({"type": "error", "error": {"type": "api_error", "message": f"Upstream Anthropic error: {exc}"}}, status=502)

            if upstream_resp.status_code != 200:
                err_bytes = await upstream_resp.aread()
                status_code = upstream_resp.status_code
                await req_ctx.__aexit__(None, None, None)
                await upstream_client.aclose()
                if status_code in {429, 529} and cfg.quota_fallback_to_candidate and cfg.candidates:
                    fb_resp, _fb_st = await _serve_via_candidate(
                        request=request,
                        protocol="anthropic",
                        route_header="quota-fallback",
                        event_type="quota_fallback",
                        req_model=req_model,
                        primary_url=primary_base,
                        messages=messages,
                        tools=tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        is_stream=True,
                        system=body.get("system"),
                        detail=f"Anthropic HTTP {status_code} failover",
                        session_id=session_id,
                        cache_bypass=controls["cache_bypass"],
                    )
                    if fb_resp is not None:
                        return fb_resp
                return web.Response(status=status_code, body=err_bytes, content_type="application/json")

            if cfg.loop_guard_max_identical > 0:
                state.loop_guard.record(
                    req_model, messages, tools=tools, system=body.get("system"), session_id=session_id
                )
            stream_out = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    "X-QuantServe-Route": route_header,
                    "X-QuantServe-Session": session_id,
                },
            )
            await stream_out.prepare(request)

            acc = AnthropicStreamAccumulator()
            first_token_t: Optional[float] = None
            client_connected = True
            saw_done = False

            def _record_anthropic_stream_capture() -> None:
                e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                ttft_ms = round((first_token_t - t_start) * 1000.0, 2) if first_token_t else e2e_ms
                full_content, full_tools, in_tok, out_tok = acc.finalize()
                if not (full_content or full_tools or saw_done or client_connected):
                    return
                p_cost = estimate_cost_usd(
                    req_model, primary_base, in_tok, out_tok, primary.input_price_per_1m, primary.output_price_per_1m
                )
                if anth_cache_key and (full_content or full_tools):
                    state.store.put_cached_response(
                        anth_cache_key,
                        {"content": full_content, "tool_calls": full_tools, "prompt_tokens": in_tok, "completion_tokens": out_tok},
                    )

                cid = state.store.insert_capture(
                    session_tag=capture_tag,
                    session_id=session_id,
                    route=route_header,
                    primary_label=f"{req_model} (Anthropic)",
                    primary_url=post_url,
                    primary_model=req_model,
                    messages=redact_payload(messages) if cfg.redact_pii else messages,
                    tools=tools,
                    temperature=temperature,
                    primary_content=redact_payload(full_content) if cfg.redact_pii else full_content,
                    primary_tool_calls=redact_payload(full_tools) if cfg.redact_pii else full_tools,
                    primary_ttft_ms=ttft_ms,
                    primary_e2e_ms=e2e_ms,
                    primary_prompt_tokens=in_tok,
                    primary_completion_tokens=out_tok,
                    primary_cost_usd=p_cost,
                    streamed=True,
                    extra_params=anth_extra_params,
                )
                state.store.record_session_turn(
                    session_id=session_id,
                    route=route_header,
                    model=req_model,
                    label=f"{req_model} (Anthropic)",
                    first_prompt=first_user_prompt,
                    tool_calls=len(full_tools),
                    e2e_ms=e2e_ms,
                )
                if should_mirror:
                    state.spawn_shadow(
                        cid,
                        mirror_capture_to_candidates(
                            store=state.store,
                            config=cfg,
                            capture_id=cid,
                            messages=messages,
                            primary_content=full_content,
                            primary_tool_calls=full_tools,
                            primary_e2e_ms=e2e_ms,
                            tools=tools,
                            temperature=temperature,
                            extra_params=anth_extra_params,
                            limiter=state.candidate_limiter,
                            circuit_breaker=state.circuit_breaker,
                        ),
                    )

            try:
                async for line in upstream_resp.aiter_lines():
                    stripped = line.strip()
                    if stripped.startswith("data:"):
                        data_str = stripped[5:].strip()
                        if data_str:
                            try:
                                ev = json.loads(data_str)
                            except json.JSONDecodeError:
                                ev = None
                            if isinstance(ev, dict):
                                if ev.get("type") == "message_stop":
                                    saw_done = True
                                if acc.feed_data_json(ev) and first_token_t is None:
                                    first_token_t = time.perf_counter()
                    if client_connected:
                        client_connected = await _safe_write_chunk(
                            stream_out,
                            (line + "\n").encode("utf-8"),
                            label="anthropic-stream",
                        )
                        if not client_connected and not saw_done and stripped:
                            break
            finally:
                try:
                    _record_anthropic_stream_capture()
                except Exception as rec_exc:
                    logger.debug("Failed to record streamed Anthropic capture: %s", rec_exc)
                await asyncio.shield(req_ctx.__aexit__(None, None, None))
                await asyncio.shield(upstream_client.aclose())
            if client_connected:
                await _safe_write_eof(stream_out, label="anthropic-stream")
            return stream_out

        # --- Anthropic Non-streaming pass-through ---
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
                upstream_resp = await client.post(post_url, headers=headers, json=upstream_anth_body)
        except Exception as exc:
            return web.json_response({"type": "error", "error": {"type": "api_error", "message": f"Upstream Anthropic error: {exc}"}}, status=502)

        e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        if upstream_resp.status_code != 200:
            if upstream_resp.status_code in {429, 529} and cfg.quota_fallback_to_candidate and cfg.candidates:
                fb_resp, _fb_st = await _serve_via_candidate(
                    request=request,
                    protocol="anthropic",
                    route_header="quota-fallback",
                    event_type="quota_fallback",
                    req_model=req_model,
                    primary_url=primary_base,
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    is_stream=False,
                    system=body.get("system"),
                    detail=f"Anthropic HTTP {upstream_resp.status_code} failover",
                    session_id=session_id,
                    cache_bypass=controls["cache_bypass"],
                )
                if fb_resp is not None:
                    return fb_resp
            return web.Response(status=upstream_resp.status_code, body=upstream_resp.content, content_type="application/json")

        if cfg.loop_guard_max_identical > 0:
            state.loop_guard.record(
                req_model, messages, tools=tools, system=body.get("system"), session_id=session_id
            )
        data = upstream_resp.json()
        cache_read_in = int(((data.get("usage") or {}).get("cache_read_input_tokens")) or 0)
        if cache_read_in > 0:
            ev_type = "prompt_cache_read" if anth_bp_injected > 0 else "provider_cache_read"
            state.store.record_savings_event(ev_type, tokens_saved=cache_read_in, model=req_model)
        full_content, full_tools, in_tok, out_tok = extract_anthropic_response(data)
        p_cost = estimate_cost_usd(req_model, primary_base, in_tok, out_tok, primary.input_price_per_1m, primary.output_price_per_1m)
        if anth_cache_key:
            state.store.put_cached_response(
                anth_cache_key,
                {"content": full_content, "tool_calls": full_tools, "prompt_tokens": in_tok, "completion_tokens": out_tok},
            )

        cid = state.store.insert_capture(
            session_tag=capture_tag,
            session_id=session_id,
            route=route_header,
            primary_label=f"{req_model} (Anthropic)",
            primary_url=post_url,
            primary_model=req_model,
            messages=redact_payload(messages) if cfg.redact_pii else messages,
            tools=tools,
            temperature=temperature,
            primary_content=redact_payload(full_content) if cfg.redact_pii else full_content,
            primary_tool_calls=redact_payload(full_tools) if cfg.redact_pii else full_tools,
            primary_ttft_ms=round(e2e_ms * 0.35, 2),
            primary_e2e_ms=e2e_ms,
            primary_prompt_tokens=in_tok,
            primary_completion_tokens=out_tok,
            primary_cost_usd=p_cost,
            streamed=False,
            extra_params=anth_extra_params,
        )
        state.store.record_session_turn(
            session_id=session_id,
            route=route_header,
            model=req_model,
            label=f"{req_model} (Anthropic)",
            first_prompt=first_user_prompt,
            tool_calls=len(full_tools),
            e2e_ms=e2e_ms,
        )
        if should_mirror:
            state.spawn_shadow(
                cid,
                mirror_capture_to_candidates(
                    store=state.store,
                    config=cfg,
                    capture_id=cid,
                    messages=messages,
                    primary_content=full_content,
                    primary_tool_calls=full_tools,
                    primary_e2e_ms=e2e_ms,
                    tools=tools,
                    temperature=temperature,
                    extra_params=anth_extra_params,
                    limiter=state.candidate_limiter,
                    circuit_breaker=state.circuit_breaker,
                ),
            )
        return web.Response(
            status=200,
            body=upstream_resp.content,
            content_type="application/json",
            headers={"X-QuantServe-Capture-Id": cid, "X-QuantServe-Route": route_header, "X-QuantServe-Session": session_id},
        )

    async def handle_v1_messages_count_tokens(request: web.Request) -> web.Response:
        """Drop-in Anthropic POST /v1/messages/count_tokens proxy with local fallback (Claude Code & Anthropic SDK)."""
        try:
            body = await request.json()
        except Exception:
            return web.json_response(
                {"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
                status=400,
            )
        if not isinstance(body, dict):
            return web.json_response(
                {"type": "error", "error": {"type": "invalid_request_error", "message": "Request body must be a JSON object"}},
                status=400,
            )

        cfg = state.config
        primary = cfg.primary
        # Forward to Anthropic Primary when Primary speaks Anthropic; fall back cleanly to local estimation otherwise.
        if is_anthropic_endpoint(primary.base_url, primary.protocol):
            count_url = anthropic_count_tokens_url(primary.base_url)
            headers: Dict[str, str] = {
                "Content-Type": "application/json",
                "anthropic-version": request.headers.get("anthropic-version", ANTHROPIC_DEFAULT_VERSION),
            }
            incoming_key = request.headers.get("x-api-key") or request.headers.get("Authorization")
            api_key = primary.resolved_api_key(fallback_header=incoming_key)
            if api_key:
                headers["x-api-key"] = api_key
            if request.headers.get("anthropic-beta"):
                headers["anthropic-beta"] = request.headers["anthropic-beta"]
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=5.0)) as client:
                    up = await client.post(count_url, headers=headers, json=body)
                if up.status_code == 200:
                    return web.Response(
                        status=200,
                        body=up.content,
                        content_type="application/json",
                        headers={"X-QuantServe-Route": "primary"},
                    )
            except Exception as exc:
                logger.debug("Anthropic count_tokens upstream fallback (%s): %s", count_url, exc)

        normalized = anthropic_request_to_openai(body)
        est_tokens = estimate_prompt_tokens(normalized["messages"], normalized["tools"])
        return web.json_response(
            {"input_tokens": max(1, int(est_tokens))},
            headers={"X-QuantServe-Route": "local-count-tokens"},
        )

    # =========================================================================
    # 2. Local Web UI & Agent REST API (/api/*)
    # =========================================================================
    async def api_health(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "proxy_url": f"http://{state.config.host}:{state.config.port}/v1",
                "circuit_breakers": state.circuit_breaker.snapshot(),
            }
        )

    async def api_events(request: web.Request) -> web.StreamResponse:
        """Server-Sent Events push stream so the Studio UI updates live as traffic arrives."""
        state._loop = asyncio.get_running_loop()
        q: asyncio.Queue[Optional[str]] = asyncio.Queue(maxsize=4)
        state.sse_clients.add(q)
        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache, no-store",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)
        try:
            ok = await _safe_write_chunk(resp, b": connected\n\n", label="ui-sse")
            while ok:
                try:
                    ev_type = await asyncio.wait_for(q.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    ok = await _safe_write_chunk(resp, b": ping\n\n", label="ui-sse")
                    continue
                if ev_type is None:
                    break
                payload = json.dumps({"type": ev_type}, separators=(",", ":"))
                ok = await _safe_write_chunk(resp, f"event: update\ndata: {payload}\n\n".encode("utf-8"), label="ui-sse")
        except (asyncio.CancelledError, ConnectionResetError):
            pass
        finally:
            state.sse_clients.discard(q)
        return resp

    async def api_summary(request: web.Request) -> web.Response:
        cand = request.query.get("candidate") or None
        vol_raw = request.query.get("monthly_volume")
        vol = int(vol_raw) if (vol_raw and vol_raw.isdigit()) else state.config.monthly_request_volume
        summary = state.store.get_summary(candidate_label=cand, monthly_volume=max(100, vol))
        summary["primary_label"] = state.config.primary.label
        summary["primary_model"] = state.config.primary.model
        summary["configured_candidates"] = [c.label for c in state.config.candidates]
        summary["proxy_url"] = f"http://{state.config.host}:{state.config.port}/v1"
        summary["max_daily_spend_usd"] = state.config.max_daily_spend_usd
        summary["sample_rate"] = state.config.sample_rate
        summary["canary_weight"] = state.config.canary_weight
        summary["canary_sticky_sessions"] = state.config.canary_sticky_sessions
        summary["canary_comparison_sample_rate"] = state.config.canary_comparison_sample_rate
        summary["canary_fallback_to_primary"] = state.config.canary_fallback_to_primary
        summary["redact_pii"] = state.config.redact_pii
        if state._queued_captures:
            merged_q = list(dict.fromkeys([*state._queued_captures, *(summary.get("queued_ids") or [])]))
            summary["queued_ids"] = merged_q
            summary["queued_count"] = len(merged_q)
            if summary["queued_count"] > 0:
                summary["verdict"] = "TESTING"
        # Check live configured primary pricing even before traffic arrives (or if custom price now configured)
        _p_rates, p_price_src = lookup_model_pricing(
            state.config.primary.model,
            state.config.primary.base_url,
            state.config.primary.input_price_per_1m,
            state.config.primary.output_price_per_1m,
        )
        summary["primary_pricing_source"] = p_price_src
        if state.config.candidates:
            summary.setdefault("candidate_is_local", is_private_or_local_url(state.config.candidates[0].base_url))
        active_lbl = summary.get("active_candidate")
        matched_cand = next((c for c in state.config.candidates if c.label == active_lbl), None) or (
            state.config.candidates[0] if state.config.candidates else None
        )
        summary["bridge_enabled"] = bool(matched_cand and matched_cand.bridge and matched_cand.bridge.is_active())
        summary["bridge_profile"] = (
            matched_cand.bridge.model_dump(mode="json") if (matched_cand and matched_cand.bridge) else None
        )
        summary["circuit_breakers"] = state.circuit_breaker.snapshot()
        wf_overview = state.store.get_workflow_breakdown(
            candidate_label=active_lbl,
            monthly_volume=max(100, vol),
            split_config=state.config.workflow_split,
        )
        summary["workflow_split"] = {
            "enabled": wf_overview["enabled"],
            "total_workflows": wf_overview["total_workflows"],
            "ready_count": wf_overview["ready_count"],
            "offloaded_count": wf_overview["offloaded_count"],
            "reverted_count": wf_overview["reverted_count"],
            "ready_traffic_pct": wf_overview["ready_traffic_pct"],
            "offloaded_traffic_pct": wf_overview["offloaded_traffic_pct"],
            "ready_monthly_savings_usd": wf_overview["ready_monthly_savings_usd"],
            "offloaded_monthly_savings_usd": wf_overview["offloaded_monthly_savings_usd"],
            "shadow_sample_rate": wf_overview["shadow_sample_rate"],
        }
        return web.json_response(summary)

    async def api_leaderboard(request: web.Request) -> web.Response:
        """Multi-model comparison leaderboard across all observed & configured candidates (QA-75, QA-77)."""
        import math
        from quantserve.shadow.store import SELF_BASELINE_LABEL

        def _wilson_low_pct(k: int, n: int, z: float = 1.96) -> float:
            if n <= 0:
                return 0.0
            p = k / n
            z2 = z * z
            denom = 1.0 + z2 / n
            center = p + z2 / (2.0 * n)
            margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
            return round(max(0.0, (center - margin) / denom) * 100.0, 1)

        vol_raw = request.query.get("monthly_volume")
        vol = int(vol_raw) if (vol_raw and vol_raw.isdigit()) else state.config.monthly_request_volume
        vol = max(100, vol)

        base_summary = state.store.get_summary(monthly_volume=vol)
        observed_labels: List[str] = list(base_summary.get("candidate_labels") or [])
        configured_map = {c.label: c for c in state.config.candidates}

        all_labels: List[str] = list(observed_labels)
        for c in state.config.candidates:
            if c.label not in all_labels:
                all_labels.append(c.label)

        cmp_info = state.store.get_leaderboard_capture_comparison(all_labels)
        per_cand_caps: Dict[str, Dict[str, str]] = cmp_info["per_candidate"]
        ungraded_map: Dict[str, int] = cmp_info["ungraded_text"]
        all_capture_ids: List[str] = cmp_info["all_capture_ids"]

        non_aa_tested_sets = [
            set(per_cand_caps.get(lbl, {}).keys())
            for lbl in all_labels
            if lbl != SELF_BASELINE_LABEL and per_cand_caps.get(lbl)
        ]
        union_set: set[str] = set()
        for s in non_aa_tested_sets:
            union_set.update(s)
        if not union_set:
            union_set = set(all_capture_ids)
        union_ordered = [cid for cid in all_capture_ids if cid in union_set]

        if len(non_aa_tested_sets) >= 2:
            common_set = set.intersection(*non_aa_tested_sets)
        elif len(non_aa_tested_sets) == 1:
            common_set = set(non_aa_tested_sets[0])
        else:
            common_set = set()

        different_request_sets = (
            len(non_aa_tested_sets) >= 2
            and any(s != union_set for s in non_aa_tested_sets)
        )

        MIN_RELIABLE_SAMPLES = 15
        rows: List[Dict[str, Any]] = []
        self_baseline_row: Optional[Dict[str, Any]] = None
        for lbl in all_labels:
            summ = state.store.get_summary(candidate_label=lbl, monthly_volume=vol)
            wf = state.store.get_workflow_breakdown(
                candidate_label=lbl,
                monthly_volume=vol,
                split_config=state.config.workflow_split,
            )
            cfg_c = configured_map.get(lbl)
            is_self = lbl == SELF_BASELINE_LABEL
            is_local = (
                is_private_or_local_url(cfg_c.base_url)
                if cfg_c is not None
                else bool(summ.get("candidate_is_local", False))
            )
            compared = int(summ.get("compared") or 0)
            matched = int(summ.get("matched") or 0)
            ungraded_text = int(ungraded_map.get(lbl, 0))
            low_sample = 0 < compared < MIN_RELIABLE_SAMPLES
            wilson_low = _wilson_low_pct(matched, compared)

            verdict = str(summ.get("verdict") or "NO_DATA")
            if not is_self and compared > 0:
                if ungraded_text > 0 and ungraded_text == matched and verdict == "READY_TO_SWITCH":
                    verdict = "NEEDS_GRADING"
                elif low_sample and verdict == "READY_TO_SWITCH":
                    verdict = "LOW_SAMPLE"

            cand_caps = per_cand_caps.get(lbl, {})
            common_compared = sum(1 for cid in common_set if cid in cand_caps)
            common_matched = sum(1 for cid in common_set if cand_caps.get(cid) == "match")
            common_parity_pct = (
                round((common_matched / common_compared) * 100.0, 1)
                if common_compared > 0
                else None
            )
            missing_ids = [cid for cid in union_ordered if cid not in cand_caps][:200]
            missing_count = sum(1 for cid in union_set if cid not in cand_caps)

            # QA-75: Do not advertise ready workflows on Leaderboard for low-sample or purely ungraded-text models
            is_ungraded_only = ungraded_text > 0 and ungraded_text == matched
            ready_wfs = 0 if (not is_self and (low_sample or is_ungraded_only)) else int(wf.get("ready_count") or 0)
            row = {
                "label": lbl,
                "model": (cfg_c.model if cfg_c else (state.config.primary.model if is_self else lbl)),
                "base_url": (cfg_c.base_url if cfg_c else ""),
                "is_configured": cfg_c is not None,
                "is_self_baseline": is_self,
                "is_local": is_local,
                "bridge_enabled": bool(cfg_c and cfg_c.bridge and cfg_c.bridge.is_active()),
                "verdict": verdict,
                "parity_pct": float(summ.get("parity_pct") or 0.0),
                "wilson_low_pct": wilson_low,
                "low_sample": low_sample,
                "min_reliable_samples": MIN_RELIABLE_SAMPLES,
                "ungraded_text": ungraded_text,
                "common_compared": common_compared,
                "common_matched": common_matched,
                "common_parity_pct": common_parity_pct,
                "missing_captures_count": missing_count,
                "missing_capture_ids": missing_ids,
                "matched": matched,
                "compared": compared,
                "diverged": int(summ.get("diverged") or 0),
                "needs_review": int(summ.get("needs_review") or 0),
                "errors": int(summ.get("errors") or 0),
                "incompatible": int(summ.get("incompatible") or 0),
                "untested": int(summ.get("untested") or 0),
                "primary_p95_ms": summ.get("primary_p95_ms"),
                "candidate_p95_ms": summ.get("candidate_p95_ms"),
                "latency_summary": summ.get("latency_summary"),
                "speedup_x": summ.get("speedup_x"),
                "slowdown_x": summ.get("slowdown_x"),
                "est_monthly_savings_usd": float(summ.get("est_monthly_savings_usd") or 0.0),
                "savings_pct": float(summ.get("savings_pct") or 0.0),
                "primary_pricing_unknown": bool(summ.get("primary_pricing_unknown", False)),
                "pricing_note": summ.get("pricing_note"),
                "observed_primary_model": summ.get("observed_primary_model") or state.config.primary.model,
                "structural_issues": summ.get("structural_issues") or {"json_failures": 0, "tool_failures": 0},
                "ready_workflows": ready_wfs,
                "offloaded_workflows": int(wf.get("offloaded_count") or 0),
                "ready_monthly_savings_usd": 0.0 if (ready_wfs == 0 or summ.get("primary_pricing_unknown")) else float(wf.get("ready_monthly_savings_usd") or 0.0),
                "relative_to_aa_pct": (
                    (summ.get("self_baseline") or {}).get("relative_parity_pct")
                    if not is_self
                    else 100.0
                ),
            }
            if is_self:
                self_baseline_row = row
            else:
                rows.append(row)

        rows.sort(
            key=lambda r: (
                0 if r["compared"] > 0 else 1,
                0 if not r["low_sample"] else 1,
                0 if not (r["ungraded_text"] > 0 and r["ungraded_text"] == r["matched"]) else 1,
                -r["wilson_low_pct"],
                -r["parity_pct"],
                -r["est_monthly_savings_usd"],
                r["label"].lower(),
            )
        )
        if self_baseline_row is not None:
            rows.append(self_baseline_row)

        return web.json_response(
            {
                "ok": True,
                "primary_label": state.config.primary.label,
                "primary_model": state.config.primary.model,
                "monthly_request_volume": vol,
                "total_captures": int(base_summary.get("total_captures") or 0),
                "common_captures_count": len(common_set),
                "union_captures_count": len(union_set),
                "different_request_sets": different_request_sets,
                "self_baseline": self_baseline_row,
                "models": rows,
            }
        )

    async def api_workflows(request: web.Request) -> web.Response:
        cand = request.query.get("candidate") or None
        vol_raw = request.query.get("monthly_volume")
        vol = int(vol_raw) if (vol_raw and vol_raw.isdigit()) else state.config.monthly_request_volume
        res = state.store.get_workflow_breakdown(
            candidate_label=cand,
            monthly_volume=max(100, vol),
            split_config=state.config.workflow_split,
        )
        return web.json_response(res)

    async def api_workflow_split(request: web.Request) -> web.Response:
        from datetime import datetime, timezone

        body = await request.json() if request.can_read_body else {}
        if not isinstance(body, dict):
            return web.json_response({"error": "Body must be a JSON object"}, status=400)
        action = str(body.get("action") or "offload_ready").strip().lower()
        cand = body.get("candidate") or None
        vol_raw = body.get("monthly_volume")
        vol = int(vol_raw) if (vol_raw is not None and str(vol_raw).isdigit()) else state.config.monthly_request_volume

        ws_cfg = state.config.workflow_split
        if body.get("min_samples") is not None:
            ws_cfg.min_samples = max(1, min(1000, int(body["min_samples"])))
        if body.get("min_parity_pct") is not None:
            ws_cfg.min_parity_pct = max(50.0, min(100.0, float(body["min_parity_pct"])))
        if body.get("shadow_sample_rate") is not None:
            ws_cfg.shadow_sample_rate = max(0.0, min(1.0, float(body["shadow_sample_rate"])))
        if body.get("auto_revert") is not None:
            ws_cfg.auto_revert = bool(body["auto_revert"])

        now_iso = datetime.now(timezone.utc).isoformat()
        breakdown = state.store.get_workflow_breakdown(
            candidate_label=cand,
            monthly_volume=max(100, vol),
            split_config=ws_cfg,
        )
        target_cand = breakdown.get("active_candidate") or (
            state.config.candidates[0].label if state.config.candidates else None
        )

        if action == "offload_ready":
            if not target_cand:
                return web.json_response({"error": "No candidate available to offload workflows to."}, status=400)
            for wf in breakdown["workflows"]:
                if wf["eligible"] or wf["status"] == "offloaded":
                    ws_cfg.rules[wf["workflow_id"]] = WorkflowSplitRule(
                        workflow_id=wf["workflow_id"],
                        name=wf["name"],
                        candidate_label=target_cand,
                        enabled=True,
                        verified_parity_pct=float(wf["parity_pct"]),
                        verified_samples=int(wf["compared"]),
                        enabled_at=now_iso,
                        auto_reverted_at=None,
                        auto_revert_reason=None,
                    )
            ws_cfg.enabled = any(r.enabled for r in ws_cfg.rules.values())
        elif action == "toggle":
            wf_id = str(body.get("workflow_id") or "").strip()
            if not wf_id:
                return web.json_response({"error": "Missing 'workflow_id'"}, status=400)
            enable_flag = bool(body.get("enabled", True))
            wf_match = next((w for w in breakdown["workflows"] if w["workflow_id"] == wf_id), None)
            if enable_flag:
                if not target_cand:
                    return web.json_response({"error": "No candidate available."}, status=400)
                ws_cfg.rules[wf_id] = WorkflowSplitRule(
                    workflow_id=wf_id,
                    name=wf_match["name"] if wf_match else wf_id,
                    candidate_label=target_cand,
                    enabled=True,
                    verified_parity_pct=float(wf_match["parity_pct"]) if wf_match else 100.0,
                    verified_samples=int(wf_match["compared"]) if wf_match else 0,
                    enabled_at=now_iso,
                    auto_reverted_at=None,
                    auto_revert_reason=None,
                )
            else:
                if wf_id in ws_cfg.rules:
                    ws_cfg.rules[wf_id].enabled = False
                    ws_cfg.rules[wf_id].auto_reverted_at = None
                    ws_cfg.rules[wf_id].auto_revert_reason = None
            ws_cfg.enabled = any(r.enabled for r in ws_cfg.rules.values())
        elif action == "disable_all":
            ws_cfg.enabled = False
            for r in ws_cfg.rules.values():
                r.enabled = False
        else:
            return web.json_response({"error": f"Unknown action '{action}'"}, status=400)

        if state.config_path:
            save_shadow_config(state.config, state.config_path)
        state.notify_ui("summary")
        updated = state.store.get_workflow_breakdown(
            candidate_label=target_cand,
            monthly_volume=max(100, vol),
            split_config=ws_cfg,
        )
        return web.json_response({"ok": True, **updated})

    async def api_captures(request: web.Request) -> web.Response:
        cand = request.query.get("candidate") or None
        status_filter = request.query.get("status") or "all"
        failure_type = request.query.get("failure_type") or None
        workflow_id = request.query.get("workflow_id") or None
        q = request.query.get("q") or None
        limit = min(200, max(1, int(request.query.get("limit", "50"))))
        offset = max(0, int(request.query.get("offset", "0")))
        res = state.store.list_captures(
            candidate_label=cand,
            status_filter=status_filter,
            failure_type=failure_type,
            query=q,
            limit=limit,
            offset=offset,
            workflow_id=workflow_id,
        )
        for item in res["items"]:
            pos = state.queue_position(item["id"])
            item["queue_position"] = pos
            if pos is not None and item.get("diff_status") == "pending":
                item["failure_type"] = "running" if pos == 0 else f"queued ({pos} ahead)"
        return web.json_response(res)

    async def api_capture_detail(request: web.Request) -> web.Response:
        cid = request.match_info["capture_id"]
        detail = state.store.get_capture_detail(cid)
        if not detail:
            return web.json_response({"error": f"Capture '{cid}' not found"}, status=404)
        detail["queue_position"] = state.queue_position(cid)
        detail["queued_count"] = len(state._queued_captures)
        return web.json_response(detail)

    async def api_verdict(request: web.Request) -> web.Response:
        cid = request.match_info["capture_id"]
        body = await request.json()
        verdict = body.get("verdict")
        if verdict == "clear":
            verdict = None
        cand = body.get("candidate")
        note = body.get("note")
        try:
            updated = state.store.set_human_verdict(cid, cand, verdict, note)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        if not updated:
            return web.json_response({"error": "Capture or candidate not found"}, status=404)
        return web.json_response({"ok": True, "capture_id": cid, "verdict": verdict})

    async def api_sessions(request: web.Request) -> web.Response:
        route = request.query.get("route") or None
        limit = min(200, max(1, int(request.query.get("limit", "50"))))
        return web.json_response(
            {
                "sessions": state.store.list_sessions(limit=limit, route=route),
                "summary": state.store.get_session_summary(),
            }
        )

    async def api_session_outcome(request: web.Request) -> web.Response:
        sid = request.match_info["session_id"]
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        outcome = body.get("outcome")
        if outcome == "clear":
            outcome = None
        if outcome not in {None, "pass", "fail"}:
            return web.json_response({"error": "outcome must be 'pass', 'fail', or 'clear'"}, status=400)
        updated = state.store.set_session_outcome(sid, outcome, body.get("note"))
        if not updated:
            return web.json_response({"error": f"Session '{sid}' not found"}, status=404)
        return web.json_response({"ok": True, "session_id": sid, "outcome": outcome})

    async def api_get_config(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "config": state.config.model_dump(mode="json"),
                "presets": PROVIDER_PRESETS,
                "pricing_catalog": {k: [v[0], v[1]] for k, v in MODEL_PRICING_PER_1M.items()},
                "cwd": str(Path.cwd().resolve()),
            }
        )

    async def api_test_connection(request: web.Request) -> web.Response:
        """Probe an endpoint's /v1/models reachability, model presence, and env-var availability (no secrets returned)."""
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "Request body must be a JSON object"}, status=400)

        base_url = str(body.get("base_url") or "").strip()
        model = str(body.get("model") or "").strip()
        api_key_env = str(body.get("api_key_env") or "").strip()
        if not base_url:
            return web.json_response({"ok": False, "error": "base_url is required"}, status=400)
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return web.json_response({"ok": False, "error": "base_url must be a valid http(s) URL"}, status=400)

        env_err = _validate_api_key_env_name(api_key_env)
        if env_err:
            return web.json_response({"ok": False, "error": env_err}, status=400)

        env_var_set = bool(os.environ.get(api_key_env)) if api_key_env else True
        is_local = is_private_or_local_url(base_url)
        is_anth = is_anthropic_endpoint(base_url)
        v1_url = normalize_v1_url(base_url)
        headers: Dict[str, str] = openrouter_extra_headers(base_url)
        api_key = os.environ.get(api_key_env) if api_key_env else None
        if is_anth:
            headers["anthropic-version"] = ANTHROPIC_DEFAULT_VERSION
            if api_key:
                headers["x-api-key"] = api_key
            probe_url = f"{base_url.rstrip('/')}/v1/models" if not base_url.rstrip("/").endswith("/v1") else f"{base_url.rstrip('/')}/models"
        else:
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            probe_url = f"{v1_url}/models"

        models_found: List[str] = []
        reachable = False
        http_status: Optional[int] = None
        err_msg: Optional[str] = None
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(6.0, connect=3.0)) as client:
                resp = await client.get(probe_url, headers=headers)
                http_status = resp.status_code
                if resp.status_code == 200:
                    reachable = True
                    try:
                        payload = resp.json()
                        data_items = payload.get("data") or []
                        models_found = [str(it["id"]) for it in data_items if isinstance(it, dict) and "id" in it][:50]
                    except Exception:
                        models_found = []
                elif resp.status_code in {401, 403}:
                    err_msg = f"Authentication failed (HTTP {resp.status_code}) — check {api_key_env or 'API key'}"
                else:
                    err_msg = f"Endpoint returned HTTP {resp.status_code}"
        except Exception as exc:
            err_msg = f"Connection failed: {type(exc).__name__}: {exc}"

        model_found: Optional[bool] = None
        if reachable and models_found and model:
            model_found = model in models_found

        rates, price_src = lookup_model_pricing(model, base_url)
        return web.json_response(
            {
                "ok": reachable and (env_var_set or is_local),
                "reachable": reachable,
                "http_status": http_status,
                "env_var": api_key_env or None,
                "env_var_set": env_var_set,
                "is_local": is_local,
                "models": models_found,
                "model_found": model_found,
                "pricing_source": price_src,
                "catalog_prices": list(rates) if rates is not None else None,
                "error": err_msg if err_msg else (None if (env_var_set or is_local) else f"Environment variable '{api_key_env}' is not set"),
            }
        )

    async def api_set_config(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "Config payload must be a JSON object"}, status=400)

        # Restrict api_key_env names set over HTTP to *_API_KEY to prevent arbitrary host env-var exfiltration
        primary_in = body.get("primary")
        if isinstance(primary_in, dict) and "api_key_env" in primary_in:
            err = _validate_api_key_env_name(str(primary_in.get("api_key_env") or ""))
            if err:
                return web.json_response({"error": err}, status=400)
        cands_in = body.get("candidates")
        if isinstance(cands_in, list):
            seen_labels: Dict[str, str] = {}
            for raw_c in cands_in:
                if not isinstance(raw_c, dict):
                    continue
                if "api_key_env" in raw_c:
                    err = _validate_api_key_env_name(str(raw_c.get("api_key_env") or ""))
                    if err:
                        return web.json_response({"error": err}, status=400)
                lbl = str(raw_c.get("label") or "").strip()
                if not lbl:
                    return web.json_response({"error": "Every candidate must have a non-empty label."}, status=400)
                lbl_key = lbl.lower()
                if lbl_key in seen_labels:
                    return web.json_response(
                        {"error": f"Duplicate candidate label '{lbl}' — each candidate must have a unique label."},
                        status=400,
                    )
                seen_labels[lbl_key] = lbl

        old_primary = state.config.primary
        old_cands = list(state.config.candidates)
        old_canary_weight = float(state.config.canary_weight or 0.0)
        old_by_label: Dict[str, EndpointTarget] = {c.label: c for c in old_cands}

        merged = state.config.model_dump(mode="json")
        # QA-74: Preserve omitted Primary fields (timeout_s, max_concurrency, max_queue, protocol, bridge)
        if isinstance(primary_in, dict):
            base_p = old_primary.model_dump(mode="json")
            clean_p = {k: v for k, v in primary_in.items() if k != "_orig_label"}
            merged["primary"] = {**base_p, **clean_p}

        # QA-74: Match candidates by identity (label / _orig_label), NEVER positional index, preserving omitted fields
        cand_prev_matches: List[Optional[EndpointTarget]] = []
        if isinstance(cands_in, list):
            merged_cands: List[Dict[str, Any]] = []
            for raw_c in cands_in:
                if not isinstance(raw_c, dict):
                    merged_cands.append(raw_c)
                    cand_prev_matches.append(None)
                    continue
                orig_lbl = str(raw_c.get("_orig_label") or "").strip()
                new_lbl = str(raw_c.get("label") or "").strip()
                prev = old_by_label.get(orig_lbl) if orig_lbl else old_by_label.get(new_lbl)
                clean_c = {k: v for k, v in raw_c.items() if k != "_orig_label"}
                if prev is not None:
                    prev_dump = prev.model_dump(mode="json")
                    # Preserve bridge ONLY when the same candidate keeps the same (base_url, model)
                    same_endpoint = (
                        normalize_v1_url(str(clean_c.get("base_url") or prev.base_url)) == normalize_v1_url(prev.base_url)
                        and str(clean_c.get("model") or prev.model) == prev.model
                    )
                    if "bridge" not in clean_c and not same_endpoint:
                        prev_dump["bridge"] = None
                    merged_cands.append({**prev_dump, **clean_c})
                else:
                    merged_cands.append(clean_c)
                cand_prev_matches.append(prev)
            merged["candidates"] = merged_cands

        for key in (
            "sample_rate",
            "shadow_every_n",
            "candidate_timeout_s",
            "latency_ratio_warn",
            "latency_slo_ms",
            "fail_on_latency",
            "strict_json_values",
            "canary_weight",
            "canary_sticky_sessions",
            "canary_comparison_sample_rate",
            "canary_fallback_to_primary",
            "circuit_breaker_failures",
            "circuit_breaker_cooldown_s",
            "max_daily_spend_usd",
            "use_cache",
            "auto_prompt_cache",
            "loop_guard_max_identical",
            "primary_cache_ttl_s",
            "offload_auxiliary",
            "quota_fallback_to_candidate",
            "redact_pii",
            "monthly_request_volume",
        ):
            if key in body:
                merged[key] = body[key]
        try:
            new_cfg = ShadowConfig.model_validate(merged)
        except ValidationError as exc:
            return web.json_response({"error": f"Invalid configuration: {exc.errors()[0]['msg']}"}, status=400)

        # Preserve in-memory session API keys by identity (never saved to YAML/SQLite)
        if isinstance(primary_in, dict) and primary_in.get("api_key"):
            new_cfg.primary.api_key = str(primary_in["api_key"])
        elif old_primary.api_key and (
            normalize_v1_url(new_cfg.primary.base_url) == normalize_v1_url(old_primary.base_url)
        ):
            new_cfg.primary.api_key = old_primary.api_key

        if isinstance(cands_in, list):
            for idx, raw_c in enumerate(cands_in):
                if idx < len(new_cfg.candidates) and isinstance(raw_c, dict):
                    prev = cand_prev_matches[idx] if idx < len(cand_prev_matches) else None
                    if raw_c.get("api_key"):
                        new_cfg.candidates[idx].api_key = str(raw_c["api_key"])
                    elif prev is not None and prev.api_key and (
                        normalize_v1_url(new_cfg.candidates[idx].base_url) == normalize_v1_url(prev.base_url)
                    ):
                        new_cfg.candidates[idx].api_key = prev.api_key

        # QA-74: If live canary traffic was active and Candidate #1 was removed (or replaced without an explicit single-model override),
        # reset canary_weight to 0.0 so an untested candidate never silently inherits live production traffic!
        canary_reset_reason: Optional[str] = None
        if old_canary_weight > 0.0 and new_cfg.canary_weight > 0.0 and old_cands:
            old_c0 = old_cands[0]
            new_c0 = new_cfg.candidates[0] if new_cfg.candidates else None
            live_changed = new_c0 is None or (
                old_c0.label != new_c0.label
                or normalize_v1_url(old_c0.base_url) != normalize_v1_url(new_c0.base_url)
                or old_c0.model != new_c0.model
            )
            old_non_canary_labels = {c.label for c in old_cands[1:]}
            promoted_other = new_c0 is not None and new_c0.label in old_non_canary_labels
            removed_from_multi = len(old_cands) >= 2 and all(c.label != old_c0.label for c in new_cfg.candidates)
            canary_omitted = "canary_weight" not in body
            if live_changed and (new_c0 is None or promoted_other or removed_from_multi or canary_omitted):
                new_cfg.canary_weight = 0.0
                repl = f"'{new_c0.label}'" if new_c0 is not None else "no candidate"
                canary_reset_reason = (
                    f"Canary Live Split reset to 0% for safety because live candidate '{old_c0.label}' "
                    f"was removed or replaced by {repl}."
                )

        state.config = new_cfg
        state.circuit_breaker.reset()
        if body.get("save_yaml") and state.config_path:
            save_shadow_config(new_cfg, state.config_path)
        state.notify_ui("config")
        resp_payload: Dict[str, Any] = {"ok": True, "config": new_cfg.model_dump(mode="json")}
        if canary_reset_reason:
            resp_payload["canary_reset"] = True
            resp_payload["canary_reset_reason"] = canary_reset_reason
        return web.json_response(resp_payload)

    async def api_discover(_request: web.Request) -> web.Response:
        found = await discover_local_servers()
        return web.json_response({"servers": found, "presets": PROVIDER_PRESETS})

    async def api_playground(request: web.Request) -> web.Response:
        body = await request.json()
        prompt = str(body.get("prompt") or "").strip()
        system_prompt = str(body.get("system") or "").strip()
        if not prompt:
            return web.json_response({"error": "prompt is required"}, status=400)

        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        temperature = float(body.get("temperature", 0.0))

        cfg = state.config
        p_res = await call_candidate_once(
            target=cfg.primary,
            messages=messages,
            store=state.store,
            temperature=temperature,
            use_cache=False,
            max_daily_spend_usd=1e9,  # Primary playground test explicitly triggered by user
        )
        if not p_res["ok"]:
            return web.json_response({"error": f"Primary call failed: {p_res['error']}"}, status=502)

        cid = state.store.insert_capture(
            session_tag="playground",
            primary_label=cfg.primary.label,
            primary_url=normalize_v1_url(cfg.primary.base_url),
            primary_model=cfg.primary.model,
            messages=redact_payload(messages) if cfg.redact_pii else messages,
            temperature=temperature,
            primary_content=redact_payload(p_res["content"]) if cfg.redact_pii else p_res["content"],
            primary_tool_calls=redact_payload(p_res["tool_calls"]) if cfg.redact_pii else p_res["tool_calls"],
            primary_ttft_ms=p_res["ttft_ms"],
            primary_e2e_ms=p_res["e2e_ms"],
            primary_prompt_tokens=p_res["prompt_tokens"],
            primary_completion_tokens=p_res["completion_tokens"],
            primary_cost_usd=p_res["cost_usd"],
            streamed=False,
        )
        await mirror_capture_to_candidates(
            store=state.store,
            config=cfg,
            capture_id=cid,
            messages=messages,
            primary_content=p_res["content"],
            primary_tool_calls=p_res["tool_calls"],
            primary_e2e_ms=p_res["e2e_ms"],
            temperature=temperature,
        )
        return web.json_response({"ok": True, "capture_id": cid, "detail": state.store.get_capture_detail(cid)})

    async def api_upload(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON request body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "Upload payload must be a JSON object"}, status=400)
        filename = str(body.get("filename") or "upload.jsonl")
        content = str(body.get("content") or "")
        run_replay = bool(body.get("run_replay", True))
        rows, warnings = parse_uploaded_logs_with_errors(content, filename=filename)
        if not rows:
            detail = "; ".join(warnings[:3]) if warnings else "No valid rows found in uploaded file (expected JSONL with 'messages'/'prompt' or CSV with 'prompt' column)."
            return web.json_response({"error": detail, "warnings": warnings[:10]}, status=400)

        def _begin_replay_queue(cids: List[str]) -> None:
            for qid in cids:
                if qid not in state._queued_captures:
                    state._queued_captures.append(qid)
                state.store.enqueue_shadow(qid)
            state.notify_ui("queue")

        def _finish_replay_item(_done: int, _total: int, qid: str, _outcome: Dict[str, Any]) -> None:
            try:
                state._queued_captures.remove(qid)
            except ValueError:
                pass
            state.store.dequeue_shadow(qid)
            state.notify_ui("queue")

        inserted_ids: List[str] = []
        for row in rows:
            p_tok = int(row.get("primary_prompt_tokens") or 0)
            c_tok = int(row.get("primary_completion_tokens") or 0)
            if row.get("primary_cost_usd") is not None:
                p_cost = float(row["primary_cost_usd"])
            elif p_tok > 0 or c_tok > 0:
                p_cost = estimate_cost_usd(row["primary_model"], "https://api.openai.com/v1", p_tok, c_tok)
            else:
                p_cost = 0.0
            cid = state.store.insert_capture(
                capture_id=row.get("id"),
                session_tag="upload",
                session_id=row.get("session_id"),
                primary_label=row["primary_model"],
                primary_url="uploaded://logs",
                primary_model=row["primary_model"],
                messages=redact_payload(row["messages"]) if state.config.redact_pii else row["messages"],
                tools=row.get("tools"),
                temperature=row.get("temperature"),
                extra_params=row.get("extra_params"),
                primary_content=redact_payload(row["expected_content"]) if state.config.redact_pii else row["expected_content"],
                primary_tool_calls=(
                    redact_payload(row.get("expected_tool_calls"))
                    if state.config.redact_pii
                    else row.get("expected_tool_calls")
                ),
                primary_e2e_ms=row.get("primary_e2e_ms"),
                primary_prompt_tokens=p_tok,
                primary_completion_tokens=c_tok,
                primary_cost_usd=p_cost,
            )
            inserted_ids.append(cid)

        replay_res = None
        if run_replay and state.config.candidates:
            tracked_ids: List[str] = []
            try:
                def _track_start(cids: List[str]) -> None:
                    tracked_ids.extend(cids)
                    _begin_replay_queue(cids)

                replay_res = await replay_captures(
                    store=state.store,
                    config=state.config,
                    candidate=state.config.candidates[0],
                    capture_ids=inserted_ids,
                    on_start=_track_start,
                    on_progress=_finish_replay_item,
                    circuit_breaker=state.circuit_breaker,
                )
            finally:
                for qid in tracked_ids:
                    if qid in state._queued_captures:
                        try:
                            state._queued_captures.remove(qid)
                        except ValueError:
                            pass
                    state.store.dequeue_shadow(qid)
                state.notify_ui("queue")
        return web.json_response(
            {
                "ok": True,
                "imported": len(inserted_ids),
                "skipped": len(warnings),
                "warnings": warnings[:10],
                "replay": replay_res,
            }
        )

    async def api_replay(request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else {}
        is_self_baseline = bool(body.get("self_baseline", False))
        only_diverged = False if is_self_baseline else bool(body.get("only_diverged", False))
        limit = body.get("limit")
        if is_self_baseline:
            from quantserve.shadow.store import SELF_BASELINE_LABEL

            cand = state.config.primary.model_copy(update={"label": SELF_BASELINE_LABEL})
        elif body.get("candidate_url") and body.get("candidate_model"):
            cand = EndpointTarget(
                label=str(body.get("candidate_label") or body["candidate_model"]),
                base_url=str(body["candidate_url"]),
                model=str(body["candidate_model"]),
                api_key=body.get("api_key"),
            )
        elif body.get("candidate") or body.get("candidate_label"):
            want_lbl = str(body.get("candidate") or body.get("candidate_label")).strip()
            matched_cand = next((c for c in state.config.candidates if c.label == want_lbl), None)
            if matched_cand is None:
                return web.json_response({"error": f"Configured candidate '{want_lbl}' not found"}, status=404)
            cand = matched_cand
        elif state.config.candidates:
            cand = state.config.candidates[0]
        else:
            return web.json_response({"error": "No candidate configured"}, status=400)

        raw_capture_ids = body.get("capture_ids")
        capture_ids_arg = (
            [str(x) for x in raw_capture_ids if str(x).strip()]
            if isinstance(raw_capture_ids, list) and raw_capture_ids
            else None
        )

        use_cache_arg = False if is_self_baseline else body.get("use_cache")
        if body.get("no_cache"):
            use_cache_arg = False

        tracked_ids: List[str] = []

        def _track_start(cids: List[str]) -> None:
            tracked_ids.extend(cids)
            for qid in cids:
                if qid not in state._queued_captures:
                    state._queued_captures.append(qid)
                state.store.enqueue_shadow(qid)
            state.notify_ui("queue")

        def _track_done(_done: int, _total: int, qid: str, _outcome: Dict[str, Any]) -> None:
            try:
                state._queued_captures.remove(qid)
            except ValueError:
                pass
            state.store.dequeue_shadow(qid)
            state.notify_ui("queue")

        try:
            res = await replay_captures(
                store=state.store,
                config=state.config,
                candidate=cand,
                only_diverged=only_diverged,
                source_candidate_label=body.get("source_candidate"),
                limit=int(limit) if limit else None,
                use_cache=use_cache_arg,
                on_start=_track_start,
                on_progress=_track_done,
                circuit_breaker=state.circuit_breaker,
                capture_ids=capture_ids_arg,
            )
        finally:
            for qid in tracked_ids:
                if qid in state._queued_captures:
                    try:
                        state._queued_captures.remove(qid)
                    except ValueError:
                        pass
                state.store.dequeue_shadow(qid)
            state.notify_ui("queue")
        return web.json_response({"ok": True, **res})

    async def api_baseline(request: web.Request) -> web.Response:
        """Run an A/A self-consistency baseline (Primary vs Primary) bypassing cache (QA-47)."""
        body = await request.json() if request.can_read_body else {}
        from quantserve.shadow.store import SELF_BASELINE_LABEL

        cand = state.config.primary.model_copy(update={"label": SELF_BASELINE_LABEL})
        limit = body.get("limit")
        tracked_ids: List[str] = []

        def _track_start(cids: List[str]) -> None:
            tracked_ids.extend(cids)
            for qid in cids:
                if qid not in state._queued_captures:
                    state._queued_captures.append(qid)
                state.store.enqueue_shadow(qid)
            state.notify_ui("queue")

        def _track_done(_done: int, _total: int, qid: str, _outcome: Dict[str, Any]) -> None:
            try:
                state._queued_captures.remove(qid)
            except ValueError:
                pass
            state.store.dequeue_shadow(qid)
            state.notify_ui("queue")

        try:
            res = await replay_captures(
                store=state.store,
                config=state.config,
                candidate=cand,
                only_diverged=False,
                limit=int(limit) if limit else None,
                use_cache=False,
                on_start=_track_start,
                on_progress=_track_done,
                circuit_breaker=state.circuit_breaker,
            )
        finally:
            for qid in tracked_ids:
                if qid in state._queued_captures:
                    try:
                        state._queued_captures.remove(qid)
                    except ValueError:
                        pass
                state.store.dequeue_shadow(qid)
            state.notify_ui("queue")
        return web.json_response({"ok": True, **res})

    async def api_judge(request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else {}
        judge_target = None
        if body.get("judge_url") and body.get("judge_model"):
            judge_target = EndpointTarget(
                label=str(body["judge_model"]),
                base_url=str(body["judge_url"]),
                model=str(body["judge_model"]),
                api_key=body.get("api_key"),
            )
        res = await run_judge_on_ambiguous(
            store=state.store,
            config=state.config,
            judge_target=judge_target,
            candidate_label=body.get("candidate") or None,
            max_similarity=float(body.get("max_similarity", 0.85)),
            limit=min(50, max(1, int(body.get("limit", 25)))),
        )
        return web.json_response({"ok": True, **res})

    async def api_bridge_prove(request: web.Request) -> web.Response:
        try:
            body = await request.json() if request.can_read_body else {}
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "Payload must be a JSON object"}, status=400)
        cand_label = body.get("candidate") or None
        offline_only = bool(body.get("offline", False))
        limit = min(100, max(1, int(body.get("limit", 50))))
        custom_profile: Optional[BridgeProfile] = None
        if isinstance(body.get("profile"), dict):
            try:
                custom_profile = BridgeProfile.model_validate(body["profile"])
            except ValidationError as exc:
                return web.json_response({"error": f"Invalid bridge profile: {exc.errors()[0]['msg']}"}, status=400)
        res = await prove_bridge_profile(
            store=state.store,
            config=state.config,
            candidate_label=cand_label,
            profile=custom_profile,
            offline_only=offline_only,
            limit=limit,
        )
        return web.json_response({"ok": True, **res})

    async def api_bridge_apply(request: web.Request) -> web.Response:
        try:
            body = await request.json() if request.can_read_body else {}
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "Payload must be a JSON object"}, status=400)
        cand_label = body.get("candidate") or None
        enabled = bool(body.get("enabled", True))
        if not state.config.candidates:
            return web.json_response({"error": "No candidate configured"}, status=400)
        target_cand = next((c for c in state.config.candidates if c.label == cand_label), None) or state.config.candidates[0]

        if isinstance(body.get("profile"), dict):
            try:
                profile = BridgeProfile.model_validate({**body["profile"], "enabled": enabled})
            except ValidationError as exc:
                return web.json_response({"error": f"Invalid bridge profile: {exc.errors()[0]['msg']}"}, status=400)
        elif enabled:
            synth = synthesize_bridge_profile(state.store, candidate_label=cand_label or target_cand.label)
            profile = synth["profile"].model_copy(update={"enabled": True})
        else:
            existing = target_cand.bridge or BridgeProfile(enabled=False)
            profile = existing.model_copy(update={"enabled": False})

        target_cand.bridge = profile
        saved_path = None
        if body.get("save_yaml", True) and state.config_path:
            saved_path = str(save_shadow_config(state.config, state.config_path))
        state.notify_ui("config")
        return web.json_response(
            {
                "ok": True,
                "candidate": target_cand.label,
                "enabled": profile.is_active(),
                "bridge": profile.model_dump(mode="json"),
                "saved_yaml": saved_path,
            }
        )

    async def api_fs_browse(request: web.Request) -> web.Response:
        """Safe local directory browser for the Studio folder picker (blocks OS/credential roots)."""
        raw_path = request.query.get("path") or None
        try:
            listing = await asyncio.to_thread(browse_local_directory, raw_path)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"ok": True, **listing})

    async def api_scan_recent_sessions(request: web.Request) -> web.Response:
        """List recent local Claude Code & Codex sessions for 1-click $0 Primary testing."""
        limit = min(20, max(1, int(request.query.get("limit", "8"))))
        sessions = await asyncio.to_thread(discover_recent_agent_sessions, limit=limit)
        state._recent_sessions_cache = {s["id"]: s for s in sessions}
        public_sessions = []
        for s in sessions:
            pub = {k: v for k, v in s.items() if k != "path"}
            # QA-72: Rough candidate replay cost estimate for recent session (based on file size & max_rows cap)
            est_in = min(int(s.get("size_bytes") or 0) // 4, 250_000)
            est_out = max(500, est_in // 12)
            cand_usd = 0.0
            has_unknown_cloud = False
            for c in state.config.candidates:
                rates, src = lookup_model_pricing(c.model, c.base_url, c.input_price_per_1m, c.output_price_per_1m)
                if rates is not None:
                    cand_usd += estimate_cost_usd(c.model, c.base_url, est_in, est_out, c.input_price_per_1m, c.output_price_per_1m)
                elif src == "unknown":
                    has_unknown_cloud = True
            pub["est_candidate_cost_usd"] = round(cand_usd, 4)
            pub["candidate_pricing_unknown"] = has_unknown_cloud
            public_sessions.append(pub)
        return web.json_response(
            {
                "ok": True,
                "sessions": public_sessions,
                "candidates": [
                    {"label": c.label, "model": c.model, "base_url": c.base_url}
                    for c in state.config.candidates
                ],
            }
        )

    async def api_scan_import_session(request: web.Request) -> web.Response:
        """Import a server-discovered Claude Code or Codex session at $0 Primary cost and compare candidates."""
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "Payload must be a JSON object"}, status=400)

        sid = str(body.get("session_id") or "").strip()
        if not sid:
            return web.json_response({"error": "session_id is required"}, status=400)
        if sid not in state._recent_sessions_cache:
            refreshed = await asyncio.to_thread(discover_recent_agent_sessions, limit=20)
            state._recent_sessions_cache = {s["id"]: s for s in refreshed}
        sess = state._recent_sessions_cache.get(sid)
        if sess is None:
            return web.json_response({"error": f"Recent session '{sid}' not found; refresh recent sessions first."}, status=404)

        max_rows = max(0, int(body.get("max_rows_per_trace", 25)))
        cand_labels = body.get("candidate_labels")
        if cand_labels is not None and not isinstance(cand_labels, list):
            return web.json_response({"error": "candidate_labels must be a list"}, status=400)

        tr = DiscoveredTrace(
            id=sess["id"],
            path=sess["path"],
            rel_path=sess["rel_path"],
            source=sess["source"],
            format=sess["source"],
            row_count=0,
            size_bytes=int(sess.get("size_bytes") or 0),
            estimated_prompt_tokens=0,
            estimated_completion_tokens=0,
            has_tools=True,
            models=[],
            preview=str(sess.get("preview") or ""),
            modified_at=str(sess.get("modified_at") or ""),
        )
        synthetic_scan = {
            "scan_id": f"sess_{sid}",
            "repo_root": sess.get("cwd") or sess["project_name"],
            "repo_name": sess["project_name"],
            "traces": [tr],
            "tasks": [],
        }
        tracked_ids: List[str] = []

        def _track_start(cids: List[str]) -> None:
            for qid in cids:
                if qid not in tracked_ids:
                    tracked_ids.append(qid)
                if qid not in state._queued_captures:
                    state._queued_captures.append(qid)
                state.store.enqueue_shadow(qid)
            state.notify_ui("queue")

        def _track_done(_done: int, _total: int, qid: str, _outcome: Dict[str, Any]) -> None:
            try:
                state._queued_captures.remove(qid)
            except ValueError:
                pass
            state.store.dequeue_shadow(qid)
            state.notify_ui("queue")

        try:
            res = await run_codebase_scan_comparison(
                store=state.store,
                config=state.config,
                scan_result=synthetic_scan,
                trace_ids=[tr.id],
                task_ids=[],
                candidate_labels=[str(x) for x in cand_labels] if cand_labels is not None else None,
                max_rows_per_trace=max_rows,
                include_self_baseline=bool(body.get("include_self_baseline", False)),
                circuit_breaker=state.circuit_breaker,
                on_start=_track_start,
                on_progress=_track_done,
            )
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        finally:
            for qid in tracked_ids:
                if qid in state._queued_captures:
                    try:
                        state._queued_captures.remove(qid)
                    except ValueError:
                        pass
                state.store.dequeue_shadow(qid)
            state.notify_ui("summary")

        return web.json_response(res)

    async def api_scan(request: web.Request) -> web.Response:
        """Read-only Codebase Auto-Scan: supports local paths AND public GitHub/Git URLs ($0 LLM calls)."""
        try:
            body = await request.json() if request.can_read_body else {}
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "Scan payload must be a JSON object"}, status=400)

        raw_repo_url = str(body.get("repo_url") or "").strip()
        raw_ref = str(body.get("ref") or "").strip() or None
        raw_path = str(body.get("path") or "").strip()
        if not raw_repo_url and raw_path and is_repo_url_like(raw_path):
            raw_repo_url = raw_path
            raw_path = ""

        include_traces = bool(body.get("include_traces", True))
        include_agent_sessions = bool(body.get("include_agent_sessions", True))
        include_code = bool(body.get("include_code", True))
        max_files = min(60, max(1, int(body.get("max_files", 24))))
        max_git_commits = min(20, max(0, int(body.get("max_git_commits", 6))))
        max_rows_per_trace = max(0, int(body.get("max_rows_per_trace", 25)))

        remote_meta: Dict[str, Any] = {"source_type": "local"}
        try:
            if raw_repo_url:
                cloned_dir, remote_meta = await asyncio.to_thread(
                    clone_or_update_repo_url,
                    raw_repo_url,
                    ref=raw_ref,
                )
                target_path: str | Path = cloned_dir
                # Remote clones do not match local Claude/Codex session cwds
                include_agent_sessions = False
            else:
                target_path = raw_path or str(Path.cwd().resolve())

            scan_res = await asyncio.to_thread(
                scan_codebase,
                target_path,
                primary=state.config.primary,
                candidates=state.config.candidates,
                include_traces=include_traces,
                include_agent_sessions=include_agent_sessions,
                include_code=include_code,
                max_files=max_files,
                max_git_commits=max_git_commits,
                max_rows_per_trace=max_rows_per_trace or None,
            )
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"error": f"Codebase scan failed: {exc}"}, status=500)

        if remote_meta.get("source_type") == "remote_url" and int(scan_res.get("scanned_files_count") or 0) == 0:
            return web.json_response(
                {"error": f"Cloned {remote_meta.get('repo_slug') or 'repository'} but found 0 scannable files."},
                status=400,
            )
        if remote_meta.get("repo_slug"):
            scan_res["repo_name"] = remote_meta["repo_slug"]

        scan_id = str(scan_res["scan_id"])
        state._scan_cache[scan_id] = scan_res
        while len(state._scan_cache) > 8:
            oldest_key = next(iter(state._scan_cache))
            state._scan_cache.pop(oldest_key, None)

        payload = serialize_scan_result(
            scan_res,
            primary=state.config.primary,
            candidates=state.config.candidates,
        )
        return web.json_response({"ok": True, "default_cwd": str(Path.cwd().resolve()), **remote_meta, **payload})

    async def api_scan_run(request: web.Request) -> web.Response:
        """Import selected Mode 1 traces ($0 Primary) and/or run Mode 2 full-scale repo tasks across 1+ candidates."""
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "Scan run payload must be a JSON object"}, status=400)

        scan_id = str(body.get("scan_id") or "").strip()
        scan_res = state._scan_cache.get(scan_id) if scan_id else None
        if scan_res is None:
            raw_path = str(body.get("repo_path") or body.get("path") or "").strip()
            if not raw_path:
                return web.json_response({"error": "scan_id (or repo_path) is required"}, status=400)
            try:
                scan_res = await asyncio.to_thread(
                    scan_codebase,
                    raw_path,
                    primary=state.config.primary,
                    candidates=state.config.candidates,
                    include_traces=bool(body.get("include_traces", True)),
                    include_agent_sessions=bool(body.get("include_agent_sessions", True)),
                    include_code=bool(body.get("include_code", True)),
                    max_files=min(60, max(1, int(body.get("max_files", 24)))),
                    max_git_commits=min(20, max(0, int(body.get("max_git_commits", 6)))),
                )
            except ValueError as exc:
                return web.json_response({"error": str(exc)}, status=400)

        trace_ids = body.get("trace_ids")
        task_ids = body.get("task_ids")
        if trace_ids is not None and not isinstance(trace_ids, list):
            return web.json_response({"error": "trace_ids must be a list of trace IDs"}, status=400)
        if task_ids is not None and not isinstance(task_ids, list):
            return web.json_response({"error": "task_ids must be a list of task IDs"}, status=400)

        candidate_labels = body.get("candidate_labels")
        if candidate_labels is not None and not isinstance(candidate_labels, list):
            return web.json_response({"error": "candidate_labels must be a list"}, status=400)

        extra_candidates: List[EndpointTarget] = []
        raw_extra = body.get("ad_hoc_candidates") or []
        if isinstance(raw_extra, list):
            for item in raw_extra[:8]:
                if not isinstance(item, dict):
                    continue
                b_url = str(item.get("base_url") or "").strip()
                mdl = str(item.get("model") or "").strip()
                if not b_url or not mdl:
                    continue
                parsed = urlparse(b_url)
                if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                    return web.json_response({"error": f"Invalid candidate base_url: {b_url}"}, status=400)
                env_name = str(item.get("api_key_env") or "").strip()
                env_err = _validate_api_key_env_name(env_name)
                if env_err:
                    return web.json_response({"error": env_err}, status=400)
                extra_candidates.append(
                    EndpointTarget(
                        label=str(item.get("label") or mdl).strip(),
                        base_url=b_url,
                        model=mdl,
                        api_key_env=env_name,
                        api_key=item.get("api_key"),
                    )
                )

        max_rows_per_trace = max(0, int(body.get("max_rows_per_trace", 25)))
        include_self_baseline = bool(body.get("include_self_baseline", False))
        use_cache = body.get("use_cache")

        tracked_ids: List[str] = []

        def _track_start(cids: List[str]) -> None:
            for qid in cids:
                if qid not in tracked_ids:
                    tracked_ids.append(qid)
                if qid not in state._queued_captures:
                    state._queued_captures.append(qid)
                state.store.enqueue_shadow(qid)
            state.notify_ui("queue")

        def _track_done(_done: int, _total: int, qid: str, _outcome: Dict[str, Any]) -> None:
            try:
                state._queued_captures.remove(qid)
            except ValueError:
                pass
            state.store.dequeue_shadow(qid)
            state.notify_ui("queue")

        try:
            res = await run_codebase_scan_comparison(
                store=state.store,
                config=state.config,
                scan_result=scan_res,
                trace_ids=[str(x) for x in trace_ids] if trace_ids is not None else [],
                task_ids=[str(x) for x in task_ids] if task_ids is not None else [],
                candidate_labels=[str(x) for x in candidate_labels] if candidate_labels is not None else None,
                extra_candidates=extra_candidates,
                max_rows_per_trace=max_rows_per_trace,
                include_self_baseline=include_self_baseline,
                use_cache=use_cache,
                circuit_breaker=state.circuit_breaker,
                on_start=_track_start,
                on_progress=_track_done,
            )
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        finally:
            for qid in tracked_ids:
                if qid in state._queued_captures:
                    try:
                        state._queued_captures.remove(qid)
                    except ValueError:
                        pass
                state.store.dequeue_shadow(qid)
            state.notify_ui("summary")

        return web.json_response(res)

    async def api_demo(_request: web.Request) -> web.Response:
        info = load_demo_dataset(state.store)
        return web.json_response({"ok": True, **info})

    async def api_clear(request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else {}
        deleted = state.store.clear_captures(session_tag=body.get("session_tag"))
        return web.json_response({"ok": True, "deleted": deleted})

    async def api_export_jsonl(request: web.Request) -> web.Response:
        only_div = request.query.get("only_diverged", "").lower() in {"1", "true", "yes"}
        data = state.store.export_jsonl(only_diverged=only_div)
        return web.Response(
            text=data,
            content_type="application/x-ndjson",
            headers={"Content-Disposition": 'attachment; filename="quantserve-golden.jsonl"'},
        )

    async def api_export_markdown(request: web.Request) -> web.Response:
        cand = request.query.get("candidate") or None
        vol = int(request.query.get("monthly_volume", str(state.config.monthly_request_volume)))
        summary = state.store.get_summary(candidate_label=cand, monthly_volume=vol)
        md = _render_shadow_markdown(summary, state.config.primary.label)
        return web.Response(
            text=md,
            content_type="text/markdown",
            headers={"Content-Disposition": 'attachment; filename="quantserve-migration-report.md"'},
        )

    # =========================================================================
    # 3. Bundled Zero-Build Local Web UI (/)
    # =========================================================================
    async def handle_index(_request: web.Request) -> web.Response:
        html_file = WEB_DIR / "index.html"
        return web.Response(
            text=html_file.read_text(encoding="utf-8"),
            content_type="text/html",
            headers={"Cache-Control": "no-cache, no-store"},
        )

    _static_assets: Dict[str, tuple[Path, str]] = {
        "app.js": (WEB_DIR / "app.js", "application/javascript"),
        "styles.css": (WEB_DIR / "styles.css", "text/css"),
    }

    async def handle_static(request: web.Request) -> web.Response:
        name = request.match_info["filename"]
        entry = _static_assets.get(name)
        if entry is None:
            raise web.HTTPNotFound()
        target, ctype = entry
        if not target.is_file():
            raise web.HTTPNotFound()
        return web.Response(
            text=target.read_text(encoding="utf-8"),
            content_type=ctype,
            headers={"Cache-Control": "no-cache, no-store"},
        )

    app.router.add_get("/", handle_index)
    app.router.add_get("/static/{filename}", handle_static)

    app.router.add_get("/v1/models", handle_v1_models)
    app.router.add_post("/v1/chat/completions", handle_v1_chat_completions)
    app.router.add_post("/v1/messages", handle_v1_messages)
    app.router.add_post("/v1/messages/count_tokens", handle_v1_messages_count_tokens)

    app.router.add_get("/api/health", api_health)
    app.router.add_get("/api/events", api_events)
    app.router.add_get("/api/summary", api_summary)
    app.router.add_get("/api/leaderboard", api_leaderboard)
    app.router.add_get("/api/captures", api_captures)
    app.router.add_get("/api/captures/{capture_id}", api_capture_detail)
    app.router.add_post("/api/captures/{capture_id}/verdict", api_verdict)
    app.router.add_get("/api/sessions", api_sessions)
    app.router.add_post("/api/sessions/{session_id}/outcome", api_session_outcome)
    app.router.add_get("/api/workflows", api_workflows)
    app.router.add_post("/api/workflows/split", api_workflow_split)
    app.router.add_get("/api/config", api_get_config)
    app.router.add_post("/api/config", api_set_config)
    app.router.add_post("/api/test-connection", api_test_connection)
    app.router.add_get("/api/discover", api_discover)
    app.router.add_post("/api/playground", api_playground)
    app.router.add_post("/api/upload", api_upload)
    app.router.add_get("/api/fs/browse", api_fs_browse)
    app.router.add_get("/api/scan/recent-sessions", api_scan_recent_sessions)
    app.router.add_post("/api/scan/import-session", api_scan_import_session)
    app.router.add_post("/api/scan", api_scan)
    app.router.add_post("/api/scan/run", api_scan_run)
    app.router.add_post("/api/replay", api_replay)
    app.router.add_post("/api/baseline", api_baseline)
    app.router.add_post("/api/judge", api_judge)
    app.router.add_post("/api/bridge/prove", api_bridge_prove)
    app.router.add_post("/api/bridge/apply", api_bridge_apply)
    app.router.add_post("/api/demo", api_demo)
    app.router.add_post("/api/clear", api_clear)
    app.router.add_get("/api/export/jsonl", api_export_jsonl)
    app.router.add_get("/api/export/markdown", api_export_markdown)

    return app
