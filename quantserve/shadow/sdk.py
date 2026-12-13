"""1-line Python SDK wrapper: `client = shadow(OpenAI(), candidate=..., model=...)`."""
from __future__ import annotations

import asyncio
import random
import threading
import time
from typing import Any, Dict, List, Optional

from quantserve.shadow.config import (
    EndpointTarget,
    ShadowConfig,
    estimate_cost_usd,
    normalize_v1_url,
    redact_payload,
)
from quantserve.shadow.replay import mirror_capture_to_candidates
from quantserve.shadow.store import CaptureStore, extract_forwarded_request_params


def _extract_primary_fields(response: Any) -> tuple[str, List[Dict[str, Any]], int, int, str]:
    """Extract content, tool_calls, usage, and model from an OpenAI SDK response or dict."""
    if isinstance(response, dict):
        model = str(response.get("model") or "primary")
        choices = response.get("choices") or []
        msg = choices[0].get("message") if choices else {}
        content = str((msg or {}).get("content") or "")
        tool_calls = (msg or {}).get("tool_calls") or []
        usage = response.get("usage") or {}
        return content, list(tool_calls), int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0), model

    # OpenAI Pydantic response object
    model = str(getattr(response, "model", None) or "primary")
    choices = getattr(response, "choices", None) or []
    content = ""
    tool_calls: List[Dict[str, Any]] = []
    if choices:
        msg = getattr(choices[0], "message", None)
        if msg is not None:
            content = str(getattr(msg, "content", None) or "")
            raw_tc = getattr(msg, "tool_calls", None) or []
            for tc in raw_tc:
                if hasattr(tc, "model_dump"):
                    tool_calls.append(tc.model_dump())
                elif isinstance(tc, dict):
                    tool_calls.append(tc)
    usage = getattr(response, "usage", None)
    p_tok = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
    c_tok = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
    return content, tool_calls, p_tok, c_tok, model


class _ShadowCompletions:
    def __init__(self, inner: Any, wrapper: "ShadowClient"):
        self._inner = inner
        self._wrapper = wrapper

    def create(self, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        response = self._inner.create(*args, **kwargs)
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if kwargs.get("stream"):
            # Return streaming iterator transparently without buffering caller chunks
            return response

        messages = kwargs.get("messages") or []
        tools = kwargs.get("tools")
        temperature = kwargs.get("temperature")
        extra_params = extract_forwarded_request_params(kwargs)
        content, tool_calls, p_tok, c_tok, model_name = _extract_primary_fields(response)

        self._wrapper._record_and_mirror(
            model_name=model_name,
            messages=messages,
            tools=tools,
            temperature=temperature,
            primary_content=content,
            primary_tool_calls=tool_calls,
            primary_e2e_ms=e2e_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            extra_params=extra_params,
        )
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _ShadowChat:
    def __init__(self, inner: Any, wrapper: "ShadowClient"):
        self._inner = inner
        self.completions = _ShadowCompletions(inner.completions, wrapper)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class ShadowClient:
    """Drop-in wrapper around any OpenAI-compatible Python client with background shadow mirroring."""

    def __init__(
        self,
        client: Any,
        candidate: str,
        model: str,
        label: Optional[str] = None,
        api_key: Optional[str] = None,
        db_path: str = ".quantserve/captures.db",
        sample_rate: float = 1.0,
        max_daily_spend_usd: float = 2.0,
        redact_pii: bool = False,
        use_cache: bool = True,
    ):
        self._client = client
        self._store = CaptureStore(db_path)
        self._threads: List[threading.Thread] = []
        primary_url = str(getattr(client, "base_url", "https://api.openai.com/v1"))
        self._config = ShadowConfig(
            primary=EndpointTarget(label="SDK Primary", base_url=primary_url, model="primary"),
            candidates=[
                EndpointTarget(
                    label=label or model,
                    base_url=normalize_v1_url(candidate),
                    model=model,
                    api_key=api_key,
                )
            ],
            sample_rate=sample_rate,
            max_daily_spend_usd=max_daily_spend_usd,
            redact_pii=redact_pii,
            use_cache=use_cache,
            db_path=db_path,
        )
        self.chat = _ShadowChat(client.chat, self)

    def _record_and_mirror(
        self,
        model_name: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        temperature: Optional[float],
        primary_content: str,
        primary_tool_calls: List[Dict[str, Any]],
        primary_e2e_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> None:
        cfg = self._config
        p_url = normalize_v1_url(cfg.primary.base_url)
        p_cost = estimate_cost_usd(model_name, p_url, prompt_tokens, completion_tokens)
        cid = self._store.insert_capture(
            session_tag="sdk",
            primary_label=f"{model_name} (SDK)",
            primary_url=p_url,
            primary_model=model_name,
            messages=redact_payload(messages) if cfg.redact_pii else messages,
            tools=tools,
            temperature=temperature,
            primary_content=redact_payload(primary_content) if cfg.redact_pii else primary_content,
            primary_tool_calls=redact_payload(primary_tool_calls) if cfg.redact_pii else primary_tool_calls,
            primary_e2e_ms=primary_e2e_ms,
            primary_prompt_tokens=prompt_tokens,
            primary_completion_tokens=completion_tokens,
            primary_cost_usd=p_cost,
            extra_params=extra_params,
        )

        if random.random() > cfg.sample_rate:
            return

        def _bg_worker() -> None:
            asyncio.run(
                mirror_capture_to_candidates(
                    store=self._store,
                    config=cfg,
                    capture_id=cid,
                    messages=messages,
                    primary_content=primary_content,
                    primary_tool_calls=primary_tool_calls,
                    primary_e2e_ms=primary_e2e_ms,
                    tools=tools,
                    temperature=temperature,
                    extra_params=extra_params,
                )
            )

        t = threading.Thread(target=_bg_worker, daemon=True)
        t.start()
        self._threads = [th for th in self._threads if th.is_alive()] + [t]

    def wait_for_shadow(self, timeout: float = 15.0) -> None:
        """Optional helper (handy in scripts/tests) to wait for background shadow threads to finish."""
        for t in list(self._threads):
            t.join(timeout=timeout)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def shadow(
    client: Any,
    candidate: str,
    model: str,
    label: Optional[str] = None,
    api_key: Optional[str] = None,
    db_path: str = ".quantserve/captures.db",
    sample_rate: float = 1.0,
    max_daily_spend_usd: float = 2.0,
    redact_pii: bool = False,
) -> ShadowClient:
    """Wrap any OpenAI Python SDK client in 1 line to shadow-test a cheaper or local model.

    Results are stored in `.quantserve/captures.db` and appear live when you run `quantserve`.
    """
    return ShadowClient(
        client=client,
        candidate=candidate,
        model=model,
        label=label,
        api_key=api_key,
        db_path=db_path,
        sample_rate=sample_rate,
        max_daily_spend_usd=max_daily_spend_usd,
        redact_pii=redact_pii,
    )
