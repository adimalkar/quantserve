"""Async OpenAI-compatible HTTP/SSE client with exact TTFT/TPOT measurement."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

from quantserve.schemas import RequestTelemetry


@dataclass
class ChatResponse:
    """Structured response from a chat completion request (used by quality probes)."""

    ok: bool
    content: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    status_code: Optional[int] = None
    error: Optional[str] = None
    raw_json: Optional[Dict[str, Any]] = None


def normalize_base_url(base_url: str) -> str:
    """Normalize a server base URL to root (without trailing slash or /v1)."""
    url = base_url.strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    return url


class OpenAICompatClient:
    """Async client compatible with vLLM, SGLang, Ollama, llama.cpp, and OpenAI endpoints."""

    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        timeout_s: float = 120.0,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self.root_url = normalize_base_url(base_url)
        self.v1_url = f"{self.root_url}/v1"
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(
            headers=headers,
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "OpenAICompatClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    async def list_models(self) -> List[str]:
        """Query /v1/models to discover served model IDs."""
        resp = await self._client.get(f"{self.v1_url}/models")
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data", []) if isinstance(payload, dict) else []
        return [str(item["id"]) for item in data if isinstance(item, dict) and "id" in item]

    async def detect_engine(self) -> str:
        """Best-effort detection of the serving backend (vllm, sglang, ollama, llama.cpp)."""
        try:
            resp = await self._client.get(f"{self.root_url}/metrics", timeout=3.0)
            if resp.status_code == 200:
                body = resp.text[:4000]
                if "vllm:" in body:
                    return "vllm"
                if "sglang:" in body:
                    return "sglang"
                if "llamacpp:" in body:
                    return "llama.cpp"
        except httpx.HTTPError:
            pass

        try:
            resp = await self._client.get(f"{self.root_url}/api/tags", timeout=2.0)
            if resp.status_code == 200 and "models" in resp.text:
                return "ollama"
        except httpx.HTTPError:
            pass

        return "openai-compatible"

    async def fetch_metrics_text(self) -> Optional[str]:
        """Fetch raw Prometheus /metrics exposition text if exposed by the server."""
        try:
            resp = await self._client.get(f"{self.root_url}/metrics", timeout=3.0)
            if resp.status_code == 200 and resp.text:
                return resp.text
        except httpx.HTTPError:
            return None
        return None

    async def stream_chat_benchmark(
        self,
        request_id: str,
        model: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        is_warmup: bool = False,
        include_usage: bool = True,
    ) -> RequestTelemetry:
        """Send a streaming /v1/chat/completions request and measure exact TTFT, ITL, and TPOT."""
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if include_usage:
            payload["stream_options"] = {"include_usage": True}

        t_start = time.perf_counter()
        first_token_time: Optional[float] = None
        token_times: List[float] = []
        prompt_tokens = 0
        completion_tokens = 0
        chunk_token_events = 0

        try:
            async with self._client.stream("POST", f"{self.v1_url}/chat/completions", json=payload) as resp:
                if resp.status_code in {400, 422} and include_usage:
                    # Some older OpenAI-compatible servers reject stream_options; retry cleanly once
                    return await self.stream_chat_benchmark(
                        request_id=request_id,
                        model=model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        is_warmup=is_warmup,
                        include_usage=False,
                    )

                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                    return RequestTelemetry(
                        request_id=request_id,
                        is_warmup=is_warmup,
                        ok=False,
                        status_code=resp.status_code,
                        error=f"HTTP {resp.status_code}: {body}",
                    )

                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    usage = event.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            completion_tokens = int(usage["completion_tokens"])

                    choices = event.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        delta = choices[0].get("delta") or {}
                        has_output = bool(
                            delta.get("content")
                            or delta.get("reasoning_content")
                            or delta.get("tool_calls")
                        )
                        if has_output:
                            now = time.perf_counter()
                            if first_token_time is None:
                                first_token_time = now
                            token_times.append(now)
                            chunk_token_events += 1

            t_end = time.perf_counter()
            e2e_ms = (t_end - t_start) * 1000.0
            ttft_ms = ((first_token_time - t_start) * 1000.0) if first_token_time is not None else e2e_ms

            if completion_tokens == 0:
                completion_tokens = chunk_token_events

            itls: List[float] = []
            for i in range(1, len(token_times)):
                itls.append((token_times[i] - token_times[i - 1]) * 1000.0)

            tpot_ms: Optional[float] = None
            if completion_tokens > 1 and first_token_time is not None:
                decode_ms = max(0.0, (t_end - first_token_time) * 1000.0)
                tpot_ms = decode_ms / (completion_tokens - 1)
            elif itls:
                tpot_ms = sum(itls) / len(itls)

            return RequestTelemetry(
                request_id=request_id,
                is_warmup=is_warmup,
                ok=True,
                status_code=200,
                ttft_ms=round(ttft_ms, 3),
                e2e_latency_ms=round(e2e_ms, 3),
                tpot_ms=round(tpot_ms, 3) if tpot_ms is not None else None,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                inter_token_latencies_ms=[round(x, 3) for x in itls],
            )
        except Exception as exc:
            return RequestTelemetry(
                request_id=request_id,
                is_warmup=is_warmup,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )

    async def chat_complete(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.0,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> ChatResponse:
        """Send a deterministic non-streaming chat completion for quality canary probes."""
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if response_format is not None:
            payload["response_format"] = response_format

        t0 = time.perf_counter()
        try:
            resp = await self._client.post(f"{self.v1_url}/chat/completions", json=payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                return ChatResponse(
                    ok=False,
                    status_code=resp.status_code,
                    latency_ms=round(elapsed_ms, 2),
                    error=f"HTTP {resp.status_code}: {resp.text[:300]}",
                )
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return ChatResponse(
                    ok=False,
                    status_code=200,
                    latency_ms=round(elapsed_ms, 2),
                    error="Response contained no choices",
                    raw_json=data,
                )
            msg = choices[0].get("message") or {}
            usage = data.get("usage") or {}
            content = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []
            return ChatResponse(
                ok=True,
                content=str(content),
                tool_calls=list(tool_calls) if isinstance(tool_calls, list) else [],
                finish_reason=choices[0].get("finish_reason"),
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                latency_ms=round(elapsed_ms, 2),
                status_code=200,
                raw_json=data,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ChatResponse(
                ok=False,
                latency_ms=round(elapsed_ms, 2),
                error=f"{type(exc).__name__}: {exc}",
            )
