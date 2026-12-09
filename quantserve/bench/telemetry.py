"""Background GPU (nvidia-smi) and server Prometheus /metrics telemetry collector."""
from __future__ import annotations

import asyncio
import re
from typing import Dict, List, Optional

from quantserve.bench.client import OpenAICompatClient
from quantserve.hardware.probe import sample_nvidia_smi
from quantserve.schemas import LiveGPUSample, TelemetrySummary

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
)


def parse_prometheus_metrics(text: str) -> Dict[str, float]:
    """Parse key vLLM / SGLang Prometheus gauge values from /metrics exposition text."""
    values: Dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if not match:
            continue
        name, raw_val = match.group(1), match.group(2)
        try:
            val = float(raw_val)
        except ValueError:
            continue
        # Keep the max when multiple label series exist (e.g. per-engine/per-worker)
        if name not in values or val > values[name]:
            values[name] = val
    return values


class TelemetryCollector:
    """Polls local nvidia-smi and server /metrics asynchronously during benchmark execution."""

    def __init__(
        self,
        client: OpenAICompatClient,
        poll_interval_s: float = 0.5,
        collect_local_gpu: bool = True,
        collect_prometheus: bool = True,
    ):
        self.client = client
        self.poll_interval_s = poll_interval_s
        self.collect_local_gpu = collect_local_gpu
        self.collect_prometheus = collect_prometheus

        self._gpu_samples: List[LiveGPUSample] = []
        self._prom_snapshots: List[Dict[str, float]] = []
        self._stop_event = asyncio.Event()
        self._task: Optional[asyncio.Task[None]] = None

    async def _poll_once(self) -> None:
        if self.collect_local_gpu:
            samples = await asyncio.to_thread(sample_nvidia_smi)
            if samples:
                self._gpu_samples.extend(samples)
        if self.collect_prometheus:
            text = await self.client.fetch_metrics_text()
            if text:
                parsed = parse_prometheus_metrics(text)
                if parsed:
                    self._prom_snapshots.append(parsed)

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            await self._poll_once()
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval_s)
            except asyncio.TimeoutError:
                continue

    async def start(self) -> None:
        self._stop_event.clear()
        await self._poll_once()
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> TelemetrySummary:
        self._stop_event.set()
        if self._task is not None:
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        await self._poll_once()
        return self.summarize()

    def summarize(self) -> TelemetrySummary:
        peak_vram_gb: Optional[float] = None
        avg_vram_gb: Optional[float] = None
        total_vram_gb: Optional[float] = None
        avg_power_w: Optional[float] = None

        if self._gpu_samples:
            vrams = [s.memory_used_mb / 1024.0 for s in self._gpu_samples]
            totals = [s.memory_total_mb / 1024.0 for s in self._gpu_samples]
            powers = [s.power_draw_w for s in self._gpu_samples if s.power_draw_w is not None]
            peak_vram_gb = round(max(vrams), 3)
            avg_vram_gb = round(sum(vrams) / len(vrams), 3)
            total_vram_gb = round(max(totals), 3)
            if powers:
                avg_power_w = round(sum(powers) / len(powers), 2)

        kv_peak_pct: Optional[float] = None
        prefix_hit_pct: Optional[float] = None
        max_waiting: Optional[int] = None

        for snap in self._prom_snapshots:
            for key in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "sglang:token_usage"):
                if key in snap:
                    pct = snap[key] * 100.0 if snap[key] <= 1.0 else snap[key]
                    kv_peak_pct = max(kv_peak_pct or 0.0, pct)
            for key in ("vllm:gpu_prefix_cache_hit_rate", "vllm:prefix_cache_hit_rate", "sglang:cache_hit_rate"):
                if key in snap:
                    pct = snap[key] * 100.0 if snap[key] <= 1.0 else snap[key]
                    prefix_hit_pct = max(prefix_hit_pct or 0.0, pct)
            for key in ("vllm:num_requests_waiting", "sglang:num_queue_reqs"):
                if key in snap:
                    max_waiting = max(max_waiting or 0, int(snap[key]))

        return TelemetrySummary(
            peak_vram_gb=peak_vram_gb,
            avg_vram_gb=avg_vram_gb,
            total_vram_gb=total_vram_gb,
            avg_power_draw_w=avg_power_w,
            gpu_samples_collected=len(self._gpu_samples),
            kv_cache_usage_peak_pct=round(kv_peak_pct, 2) if kv_peak_pct is not None else None,
            prefix_cache_hit_rate_pct=round(prefix_hit_pct, 2) if prefix_hit_pct is not None else None,
            max_requests_waiting=max_waiting,
            prometheus_scraped=bool(self._prom_snapshots),
        )
