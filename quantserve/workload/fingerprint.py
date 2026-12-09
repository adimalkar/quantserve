"""Pure-Python workload fingerprinting, pattern classification, and bottleneck analysis."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List

from quantserve.workload.trace_parser import TraceRecord


def percentile(values: List[float], p: float) -> float:
    """Linear-interpolation percentile matching numpy.percentile defaults."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(ordered[int(k)])
    return float(ordered[f] * (c - k) + ordered[c] * (k - f))


@dataclass
class WorkloadFingerprint:
    total_requests: int
    duration_seconds: float
    request_rate: float
    avg_prompt_tokens: float
    p95_prompt_tokens: float
    avg_output_tokens: float
    p95_output_tokens: float
    burst_coefficient: float
    peak_concurrency: int
    workload_class: str
    likely_bottleneck: str
    recommended_profile: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "duration_seconds": round(self.duration_seconds, 2),
            "request_rate": round(self.request_rate, 2),
            "avg_prompt_tokens": round(self.avg_prompt_tokens, 1),
            "p95_prompt_tokens": round(self.p95_prompt_tokens, 1),
            "avg_output_tokens": round(self.avg_output_tokens, 1),
            "p95_output_tokens": round(self.p95_output_tokens, 1),
            "burst_coefficient": round(self.burst_coefficient, 2),
            "peak_concurrency": self.peak_concurrency,
            "workload_class": self.workload_class,
            "likely_bottleneck": self.likely_bottleneck,
            "recommended_profile": self.recommended_profile,
        }


class WorkloadFingerprinter:
    """Analyzes JSONL request traces to classify workload patterns and bottlenecks."""

    @staticmethod
    def analyze(records: List[TraceRecord]) -> WorkloadFingerprint:
        if not records:
            return WorkloadFingerprint(
                total_requests=0,
                duration_seconds=0.0,
                request_rate=0.0,
                avg_prompt_tokens=0.0,
                p95_prompt_tokens=0.0,
                avg_output_tokens=0.0,
                p95_output_tokens=0.0,
                burst_coefficient=1.0,
                peak_concurrency=1,
                workload_class="Empty Trace",
                likely_bottleneck="Unknown",
                recommended_profile="agentic",
            )

        prompts = [float(r.input_tokens) for r in records]
        outputs = [float(r.output_tokens) for r in records]
        timestamps = sorted(float(r.timestamp_s) for r in records)

        duration = max(timestamps[-1] - timestamps[0], 1.0)
        rate = len(records) / duration

        if len(timestamps) > 1:
            inter = [timestamps[i + 1] - timestamps[i] for i in range(len(timestamps) - 1)]
            mean_ia = sum(inter) / len(inter)
            var_ia = sum((x - mean_ia) ** 2 for x in inter) / len(inter)
            burst_coeff = (math.sqrt(var_ia) / mean_ia) if mean_ia > 0 else 1.0
        else:
            burst_coeff = 1.0

        avg_prompt = sum(prompts) / len(prompts)
        p95_prompt = percentile(prompts, 95)
        avg_output = sum(outputs) / len(outputs)
        p95_output = percentile(outputs, 95)

        concurrencies = [r.concurrency for r in records if r.concurrency is not None]
        peak_conc = max(concurrencies) if concurrencies else max(1, int(rate * 2.0))

        ratio = avg_prompt / max(avg_output, 1.0)
        if avg_prompt >= 1500 or ratio >= 8.0:
            workload_class = "Long-Prefill RAG"
            bottleneck = "Prefill Compute & KV-Cache Footprint"
            profile = "rag"
        elif rate >= 20.0 or avg_output >= 256:
            workload_class = "High-Throughput Batch"
            bottleneck = "Compute Throughput & Batch Saturation"
            profile = "batch"
        else:
            workload_class = "Interactive Coding / Agentic"
            bottleneck = "Decode Memory Bandwidth (Low Concurrency)"
            profile = "agentic"

        return WorkloadFingerprint(
            total_requests=len(records),
            duration_seconds=duration,
            request_rate=rate,
            avg_prompt_tokens=avg_prompt,
            p95_prompt_tokens=p95_prompt,
            avg_output_tokens=avg_output,
            p95_output_tokens=p95_output,
            burst_coefficient=burst_coeff,
            peak_concurrency=peak_conc,
            workload_class=workload_class,
            likely_bottleneck=bottleneck,
            recommended_profile=profile,
        )
