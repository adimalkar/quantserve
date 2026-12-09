"""Pure-Python workload drift detection using Jensen-Shannon Distance and PSI."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List

from quantserve.workload.fingerprint import percentile
from quantserve.workload.trace_parser import TraceRecord


def _jensen_shannon_distance(p: List[float], q: List[float]) -> float:
    """Compute Jensen-Shannon distance sqrt(0.5*KL(p||m) + 0.5*KL(q||m)) (matching scipy)."""
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
    kl_pm = sum(pi * math.log(pi / mi) for pi, mi in zip(p, m) if pi > 0 and mi > 0)
    kl_qm = sum(qi * math.log(qi / mi) for qi, mi in zip(q, m) if qi > 0 and mi > 0)
    js_div = max(0.0, 0.5 * (kl_pm + kl_qm))
    return math.sqrt(js_div)


def _histogram(values: List[float], bins: List[float]) -> List[int]:
    counts = [0] * (len(bins) - 1)
    n_bins = len(counts)
    for v in values:
        if v < bins[0] or v > bins[-1]:
            continue
        placed = False
        for i in range(n_bins - 1):
            if bins[i] <= v < bins[i + 1]:
                counts[i] += 1
                placed = True
                break
        if not placed and bins[-2] <= v <= bins[-1]:
            counts[-1] += 1
    return counts


@dataclass
class DriftReport:
    drift_detected: bool
    js_divergence_prompt: float
    js_divergence_output: float
    psi_prompt: float
    severity: str
    re_benchmark_recommended: bool
    details: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "drift_detected": self.drift_detected,
            "js_divergence_prompt": round(self.js_divergence_prompt, 4),
            "js_divergence_output": round(self.js_divergence_output, 4),
            "psi_prompt": round(self.psi_prompt, 4),
            "severity": self.severity,
            "re_benchmark_recommended": self.re_benchmark_recommended,
            "details": self.details,
        }


class WorkloadDriftDetector:
    """Detects prompt and output token distribution shifts between baseline and live traces."""

    @staticmethod
    def _build_bins(base_values: List[float], curr_values: List[float], num_bins: int = 5) -> List[float]:
        low = min(min(base_values), min(curr_values))
        high = max(max(base_values), max(curr_values))
        if high <= low:
            return [low - 0.5, low + 0.5]

        q_edges = [percentile(base_values, (100.0 * i) / num_bins) for i in range(num_bins + 1)]
        if len(set(q_edges)) < num_bins + 1:
            span = (high + 0.5) - (low - 0.5)
            return [(low - 0.5) + (span * i) / num_bins for i in range(num_bins + 1)]

        bins = list(q_edges)
        bins[0] = min(bins[0], low) - 1.0
        bins[-1] = max(bins[-1], high) + 1.0
        return bins

    @staticmethod
    def _compute_distribution(values: List[float], bins: List[float]) -> List[float]:
        hist = _histogram(values, bins)
        smoothed = [float(c) + 1.0 for c in hist]
        total = sum(smoothed)
        return [x / total for x in smoothed]

    @classmethod
    def compare(
        cls,
        baseline_records: List[TraceRecord],
        current_records: List[TraceRecord],
        drift_threshold: float = 0.25,
    ) -> DriftReport:
        if not baseline_records or not current_records:
            return DriftReport(
                drift_detected=False,
                js_divergence_prompt=0.0,
                js_divergence_output=0.0,
                psi_prompt=0.0,
                severity="LOW",
                re_benchmark_recommended=False,
                details="Insufficient data for drift comparison.",
            )

        base_p = [float(r.input_tokens) for r in baseline_records]
        curr_p = [float(r.input_tokens) for r in current_records]
        base_o = [float(r.output_tokens) for r in baseline_records]
        curr_o = [float(r.output_tokens) for r in current_records]

        bins_p = cls._build_bins(base_p, curr_p)
        p_base = cls._compute_distribution(base_p, bins_p)
        p_curr = cls._compute_distribution(curr_p, bins_p)

        js_prompt = _jensen_shannon_distance(p_base, p_curr)
        psi = sum((c - b) * math.log(c / b) for b, c in zip(p_base, p_curr))

        bins_o = cls._build_bins(base_o, curr_o)
        o_base = cls._compute_distribution(base_o, bins_o)
        o_curr = cls._compute_distribution(curr_o, bins_o)
        js_output = _jensen_shannon_distance(o_base, o_curr)

        max_js = max(js_prompt, js_output)
        drift = (max_js > drift_threshold) or (psi > 0.25)
        if max_js > 0.40 or psi > 0.50:
            severity = "SEVERE"
        elif drift:
            severity = "MODERATE"
        else:
            severity = "LOW"

        mean_bp = sum(base_p) / len(base_p)
        mean_cp = sum(curr_p) / len(curr_p)
        mean_bo = sum(base_o) / len(base_o)
        mean_co = sum(curr_o) / len(curr_o)

        if drift:
            details = (
                f"Workload shifted: mean prompt {mean_bp:.0f} -> {mean_cp:.0f} tok, "
                f"mean output {mean_bo:.0f} -> {mean_co:.0f} tok "
                f"(Prompt JS={js_prompt:.3f}, Output JS={js_output:.3f}, PSI={psi:.3f})."
            )
        else:
            details = (
                f"Traffic stable: mean prompt {mean_cp:.0f} vs {mean_bp:.0f} tok, "
                f"mean output {mean_co:.0f} vs {mean_bo:.0f} tok "
                f"(Prompt JS={js_prompt:.3f}, Output JS={js_output:.3f}, PSI={psi:.3f})."
            )

        return DriftReport(
            drift_detected=drift,
            js_divergence_prompt=js_prompt,
            js_divergence_output=js_output,
            psi_prompt=psi,
            severity=severity,
            re_benchmark_recommended=drift,
            details=details,
        )
