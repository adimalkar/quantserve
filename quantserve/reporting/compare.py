"""N-way benchmark comparison, delta calculations, and Pareto frontier identification."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from quantserve.schemas import BenchReport, CompareEntry, CompareReport, MetricDelta


def load_bench_report(path: str) -> BenchReport:
    """Load a BenchReport from JSON or YAML file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Benchmark report not found: {path}")
    text = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() in {".yaml", ".yml"}:
        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)
    return BenchReport.model_validate(raw)


def _to_entry(report: BenchReport) -> CompareEntry:
    overall_q: Optional[float] = None
    probe_scores: Dict[str, float] = {}
    if report.quality is not None:
        overall_q = round(report.quality.overall_pass_rate * 100.0, 2)
        for name, suite in report.quality.suites.items():
            probe_scores[name] = round(suite.pass_rate * 100.0, 2)

    return CompareEntry(
        label=report.label,
        model=report.model,
        quantization=report.quantization,
        ttft_p95_ms=report.serving.ttft_p95_ms,
        tpot_p95_ms=report.serving.tpot_p95_ms,
        output_tokens_per_s=report.serving.output_tokens_per_s,
        slo_goodput_rps=report.serving.slo_goodput_rps,
        error_rate_pct=report.serving.error_rate_pct,
        peak_vram_gb=report.telemetry.peak_vram_gb,
        cost_per_1m_output_tokens_usd=report.serving.cost_per_1m_output_tokens_usd,
        overall_quality_pct=overall_q,
        probe_scores_pct=probe_scores,
    )


def _is_failed_run(entry: CompareEntry) -> bool:
    return entry.output_tokens_per_s <= 0 or entry.error_rate_pct >= 100.0


def _mark_pareto_optimal(entries: List[CompareEntry]) -> None:
    """Identify Pareto-optimal entries maximizing (output_tokens_per_s, overall_quality_pct)
    and minimizing (ttft_p95_ms).

    A run with no measured TTFT counts as infinitely slow and a run without quality
    results as 0% quality, so missing data never helps a run. Failed runs are never
    Pareto-optimal and take no part in the comparison.
    """
    live = [e for e in entries if not _is_failed_run(e)]
    for e in entries:
        e.is_pareto_optimal = False
    for a in live:
        dominated = False
        for b in live:
            if a is b:
                continue
            b_thru = b.output_tokens_per_s
            a_thru = a.output_tokens_per_s
            b_qual = b.overall_quality_pct if b.overall_quality_pct is not None else 0.0
            a_qual = a.overall_quality_pct if a.overall_quality_pct is not None else 0.0
            b_ttft = b.ttft_p95_ms if b.ttft_p95_ms is not None else float("inf")
            a_ttft = a.ttft_p95_ms if a.ttft_p95_ms is not None else float("inf")

            no_worse = (b_thru >= a_thru) and (b_qual >= a_qual) and (b_ttft <= a_ttft)
            strictly_better = (b_thru > a_thru) or (b_qual > a_qual) or (b_ttft < a_ttft)
            if no_worse and strictly_better:
                dominated = True
                break
        a.is_pareto_optimal = not dominated


def _delta(
    metric: str,
    base: Optional[float],
    cand: Optional[float],
    higher_is_better: bool,
) -> MetricDelta:
    if base is None or cand is None:
        return MetricDelta(
            metric=metric,
            baseline=base,
            candidate=cand,
            higher_is_better=higher_is_better,
        )
    diff = round(cand - base, 4)
    pct = round(((cand - base) / base) * 100.0, 2) if base != 0 else None
    improved = (diff > 0) if higher_is_better else (diff < 0)
    if diff == 0:
        improved = None
    return MetricDelta(
        metric=metric,
        baseline=base,
        candidate=cand,
        delta_abs=diff,
        delta_pct=pct,
        higher_is_better=higher_is_better,
        improved=improved,
    )


def compare_reports(baseline: BenchReport, candidates: List[BenchReport]) -> CompareReport:
    """Compare one baseline BenchReport against one or more candidate BenchReports."""
    if not candidates:
        raise ValueError("At least one candidate report is required for comparison")

    all_reports = [baseline, *candidates]
    entries = [_to_entry(r) for r in all_reports]
    _mark_pareto_optimal(entries)

    base_entry = entries[0]
    deltas_map: Dict[str, List[MetricDelta]] = {}
    for cand_entry in entries[1:]:
        deltas: List[MetricDelta] = [
            _delta("ttft_p95_ms", base_entry.ttft_p95_ms, cand_entry.ttft_p95_ms, higher_is_better=False),
            _delta("tpot_p95_ms", base_entry.tpot_p95_ms, cand_entry.tpot_p95_ms, higher_is_better=False),
            _delta("output_tokens_per_s", base_entry.output_tokens_per_s, cand_entry.output_tokens_per_s, higher_is_better=True),
            _delta("slo_goodput_rps", base_entry.slo_goodput_rps, cand_entry.slo_goodput_rps, higher_is_better=True),
            _delta("peak_vram_gb", base_entry.peak_vram_gb, cand_entry.peak_vram_gb, higher_is_better=False),
            _delta("cost_per_1m_usd", base_entry.cost_per_1m_output_tokens_usd, cand_entry.cost_per_1m_output_tokens_usd, higher_is_better=False),
            _delta("overall_quality_pct", base_entry.overall_quality_pct, cand_entry.overall_quality_pct, higher_is_better=True),
        ]
        all_probes = sorted(set(base_entry.probe_scores_pct) | set(cand_entry.probe_scores_pct))
        for p in all_probes:
            deltas.append(
                _delta(
                    f"probe:{p}_pct",
                    base_entry.probe_scores_pct.get(p),
                    cand_entry.probe_scores_pct.get(p),
                    higher_is_better=True,
                )
            )
        deltas_map[cand_entry.label] = deltas

    return CompareReport(
        baseline_label=baseline.label,
        entries=entries,
        deltas_vs_baseline=deltas_map,
    )
