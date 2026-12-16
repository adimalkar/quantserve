"""Policy-driven CI/CD regression gate validating measured SLOs, VRAM, errors, and quality probes."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import yaml

from quantserve.schemas import BenchReport, GateCheckItem, GatePolicy, GateResult


def load_gate_policy(path: Optional[str] = None) -> GatePolicy:
    """Load a YAML GatePolicy file or return sensible defaults."""
    if not path:
        return GatePolicy()
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Gate policy file not found: {path}")
    data = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
    return GatePolicy.model_validate(data)


def evaluate_gate(
    baseline: BenchReport,
    candidate: BenchReport,
    policy: Optional[GatePolicy] = None,
) -> GateResult:
    """Evaluate candidate BenchReport against baseline using strict measured-evidence rules."""
    pol = policy or GatePolicy()
    checks: List[GateCheckItem] = []

    # 1. Require measured live evidence
    if pol.require_measured:
        is_measured = (
            baseline.measurement_type == "measured_live"
            and candidate.measurement_type == "measured_live"
            and candidate.serving.successful_requests > 0
        )
        checks.append(
            GateCheckItem(
                rule="measured_evidence",
                passed=is_measured,
                baseline_value=baseline.measurement_type,
                candidate_value=f"{candidate.measurement_type} ({candidate.serving.successful_requests} ok)",
                threshold="measured_live & >=1 ok request",
                detail="Verified real measured benchmark evidence." if is_measured else "Missing live measured evidence or zero successful requests.",
            )
        )

    # 2. Candidate error rate
    err_ok = candidate.serving.error_rate_pct <= pol.max_error_rate_pct
    checks.append(
        GateCheckItem(
            rule="error_rate_pct",
            passed=err_ok,
            baseline_value=f"{baseline.serving.error_rate_pct:.2f}%",
            candidate_value=f"{candidate.serving.error_rate_pct:.2f}%",
            threshold=f"<= {pol.max_error_rate_pct:.2f}%",
            detail="Within error budget." if err_ok else f"Error rate {candidate.serving.error_rate_pct:.2f}% exceeds {pol.max_error_rate_pct:.2f}%.",
        )
    )

    # 3. P95 TTFT regression
    if baseline.serving.ttft_p95_ms and candidate.serving.ttft_p95_ms is not None:
        base_t = baseline.serving.ttft_p95_ms
        cand_t = candidate.serving.ttft_p95_ms
        delta_pct = ((cand_t - base_t) / base_t) * 100.0
        ok = delta_pct <= pol.max_ttft_p95_increase_pct
        checks.append(
            GateCheckItem(
                rule="ttft_p95_ms",
                passed=ok,
                baseline_value=f"{base_t:.1f} ms",
                candidate_value=f"{cand_t:.1f} ms",
                threshold=f"<= +{pol.max_ttft_p95_increase_pct:.1f}%",
                detail=f"{delta_pct:+.1f}% vs baseline.",
            )
        )

    # 4. P95 TPOT regression
    if baseline.serving.tpot_p95_ms and candidate.serving.tpot_p95_ms is not None:
        base_t = baseline.serving.tpot_p95_ms
        cand_t = candidate.serving.tpot_p95_ms
        delta_pct = ((cand_t - base_t) / base_t) * 100.0
        ok = delta_pct <= pol.max_tpot_p95_increase_pct
        checks.append(
            GateCheckItem(
                rule="tpot_p95_ms",
                passed=ok,
                baseline_value=f"{base_t:.1f} ms",
                candidate_value=f"{cand_t:.1f} ms",
                threshold=f"<= +{pol.max_tpot_p95_increase_pct:.1f}%",
                detail=f"{delta_pct:+.1f}% vs baseline.",
            )
        )

    # 5. Output throughput regression
    if baseline.serving.output_tokens_per_s > 0:
        base_tps = baseline.serving.output_tokens_per_s
        cand_tps = candidate.serving.output_tokens_per_s
        drop_pct = ((base_tps - cand_tps) / base_tps) * 100.0
        ok = drop_pct <= pol.max_throughput_drop_pct
        checks.append(
            GateCheckItem(
                rule="output_tokens_per_s",
                passed=ok,
                baseline_value=f"{base_tps:.1f} tok/s",
                candidate_value=f"{cand_tps:.1f} tok/s",
                threshold=f"drop <= {pol.max_throughput_drop_pct:.1f}%",
                detail=f"{-drop_pct:+.1f}% throughput vs baseline.",
            )
        )

    # 6. Peak VRAM increase (when configured & measured)
    if (
        pol.max_vram_increase_gb is not None
        and baseline.telemetry.peak_vram_gb is not None
        and candidate.telemetry.peak_vram_gb is not None
    ):
        delta_gb = candidate.telemetry.peak_vram_gb - baseline.telemetry.peak_vram_gb
        ok = delta_gb <= pol.max_vram_increase_gb
        checks.append(
            GateCheckItem(
                rule="peak_vram_gb",
                passed=ok,
                baseline_value=f"{baseline.telemetry.peak_vram_gb:.2f} GB",
                candidate_value=f"{candidate.telemetry.peak_vram_gb:.2f} GB",
                threshold=f"<= +{pol.max_vram_increase_gb:.2f} GB",
                detail=f"{delta_gb:+.2f} GB vs baseline.",
            )
        )

    # 7. Overall quality retention & absolute floor
    if baseline.quality is not None and candidate.quality is not None:
        base_q = baseline.quality.overall_pass_rate * 100.0
        cand_q = candidate.quality.overall_pass_rate * 100.0
        drop_pp = base_q - cand_q
        ok = drop_pp <= pol.max_overall_quality_drop_pp
        checks.append(
            GateCheckItem(
                rule="overall_quality",
                passed=ok,
                baseline_value=f"{base_q:.1f}%",
                candidate_value=f"{cand_q:.1f}%",
                threshold=f"drop <= {pol.max_overall_quality_drop_pp:.1f} pp",
                detail=f"{cand_q - base_q:+.1f} pp vs baseline.",
            )
        )
        # 8. Per-probe quantization regression checks (e.g. tool_calling, json_schema)
        shared_probes = sorted(set(baseline.quality.suites) & set(candidate.quality.suites))
        for probe_name in shared_probes:
            b_score = baseline.quality.suites[probe_name].pass_rate * 100.0
            c_score = candidate.quality.suites[probe_name].pass_rate * 100.0
            max_drop = pol.max_probe_drop_pp.get(probe_name, pol.max_overall_quality_drop_pp)
            drop = b_score - c_score
            p_ok = drop <= max_drop
            checks.append(
                GateCheckItem(
                    rule=f"probe:{probe_name}",
                    passed=p_ok,
                    baseline_value=f"{b_score:.1f}%",
                    candidate_value=f"{c_score:.1f}%",
                    threshold=f"drop <= {max_drop:.1f} pp",
                    detail=f"{c_score - b_score:+.1f} pp vs baseline.",
                )
            )

    # 9. Absolute quality floors. A floor the policy asks for fails when the
    # candidate has no quality results or lacks the probe, instead of being skipped.
    cand_quality = candidate.quality
    if pol.min_overall_quality_pct is not None:
        if cand_quality is None:
            checks.append(
                GateCheckItem(
                    rule="overall_quality_floor",
                    passed=False,
                    baseline_value=None,
                    candidate_value="not measured",
                    threshold=f">= {pol.min_overall_quality_pct:.1f}%",
                    detail="The policy sets a quality floor, but the candidate report has no quality results.",
                )
            )
        else:
            cand_q = cand_quality.overall_pass_rate * 100.0
            base_q = baseline.quality.overall_pass_rate * 100.0 if baseline.quality is not None else None
            floor_ok = cand_q >= pol.min_overall_quality_pct
            checks.append(
                GateCheckItem(
                    rule="overall_quality_floor",
                    passed=floor_ok,
                    baseline_value=f"{base_q:.1f}%" if base_q is not None else None,
                    candidate_value=f"{cand_q:.1f}%",
                    threshold=f">= {pol.min_overall_quality_pct:.1f}%",
                    detail="Meets minimum quality floor." if floor_ok else f"Below {pol.min_overall_quality_pct:.1f}% floor.",
                )
            )

    for probe_name, min_pct in sorted(pol.min_probe_score_pct.items()):
        suite = cand_quality.suites.get(probe_name) if cand_quality is not None else None
        if suite is None:
            checks.append(
                GateCheckItem(
                    rule=f"probe_floor:{probe_name}",
                    passed=False,
                    baseline_value=None,
                    candidate_value="not measured",
                    threshold=f">= {min_pct:.1f}%",
                    detail=f"The policy sets a floor for '{probe_name}', but the candidate report has no results for it.",
                )
            )
            continue
        c_score = suite.pass_rate * 100.0
        floor_ok = c_score >= min_pct
        checks.append(
            GateCheckItem(
                rule=f"probe_floor:{probe_name}",
                passed=floor_ok,
                baseline_value=None,
                candidate_value=f"{c_score:.1f}%",
                threshold=f">= {min_pct:.1f}%",
                detail="Meets probe floor." if floor_ok else f"Below {min_pct:.1f}% floor.",
            )
        )

    failed_rules = [c.rule for c in checks if not c.passed]
    passed = len(failed_rules) == 0
    summary = (
        f"All {len(checks)} regression checks passed."
        if passed
        else f"Failed {len(failed_rules)}/{len(checks)} checks: {', '.join(failed_rules)}."
    )
    return GateResult(
        passed=passed,
        baseline_label=baseline.label,
        candidate_label=candidate.label,
        checks=checks,
        summary=summary,
    )
