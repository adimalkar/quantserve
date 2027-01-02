"""Self-contained interactive HTML Pareto & Quality report (zero external CDN deps)."""
from __future__ import annotations

import html
from typing import List, Optional

from quantserve import __version__
from quantserve.schemas import BenchReport, CompareReport


def _esc(text: object) -> str:
    return html.escape(str(text))


def _build_pareto_svg(report: CompareReport) -> str:
    """Render an inline SVG scatter plot: Throughput (tok/s) vs Quality Retention (%)."""
    width, height = 680, 320
    pad_l, pad_r, pad_t, pad_b = 64, 30, 24, 48
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    thrus = [e.output_tokens_per_s for e in report.entries]
    max_thru = max(thrus) * 1.15 if thrus and max(thrus) > 0 else 100.0
    min_thru = 0.0

    # Grid lines
    grid_lines: List[str] = []
    for i in range(5):
        y_val = i * 25
        y_px = pad_t + plot_h - (y_val / 100.0) * plot_h
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{y_px:.1f}" x2="{width - pad_r}" y2="{y_px:.1f}" '
            f'stroke="#334155" stroke-dasharray="3,4" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{y_px + 4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{y_val}%</text>'
        )
    for i in range(5):
        x_val = min_thru + (max_thru - min_thru) * (i / 4.0)
        x_px = pad_l + (i / 4.0) * plot_w
        grid_lines.append(
            f'<line x1="{x_px:.1f}" y1="{pad_t}" x2="{x_px:.1f}" y2="{pad_t + plot_h}" '
            f'stroke="#1e293b" stroke-width="1"/>'
            f'<text x="{x_px:.1f}" y="{height - 20}" fill="#94a3b8" font-size="11" text-anchor="middle">{x_val:.0f}</text>'
        )

    # Sort measured Pareto points for frontier line (skip runs without quality data)
    measured_pareto = sorted(
        (
            (e.output_tokens_per_s, e.overall_quality_pct)
            for e in report.entries
            if e.is_pareto_optimal and e.overall_quality_pct is not None
        ),
        key=lambda pt: pt[0],
    )
    polyline = ""
    if len(measured_pareto) >= 2:
        pts_str = " ".join(
            f"{pad_l + (thru / max_thru) * plot_w:.1f},"
            f"{pad_t + plot_h - (qual / 100.0) * plot_h:.1f}"
            for thru, qual in measured_pareto
        )
        polyline = (
            f'<polyline points="{pts_str}" fill="none" stroke="#38bdf8" '
            f'stroke-width="2" stroke-dasharray="5,3" opacity="0.85"/>'
        )

    circles: List[str] = []
    for e in report.entries:
        q = e.overall_quality_pct
        cx = pad_l + (e.output_tokens_per_s / max_thru) * plot_w
        cy = pad_t + plot_h - ((q if q is not None else 0.0) / 100.0) * plot_h
        color = "#22c55e" if e.is_pareto_optimal else "#f59e0b"
        if e.label == report.baseline_label:
            color = "#38bdf8"
        if q is not None:
            q_label = f"{q:.1f}%"
            circle_style = f'fill="{color}" stroke="#0f172a" stroke-width="2"'
            text_label = _esc(e.label)
        else:
            q_label = "not measured"
            circle_style = f'fill="#0f172a" stroke="{color}" stroke-width="2" stroke-dasharray="3,2"'
            text_label = f"{_esc(e.label)} (no quality)"
        circles.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7" {circle_style}>'
            f'<title>{_esc(e.label)}: {e.output_tokens_per_s:.1f} tok/s, Quality {q_label}</title></circle>'
            f'<text x="{cx + 10:.1f}" y="{cy + 4:.1f}" fill="#e2e8f0" font-size="11" font-weight="600">{text_label}</text>'
        )

    return f"""
<svg viewBox="0 0 {width} {height}" class="pareto-svg" role="img" aria-label="Throughput vs Quality Pareto Frontier">
  <rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#0f172a"/>
  {"".join(grid_lines)}
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#64748b" stroke-width="1.5"/>
  <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#64748b" stroke-width="1.5"/>
  {polyline}
  {"".join(circles)}
  <text x="{pad_l + plot_w / 2:.1f}" y="{height - 4}" fill="#cbd5e1" font-size="12" text-anchor="middle">Output Throughput (tokens/s) — Higher is Better →</text>
  <text x="16" y="{pad_t + plot_h / 2:.1f}" fill="#cbd5e1" font-size="12" text-anchor="middle" transform="rotate(-90 16 {pad_t + plot_h / 2:.1f})">Quality Pass Rate (%)</text>
</svg>
"""


def render_html_report(
    compare: CompareReport,
    raw_reports: Optional[List[BenchReport]] = None,
) -> str:
    """Generate a self-contained HTML dashboard with Pareto chart, summary table, and probe failure drilldowns."""
    all_probes = sorted({p for e in compare.entries for p in e.probe_scores_pct})

    th_probes = "".join(f"<th>{_esc(p.replace('_', ' ').title())}</th>" for p in all_probes)
    rows_html: List[str] = []
    for e in compare.entries:
        badge = '<span class="badge base">BASE</span>' if e.label == compare.baseline_label else ""
        pareto_badge = '<span class="badge pareto">★ PARETO</span>' if e.is_pareto_optimal else ""
        probe_cells = []
        for p in all_probes:
            val = e.probe_scores_pct.get(p)
            if val is None:
                probe_cells.append("<td>—</td>")
            else:
                cls = "good" if val >= 90 else ("warn" if val >= 70 else "bad")
                probe_cells.append(f'<td class="{cls}">{val:.1f}%</td>')
        rows_html.append(
            f"<tr>"
            f"<td><strong>{_esc(e.label)}</strong> {badge} {pareto_badge}</td>"
            f"<td>{_esc(e.quantization or '—')}</td>"
            f"<td>{f'{e.ttft_p95_ms:.1f} ms' if e.ttft_p95_ms is not None else '—'}</td>"
            f"<td>{f'{e.tpot_p95_ms:.1f} ms' if e.tpot_p95_ms is not None else '—'}</td>"
            f"<td>{e.output_tokens_per_s:.1f}</td>"
            f"<td>{e.slo_goodput_rps:.2f}</td>"
            f"<td>{f'{e.peak_vram_gb:.2f} GB' if e.peak_vram_gb is not None else '—'}</td>"
            f"<td>{f'${e.cost_per_1m_output_tokens_usd:.3f}' if e.cost_per_1m_output_tokens_usd is not None else '—'}</td>"
            f"<td><strong>{f'{e.overall_quality_pct:.1f}%' if e.overall_quality_pct is not None else '—'}</strong></td>"
            f"{''.join(probe_cells)}"
            f"</tr>"
        )

    drilldown_blocks: List[str] = []
    if raw_reports:
        for rep in raw_reports:
            if not rep.quality:
                continue
            case_rows: List[str] = []
            for suite_name, suite in rep.quality.suites.items():
                for c in suite.cases:
                    status_cls = "good" if c.passed else "bad"
                    status_txt = "PASS" if c.passed else "FAIL"
                    case_rows.append(
                        f"<tr><td>{_esc(suite_name)}</td><td><code>{_esc(c.case_id)}</code></td>"
                        f'<td class="{status_cls}">{status_txt}</td>'
                        f"<td>{c.latency_ms:.0f} ms</td>"
                        f"<td>{_esc(c.failure_reason or '—')}</td></tr>"
                    )
            drilldown_blocks.append(
                f"<details><summary><strong>{_esc(rep.label)}</strong> — "
                f"{rep.quality.passed_cases}/{rep.quality.total_cases} probe cases passed</summary>"
                f'<table class="subtable"><thead><tr><th>Probe</th><th>Case</th><th>Status</th><th>Latency</th><th>Failure Detail</th></tr></thead>'
                f"<tbody>{''.join(case_rows)}</tbody></table></details>"
            )

    svg = _build_pareto_svg(compare)
    drilldown_section = (
        f"<section><h2>Quantization Canary Drilldown</h2>{''.join(drilldown_blocks)}</section>"
        if drilldown_blocks
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>QuantServe Truth Report — {_esc(compare.baseline_label)}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #020617; color: #e2e8f0; margin: 0; padding: 28px; line-height: 1.5; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid #1e293b; padding-bottom: 12px; margin-bottom: 24px; }}
  h1 {{ margin: 0; font-size: 1.5rem; color: #f8fafc; }}
  h2 {{ font-size: 1.1rem; color: #cbd5e1; margin: 24px 0 12px; }}
  .meta {{ font-size: 0.85rem; color: #94a3b8; }}
  .card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 18px; margin-bottom: 20px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #1e293b; white-space: nowrap; }}
  th {{ color: #94a3b8; font-weight: 600; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .pareto-svg {{ width: 100%; max-width: 760px; height: auto; display: block; margin: 0 auto; }}
  .badge {{ display: inline-block; padding: 2px 6px; border-radius: 999px; font-size: 0.7rem; font-weight: 700; margin-left: 6px; }}
  .badge.base {{ background: #0ea5e933; color: #38bdf8; }}
  .badge.pareto {{ background: #22c55e33; color: #4ade80; }}
  .good {{ color: #4ade80; font-weight: 600; }}
  .warn {{ color: #fbbf24; font-weight: 600; }}
  .bad {{ color: #f87171; font-weight: 600; }}
  details {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 10px 14px; margin-bottom: 10px; }}
  summary {{ cursor: pointer; }}
  .subtable {{ margin-top: 10px; }}
  footer {{ margin-top: 28px; color: #64748b; font-size: 0.8rem; text-align: center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>QuantServe — Quantization &amp; Serving Truth Report</h1>
    <div class="meta">Baseline: <strong>{_esc(compare.baseline_label)}</strong> · Generated {_esc(compare.created_at[:19])}Z</div>
  </header>

  <section class="card">
    <h2>Speed vs. Quality Pareto Frontier</h2>
    {svg}
  </section>

  <section class="card">
    <h2>Serving SLOs &amp; Quality Retention Matrix</h2>
    <table>
      <thead>
        <tr>
          <th>Run</th><th>Quant</th><th>P95 TTFT</th><th>P95 TPOT</th>
          <th>Out tok/s</th><th>Goodput (rps)</th><th>Peak VRAM</th><th>$/1M Out</th><th>Quality</th>
          {th_probes}
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </section>

  {drilldown_section}

  <footer>Generated by QuantServe v{__version__} — Measured Serving SLOs &amp; Deterministic Quantization Canaries.</footer>
</div>
</body>
</html>
"""
