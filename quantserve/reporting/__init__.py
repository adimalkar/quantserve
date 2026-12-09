"""Comparison, Pareto frontier analysis, and Markdown/HTML report generators."""
from quantserve.reporting.compare import compare_reports, load_bench_report
from quantserve.reporting.html_report import render_html_report
from quantserve.reporting.markdown import render_compare_markdown, render_gate_markdown

__all__ = [
    "compare_reports",
    "load_bench_report",
    "render_compare_markdown",
    "render_gate_markdown",
    "render_html_report",
]
