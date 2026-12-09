"""Tests for pure-Python workload analysis/drift and end-to-end CLI workflows."""
from __future__ import annotations

import json
from pathlib import Path

from quantserve.cli.main import main as cli_main
from quantserve.workload.drift import WorkloadDriftDetector
from quantserve.workload.fingerprint import WorkloadFingerprinter
from quantserve.workload.trace_parser import TraceParser, TraceRecord
from tests.test_bench_integration import _start_local_openai_server


def test_pure_python_workload_fingerprint_and_drift():
    base = [TraceRecord(timestamp_s=float(i), input_tokens=120, output_tokens=60) for i in range(40)]
    same = [TraceRecord(timestamp_s=float(i), input_tokens=120, output_tokens=60) for i in range(40)]
    shifted_prompt = [TraceRecord(timestamp_s=float(i), input_tokens=3000, output_tokens=60) for i in range(40)]
    shifted_output = [TraceRecord(timestamp_s=float(i), input_tokens=120, output_tokens=800) for i in range(40)]

    fp = WorkloadFingerprinter.analyze(shifted_prompt)
    assert fp.recommended_profile == "rag"
    assert fp.avg_prompt_tokens == 3000.0

    # Identical traces => no drift
    d_same = WorkloadDriftDetector.compare(base, same)
    assert d_same.drift_detected is False

    # Constant-baseline prompt shift => drift detected
    d_prompt = WorkloadDriftDetector.compare(base, shifted_prompt)
    assert d_prompt.drift_detected is True
    assert d_prompt.js_divergence_prompt > 0.25

    # Output-only shift => drift detected
    d_output = WorkloadDriftDetector.compare(base, shifted_output)
    assert d_output.drift_detected is True
    assert d_output.js_divergence_output > 0.25


def test_cli_end_to_end_pipeline(tmp_path: Path, capsys):
    # 1. hardware --list --json
    assert cli_main(["hardware", "--list", "--json"]) == 0
    hw_list = json.loads(capsys.readouterr().out)
    assert "h100_sxm" in hw_list["gpus"]

    # 2. plan --offline --export-format docker
    docker_out = tmp_path / "docker-compose.yml"
    assert (
        cli_main(
            [
                "plan",
                "Qwen/Qwen2.5-14B-Instruct",
                "--gpu",
                "l40s",
                "--offline",
                "--export-format",
                "docker",
                "--export-output",
                str(docker_out),
                "--json",
            ]
        )
        == 0
    )
    plan_json = json.loads(capsys.readouterr().out)
    assert plan_json["measurement_type"] == "analytical_estimate"
    assert plan_json["recommended"]["fits_hardware"] is True
    assert docker_out.is_file()

    # 3. bench against two real local servers (healthy baseline + degraded candidate)
    base_srv, base_url = _start_local_openai_server(mode="healthy", token_delay_s=0.002)
    cand_srv, cand_url = _start_local_openai_server(mode="degraded", token_delay_s=0.001)
    base_rep = tmp_path / "baseline.json"
    cand_rep = tmp_path / "candidate.json"
    try:
        assert (
            cli_main(
                [
                    "bench",
                    base_url,
                    "--label",
                    "FP8 Baseline",
                    "--quant",
                    "fp8",
                    "--requests",
                    "4",
                    "--warmup",
                    "1",
                    "--concurrency",
                    "2",
                    "--no-gpu-telemetry",
                    "--output",
                    str(base_rep),
                    "--json",
                ]
            )
            == 0
        )
        capsys.readouterr()

        assert (
            cli_main(
                [
                    "bench",
                    cand_url,
                    "--label",
                    "Broken Q4",
                    "--quant",
                    "awq",
                    "--requests",
                    "4",
                    "--warmup",
                    "1",
                    "--concurrency",
                    "2",
                    "--no-gpu-telemetry",
                    "--output",
                    str(cand_rep),
                    "--json",
                ]
            )
            == 0
        )
        capsys.readouterr()
    finally:
        base_srv.shutdown()
        base_srv.server_close()
        cand_srv.shutdown()
        cand_srv.server_close()

    # 4. compare --html --markdown
    html_out = tmp_path / "pareto.html"
    md_out = tmp_path / "compare.md"
    assert cli_main(["compare", str(base_rep), str(cand_rep), "--html", str(html_out), "--markdown", str(md_out)]) == 0
    capsys.readouterr()
    assert html_out.is_file() and "<svg" in html_out.read_text(encoding="utf-8")
    assert md_out.is_file() and "FP8 Baseline" in md_out.read_text(encoding="utf-8")

    # 5. gate: baseline vs baseline MUST PASS (exit 0); baseline vs broken Q4 MUST FAIL (exit 1)
    assert cli_main(["gate", "--baseline", str(base_rep), "--candidate", str(base_rep)]) == 0
    capsys.readouterr()

    gate_md = tmp_path / "gate.md"
    assert cli_main(["gate", "--baseline", str(base_rep), "--candidate", str(cand_rep), "--markdown", str(gate_md)]) == 1
    capsys.readouterr()
    assert "❌ FAIL" in gate_md.read_text(encoding="utf-8")

    # 6. analyze on existing repo trace files
    assert cli_main(["analyze", "traces/rag_assistant.jsonl", "--compare-baseline", "traces/coding_assistant.jsonl", "--json"]) == 0
    an_json = json.loads(capsys.readouterr().out)
    assert an_json["fingerprint"]["total_requests"] > 0
    assert an_json["drift"]["drift_detected"] is True
