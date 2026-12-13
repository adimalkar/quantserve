"""Tests for GPU catalog, name matching, and zero-torch hardware probing."""
from __future__ import annotations

import json
import subprocess
from unittest.mock import patch

import pytest

from quantserve.hardware.catalog import GPU_CATALOG, get_gpu_spec, list_gpu_keys, match_gpu_name
from quantserve.hardware.probe import probe_hardware, sample_nvidia_smi


def test_catalog_has_broad_coverage_and_aliases():
    keys = list_gpu_keys()
    assert len(keys) >= 30
    assert "h100_sxm" in keys
    assert "l40s" in keys
    assert "rtx_4090" in keys
    assert "mi300x" in keys
    assert "m4_max_128gb" in keys

    h100 = get_gpu_spec("h100", gpu_count=4)
    assert h100.key == "h100_sxm"
    assert h100.total_vram_gb == 320.0
    assert h100.supports_fp8 is True

    # Verify cloning does not mutate global catalog
    assert GPU_CATALOG["h100_sxm"].gpu_count == 1


def test_unknown_preset_raises_helpful_error():
    with pytest.raises(ValueError, match="Unknown GPU preset"):
        get_gpu_spec("nonexistent_gpu_999")
    # Shorthand rtx4050 resolves directly, and close typos suggest the right preset (#61)
    assert get_gpu_spec("rtx4050").key == "rtx_4050_laptop"
    with pytest.raises(ValueError, match="Did you mean:.*rtx_4050_laptop"):
        get_gpu_spec("rtx_4050_mob")


def test_gpu_name_boundary_matching():
    a100_40 = match_gpu_name("NVIDIA A100-PCIE-40GB", vram_gb=40.0)
    assert a100_40 is not None and a100_40.key == "a100_40gb"

    a100_80 = match_gpu_name("NVIDIA A100-SXM4-80GB", vram_gb=80.0)
    assert a100_80 is not None and a100_80.key == "a100_80gb"

    l40s = match_gpu_name("NVIDIA L40S")
    assert l40s is not None and l40s.key == "l40s"

    rtx4050 = match_gpu_name("NVIDIA GeForce RTX 4050 Laptop GPU")
    assert rtx4050 is not None and rtx4050.key == "rtx_4050_laptop"


def test_sample_nvidia_smi_parses_real_and_na_fields():
    fake_stdout = "0, 4096, 24576, 185.5, 92\n1, 2048, 24576, [N/A], 10\n"
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout=fake_stdout, stderr="")
    with patch("shutil.which", return_value="/usr/bin/nvidia-smi"), patch("subprocess.run", return_value=completed):
        samples = sample_nvidia_smi()
    assert len(samples) == 2
    assert samples[0].memory_used_mb == 4096.0
    assert samples[0].power_draw_w == 185.5
    assert samples[1].power_draw_w is None


def test_probe_hardware_nvidia_smi_multi_gpu():
    fake_stdout = "NVIDIA L40S, 46068, 8.9\nNVIDIA L40S, 46068, 8.9\n"
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout=fake_stdout, stderr="")
    with patch("shutil.which", return_value="/usr/bin/nvidia-smi"), patch("subprocess.run", return_value=completed):
        spec = probe_hardware()
    assert spec.source == "nvidia-smi"
    assert spec.gpu_count == 2
    assert spec.supports_fp8 is True
    assert spec.vram_gb == pytest.approx(46068 / 1024.0, rel=1e-2)


def test_probe_hardware_cpu_fallback():
    with patch("shutil.which", return_value=None), patch("platform.system", return_value="Linux"):
        spec = probe_hardware()
    assert spec.source == "cpu-fallback"
    assert spec.vendor == "cpu"
    assert spec.supports_fp8 is False


def test_probe_rocm_smi_groups_only_matching_cards():
    payload = {
        "system": {"Driver version": "test"},
        "card0": {"Card Series": "AMD Instinct MI300X", "VRAM Total Memory (B)": str(191 * 1024**3)},
        "card1": {"Card Series": "AMD Radeon RX 7900 XTX", "VRAM Total Memory (B)": 24 * 1024**3},
        "card3": {"Card Series": "AMD Instinct MI300X", "VRAM Total Memory (B)": 190 * 1024**3},
    }
    proc = subprocess.CompletedProcess([], 0, stdout=json.dumps(payload))
    with patch("shutil.which", side_effect=lambda cmd: cmd if cmd == "rocm-smi" else None), \
            patch("subprocess.run", return_value=proc) as run:
        spec = probe_hardware()
        run.assert_called_once_with(
            ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"],
            capture_output=True, text=True, timeout=3.0, check=False,
        )
        assert probe_hardware(gpu_count=1).gpu_count == 1
        assert probe_hardware(preset="h100").source == "catalog"
        assert run.call_count == 2
    assert (spec.vendor, spec.source, spec.key) == ("amd", "rocm-smi", "mi300x")
    assert spec.supports_fp8 and spec.name == "AMD Instinct MI300X"
    assert (spec.gpu_count, spec.vram_gb, spec.total_vram_gb) == (2, 190, 380)
    assert GPU_CATALOG["mi300x"].vram_gb == 192


def test_probe_rocm_smi_skips_incomplete_records_without_joining_different_cards():
    payload = {
        "card0": {"Card Series": "AMD Instinct MI300X"},
        "card1": {"VRAM Total Memory (B)": "68719476736"},
        "card2": {"Card Series": "AMD Radeon RX 7900 XTX", "VRAM Total Memory (B)": "25769803776"},
    }
    proc = subprocess.CompletedProcess([], 0, stdout=json.dumps(payload))
    with patch("shutil.which", side_effect=lambda cmd: cmd if cmd == "rocm-smi" else None), \
            patch("subprocess.run", return_value=proc):
        spec = probe_hardware()
    assert (spec.key, spec.gpu_count, spec.vram_gb) == ("rx_7900_xtx", 1, 24.0)
    assert not spec.supports_fp8


@pytest.mark.parametrize("result", [
    subprocess.TimeoutExpired("rocm-smi", 3),
    FileNotFoundError(),
    subprocess.CompletedProcess([], 1, stdout=""),
    subprocess.CompletedProcess([], 0, stdout="not JSON"),
    subprocess.CompletedProcess([], 0, stdout="[]"),
    subprocess.CompletedProcess([], 0, stdout=json.dumps({
        "card0": None,
        "card1": {"Card Series": "AMD Instinct MI300X", "VRAM Total Memory (B)": "N/A"},
        "card2": {"Card Series": "AMD Instinct MI300X", "VRAM Total Memory (B)": -1},
        "card3": {"Card Series": "Unknown", "VRAM Total Memory (B)": "8589934592"},
        "card4": {"Card Series": "NVIDIA L40S", "VRAM Total Memory (B)": "51539607552"},
    })),
])
def test_probe_rocm_smi_failure_falls_back_to_cpu(result):
    with patch("shutil.which", side_effect=lambda cmd: cmd if cmd == "rocm-smi" else None), \
            patch("subprocess.run", side_effect=[result]) as run, patch("platform.system", return_value="Linux"):
        assert probe_hardware().source == "cpu-fallback"
        run.assert_called_once()


def test_plan_cli_respects_detected_count_and_explicit_override(capsys):
    from quantserve.cli.main import main

    cards = {
        f"card{i}": {"Card Series": "AMD Instinct MI300X", "VRAM Total Memory (B)": "206158430208"}
        for i in range(2)
    }
    proc = subprocess.CompletedProcess([], 0, stdout=json.dumps(cards))
    args = ["plan", "Qwen/Qwen2.5-7B-Instruct", "--offline", "--json"]
    with patch("shutil.which", side_effect=lambda cmd: cmd if cmd == "rocm-smi" else None), \
            patch("subprocess.run", return_value=proc):
        assert main(args) == 0
        hardware = json.loads(capsys.readouterr().out)["hardware"]
        assert (hardware["source"], hardware["gpu_count"]) == ("rocm-smi", 2)
        assert main(args + ["--gpu-count", "1"]) == 0
        assert json.loads(capsys.readouterr().out)["hardware"]["gpu_count"] == 1
