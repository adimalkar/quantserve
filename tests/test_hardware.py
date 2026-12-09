"""Tests for GPU catalog, name matching, and zero-torch hardware probing."""
from __future__ import annotations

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
