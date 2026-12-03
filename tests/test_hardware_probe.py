"""Unit tests for GPU hardware probing and specification detection."""
from types import SimpleNamespace
import pytest
import torch
from quantserve.advisor.hardware_probe import HardwareProber, HARDWARE_PRESETS, HardwareProfile


def test_hardware_prober_presets():
    ada = HardwareProber.probe(override_preset="ada_4050")
    assert ada.total_vram_gb == 6.0
    assert ada.memory_bandwidth_gbs == 192.0
    assert ada.supports_fp8 is True
    assert ada.supports_sparse_tensor_cores is True

    a10 = HardwareProber.probe(override_preset="a10g")
    assert a10.total_vram_gb == 24.0
    assert a10.supports_fp8 is False  # Ampere has no native FP8
    assert a10.supports_sparse_tensor_cores is True

    h100 = HardwareProber.probe(override_preset="h100")
    assert h100.total_vram_gb == 80.0
    assert h100.memory_bandwidth_gbs == 3350.0
    assert h100.supports_fp8 is True


def test_hardware_prober_auto_detect():
    hw = HardwareProber.probe()
    assert isinstance(hw, HardwareProfile)
    assert hw.total_vram_gb > 0.0
    assert hw.memory_bandwidth_gbs > 0.0
    assert len(hw.supported_precisions) >= 2


def _mock_cuda_device(monkeypatch, name: str, capability: tuple, vram_gb: float) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx: name)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx: capability)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(total_memory=int(vram_gb * (1024 ** 3))),
    )


def test_hardware_prober_does_not_mutate_presets(monkeypatch):
    orig_name = HARDWARE_PRESETS["ada_4050"].name
    orig_vram = HARDWARE_PRESETS["ada_4050"].total_vram_gb
    orig_precisions = list(HARDWARE_PRESETS["ada_4050"].supported_precisions)

    _mock_cuda_device(monkeypatch, "Custom RTX 4050 Mobile", (8, 9), 5.75)
    probed = HardwareProber.probe()
    assert probed.name == "Custom RTX 4050 Mobile"
    assert probed.total_vram_gb == pytest.approx(5.75)
    assert HARDWARE_PRESETS["ada_4050"].name == orig_name
    assert HARDWARE_PRESETS["ada_4050"].total_vram_gb == orig_vram

    preset_copy = HardwareProber.probe(override_preset="ada_4050")
    preset_copy.name = "Mutated"
    preset_copy.supported_precisions.append("fp4")
    assert HARDWARE_PRESETS["ada_4050"].name == orig_name
    assert HARDWARE_PRESETS["ada_4050"].supported_precisions == orig_precisions


@pytest.mark.parametrize(
    "device_name,capability,vram_gb,expected_bw,expected_fp8,expected_rate",
    [
        ("NVIDIA A100-SXM4-80GB", (8, 0), 80.0, 192.0, False, 0.0),
        ("NVIDIA L40S", (8, 9), 48.0, 192.0, True, 0.0),
        ("NVIDIA A10G", (8, 6), 24.0, 600.0, False, 0.45),
        ("NVIDIA L4", (8, 9), 24.0, 300.0, True, 0.40),
        ("NVIDIA H100 SXM5 80GB", (9, 0), 80.0, 3350.0, True, 2.50),
    ],
)
def test_hardware_prober_cuda_name_boundary_matching(
    monkeypatch,
    device_name,
    capability,
    vram_gb,
    expected_bw,
    expected_fp8,
    expected_rate,
):
    _mock_cuda_device(monkeypatch, device_name, capability, vram_gb)
    hw = HardwareProber.probe()

    assert hw.name == device_name
    assert hw.compute_capability == f"{capability[0]}.{capability[1]}"
    assert hw.total_vram_gb == pytest.approx(vram_gb)
    assert hw.memory_bandwidth_gbs == expected_bw
    assert hw.supports_fp8 is expected_fp8
    assert hw.hourly_rate_usd == expected_rate
    assert HARDWARE_PRESETS["a10g"].name == "NVIDIA A10G"
    assert HARDWARE_PRESETS["l4"].name == "NVIDIA L4"


def test_hardware_prober_override_validation():
    auto_hw = HardwareProber.probe(override_preset="auto")
    assert isinstance(auto_hw, HardwareProfile)

    with pytest.raises(ValueError, match="Unknown hardware preset"):
        HardwareProber.probe(override_preset="nonexistent_gpu")
