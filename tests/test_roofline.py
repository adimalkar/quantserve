"""Unit tests for Roofline model and operational intensity."""
import pytest
from src.analysis.roofline import RooflineModel


def test_roofline_model_ridge_points():
    # Model RTX 4050: 192 GB/s, 36 TFLOPs FP16
    model = RooflineModel(
        memory_bandwidth_gbs=192.0,
        peak_fp16_tflops=36.0,
        peak_int8_tops=72.0,
        peak_fp8_tflops=72.0,
    )

    # Ridge point = 36e12 / 192e9 = 187.5 FLOPs / Byte
    assert pytest.approx(model.ridge_point_fp16, abs=0.1) == 187.5
    # Ridge point for FP8/INT8 = 72e12 / 192e9 = 375.0 FLOPs / Byte
    assert pytest.approx(model.ridge_point_fp8, abs=0.1) == 375.0


def test_decode_operational_intensity_and_prefill_flip():
    model = RooflineModel(memory_bandwidth_gbs=192.0, peak_fp16_tflops=36.0)

    # Decode at batch 1 for 1.23B param model: heavily memory-bandwidth bound
    pt_b1 = model.compute_decode_point(batch_size=1, param_count=1.23e9, precision="fp16")
    assert pt_b1.execution_bound == "Memory Bandwidth Bound"
    assert pt_b1.operational_intensity < 5.0  # ~1.0 FLOP/byte

    # Prefill with 512 tokens: Operational Intensity = 2 * 512 / 2 = 512 FLOPs/Byte > 187.5 Ridge Point
    pt_prefill = model.compute_prefill_point(prompt_len=512, param_count=1.23e9, precision="fp16")
    assert pt_prefill.execution_bound == "Compute Bound"
    assert pt_prefill.operational_intensity > model.ridge_point_fp16


def test_prefill_precision_ceilings_and_int4_bytes():
    model = RooflineModel(
        memory_bandwidth_gbs=192.0,
        peak_fp16_tflops=36.0,
        peak_int8_tops=72.0,
        peak_fp8_tflops=72.0,
    )
    params = 1.23e9

    # INT4 uses 0.5 B/param -> OI = 2 * 128 / 0.5 = 512 FLOPs/B (Compute Bound on FP16 Tensor Cores)
    pt_int4 = model.compute_prefill_point(prompt_len=128, param_count=params, precision="int4_awq")
    assert pytest.approx(pt_int4.bytes_transferred, rel=1e-6) == 0.5 * params
    assert pytest.approx(pt_int4.operational_intensity, rel=1e-6) == 512.0
    assert pt_int4.execution_bound == "Compute Bound"
    assert pytest.approx(pt_int4.attainable_performance_tflops, rel=1e-6) == 36.0

    # FP8 at prompt_len=128: OI = 256 FLOPs/B, between FP16 ridge (187.5) and FP8 ridge (375.0)
    pt_fp8_bw = model.compute_prefill_point(prompt_len=128, param_count=params, precision="fp8_e4m3")
    assert pytest.approx(pt_fp8_bw.operational_intensity, rel=1e-6) == 256.0
    assert pt_fp8_bw.execution_bound == "Memory Bandwidth Bound"
    assert pytest.approx(pt_fp8_bw.attainable_performance_tflops, rel=1e-6) == 256.0 * 0.192

    # FP8 and INT8 at prompt_len=512: OI = 1024 FLOPs/B > 375.0 -> Compute Bound at 72 TFLOPS/TOPS
    pt_fp8_compute = model.compute_prefill_point(prompt_len=512, param_count=params, precision="FP8_E4M3")
    assert pt_fp8_compute.execution_bound == "Compute Bound"
    assert pytest.approx(pt_fp8_compute.attainable_performance_tflops, rel=1e-6) == 72.0

    pt_int8_compute = model.compute_prefill_point(prompt_len=512, param_count=params, precision="int8_smoothquant")
    assert pt_int8_compute.execution_bound == "Compute Bound"
    assert pytest.approx(pt_int8_compute.attainable_performance_tflops, rel=1e-6) == 72.0

    # Case-insensitive FP16 matches lowercase fp16
    pt_fp16_upper = model.compute_prefill_point(prompt_len=512, param_count=params, precision="FP16")
    assert pytest.approx(pt_fp16_upper.bytes_transferred, rel=1e-6) == 2.0 * params
    assert pytest.approx(pt_fp16_upper.attainable_performance_tflops, rel=1e-6) == 36.0


def test_roofline_input_validation():
    with pytest.raises(ValueError, match="memory_bandwidth_gbs"):
        RooflineModel(memory_bandwidth_gbs=0.0)
    with pytest.raises(ValueError, match="peak_fp16_tflops"):
        RooflineModel(peak_fp16_tflops=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        RooflineModel(peak_fp8_tflops=-5.0)

    model = RooflineModel()
    with pytest.raises(ValueError, match="prompt_len"):
        model.compute_prefill_point(prompt_len=0, param_count=1e9)
    with pytest.raises(ValueError, match="batch_size"):
        model.compute_decode_point(batch_size=0, param_count=1e9, precision="fp16")
