"""Unit tests for configuration space pruning and deployment optimization."""
import pytest
from quantserve.advisor.config_space import ConfigurationSpace, DeploymentConfig
from quantserve.advisor.hardware_probe import HARDWARE_PRESETS
from quantserve.advisor.optimizer import DeploymentOptimizer


def test_config_space_generation_and_pruning():
    space = ConfigurationSpace()
    all_cands = space.generate_all_candidates()
    assert len(all_cands) >= 100

    ada_hw = HARDWARE_PRESETS["ada_4050"]  # 6GB VRAM
    # For a 3B model (~3.21e9 params): 3B in FP16 takes ~6.4GB, which exceeds 6GB VRAM!
    valid_cands = space.prune_for_hardware(all_cands, ada_hw, param_count=3.21e9)

    # All FP16 configs should be pruned for a 3B model on 6GB VRAM
    for c in valid_cands:
        assert c.quantization != "fp16"
        assert c.quantization in ("int4_awq", "int4_gptq", "fp8_e4m3", "int8_smoothquant")


def test_deployment_optimizer_recommendation():
    optimizer = DeploymentOptimizer()
    ada_hw = HARDWARE_PRESETS["ada_4050"]

    workload = {
        "avg_prompt_tokens": 300.0,
        "avg_output_tokens": 64.0,
        "concurrency": 8,
        "request_rate": 5.0,
        "slo_ttft_ms": 650.0,
        "slo_tpot_ms": 40.0,
    }

    rec = optimizer.recommend(
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        hardware=ada_hw,
        workload=workload,
        p95_ttft_max_ms=650.0,
        p95_tpot_max_ms=40.0,
        quality_retention_min=0.98,
        objective="minimize_latency",
    )

    assert rec.recommended_config is not None
    assert rec.total_candidates > 0
    assert rec.prediction.ttft.point > 0.0
    assert rec.prediction.tpot.point > 0.0
    assert rec.quality_retention_pct >= 98.0
    assert "vllm serve" in rec.generate_vllm_command()
    assert len(rec.explanation) > 20


def test_optimizer_preserves_vram_and_quality_when_latency_slo_infeasible():
    optimizer = DeploymentOptimizer()
    ada_hw = HARDWARE_PRESETS["ada_4050"]

    rec = optimizer.recommend(
        model_name="Qwen/Qwen2.5-3B-Instruct",
        hardware=ada_hw,
        workload={
            "avg_prompt_tokens": 512.0,
            "avg_output_tokens": 64.0,
            "concurrency": 8,
            "request_rate": 4.0,
        },
        model_metadata={
            "params_billion": 3.21,
            "num_layers": 28,
            "hidden_size": 3072,
            "num_kv_heads": 8,
            "num_heads": 32,
        },
        p95_ttft_max_ms=10.0,
        p95_tpot_max_ms=45.0,
        quality_retention_min=0.992,
        objective="maximize_throughput",
    )

    assert rec.quality_retention_pct >= 99.2
    assert rec.prediction.peak_vram_gb <= ada_hw.total_vram_gb * rec.recommended_config.gpu_memory_utilization
    # Predictor must evaluate SLO against p95_ttft_max_ms=10.0, not default 500ms
    assert rec.prediction.slo_probability_pct < 50.0


def test_optimizer_fallback_respects_supported_precisions():
    from quantserve.advisor.hardware_probe import HardwareProfile

    optimizer = DeploymentOptimizer()
    cpu_hw = HardwareProfile(
        name="Generic CPU",
        arch="x86_64",
        compute_capability="0.0",
        total_vram_gb=16.0,
        memory_bandwidth_gbs=50.0,
        fp16_tflops=2.0,
        fp8_tflops=0.0,
        int8_tops=4.0,
        sparse_fp16_tflops=0.0,
        hourly_rate_usd=0.0,
        supports_fp8=False,
        supports_sparse_tensor_cores=False,
        supported_precisions=["fp16", "int8_smoothquant"],
    )

    rec = optimizer.recommend(
        model_name="meta-llama/Llama-3.1-70B",
        hardware=cpu_hw,
        workload={"avg_prompt_tokens": 256.0, "avg_output_tokens": 64.0, "concurrency": 4, "request_rate": 1.0},
        model_metadata={"params_billion": 70.0, "num_layers": 80, "hidden_size": 8192, "num_kv_heads": 8, "num_heads": 64},
    )

    assert rec.recommended_config.quantization in cpu_hw.supported_precisions
    assert rec.recommended_config.quantization == "int8_smoothquant"
    assert rec.recommended_config.kv_cache_precision != "fp8"
    assert "73.4%" not in rec.explanation
    assert "~50.0%" in rec.explanation


def test_optimizer_explanation_matches_fp16_precision():
    space = ConfigurationSpace(
        quantizations=["fp16"],
        kv_cache_precisions=["fp16"],
        max_num_seqs_list=[4],
        max_batched_tokens_list=[512],
        chunked_prefill_options=[True],
    )
    optimizer = DeploymentOptimizer(config_space=space)
    h100 = HARDWARE_PRESETS["h100"]

    rec = optimizer.recommend(
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        hardware=h100,
        workload={"avg_prompt_tokens": 128.0, "avg_output_tokens": 32.0, "concurrency": 4, "request_rate": 2.0},
        model_metadata={"params_billion": 0.5, "num_layers": 16, "hidden_size": 1024, "num_kv_heads": 8, "num_heads": 16},
    )

    assert rec.recommended_config.quantization == "fp16"
    assert "73.4%" not in rec.explanation
    assert "16-bit weight precision" in rec.explanation


def test_vram_estimation_uses_model_kv_geometry_and_precision_widths():
    from quantserve.advisor.config_space import (
        bytes_per_param,
        estimate_vram_gb,
        kv_bytes_per_token,
    )

    assert bytes_per_param("fp16") == pytest.approx(2.0)
    assert bytes_per_param("BF16") == pytest.approx(2.0)
    assert bytes_per_param("fp8_e4m3") == pytest.approx(1.0)
    assert bytes_per_param("int8_smoothquant") == pytest.approx(1.0)
    assert bytes_per_param("w8a8") == pytest.approx(1.0)
    assert bytes_per_param("sparse_2_4") == pytest.approx(1.0)
    assert bytes_per_param("int4_awq") == pytest.approx(0.5)
    assert bytes_per_param("w4a16") == pytest.approx(0.5)

    # Default 1B geometry: 16 layers * 8 kv_heads * 64 head_dim * 2 * 2B = 32,768 B/token
    assert kv_bytes_per_token(kv_cache_precision="fp16") == pytest.approx(32768.0)
    assert kv_bytes_per_token(kv_cache_precision="int8") == pytest.approx(16384.0)

    # Llama-3.2-3B geometry: 28 layers, 8 kv_heads, hidden_size=3072, num_heads=24 -> head_dim=128
    meta_3b = {
        "params_billion": 3.21,
        "num_layers": 28,
        "hidden_size": 3072,
        "num_kv_heads": 8,
        "num_heads": 24,
    }
    assert kv_bytes_per_token(meta_3b, "fp16") == pytest.approx(114688.0)
    assert kv_bytes_per_token(meta_3b, "int8") == pytest.approx(57344.0)

    # Explicit head_dim overrides hidden_size // num_heads (e.g. Gemma/Qwen3 style)
    meta_explicit = {"num_layers": 28, "num_kv_heads": 8, "hidden_size": 3072, "num_heads": 24, "head_dim": 128}
    assert kv_bytes_per_token(meta_explicit, "int8") == pytest.approx(57344.0)

    space = ConfigurationSpace(
        quantizations=["int4_awq"],
        kv_cache_precisions=["int8"],
        max_num_seqs_list=[8, 16, 32, 64],
        max_batched_tokens_list=[2048],
        chunked_prefill_options=[True],
    )
    ada_hw = HARDWARE_PRESETS["ada_4050"]  # 6 GB VRAM -> 5.4 GB usable at 0.90
    valid_3b = space.prune_for_hardware(
        space.generate_all_candidates(),
        ada_hw,
        param_count=3.21e9,
        context_len=2048,
        model_metadata=meta_3b,
    )
    surviving_seqs = {c.max_num_seqs for c in valid_3b}
    # 3B INT4 + INT8 KV at seq=32/64 exceeds 5.4 GB when true 56 KB/token KV geometry is used
    assert surviving_seqs == {8, 16}
    for cfg in valid_3b:
        assert estimate_vram_gb(cfg, 3.21e9, context_len=2048, model_metadata=meta_3b) <= ada_hw.total_vram_gb * 0.90


def test_optimizer_passes_model_metadata_and_long_context_to_pruner():
    from quantserve.deployment.validation import DeploymentValidator

    optimizer = DeploymentOptimizer()
    ada_hw = HARDWARE_PRESETS["ada_4050"]
    meta_3b = {
        "params_billion": 3.21,
        "num_layers": 28,
        "hidden_size": 3072,
        "num_kv_heads": 8,
        "num_heads": 24,
    }
    workload = {
        "avg_prompt_tokens": 3200.0,
        "avg_output_tokens": 896.0,  # 4096 total context > default 2048
        "concurrency": 8,
        "request_rate": 2.0,
    }

    rec = optimizer.recommend(
        model_name="meta-llama/Llama-3.2-3B",
        hardware=ada_hw,
        workload=workload,
        model_metadata=meta_3b,
        p95_ttft_max_ms=1500.0,
        p95_tpot_max_ms=60.0,
        quality_retention_min=0.98,
    )

    is_valid, msg = DeploymentValidator.validate(
        rec.recommended_config,
        ada_hw,
        param_count=3.21e9,
        context_len=4096,
        model_metadata=meta_3b,
    )
    assert is_valid is True, msg
    assert rec.recommended_config.max_num_seqs <= 8


def test_config_space_pruning_supports_w4a16_sparse_and_case_insensitive_fp8_kv():
    from quantserve.advisor.hardware_probe import HardwareProfile

    hw = HardwareProfile(
        name="Custom Ampere",
        arch="Ampere (sm_86)",
        compute_capability="8.6",
        total_vram_gb=4.0,
        memory_bandwidth_gbs=400.0,
        fp16_tflops=50.0,
        fp8_tflops=0.0,
        int8_tops=100.0,
        sparse_fp16_tflops=100.0,
        hourly_rate_usd=0.3,
        supports_fp8=False,
        supports_sparse_tensor_cores=True,
        supported_precisions=["fp16", "w4a16", "sparse_2_4"],
    )
    space = ConfigurationSpace(
        quantizations=["fp16", "w4a16", "sparse_2_4"],
        kv_cache_precisions=["int8", "FP8_E4M3"],
        max_num_seqs_list=[8],
        max_batched_tokens_list=[1024],
        chunked_prefill_options=[True],
    )
    # 2.5B model: FP16 (~4.66 GB) exceeds 3.6 GB limit; sparse_2_4 (~2.33 GB) and w4a16 (~1.16 GB) fit
    valid = space.prune_for_hardware(space.generate_all_candidates(), hw, param_count=2.5e9)
    assert {c.quantization for c in valid} == {"w4a16", "sparse_2_4"}
    assert all(c.kv_cache_precision == "int8" for c in valid)
