"""Validation utilities for deployment configurations against GPU hardware limits."""
import math
from typing import Any, Dict, Optional, Tuple
from quantserve.advisor.config_space import DeploymentConfig, estimate_vram_gb
from quantserve.advisor.hardware_probe import HardwareProfile


class DeploymentValidator:
    """Validates that a deployment configuration is structurally and physically valid for target hardware."""

    @staticmethod
    def validate(
        config: DeploymentConfig,
        hardware: HardwareProfile,
        param_count: float,
        context_len: int = 2048,
        model_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        # 1. Structural and numerical bounds checks
        if not math.isfinite(param_count) or param_count <= 0:
            return False, "Parameter count must be a finite positive value."
        if context_len <= 0:
            return False, "Context length must be positive."
        if config.max_num_seqs <= 0:
            return False, "max_num_seqs must be positive."
        if config.max_num_batched_tokens <= 0:
            return False, "max_num_batched_tokens must be positive."
        if not math.isfinite(config.gpu_memory_utilization) or not (0.0 < config.gpu_memory_utilization <= 1.0):
            return False, "gpu_memory_utilization must be in (0.0, 1.0]."
        if not math.isfinite(hardware.total_vram_gb) or hardware.total_vram_gb <= 0:
            return False, "Hardware total_vram_gb must be a finite positive value."

        # 2. Precision checks
        supported = {p.lower() for p in hardware.supported_precisions}
        if config.quantization.lower() not in supported:
            return False, f"Quantization '{config.quantization}' not supported on {hardware.name}"

        if "fp8" in config.kv_cache_precision.lower() and not hardware.supports_fp8:
            return False, f"FP8 KV-cache not supported on {hardware.arch} (requires Ada/Hopper+)"

        # 3. Model-aware memory limit check
        try:
            est_vram = estimate_vram_gb(
                config,
                param_count=param_count,
                context_len=context_len,
                model_metadata=model_metadata,
            )
        except ValueError as exc:
            return False, str(exc)

        max_vram = hardware.total_vram_gb * config.gpu_memory_utilization

        if est_vram > max_vram:
            return False, f"Estimated VRAM ({est_vram:.2f} GB) exceeds usable VRAM limit ({max_vram:.2f} GB)"

        return True, "Configuration is physically valid."
