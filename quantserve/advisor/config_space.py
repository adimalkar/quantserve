"""Search space definition and constraint-based pruning for deployment configurations."""
from dataclasses import dataclass
import math
from typing import List, Dict, Any, Optional
from quantserve.advisor.hardware_probe import HardwareProfile


def bytes_per_param(quantization: str) -> float:
    """Return average weight storage bytes per parameter for a quantization format."""
    q = quantization.strip().lower()
    if any(tok in q for tok in ("int4", "w4a16", "awq", "gptq")):
        return 0.5
    if any(tok in q for tok in ("fp8", "int8", "w8a8", "sparse")):
        return 1.0
    if "fp32" in q or "float32" in q:
        return 4.0
    return 2.0


def kv_bytes_per_element(kv_cache_precision: str) -> float:
    """Return KV-cache storage bytes per scalar element for a cache precision."""
    kv = kv_cache_precision.strip().lower()
    if "int4" in kv:
        return 0.5
    if "int8" in kv or "fp8" in kv:
        return 1.0
    if "fp32" in kv or "float32" in kv:
        return 4.0
    return 2.0


def kv_bytes_per_token(
    model_metadata: Optional[Dict[str, Any]] = None,
    kv_cache_precision: str = "fp16",
) -> float:
    """Compute per-token KV-cache footprint (bytes) across all layers from model geometry."""
    meta = model_metadata or {}
    num_layers = int(meta.get("num_layers", 16))
    num_kv_heads = int(meta.get("num_kv_heads", 8))

    if meta.get("head_dim") is not None:
        head_dim = int(meta["head_dim"])
    elif "hidden_size" in meta and "num_heads" in meta:
        num_heads = int(meta["num_heads"])
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        head_dim = int(meta["hidden_size"]) // num_heads
    else:
        head_dim = 64

    if num_layers <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("num_layers, num_kv_heads, and head_dim must be positive")

    return 2.0 * num_layers * num_kv_heads * head_dim * kv_bytes_per_element(kv_cache_precision)


def estimate_vram_gb(
    config: "DeploymentConfig",
    param_count: float,
    context_len: int = 2048,
    model_metadata: Optional[Dict[str, Any]] = None,
    runtime_buffer_gb: float = 0.5,
) -> float:
    """Estimate worst-case VRAM footprint (GB) for model weights, KV cache, and runtime overhead."""
    if not math.isfinite(param_count) or param_count <= 0:
        raise ValueError("param_count must be a finite positive value")
    if context_len <= 0:
        raise ValueError("context_len must be positive")
    if config.max_num_seqs <= 0:
        raise ValueError("max_num_seqs must be positive")
    if not math.isfinite(runtime_buffer_gb) or runtime_buffer_gb < 0:
        raise ValueError("runtime_buffer_gb must be a finite non-negative value")

    weight_mem_gb = (param_count * bytes_per_param(config.quantization)) / (1024.0 ** 3)
    kv_per_tok = kv_bytes_per_token(
        model_metadata=model_metadata,
        kv_cache_precision=config.kv_cache_precision,
    )
    kv_mem_gb = (config.max_num_seqs * context_len * kv_per_tok) / (1024.0 ** 3)
    return weight_mem_gb + kv_mem_gb + runtime_buffer_gb


@dataclass(frozen=True)
class DeploymentConfig:
    quantization: str
    kv_cache_precision: str
    max_num_seqs: int
    max_num_batched_tokens: int
    chunked_prefill: bool
    gpu_memory_utilization: float = 0.90

    def to_dict(self) -> Dict[str, Any]:
        return {
            "quantization": self.quantization,
            "kv_cache_precision": self.kv_cache_precision,
            "max_num_seqs": self.max_num_seqs,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "chunked_prefill": self.chunked_prefill,
            "gpu_memory_utilization": self.gpu_memory_utilization,
        }

    @property
    def id_string(self) -> str:
        return f"{self.quantization}-kv_{self.kv_cache_precision}-seq_{self.max_num_seqs}-batch_{self.max_num_batched_tokens}-cp_{int(self.chunked_prefill)}"


class ConfigurationSpace:
    """Generates the multi-dimensional candidate deployment space and prunes physical impossibilities."""

    def __init__(
        self,
        quantizations: Optional[List[str]] = None,
        kv_cache_precisions: Optional[List[str]] = None,
        max_num_seqs_list: Optional[List[int]] = None,
        max_batched_tokens_list: Optional[List[int]] = None,
        chunked_prefill_options: Optional[List[bool]] = None,
    ):
        self.quantizations = quantizations or ["fp16", "int4_awq", "fp8_e4m3", "int8_smoothquant"]
        self.kv_cache_precisions = kv_cache_precisions or ["fp16", "int8", "fp8"]
        self.max_num_seqs_list = max_num_seqs_list or [4, 8, 16, 32, 64]
        self.max_batched_tokens_list = max_batched_tokens_list or [512, 1024, 2048, 4096]
        self.chunked_prefill_options = chunked_prefill_options or [True, False]

    def generate_all_candidates(self) -> List[DeploymentConfig]:
        candidates: List[DeploymentConfig] = []
        for q in self.quantizations:
            for kv in self.kv_cache_precisions:
                for seq in self.max_num_seqs_list:
                    for bt in self.max_batched_tokens_list:
                        for cp in self.chunked_prefill_options:
                            candidates.append(
                                DeploymentConfig(
                                    quantization=q,
                                    kv_cache_precision=kv,
                                    max_num_seqs=seq,
                                    max_num_batched_tokens=bt,
                                    chunked_prefill=cp,
                                )
                            )
        return candidates

    def prune_for_hardware(
        self,
        candidates: List[DeploymentConfig],
        hardware: HardwareProfile,
        param_count: float,
        context_len: int = 2048,
        model_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[DeploymentConfig]:
        """Prunes configurations that violate hardware capability or VRAM boundaries."""
        if not math.isfinite(param_count) or param_count <= 0:
            raise ValueError("param_count must be a finite positive value")
        if context_len <= 0:
            raise ValueError("context_len must be positive")

        supported = {p.lower() for p in hardware.supported_precisions}
        valid: List[DeploymentConfig] = []

        for c in candidates:
            # 1. Structural and hardware precision support checks
            if c.max_num_seqs <= 0 or c.max_num_batched_tokens <= 0:
                continue
            if not math.isfinite(c.gpu_memory_utilization) or not (0.0 < c.gpu_memory_utilization <= 1.0):
                continue
            if c.quantization.lower() not in supported:
                continue
            if "fp8" in c.kv_cache_precision.lower() and not hardware.supports_fp8:
                continue

            # 2. Model-aware VRAM footprint estimate
            est_peak_vram_gb = estimate_vram_gb(
                c,
                param_count=param_count,
                context_len=context_len,
                model_metadata=model_metadata,
            )

            if est_peak_vram_gb > (hardware.total_vram_gb * c.gpu_memory_utilization):
                continue

            valid.append(c)

        return valid
