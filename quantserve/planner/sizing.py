"""Exact analytical VRAM sizing and safe deployment configuration planner."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from quantserve.planner.exporters import export_sglang_command, export_vllm_command
from quantserve.schemas import HardwareSpec, ModelSpec, PlannedConfig, PlanResult

# Effective storage bytes per parameter including quantization metadata (scales/zeros)
QUANT_BYTES_PER_PARAM: Dict[str, float] = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.03,         # FP8 weights + per-channel/block scales
    "int8": 1.04,        # W8A8 / SmoothQuant + scales
    "awq": 0.5625,       # 4-bit weights + FP16 scale & 4-bit zero per 128-group
    "gptq": 0.5625,
    "gguf_q4_k_m": 0.58,
    "gguf_q8_0": 1.06,
}

KV_BYTES_PER_ELEM: Dict[str, float] = {
    "auto": 2.0,   # Matches BF16/FP16 activations
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "fp8_e4m3": 1.0,
    "fp8_e5m2": 1.0,
}


def bytes_per_param(quantization: str) -> float:
    q = quantization.strip().lower()
    if q in QUANT_BYTES_PER_PARAM:
        return QUANT_BYTES_PER_PARAM[q]
    if "4" in q or "awq" in q or "gptq" in q:
        return 0.5625
    if "8" in q:
        return 1.04
    if "32" in q:
        return 4.0
    return 2.0


def kv_bytes_per_element(kv_cache_dtype: str) -> float:
    kv = kv_cache_dtype.strip().lower()
    if kv in KV_BYTES_PER_ELEM:
        return KV_BYTES_PER_ELEM[kv]
    if "fp8" in kv or "int8" in kv:
        return 1.0
    if "int4" in kv:
        return 0.5
    return 2.0


def kv_bytes_per_token(model: ModelSpec, kv_cache_dtype: str = "auto") -> float:
    """Exact per-token KV-cache footprint (bytes) across all layers, supporting GQA and MLA."""
    elem_bytes = kv_bytes_per_element(kv_cache_dtype)
    if model.kv_lora_rank is not None:
        # DeepSeek Multi-head Latent Attention caches compressed latent + RoPE key vector
        rope_dim = model.qk_rope_head_dim or 64
        return float(model.num_layers * (model.kv_lora_rank + rope_dim) * elem_bytes)
    return float(2 * model.num_layers * model.num_kv_heads * model.head_dim * elem_bytes)


def estimate_vram_breakdown(
    model: ModelSpec,
    quantization: str,
    kv_cache_dtype: str,
    context_len: int,
    max_num_seqs: int,
    tensor_parallel_size: int = 1,
) -> Tuple[float, float, float, float]:
    """Return (weights_gb, kv_cache_gb, activation_overhead_gb, total_gb) across the TP group."""
    if context_len <= 0 or max_num_seqs <= 0 or tensor_parallel_size <= 0:
        raise ValueError("context_len, max_num_seqs, and tensor_parallel_size must be positive")

    weight_bytes = model.params_billion * 1e9 * bytes_per_param(quantization)
    weights_gb = weight_bytes / (1024.0 ** 3)

    kv_per_tok = kv_bytes_per_token(model, kv_cache_dtype)
    kv_bytes = max_num_seqs * context_len * kv_per_tok
    kv_gb = kv_bytes / (1024.0 ** 3)

    # CUDA context + activation scratchpad + PyTorch/vLLM allocator reserve per GPU
    per_gpu_runtime_gb = 0.6 + min(1.5, 0.04 * (weights_gb / tensor_parallel_size))
    activation_gb = per_gpu_runtime_gb * tensor_parallel_size

    total_gb = weights_gb + kv_gb + activation_gb
    return (
        round(weights_gb, 3),
        round(kv_gb, 3),
        round(activation_gb, 3),
        round(total_gb, 3),
    )


def _valid_tp_sizes(gpu_count: int) -> List[int]:
    tp = 1
    sizes: List[int] = []
    while tp <= gpu_count:
        sizes.append(tp)
        tp *= 2
    if gpu_count not in sizes and gpu_count > 1:
        sizes.append(gpu_count)
    return sizes


def build_plan(
    model: ModelSpec,
    hardware: HardwareSpec,
    context_len: int = 4096,
    target_concurrency: int = 16,
    gpu_memory_utilization: float = 0.90,
    preferred_quant: Optional[str] = None,
) -> PlanResult:
    """Analytically size valid quantization + KV-cache + TP configurations for a model & GPU."""
    effective_ctx = min(context_len, model.max_position_embeddings)

    # Candidate precision ladder ordered by quality preservation (highest precision first)
    quant_candidates = ["bf16" if hardware.supports_bf16 else "fp16"]
    if hardware.supports_fp8:
        quant_candidates.append("fp8")
    quant_candidates.append("awq")
    if preferred_quant:
        pref = preferred_quant.strip().lower()
        if pref not in quant_candidates:
            quant_candidates.insert(0, pref)
        else:
            quant_candidates.remove(pref)
            quant_candidates.insert(0, pref)

    kv_candidates = ["auto"]
    if hardware.supports_fp8:
        kv_candidates.append("fp8")

    # Ensure tensor parallel size divides num_kv_heads cleanly when > 1
    tp_options = [
        tp for tp in _valid_tp_sizes(hardware.gpu_count)
        if tp == 1 or (model.num_kv_heads % tp == 0 and model.num_attention_heads % tp == 0)
    ] or [1]

    evaluated: List[PlannedConfig] = []
    for quant in quant_candidates:
        if quant == "fp8" and not hardware.supports_fp8:
            continue
        for kv_dtype in kv_candidates:
            if kv_dtype == "fp8" and not hardware.supports_fp8:
                continue
            # Try the smallest legal group for this precision first. If none fits,
            # keep the largest legal group for the reduced-concurrency fallback.
            for tp_size in tp_options:
                usable_vram_gb = hardware.vram_gb * tp_size * gpu_memory_utilization
                weights_gb, kv_gb, act_gb, total_gb = estimate_vram_breakdown(
                    model=model,
                    quantization=quant,
                    kv_cache_dtype=kv_dtype,
                    context_len=effective_ctx,
                    max_num_seqs=target_concurrency,
                    tensor_parallel_size=tp_size,
                )
                headroom_gb = round(usable_vram_gb - total_gb, 3)
                if headroom_gb >= 0.0:
                    break
            fits = headroom_gb >= 0.0

            notes: List[str] = []
            if quant in {"bf16", "fp16"}:
                notes.append("Full 16-bit weights: zero quantization quality risk.")
            elif quant == "fp8":
                notes.append("Native FP8 Tensor Cores: ~50% weight VRAM reduction with near-lossless accuracy.")
            elif quant in {"awq", "gptq"}:
                notes.append("4-bit W4A16 weights: ~72% weight VRAM reduction; validate tool calling & coding via `quantserve bench`.")
            if kv_dtype == "fp8":
                notes.append("FP8 KV cache halves context memory; verify long-context recall via `long_context` probe.")
            if not fits:
                notes.append(f"Exceeds usable VRAM ({usable_vram_gb:.1f} GB) by {abs(headroom_gb):.2f} GB.")

            max_batched = max(2048, min(8192, effective_ctx))
            evaluated.append(
                PlannedConfig(
                    quantization=quant,
                    kv_cache_dtype=kv_dtype,
                    tensor_parallel_size=tp_size,
                    max_model_len=effective_ctx,
                    max_num_seqs=target_concurrency,
                    max_num_batched_tokens=max_batched,
                    gpu_memory_utilization=gpu_memory_utilization,
                    enable_chunked_prefill=True,
                    enable_prefix_caching=True,
                    weight_vram_gb=weights_gb,
                    kv_cache_vram_gb=kv_gb,
                    activation_overhead_gb=act_gb,
                    total_estimated_vram_gb=total_gb,
                    vram_headroom_gb=headroom_gb,
                    fits_hardware=fits,
                    notes=notes,
                )
            )

    fitting = [c for c in evaluated if c.fits_hardware]
    if fitting:
        # Prefer highest-precision config that fits cleanly (preserving quality first),
        # or preferred_quant if explicitly requested and fits.
        recommended = fitting[0]
    else:
        # Nothing fits at target_concurrency: pick lowest-VRAM candidate and compute safe max_num_seqs
        lowest = min(evaluated, key=lambda c: c.total_estimated_vram_gb)
        tp_size = lowest.tensor_parallel_size
        usable_vram_gb = hardware.vram_gb * tp_size * gpu_memory_utilization
        kv_per_seq_gb = (kv_bytes_per_token(model, lowest.kv_cache_dtype) * effective_ctx) / (1024.0 ** 3)
        remaining_for_kv = usable_vram_gb - lowest.weight_vram_gb - lowest.activation_overhead_gb
        if remaining_for_kv > 0 and kv_per_seq_gb > 0:
            safe_seqs = max(1, int(math.floor(remaining_for_kv / kv_per_seq_gb)))
            w_gb, kv_gb, act_gb, tot_gb = estimate_vram_breakdown(
                model, lowest.quantization, lowest.kv_cache_dtype, effective_ctx, safe_seqs, tp_size
            )
            recommended = lowest.model_copy(
                update={
                    "max_num_seqs": safe_seqs,
                    "weight_vram_gb": w_gb,
                    "kv_cache_vram_gb": kv_gb,
                    "activation_overhead_gb": act_gb,
                    "total_estimated_vram_gb": tot_gb,
                    "vram_headroom_gb": round(usable_vram_gb - tot_gb, 3),
                    "fits_hardware": (usable_vram_gb - tot_gb) >= 0.0,
                    "notes": [
                        f"Reduced max_num_seqs from {target_concurrency} to {safe_seqs} to fit within {usable_vram_gb:.1f} GB usable VRAM.",
                        *lowest.notes[:1],
                    ],
                }
            )
        else:
            recommended = lowest

    alternatives = [c for c in evaluated if c != recommended]

    return PlanResult(
        model=model,
        hardware=hardware,
        context_len=effective_ctx,
        target_concurrency=target_concurrency,
        recommended=recommended,
        alternatives=alternatives,
        vllm_command=export_vllm_command(model.model_id, recommended),
        sglang_command=export_sglang_command(model.model_id, recommended),
    )
