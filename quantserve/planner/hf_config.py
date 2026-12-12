"""Resolve exact model geometry from Hugging Face config.json, local files, or curated catalog."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import httpx

from quantserve.schemas import ModelSpec

# Curated fallback specs for widely deployed open-weight models (used when offline or gated without HF_TOKEN)
KNOWN_MODELS: Dict[str, ModelSpec] = {
    "qwen/qwen2.5-0.5b-instruct": ModelSpec(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        architecture="Qwen2ForCausalLM",
        params_billion=0.49,
        num_layers=24,
        hidden_size=896,
        num_attention_heads=14,
        num_kv_heads=2,
        head_dim=64,
        vocab_size=151936,
        max_position_embeddings=32768,
    ),
    "qwen/qwen2.5-7b-instruct": ModelSpec(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        architecture="Qwen2ForCausalLM",
        params_billion=7.62,
        num_layers=28,
        hidden_size=3584,
        num_attention_heads=28,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=152064,
        max_position_embeddings=131072,
    ),
    "qwen/qwen2.5-14b-instruct": ModelSpec(
        model_id="Qwen/Qwen2.5-14B-Instruct",
        architecture="Qwen2ForCausalLM",
        params_billion=14.77,
        num_layers=48,
        hidden_size=5120,
        num_attention_heads=40,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=152064,
        max_position_embeddings=131072,
    ),
    "qwen/qwen2.5-32b-instruct": ModelSpec(
        model_id="Qwen/Qwen2.5-32B-Instruct",
        architecture="Qwen2ForCausalLM",
        params_billion=32.76,
        num_layers=64,
        hidden_size=5120,
        num_attention_heads=40,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=152064,
        max_position_embeddings=131072,
    ),
    "qwen/qwen2.5-72b-instruct": ModelSpec(
        model_id="Qwen/Qwen2.5-72B-Instruct",
        architecture="Qwen2ForCausalLM",
        params_billion=72.71,
        num_layers=80,
        hidden_size=8192,
        num_attention_heads=64,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=152064,
        max_position_embeddings=131072,
    ),
    "qwen/qwen3-8b": ModelSpec(
        model_id="Qwen/Qwen3-8B",
        architecture="Qwen3ForCausalLM",
        params_billion=8.19,
        num_layers=36,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=151936,
        max_position_embeddings=40960,
    ),
    "qwen/qwen3-32b": ModelSpec(
        model_id="Qwen/Qwen3-32B",
        architecture="Qwen3ForCausalLM",
        params_billion=32.76,
        num_layers=64,
        hidden_size=5120,
        num_attention_heads=64,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=151936,
        max_position_embeddings=40960,
    ),
    "meta-llama/llama-3.2-1b-instruct": ModelSpec(
        model_id="meta-llama/Llama-3.2-1B-Instruct",
        architecture="LlamaForCausalLM",
        params_billion=1.24,
        num_layers=16,
        hidden_size=2048,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=64,
        vocab_size=128256,
        max_position_embeddings=131072,
    ),
    "meta-llama/llama-3.2-3b-instruct": ModelSpec(
        model_id="meta-llama/Llama-3.2-3B-Instruct",
        architecture="LlamaForCausalLM",
        params_billion=3.21,
        num_layers=28,
        hidden_size=3072,
        num_attention_heads=24,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=128256,
        max_position_embeddings=131072,
    ),
    "meta-llama/llama-3.1-8b-instruct": ModelSpec(
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        architecture="LlamaForCausalLM",
        params_billion=8.03,
        num_layers=32,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=128256,
        max_position_embeddings=131072,
    ),
    "meta-llama/llama-3.1-70b-instruct": ModelSpec(
        model_id="meta-llama/Llama-3.1-70B-Instruct",
        architecture="LlamaForCausalLM",
        params_billion=70.55,
        num_layers=80,
        hidden_size=8192,
        num_attention_heads=64,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=128256,
        max_position_embeddings=131072,
    ),
    "meta-llama/llama-3.3-70b-instruct": ModelSpec(
        model_id="meta-llama/Llama-3.3-70B-Instruct",
        architecture="LlamaForCausalLM",
        params_billion=70.55,
        num_layers=80,
        hidden_size=8192,
        num_attention_heads=64,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=128256,
        max_position_embeddings=131072,
    ),
    "mistralai/mistral-7b-instruct-v0.3": ModelSpec(
        model_id="mistralai/Mistral-7B-Instruct-v0.3",
        architecture="MistralForCausalLM",
        params_billion=7.25,
        num_layers=32,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=32768,
        max_position_embeddings=32768,
    ),
    "deepseek-ai/deepseek-v3": ModelSpec(
        model_id="deepseek-ai/DeepSeek-V3",
        architecture="DeepseekV3ForCausalLM",
        params_billion=671.0,
        num_layers=61,
        hidden_size=7168,
        num_attention_heads=128,
        num_kv_heads=128,
        head_dim=128,
        vocab_size=129280,
        max_position_embeddings=163840,
        is_moe=True,
        num_experts=256,
        num_active_experts=8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    ),
}


def _expert_count(cfg: Dict[str, Any]) -> int:
    """Return the number of routed experts stored in the weights, not active per token."""
    return int(cfg.get("num_local_experts") or cfg.get("n_routed_experts") or cfg.get("num_experts") or 1)


def _estimate_params_from_config(cfg: Dict[str, Any]) -> float:
    """Compute parameter count (in billions) directly from Transformer architecture dimensions."""
    hidden = int(cfg["hidden_size"])
    layers = int(cfg["num_hidden_layers"])
    vocab = int(cfg.get("vocab_size", 32000))
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim") or (hidden // max(n_heads, 1)))
    intermediate = int(cfg.get("intermediate_size", hidden * 4))
    tie_embeddings = bool(cfg.get("tie_word_embeddings", False))

    # Embedding + LM head
    embed_params = vocab * hidden * (1 if tie_embeddings else 2)

    # Attention projections per layer: Q, K, V, O
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    attn_per_layer = (hidden * q_dim) + (2 * hidden * kv_dim) + (q_dim * hidden)

    # FFN (SwiGLU 3 matrices: gate, up, down)
    num_experts = _expert_count(cfg)
    moe_intermediate = int(cfg.get("moe_intermediate_size") or intermediate)
    if num_experts > 1:
        ffn_per_layer = num_experts * 3 * hidden * moe_intermediate
        n_shared = int(cfg.get("n_shared_experts", 0))
        ffn_per_layer += n_shared * 3 * hidden * moe_intermediate
    else:
        ffn_per_layer = 3 * hidden * intermediate

    # Layer norms
    norms = layers * 2 * hidden + hidden

    total = embed_params + layers * (attn_per_layer + ffn_per_layer) + norms
    return round(total / 1e9, 2)


def parse_hf_config_dict(
    model_id: str,
    cfg: Dict[str, Any],
    source: str = "huggingface-api",
    params_override_b: Optional[float] = None,
) -> ModelSpec:
    """Parse a raw Hugging Face config.json dictionary into a typed ModelSpec."""
    # Some multimodal configs nest language model fields under text_config
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg

    layers = int(text_cfg["num_hidden_layers"])
    hidden = int(text_cfg["hidden_size"])
    n_heads = int(text_cfg["num_attention_heads"])
    n_kv = int(text_cfg.get("num_key_value_heads", n_heads))
    head_dim = int(text_cfg.get("head_dim") or (hidden // n_heads))
    vocab = int(text_cfg.get("vocab_size", 32000))
    max_pos = int(text_cfg.get("max_position_embeddings", 8192))

    num_experts = _expert_count(text_cfg)
    active_experts = int(text_cfg.get("num_experts_per_tok") or 1)
    is_moe = num_experts > 1

    archs = cfg.get("architectures") or []
    arch_name = str(archs[0]) if archs else str(text_cfg.get("model_type", "unknown"))

    params_b = params_override_b if params_override_b is not None else _estimate_params_from_config(text_cfg)

    return ModelSpec(
        model_id=model_id,
        architecture=arch_name,
        params_billion=max(params_b, 0.01),
        num_layers=layers,
        hidden_size=hidden,
        num_attention_heads=n_heads,
        num_kv_heads=n_kv,
        head_dim=head_dim,
        vocab_size=vocab,
        max_position_embeddings=max_pos,
        is_moe=is_moe,
        num_experts=num_experts,
        num_active_experts=active_experts,
        kv_lora_rank=text_cfg.get("kv_lora_rank"),
        qk_rope_head_dim=text_cfg.get("qk_rope_head_dim"),
        source=source,  # type: ignore[arg-type]
    )


def _fetch_hf_config_json(model_id: str, timeout_s: float = 8.0) -> Optional[Dict[str, Any]]:
    url = f"https://huggingface.co/{model_id}/raw/main/config.json"
    headers = {"User-Agent": "quantserve/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        resp = httpx.get(url, headers=headers, timeout=timeout_s, follow_redirects=True)
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict) and ("num_hidden_layers" in data or "text_config" in data):
                return data
    except (httpx.HTTPError, ValueError):
        return None
    return None


def _match_catalog_key(model_id: str) -> Optional[ModelSpec]:
    key = model_id.strip().lower()
    if key in KNOWN_MODELS:
        return KNOWN_MODELS[key].model_copy(update={"model_id": model_id, "source": "catalog"})

    # Strip quantization suffixes like -AWQ, -FP8, -GPTQ-Int4 to match base geometry
    cleaned = re.sub(r"[-_](awq|gptq|fp8|int4|int8|gguf|bnb|4bit|8bit).*$", "", key)
    if cleaned in KNOWN_MODELS:
        return KNOWN_MODELS[cleaned].model_copy(update={"model_id": model_id, "source": "catalog"})

    # Match by short repo name (after '/')
    short = cleaned.split("/")[-1]
    for cat_key, spec in KNOWN_MODELS.items():
        if cat_key.split("/")[-1] == short:
            return spec.model_copy(update={"model_id": model_id, "source": "catalog"})
    return None


def resolve_model_spec(
    model_id: str,
    config_path: Optional[str] = None,
    allow_network: bool = True,
) -> ModelSpec:
    """Resolve model architecture geometry from local config.json, Hugging Face Hub, or curated catalog.

    Raises ValueError if the model cannot be resolved rather than silently returning wrong dimensions.
    """
    # 1. Explicit local config.json or local model directory
    candidate_path = Path(config_path) if config_path else Path(model_id)
    if candidate_path.exists():
        cfg_file = candidate_path / "config.json" if candidate_path.is_dir() else candidate_path
        if cfg_file.is_file():
            with cfg_file.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            return parse_hf_config_dict(model_id, raw, source="local-config")

    # 2. Live Hugging Face config.json fetch (authoritative geometry)
    if allow_network and "/" in model_id:
        raw = _fetch_hf_config_json(model_id)
        if raw is not None:
            return parse_hf_config_dict(model_id, raw, source="huggingface-api")

    # 3. Curated offline catalog fallback
    catalog_hit = _match_catalog_key(model_id)
    if catalog_hit is not None:
        return catalog_hit

    raise ValueError(
        f"Could not resolve model geometry for '{model_id}'. "
        f"Provide a valid Hugging Face repo ID (with network / HF_TOKEN for gated repos) "
        f"or pass --model-config /path/to/config.json."
    )
