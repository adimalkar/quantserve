"""Tests for HF config resolution, analytical VRAM/KV sizing, and deployment exporters."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from quantserve.hardware.catalog import get_gpu_spec
from quantserve.planner.exporters import (
    export_docker_compose,
    export_kubernetes_manifest,
    export_sglang_command,
    export_vllm_command,
    export_vllm_yaml,
)
from quantserve.planner.hf_config import parse_hf_config_dict, resolve_model_spec
from quantserve.planner.sizing import build_plan, estimate_vram_breakdown, kv_bytes_per_token


def test_parse_hf_config_dense_and_multimodal_and_mla():
    llama_8b_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 128256,
        "max_position_embeddings": 131072,
    }
    spec = parse_hf_config_dict("meta-llama/Llama-3.1-8B-Instruct", llama_8b_cfg, source="local-config")
    assert spec.num_layers == 32
    assert spec.num_kv_heads == 8
    assert spec.head_dim == 128
    assert 7.5 <= spec.params_billion <= 8.5

    # Nested multimodal text_config
    vlm_cfg = {"architectures": ["VLMForConditionalGeneration"], "text_config": llama_8b_cfg}
    vlm_spec = parse_hf_config_dict("org/vlm-8b", vlm_cfg)
    assert vlm_spec.num_layers == 32

    # DeepSeek MLA KV compression must be dramatically smaller than naive MHA
    ds_spec = resolve_model_spec("deepseek-ai/DeepSeek-V3", allow_network=False)
    assert ds_spec.kv_lora_rank == 512
    mla_kv = kv_bytes_per_token(ds_spec, "auto")
    naive_kv = 2 * ds_spec.num_layers * ds_spec.num_kv_heads * ds_spec.head_dim * 2
    assert mla_kv < naive_kv * 0.05


def test_resolve_model_local_file_and_unknown_error(tmp_path: Path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "architectures": ["Qwen2ForCausalLM"],
                "hidden_size": 2048,
                "intermediate_size": 5504,
                "num_hidden_layers": 24,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "vocab_size": 151936,
                "max_position_embeddings": 32768,
            }
        ),
        encoding="utf-8",
    )
    spec = resolve_model_spec("local/my-model", config_path=str(cfg_file), allow_network=False)
    assert spec.source == "local-config"
    assert spec.num_layers == 24

    # Quant suffix matches base catalog entry cleanly
    awq_spec = resolve_model_spec("Qwen/Qwen2.5-7B-Instruct-AWQ", allow_network=False)
    assert awq_spec.num_layers == 28
    assert awq_spec.params_billion == pytest.approx(7.62)

    # Unknown model must raise instead of silently returning wrong 1.23B dimensions
    with pytest.raises(ValueError, match="Could not resolve model geometry"):
        resolve_model_spec("unknown-org/mystery-model-99b", allow_network=False)


def test_plan_respects_fp8_hardware_support_and_vram_limits():
    model_32b = resolve_model_spec("Qwen/Qwen2.5-32B-Instruct", allow_network=False)
    # RTX 3090 (Ampere, 24GB, NO native FP8): must NOT recommend fp8, should fall back to awq + reduced seqs
    gpu_3090 = get_gpu_spec("rtx_3090")
    plan_3090 = build_plan(model_32b, gpu_3090, context_len=4096, target_concurrency=16)
    assert plan_3090.recommended.quantization != "fp8"
    assert plan_3090.recommended.kv_cache_dtype != "fp8"
    assert plan_3090.recommended.quantization == "awq"
    assert plan_3090.recommended.fits_hardware is True
    assert plan_3090.recommended.max_num_seqs <= 16

    # L40S (Ada, 48GB, native FP8): FP8 should fit cleanly at 32B
    gpu_l40s = get_gpu_spec("l40s")
    plan_l40s = build_plan(model_32b, gpu_l40s, context_len=4096, target_concurrency=16)
    assert plan_l40s.recommended.quantization == "fp8"
    assert plan_l40s.recommended.fits_hardware is True

    # 2x H100 (160GB) for Llama-3.1-70B: TP=2 should be selected
    model_70b = resolve_model_spec("meta-llama/Llama-3.1-70B-Instruct", allow_network=False)
    gpu_2xh100 = get_gpu_spec("h100", gpu_count=2)
    plan_70b = build_plan(model_70b, gpu_2xh100, context_len=8192, target_concurrency=16)
    assert plan_70b.recommended.tensor_parallel_size == 2
    assert plan_70b.recommended.fits_hardware is True


def test_exporters_are_valid_and_portable():
    model = resolve_model_spec("Qwen/Qwen2.5-14B-Instruct", allow_network=False)
    gpu = get_gpu_spec("l40s", gpu_count=2)
    plan = build_plan(model, gpu, context_len=8192, target_concurrency=16)
    cfg = plan.recommended

    vllm_cmd = export_vllm_command(model.model_id, cfg)
    assert "vllm serve Qwen/Qwen2.5-14B-Instruct" in vllm_cmd
    assert "--tensor-parallel-size 2" in vllm_cmd
    assert "--kv-cache-dtype int8" not in vllm_cmd
    assert "--enable-prefix-caching" in vllm_cmd

    sglang_cmd = export_sglang_command(model.model_id, cfg)
    assert "sglang.launch_server" in sglang_cmd
    assert "--tp 2" in sglang_cmd

    vllm_yaml = yaml.safe_load(export_vllm_yaml(model.model_id, cfg))
    assert vllm_yaml["model"] == model.model_id
    assert vllm_yaml["tensor-parallel-size"] == 2

    docker_str = export_docker_compose(model.model_id, cfg)
    assert "/mnt/1TB_Drive" not in docker_str
    docker_obj = yaml.safe_load(docker_str)
    assert docker_obj["services"]["vllm"]["image"] == "vllm/vllm-openai:latest"
    assert docker_obj["services"]["vllm"]["deploy"]["resources"]["reservations"]["devices"][0]["count"] == 2

    k8s_docs = list(yaml.safe_load_all(export_kubernetes_manifest(model.model_id, cfg)))
    assert len(k8s_docs) == 2
    assert k8s_docs[0]["kind"] == "Deployment"
    assert k8s_docs[1]["kind"] == "Service"
    container = k8s_docs[0]["spec"]["template"]["spec"]["containers"][0]
    assert container["resources"]["limits"]["nvidia.com/gpu"] == "2"
    assert "readinessProbe" in container
    assert "livenessProbe" in container


def test_hf_config_fetch_sends_the_package_version_as_user_agent(monkeypatch):
    import quantserve
    from quantserve.planner import hf_config

    seen = {}

    class Response:
        status_code = 404

    def fake_get(url, headers, **kwargs):
        seen.update(headers)
        return Response()

    monkeypatch.setattr(hf_config.httpx, "get", fake_get)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    assert hf_config._fetch_hf_config_json("org/model") is None
    assert seen == {"User-Agent": f"quantserve/{quantserve.__version__}"}
