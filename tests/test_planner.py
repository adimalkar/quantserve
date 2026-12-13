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


def test_qwen3_moe_uses_all_experts_for_weights():
    cfg = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "hidden_size": 2048, "intermediate_size": 6144, "moe_intermediate_size": 768,
        "num_hidden_layers": 48, "num_attention_heads": 32, "head_dim": 128,
        "num_key_value_heads": 4, "vocab_size": 151936,
        "num_experts": 128, "num_experts_per_tok": 8,
    }
    model = parse_hf_config_dict("Qwen/Qwen3-30B-A3B", cfg)
    assert model.is_moe and (model.num_experts, model.num_active_experts) == (128, 8)
    assert model.params_billion == pytest.approx(30.52)
    nested = parse_hf_config_dict("test/vlm", {"text_config": cfg}, params_override_b=31.0)
    assert (nested.num_experts, nested.params_billion) == (128, 31.0)


def test_plan_uses_smallest_fitting_tp_for_each_precision():
    model = resolve_model_spec("Qwen/Qwen2.5-7B-Instruct", allow_network=False)
    node = get_gpu_spec("h100", gpu_count=8)
    plan = build_plan(model, node, context_len=2048, target_concurrency=4)
    assert plan.recommended.tensor_parallel_size == 1
    assert plan.recommended.quantization == "bf16"
    for cfg in [plan.recommended, *plan.alternatives]:
        assert cfg.tensor_parallel_size == 1
        assert cfg.vram_headroom_gb == pytest.approx(
            node.vram_gb * cfg.gpu_memory_utilization - cfg.total_estimated_vram_gb, abs=0.001
        )

    # Retain the precision ladder even if a smaller low-precision deployment fits.
    two_needed = build_plan(model, get_gpu_spec("rtx_3060_12gb", gpu_count=8),
                            context_len=2048, target_concurrency=4)
    assert two_needed.recommended.quantization == "bf16"
    assert two_needed.recommended.tensor_parallel_size == 2
    assert any(c.quantization == "awq" and c.tensor_parallel_size == 1 for c in two_needed.alternatives)


def test_plan_does_not_budget_gpus_that_cannot_join_the_tp_group():
    model = resolve_model_spec("Qwen/Qwen2.5-32B-Instruct", allow_network=False)
    node = get_gpu_spec("rtx_3060_12gb", gpu_count=3)
    # Only TP=1 or 2 can divide the model's heads. A third GPU cannot fund KV cache.
    cfg = build_plan(model, node, context_len=4096, target_concurrency=16).recommended
    assert cfg.tensor_parallel_size == 2
    assert cfg.max_num_seqs < 16
    assert cfg.vram_headroom_gb == pytest.approx(
        2 * node.vram_gb * 0.90 - cfg.total_estimated_vram_gb, abs=0.001
    )
    assert cfg.fits_hardware


def test_plan_quant_q4_flag_llamacpp_ollama_and_oom_fit_suggestions():
    from quantserve.planner.exporters import export_llamacpp_command, export_ollama_modelfile

    # 1. --quant q4 emits real quantization flags in vLLM/SGLang (#48)
    model_7b = resolve_model_spec("Qwen/Qwen2.5-7B-Instruct", allow_network=False)
    plan_q4 = build_plan(model_7b, get_gpu_spec("rtx_4060"), context_len=4096, target_concurrency=1, preferred_quant="q4")
    assert "--quantization bitsandbytes" in plan_q4.vllm_command
    assert "--quantization bitsandbytes" in plan_q4.sglang_command
    assert "llama-server" in plan_q4.llamacpp_command
    assert "ollama run" in plan_q4.ollama_command
    assert "FROM hf.co/" in export_ollama_modelfile(model_7b.model_id, plan_q4.recommended)

    # 2. OOM 32B model on 6 GB laptop clamps max_seqs=1 and gives concrete 'What WOULD fit' guidance (#46, #47)
    model_32b = resolve_model_spec("Qwen/Qwen2.5-32B-Instruct", allow_network=False)
    plan_oom = build_plan(model_32b, get_gpu_spec("rtx4050"), context_len=4096, target_concurrency=16)
    assert plan_oom.recommended.fits_hardware is False
    assert plan_oom.recommended.max_num_seqs == 1
    assert any("llama.cpp" in s and "-ngl" in s for s in plan_oom.fit_suggestions)
    assert any("Smallest single GPU" in s for s in plan_oom.fit_suggestions)
    assert "-ngl" in export_llamacpp_command(model_32b.model_id, plan_oom.recommended, gpu_layers=12)
