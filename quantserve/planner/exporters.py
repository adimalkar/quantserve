"""Clean, production-ready deployment exporters (vLLM, SGLang, llama.cpp, Ollama, Docker Compose, K8s)."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import yaml

from quantserve.schemas import PlannedConfig


def _vllm_quant_args(quantization: str) -> List[str]:
    q = quantization.strip().lower()
    if q in {"bf16", "bfloat16"}:
        return ["--dtype", "bfloat16"]
    if q in {"fp16", "float16"}:
        return ["--dtype", "float16"]
    if q == "fp8":
        return ["--quantization", "fp8"]
    if q == "awq":
        return ["--quantization", "awq"]
    if q == "gptq":
        return ["--quantization", "gptq"]
    if q in {"q4", "int4", "4bit", "w4a16", "bitsandbytes", "bnb", "nf4"}:
        return ["--quantization", "bitsandbytes", "--load-format", "bitsandbytes"]
    if q in {"gguf", "gguf_q4_k_m", "q4_k_m", "gguf_q8_0", "q8_0"}:
        return ["--quantization", "gguf"]
    if q in {"int8", "8bit", "w8a8"}:
        return ["--quantization", "compressed-tensors"]
    return []


def _vllm_kv_dtype(kv_cache_dtype: str) -> str:
    kv = kv_cache_dtype.strip().lower()
    if kv in {"fp8", "fp8_e4m3", "fp8_e5m2"}:
        return kv
    return "auto"


def export_vllm_command(model_id: str, config: PlannedConfig) -> str:
    """Generate a valid modern `vllm serve` CLI command."""
    args: List[str] = ["vllm", "serve", model_id]
    args.extend(_vllm_quant_args(config.quantization))
    args.extend(["--kv-cache-dtype", _vllm_kv_dtype(config.kv_cache_dtype)])
    args.extend(["--max-model-len", str(config.max_model_len)])
    args.extend(["--max-num-seqs", str(config.max_num_seqs)])
    args.extend(["--max-num-batched-tokens", str(config.max_num_batched_tokens)])
    args.extend(["--gpu-memory-utilization", f"{config.gpu_memory_utilization:.2f}"])
    if config.tensor_parallel_size > 1:
        args.extend(["--tensor-parallel-size", str(config.tensor_parallel_size)])
    if config.enable_chunked_prefill:
        args.append("--enable-chunked-prefill")
    if config.enable_prefix_caching:
        args.append("--enable-prefix-caching")
    return " ".join(args)


def export_sglang_command(model_id: str, config: PlannedConfig) -> str:
    """Generate a valid `python -m sglang.launch_server` command."""
    args: List[str] = ["python3", "-m", "sglang.launch_server", "--model-path", model_id]
    q = config.quantization.strip().lower()
    if q == "fp8":
        args.extend(["--quantization", "fp8"])
    elif q == "awq":
        args.extend(["--quantization", "awq"])
    elif q == "gptq":
        args.extend(["--quantization", "gptq"])
    elif q in {"q4", "int4", "4bit", "w4a16", "bitsandbytes", "bnb", "nf4"}:
        args.extend(["--quantization", "bitsandbytes", "--load-format", "bitsandbytes"])
    elif q in {"int8", "8bit", "w8a8"}:
        args.extend(["--quantization", "w8a8_int8"])
    if config.kv_cache_dtype.strip().lower().startswith("fp8"):
        args.extend(["--kv-cache-dtype", "fp8_e5m2"])
    args.extend(["--context-length", str(config.max_model_len)])
    args.extend(["--max-running-requests", str(config.max_num_seqs)])
    args.extend(["--mem-fraction-static", f"{config.gpu_memory_utilization:.2f}"])
    if config.tensor_parallel_size > 1:
        args.extend(["--tp", str(config.tensor_parallel_size)])
    args.extend(["--host", "0.0.0.0", "--port", "8000"])
    return " ".join(args)


def export_vllm_yaml(model_id: str, config: PlannedConfig) -> str:
    """Generate a vLLM `--config` YAML file."""
    data: Dict[str, Any] = {
        "model": model_id,
        "kv-cache-dtype": _vllm_kv_dtype(config.kv_cache_dtype),
        "max-model-len": config.max_model_len,
        "max-num-seqs": config.max_num_seqs,
        "max-num-batched-tokens": config.max_num_batched_tokens,
        "gpu-memory-utilization": config.gpu_memory_utilization,
        "enable-chunked-prefill": config.enable_chunked_prefill,
        "enable-prefix-caching": config.enable_prefix_caching,
        "host": "0.0.0.0",
        "port": 8000,
    }
    q = config.quantization.strip().lower()
    if q in {"bf16", "bfloat16"}:
        data["dtype"] = "bfloat16"
    elif q in {"fp16", "float16"}:
        data["dtype"] = "float16"
    elif q in {"fp8", "awq", "gptq"}:
        data["quantization"] = q
    elif q in {"q4", "int4", "4bit", "w4a16", "bitsandbytes", "bnb", "nf4"}:
        data["quantization"] = "bitsandbytes"
        data["load-format"] = "bitsandbytes"
    elif q in {"gguf", "gguf_q4_k_m", "q4_k_m", "gguf_q8_0", "q8_0"}:
        data["quantization"] = "gguf"
    elif q in {"int8", "8bit", "w8a8"}:
        data["quantization"] = "compressed-tensors"
    if config.tensor_parallel_size > 1:
        data["tensor-parallel-size"] = config.tensor_parallel_size
    return yaml.safe_dump(data, sort_keys=False)


def export_docker_compose(model_id: str, config: PlannedConfig, port: int = 8000) -> str:
    """Generate a portable Docker Compose file (no hardcoded host paths)."""
    cmd: List[str] = [
        "--model", model_id,
        *_vllm_quant_args(config.quantization),
        "--kv-cache-dtype", _vllm_kv_dtype(config.kv_cache_dtype),
        "--max-model-len", str(config.max_model_len),
        "--max-num-seqs", str(config.max_num_seqs),
        "--max-num-batched-tokens", str(config.max_num_batched_tokens),
        "--gpu-memory-utilization", f"{config.gpu_memory_utilization:.2f}",
    ]
    if config.tensor_parallel_size > 1:
        cmd.extend(["--tensor-parallel-size", str(config.tensor_parallel_size)])
    if config.enable_chunked_prefill:
        cmd.append("--enable-chunked-prefill")
    if config.enable_prefix_caching:
        cmd.append("--enable-prefix-caching")

    compose: Dict[str, Any] = {
        "services": {
            "vllm": {
                "image": "vllm/vllm-openai:latest",
                "ipc": "host",
                "ports": [f"{port}:8000"],
                "environment": [
                    "HUGGING_FACE_HUB_TOKEN=${HF_TOKEN:-}",
                ],
                "volumes": [
                    "${HF_CACHE_DIR:-~/.cache/huggingface}:/root/.cache/huggingface",
                ],
                "command": cmd,
                "healthcheck": {
                    "test": ["CMD", "curl", "-f", "http://localhost:8000/health"],
                    "interval": "30s",
                    "timeout": "10s",
                    "retries": 5,
                    "start_period": "120s",
                },
                "deploy": {
                    "resources": {
                        "reservations": {
                            "devices": [
                                {
                                    "driver": "nvidia",
                                    "count": config.tensor_parallel_size,
                                    "capabilities": ["gpu"],
                                }
                            ]
                        }
                    }
                },
            }
        }
    }
    return yaml.safe_dump(compose, sort_keys=False)


def _k8s_dns_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    return cleaned[:50] or "llm"


def export_kubernetes_manifest(
    model_id: str,
    config: PlannedConfig,
    app_name: str = "quantserve-vllm",
) -> str:
    """Generate a Kubernetes Deployment + Service manifest with probes and GPU limits."""
    safe_suffix = _k8s_dns_name(model_id.split("/")[-1])
    deploy_name = f"{_k8s_dns_name(app_name)}-{safe_suffix}"[:63].strip("-")
    gpu_count = str(config.tensor_parallel_size)
    mem_limit_gi = max(16, int(round(config.total_estimated_vram_gb * 1.5)) + 8)

    args: List[str] = [
        f"--model={model_id}",
        *_vllm_quant_args(config.quantization),
        f"--kv-cache-dtype={_vllm_kv_dtype(config.kv_cache_dtype)}",
        f"--max-model-len={config.max_model_len}",
        f"--max-num-seqs={config.max_num_seqs}",
        f"--max-num-batched-tokens={config.max_num_batched_tokens}",
        f"--gpu-memory-utilization={config.gpu_memory_utilization:.2f}",
    ]
    if config.tensor_parallel_size > 1:
        args.append(f"--tensor-parallel-size={config.tensor_parallel_size}")
    if config.enable_chunked_prefill:
        args.append("--enable-chunked-prefill")
    if config.enable_prefix_caching:
        args.append("--enable-prefix-caching")

    deployment: Dict[str, Any] = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": deploy_name, "labels": {"app": deploy_name}},
        "spec": {
            "replicas": 1,
            "selector": {"matchLabels": {"app": deploy_name}},
            "template": {
                "metadata": {"labels": {"app": deploy_name}},
                "spec": {
                    "containers": [
                        {
                            "name": "vllm",
                            "image": "vllm/vllm-openai:latest",
                            "args": args,
                            "ports": [{"containerPort": 8000, "name": "http"}],
                            "env": [
                                {
                                    "name": "HUGGING_FACE_HUB_TOKEN",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": "hf-token",
                                            "key": "token",
                                            "optional": True,
                                        }
                                    },
                                }
                            ],
                            "readinessProbe": {
                                "httpGet": {"path": "/health", "port": 8000},
                                "initialDelaySeconds": 30,
                                "periodSeconds": 10,
                            },
                            "livenessProbe": {
                                "httpGet": {"path": "/health", "port": 8000},
                                "initialDelaySeconds": 90,
                                "periodSeconds": 30,
                            },
                            "resources": {
                                "requests": {
                                    "nvidia.com/gpu": gpu_count,
                                    "cpu": "4",
                                    "memory": f"{max(8, mem_limit_gi // 2)}Gi",
                                },
                                "limits": {
                                    "nvidia.com/gpu": gpu_count,
                                    "cpu": "8",
                                    "memory": f"{mem_limit_gi}Gi",
                                },
                            },
                        }
                    ]
                },
            },
        },
    }

    service: Dict[str, Any] = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": f"{deploy_name}-svc"},
        "spec": {
            "selector": {"app": deploy_name},
            "ports": [{"name": "http", "port": 8000, "targetPort": 8000}],
            "type": "ClusterIP",
        },
    }

    return yaml.safe_dump(deployment, sort_keys=False) + "---\n" + yaml.safe_dump(service, sort_keys=False)


def _gguf_quant_tag(quantization: str) -> str:
    q = quantization.strip().lower()
    if q in {"bf16", "bfloat16", "fp16", "float16"}:
        return "F16"
    if q in {"fp8", "int8", "8bit", "w8a8", "gguf_q8_0", "q8_0"}:
        return "Q8_0"
    return "Q4_K_M"


def export_llamacpp_command(
    model_id: str,
    config: PlannedConfig,
    gpu_layers: Optional[int] = None,
    port: int = 8081,
) -> str:
    """Generate a ready-to-run `llama-server` command for local GGUF serving (supports partial CPU offload)."""
    qtag = _gguf_quant_tag(config.quantization)
    ngl = str(gpu_layers) if gpu_layers is not None else "99"
    args: List[str] = [
        "llama-server",
        "-hf",
        f"{model_id}:{qtag}",
        "-c",
        str(config.max_model_len),
        "-np",
        str(config.max_num_seqs),
        "-ngl",
        ngl,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if config.kv_cache_dtype.strip().lower().startswith("fp8"):
        args.extend(["-ctk", "q8_0", "-ctv", "q8_0"])
    return " ".join(args)


def _ollama_model_tag(model_id: str, quantization: str) -> str:
    qtag = _gguf_quant_tag(quantization)
    # Ollama supports pulling Hugging Face GGUF repos directly via hf.co/<org>/<repo>:<quant>
    if "/" in model_id:
        return f"hf.co/{model_id}:{qtag}"
    return f"{model_id}:{qtag.lower()}"


def export_ollama_command(model_id: str, config: PlannedConfig) -> str:
    """Generate a single-line Ollama launch hint with context and parallelism settings."""
    tag = _ollama_model_tag(model_id, config.quantization)
    return f"OLLAMA_NUM_PARALLEL={config.max_num_seqs} OLLAMA_CONTEXT_LENGTH={config.max_model_len} ollama run {tag}"


def export_ollama_modelfile(model_id: str, config: PlannedConfig, gpu_layers: Optional[int] = None) -> str:
    """Generate an Ollama Modelfile for `ollama create <name> -f Modelfile`."""
    tag = _ollama_model_tag(model_id, config.quantization)
    lines = [
        f"# Generated by QuantServe (set OLLAMA_NUM_PARALLEL={config.max_num_seqs} when serving)",
        f"FROM {tag}",
        f"PARAMETER num_ctx {config.max_model_len}",
    ]
    if gpu_layers is not None:
        lines.append(f"PARAMETER num_gpu {gpu_layers}")
    return "\n".join(lines) + "\n"
