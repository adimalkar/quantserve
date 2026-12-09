"""Unit tests for deployment artifact generators and validation."""
import pytest
from quantserve.advisor.config_space import DeploymentConfig
from quantserve.advisor.hardware_probe import HARDWARE_PRESETS
from quantserve.deployment.vllm_generator import VLLMDeploymentGenerator
from quantserve.deployment.docker_generator import DockerDeploymentGenerator
from quantserve.deployment.kubernetes_generator import KubernetesDeploymentGenerator
from quantserve.deployment.validation import DeploymentValidator


@pytest.fixture
def sample_config():
    return DeploymentConfig(
        quantization="int4_awq",
        kv_cache_precision="int8",
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        chunked_prefill=True,
    )


def test_vllm_command_and_yaml_generator(sample_config):
    cmd = VLLMDeploymentGenerator.generate_cli_command("Qwen/Qwen2.5-0.5B-Instruct", sample_config)
    assert "vllm serve Qwen/Qwen2.5-0.5B-Instruct" in cmd
    assert "--quantization awq" in cmd
    assert "--kv-cache-dtype int8" in cmd
    assert "--enable-chunked-prefill" in cmd

    yaml_str = VLLMDeploymentGenerator.generate_yaml_config("Qwen/Qwen2.5-0.5B-Instruct", sample_config)
    assert "quantization: int4_awq" in yaml_str
    assert "enable_chunked_prefill: true" in yaml_str


def test_docker_and_kubernetes_generator(sample_config):
    compose = DockerDeploymentGenerator.generate_docker_compose("Qwen/Qwen2.5-0.5B-Instruct", sample_config)
    assert "vllm/vllm-openai" in compose
    assert "runtime: nvidia" in compose

    k8s = KubernetesDeploymentGenerator.generate_manifest("Qwen/Qwen2.5-0.5B-Instruct", sample_config)
    assert "kind: Deployment" in k8s
    assert "nvidia.com/gpu: '1'" in k8s or "nvidia.com/gpu: 1" in k8s
    assert "kind: Service" in k8s


def test_deployment_validator(sample_config):
    ada = HARDWARE_PRESETS["ada_4050"]
    valid, msg = DeploymentValidator.validate(sample_config, ada, param_count=1.23e9)
    assert valid is True

    # Check precision not supported
    invalid_cfg = DeploymentConfig(
        quantization="fp8_e4m3",
        kv_cache_precision="fp8",
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        chunked_prefill=True,
    )
    a10 = HARDWARE_PRESETS["a10g"]  # No native FP8
    valid_a10, msg_a10 = DeploymentValidator.validate(invalid_cfg, a10, param_count=1.23e9)
    assert valid_a10 is False


def test_deployment_validator_model_geometry_and_bounds():
    ada = HARDWARE_PRESETS["ada_4050"]
    meta_3b = {
        "num_layers": 28,
        "hidden_size": 3072,
        "num_heads": 24,
        "num_kv_heads": 8,
    }
    high_seq_cfg = DeploymentConfig(
        quantization="int4_awq",
        kv_cache_precision="int8",
        max_num_seqs=64,
        max_num_batched_tokens=2048,
        chunked_prefill=True,
    )
    # With true 3B KV geometry, max_num_seqs=64 requires ~9.0 GB and must fail validation on 6 GB GPU
    valid_3b, msg_3b = DeploymentValidator.validate(
        high_seq_cfg, ada, param_count=3.21e9, context_len=2048, model_metadata=meta_3b
    )
    assert valid_3b is False
    assert "exceeds usable VRAM limit" in msg_3b

    # Lower concurrency fits comfortably
    low_seq_cfg = DeploymentConfig(
        quantization="int4_awq",
        kv_cache_precision="int8",
        max_num_seqs=8,
        max_num_batched_tokens=2048,
        chunked_prefill=True,
    )
    valid_low, _ = DeploymentValidator.validate(
        low_seq_cfg, ada, param_count=3.21e9, context_len=2048, model_metadata=meta_3b
    )
    assert valid_low is True

    # sparse_2_4 uses 1.0 B/param (packed 50% weights), so 3.21B fits in 6 GB at seq=4
    sparse_cfg = DeploymentConfig(
        quantization="sparse_2_4",
        kv_cache_precision="int8",
        max_num_seqs=4,
        max_num_batched_tokens=1024,
        chunked_prefill=True,
    )
    valid_sparse, _ = DeploymentValidator.validate(
        sparse_cfg, ada, param_count=3.21e9, context_len=2048, model_metadata=meta_3b
    )
    assert valid_sparse is True

    # Structural and numerical bounds checks
    assert DeploymentValidator.validate(low_seq_cfg, ada, param_count=0.0)[0] is False
    assert DeploymentValidator.validate(low_seq_cfg, ada, param_count=1.23e9, context_len=0)[0] is False

    bad_util = DeploymentConfig("int4_awq", "int8", 8, 2048, True, gpu_memory_utilization=1.2)
    assert DeploymentValidator.validate(bad_util, ada, param_count=1.23e9)[0] is False

    bad_seqs = DeploymentConfig("int4_awq", "int8", 0, 2048, True)
    assert DeploymentValidator.validate(bad_seqs, ada, param_count=1.23e9)[0] is False

    fp8_kv = DeploymentConfig("int4_awq", "fp8_e4m3", 8, 2048, True)
    assert DeploymentValidator.validate(fp8_kv, HARDWARE_PRESETS["a10g"], param_count=1.23e9)[0] is False
