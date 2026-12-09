"""Hardware catalog and live zero-torch GPU probing."""
from quantserve.hardware.catalog import GPU_CATALOG, get_gpu_spec, list_gpu_keys, match_gpu_name
from quantserve.hardware.probe import probe_hardware, sample_nvidia_smi

__all__ = [
    "GPU_CATALOG",
    "get_gpu_spec",
    "list_gpu_keys",
    "match_gpu_name",
    "probe_hardware",
    "sample_nvidia_smi",
]
