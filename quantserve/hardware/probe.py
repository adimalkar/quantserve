"""Zero-torch hardware probing via nvidia-smi, rocm-smi, and Apple sysctl."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import time
from typing import List, Optional

from quantserve.hardware.catalog import get_gpu_spec, match_gpu_name
from quantserve.schemas import HardwareSpec, LiveGPUSample


def _parse_float(value: str) -> Optional[float]:
    text = value.strip()
    if not text or text.lower() in {"[n/a]", "n/a", "nan", "[not supported]"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def sample_nvidia_smi(timeout_s: float = 2.0) -> List[LiveGPUSample]:
    """Capture live VRAM, power draw, and utilization samples via nvidia-smi (no PyTorch required)."""
    if shutil.which("nvidia-smi") is None:
        return []

    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.used,memory.total,power.draw,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.SubprocessError):
        return []

    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    now = time.time()
    samples: List[LiveGPUSample] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        idx = int(parts[0]) if parts[0].isdigit() else len(samples)
        mem_used = _parse_float(parts[1])
        mem_total = _parse_float(parts[2])
        if mem_used is None or mem_total is None:
            continue
        power_w = _parse_float(parts[3]) if len(parts) > 3 else None
        util_pct = _parse_float(parts[4]) if len(parts) > 4 else None
        samples.append(
            LiveGPUSample(
                timestamp_s=now,
                gpu_index=idx,
                memory_used_mb=mem_used,
                memory_total_mb=mem_total,
                power_draw_w=power_w,
                utilization_gpu_pct=util_pct,
            )
        )
    return samples


def _probe_nvidia_smi(timeout_s: float = 3.0) -> Optional[HardwareSpec]:
    if shutil.which("nvidia-smi") is None:
        return None

    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        return None

    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 2:
        return None

    name = parts[0]
    mem_mib = _parse_float(parts[1]) or 8192.0
    vram_gb = round(mem_mib / 1024.0, 2)
    compute_cap = parts[2] if len(parts) > 2 else "0.0"
    gpu_count = len(lines)

    matched = match_gpu_name(name, vram_gb=vram_gb)
    if matched is not None:
        return matched.model_copy(
            update={
                "name": name,
                "vram_gb": vram_gb,
                "compute_capability": compute_cap if compute_cap else matched.compute_capability,
                "gpu_count": gpu_count,
                "source": "nvidia-smi",
            }
        )

    # Unknown NVIDIA GPU: derive capability flags honestly from compute capability
    major, minor = 0, 0
    if "." in compute_cap:
        try:
            major, minor = (int(x) for x in compute_cap.split(".")[:2])
        except ValueError:
            major, minor = 0, 0

    supports_fp8 = (major >= 9) or (major == 8 and minor >= 9)
    supports_bf16 = major >= 8
    est_bw = 900.0 if vram_gb >= 24.0 else (400.0 if vram_gb >= 12.0 else 200.0)
    est_fp16 = 150.0 if vram_gb >= 24.0 else (75.0 if vram_gb >= 12.0 else 35.0)

    return HardwareSpec(
        key="nvidia_detected",
        name=name,
        vendor="nvidia",
        arch=f"CUDA sm_{major}{minor}" if major > 0 else "NVIDIA CUDA",
        compute_capability=compute_cap,
        vram_gb=vram_gb,
        memory_bandwidth_gbs=est_bw,
        fp16_tflops=est_fp16,
        fp8_tflops=est_fp16 * 2.0 if supports_fp8 else 0.0,
        supports_fp8=supports_fp8,
        supports_bf16=supports_bf16,
        hourly_rate_usd=0.0,
        gpu_count=gpu_count,
        source="nvidia-smi",
    )


def _probe_rocm_smi(timeout_s: float = 3.0) -> Optional[HardwareSpec]:
    """Read product and VRAM from the same card, without importing ROCm bindings."""
    if shutil.which("rocm-smi") is None:
        return None

    cmd = ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        if proc.returncode != 0:
            return None
        cards = json.loads(proc.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if not isinstance(cards, dict):
        return None

    # HardwareSpec describes a homogeneous group. Don't pool unlike adapters
    # or assume every card has as much usable VRAM as the first one.
    detected = None
    capacities = []
    for key, card in cards.items():
        if not key.startswith("card") or not key[4:].isdigit() or not isinstance(card, dict):
            continue
        name = card.get("Card Series")
        if not isinstance(name, str) or not name.strip():
            continue
        try:
            vram_gb = round(int(card["VRAM Total Memory (B)"]) / 1024**3, 2)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if vram_gb <= 0:
            continue
        matched = match_gpu_name(name, vram_gb=vram_gb)
        if matched is None or matched.vendor != "amd":
            continue
        if detected is None:
            detected = matched.model_copy(update={"name": name.strip(), "source": "rocm-smi"})
        if matched.key == detected.key:
            capacities.append(vram_gb)

    if detected is None:
        return None
    return detected.model_copy(update={"vram_gb": min(capacities), "gpu_count": len(capacities)})


def _probe_apple_silicon() -> Optional[HardwareSpec]:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    try:
        brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2.0).strip()
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2.0).strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None

    mem_gb = mem_bytes / (1024.0 ** 3)
    usable_gpu_gb = round(mem_gb * 0.75, 2)
    bw = 546.0 if "Max" in brand else (800.0 if "Ultra" in brand else 200.0)
    tflops = 36.0 if "Max" in brand else (54.0 if "Ultra" in brand else 14.0)
    return HardwareSpec(
        key="apple_silicon",
        name=f"{brand} ({mem_gb:.0f}GB Unified)",
        vendor="apple",
        arch="Apple Silicon (Metal)",
        compute_capability="metal",
        vram_gb=usable_gpu_gb,
        memory_bandwidth_gbs=bw,
        fp16_tflops=tflops,
        fp8_tflops=0.0,
        supports_fp8=False,
        supports_bf16=True,
        hourly_rate_usd=0.0,
        gpu_count=1,
        source="sysctl",
    )


def probe_hardware(preset: Optional[str] = None, gpu_count: Optional[int] = None) -> HardwareSpec:
    """Detect local GPU hardware without importing PyTorch, or load a catalog preset."""
    if preset and preset.strip().lower() not in {"", "auto"}:
        return get_gpu_spec(preset, gpu_count=gpu_count or 1)

    detected = _probe_nvidia_smi() or _probe_rocm_smi() or _probe_apple_silicon()
    if detected is not None:
        if gpu_count is not None and gpu_count > 0:
            detected = detected.model_copy(update={"gpu_count": gpu_count})
        return detected

    return HardwareSpec(
        key="cpu_fallback",
        name=f"CPU ({platform.processor() or platform.machine()})",
        vendor="cpu",
        arch=platform.machine() or "x86_64",
        compute_capability="0.0",
        vram_gb=16.0,
        memory_bandwidth_gbs=50.0,
        fp16_tflops=2.0,
        fp8_tflops=0.0,
        supports_fp8=False,
        supports_bf16=False,
        hourly_rate_usd=0.0,
        gpu_count=1,
        source="cpu-fallback",
    )
