"""Typed Pydantic v2 data schemas for QuantServe v1."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class HardwareSpec(BaseModel):
    """Physical and pricing specifications for a target GPU or accelerator."""

    key: str
    name: str
    vendor: Literal["nvidia", "amd", "apple", "cpu"] = "nvidia"
    arch: str
    compute_capability: str = "0.0"
    vram_gb: float = Field(..., gt=0)
    memory_bandwidth_gbs: float = Field(..., gt=0)
    fp16_tflops: float = Field(..., gt=0)
    fp8_tflops: float = Field(default=0.0, ge=0)
    supports_fp8: bool = False
    supports_bf16: bool = True
    hourly_rate_usd: float = Field(default=0.0, ge=0)
    gpu_count: int = Field(default=1, ge=1)
    source: Literal["catalog", "nvidia-smi", "rocm-smi", "sysctl", "cpu-fallback"] = "catalog"

    @property
    def total_vram_gb(self) -> float:
        return self.vram_gb * self.gpu_count

    @property
    def ridge_point_flops_per_byte(self) -> float:
        return (self.fp16_tflops * 1000.0) / self.memory_bandwidth_gbs


class LiveGPUSample(BaseModel):
    """Point-in-time GPU telemetry sample captured via nvidia-smi."""

    timestamp_s: float
    gpu_index: int = 0
    memory_used_mb: float
    memory_total_mb: float
    power_draw_w: Optional[float] = None
    utilization_gpu_pct: Optional[float] = None


class ModelSpec(BaseModel):
    """Exact model architecture geometry extracted from Hugging Face config.json or catalog."""

    model_id: str
    architecture: str = "unknown"
    params_billion: float = Field(..., gt=0)
    num_layers: int = Field(..., gt=0)
    hidden_size: int = Field(..., gt=0)
    num_attention_heads: int = Field(..., gt=0)
    num_kv_heads: int = Field(..., gt=0)
    head_dim: int = Field(..., gt=0)
    vocab_size: int = Field(default=32000, gt=0)
    max_position_embeddings: int = Field(default=8192, gt=0)
    is_moe: bool = False
    num_experts: int = 1
    num_active_experts: int = 1
    kv_lora_rank: Optional[int] = None  # For DeepSeek MLA architectures
    qk_rope_head_dim: Optional[int] = None
    source: Literal["huggingface-api", "local-config", "catalog", "override"] = "catalog"


class PlannedConfig(BaseModel):
    """An analytically sized deployment configuration candidate."""

    quantization: str
    kv_cache_dtype: str
    tensor_parallel_size: int = Field(default=1, ge=1)
    max_model_len: int = Field(..., gt=0)
    max_num_seqs: int = Field(..., gt=0)
    max_num_batched_tokens: int = Field(..., gt=0)
    gpu_memory_utilization: float = Field(default=0.90, gt=0, le=1.0)
    enable_chunked_prefill: bool = True
    enable_prefix_caching: bool = True
    weight_vram_gb: float = Field(..., ge=0)
    kv_cache_vram_gb: float = Field(..., ge=0)
    activation_overhead_gb: float = Field(..., ge=0)
    total_estimated_vram_gb: float = Field(..., ge=0)
    vram_headroom_gb: float
    fits_hardware: bool
    notes: List[str] = Field(default_factory=list)


class PlanResult(BaseModel):
    """Full analytical sizing & export plan (explicitly marked as analytical, not measured)."""

    schema_version: str = "1.0"
    measurement_type: Literal["analytical_estimate"] = "analytical_estimate"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    model: ModelSpec
    hardware: HardwareSpec
    context_len: int
    target_concurrency: int
    recommended: PlannedConfig
    alternatives: List[PlannedConfig] = Field(default_factory=list)
    vllm_command: str
    sglang_command: str
    llamacpp_command: str = ""
    ollama_command: str = ""
    fit_suggestions: List[str] = Field(default_factory=list)


class RequestTelemetry(BaseModel):
    """Per-request measured serving telemetry from an OpenAI-compatible server."""

    request_id: str
    is_warmup: bool = False
    ok: bool = True
    status_code: Optional[int] = None
    error: Optional[str] = None
    ttft_ms: Optional[float] = None
    e2e_latency_ms: Optional[float] = None
    tpot_ms: Optional[float] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    inter_token_latencies_ms: List[float] = Field(default_factory=list)


class ServingMetrics(BaseModel):
    """Aggregated real measured serving SLOs across a benchmark run."""

    total_requests: int
    warmup_requests_excluded: int = 0
    successful_requests: int
    failed_requests: int
    error_rate_pct: float
    duration_seconds: float
    request_throughput_rps: float
    output_tokens_per_s: float
    total_tokens_per_s: float
    ttft_p50_ms: Optional[float] = None
    ttft_p95_ms: Optional[float] = None
    ttft_p99_ms: Optional[float] = None
    tpot_p50_ms: Optional[float] = None
    tpot_p95_ms: Optional[float] = None
    tpot_p99_ms: Optional[float] = None
    e2e_p50_ms: Optional[float] = None
    e2e_p95_ms: Optional[float] = None
    slo_ttft_ms: float
    slo_tpot_ms: float
    slo_goodput_rps: float
    slo_compliance_pct: float
    cost_per_1m_output_tokens_usd: Optional[float] = None


class TelemetrySummary(BaseModel):
    """Server-side and GPU telemetry scraped during a benchmark run."""

    peak_vram_gb: Optional[float] = None
    avg_vram_gb: Optional[float] = None
    total_vram_gb: Optional[float] = None
    avg_power_draw_w: Optional[float] = None
    gpu_samples_collected: int = 0
    kv_cache_usage_peak_pct: Optional[float] = None
    prefix_cache_hit_rate_pct: Optional[float] = None
    max_requests_waiting: Optional[int] = None
    prometheus_scraped: bool = False


class ProbeCaseResult(BaseModel):
    """Outcome of a single deterministic quality canary test case."""

    case_id: str
    probe_name: str
    passed: bool
    score: float = Field(..., ge=0.0, le=1.0)
    latency_ms: float = 0.0
    failure_reason: Optional[str] = None
    raw_excerpt: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ProbeSuiteResult(BaseModel):
    """Aggregated pass rate and details for one quantization-canary probe."""

    probe_name: str
    total_cases: int
    passed_cases: int
    pass_rate: float = Field(..., ge=0.0, le=1.0)
    mean_score: float = Field(..., ge=0.0, le=1.0)
    cases: List[ProbeCaseResult] = Field(default_factory=list)


class QualitySummary(BaseModel):
    """Combined quality summary across all executed probes."""

    overall_pass_rate: float = Field(..., ge=0.0, le=1.0)
    total_cases: int
    passed_cases: int
    suites: Dict[str, ProbeSuiteResult] = Field(default_factory=dict)


class BenchReport(BaseModel):
    """Complete measured benchmark + quantization-canary report for a live endpoint."""

    schema_version: str = "1.0"
    measurement_type: Literal["measured_live"] = "measured_live"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    label: str
    base_url: str
    model: str
    engine: str = "openai-compatible"
    quantization: Optional[str] = None
    kv_cache_dtype: Optional[str] = None
    profile: str = "agentic"
    concurrency: int = 4
    hourly_rate_usd: Optional[float] = None
    serving: ServingMetrics
    telemetry: TelemetrySummary = Field(default_factory=TelemetrySummary)
    quality: Optional[QualitySummary] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class MetricDelta(BaseModel):
    """Delta comparison for a single metric between baseline and candidate."""

    metric: str
    baseline: Optional[float] = None
    candidate: Optional[float] = None
    delta_abs: Optional[float] = None
    delta_pct: Optional[float] = None
    higher_is_better: bool = False
    improved: Optional[bool] = None


class CompareEntry(BaseModel):
    """Normalized summary row for one run in a 2-way or N-way comparison."""

    label: str
    model: str
    quantization: Optional[str] = None
    ttft_p95_ms: Optional[float] = None
    tpot_p95_ms: Optional[float] = None
    output_tokens_per_s: float
    slo_goodput_rps: float
    error_rate_pct: float
    peak_vram_gb: Optional[float] = None
    cost_per_1m_output_tokens_usd: Optional[float] = None
    overall_quality_pct: Optional[float] = None
    probe_scores_pct: Dict[str, float] = Field(default_factory=dict)
    is_pareto_optimal: bool = False


class CompareReport(BaseModel):
    """Comparison across 2+ BenchReports with deltas and Pareto frontier flags."""

    schema_version: str = "1.0"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    baseline_label: str
    entries: List[CompareEntry]
    deltas_vs_baseline: Dict[str, List[MetricDelta]] = Field(default_factory=dict)


class GatePolicy(BaseModel):
    """Regression policy thresholds for CI/CD gating."""

    require_measured: bool = True
    max_ttft_p95_increase_pct: float = 15.0
    max_tpot_p95_increase_pct: float = 15.0
    max_throughput_drop_pct: float = 15.0
    max_vram_increase_gb: Optional[float] = None
    max_error_rate_pct: float = 1.0
    max_overall_quality_drop_pp: float = 2.0
    min_overall_quality_pct: Optional[float] = None
    max_probe_drop_pp: Dict[str, float] = Field(
        default_factory=lambda: {
            "tool_calling": 3.0,
            "json_schema": 3.0,
            "long_context": 5.0,
            "coding_canary": 5.0,
        }
    )
    min_probe_score_pct: Dict[str, float] = Field(default_factory=dict)


class GateCheckItem(BaseModel):
    """Individual rule evaluation inside a regression gate."""

    rule: str
    passed: bool
    baseline_value: Optional[str] = None
    candidate_value: Optional[str] = None
    threshold: str
    detail: str


class GateResult(BaseModel):
    """Final pass/fail CI/CD gate verdict."""

    passed: bool
    baseline_label: str
    candidate_label: str
    checks: List[GateCheckItem] = Field(default_factory=list)
    summary: str
