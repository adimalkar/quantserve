# QuantServe — The Quantization & Serving Truth Engine

> **Did switching from BF16 to FP8/AWQ/GGUF—or upgrading vLLM/SGLang—just make your model faster, or did it silently break tool calling, JSON schemas, and long-context recall under load?**

**QuantServe** is a lightweight, zero-PyTorch CLI and GitHub Action that benchmarks **any OpenAI-compatible LLM server** (`vLLM`, `SGLang`, `Ollama`, `llama.cpp`, `TensorRT-LLM`, cloud APIs) for **both**:
1. **Real Serving SLOs & Hardware Telemetry** — concurrent streaming `TTFT`, `TPOT/ITL`, token throughput, SLO goodput, \$/1M output tokens, live vLLM/SGLang Prometheus `/metrics` (KV-cache saturation, prefix cache hit rate, queue depth), and `nvidia-smi` peak VRAM/power.
2. **Fast Deterministic Quantization-Canary Quality Probes** — catches silent quantization & parser collapse in ~30–60s without an LLM-as-a-judge:
   - `tool_calling` — strict OpenAI tool-call schema, argument types, multi-tool calls, abstention, and raw markup leakage detection (`<tool_call>`, `[TOOL_CALLS]`).
   - `json_schema` — nested typed JSON, enums, quote escaping, and zero markdown fence leakage.
   - `long_context` — needle-in-a-haystack across depths and context lengths (catches FP8/INT8 KV-cache drift).
   - `coding_canary` — subprocess-sandboxed Python unit tests targeting edge cases where 4-bit quantization degrades first.
   - `custom` — bring your own `--dataset my_prod_prompts.jsonl` with deterministic assertions.
3. **Analytical Sizing & Export (`quantserve plan`)** — fetches real Hugging Face `config.json` geometry + a 35+ GPU catalog to calculate exact weight + GQA/MLA KV-cache VRAM and generate valid `vLLM`, `SGLang`, `Docker Compose`, and `Kubernetes` manifests.

---

## Why QuantServe?

| Tool | Speed / SLOs | Tool-Calling & JSON Quality | Long-Context KV Drift | VRAM & Cost Pareto | CI PR Gate | Zero-PyTorch Install |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GuideLLM / AIPerf | ✅ | ❌ | ❌ | Partial | ❌ | Partial |
| `lm-evaluation-harness` | ❌ | Partial | Partial | ❌ | ❌ | ❌ |
| `llmfit` | Offline est. | ❌ | ❌ | Offline est. | ❌ | ✅ |
| **QuantServe v1** | **✅ Live SSE** | **✅ Deterministic** | **✅ Needle** | **✅ Live + HTML** | **✅ Action** | **✅ 4 tiny deps** |

---

## Install (2 seconds, zero PyTorch)

```bash
pip install -e .
```

Core dependencies are just `httpx`, `pydantic`, `pyyaml`, and `rich`. Runs cleanly on Linux, macOS, Windows, and standard GitHub Actions CPU runners.

---

## 60-Second Quickstart

### 1. Plan a deployment before spinning up GPUs (`quantserve plan`)
Pulls real Hugging Face `config.json` dimensions (or `--offline` catalog) and sizes weights + KV cache + Tensor Parallelism:

```bash
quantserve plan Qwen/Qwen2.5-32B-Instruct --gpu l40s --context 8192 --concurrency 16
quantserve plan meta-llama/Llama-3.1-70B-Instruct --gpu h100 --gpu-count 2 --export-format docker --export-output docker-compose.yml
```

> **Transparency note:** `quantserve plan` outputs **analytical VRAM estimates** (`measurement_type: analytical_estimate`). Always verify live performance and quality with `quantserve bench`.

### 2. Benchmark a live endpoint for SLOs + Quantization Canaries (`quantserve bench`)
Works with any running `vLLM`, `SGLang`, `Ollama`, or `llama.cpp` server:

```bash
# Baseline (e.g. BF16 or FP8)
quantserve bench http://localhost:8000 \
  --label "Qwen2.5-32B FP8" \
  --quant fp8 --kv-cache auto \
  --profile agentic --concurrency 8 --requests 32 \
  --hourly-rate 1.15 \
  --probes all \
  --output reports/fp8.json

# Candidate (e.g. INT4 AWQ + FP8 KV cache)
quantserve bench http://localhost:8001 \
  --label "Qwen2.5-32B AWQ + FP8-KV" \
  --quant awq --kv-cache fp8 \
  --profile agentic --concurrency 8 --requests 32 \
  --hourly-rate 1.15 \
  --probes all \
  --output reports/awq_fp8kv.json
```

Replay real production traces or run your own domain assertions:
```bash
quantserve bench http://localhost:8000 --trace traces/rag_assistant.jsonl --dataset examples/custom_probes.jsonl -o reports/custom.json
```

### 3. Compare runs & generate an interactive HTML Pareto report (`quantserve compare`)

```bash
quantserve compare reports/fp8.json reports/awq_fp8kv.json \
  --html reports/pareto.html \
  --markdown reports/summary.md
```

Produces:
- A copy-paste **GitHub / Reddit / HN Markdown table** with deltas and `★` Pareto-optimal markers.
- A **self-contained HTML dashboard** (inline SVG Throughput-vs-Quality Pareto frontier + per-probe pass/fail drilldown, zero external CDN dependencies).

### 4. Gate model/quant/engine upgrades in CI/CD (`quantserve gate` + GitHub Action)

```bash
quantserve gate \
  --baseline reports/fp8.json \
  --candidate reports/awq_fp8kv.json \
  --policy examples/policy.yaml
```

Or drop directly into `.github/workflows/llm-gate.yml`:

```yaml
- uses: adimalkar/quantserve@v1
  with:
    baseline: reports/baseline.json
    candidate: reports/candidate.json
    policy: examples/policy.yaml
    comment-pr: 'true'
```

### 5. Inspect hardware & detect workload trace drift

```bash
quantserve hardware                     # Live nvidia-smi / Apple Silicon probe (no PyTorch)
quantserve hardware --list              # List 35+ datacenter, consumer & Apple Silicon GPUs
quantserve analyze traces/rag_assistant.jsonl --compare-baseline traces/coding_assistant.jsonl
```

---

## Development & Testing

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
make test PYTHON=python
```

The test suite exercises every layer—including real local HTTP/SSE OpenAI-compatible server integration tests, Prometheus `/metrics` scraping, sandboxed coding-canary execution, Pareto comparison, HTML/Markdown generation, policy gating, and CLI end-to-end flows.

## Current Status & Limitations (v1.0 Foundation)

QuantServe v1.0 replaces the earlier synthetic/simulated prototype with a zero-PyTorch, real-measurement architecture. Be aware of the current scope before adopting it in production:

- **Built-in canary probes are a fast starter set (9–13 cases across 4 probes):** Useful for smoke-testing parser/schema/KV-cache breakage, but not yet a statistically large evaluation suite. Use `--dataset` with your own production prompts for domain-critical gating.
- **No empirical benchmark table published yet:** Real GPU measurements across quantized checkpoints (`BF16` vs `FP8` vs `AWQ` vs `GGUF`) are planned next.
- **Upcoming focus:** Expanding statistical depth (logprob KL-divergence / silent quantization detection, shadow traffic replay on real production requests, live `doctor` diagnostics, and larger non-memorized probe suites).

## Contributing & License

MIT License ([LICENSE](LICENSE)). Pull requests to `main` require passing CI checks (`Tests / Python 3.10`, `Tests / Python 3.12`, `Build package`). See [CONTRIBUTING.md](CONTRIBUTING.md).
