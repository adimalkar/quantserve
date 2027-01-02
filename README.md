<!-- mcp-name: io.github.adimalkar/quantserve -->
<div align="center">

# QuantServe

### Cut your LLM bill by 60–90% — and auto-heal the JSON & tool-call quirks that stop you from switching.

**Drop-in Shadow Proxy • 1-Click Auto-Bridge • Token & Quota Savers • Gradual Canary Router • Local 3-Pane Studio UI • 3-Tool MCP Server**
for migrating and stretching quotas across **multi-model coding harnesses** (OpenCode, Hermes Agent, Cline, Roo Code, Claude Code, Cursor), **cheaper cloud APIs** (OpenAI, Anthropic, DeepSeek, Groq, OpenRouter, Together, Fireworks), **and self-hosted models** (Ollama, vLLM, SGLang, llama.cpp).

[![PyPI](https://img.shields.io/pypi/v/quantserve.svg?color=3776AB&logo=pypi&logoColor=white)](https://pypi.org/project/quantserve/)
[![CI](https://github.com/adimalkar/quantserve/actions/workflows/ci.yml/badge.svg)](https://github.com/adimalkar/quantserve/actions/workflows/ci.yml)
[![GitHub Marketplace](https://img.shields.io/badge/Marketplace-QuantServe%20Gate-2563EB?logo=githubactions&logoColor=white)](https://github.com/marketplace/actions/quantserve-regression-gate)
[![quantserve MCP server – quality and maintenance score on Glama](https://glama.ai/mcp/servers/adimalkar/quantserve/badges/score.svg)](https://glama.ai/mcp/servers/adimalkar/quantserve)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-22C55E.svg)](LICENSE)
[![Zero Infra](https://img.shields.io/badge/infra-SQLite%20only%20%7C%200%20PyTorch-0EA5E9)](#why-quantserve)
[![Protocols](https://img.shields.io/badge/protocols-OpenAI%20%2B%20Anthropic%20%2B%20MCP-8B5CF6)](#plug-into-any-stack)
[![Good First Issues](https://img.shields.io/github/issues/adimalkar/quantserve/good%20first%20issue?color=7057ff&label=good%20first%20issues)](https://github.com/adimalkar/quantserve/issues?q=is%3Aopen+is%3Aissue+label%3A%22good+first+issue%22)

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-adimalkar-quantserve-792c5ada/badge.svg)](https://www.tensorblock.co/mcp/servers/github-adimalkar-quantserve-792c5ada)

[30s Demo](#try-it-in-30-seconds-no-api-keys) •
[1-Click Auto-Bridge](#1-click-auto-bridge-dont-just-spot-failures-fix-them) •
[Visual Tour](#zero-code-configure--gradual-canary-rollout) •
[Token & Quota Savers](#5-third-party-token--quota-savers) •
[Plug Into Any Stack](#plug-into-any-stack) •
[Why QuantServe](#why-quantserve) •
[FAQ](#frequently-asked-questions) •
[Contribute](#development--contributing) •
[llms.txt](llms.txt)

<br />

<img src="docs/assets/studio-ui.png" alt="QuantServe Local 3-Pane Web Studio UI showing GPT-4o vs GPT-4.1-mini across 36 full-scale shadow captures and 4 coding-agent sessions on vLLM, FastAPI, LiteLLM, LangChain, Pydantic, llama.cpp, and OpenCode — catching a real severity & needs_human flip on Pydantic #14412 with $706.46/mo savings and Primary A/A 94.4% baseline" width="100%" />

<sub><em>Live local Web Studio UI (<code>uvx quantserve --demo</code>): 36 full-scale real captures (up to 4.5 KB nested JSONs + 4 multi-turn coding-agent sessions) across <strong>vLLM, FastAPI, LiteLLM, LangChain, Pydantic, llama.cpp &amp; OpenCode</strong> — catches silent decision flips, unsafe tool diffs, and proves 1-click Auto-Bridge fixes at $0.</em></sub>

</div>

---

## Try It in 30 Seconds (No API Keys)

Explore the full 3-pane Web Studio UI right now with **36 full-scale real recorded shadow captures** (up to 4.5 KB deeply nested manifest/PR-review/SRE-triage JSONs, full multi-hunk diffs, and **4 multi-turn coding-agent sessions** with full 6-tool schemas) run through QuantServe against 7 popular open-source repositories (**[vLLM](https://github.com/vllm-project/vllm)**, **[FastAPI](https://github.com/fastapi/fastapi)**, **[LiteLLM](https://github.com/BerriAI/litellm)**, **[LangChain](https://github.com/langchain-ai/langchain)**, **[Pydantic](https://github.com/pydantic/pydantic)**, **[llama.cpp](https://github.com/ggml-org/llama.cpp)**, and **[OpenCode](https://github.com/anomalyco/opencode)**) — zero Postgres, zero Redis, zero PyTorch, zero fake placeholder numbers:

```bash
# 1-command zero-install demo (with uv):
uvx quantserve --demo

# Or install via pip:
pip install quantserve
quantserve --demo
```

<details>
<summary>Or run with Docker (2 commands)</summary>

```bash
docker build -t quantserve .
docker run -p 8080:8080 quantserve --demo
```

</details>

**Real measured results bundled in `--demo` (`GPT-4o` Primary vs. 3 candidates + `Primary (Self A/A)` at 100k req/mo):**

| Candidate (vs. `openai/gpt-4o`) | Raw Parity | vs. Primary A/A (`94.4%`) | Projected Savings | P95 Latency | What QuantServe Caught |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`GPT-4.1-mini`** | **77.8%** (`28/36`) | **82.4%** of ceiling | **$706.46/mo** (`82.5%`) | `2.5× slower` | 100% on 4.5 KB manifests & commits; caught 6 silent `json_decision_flip`s (e.g., Pydantic `#14412` downgraded `needs_human: true → false`) + 2 `needs_review` multi-line `Edit` diffs |
| **`Llama-4-Maverick`** | 61.1% (`22/36`) | 64.7% of ceiling | **$752.83/mo** (`87.9%`) | `1.3× slower` | 8 real `missing_tool_call` coding-agent failures (text instead of `Edit`/`Bash`) + 4 decision flips + 2 JSON type mismatches |
| **`Gemini-2.5-Flash-Lite`** | 55.6% → **61.1%** w/ Bridge | 58.9% of ceiling | **$811.72/mo** (`94.8%`) | **`2.0× faster`** | 2 `broken_json` fence leaks (**auto-healed at `$0`**) + 4 `json_type_mismatch` + 6 decision flips + 4 `needs_review` `Edit` diffs |
| **`Primary (Self A/A)`** | **94.4%** (`34/36`) | `100%` ceiling | Baseline (`0 diverged`) | `1.2× faster` | Real GPT-4o self-consistency ceiling (2 `needs_review` on free-form `Edit` context lines, 0 hard defects) |

**What opens immediately at `http://127.0.0.1:8080`:**
- **Safe-to-Switch Verdict + Primary A/A Self-Baseline** (`READY TO SWITCH`, `REVIEW DIVERGENCES`, or `DO NOT SWITCH`) with raw parity %, `needs_review` count, and comparison against Primary's own A/A ceiling (`94.4%`)
- **Interactive Monthly Savings Slider** (`10k → 1M req/mo`) & **P95 Latency Delta** (`2.0× faster` on `Gemini-2.5-Flash-Lite` or slowdown warnings)
- **Grouped `$0` Failure Filters** (`json_decision_flip`, `tool_action_diff`, `missing_tool_call`, `json_type_mismatch`, `broken_json`, `tool_side_effect_mismatch`, `markdown_fence_leak`, `refusal_mismatch`)
- **✨ 1-Click Auto-Bridge & Prove** — click it on `Gemini-2.5-Flash-Lite` to heal `broken_json` markdown fence leaks at `$0` (`55.6% → 61.1%`) while honestly keeping real decision flips flagged
- **4 Multi-Turn Coding-Agent Sessions (`Sessions (4)`), Side-by-Side Diff Inspector, Playground & Universal Log Importer** (real 3-turn sessions on `vllm`, `fastapi`, `litellm`, and `opencode` with full 6-tool schemas)

---

## Why Builders Switch to QuantServe

You are paying for **GPT-4o** or **Claude Sonnet** in production. Cheaper models — **GPT-4.1-mini, DeepSeek-V3, Claude Haiku, Llama 4, Gemini Flash, or local Ollama/vLLM/Qwen** — cost **5× to 25× less**.

So why haven't you switched?
1. **Silent structural & decision regressions:** Synthetic benchmarks never tell you when `GPT-4.1-mini` silently downgrades a real `pydantic` DoS bug from `high / needs_human: true` to `medium / needs_human: false`, when `Llama-4-Maverick` skips `Edit`/`Bash` tool calls on 8/12 coding-agent turns, or when `Gemini-2.5-Flash-Lite` wraps raw JSON in ```` ```json ```` fences across your `OpenCode` and `llama.cpp` pipelines.
2. **Every other tool stops at a red X:** Eval suites tell you *"55.6% parity — DO NOT SWITCH"*, then leave you to give up or spend days writing fragile prompt hacks.
3. **Coding harnesses burn through rate limits:** Multi-model agents (OpenCode, Hermes Agent, Cline, Claude Code) get stuck in retry loops, bust prompt caches, or die mid-session on HTTP `429`/`529`.

**QuantServe fixes all three in one lightweight local Python + SQLite tool.**

---

## 1-Click Auto-Bridge: Don't Just Spot Failures, Fix Them

Every proxy and eval tool can tell you a cheaper model broke on your JSON or tool traffic. **QuantServe is the only tool that inspects those exact shadow failures, synthesizes a candidate-only compatibility adapter, and proves the parity lift via `$0` Primary replay before you route a single user.**

<div align="center">
<img src="docs/assets/auto-bridge-proof.png" alt="QuantServe 1-Click Auto-Bridge modal showing Gemini-2.5-Flash-Lite (2.0x faster, $811.72/mo savings) healing broken_json markdown fence leaks on anomalyco/opencode and ggml-org/llama.cpp at $0 while keeping genuine decision flips flagged" width="100%" />
</div>

### How Auto-Bridge Works
1. **Diagnose (Zero Guesswork):** Reads your captured failure clusters (`broken_json`, `tool_markup_leak`, `tool_arg_mismatch`, `json_type_mismatch`, `candidate_error`, reasoning-token truncation).
2. **Synthesize Candidate-Only Shims (Primary Untouched):** Generates a portable, inspectable `BridgeProfile` in `quantserve.yaml`:
   - **Request Shims:** Drops unsupported parameters (`drop_params`, e.g., `strict`, `prediction`), bumps `max_tokens` when reasoning models truncate mid-JSON (`min_max_tokens`), attaches inferred JSON schemas (`response_format`), and appends a tiny candidate-only formatting overlay.
   - **Streaming-Safe Wire Healers:** Transpiles leaked `<tool_call>` / XML markup into native `tool_calls`, strips ```` ```json ```` markdown fences & conversational preambles, and coerces stringified numeric/boolean scalars to match the exact expected JSON & tool parameter schemas.
3. **Prove at `$0` Primary Cost:** Re-scores your failing captures locally (offline wire preview or live candidate replay) and shows the exact **Before → After** parity jump before you click **Enable Bridge Live**.

```bash
# CLI / Coding Agent workflow — preview at $0, then apply to quantserve.yaml
quantserve bridge --offline --agent
quantserve bridge --apply
```

<details>
<summary>Real verified CLI output from <code>quantserve bridge --candidate "Gemini-2.5-Flash-Lite" --offline --agent</code></summary>

```json
{
  "candidate": "Gemini-2.5-Flash-Lite",
  "mode": "wire_preview",
  "before": {"matched": 20, "compared": 36, "diverged": 12, "parity_pct": 55.6, "verdict": "DO_NOT_SWITCH"},
  "after":  {"matched": 22, "compared": 36, "diverged": 10, "parity_pct": 61.1, "verdict": "DO_NOT_SWITCH"},
  "fixed_count": 2,
  "fixed_by_type": {"broken_json": 2},
  "rationale": [
    "Inject ground-truth JSON Schema via constrained response_format.",
    "Strip markdown ```json fences & conversational preambles around JSON outputs.",
    "Coerce stringified numeric/boolean scalars to match expected JSON & tool parameter schemas.",
    "Attach candidate-only formatting overlay (Primary prompt & cache untouched)."
  ],
  "applied": false
}
```

</details>

---

## Verified Workflow Split: Offload 100%-Parity Workflows Now (Zero ML Router)

Even after Auto-Bridge fixes wire formatting, a cheaper model often nails **100% of your JSON extractors, commit messages, and read/verify agent steps** while still failing on **complex PR reviews or multi-line code edits**. A single global `77.8% DO NOT SWITCH` verdict leaves half your savings on the table — and opaque ML prompt routers break production schemas.

**QuantServe's Verified Workflow Split** deterministically fingerprints every request's `(system_prompt_skeleton, output_contract, tool_schema_set, agent_turn_phase)` using pure-Python SHA-256 (zero ML classifier, zero extra dependencies):

<div align="center">
<img src="docs/assets/workflow-split.png" alt="QuantServe Verified Workflow Split showing 4 verified 100%-parity workflows offloaded on GPT-4.1-mini saving $309.54/mo (47.2% of traffic) while keeping PR reviews, SRE triage, and Post-Read Edit turns safely on GPT-4o Primary" width="100%" />
</div>

1. **Deterministic Per-Workflow Proof:** Breaks parity %, traffic share %, and `$/mo` savings down per workflow (`Build-systems Metadata Extractor 5/5 = 100%`, `Commit Messages 4/4 = 100%`, `Coding Agent Initial & Post-Edit 4/4 = 100%` → **Ready to Offload**; `PR Review 57%`, `SRE Bug Triage 50%`, `Coding Agent Post-Read Edit 50%` → **Keep on Primary**).
2. **1-Click Selective Offload (OpenAI + Anthropic):** Click **`⚡ Offload Verified Workflows`** in Studio (or run `quantserve split --apply`). Routes *only* 100%-proven workflows (`X-QuantServe-Route: workflow-split`, `X-QuantServe-Workflow: wf_...`) to the cheaper candidate; **all unverified and unseen prompt shapes stay safely on Primary**.
3. **Self-Protecting Auto-Revert:** Continuously shadows **5%** of offloaded requests against Primary in the background — and **automatically reverts a workflow back to Primary** (persisted to `quantserve.yaml` + surfaced in Studio) if live parity drops or a dangerous `tool_side_effect_mismatch` occurs.

```bash
# Inspect fingerprinted workflows & 100%-parity savings breakdown
quantserve split --demo

# Offload all 100%-parity verified workflows (persists rules to quantserve.yaml)
quantserve split --apply

# Toggle one workflow or revert all traffic back to Primary
quantserve split --workflow wf_5354dfc34af2 --disable
quantserve split --disable
```

---

## Codebase Auto-Scan & Multi-Model Compare

Don't want to hand-hunt scattered log files or write synthetic benchmark scripts? Point QuantServe at any local repository directory (**Scan Repo** in Studio, or `quantserve scan`) to automatically fetch everything relevant and compare multiple candidate models side-by-side:

<div align="center">
<img src="docs/assets/repo-scan.png" alt="QuantServe Scan Codebase modal showing Mode 1 discovered traces ($0 Primary), Mode 2 full-scale codebase files and git diffs, multi-model selector, pre-run cost preview, and side-by-side multi-model comparison results" width="100%" />
</div>

- **Mode 1 — Existing LLM Traces & Coding-Agent Sessions (`$0` Primary Cost):** Automatically discovers valid `.jsonl`, `.json`, and `.csv` traces inside your repo **plus** matching **Claude Code** sessions (`~/.claude/projects/`) and **OpenAI Codex** rollouts (`~/.codex/sessions/`) whose `cwd` belongs to the repo — while skipping non-LLM configs, lockfiles, `.gitignore` entries, `.env*`, and secrets.
- **Mode 2 — Full-Scale Codebase Files, Schemas & Git Diffs:** Fetches substantial real repo files (OpenAPI/JSON schemas, manifests & CI workflows, multi-file `git show` commit diffs, structured JSON/YAML configs, and core source modules up to 7.5 KB each — never tiny stubs) and synthesizes full-depth structured-output & 6-tool coding-agent tasks with crisp workflow fingerprints.
- **Pre-Run Token & Cost Preview + Multi-Model Picker:** Preview exact Primary and per-Candidate USD estimates *before* calling any API, select multiple candidates (plus optional Primary A/A baseline), and inspect side-by-side diffs & Workflow Split readiness in one click.

```bash
# Dry-run scan (0 API calls): list traces, sessions, full-scale repo tasks & exact cost estimate
quantserve scan .

# Mode 1 ($0 Primary): import discovered traces + Claude Code/Codex sessions & replay across models
quantserve scan . --import-traces

# Mode 1 + Mode 2: full codebase multi-model comparison across all configured candidates
quantserve scan . --run --candidates "DeepSeek V3,Local Ollama"
```

---

## Zero-Code Configure & Gradual Canary Rollout

No hand-editing YAML unless you want to. Click **Configure** in the Web Studio to auto-scan local servers (**Ollama, vLLM, SGLang, llama.cpp**), pick 1-click cloud presets (**OpenAI, Anthropic, DeepSeek, Groq, OpenRouter, Together, Fireworks**), verify connectivity, and tune your rollout safely:

<div align="center">
<img src="docs/assets/studio-configure.png" alt="QuantServe Web Studio Configure modal showing Scan Now local discovery, 1-click cloud presets, Primary and Candidate settings, token pricing, concurrency, and Test Connection" width="100%" />
</div>

### Safe Cutover: `0%` Shadow → `10%` Canary → `100%` Migration
- **Zero-Latency Shadowing (`0%` Canary):** Primary responses stream straight back to your app while candidate models mirror asynchronously in the background.
- **Session-Sticky Gradual Canary (`1%–100%`):** Slide **Canary Traffic** up once parity (with or without Auto-Bridge) hits your bar. Multi-turn coding-agent sessions stay pinned to one model so tool context never thrashes mid-task (`quantserve task list --agent` lists tracked sessions; `quantserve status --agent` summarizes task-level outcomes).
- **Automatic Zero-Downtime Fallback:** If a candidate returns HTTP `5xx`, times out, or drops the connection, QuantServe transparently falls back to Primary (`X-QuantServe-Route: canary | primary | canary-fallback-primary`).
- **Strictly Opt-In AI Judge:** Deterministic JSON, tool-call, refusal, and latency checks run locally for **`$0`**. Need semantic grading on ambiguous plain-text replies? Run `quantserve judge --limit 10` explicitly (capped by `max_daily_spend_usd`).

---

## How It Works

<div align="center">
<img src="docs/assets/architecture.png" alt="QuantServe Architecture: Zero-code OpenAI & Anthropic Local Proxy with 5 Token & Quota Savers, async shadow mirroring to cheaper/local candidates, local SQLite storage, $0 deterministic diff engine, 1-Click Auto-Bridge self-healing adapter loop, and Web Studio / CLI / 3-Tool MCP surfaces" width="100%" />
</div>

---

## 5 Third-Party Token & Quota Savers

Even before you switch models, routing **OpenCode, Hermes Agent, Cline, Roo Code, Claude Code**, or cloud apps through QuantServe stretches your existing third-party token limits — with live savings surfaced in the Studio UI, `quantserve status`, and MCP `quantserve_summary`:

| Token / Quota Saver | Default | How It Protects Third-Party Usage Limits |
| :--- | :---: | :--- |
| **Auto Prompt-Cache Breakpoints** (`auto_prompt_cache`) | **ON** | Injects Anthropic/OpenRouter `cache_control: {"type": "ephemeral"}` on static system, tool, and multi-turn history blocks (up to **90% off cached input tokens**), plus a **Prefix Cache-Bust Detector** warning when dynamic system prompts break caching. |
| **Runaway Agent Loop Guard** (`loop_guard_max_identical: 3`) | **ON** | Halts identical consecutive multi-turn/tool retry loops inside a 120s window before a stuck agent drains your 5-hour or daily quota. |
| **Primary Exact-Match Retry Cache** (`primary_cache_ttl_s`) | Opt-in (`0`s) | Serves identical low-temperature (`<= 0.2`) primary retries straight from local SQLite for **`$0` / 0 upstream tokens** (JSON & SSE). |
| **Auxiliary Utility Offload** (`offload_auxiliary`) | Opt-in (`false`) | Routes zero-tool housekeeping turns (chat titles, commit messages, tiny summaries) to your cheap/local Candidate so frontier quota stays reserved for real coding. |
| **Primary `429`/`529` Quota Failover** (`quota_fallback_to_candidate`) | Opt-in (`false`) | Fails over mid-session to your Candidate when Primary hits rate limits (`429`) or provider overload (`529`) (`X-QuantServe-Route: quota-fallback`). |

### Core Shadow-Testing Guardrails

| Guardrail | How QuantServe Saves Money & Context |
| :--- | :--- |
| **`$0` Primary Re-billing** | Primary responses are captured once in SQLite; `quantserve replay` and `quantserve bridge` test new candidates without ever calling GPT-4o / Claude again. |
| **SHA256 SQLite Cache** | Content-addressed `response_cache` serves repeated candidate prompts instantly at **`$0` / 0 tokens**. |
| **`$0` Deterministic Diffs** | Catches broken JSON, missing keys, type mismatches, decision flips, `<tool_call>` leaks, wrong tool names/args, dangerous shell/file side-effect mismatches, unreviewed tool-action diffs (`needs_review`), refusals, and 2× latency spikes locally. Set `strict_json_values: true` in `quantserve.yaml` to fail on any JSON or tool argument value difference. |
| **Daily Spend Circuit-Breaker** | `max_daily_spend_usd` auto-pauses paid cloud shadow/judge calls when hit, while keeping `$0` local Ollama/vLLM mirroring unlimited. |
| **3-Tool Thin MCP (~1.3K tok)** | Exposes only `quantserve_summary`, `quantserve_inspect`, and `quantserve_replay` with full annotations & `outputSchema` — 10×–30× smaller than typical 30–50 tool MCP servers. |

---

## Plug Into Any Stack

One lightweight Python + SQLite package ships **all three surfaces**: Drop-in Proxy + Web Studio, One-Line Python SDK, and Zero-Waste Coding Agent (`SKILL.md` + 3-Tool MCP).

### 1. Zero Code Change — Drop-In OpenAI & Anthropic Proxy

Keep your existing SDKs, apps, or no-code tools untouched — just point the base URL at QuantServe:

```bash
# OpenAI-compatible apps (OpenAI SDK, LangChain, Vercel AI SDK, Open WebUI, Cursor, n8n)
OPENAI_BASE_URL=http://127.0.0.1:8080/v1

# Anthropic / Claude apps (Anthropic SDK, Claude Code)
# Speaks native /v1/messages and translates system, tool_use, tool_result & input_schema to ANY OpenAI, local Ollama/vLLM, or Claude candidate!
ANTHROPIC_BASE_URL=http://127.0.0.1:8080
```

### 2. Multi-Model Harnesses, Python SDK & MCP Server

<details>
<summary><b>OpenCode</b> (<code>opencode.json</code> — Proxy + MCP)</summary>

```json
{
  "provider": {
    "quantserve": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "quantserve": { "id": "quantserve", "name": "QuantServe Proxy", "tool_call": true }
      }
    }
  },
  "mcp": {
    "quantserve": { "type": "local", "command": ["uvx", "quantserve", "mcp"], "enabled": true }
  }
}
```

</details>

<details>
<summary><b>Hermes Agent</b> (<code>~/.hermes/config.yaml</code> — Proxy + MCP)</summary>

```yaml
model:
  provider: custom
  default: quantserve
  base_url: http://127.0.0.1:8080/v1
  api_mode: openai
mcp_servers:
  quantserve:
    command: uvx
    args: ["quantserve", "mcp"]
```

</details>

<details>
<summary><b>Cline / Roo Code &amp; OpenRouter</b></summary>

- **Cline / Roo Code:** Select **OpenAI Compatible** → Base URL `http://127.0.0.1:8080/v1`, Model ID `quantserve` (or Anthropic Base URL `http://127.0.0.1:8080`).
- **OpenRouter (1-Key Multi-Model):** Set Primary or Candidate Base URL to `https://openrouter.ai/api/v1` (`OPENROUTER_API_KEY`) — QuantServe automatically sends attribution headers (`HTTP-Referer`, `X-Title: QuantServe`) and injects prompt-cache breakpoints on Claude/Gemini routes.

</details>

<details>
<summary><b>One-Line Python SDK</b> (No Proxy Process Required)</summary>

```python
import os
from openai import OpenAI
from quantserve import shadow_client

# Example A: Shadow GPT-4o against DeepSeek-V3 (cloud API)
client = shadow_client(
    OpenAI(),
    candidate="https://api.deepseek.com/v1",
    model="deepseek-chat",
    api_key=os.environ["DEEPSEEK_API_KEY"],
)

# Example B: Shadow against local Ollama / vLLM at $0
# client = shadow_client(OpenAI(), candidate="http://127.0.0.1:11434/v1", model="qwen2.5:14b")
```

All captures write to `.quantserve/captures.db` and show up live when you run `quantserve`.

</details>

<details open>
<summary><b>Claude Code, Cursor &amp; Coding Agents</b> (Progressive <code>SKILL.md</code> + 3-Tool MCP Server)</summary>

```bash
# Progressive-disclosure SKILL.md (~40 tokens until invoked)
quantserve skill install --target opencode   # or: global-opencode | hermes | claude | cursor | gemini | codex | global-claude | global-gemini

# Or add the ultra-thin 3-tool stdio MCP server (~1.3K-token schema, ~150-token digests)
uvx quantserve mcp
```

```json
{
  "mcpServers": {
    "quantserve": {
      "command": "uvx",
      "args": ["quantserve", "mcp"]
    }
  }
}
```

Browse discovered tools, check quality scores, or test live in [MCP Inspector](https://glama.ai/mcp/inspector) on the [QuantServe Glama listing](https://glama.ai/mcp/servers/adimalkar/quantserve):

[![quantserve MCP server – quality and maintenance score on Glama](https://glama.ai/mcp/servers/adimalkar/quantserve/badges/card.svg)](https://glama.ai/mcp/servers/adimalkar/quantserve)

</details>

### Token-Budgeted Agent Output (~200 Tokens, Not Megabytes of Logs)

Agents call `quantserve status --agent` (or MCP tool `quantserve_summary`), inspect only failing IDs (`quantserve inspect triage-pydantic-14412 --agent`, ~200 tokens), and synthesize/verify fixes via `quantserve bridge --offline --agent`:

```json
{
  "candidate": "GPT-4.1-mini",
  "all_candidates": ["GPT-4.1-mini", "Gemini-2.5-Flash-Lite", "Llama-4-Maverick", "Primary (Self A/A)"],
  "verdict": "DO_NOT_SWITCH",
  "verdict_summary": "Correct 28/36 (77.8%) · 2 needs review · saves $706.46/mo · vs Primary A/A 94.4%",
  "compared": 36,
  "parity_pct": 77.8,
  "needs_review": 2,
  "self_baseline": {"parity_pct": 94.4, "relative_pct": 82.4, "compared": 36},
  "est_monthly_savings_usd": 706.46,
  "savings_pct": 82.5,
  "today_spend_usd": 0.0,
  "quota_saved": {"tokens": 0, "cost_usd": 0.0, "loops": 0, "cache_hits": 0, "prefix_bust": false},
  "failure_clusters": [
    {"type": "json_decision_flip", "count": 6, "sample_ids": ["triage-llamacpp-35815", "triage-pydantic-14412", "triage-litellm-61208"]},
    {"type": "tool_action_diff", "count": 2, "sample_ids": ["fastapi-agent-t2-edit", "vllm-agent-t2-edit"]}
  ]
}
```

---

## Why QuantServe?

| Capability | QuantServe | LiteLLM Proxy | Promptfoo | DIY Scripts |
| :--- | :---: | :---: | :---: | :---: |
| Single `pip install` / `uvx`, SQLite-only (0 Postgres/Redis) | ✅ | ❌ | ✅ | ✅ |
| Drop-in OpenAI **+** Anthropic live shadow proxy | ✅ | ⚠️ Routing | ❌ Offline eval | DIY |
| Built-in 3-pane local Diff Studio & Monthly `$` Calculator | ✅ | ❌ | ⚠️ Table UI | ❌ |
| `$0` deterministic JSON / tool-call / `<tool_call>` diff | ✅ | ❌ | ⚠️ Config YAML | DIY |
| **✨ 1-Click Auto-Bridge** (auto-heal candidate quirks, proven by `$0` replay) | ✅ | ❌ | ❌ | ❌ |
| **5 Token & Quota Savers** (prompt-cache, loop guard, `429` failover) | ✅ | ⚠️ Budget only | ❌ | ❌ |
| Gradual `0% → 100%` session-sticky Canary with auto-fallback | ✅ | ✅ | ❌ | ❌ |
| Token-budgeted `--agent` CLI, `SKILL.md` & 3-tool MCP | ✅ | ❌ | ❌ | ❌ |
| GPU VRAM Sizing (`plan`) + Live SLO Benchmark (`bench`) | ✅ | ❌ | ❌ | ❌ |

---

## GitHub Actions Regression Gate & Full CLI Reference

Prevent model upgrades, quantization changes, or serving-flag tweaks from silently degrading latency or tool-calling quality in pull requests:

```yaml
- name: QuantServe Regression Gate
  uses: adimalkar/quantserve@v2.2.2
  with:
    baseline: benchmarks/baseline.json
    candidate: benchmarks/candidate.json
    policy: examples/policy.yaml
    comment-pr: 'true'
```

Or gate directly on your SQLite shadow capture parity in one line:

```bash
quantserve status --min-parity 95.0
```

<details>
<summary><b>Full CLI Reference</b></summary>

| Command | What It Does |
| :--- | :--- |
| `quantserve` (or `quantserve ui` / `--demo`) | Launch Local Web Studio UI + Shadow/Canary Proxy (`:8080`, or preloaded demo with `--demo`) |
| `quantserve init` | Auto-discover local LLM servers & write `quantserve.yaml` |
| `quantserve status --agent` | ~150-token verdict, savings, task outcomes, and failure clusters (`--min-parity` for CI) |
| `quantserve inspect <id> --agent` | ~200-token single-request Primary vs. Candidate diff |
| `quantserve bridge --offline --agent` | Synthesize & prove a candidate-only Auto-Bridge adapter (`--apply` / `--disable`) |
| `quantserve replay --only-diverged` | Re-test only failing prompts using `$0` SQLite cache |
| `quantserve task list --agent` | List tracked multi-turn agent sessions (`quantserve task mark <id> pass\|fail` to grade) |
| `quantserve judge --limit 10` | Opt-in semantic AI Judge for ambiguous plain-text diffs |
| `quantserve mcp` | Run ultra-thin 3-tool stdio MCP server |
| `quantserve skill install` | Install progressive-disclosure `SKILL.md` for OpenCode/Hermes/Claude/Cursor/Gemini/Codex |
| `quantserve hardware` | Probe local GPU via `nvidia-smi`/`rocm-smi`/`sysctl` or inspect the GPU catalog |
| `quantserve plan <hf-model> --gpu l40s` | Analytically size VRAM & export vLLM / SGLang / Docker / K8s configs |
| `quantserve bench <url> --probes all` | Measure live P50/P95/P99 TTFT, TPOT, goodput & tool/JSON/needle probes |
| `quantserve compare base.json cand.json --html out.html` | Generate interactive Pareto HTML & Markdown comparison reports |
| `quantserve gate --baseline ... --candidate ...` | CI/CD pass/fail regression gate |
| `quantserve analyze <trace.jsonl>` | Fingerprint a JSONL workload trace and detect drift |

</details>

---

## Managing Studio captures

Use **Delete Capture** in the Inspector (`DELETE /api/captures/{capture_id}`) to remove a test request and its shadow results. If this proxy is still processing the shadow request, wait for it to finish and retry (HTTP 409). **Export → Clear Captured Traffic** asks for confirmation. By default `POST /api/clear` with `{}` keeps both the response cache and savings ledger. Send `{"clear_cache":true,"clear_savings":true}` to clear both, or set either flag independently. Neither option resets spend. These stores are global, so the flags cannot be enabled with a `session_tag`.

`GET /api/export/jsonl` and `GET /api/export/csv` accept `candidate` (label), `failure_type` (Studio cluster including manual verdicts), and `only_diverged=true`. For example, `/api/export/csv?candidate=Local%20Q4&failure_type=missing_json_key` returns one row per capture where that candidate has that failure. Unfiltered exports include captures without results. The Studio candidate/cluster downloads use those two filters, not search text or status tabs.

Both formats contain the original request and primary answer. JSONL also includes primary metadata and matching candidate results and verdicts. Review before sharing. CSV encodes nested values as JSON and prefixes formula-like text with an apostrophe; use JSONL for exact regression data.

## Security & Privacy by Default

- **Localhost-only by default:** Binds strictly to `127.0.0.1` unless explicitly overridden via `--host`.
- **Zero key persistence:** Never writes API keys or `Authorization` headers to SQLite or `quantserve.yaml`.
- **1-click PII redaction:** Automatically scrubs emails, phone numbers, SSNs, `sk-` API keys, and Bearer tokens before storing captures when enabled.

---

## Frequently Asked Questions

### How do I shadow-test migrating from GPT-4o or Claude Sonnet without adding latency to users?
Run `quantserve` locally and point `OPENAI_BASE_URL=http://127.0.0.1:8080/v1` (or `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`) at the proxy. Primary responses stream straight back to your application immediately while candidate models run asynchronously in the background and save side-by-side diffs to SQLite.

### What is 1-Click Auto-Bridge and how does it fix local or cheaper LLM JSON / tool-call failures?
Auto-Bridge analyzes your captured shadow divergences and automatically generates a candidate-only `BridgeProfile` (stripping unsupported params, increasing `max_tokens` when reasoning models truncate mid-JSON, transpiling leaked `<tool_call>` XML markup into native `tool_calls`, stripping ```` ```json ```` fences, and coercing stringified scalar types). It proves the exact Before → After parity improvement via `$0` Primary replay before you enable it live — without touching your Primary prompt or KV cache.

### Can QuantServe shadow-test Anthropic `/v1/messages` against OpenAI-compatible or local Ollama/vLLM models?
Yes. QuantServe natively proxies Anthropic `/v1/messages` (including SSE streaming and tool calls) and translates `system`, `tool_use`, `tool_result`, and `input_schema` bidirectionally so you can compare Claude directly against DeepSeek, OpenAI, OpenRouter, Ollama, vLLM, or another Claude model.

### How is QuantServe different from LiteLLM Proxy or Promptfoo?
LiteLLM is an API gateway focused on routing across providers (requiring Postgres/Redis for full UI/logging), and Promptfoo focuses on offline YAML test suites. QuantServe requires zero external infrastructure (single Python + SQLite install) and combines live OpenAI + Anthropic shadow mirroring, a 3-pane visual diff & savings UI, `$0` deterministic JSON/tool regression checks, **1-Click Auto-Bridge** self-healing adapters, 5 third-party token & quota savers, gradual `0% → 100%` canary routing, and a thin 3-tool MCP server.

### Does QuantServe require PyTorch, Docker, Postgres, or Redis?
No. Core QuantServe installs in seconds using pure Python (`aiohttp`, `httpx`, `pydantic`, `pyyaml`, `rich`) and stores everything in a single local SQLite file (`.quantserve/captures.db`). An optional `Dockerfile` is included if you prefer running it in a container.

### Does QuantServe burn extra tokens on LLM-as-a-judge or coding agent tool schemas?
No. Structural diffs (JSON validity, missing keys, type mismatches, tool-call names/args, `<tool_call>` leaks, refusals, latency warnings) run locally for `$0`. Semantic grading (`quantserve judge`) is strictly opt-in for ambiguous plain-text diffs, `response_cache` deduplicates candidate calls in SQLite, `max_daily_spend_usd` caps paid shadow spend, and `quantserve mcp` exposes only 3 annotated tools (~1.3K-token schema) returning ~150-token digests.

### How does QuantServe save third-party API tokens and usage limits in OpenCode, Hermes Agent, Cline, or Claude Code?
Point your harness's custom OpenAI or Anthropic base URL at QuantServe (`http://127.0.0.1:8080/v1` or `http://127.0.0.1:8080`). By default, QuantServe injects Anthropic/OpenRouter `cache_control` prompt-cache breakpoints on static system/tool/history blocks, alerts you if a dynamic system prompt busts provider caching, and halts identical runaway retry loops after 3 turns. You can also opt in to Primary retry TTL caching (`primary_cache_ttl_s`), offloading zero-tool title/summary turns to a cheap/local model (`offload_auxiliary`), and automatic failover to a Candidate model on HTTP `429`/`529` rate limits (`quota_fallback_to_candidate`).

---

## Development & Contributing

**Contributions are warmly welcome!** Whether you want to fix a bug, add a new provider preset or Auto-Bridge healer, polish the Web Studio UI, or suggest an improvement — we would really appreciate your help:

- 🌱 **New to the codebase?** Pick up a scoped [**`good first issue`**](https://github.com/adimalkar/quantserve/issues?q=is%3Aopen+is%3Aissue+label%3A%22good+first+issue%22) (no API keys or GPU required to test locally).
- 🛠️ **Want to tackle something deeper?** Browse [**all open issues**](https://github.com/adimalkar/quantserve/issues) and drop a quick comment to claim one.
- 💡 **Have an idea, harness request, or bug report?** [**Open an issue**](https://github.com/adimalkar/quantserve/issues/new/choose) to suggest improvements to the project.

```bash
git clone https://github.com/adimalkar/quantserve.git
cd quantserve
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
make test PYTHON=python
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for PR guidelines.

<div align="center">

---

**If QuantServe helps you cut your LLM bill, protect your agent quota, or auto-heal a cheaper model into passing your JSON/tool-call tests, please consider giving it a ★ Star on GitHub!**

MIT License — see [LICENSE](LICENSE).

</div>
