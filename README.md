<!-- mcp-name: io.github.adimalkar/quantserve -->
<div align="center">

# QuantServe

### Cut your LLM bill by 60–90% without silently breaking JSON schemas or tool calls.

**Drop-in Shadow Proxy, Token & Quota Saver for Coding Harnesses, Gradual Canary Router, Visual Diff Studio & Zero-Waste Agent Tool**
for migrating and stretching quotas across **multi-model harnesses** (OpenCode, Hermes Agent, Cline, Roo Code, Claude Code, Cursor), **cheaper cloud APIs** (OpenAI, Anthropic, DeepSeek, Groq, OpenRouter, Together, Fireworks), **and self-hosted models** (Ollama, vLLM, SGLang, llama.cpp).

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

[30s Quickstart](#quickstart-30-seconds) •
[How It Works](#how-it-works) •
[Multi-Model Harnesses](#plug-into-multi-model-harnesses-opencode-hermes-agent-cline--openrouter) •
[Token & Quota Savers](#built-to-protect-your-api--token-budgets) •
[Why QuantServe](#why-quantserve) •
[FAQ](#frequently-asked-questions) •
[Contribute](#development--contributing) •
[llms.txt](llms.txt)

<br />

<img src="docs/assets/studio-ui.png" alt="QuantServe Local 3-Pane Web Studio UI catching a JSON type mismatch between GPT-4o and Qwen2.5-32B AWQ while showing projected monthly savings and P95 latency delta" width="100%" />

</div>

---

## What Is QuantServe?

**QuantServe** is an open-source, zero-PyTorch Python + SQLite **LLM shadow proxy, third-party token & quota saver, gradual canary router, visual diff studio, and 3-tool MCP server**. It sits cleanly in front of **multi-model coding harnesses** (**OpenCode, Hermes Agent, Cline, Roo Code, Claude Code, Cursor**) and production apps—protecting third-party token limits (auto prompt-cache breakpoints, runaway loop guard, retry caching, auxiliary task offload, and `429`/`529` quota failover) while mirroring real traffic at zero added latency to safely test migrations from **GPT-4o / Claude Sonnet** to cheaper cloud APIs (**GPT-4o-mini, Claude Haiku, DeepSeek-V3, Gemini Flash, Groq, OpenRouter, Together, Fireworks**) or self-hosted servers (**Ollama, vLLM, SGLang, llama.cpp**).

## The Problem Every LLM App Hits

You are paying for **GPT-4o** or **Claude Sonnet** in production. Cheaper models—**GPT-4o-mini, Claude Haiku, DeepSeek-V3, Gemini Flash, Llama 3.3 on Groq, or local Qwen/Ollama/vLLM**—cost **5× to 25× less**.

So why haven't you switched?
- Synthetic benchmarks don't tell you if a cheaper model will **drop a nested JSON key**, **mangle a tool-call argument type**, **leak raw `<tool_call>` markup**, or **spike P95 latency** on *your* real prompts.
- Writing custom eval harnesses takes days, and LLM-as-a-judge scripts burn extra API credits on every run.

**QuantServe solves this in 30 seconds.** Run one local command, point `OPENAI_BASE_URL` or `ANTHROPIC_BASE_URL` at `localhost:8080`, and watch real production traffic mirror asynchronously to candidate models with **zero added latency**—surfacing exact structural diffs, pass/fail parity, and projected monthly savings before you flip a single user over.

---

## How It Works

```mermaid
flowchart LR
    App["Your App / Agent<br/>(OpenAI SDK, Anthropic SDK,<br/>Claude Code, Cursor, LangChain)"] --> Proxy["QuantServe Local Proxy (:8080)<br/>/v1/chat/completions & /v1/messages"]

    Proxy -->|"0ms added wait (or 0-100% Canary<br/>with auto-fallback)"| Primary["Primary Model<br/>(GPT-4o / Claude Sonnet)"]
    Proxy -.->|"Async shadow mirror"| Cand["Candidate Model(s)<br/>(DeepSeek, Groq, GPT-4o-mini,<br/>OpenRouter, Ollama, vLLM)"]

    Proxy --> Store[("Local SQLite<br/>captures.db + SHA256 Cache<br/>+ Daily Spend Guard")]
    Store --> Diff["$0 Deterministic Diff Engine<br/>(JSON schema, tool calls,<br/>refusals, latency)"]
    Diff -.->|"Optional on ambiguous text"| Judge["Opt-In AI Judge<br/>(quantserve judge)"]

    Diff --> UI["Web Studio UI (:8080)"]
    Diff --> CLI["1-Word CLI & Python SDK"]
    Diff --> Agent["Coding Agents<br/>(SKILL.md + 3-tool MCP)"]
```

---

## Quickstart (30 Seconds — No API Keys Needed)

Try the full 3-pane Web Studio UI immediately with preloaded real-world GPT-4o vs. Qwen2.5-32B captures:

```bash
# Zero-install 1-command try (with uv):
uvx quantserve --demo

# Or install via pip:
pip install quantserve
quantserve --demo
```

Or run with **Docker**:

```bash
docker build -t quantserve .
docker run -p 8080:8080 quantserve --demo
```

**What you immediately see in the browser:**
- **Safe-to-Switch Verdict** (`SAFE TO SWITCH`, `REVIEW NEEDED`, or `DO NOT SWITCH`) with exact parity %
- **Projected Monthly Savings** slider (`1k → 10M req/mo`) & **P95 Latency Delta**
- **Grouped Failure Filters** (`broken_json`, `missing_json_key`, `json_type_mismatch`, `tool_arg_mismatch`, `tool_markup_leak`, `refusal_mismatch`, `latency_spike`)
- **Side-by-Side Diff & Playground** to edit prompts, replay only diverged cases, or drag-and-drop JSONL/CSV logs

---

## Plug Into Any Stack

QuantServe ships all three interfaces from **one lightweight Python + SQLite package** (no Postgres, no Redis, no Node build step, no PyTorch):

### 1. Zero Code Change — Drop-In OpenAI & Anthropic Proxy

Keep your existing code, SDKs, or no-code tools untouched. Just swap the base URL:

```bash
# OpenAI-compatible apps (OpenAI SDK, LangChain, Vercel AI SDK, Open WebUI, Cursor, n8n)
OPENAI_BASE_URL=http://127.0.0.1:8080/v1

# Anthropic / Claude apps (Anthropic SDK, Claude Code)
# Mirrors natively to any OpenAI-compatible, local Ollama/vLLM, OR Claude candidate!
ANTHROPIC_BASE_URL=http://127.0.0.1:8080
```

- Streaming (`SSE`) and non-streaming responses return straight from Primary with zero blocking wait.
- Bidirectional Anthropic ↔ OpenAI translation automatically preserves `system` prompts, `tool_use` / `tool_result` blocks, and `input_schema`.

### 2. One-Line Python SDK (No Proxy Process Required)

Shadow-test directly inside your Python service—against a cheaper cloud API *or* a local server:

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

### 3. No-Code Local Web Studio UI

Run `quantserve` and open `http://127.0.0.1:8080`:
- Click **Configure** → pick any 1-click preset (**OpenAI, Anthropic, DeepSeek, Groq, OpenRouter, Together, Fireworks**) or click **Scan Now** to auto-detect local **Ollama, vLLM, SGLang, or llama.cpp** servers.
- Click **Playground** to test prompts side-by-side, or **Upload Logs** to drop existing JSONL/CSV production logs without wiring a proxy.

### 4. Zero-Waste Coding Agent Integration (OpenCode, Hermes Agent, Claude Code, Cursor, Gemini CLI, Codex)

Designed so AI coding agents can debug and iterate on model migrations **without burning your context window or API budget**:

```bash
# Install progressive-disclosure SKILL.md (loads ~40 tokens until invoked)
quantserve skill install --target opencode   # or: global-opencode | hermes | claude | cursor | gemini | codex | global-claude | global-gemini

# Or run the compact 3-tool stdio MCP server (~1.3K-token annotated schema, ~150-token digests)
uvx quantserve mcp   # or: quantserve mcp
```

#### Plug Into Multi-Model Harnesses (OpenCode, Hermes Agent, Cline & OpenRouter)

Point any multi-model coding harness at QuantServe once to get **live shadow diffs + automatic prompt caching + runaway loop protection + optional `429` failover**:

- **OpenCode (`opencode.json`):**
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
- **Hermes Agent (`~/.hermes/config.yaml`):**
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
- **Cline / Roo Code:** Select **OpenAI Compatible** → Base URL `http://127.0.0.1:8080/v1`, Model ID `quantserve` (or Anthropic Base URL `http://127.0.0.1:8080`).
- **OpenRouter (1-Key Multi-Model):** Set Primary or Candidate Base URL to `https://openrouter.ai/api/v1` (`OPENROUTER_API_KEY`)—QuantServe automatically sends attribution headers (`HTTP-Referer`, `X-Title: QuantServe`) and injects prompt-cache breakpoints on Claude/Gemini routes.

Drop into Claude Desktop, Claude Code, or Cursor MCP config:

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

#### Try QuantServe MCP on Glama
Browse QuantServe's discovered tools, inspect its quality and maintenance score, or test the server online with [MCP Inspector](https://glama.ai/mcp/inspector) on the [QuantServe Glama MCP server listing](https://glama.ai/mcp/servers/adimalkar/quantserve):

[![quantserve MCP server – quality and maintenance score on Glama](https://glama.ai/mcp/servers/adimalkar/quantserve/badges/card.svg)](https://glama.ai/mcp/servers/adimalkar/quantserve)

Agents call `quantserve status --agent` (or MCP tool `quantserve_summary`) and get a **~150-token JSON digest** instead of megabytes of raw logs:

```json
{
  "candidate": "Qwen2.5-32B AWQ (4-bit)",
  "verdict": "DO_NOT_SWITCH",
  "compared": 16,
  "parity_pct": 68.8,
  "est_monthly_savings_usd": 117.19,
  "savings_pct": 95.6,
  "speedup_x": 2.74,
  "today_spend_usd": 0.0,
  "quota_saved": {"tokens": 11600, "cost_usd": 0.0348, "loops": 1, "cache_hits": 2, "prefix_bust": false},
  "failure_clusters": [
    {"type": "json_type_mismatch", "count": 1, "sample_ids": ["demo_009"]},
    {"type": "broken_json", "count": 1, "sample_ids": ["demo_004"]},
    {"type": "tool_arg_mismatch", "count": 1, "sample_ids": ["demo_003"]},
    {"type": "tool_markup_leak", "count": 1, "sample_ids": ["demo_002"]},
    {"type": "missing_json_key", "count": 1, "sample_ids": ["demo_001"]}
  ]
}
```

Then the agent inspects only the failing IDs (`quantserve inspect demo_001 --agent`, ~200 tokens), fixes the prompt/schema, and re-runs only the broken cases (`quantserve replay --only-diverged`).

---

## Common LLM Migration Workflows

- **Cut OpenAI bills (GPT-4o → GPT-4o-mini, DeepSeek-V3, or Groq Llama 3.3):** Set `OPENAI_BASE_URL=http://127.0.0.1:8080/v1`, select a 1-click preset in **Configure**, and see exact JSON schema parity and projected monthly savings before switching.
- **Migrate Anthropic Claude apps (Claude Sonnet → Claude Haiku, DeepSeek, or local Qwen/Ollama):** Set `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`. QuantServe speaks native `/v1/messages` to your app while translating `system`, `tool_use`, `tool_result`, and `input_schema` to any OpenAI-compatible, local, or Claude candidate.
- **Verify quantized self-hosted models (FP16 → FP8, AWQ 4-bit, or GGUF Q4_K_M on vLLM / SGLang / Ollama):** Catch silent tool-calling collapse (`<tool_call>` tag leaks, dropped JSON fields, wrong arg types) on your exact production prompts—then run `quantserve plan` and `quantserve bench` for VRAM sizing and P95 TTFT/TPOT SLO verification.

---

## Gradual Canary Rollout & Opt-In AI Judge

### Safe Cutover: `0%` Shadow → `10%` Canary → `100%` Migration
Once parity hits your target, move the **Canary Traffic** slider in **Configure** (or set `canary_weight: 0.1` in `quantserve.yaml`):
- **Deterministic Routing:** Serves the chosen % of live traffic directly from your candidate model while asynchronously capturing Primary comparisons.
- **Automatic Zero-Downtime Fallback:** If the candidate returns HTTP `5xx`, times out, or disconnects, QuantServe transparently falls back to Primary so end users never see an error (`X-QuantServe-Route: canary | primary | canary-fallback`).

### Strictly Opt-In AI Judge (Never Runs by Default)
Deterministic JSON, tool-call, refusal, and latency checks run locally for **`$0`**. When you want semantic grading on ambiguous plain-text replies, trigger the judge explicitly:

```bash
quantserve judge --limit 10 --agent
```

Or click **AI Judge (Text Diffs)** in the Web UI. It only grades unreviewed plain-text pairs below your similarity threshold, never wastes tokens on deterministic structural checks, and respects `max_daily_spend_usd`.

---

## Built to Protect Your API & Token Budgets

### 5 Third-Party Token & Quota Savers (for OpenCode, Hermes, Cline & Cloud Apps)

Configure all 5 directly in the Web UI (**Configure → Token & Quota Savers**) or `quantserve.yaml`—with live saved tokens, blocked loops, and cache-bust warnings surfaced in the Web UI, `quantserve status`, and `quantserve_summary` MCP tool:

| Token / Quota Saver | Default | How It Protects Third-Party Usage Limits |
| :--- | :---: | :--- |
| **Auto Prompt-Cache Breakpoints** (`auto_prompt_cache`) | **ON** | Automatically injects Anthropic/OpenRouter `cache_control: {"type": "ephemeral"}` on static system, tool, and multi-turn history blocks (up to **90% off cached input tokens**), plus a **Prefix Cache-Bust Detector** warning when dynamic system prompts break caching. |
| **Runaway Agent Loop Guard** (`loop_guard_max_identical: 3`) | **ON** | Halts identical consecutive multi-turn/tool retry loops inside a 120s window before a stuck agent drains your 5-hour or daily third-party quota. |
| **Primary Exact-Match Retry Cache** (`primary_cache_ttl_s`) | Opt-in (`0`s) | Serves identical low-temperature (`<= 0.2`) primary retries directly from local SQLite for **`$0` / 0 upstream tokens** (both JSON and SSE streaming). |
| **Auxiliary Utility Offload** (`offload_auxiliary`) | Opt-in (`false`) | Routes conservative zero-tool housekeeping turns (chat titles, commit messages, tiny summaries) straight to your cheap/local Candidate so frontier quota stays reserved for real coding. |
| **Primary `429`/`529` Quota Failover** (`quota_fallback_to_candidate`) | Opt-in (`false`) | Automatically fails over mid-session to your Candidate when Primary hits rate limits (`429`) or provider overload (`529`)—never dropping an active agent turn (`X-QuantServe-Route: quota-fallback`). |

### Core Shadow-Testing Guardrails

| Guardrail | How QuantServe Saves Money & Context |
| :--- | :--- |
| **`$0` Primary Re-billing** | Primary responses are captured once in SQLite; `quantserve replay` tests 5 candidate models without ever calling GPT-4o / Claude again. |
| **SHA256 SQLite Cache** | Content-addressed `response_cache` serves repeated candidate prompts instantly at **`$0` / 0 tokens**. |
| **`$0` Deterministic Diffs** | Catches broken JSON, missing keys, type mismatches, raw `<tool_call>` leaks, wrong tool names/args, refusal mismatches, and 2× latency spikes locally. |
| **Daily Spend Circuit-Breaker** | `max_daily_spend_usd` auto-pauses paid cloud shadow/judge calls when hit, while keeping `$0` local Ollama/vLLM mirroring unlimited. |
| **3-Tool Thin MCP (~1.3K tok)** | Exposes only `quantserve_summary`, `quantserve_inspect`, and `quantserve_replay` with full annotations & `outputSchema`—10x–30x smaller than typical 30–50 tool MCP servers. |

---

## Why QuantServe?

| Capability | QuantServe | LiteLLM Proxy | Promptfoo | DIY Scripts |
| :--- | :---: | :---: | :---: | :---: |
| Single `pip install`, SQLite-only (0 Postgres/Redis) | ✅ | ❌ | ✅ | ✅ |
| Drop-in OpenAI **+** Anthropic live shadow proxy | ✅ | ⚠️ Routing | ❌ Offline eval | DIY |
| Built-in 3-pane local Diff Studio & Monthly `$` Calculator | ✅ | ❌ | ⚠️ Table UI | ❌ |
| `$0` deterministic JSON / tool-call / `<tool_call>` diff | ✅ | ❌ | ⚠️ Config YAML | DIY |
| Gradual `0% → 100%` Canary split with auto-fallback | ✅ | ✅ | ❌ | ❌ |
| Opt-in AI Judge + Daily Spend Circuit-Breaker | ✅ | ⚠️ Budget only | ✅ | DIY |
| Token-budgeted `--agent` CLI, `SKILL.md` & 3-tool MCP | ✅ | ❌ | ❌ | ❌ |
| GPU VRAM Sizing (`plan`) + Live SLO Benchmark (`bench`) | ✅ | ❌ | ❌ | ❌ |

---

## Docker & GitHub Actions Gate

### Run QuantServe as a Regression Gate in CI

Prevent model upgrades, quantization changes, or serving-flag tweaks from silently degrading latency or tool-calling quality in pull requests:

```yaml
- name: QuantServe Regression Gate
  uses: adimalkar/quantserve@v2.2.1
  with:
    baseline: benchmarks/baseline.json
    candidate: benchmarks/candidate.json
    policy: examples/policy.yaml
    comment-pr: 'true'
```

Or gate directly on your SQLite shadow capture parity in 1 line:

```bash
quantserve status --min-parity 95.0
```

---

## Full CLI Reference

| Command | What It Does |
| :--- | :--- |
| `quantserve` | Launch Local Web Studio UI + Shadow/Canary Proxy (`:8080`) |
| `quantserve --demo` | Launch preloaded with interactive GPT-4o vs. Qwen2.5-32B captures |
| `quantserve init` | Auto-discover local LLM servers & write `quantserve.yaml` |
| `quantserve status --agent` | ~150-token verdict, savings, and failure clusters (`--min-parity` for CI) |
| `quantserve inspect <id> --agent` | ~200-token single-request Primary vs. Candidate diff |
| `quantserve replay --only-diverged` | Re-test only failing prompts using `$0` SQLite cache |
| `quantserve judge --limit 10` | Opt-in semantic AI Judge for ambiguous plain-text diffs |
| `quantserve mcp` | Run ultra-thin 3-tool stdio MCP server |
| `quantserve skill install` | Install progressive-disclosure `SKILL.md` for OpenCode/Hermes/Claude/Cursor/Gemini/Codex |
| `quantserve plan <hf-model> --gpu l40s` | Analytically size VRAM & export vLLM / SGLang / Docker / K8s configs |
| `quantserve bench <url> --probes all` | Measure live P50/P95/P99 TTFT, TPOT, goodput & tool/JSON/needle probes |
| `quantserve compare base.json cand.json --html out.html` | Generate interactive Pareto HTML & Markdown comparison reports |
| `quantserve gate --baseline ... --candidate ...` | CI/CD pass/fail regression gate |

---

## Security & Privacy by Default

- **Localhost-only by default:** Binds strictly to `127.0.0.1` unless explicitly overridden via `--host`.
- **Zero key persistence:** Never writes API keys or `Authorization` headers to SQLite or `quantserve.yaml`.
- **1-click PII redaction:** Automatically scrubs emails, phone numbers, SSNs, `sk-` API keys, and Bearer tokens before storing captures when enabled.

---

## Frequently Asked Questions

### How do I shadow-test migrating from GPT-4o or Claude Sonnet without adding latency to users?
Run `quantserve` locally and point `OPENAI_BASE_URL=http://127.0.0.1:8080/v1` (or `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`) at the proxy. Primary responses stream straight back to your application immediately while candidate models run asynchronously in the background and save side-by-side diffs to SQLite.

### Can QuantServe shadow-test Anthropic `/v1/messages` against OpenAI-compatible or local Ollama/vLLM models?
Yes. QuantServe natively proxies Anthropic `/v1/messages` (including SSE streaming and tool calls) and translates `system`, `tool_use`, `tool_result`, and `input_schema` bidirectionally so you can compare Claude directly against DeepSeek, OpenAI, OpenRouter, Ollama, vLLM, or another Claude model.

### How is QuantServe different from LiteLLM Proxy or Promptfoo?
LiteLLM is an API gateway focused on routing across providers (requiring Postgres/Redis for full UI/logging), and Promptfoo focuses on offline YAML test suites. QuantServe requires zero external infrastructure (single Python + SQLite install) and combines live OpenAI + Anthropic shadow mirroring, a 3-pane visual diff & savings UI, `$0` deterministic JSON/tool regression checks, gradual `0% → 100%` canary routing with automatic fallback, and a thin 3-tool MCP server for coding agents.

### Does QuantServe require PyTorch, Docker, Postgres, or Redis?
No. Core QuantServe installs in seconds using pure Python (`aiohttp`, `httpx`, `pydantic`, `pyyaml`, `rich`) and stores everything in a single local SQLite file (`.quantserve/captures.db`). An optional `Dockerfile` is included if you prefer running it in a container.

### Does QuantServe burn extra tokens on LLM-as-a-judge or coding agent tool schemas?
No. Structural diffs (JSON validity, missing keys, type mismatches, tool-call names/args, `<tool_call>` leaks, refusals, latency warnings) run locally for `$0`. Semantic grading (`quantserve judge`) is strictly opt-in for ambiguous plain-text diffs, `response_cache` deduplicates candidate calls in SQLite, `max_daily_spend_usd` caps paid shadow spend, and `quantserve mcp` exposes only 3 annotated tools (~1.3K-token schema) returning ~150-token digests.

### How does QuantServe save third-party API tokens and usage limits in OpenCode, Hermes Agent, Cline, or Claude Code?
Point your harness's custom OpenAI or Anthropic base URL at QuantServe (`http://127.0.0.1:8080/v1` or `http://127.0.0.1:8080`). By default, QuantServe injects Anthropic/OpenRouter `cache_control` prompt-cache breakpoints on static system/tool/history blocks, alerts you if a dynamic system prompt busts provider caching, and halts identical runaway retry loops after 3 turns. You can also opt in to Primary retry TTL caching (`primary_cache_ttl_s`), offloading zero-tool title/summary turns to a cheap/local model (`offload_auxiliary`), and automatic failover to a Candidate model on HTTP `429`/`529` rate limits (`quota_fallback_to_candidate`).

---

## Development & Contributing

**Contributions are warmly welcome!** Whether you want to fix a bug, add a new provider preset or harness integration, polish the Web Studio UI, or suggest an improvement—we would really appreciate your help:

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

See [CONTRIBUTING.md](CONTRIBUTING.md) for PR guidelines. If QuantServe saves you time, cuts your LLM bill, or protects your agent quota, consider giving it a **★ Star** on GitHub!

MIT License — see [LICENSE](LICENSE).
