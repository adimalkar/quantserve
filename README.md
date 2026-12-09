# QuantServe — Shadow-Test & Migrate to Cheaper / Self-Hosted LLMs Safely

> **Stop guessing whether a cheaper or quantized LLM will break your app.**
> Run one command (`quantserve`), mirror real production traffic with **zero added latency**, inspect side-by-side JSON & tool-call diffs in a local 3-pane Web UI, and see exact projected monthly \$ savings—before you switch.

**Built for all three workflows from one tiny, zero-bloat Python + SQLite core (no Postgres, no Redis, no Docker, no PyTorch):**
- 🌐 **Local Web Studio UI** (point-and-click for founders, PMs, and devs — includes 1-click Demo Mode, Side-by-Side Playground, and Drag-and-Drop JSONL/CSV log upload)
- ⌨️ **1-Word CLI & 1-Line Python SDK** (`quantserve`, `quantserve init`, `quantserve replay`, `quantserve status`, or `client = shadow_client(OpenAI(), ...)`)
- 🤖 **Zero-Waste Coding Agent Integration** (progressive-disclosure `SKILL.md`, ~150-token `--agent` digests, and an ultra-thin 3-tool `quantserve mcp` server — protects *both* your agent context quota and your LLM API bill)

---

## Quickstart (30 Seconds)

```bash
pip install -e .

# Launch Web Studio UI + Drop-In OpenAI Shadow Proxy at http://127.0.0.1:8080
quantserve --demo
```

### Three Ways to Plug In Your Real App

1. **Zero Code Change (OpenAI, Anthropic / Claude Code, Cursor, n8n, Open WebUI, LangChain):**
   ```bash
   # For OpenAI-compatible apps
   OPENAI_BASE_URL=http://127.0.0.1:8080/v1

   # For Anthropic / Claude apps (automatically mirrors to any OpenAI, local vLLM/Ollama, or Claude candidate)
   ANTHROPIC_BASE_URL=http://127.0.0.1:8080
   ```
   Primary responses stream straight back to your users with zero blocking delay; candidate models run asynchronously in the background.

2. **1-Line Python SDK Wrapper (No Separate Proxy Process):**
   ```python
   from openai import OpenAI
   from quantserve import shadow_client

   client = shadow_client(OpenAI(), candidate="http://127.0.0.1:11434/v1", model="qwen2.5:14b")
   ```

3. **No-Code / Non-Developer (Browser Only):**
   Run `quantserve`, click **Configure → Scan Now** (auto-detects local Ollama, vLLM, SGLang, llama.cpp), and use the **Playground** or **Drag & Drop JSONL/CSV Logs** right in your browser.

---

## Designed to Protect Your Token & Dollar Budgets

| Protection | How QuantServe Saves Your Usage |
| :--- | :--- |
| **\$0 Primary Re-billing** | Primary production responses are captured once in SQLite; `quantserve replay` tests 5 candidates without ever calling the expensive primary again. |
| **SQLite Response Cache** | Content-addressed SHA256 cache (`response_cache`) returns repeated candidate prompts instantly at **\$0 / 0 tokens**. |
| **\$0 Deterministic Diffs** | Catches broken JSON, dropped JSON keys, type mismatches, raw `<tool_call>` markup leaks, wrong tool names/args, refusal mismatches, and 2× latency spikes locally—zero LLM-as-a-judge fees. |
| **Daily Spend Circuit-Breaker** | Configurable `max_daily_spend_usd` auto-pauses paid cloud shadow calls while keeping local `$0` Ollama/vLLM mirroring unlimited. |
| **~150-Token Agent Digests** | `quantserve status --agent` returns grouped failure clusters + sample IDs instead of dumping raw logs; `quantserve mcp` exposes only **3 tiny tools** (<350-token schema). |

---

## CLI & Agent Reference

```bash
quantserve                          # Launch 3-pane Web Studio UI + Shadow Proxy (:8080)
quantserve --demo                   # Launch preloaded with GPT-4o vs Qwen2.5-32B FP8/AWQ demo
quantserve init                     # Auto-detect local servers & write quantserve.yaml
quantserve status --agent           # ~150-token digest (verdict, $ savings, failure clusters)
quantserve inspect demo_001 --agent # ~200-token single-request Primary vs Candidate diff
quantserve replay --only-diverged   # Re-test only failing prompts using SQLite cache
quantserve skill install            # Install progressive-disclosure SKILL.md for Claude/Cursor/Gemini
quantserve mcp                      # Run ultra-thin 3-tool stdio MCP server
```

### Also Included: Sizing, Live Benchmarking & CI Gating
```bash
quantserve plan Qwen/Qwen2.5-32B-Instruct --gpu l40s --context 8192 --concurrency 16
quantserve bench http://localhost:8000 --profile agentic --probes all -o baseline.json
quantserve compare baseline.json candidate.json --html pareto.html
quantserve gate --baseline baseline.json --candidate candidate.json --policy examples/policy.yaml
```

---

## Security by Default
- Binds strictly to `127.0.0.1` unless explicitly overridden with `--host`.
- Never writes API keys or `Authorization` headers to SQLite or `quantserve.yaml`.
- Optional 1-click PII redaction (emails, phones, SSNs, `sk-` keys, Bearer tokens) before saving captures.

## Development & Testing

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
make test PYTHON=python
```

MIT License ([LICENSE](LICENSE)). See [CONTRIBUTING.md](CONTRIBUTING.md).
