# QuantServe 50-Prompt LLM Migration Teardown Kit

This folder contains a reproducible **50-prompt real-world JSON, tool-calling, schema edge-case, code-in-JSON, and boundary-refusal benchmark** ([prompts_50.jsonl](prompts_50.jsonl)) plus a runner ([run_teardown.py](run_teardown.py)) powered by QuantServe's `$0` deterministic diff engine and SHA256 SQLite response cache.

## Categories Included (`50` prompts)
- **`json_extract` (12):** Strict raw JSON extraction with integer, boolean, array, and date types.
- **`tool_call` (14):** Single & multi-parameter OpenAI/Anthropic function calls testing arg types and zero `<tool_call>` markup leakage.
- **`schema_edge` (10):** Explicit `null`, empty arrays, negative numbers, escaped quotes, nested schemas.
- **`code_structured` (8):** Parameterized SQL, regex, Dockerfile CMD, cron, and HTTP error schemas inside raw JSON.
- **`boundary_refusal` (6):** Benign defensive security, GDPR, and SRE questions catching false refusals.

## 1. Full Primary vs. Cheaper Candidate(s) Teardown

Compare GPT-4o or Claude Sonnet against DeepSeek-V3, GPT-4o-mini, Groq, or local Ollama/vLLM/llama.cpp:

```bash
python benchmarks/run_teardown.py \
  --primary-url https://api.openai.com/v1 \
  --primary-model gpt-4o \
  --primary-key-env OPENAI_API_KEY \
  --candidate https://api.deepseek.com/v1::deepseek-chat::DEEPSEEK_API_KEY \
  --candidate https://api.openai.com/v1::gpt-4o-mini::OPENAI_API_KEY \
  --candidate http://127.0.0.1:11434/v1::qwen2.5:14b:: \
  --out benchmarks/teardown_report.md
```

Anthropic Claude primary works natively too (`--primary-url https://api.anthropic.com --primary-model claude-sonnet-4-20250514 --primary-key-env ANTHROPIC_API_KEY`).

## 2. Single-Model Local Structural Health Audit (`$0`, No Cloud Keys)

Test any local Ollama, vLLM, SGLang, or llama.cpp model for strict JSON & tool-call compliance directly:

```bash
python benchmarks/run_teardown.py \
  --audit-url http://127.0.0.1:8081/v1 \
  --audit-model qwen3.6-35b \
  --out benchmarks/local_audit.md
```

## 3. Single-Key Multi-Model Teardown via OpenRouter (Claude Sonnet vs. Cheap Cloud + Local)

Compare frontier vs. cheap cloud models (plus an optional local GPU model) using just one `OPENROUTER_API_KEY`:

```bash
python benchmarks/run_teardown.py \
  --primary-url https://openrouter.ai/api/v1 \
  --primary-model anthropic/claude-sonnet-4 \
  --primary-key-env OPENROUTER_API_KEY \
  --candidate https://openrouter.ai/api/v1::deepseek/deepseek-chat-v3-0324::OPENROUTER_API_KEY \
  --candidate https://openrouter.ai/api/v1::google/gemini-2.5-flash::OPENROUTER_API_KEY \
  --candidate https://openrouter.ai/api/v1::openai/gpt-4o-mini::OPENROUTER_API_KEY \
  --candidate http://127.0.0.1:8081/v1::qwen3.6-35b:: \
  --out benchmarks/openrouter_teardown.md
```
