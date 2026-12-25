---
name: quantserve
description: Shadow-test, diff, and migrate LLM traffic to cheaper or quantized models (vLLM, Ollama, OpenRouter, OpenAI) with zero wasted tokens using summary-first CLI commands.
---

# QuantServe Agent Skill (Token-Efficient Workflow)

Use QuantServe's `--agent` mode for progressive disclosure so you never dump raw logs into context or waste upstream API credits.

## Golden Rule (Keep Context < 400 Tokens)
1. **Always start with the compact digest (~150 tokens):**
   ```bash
   quantserve status --agent
   ```
   This returns `verdict`, `parity_pct`, `est_monthly_savings_usd`, `quota_saved` (`tokens`, `loops`, `cache_hits`, `prefix_bust` cache-invalidation flag), and grouped `failure_clusters` with up to 3 `sample_ids` per cluster.

2. **Drill down into ONE failing request at a time (~200 tokens):**
   ```bash
   quantserve inspect <sample_id> --agent
   ```
   Never dump full SQLite tables. Inspect 1–2 representative IDs from the top failure cluster to diagnose the root cause (e.g., dropped JSON key, wrong tool argument type, raw `<tool_call>` markup leak).

3. **Re-test ONLY diverged cases after fixing prompts/schemas (uses $0 SQLite cache):**
   ```bash
   quantserve replay --only-diverged --limit 20 --agent
   ```
   Primary responses are already captured in SQLite and are NEVER re-billed. With `replay --file logs.jsonl --agent`, inspect `imported`, `skipped` (parser-reported rejected records/groups, not raw line count), and up to three `warnings`. If no usable baseline is imported, replay exits 1, including when the DB already contains captures.

4. **Check CI regression gate before recommending a switch:**
   ```bash
   quantserve status --agent --min-parity 95
   ```
   Exits `0` if parity >= threshold and zero candidate errors, else exits `1`.

## Useful Setup Commands
- `quantserve` — Start the local 3-pane Web UI + OpenAI/Anthropic Shadow & Quota-Saver Proxy (`http://127.0.0.1:8080/v1`).
- `quantserve init` — Auto-discover local Ollama/vLLM/SGLang/llama.cpp servers and write `quantserve.yaml`.
- `quantserve plan <hf-model> --gpu <preset> --json` — Analytical VRAM/KV sizing before deploying.
