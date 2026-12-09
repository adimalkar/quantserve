# Contributing to QuantServe

QuantServe is an open-source, zero-PyTorch CLI and GitHub Action for sizing, benchmarking, and gating OpenAI-compatible LLM inference servers (`vLLM`, `SGLang`, `Ollama`, `llama.cpp`).

## Local Setup

Use Python 3.10+ in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
make test PYTHON=python
```

## Pull Request & Evidence Standards

- Direct pushes to `main` are blocked by repository rules. Open a pull request from a feature branch.
- All PRs must pass `Tests / Python 3.10`, `Tests / Python 3.12`, and `Build package`.
- Keep core runtime dependencies lightweight (no PyTorch/NumPy/SciPy in base dependencies).
- Clearly distinguish **analytical estimates** (`quantserve plan`) from **live measured runs** (`quantserve bench`). Never submit synthetic or fabricated benchmark numbers as live evidence.
- Never commit model weights, API keys, or private request payloads.
