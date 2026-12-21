# Contributing to QuantServe

QuantServe is an open-source, zero-PyTorch toolkit for moving LLM workloads to cheaper models without breaking them. Since v2 it has two halves:

- **Shadow migration (v2):** a drop-in OpenAI and Anthropic proxy that mirrors traffic to a candidate model in the background, a diff engine, a local 3-pane Web Studio UI, a one-line Python SDK, a thin MCP server and a `SKILL.md` for coding agents, plus the token and quota savers.
- **Sizing, benchmarking and gating (v1):** the `plan`, `bench`, `compare` and `gate` commands and the GitHub Action for OpenAI-compatible inference servers (`vLLM`, `SGLang`, `Ollama`, `llama.cpp`).

## Where Things Live

| Path | What it holds |
| :--- | :--- |
| `quantserve/cli/` | The `quantserve` command: `main.py` builds the parsers, `commands.py` runs them |
| `quantserve/shadow/` | Shadow and canary proxy (`proxy.py`), Anthropic `/v1/messages` support (`anthropic.py`), diff engine, opt-in AI judge, replay, SQLite store, token and quota savers (`token_saver.py`), pricing and settings (`config.py`), Python SDK (`sdk.py`) |
| `quantserve/web/` | Web Studio UI: `index.html`, `app.js`, `styles.css`. Plain files, no build step |
| `quantserve/agent/` | Stdio MCP server (`mcp_server.py`), `SKILL.md` and its installer (`skill.py`) |
| `quantserve/planner/`, `quantserve/hardware/` | Analytical VRAM sizing, config exporters and the GPU catalog |
| `quantserve/bench/`, `quantserve/probes/` | Live benchmarks and the tool-calling, JSON-schema, coding and long-context probes |
| `quantserve/workload/` | Trace parsing, workload fingerprints and drift detection |
| `quantserve/reporting/`, `quantserve/gate/` | HTML and Markdown comparison reports and the CI regression gate |
| `tests/` | Unit tests and live-HTTP integration tests against local stub servers; no API keys or GPUs needed |

The package version lives in `quantserve/__init__.py` (`__version__`) and `pyproject.toml`. Read it from `quantserve.__version__` instead of writing a version string into code or reports.

## Local Setup

Use Python 3.10+ in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
make test PYTHON=python
```

## Checks Before a Pull Request

```bash
make test PYTHON=python                # full unit + live-HTTP integration suite
node --check quantserve/web/app.js     # syntax check after editing the Web Studio UI (needs Node.js)
python -m pip install build && make build PYTHON=python   # sdist and wheel, as the "Build package" job does
```

To run one test file while you work: `PYTHONPATH=. python -m pytest -v tests/test_shadow_core.py`.

If you change a command or flag, update the places that document it: the CLI reference in `README.md` and `quantserve/agent/SKILL.md`, which coding agents follow literally.

## Pull Request & Evidence Standards

- Direct pushes to `main` are blocked by repository rules. Open a pull request from a feature branch.
- **Maximum 3 open PRs per contributor:** External and new contributors may have **at most 3 open pull requests at a time** (enforced automatically by CI). Wait for existing PRs to be reviewed/merged—or close superseded ones—before opening additional PRs.
- All PRs must pass `Tests / Python 3.10`, `Tests / Python 3.12`, and `Build package`.
- Keep core runtime dependencies lightweight (no PyTorch/NumPy/SciPy in base dependencies).
- Clearly distinguish **analytical estimates** (`quantserve plan`) from **live measured runs** (`quantserve bench`). Never submit synthetic or fabricated benchmark numbers as live evidence.
- Never commit model weights, API keys, or private request payloads.
