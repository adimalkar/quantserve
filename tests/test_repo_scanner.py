"""Unit tests for Codebase Auto-Scan & Full-Scale Benchmark Synthesizer."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import pytest

from quantserve.shadow.config import EndpointTarget
from quantserve.shadow.repo_scanner import (
    _encode_claude_project_slug,
    build_benchmark_tasks_from_artifacts,
    collect_repo_files,
    discover_repo_artifacts,
    discover_repo_traces,
    estimate_scan_costs,
    is_sensitive_or_excluded_file,
    scan_codebase,
    validate_repo_root,
)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def _init_sample_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev Tester")

    # .gitignore + ignored file + secrets + lockfiles + node_modules
    (repo / ".gitignore").write_text("ignored_dir/\n*.log\n", encoding="utf-8")
    (repo / "ignored_dir").mkdir()
    (repo / "ignored_dir" / "secret_dump.jsonl").write_text('{"prompt":"hi","response":"yo"}\n', encoding="utf-8")
    (repo / ".env").write_text("OPENAI_API_KEY=sk-secret-value-1234567890\n", encoding="utf-8")
    (repo / ".env.local").write_text("SECRET_TOKEN=abc\n", encoding="utf-8")
    (repo / "credentials.json").write_text('{"private_key": "fake"}\n', encoding="utf-8")
    (repo / "server.pem").write_text("-----BEGIN PRIVATE KEY-----\n", encoding="utf-8")
    (repo / "package-lock.json").write_text('{"name":"demo","lockfileVersion":3}\n', encoding="utf-8")
    (repo / "node_modules" / "pkg").mkdir(parents=True)
    (repo / "node_modules" / "pkg" / "index.js").write_text("console.log('dep');\n" * 60, encoding="utf-8")

    # Manifests & CI workflow
    (repo / "pyproject.toml").write_text(
        """[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "acme-gateway"
version = "1.4.2"
requires-python = ">=3.10"
dependencies = [
    "fastapi>=0.115.0",
    "httpx>=0.27.0",
    "pydantic>=2.8.0",
    "uvicorn>=0.30.0",
]

[project.scripts]
acme-gateway = "acme.server:main"
""",
        encoding="utf-8",
    )
    (repo / ".github" / "workflows").mkdir(parents=True)
    (repo / ".github" / "workflows" / "ci.yml").write_text(
        """name: CI
on:
  push:
    branches: [main]
  pull_request:
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -e ".[dev]"
      - run: pytest -q
""",
        encoding="utf-8",
    )

    # Substantial OpenAPI schema
    openapi = {
        "openapi": "3.1.0",
        "info": {"title": "Acme Payments API", "version": "2.0.0"},
        "paths": {
            "/v1/orders": {
                "post": {
                    "summary": "Create payment order",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["order_id", "amount_cents", "currency", "customer_id"],
                                    "properties": {
                                        "order_id": {"type": "string"},
                                        "amount_cents": {"type": "integer", "minimum": 1},
                                        "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
                                        "customer_id": {"type": "string"},
                                        "metadata": {"type": "object"},
                                    },
                                }
                            }
                        },
                    },
                }
            }
        },
    }
    (repo / "openapi.json").write_text(json.dumps(openapi, indent=2), encoding="utf-8")

    # Non-trace config JSON (should NOT be treated as an LLM trace, should be data_json/config)
    (repo / "tsconfig.json").write_text(
        json.dumps(
            {
                "compilerOptions": {
                    "target": "ES2022",
                    "module": "ESNext",
                    "strict": True,
                    "moduleResolution": "bundler",
                    "noUncheckedIndexedAccess": True,
                    "outDir": "./dist",
                    "rootDir": "./src",
                },
                "include": ["src/**/*"],
                "exclude": ["node_modules", "dist"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Tiny 3-line stub (should be skipped for Mode 2 source code)
    (repo / "acme").mkdir()
    (repo / "acme" / "__init__.py").write_text('"""Acme pkg."""\n__version__ = "1.4.2"\n', encoding="utf-8")

    # Substantial core source module (>= 40 lines, >= 1.2 KB)
    server_py = '''"""Acme payment routing engine and retry state machine."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
from typing import Any, Dict, List, Optional


@dataclass
class PaymentOrder:
    order_id: str
    amount_cents: int
    currency: str
    customer_id: str
    idempotency_key: str


class PaymentRouter:
    """Routes payment captures across regional gateways with deterministic idempotency."""

    SUPPORTED_CURRENCIES = frozenset({"USD", "EUR", "GBP"})

    def __init__(self, primary_region: str = "us-east", max_retries: int = 3) -> None:
        self.primary_region = primary_region
        self.max_retries = max(1, int(max_retries))
        self._processed: Dict[str, Dict[str, Any]] = {}
        self._failure_counts: Dict[str, int] = {}

    def validate_order(self, order: PaymentOrder) -> List[str]:
        errors: List[str] = []
        if not order.order_id.strip():
            errors.append("order_id must be non-empty")
        if order.amount_cents <= 0:
            errors.append("amount_cents must be strictly positive")
        if order.currency.upper() not in self.SUPPORTED_CURRENCIES:
            errors.append(f"unsupported currency: {order.currency}")
        if not order.idempotency_key.strip():
            errors.append("idempotency_key is required for safe retries")
        return errors

    def compute_routing_key(self, order: PaymentOrder) -> str:
        raw = f"{order.customer_id}:{order.currency}:{order.idempotency_key}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def process_order(self, order: PaymentOrder) -> Dict[str, Any]:
        errors = self.validate_order(order)
        if errors:
            raise ValueError("; ".join(errors))
        if order.idempotency_key in self._processed:
            return {**self._processed[order.idempotency_key], "replayed": True}
        route_key = self.compute_routing_key(order)
        receipt = {
            "order_id": order.order_id,
            "status": "authorized",
            "region": self.primary_region,
            "route_key": route_key,
            "authorized_at": round(time.time(), 3),
            "replayed": False,
        }
        self._processed[order.idempotency_key] = receipt
        return receipt
'''
    (repo / "acme" / "server.py").write_text(server_py, encoding="utf-8")

    # Mode 1 in-repo LLM traces (.jsonl + QuantServe captures .json + .csv)
    (repo / "evals").mkdir()
    (repo / "evals" / "prod_traces.jsonl").write_text(
        json.dumps(
            {
                "id": "trace_1",
                "messages": [
                    {"role": "system", "content": "Return JSON with status and risk."},
                    {"role": "user", "content": "Evaluate refund request #9012 for $45."},
                ],
                "response": {
                    "model": "gpt-4o",
                    "choices": [{"message": {"role": "assistant", "content": '{"status":"approved","risk":"low"}'}}],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 35},
                },
            }
        )
        + "\n"
        + json.dumps(
            {
                "id": "trace_2",
                "messages": [
                    {"role": "system", "content": "Return JSON with status and risk."},
                    {"role": "user", "content": "Evaluate refund request #9013 for $9200."},
                ],
                "response": {
                    "model": "gpt-4o",
                    "choices": [{"message": {"role": "assistant", "content": '{"status":"review","risk":"high"}'}}],
                    "usage": {"prompt_tokens": 210, "completion_tokens": 40},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (repo / "evals" / "exported_captures.json").write_text(
        json.dumps(
            {
                "captures": [
                    {
                        "id": "cap_1",
                        "messages": [{"role": "user", "content": "Call search_orders for cust_77"}],
                        "primary_model": "claude-sonnet-4",
                        "primary_content": "",
                        "primary_tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "search_orders", "arguments": '{"customer_id":"cust_77"}'},
                            }
                        ],
                        "primary_prompt_tokens": 320,
                        "primary_completion_tokens": 60,
                    }
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (repo / "evals" / "qa_pairs.csv").write_text(
        "id,system,prompt,response,model\n"
        "csv_1,Be concise.,Summarize HTTP 429.,HTTP 429 indicates rate limiting.,gpt-4o\n",
        encoding="utf-8",
    )
    # Prompt-only JSONL without baseline response -> must NOT be picked up as a Mode 1 trace
    (repo / "evals" / "prompts_only.jsonl").write_text(
        '{"prompt":"What is 2+2?"}\n{"prompt":"Explain TCP"}\n',
        encoding="utf-8",
    )

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feat: initial acme payment router and schemas")

    # Add a second real commit so git_diff captures a clean multi-line unified diff
    updated_server = server_py + '''

    def record_gateway_failure(self, region: str) -> int:
        """Track consecutive gateway failures to trigger regional failover."""
        count = self._failure_counts.get(region, 0) + 1
        self._failure_counts[region] = count
        return count

    def is_region_healthy(self, region: str, threshold: int = 5) -> bool:
        return self._failure_counts.get(region, 0) < max(1, int(threshold))
'''
    (repo / "acme" / "server.py").write_text(updated_server, encoding="utf-8")
    _git(repo, "add", "acme/server.py")
    _git(repo, "commit", "-m", "feat(router): add gateway failure counter and health check")


def test_validate_repo_root_blocks_sensitive_and_invalid_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_repo_root("   ")

    with pytest.raises(ValueError, match="does not exist"):
        validate_repo_root(tmp_path / "missing_dir")

    f = tmp_path / "file.txt"
    f.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        validate_repo_root(f)

    with pytest.raises(ValueError, match="root"):
        validate_repo_root("/")

    if Path("/etc").exists():
        with pytest.raises(ValueError, match="protected"):
            validate_repo_root("/etc")

    with pytest.raises(ValueError, match="home directory"):
        validate_repo_root(Path.home())

    valid = tmp_path / "ok_repo"
    valid.mkdir()
    assert validate_repo_root(valid) == valid.resolve()


def test_is_sensitive_or_excluded_file() -> None:
    assert is_sensitive_or_excluded_file(Path(".env"))
    assert is_sensitive_or_excluded_file(Path("config/.env.production"))
    assert is_sensitive_or_excluded_file(Path("secrets/credentials.json"))
    assert is_sensitive_or_excluded_file(Path("keys/id_rsa"))
    assert is_sensitive_or_excluded_file(Path("tls/server.pem"))
    assert is_sensitive_or_excluded_file(Path("package-lock.json"))
    assert is_sensitive_or_excluded_file(Path("uv.lock"))
    assert is_sensitive_or_excluded_file(Path("node_modules/pkg/index.js"))
    assert is_sensitive_or_excluded_file(Path(".venv/lib/site.py"))
    assert is_sensitive_or_excluded_file(Path("assets/logo.png"))
    assert not is_sensitive_or_excluded_file(Path("src/proxy.py"))
    assert not is_sensitive_or_excluded_file(Path("openapi.json"))
    assert not is_sensitive_or_excluded_file(Path("evals/traces.jsonl"))


def test_collect_repo_files_respects_gitignore_and_secrets_both_git_and_non_git(tmp_path: Path) -> None:
    repo = tmp_path / "acme"
    _init_sample_git_repo(repo)

    git_files = {p.relative_to(repo).as_posix() for p in collect_repo_files(repo)}
    assert "acme/server.py" in git_files
    assert "openapi.json" in git_files
    assert "evals/prod_traces.jsonl" in git_files
    assert ".env" not in git_files
    assert ".env.local" not in git_files
    assert "credentials.json" not in git_files
    assert "server.pem" not in git_files
    assert "package-lock.json" not in git_files
    assert "ignored_dir/secret_dump.jsonl" not in git_files
    assert "node_modules/pkg/index.js" not in git_files

    # Non-git fallback directory walk must also respect .gitignore and secret denylist
    plain = tmp_path / "plain_repo"
    plain.mkdir()
    (plain / ".gitignore").write_text("build_out/\n*.tmp\n", encoding="utf-8")
    (plain / "build_out").mkdir()
    (plain / "build_out" / "gen.py").write_text("x = 1\n", encoding="utf-8")
    (plain / "scratch.tmp").write_text("temp\n", encoding="utf-8")
    (plain / ".env").write_text("KEY=1\n", encoding="utf-8")
    (plain / "app.py").write_text("print('ok')\n", encoding="utf-8")

    plain_files = {p.relative_to(plain).as_posix() for p in collect_repo_files(plain)}
    assert plain_files == {".gitignore", "app.py"}


def test_mode1_discovers_repo_traces_claude_code_and_codex_sessions(tmp_path: Path) -> None:
    repo = tmp_path / "acme-service"
    _init_sample_git_repo(repo)
    other_repo = tmp_path / "unrelated-repo"
    other_repo.mkdir()

    # Mock Claude Code project session matching `repo` + one unrelated session
    cc_dir = tmp_path / "mock_claude_projects"
    slug = _encode_claude_project_slug(repo)
    (cc_dir / slug).mkdir(parents=True)
    (cc_dir / slug / "sess_acme.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "user",
                        "uuid": "u1",
                        "parentUuid": None,
                        "sessionId": "cc-sess-1",
                        "cwd": str(repo),
                        "message": {"role": "user", "content": "Inspect acme/server.py for idempotency bugs."},
                    }
                ),
                json.dumps(
                    {
                        "type": "assistant",
                        "uuid": "a1",
                        "parentUuid": "u1",
                        "sessionId": "cc-sess-1",
                        "cwd": str(repo),
                        "message": {
                            "id": "msg_cc_01",
                            "role": "assistant",
                            "model": "claude-sonnet-4-5",
                            "content": [
                                {"type": "text", "text": "Reading acme/server.py now."},
                                {"type": "tool_use", "id": "tu_1", "name": "Read", "input": {"file_path": "acme/server.py"}},
                            ],
                            "usage": {"input_tokens": 500, "cache_read_input_tokens": 1200, "output_tokens": 85},
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    other_slug = _encode_claude_project_slug(other_repo)
    (cc_dir / other_slug).mkdir(parents=True)
    (cc_dir / other_slug / "sess_other.jsonl").write_text(
        json.dumps(
            {
                "type": "user",
                "uuid": "u9",
                "parentUuid": None,
                "cwd": str(other_repo),
                "message": {"role": "user", "content": "Unrelated"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Mock Codex rollout matching `repo` + one unrelated rollout
    codex_dir = tmp_path / "mock_codex_sessions" / "2026" / "12" / "25"
    codex_dir.mkdir(parents=True)
    (codex_dir / "rollout-acme.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "session_meta", "payload": {"id": "codex-1", "cwd": str(repo)}}),
                json.dumps({"type": "turn_context", "payload": {"model": "gpt-5"}}),
                json.dumps(
                    {
                        "type": "response_item",
                        "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Run pytest on router."}]},
                    }
                ),
                json.dumps(
                    {
                        "type": "response_item",
                        "payload": {
                            "type": "function_call",
                            "call_id": "fc_1",
                            "name": "shell_command",
                            "arguments": '{"command":"pytest -q"}',
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "event_msg",
                        "payload": {"type": "token_count", "info": {"last_token_usage": {"input_tokens": 640, "output_tokens": 42}}},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (codex_dir / "rollout-other.jsonl").write_text(
        json.dumps({"type": "session_meta", "payload": {"id": "codex-2", "cwd": str(other_repo)}}) + "\n",
        encoding="utf-8",
    )

    traces = discover_repo_traces(
        repo.resolve(),
        include_agent_sessions=True,
        claude_projects_dir=cc_dir,
        codex_sessions_dir=tmp_path / "mock_codex_sessions",
    )
    by_rel = {t.rel_path: t for t in traces}

    assert "evals/prod_traces.jsonl" in by_rel
    assert by_rel["evals/prod_traces.jsonl"].row_count == 2
    assert by_rel["evals/prod_traces.jsonl"].source == "repo_trace"

    assert "evals/exported_captures.json" in by_rel
    assert by_rel["evals/exported_captures.json"].has_tools is True

    assert "evals/qa_pairs.csv" in by_rel
    assert by_rel["evals/qa_pairs.csv"].row_count == 1

    # Non-trace files must NOT appear as traces
    assert "tsconfig.json" not in by_rel
    assert "openapi.json" not in by_rel
    assert "evals/prompts_only.jsonl" not in by_rel

    # Matching Claude Code & Codex sessions discovered
    sources = {t.source for t in traces}
    assert "claude_code" in sources
    assert "codex" in sources
    cc_trace = next(t for t in traces if t.source == "claude_code")
    assert cc_trace.row_count == 1
    assert cc_trace.has_tools is True
    assert cc_trace.estimated_prompt_tokens == 1700
    codex_trace = next(t for t in traces if t.source == "codex")
    assert codex_trace.row_count == 1
    assert codex_trace.has_tools is True
    assert "gpt-5" in codex_trace.models


def test_mode2_discovers_full_scale_artifacts_and_synthesizes_rich_tasks(tmp_path: Path) -> None:
    repo = tmp_path / "acme-service"
    _init_sample_git_repo(repo)

    artifacts = discover_repo_artifacts(repo.resolve(), max_files=20, max_git_commits=4)
    cats = {a.category for a in artifacts}
    rels = {a.rel_path for a in artifacts}

    assert "schema" in cats and "openapi.json" in rels
    assert "manifest" in cats and "pyproject.toml" in rels and ".github/workflows/ci.yml" in rels
    assert "data_json" in cats and "tsconfig.json" in rels
    assert "source" in cats and "acme/server.py" in rels
    assert "git_diff" in cats
    # Tiny 3-line __init__.py stub must be skipped
    assert "acme/__init__.py" not in rels

    tasks = build_benchmark_tasks_from_artifacts(repo.resolve(), artifacts)
    task_cats = {t.category for t in tasks}
    assert {"schema_audit", "manifest_audit", "config_audit", "code_audit", "agent_tool", "pr_review", "commit_msg"}.issubset(
        task_cats
    )

    # Full-scale quality check: rich prompts, real code/schema content, generous max_tokens, workflow IDs
    code_task = next(t for t in tasks if t.category == "code_audit")
    assert "PaymentRouter" in code_task.messages[1]["content"]
    assert code_task.max_tokens >= 2000
    assert code_task.extra_params.get("response_format") == {"type": "json_object"}
    assert code_task.workflow_id.startswith("wf_")

    agent_task = next(t for t in tasks if t.category == "agent_tool")
    assert agent_task.tools and len(agent_task.tools) == 6
    assert "acme/server.py" in agent_task.messages[1]["content"]

    # Deterministic workflow grouping: two manifest tasks share identical workflow_id
    manifest_tasks = [t for t in tasks if t.category == "manifest_audit"]
    assert len(manifest_tasks) >= 2
    assert len({t.workflow_id for t in manifest_tasks}) == 1


def test_scan_codebase_and_cost_estimation(tmp_path: Path) -> None:
    repo = tmp_path / "acme-service"
    _init_sample_git_repo(repo)

    primary = EndpointTarget(
        label="Primary (GPT-4o)",
        base_url="https://api.openai.com/v1",
        model="gpt-4o",
        api_key_env="OPENAI_API_KEY",
    )
    candidates = [
        EndpointTarget(
            label="DeepSeek V3",
            base_url="https://api.deepseek.com/v1",
            model="deepseek-chat",
            api_key_env="DEEPSEEK_API_KEY",
        ),
        EndpointTarget(
            label="Local Ollama",
            base_url="http://127.0.0.1:11434/v1",
            model="qwen2.5:14b",
        ),
    ]

    result = scan_codebase(
        repo,
        primary=primary,
        candidates=candidates,
        include_agent_sessions=False,
    )
    assert result["repo_name"] == "acme-service"
    assert len(result["traces"]) == 3
    assert len(result["tasks"]) >= 7

    est = result["cost_estimate"]
    # Mode 1 traces cost $0 on Primary
    assert est["primary"]["traces_cost_usd"] == 0.0
    # Mode 2 codebase tasks have real positive USD cost on cloud Primary
    assert est["primary"]["tasks_cost_usd"] > 0.0
    assert est["primary"]["pricing_source"] == "catalog"

    by_cand = {c["label"]: c for c in est["candidates"]}
    assert by_cand["DeepSeek V3"]["total_cost_usd"] > 0.0
    assert by_cand["DeepSeek V3"]["total_cost_usd"] < est["primary"]["total_cost_usd"]
    assert by_cand["Local Ollama"]["total_cost_usd"] == 0.0
    assert by_cand["Local Ollama"]["pricing_source"] == "local"

    # Explicit max_rows_per_trace scales trace estimate cleanly
    capped = estimate_scan_costs(
        traces=result["traces"],
        tasks=[],
        primary=primary,
        candidates=candidates,
        max_rows_per_trace=1,
    )
    assert capped["trace_rows"] == 3  # 1 row max per each of the 3 trace files
    assert capped["primary"]["total_cost_usd"] == 0.0


def test_real_quantserve_repo_scan_smoke() -> None:
    """Smoke-test scanning this actual QuantServe repository for real-world file richness."""
    repo_root = Path(__file__).resolve().parent.parent
    result = scan_codebase(
        repo_root,
        include_agent_sessions=False,
        max_files=16,
        max_git_commits=4,
    )
    assert result["scanned_files_count"] >= 20
    assert len(result["tasks"]) >= 10
    # Every synthesized file-backed task must carry substantial real content (no tiny stubs)
    non_agent_tasks = [t for t in result["tasks"] if t.category != "agent_tool"]
    assert all(t.char_count >= 180 for t in non_agent_tasks)
    assert any(t.char_count >= 2000 for t in non_agent_tasks)
    # No secrets ever included
    assert all(".env" not in a.rel_path for a in result["artifacts"])


@pytest.mark.asyncio
async def test_api_scan_and_multi_candidate_run_end_to_end(tmp_path: Path) -> None:
    """End-to-end HTTP test: POST /api/scan -> POST /api/scan/run with Mode 1 trace + Mode 2 tasks + 2 Candidates."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from quantserve.shadow.config import ShadowConfig
    from quantserve.shadow.proxy import create_shadow_app
    from quantserve.shadow.store import CaptureStore

    repo = tmp_path / "acme-live"
    _init_sample_git_repo(repo)

    primary_calls: list[dict] = []
    cand_a_calls: list[dict] = []
    cand_b_calls: list[dict] = []

    async def _mock_primary(request: web.Request) -> web.Response:
        body = await request.json()
        primary_calls.append(body)
        if body.get("tools"):
            return web.json_response(
                {
                    "id": "chatcmpl-p",
                    "model": "gpt-4o",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_p1",
                                        "type": "function",
                                        "function": {"name": "search_code", "arguments": '{"pattern":"PaymentRouter"}'},
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 220, "completion_tokens": 45},
                }
            )
        return web.json_response(
            {
                "id": "chatcmpl-p",
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "summary": "Audited artifact",
                                    "verdict": "approve",
                                    "risk_level": "low",
                                    "findings": [],
                                }
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 400, "completion_tokens": 90},
            }
        )

    async def _mock_cand_a(request: web.Request) -> web.Response:
        """Candidate A matches Primary cleanly on both Mode 1 trace rows and Mode 2 repo tasks."""
        body = await request.json()
        cand_a_calls.append(body)
        user_txt = str((body.get("messages") or [{}])[-1].get("content") or "")
        if "refund request #9012" in user_txt:
            content = '{"status":"approved","risk":"low"}'
        elif "refund request #9013" in user_txt:
            content = '{"status":"review","risk":"high"}'
        elif body.get("tools"):
            return web.json_response(
                {
                    "id": "chatcmpl-a",
                    "model": "deepseek-chat",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_a1",
                                        "type": "function",
                                        "function": {"name": "search_code", "arguments": '{"pattern":"PaymentRouter"}'},
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 220, "completion_tokens": 40},
                }
            )
        else:
            content = json.dumps({"summary": "Audited artifact", "verdict": "approve", "risk_level": "low", "findings": []})
        return web.json_response(
            {
                "id": "chatcmpl-a",
                "model": "deepseek-chat",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 390, "completion_tokens": 85},
            }
        )

    async def _mock_cand_b(request: web.Request) -> web.Response:
        """Candidate B emits broken JSON so we verify clear multi-model ranking differentiation."""
        body = await request.json()
        cand_b_calls.append(body)
        return web.json_response(
            {
                "id": "chatcmpl-b",
                "model": "weak-local",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "{not valid json"}}],
                "usage": {"prompt_tokens": 390, "completion_tokens": 18},
            }
        )

    p_app = web.Application()
    p_app.router.add_post("/v1/chat/completions", _mock_primary)
    a_app = web.Application()
    a_app.router.add_post("/v1/chat/completions", _mock_cand_a)
    b_app = web.Application()
    b_app.router.add_post("/v1/chat/completions", _mock_cand_b)

    async with TestServer(p_app) as p_srv, TestServer(a_app) as a_srv, TestServer(b_app) as b_srv:
        p_url = f"http://{p_srv.host}:{p_srv.port}/v1"
        a_url = f"http://{a_srv.host}:{a_srv.port}/v1"
        b_url = f"http://{b_srv.host}:{b_srv.port}/v1"

        cfg = ShadowConfig(
            primary=EndpointTarget(label="Primary (GPT-4o)", base_url=p_url, model="gpt-4o", input_price_per_1m=2.5, output_price_per_1m=10.0),
            candidates=[
                EndpointTarget(label="Cand A (DeepSeek)", base_url=a_url, model="deepseek-chat", input_price_per_1m=0.27, output_price_per_1m=1.10),
                EndpointTarget(label="Cand B (Weak)", base_url=b_url, model="weak-local", input_price_per_1m=0.0, output_price_per_1m=0.0),
            ],
            db_path=str(tmp_path / "scan_test.db"),
        )
        store = CaptureStore(cfg.db_path)
        app = create_shadow_app(cfg, store)

        try:
            async with TestClient(TestServer(app)) as client:
                # 1. Security guardrail: invalid/protected path must return 400
                bad_resp = await client.post("/api/scan", json={"path": "/"})
                assert bad_resp.status == 400

                # 2. Read-only scan (0 upstream calls)
                scan_resp = await client.post(
                    "/api/scan",
                    json={"path": str(repo), "include_agent_sessions": False},
                )
                assert scan_resp.status == 200
                scan_data = await scan_resp.json()
                assert scan_data["ok"] is True
                assert scan_data["scan_id"].startswith("scan_")
                assert len(scan_data["traces"]) == 3
                assert len(scan_data["tasks"]) >= 7
                assert len(primary_calls) == 0
                assert len(cand_a_calls) == 0
                assert len(cand_b_calls) == 0

                # Pick 1 Mode 1 trace (2 rows) + 2 Mode 2 tasks (1 JSON schema audit + 1 coding-agent tool task)
                trace_jsonl = next(t for t in scan_data["traces"] if t["rel_path"] == "evals/prod_traces.jsonl")
                schema_task = next(tk for tk in scan_data["tasks"] if tk["category"] == "schema_audit")
                agent_task = next(tk for tk in scan_data["tasks"] if tk["category"] == "agent_tool")

                # 3. Execute BOTH modes across BOTH candidates simultaneously
                run_resp = await client.post(
                    "/api/scan/run",
                    json={
                        "scan_id": scan_data["scan_id"],
                        "trace_ids": [trace_jsonl["id"]],
                        "task_ids": [schema_task["id"], agent_task["id"]],
                        "candidate_labels": ["Cand A (DeepSeek)", "Cand B (Weak)"],
                    },
                )
                assert run_resp.status == 200
                run_data = await run_resp.json()
                assert run_data["ok"] is True
                assert run_data["imported_trace_files"] == 1
                assert run_data["imported_trace_rows"] == 2
                assert run_data["primary_captured"] == 2
                assert run_data["total_captures_added"] == 4
                # Primary was ONLY called for the 2 Mode 2 tasks (NEVER for Mode 1 trace rows!)
                assert len(primary_calls) == 2
                # Both candidates replayed all 4 captures
                assert len(cand_a_calls) == 4
                assert len(cand_b_calls) == 4

                # Comparisons ranked best-parity-first: Cand A (100%) beats Cand B (0%)
                cmps = run_data["comparisons"]
                assert len(cmps) == 2
                assert cmps[0]["candidate"] == "Cand A (DeepSeek)"
                assert cmps[0]["parity_pct"] == 100.0
                assert cmps[1]["candidate"] == "Cand B (Weak)"
                assert cmps[1]["parity_pct"] < 100.0

                # Verify persisted in /api/summary and /api/workflows
                summ_resp = await client.get("/api/summary?candidate=Cand%20A%20(DeepSeek)")
                assert summ_resp.status == 200
                summ = await summ_resp.json()
                assert summ["compared"] == 4
                assert summ["parity_pct"] == 100.0

                # Reject unsafe api_key_env in ad_hoc_candidates
                bad_env = await client.post(
                    "/api/scan/run",
                    json={
                        "scan_id": scan_data["scan_id"],
                        "trace_ids": [trace_jsonl["id"]],
                        "ad_hoc_candidates": [{"base_url": a_url, "model": "m", "api_key_env": "PATH"}],
                    },
                )
                assert bad_env.status == 400
        finally:
            store.close()


def test_cli_scan_help_and_dry_run_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `quantserve scan --help` (no unescaped % crash) and dry-run `--json` & `--agent` output."""
    from quantserve.cli.main import build_parser, main

    # Smoke-test full CLI help & scan subcommand help
    parser = build_parser()
    assert "scan" in parser.format_help()

    repo = tmp_path / "cli_repo"
    _init_sample_git_repo(repo)
    cfg_file = tmp_path / "quantserve.yaml"

    rc = main(["scan", str(repo), "--no-agent-sessions", "--config", str(cfg_file), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["repo_name"] == "cli_repo"
    assert len(out["traces"]) == 3
    assert len(out["tasks"]) >= 7
    assert out["cost_estimate"]["primary"]["traces_cost_usd"] == 0.0

    rc2 = main(["scan", str(repo), "--no-agent-sessions", "--config", str(cfg_file), "--agent"])
    assert rc2 == 0
    compact = json.loads(capsys.readouterr().out)
    assert compact["repo"] == "cli_repo"
    assert compact["tasks_count"] >= 7


def test_normalize_repo_url_valid_and_security_guardrails() -> None:
    from quantserve.shadow.repo_scanner import is_repo_url_like, normalize_repo_url

    assert is_repo_url_like("https://github.com/fastapi/fastapi")
    assert is_repo_url_like("fastapi/fastapi")
    assert not is_repo_url_like(".")

    url, slug, ref = normalize_repo_url("fastapi/fastapi")
    assert url == "https://github.com/fastapi/fastapi.git"
    assert slug == "fastapi/fastapi"
    assert ref is None

    url2, slug2, ref2 = normalize_repo_url("https://github.com/pydantic/pydantic/tree/v2.9")
    assert url2 == "https://github.com/pydantic/pydantic.git"
    assert slug2 == "pydantic/pydantic"
    assert ref2 == "v2.9"

    # Security rejections: non-HTTPS, credentials, SSRF loopback/private/metadata, option injection, bad ref
    for bad in [
        "file:///etc/passwd",
        "http://github.com/owner/repo",
        "ssh://git@github.com/owner/repo.git",
        "ext::sh -c id",
        "https://user:token@github.com/owner/repo",
        "https://127.0.0.1/owner/repo",
        "https://169.254.169.254/owner/repo",
        "https://10.0.0.5/owner/repo",
        "https://localhost/owner/repo",
        "-uhttps://github.com/owner/repo",
        "https://github.com/only-owner",
    ]:
        with pytest.raises(ValueError):
            normalize_repo_url(bad)

    with pytest.raises(ValueError):
        normalize_repo_url("fastapi/fastapi", ref="--evil")
    with pytest.raises(ValueError):
        normalize_repo_url("fastapi/fastapi", ref="../secret")


def test_browse_local_directory_and_recent_agent_sessions(tmp_path: Path) -> None:
    from quantserve.shadow.repo_scanner import browse_local_directory, discover_recent_agent_sessions

    ws = tmp_path / "workspace"
    repo_a = ws / "alpha-repo"
    repo_b = ws / "beta-repo"
    plain_dir = ws / "notes"
    hidden_dir = ws / ".secret_dir"
    _init_sample_git_repo(repo_a)
    _init_sample_git_repo(repo_b)
    plain_dir.mkdir()
    hidden_dir.mkdir()

    listing = browse_local_directory(ws)
    names = [d["name"] for d in listing["dirs"]]
    assert ".secret_dir" not in names
    assert names[:2] == ["alpha-repo", "beta-repo"]  # Git repos sorted first
    assert listing["dirs"][0]["is_git_repo"] is True
    assert listing["dirs"][2]["name"] == "notes" and listing["dirs"][2]["is_git_repo"] is False

    # Inside repo_a, sibling_repos lists beta-repo
    inside = browse_local_directory(repo_a)
    assert inside["is_git_repo"] is True
    assert any(r["name"] == "beta-repo" for r in inside["sibling_repos"])

    if Path("/etc").exists():
        with pytest.raises(ValueError):
            browse_local_directory("/etc")

    # Hermetic recent agent sessions discovery
    cc_dir = tmp_path / "cc_proj"
    (cc_dir / "-tmp-alpha-repo").mkdir(parents=True)
    (cc_dir / "-tmp-alpha-repo" / "s1.jsonl").write_text(
        json.dumps(
            {
                "type": "user",
                "cwd": str(repo_a),
                "message": {"role": "user", "content": "Refactor retry logic in acme/server.py"},
            }
        )
        + "\n"
        + (" " * 140)
        + "\n",
        encoding="utf-8",
    )
    cx_dir = tmp_path / "cx_sess" / "2026" / "12"
    cx_dir.mkdir(parents=True)
    (cx_dir / "rollout-1.jsonl").write_text(
        json.dumps({"type": "session_meta", "payload": {"id": "cx-1", "cwd": str(repo_b)}})
        + "\n"
        + json.dumps(
            {
                "type": "response_item",
                "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Fix failing test in beta"}]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    recents = discover_recent_agent_sessions(limit=5, claude_projects_dir=cc_dir, codex_sessions_dir=tmp_path / "cx_sess")
    assert len(recents) == 2
    assert {r["source"] for r in recents} == {"claude_code", "codex"}
    assert any("Refactor retry logic" in r["preview"] for r in recents)


@pytest.mark.asyncio
async def test_api_fs_browse_and_remote_url_guardrails(tmp_path: Path) -> None:
    from aiohttp.test_utils import TestClient, TestServer
    from quantserve.shadow.config import ShadowConfig
    from quantserve.shadow.proxy import create_shadow_app
    from quantserve.shadow.store import CaptureStore

    repo = tmp_path / "demo_ws" / "my_app"
    _init_sample_git_repo(repo)

    cfg = ShadowConfig(db_path=str(tmp_path / "browse.db"))
    store = CaptureStore(cfg.db_path)
    app = create_shadow_app(cfg, store)
    try:
        async with TestClient(TestServer(app)) as client:
            r1 = await client.get(f"/api/fs/browse?path={tmp_path / 'demo_ws'}")
            assert r1.status == 200
            d1 = await r1.json()
            assert d1["ok"] is True
            assert any(x["name"] == "my_app" and x["is_git_repo"] for x in d1["dirs"])

            if Path("/etc").exists():
                r_bad = await client.get("/api/fs/browse?path=/etc")
                assert r_bad.status == 400

            r_ssrf = await client.post("/api/scan", json={"repo_url": "https://127.0.0.1/a/b"})
            assert r_ssrf.status == 400

            r_file = await client.post("/api/scan", json={"repo_url": "file:///etc/passwd"})
            assert r_file.status == 400

            r_sess = await client.get("/api/scan/recent-sessions?limit=4")
            assert r_sess.status == 200
            d_sess = await r_sess.json()
            assert d_sess["ok"] is True and isinstance(d_sess["sessions"], list)
    finally:
        store.close()


def test_qa76_atomic_clone_timeout_cleanup_and_corrupt_cache_purge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA-76: Timed-out clones clean up temp dirs; corrupt empty cache dirs are purged; empty checkouts error."""
    import hashlib
    import subprocess
    from quantserve.shadow import repo_scanner as rs

    cache_dir = tmp_path / "repo_cache"
    clone_url, _slug, _ref = rs.normalize_repo_url("https://github.com/example/demo")
    key_hash = hashlib.sha256(f"{clone_url}@".encode("utf-8")).hexdigest()[:12]
    corrupt_dest = cache_dir / f"repo_{key_hash}"
    (corrupt_dest / ".git").mkdir(parents=True)
    # Note: 0 worktree files inside corrupt_dest (simulating legacy interrupted clone)

    # 1. Timeout during clone into temp dir must clean up .tmp_* and leave no corrupt cache
    def _fake_timeout(cmd, *args, **kwargs):
        if cmd[:2] == ["git", "clone"]:
            tmp_target = Path(cmd[-1])
            (tmp_target / ".git").mkdir(parents=True, exist_ok=True)
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)
        return subprocess.CompletedProcess(cmd, 1, "", "no head")

    monkeypatch.setattr(subprocess, "run", _fake_timeout)
    with pytest.raises(ValueError, match="Timed out cloning"):
        rs.clone_or_update_repo_url("https://github.com/example/demo", cache_dir=cache_dir, timeout_s=1.0)

    assert not corrupt_dest.exists(), "Corrupt empty cache folder must be purged before clone"
    assert not list(cache_dir.glob(".tmp_*")), "Temporary clone folder must be deleted on timeout"

    # 2. Empty checkout (0 files besides .git) must raise ValueError and clean up
    def _fake_empty_clone(cmd, *args, **kwargs):
        if cmd[:2] == ["git", "clone"]:
            tmp_target = Path(cmd[-1])
            (tmp_target / ".git").mkdir(parents=True, exist_ok=True)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, "abc123\n", "")

    monkeypatch.setattr(subprocess, "run", _fake_empty_clone)
    with pytest.raises(ValueError, match="0 files"):
        rs.clone_or_update_repo_url("https://github.com/example/demo", cache_dir=cache_dir, timeout_s=5.0)
    assert not corrupt_dest.exists()
    assert not list(cache_dir.glob(".tmp_*"))

    # 3. Retry succeeds: atomic rename populates final repo_<hash> with real files
    def _fake_good_clone(cmd, *args, **kwargs):
        if cmd[:2] == ["git", "clone"]:
            tmp_target = Path(cmd[-1])
            (tmp_target / ".git").mkdir(parents=True, exist_ok=True)
            (tmp_target / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "rev-parse" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "deadbeef\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", _fake_good_clone)
    dest, meta = rs.clone_or_update_repo_url("https://github.com/example/demo", cache_dir=cache_dir, timeout_s=5.0)
    assert dest == corrupt_dest.resolve()
    assert (dest / "app.py").is_file()
    assert meta["cached"] is False
    assert not list(cache_dir.glob(".tmp_*"))


def test_qa78_recent_sessions_env_vars_boilerplate_filter_and_size_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA-78: Honor CLAUDE_CONFIG_DIR & CODEX_HOME, skip AGENTS.md/environment_context boilerplate, allow >25 MB."""
    from quantserve.shadow import repo_scanner as rs

    assert rs._MAX_SESSION_DISCOVERY_BYTES >= 200 * 1024 * 1024

    cc_home = tmp_path / "custom_claude"
    cc_proj = cc_home / "projects" / "-tmp-my-service"
    cc_proj.mkdir(parents=True)
    (cc_proj / "sess1.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "user",
                        "cwd": str(tmp_path / "my-service"),
                        "message": {"role": "user", "content": "# AGENTS.md instructions for /tmp/my-service\nFollow rules."},
                    }
                ),
                json.dumps(
                    {
                        "type": "user",
                        "cwd": str(tmp_path / "my-service"),
                        "message": {"role": "user", "content": "<environment_context><cwd>/tmp</cwd></environment_context>"},
                    }
                ),
                json.dumps(
                    {
                        "type": "user",
                        "cwd": str(tmp_path / "my-service"),
                        "message": {"role": "user", "content": "Investigate OOM spike in billing worker"},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cx_home = tmp_path / "custom_codex"
    cx_sess = cx_home / "sessions" / "2026" / "12"
    cx_sess.mkdir(parents=True)
    (cx_sess / "rollout-demo.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "session_meta", "payload": {"id": "cx-42", "cwd": str(tmp_path / "codex-app")}}),
                json.dumps(
                    {
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "# AGENTS.md instructions\nUse uv run."}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "Add pagination to /api/orders endpoint"}],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cc_home))
    monkeypatch.setenv("CODEX_HOME", str(cx_home))

    recents = rs.discover_recent_agent_sessions(limit=10)
    by_src = {r["source"]: r for r in recents}
    assert set(by_src.keys()) == {"claude_code", "codex"}
    assert "Investigate OOM spike in billing worker" in by_src["claude_code"]["preview"]
    assert "AGENTS.md" not in by_src["claude_code"]["preview"]
    assert by_src["claude_code"]["modified_at"]
    assert "Add pagination to /api/orders endpoint" in by_src["codex"]["preview"]
    assert "AGENTS.md" not in by_src["codex"]["preview"]
    assert by_src["codex"]["modified_at"]


@pytest.mark.asyncio
async def test_qa79_url_normalization_and_primary_candidate_error_labels(tmp_path: Path) -> None:
    """QA-79: Accept schemeless github.com/owner/repo, parse /blob/main/file cleanly, label Primary vs Candidate errors."""
    import socket
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from quantserve.shadow.config import ShadowConfig
    from quantserve.shadow.repo_scanner import (
        is_repo_url_like,
        normalize_repo_url,
        run_codebase_scan_comparison,
    )
    from quantserve.shadow.store import CaptureStore

    # 1. URL parsing
    assert is_repo_url_like("github.com/pallets/click")
    url1, slug1, ref1 = normalize_repo_url("github.com/pallets/click")
    assert url1 == "https://github.com/pallets/click.git"
    assert slug1 == "pallets/click"
    assert ref1 is None

    url2, slug2, ref2 = normalize_repo_url("https://github.com/pallets/click/blob/main/README.md")
    assert url2 == "https://github.com/pallets/click.git"
    assert slug2 == "pallets/click"
    assert ref2 == "main"

    url3, slug3, ref3 = normalize_repo_url("https://github.com/pallets/click/tree/v8.1/src/click")
    assert url3 == "https://github.com/pallets/click.git"
    assert slug3 == "pallets/click"
    assert ref3 == "v8.1"

    # Find a closed local port for unreachable tests
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        dead_port = s.getsockname()[1]
    dead_url = f"http://127.0.0.1:{dead_port}/v1"

    repo = tmp_path / "qa79_repo"
    _init_sample_git_repo(repo)
    scan_res = scan_codebase(repo, include_agent_sessions=False)
    one_task = scan_res["tasks"][0]

    # 2. Primary unreachable -> error message MUST say "Primary" (not "Candidate")
    cfg_dead_primary = ShadowConfig(
        primary=EndpointTarget(label="Primary", base_url=dead_url, model="gpt-4o", timeout_s=2.0),
        candidates=[EndpointTarget(label="Cand", base_url=dead_url, model="qwen", timeout_s=2.0)],
        db_path=str(tmp_path / "qa79_p.db"),
    )
    store1 = CaptureStore(cfg_dead_primary.db_path)
    try:
        res1 = await run_codebase_scan_comparison(
            store=store1,
            config=cfg_dead_primary,
            scan_result=scan_res,
            trace_ids=[],
            task_ids=[one_task.id],
            use_cache=False,
        )
        assert res1["primary_captured"] == 0
        assert res1["primary_errors"]
        err_msg = res1["primary_errors"][0]["error"]
        assert "Primary" in err_msg
        assert "Candidate unreachable" not in err_msg
    finally:
        store1.close()

    # 3. Primary works, Candidate unreachable -> status_note explains why NO_DATA 0/0 happened
    async def _ok_primary(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "id": "chatcmpl-p79",
                "model": "gpt-4o",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"ok":true}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            }
        )

    p_app = web.Application()
    p_app.router.add_post("/v1/chat/completions", _ok_primary)
    async with TestServer(p_app) as p_srv:
        cfg_dead_cand = ShadowConfig(
            primary=EndpointTarget(label="Primary", base_url=f"http://{p_srv.host}:{p_srv.port}/v1", model="gpt-4o"),
            candidates=[EndpointTarget(label="DeadCand", base_url=dead_url, model="qwen", timeout_s=2.0)],
            db_path=str(tmp_path / "qa79_c.db"),
        )
        store2 = CaptureStore(cfg_dead_cand.db_path)
        try:
            res2 = await run_codebase_scan_comparison(
                store=store2,
                config=cfg_dead_cand,
                scan_result=scan_res,
                trace_ids=[],
                task_ids=[one_task.id],
                use_cache=False,
            )
            assert res2["primary_captured"] == 1
            assert len(res2["comparisons"]) == 1
            cmp0 = res2["comparisons"][0]
            assert cmp0["compared"] == 0
            assert cmp0["untested"] >= 1
            assert cmp0["status_note"] and "untested" in cmp0["status_note"].lower()
        finally:
            store2.close()


@pytest.mark.asyncio
async def test_api_leaderboard_and_multi_candidate_config(tmp_path: Path) -> None:
    """Verify GET /api/leaderboard ranks demo candidates + A/A baseline and multi-candidate POST /api/config saves all."""
    from aiohttp.test_utils import TestClient, TestServer
    from quantserve.shadow.config import ShadowConfig
    from quantserve.shadow.demo_data import load_demo_dataset
    from quantserve.shadow.proxy import create_shadow_app
    from quantserve.shadow.store import CaptureStore, SELF_BASELINE_LABEL

    cfg_path = tmp_path / "quantserve.yaml"
    cfg = ShadowConfig(db_path=str(tmp_path / "lb.db"))
    store = CaptureStore(cfg.db_path)
    load_demo_dataset(store)
    app = create_shadow_app(cfg, store, config_path=cfg_path)
    try:
        async with TestClient(TestServer(app)) as client:
            # 1. Save 3 configured candidates via POST /api/config
            save_r = await client.post(
                "/api/config",
                json={
                    "candidates": [
                        {"label": "GPT-4.1-mini", "base_url": "https://api.openai.com/v1", "model": "gpt-4.1-mini", "api_key_env": "OPENAI_API_KEY"},
                        {"label": "DeepSeek V3", "base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat", "api_key_env": "DEEPSEEK_API_KEY"},
                        {"label": "Local Ollama", "base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:14b", "api_key_env": ""},
                    ],
                    "save_yaml": True,
                },
            )
            assert save_r.status == 200
            save_data = await save_r.json()
            assert len(save_data["config"]["candidates"]) == 3

            # 2. Fetch /api/leaderboard -> includes all 4 demo models + untested configured candidates, A/A last
            lb_r = await client.get("/api/leaderboard?monthly_volume=100000")
            assert lb_r.status == 200
            lb = await lb_r.json()
            assert lb["ok"] is True
            assert lb["total_captures"] == 36
            labels = [m["label"] for m in lb["models"]]
            assert "GPT-4.1-mini" in labels
            assert "Gemini-2.5-Flash-Lite" in labels
            assert "Llama-4-Maverick" in labels
            assert "DeepSeek V3" in labels
            assert "Local Ollama" in labels
            assert labels[-1] == SELF_BASELINE_LABEL
            assert lb["self_baseline"]["parity_pct"] == 94.4

            # Top ranked non-AA model has highest parity
            tested_non_aa = [m for m in lb["models"] if not m["is_self_baseline"] and m["compared"] > 0]
            assert tested_non_aa[0]["parity_pct"] >= tested_non_aa[-1]["parity_pct"]
            # Workflow Split metrics present
            gpt41 = next(m for m in lb["models"] if m["label"] == "GPT-4.1-mini")
            assert gpt41["ready_workflows"] >= 4
    finally:
        store.close()


@pytest.mark.asyncio
async def test_qa74_configure_identity_matching_field_preservation_duplicates_and_canary_reset(
    tmp_path: Path,
) -> None:
    """QA-74: Removing candidate #1 does not move its bridge or live canary to #2; fields preserved; duplicates rejected."""
    from aiohttp.test_utils import TestClient, TestServer
    from quantserve.shadow.config import BridgeProfile, ShadowConfig
    from quantserve.shadow.proxy import create_shadow_app
    from quantserve.shadow.store import CaptureStore

    cfg_path = tmp_path / "quantserve.yaml"
    cfg = ShadowConfig(
        primary=EndpointTarget(
            label="Primary",
            base_url="https://api.openai.com/v1",
            model="gpt-4o",
            protocol="openai",
            timeout_s=45.0,
            max_concurrency=7,
            max_queue=64,
        ),
        candidates=[
            EndpointTarget(
                label="mini",
                base_url="https://api.openai.com/v1",
                model="gpt-4.1-mini",
                protocol="openai",
                timeout_s=33.0,
                max_queue=12,
                bridge=BridgeProfile(enabled=True, system_overlay="MINI_ONLY_OVERLAY"),
            ),
            EndpointTarget(
                label="nano",
                base_url="https://api.openai.com/v1",
                model="gpt-4.1-nano",
                protocol="anthropic",
                timeout_s=55.0,
                max_queue=19,
                max_concurrency=3,
                bridge=None,
            ),
            EndpointTarget(
                label="bad",
                base_url="http://127.0.0.1:11434/v1",
                model="qwen2.5:3b",
                timeout_s=22.0,
                max_queue=5,
            ),
        ],
        canary_weight=1.0,
        db_path=str(tmp_path / "qa74.db"),
    )
    store = CaptureStore(cfg.db_path)
    app = create_shadow_app(cfg, store, config_path=cfg_path)
    try:
        async with TestClient(TestServer(app)) as client:
            # 1. Duplicate labels MUST be rejected with HTTP 400
            dup_r = await client.post(
                "/api/config",
                json={
                    "candidates": [
                        {"label": "nano", "base_url": "https://api.openai.com/v1", "model": "gpt-4.1-nano"},
                        {"label": "NANO", "base_url": "https://api.openai.com/v1", "model": "gpt-4.1-mini"},
                    ],
                },
            )
            assert dup_r.status == 400
            dup_body = await dup_r.json()
            assert "duplicate" in dup_body["error"].lower()

            # 2. Remove candidate #1 ("mini") while canary_weight was 1.0 (even if payload still sends canary_weight=1.0)
            rm_r = await client.post(
                "/api/config",
                json={
                    "primary": {"label": "Primary", "base_url": "https://api.openai.com/v1", "model": "gpt-4o"},
                    "candidates": [
                        {"label": "nano", "base_url": "https://api.openai.com/v1", "model": "gpt-4.1-nano"},
                        {"label": "bad", "base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:3b"},
                    ],
                    "canary_weight": 1.0,
                    "save_yaml": True,
                },
            )
            assert rm_r.status == 200
            rm_data = await rm_r.json()
            saved_cfg = rm_data["config"]

            # Live canary MUST automatically reset to 0.0!
            assert saved_cfg["canary_weight"] == 0.0
            assert rm_data.get("canary_reset") is True
            assert "mini" in (rm_data.get("canary_reset_reason") or "")

            # "nano" MUST NOT inherit "mini"'s bridge, AND MUST keep its own timeout_s / max_queue / protocol / max_concurrency
            nano = saved_cfg["candidates"][0]
            assert nano["label"] == "nano"
            assert nano["bridge"] is None
            assert nano["timeout_s"] == 55.0
            assert nano["max_queue"] == 19
            assert nano["protocol"] == "anthropic"
            assert nano["max_concurrency"] == 3

            # Primary MUST keep its omitted timeout_s / max_concurrency / max_queue / protocol
            assert saved_cfg["primary"]["timeout_s"] == 45.0
            assert saved_cfg["primary"]["max_concurrency"] == 7
            assert saved_cfg["primary"]["max_queue"] == 64
            assert saved_cfg["primary"]["protocol"] == "openai"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_qa75_leaderboard_fair_ranking_low_sample_and_replay_same_requests(tmp_path: Path) -> None:
    """QA-75: 43/45 well-tested model ranks above 5/5 low-sample model; overlap & Test-on-same replay work."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from quantserve.shadow.config import ShadowConfig
    from quantserve.shadow.proxy import create_shadow_app
    from quantserve.shadow.store import CaptureStore

    async def _mock_cand_new(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "id": "chatcmpl-new",
                "model": "new-model",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            }
        )

    c_app = web.Application()
    c_app.router.add_post("/v1/chat/completions", _mock_cand_new)
    async with TestServer(c_app) as c_srv:
        c_url = f"http://{c_srv.host}:{c_srv.port}/v1"
        cfg = ShadowConfig(
            primary=EndpointTarget(label="Primary", base_url="https://api.openai.com/v1", model="gpt-4o"),
            candidates=[
                EndpointTarget(label="Veteran-45", base_url=c_url, model="vet-model"),
                EndpointTarget(label="Newbie-5", base_url=c_url, model="new-model"),
            ],
            db_path=str(tmp_path / "qa75.db"),
        )
        store = CaptureStore(cfg.db_path)
        try:
            # 45 structured JSON captures tested on Veteran-45 (43 match, 2 diverged = 95.6%)
            for i in range(45):
                cid = store.insert_capture(
                    capture_id=f"vet_{i:02d}",
                    primary_label="Primary",
                    primary_url="https://api.openai.com/v1",
                    primary_model="gpt-4o",
                    messages=[{"role": "user", "content": f"Extract order {i}"}],
                    primary_content='{"ok": true}',
                    primary_cost_usd=0.01,
                )
                is_match = i < 43
                store.upsert_shadow_result(
                    capture_id=cid,
                    candidate_label="Veteran-45",
                    candidate_url=c_url,
                    candidate_model="vet-model",
                    content='{"ok": true}' if is_match else '{"ok": false}',
                    diff_status="match" if is_match else "diverged",
                    failure_type="none" if is_match else "json_decision_flip",
                    similarity_score=1.0 if is_match else 0.0,
                    diff_details={},
                    cost_usd=0.0,
                )

            # 5 DIFFERENT plain-text captures tested on Newbie-5 (5/5 = 100%, ungraded plain text!)
            for j in range(5):
                cid = store.insert_capture(
                    capture_id=f"new_{j:02d}",
                    primary_label="Primary",
                    primary_url="https://api.openai.com/v1",
                    primary_model="gpt-4o",
                    messages=[{"role": "user", "content": f"Answer support question {j}"}],
                    primary_content=f"Helpful prose answer {j}",
                    primary_cost_usd=0.01,
                )
                store.upsert_shadow_result(
                    capture_id=cid,
                    candidate_label="Newbie-5",
                    candidate_url=c_url,
                    candidate_model="new-model",
                    content=f"Unrelated prose answer {j}",
                    diff_status="match",
                    failure_type="none",
                    similarity_score=0.2,
                    diff_details={},
                    cost_usd=0.0,
                )

            app = create_shadow_app(cfg, store)
            async with TestClient(TestServer(app)) as client:
                lb = await (await client.get("/api/leaderboard")).json()
                assert lb["different_request_sets"] is True
                assert lb["common_captures_count"] == 0
                assert lb["union_captures_count"] == 50

                models = lb["models"]
                # Veteran-45 (43/45, reliable sample) MUST rank ABOVE Newbie-5 (5/5, low sample + ungraded text)!
                assert models[0]["label"] == "Veteran-45"
                assert models[1]["label"] == "Newbie-5"
                assert models[0]["low_sample"] is False
                assert models[1]["low_sample"] is True
                assert models[1]["verdict"] in {"LOW_SAMPLE", "NEEDS_GRADING"}
                assert models[1]["verdict"] != "READY_TO_SWITCH"
                assert models[1]["wilson_low_pct"] < models[0]["wilson_low_pct"]
                assert models[1]["missing_captures_count"] == 45

                # One-click "Test on same" replays a slice of missing captures onto Newbie-5
                rep_r = await client.post(
                    "/api/replay",
                    json={"candidate": "Newbie-5", "capture_ids": models[1]["missing_capture_ids"][:5]},
                )
                assert rep_r.status == 200
                lb2 = await (await client.get("/api/leaderboard")).json()
                assert lb2["common_captures_count"] == 5
                newbie2 = next(m for m in lb2["models"] if m["label"] == "Newbie-5")
                assert newbie2["common_compared"] == 5
                assert newbie2["common_parity_pct"] == 100.0
        finally:
            store.close()


@pytest.mark.asyncio
async def test_qa77_unknown_primary_pricing_no_negative_savings_and_current_claude_prices(
    tmp_path: Path,
) -> None:
    """QA-77: Current Claude 4.5/4.6 prices exist; unknown Primary model never produces negative savings."""
    from aiohttp.test_utils import TestClient, TestServer
    from quantserve.shadow.config import ShadowConfig, lookup_model_pricing
    from quantserve.shadow.proxy import create_shadow_app
    from quantserve.shadow.store import CaptureStore

    # 1. Current Claude 4.5 / 4.6 prices in catalog
    r_opus46, s_opus46 = lookup_model_pricing("claude-opus-4-6", "https://api.anthropic.com")
    assert s_opus46 == "catalog" and r_opus46 == (5.00, 25.00)
    r_sonnet46, s_sonnet46 = lookup_model_pricing("claude-sonnet-4-6", "https://api.anthropic.com")
    assert s_sonnet46 == "catalog" and r_sonnet46 == (3.00, 15.00)
    r_haiku45, s_haiku45 = lookup_model_pricing("claude-haiku-4-5", "https://api.anthropic.com")
    assert s_haiku45 == "catalog" and r_haiku45 == (1.00, 5.00)

    # 2. Unknown Primary model (e.g. claude-opus-5-6 from Claude Code session) + paid candidate -> NO negative savings!
    cfg = ShadowConfig(
        primary=EndpointTarget(label="Primary", base_url="https://api.anthropic.com", model="claude-opus-5-6"),
        candidates=[
            EndpointTarget(label="gpt-4.1-mini", base_url="https://api.openai.com/v1", model="gpt-4.1-mini"),
        ],
        db_path=str(tmp_path / "qa77.db"),
    )
    store = CaptureStore(cfg.db_path)
    try:
        for i in range(5):
            cid = store.insert_capture(
                capture_id=f"cc_{i}",
                session_tag="repo_scan_trace",
                primary_label="claude-opus-5-6",
                primary_url="scan://claude_code/session.jsonl",
                primary_model="claude-opus-5-6",
                messages=[{"role": "user", "content": f"Prompt {i}"}],
                primary_content='{"status":"ok"}',
                primary_prompt_tokens=80_000,
                primary_completion_tokens=400,
                primary_cost_usd=0.0,
            )
            store.upsert_shadow_result(
                capture_id=cid,
                candidate_label="gpt-4.1-mini",
                candidate_url="https://api.openai.com/v1",
                candidate_model="gpt-4.1-mini",
                content='{"status":"ok"}',
                diff_status="match",
                failure_type="none",
                similarity_score=1.0,
                diff_details={},
                prompt_tokens=80_000,
                completion_tokens=400,
                cost_usd=0.032,
            )

        summ = store.get_summary(candidate_label="gpt-4.1-mini", monthly_volume=100_000)
        assert summ["primary_pricing_unknown"] is True
        assert summ["est_monthly_savings_usd"] == 0.0  # NEVER -3200.0!
        assert "Savings unknown: set a price for claude-opus-5-6" in (summ["pricing_note"] or "")

        app = create_shadow_app(cfg, store)
        async with TestClient(TestServer(app)) as client:
            lb = await (await client.get("/api/leaderboard?monthly_volume=100000")).json()
            m0 = lb["models"][0]
            assert m0["primary_pricing_unknown"] is True
            assert m0["est_monthly_savings_usd"] == 0.0
            assert "claude-opus-5-6" in (m0.get("pricing_note") or "")
    finally:
        store.close()




