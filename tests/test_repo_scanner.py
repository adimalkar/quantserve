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

                # Verify persisted in /api/summary (default excludes synthetic scan_code from live/trace verdict, QA-69;
                # ?scope=all returns all 4 captures, and run_data["comparisons"] covers all 4 rows of this run)
                assert cmps[0]["compared"] == 4
                summ_resp = await client.get("/api/summary?candidate=Cand%20A%20(DeepSeek)")
                assert summ_resp.status == 200
                summ = await summ_resp.json()
                assert summ["compared"] == 2
                assert summ["parity_pct"] == 100.0
                assert summ["scan_captures_count"] == 2
                summ_all = await (await client.get("/api/summary?candidate=Cand%20A%20(DeepSeek)&scope=all")).json()
                assert summ_all["compared"] == 4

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


@pytest.mark.asyncio
async def test_qa68_scan_excludes_deleted_env_diffs_subfolder_gitignore_and_redacts_secrets(tmp_path: Path) -> None:
    """QA-68: Deleted .env from git history, subfolder .gitignore files, and inline secrets are NEVER sent to Primary or Candidates."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from quantserve.shadow.config import ShadowConfig
    from quantserve.shadow.proxy import create_shadow_app
    from quantserve.shadow.store import CaptureStore

    repo = tmp_path / "secret-repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")

    planted_secrets = [
        "sk-" + "proj-" + "DeletedEnvSuperSecretKey9876543210",
        "sk_" + "live_" + "51PlantedStripeSecret9988776655",
        "SuperSecretComposeDbPass42",
        "PlantedSqlConnPassword99",
        "PlantedJwtSigningKeyXYZ123456",
        "PlantedLocalSettingsSecret777",
    ]

    # 1. Commit a .env and then remove it in a subsequent commit ("Remove .env from git")
    (repo / ".gitignore").write_text("local.settings.json\n", encoding="utf-8")
    (repo / ".env").write_text(f"OPENAI_API_KEY={planted_secrets[0]}\n", encoding="utf-8")
    (repo / "sub").mkdir()
    (repo / "sub" / "service.py").write_text(
        f'"""Payment service module."""\nSTRIPE_KEY = "{planted_secrets[1]}"\n'
        + "\n".join(f"def helper_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(25)),
        encoding="utf-8",
    )
    (repo / "docker-compose.yml").write_text(
        "services:\n"
        "  db:\n"
        "    image: postgres:16\n"
        "    environment:\n"
        f"      POSTGRES_PASSWORD: {planted_secrets[2]}\n"
        "      POSTGRES_DB: appdb\n"
        "    ports:\n"
        "      - '5432:5432'\n" * 4,
        encoding="utf-8",
    )
    (repo / "appsettings.json").write_text(
        json.dumps(
            {
                "Logging": {"LogLevel": {"Default": "Information"}},
                "ConnectionStrings": {
                    "Default": f"Server=db.internal;Database=prod;User Id=sa;Password={planted_secrets[3]};"
                },
                "Auth": {
                    "JwtSecret": planted_secrets[4],
                    "Issuer": "acme.internal",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _git(repo, "add", ".gitignore", ".env", "sub/service.py", "docker-compose.yml", "appsettings.json")
    _git(repo, "commit", "-m", "feat: initial service with accidental .env")

    # Now remove .env from git in a second commit alongside a real code change
    _git(repo, "rm", ".env")
    (repo / "sub" / "service.py").write_text(
        (repo / "sub" / "service.py").read_text(encoding="utf-8")
        + "\ndef health_check() -> dict:\n    return {'ok': True, 'service': 'payments'}\n" * 8,
        encoding="utf-8",
    )
    _git(repo, "add", "sub/service.py")
    _git(repo, "commit", "-m", "Remove .env from git and add health check")

    # Root-.gitignored file placed inside a sub-folder
    (repo / "sub" / "local.settings.json").write_text(
        json.dumps({"Values": {"ApiSecret": planted_secrets[5], "Padding": "x" * 300}}, indent=2),
        encoding="utf-8",
    )

    # Subfolder scan must respect root .gitignore and exclude local.settings.json
    sub_files = {p.relative_to(repo / "sub").as_posix() for p in collect_repo_files(repo / "sub")}
    assert "local.settings.json" not in sub_files
    assert "service.py" in sub_files

    # Full scan (even with redact_pii=False) must NEVER leak any planted secret to Primary or Candidate
    recorded_payloads: list[str] = []

    async def _recorder(request: web.Request) -> web.Response:
        recorded_payloads.append(await request.text())
        return web.json_response(
            {
                "id": "rec-1",
                "model": "gpt-4o",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            }
        )

    rec_app = web.Application()
    rec_app.router.add_post("/v1/chat/completions", _recorder)
    async with TestServer(rec_app) as rec_srv:
        rec_url = f"http://{rec_srv.host}:{rec_srv.port}/v1"
        cfg = ShadowConfig(
            primary=EndpointTarget(label="Primary", base_url=rec_url, model="gpt-4o"),
            candidates=[EndpointTarget(label="Cand", base_url=rec_url, model="mini")],
            redact_pii=False,
            db_path=str(tmp_path / "qa68.db"),
        )
        store = CaptureStore(cfg.db_path)
        try:
            async with TestClient(TestServer(create_shadow_app(cfg, store))) as client:
                s_resp = await client.post("/api/scan", json={"path": str(repo), "include_agent_sessions": False})
                assert s_resp.status == 200
                s_data = await s_resp.json()
                assert s_data["redacted_secrets_count"] >= 3
                task_ids = [tk["id"] for tk in s_data["tasks"]]
                assert len(task_ids) >= 3
                r_resp = await client.post(
                    "/api/scan/run",
                    json={"scan_id": s_data["scan_id"], "task_ids": task_ids, "candidate_labels": ["Cand"]},
                )
                assert r_resp.status == 200
        finally:
            store.close()

    assert len(recorded_payloads) >= 6
    all_wire = "\n".join(recorded_payloads)
    for sec in planted_secrets:
        assert sec not in all_wire, f"Planted secret leaked onto wire: {sec}"


@pytest.mark.asyncio
async def test_qa69_scan_isolated_from_live_traffic_workflows_and_earlier_scans(tmp_path: Path) -> None:
    """QA-69: Live app verdicts/savings/Workflow Split stay untouched by repo scans, and each scan reports only its own rows."""
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from quantserve.shadow.config import ShadowConfig
    from quantserve.shadow.repo_scanner import run_codebase_scan_comparison
    from quantserve.shadow.store import CaptureStore

    repo = tmp_path / "iso-repo"
    _init_sample_git_repo(repo)
    store = CaptureStore(tmp_path / "qa69.db")

    # Seed 5 real app requests: 3 match, 2 broken_json -> 60% DO_NOT_SWITCH
    for i in range(5):
        cid = store.insert_capture(
            capture_id=f"live-{i}",
            session_tag="live",
            primary_label="Primary",
            primary_url="https://api.openai.com/v1",
            primary_model="gpt-4o",
            messages=[
                {"role": "system", "content": "Classify support ticket JSON."},
                {"role": "user", "content": f"Ticket #{i}"},
            ],
            primary_content='{"priority": "high"}',
            primary_cost_usd=0.005,
            extra_params={"response_format": {"type": "json_object"}},
        )
        ok = i < 3
        store.upsert_shadow_result(
            capture_id=cid,
            candidate_label="Mini",
            candidate_url="http://127.0.0.1:8081/v1",
            candidate_model="mini",
            content='{"priority": "high"}' if ok else "{broken",
            cost_usd=0.0005,
            diff_status="match" if ok else "diverged",
            failure_type="match" if ok else "broken_json",
            similarity_score=1.0 if ok else 0.0,
            diff_details={"status": "match" if ok else "diverged", "details": []},
        )

    before = store.get_summary(candidate_label="Mini")
    assert before["verdict"] == "DO_NOT_SWITCH"
    assert before["compared"] == 5 and before["parity_pct"] == 60.0

    async def _ok_model(_req: web.Request) -> web.Response:
        return web.json_response(
            {
                "id": "m",
                "model": "gpt-4o",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
        )

    m_app = web.Application()
    m_app.router.add_post("/v1/chat/completions", _ok_model)
    try:
        async with TestServer(m_app) as srv:
            url = f"http://{srv.host}:{srv.port}/v1"
            cfg = ShadowConfig(
                primary=EndpointTarget(label="Primary", base_url=url, model="gpt-4o"),
                candidates=[EndpointTarget(label="Mini", base_url=url, model="mini")],
                use_cache=False,
                db_path=str(tmp_path / "qa69.db"),
            )
            scan_res = scan_codebase(repo, primary=cfg.primary, candidates=cfg.candidates, include_agent_sessions=False)
            t_ids_1 = [tk.id for tk in scan_res["tasks"][:3]]
            t_ids_2 = [tk.id for tk in scan_res["tasks"][3:6]]

            run1 = await run_codebase_scan_comparison(store=store, config=cfg, scan_result=scan_res, task_ids=t_ids_1)
            run2 = await run_codebase_scan_comparison(store=store, config=cfg, scan_result=scan_res, task_ids=t_ids_2)

            # Each scan comparison reports ONLY its own 3 tasks (never cumulative 6 or 11!)
            assert run1["comparisons"][0]["compared"] == 3
            assert run2["comparisons"][0]["compared"] == 3
            assert run1["comparisons"][0]["verdict"] != "READY_TO_SWITCH"

            # Main live app summary MUST stay 60% DO_NOT_SWITCH (unchanged by scans!)
            after = store.get_summary(candidate_label="Mini")
            assert after["verdict"] == "DO_NOT_SWITCH"
            assert after["compared"] == 5
            assert after["parity_pct"] == 60.0
            assert after["scan_captures_count"] == 6

            # Workflow Split MUST NOT offer synthetic scan tasks ("Source Module Audit", "PR Diff Code Review", etc.)
            wf_after = store.get_workflow_breakdown(candidate_label="Mini")
            wf_names = [w["name"] for w in wf_after["workflows"]]
            assert all("Audit" not in n and "PR Diff" not in n for n in wf_names)
            assert wf_after["total_workflows"] == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_qa71_unique_ids_across_repos_eval_files_codex_sessions_and_stale_result_purge(tmp_path: Path) -> None:
    """QA-71: Scanning two repos, importing two eval files with IDs 1..5, and two Codex rollouts never overwrite each other."""
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from quantserve.shadow.config import ShadowConfig
    from quantserve.shadow.log_importer import parse_uploaded_logs_universal
    from quantserve.shadow.repo_scanner import run_codebase_scan_comparison
    from quantserve.shadow.store import CaptureStore

    # 1. Two separate repos with identical filenames (package.json, Dockerfile) -> distinct IDs, zero overwrites!
    repo_a = tmp_path / "proj_a"
    repo_b = tmp_path / "proj_b"
    for r, deps in ((repo_a, ["express", "pg", "redis"]), (repo_b, ["react", "vite", "zod"])):
        r.mkdir()
        (r / "package.json").write_text(
            json.dumps({"name": r.name, "version": "1.0.0", "description": "x" * 120, "dependencies": {d: "^1.0.0" for d in deps}}, indent=2),
            encoding="utf-8",
        )
        (r / "Dockerfile").write_text(f"FROM node:22\nWORKDIR /app\n" + f"LABEL project={r.name}\n" * 12, encoding="utf-8")

    # Also two eval trace files in repo_a both using row IDs 1..5
    (repo_a / "eval1.jsonl").write_text(
        "\n".join(json.dumps({"id": str(i), "prompt": f"A q{i}", "response": f"A a{i}"}) for i in range(1, 6)),
        encoding="utf-8",
    )
    (repo_a / "eval2.jsonl").write_text(
        "\n".join(json.dumps({"id": str(i), "prompt": f"B q{i}", "response": f"B a{i}"}) for i in range(1, 6)),
        encoding="utf-8",
    )

    async def _stub(_req: web.Request) -> web.Response:
        return web.json_response(
            {
                "id": "s",
                "model": "gpt-4o",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            }
        )

    s_app = web.Application()
    s_app.router.add_post("/v1/chat/completions", _stub)
    store = CaptureStore(tmp_path / "qa71.db")
    try:
        async with TestServer(s_app) as srv:
            url = f"http://{srv.host}:{srv.port}/v1"
            cfg = ShadowConfig(
                primary=EndpointTarget(label="Primary", base_url=url, model="gpt-4o"),
                candidates=[EndpointTarget(label="Mini", base_url=url, model="mini")],
                use_cache=False,
                db_path=str(tmp_path / "qa71.db"),
            )
            sa = scan_codebase(repo_a, primary=cfg.primary, candidates=cfg.candidates, include_agent_sessions=False)
            sb = scan_codebase(repo_b, primary=cfg.primary, candidates=cfg.candidates, include_agent_sessions=False)
            assert {t.id for t in sa["tasks"]}.isdisjoint({t.id for t in sb["tasks"]})

            await run_codebase_scan_comparison(
                store=store, config=cfg, scan_result=sa,
                trace_ids=[t.id for t in sa["traces"]],
                task_ids=[tk.id for tk in sa["tasks"]],
            )
            await run_codebase_scan_comparison(
                store=store, config=cfg, scan_result=sb,
                task_ids=[tk.id for tk in sb["tasks"]],
            )
            with store._lock:
                total_stored = int(store._conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0])
            # 10 trace rows (5 + 5, no ID 1..5 collisions) + 2 repo_a tasks + 2 repo_b tasks = 14!
            assert total_stored == 14

        # 2. Two Codex sessions with identical turn positions produce distinct IDs
        def _codex_jsonl(sess_id: str) -> str:
            return "\n".join(
                [
                    json.dumps({"type": "session_meta", "payload": {"id": sess_id, "cwd": str(repo_a)}}),
                    json.dumps({"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "check"}]}}),
                    json.dumps({"type": "response_item", "payload": {"type": "function_call", "name": "shell_command", "call_id": "c1", "arguments": '{"command":"ls"}'}}),
                ]
            )
        r1, _ = parse_uploaded_logs_universal(_codex_jsonl("sess-alpha"), "a.jsonl")
        r2, _ = parse_uploaded_logs_universal(_codex_jsonl("sess-beta"), "b.jsonl")
        assert r1[0]["id"] != r2[0]["id"]

        # 3. Updating a capture_id with a changed prompt drops stale shadow_results
        store.insert_capture(
            capture_id="same-id",
            primary_label="P",
            primary_url="https://api.openai.com/v1",
            primary_model="gpt-4o",
            messages=[{"role": "user", "content": "Prompt A"}],
            primary_content="Answer A",
        )
        store.upsert_shadow_result(
            capture_id="same-id",
            candidate_label="OldModel",
            candidate_url="http://127.0.0.1:8081/v1",
            candidate_model="old",
            content="Answer A",
            diff_status="match",
            failure_type="match",
            similarity_score=1.0,
            diff_details={"status": "match", "details": []},
        )
        assert len(store.get_capture_detail("same-id")["candidates"]) == 1
        store.insert_capture(
            capture_id="same-id",
            primary_label="P",
            primary_url="https://api.openai.com/v1",
            primary_model="gpt-4o",
            messages=[{"role": "user", "content": "Completely different Prompt B"}],
            primary_content="Answer B",
        )
        assert len(store.get_capture_detail("same-id")["candidates"]) == 0
    finally:
        store.close()


def test_qa70_scan_benchmark_rejects_empty_stub_wrong_file_and_discloses_truncation(tmp_path: Path) -> None:
    """QA-70: Truncated files disclose truncation honestly; empty-list stubs and wrong-file JSON fail while good models pass."""
    from quantserve.shadow.diff_engine import compare_outputs

    repo = tmp_path / "big-repo"
    repo.mkdir()
    big_code = '"""Large module."""\nimport httpx\n\n' + "\n".join(
        f"def func_{i:03d}(val: int) -> int:\n    '''Compute step {i} for routing table.'''\n    return val * {i + 1}\n"
        for i in range(180)
    )
    (repo / "engine.py").write_text(big_code, encoding="utf-8")
    res = scan_codebase(repo, include_traces=False, include_agent_sessions=False, max_chars_per_file=2000)
    code_task = next(tk for tk in res["tasks"] if tk.category == "code_audit")
    user_msg = code_task.messages[-1]["content"]
    assert "truncated" in user_msg.lower()
    assert "complete" not in user_msg.lower()
    assert "full source module" not in user_msg.lower()

    # Exact QA-70 grading scenario (mfd manifest extraction):
    p_ans = json.dumps(
        {
            "artifact_type": "pyproject.toml",
            "source_file": "pyproject.toml",
            "project_name": "acme-gateway",
            "runtime_or_base": "python>=3.10",
            "dependencies": [
                {"name": "fastapi", "version_spec": ">=0.115.0"},
                {"name": "httpx", "version_spec": ">=0.27.0"},
                {"name": "pydantic", "version_spec": ">=2.8.0"},
                {"name": "uvicorn", "version_spec": ">=0.30.0"},
            ],
            "scripts_or_jobs": ["acme-gateway"],
        }
    )
    lazy_empty = json.dumps(
        {
            "artifact_type": "pyproject.toml",
            "source_file": "pyproject.toml",
            "project_name": "acme-gateway",
            "runtime_or_base": "python",
            "dependencies": [],
            "scripts_or_jobs": [],
        }
    )
    wrong_file = json.dumps(
        {
            "artifact_type": "package.json",
            "source_file": "web/package.json",
            "project_name": "frontend-dashboard",
            "runtime_or_base": "node22",
            "dependencies": [
                {"name": "react", "version_spec": "^19.0.0"},
                {"name": "vite", "version_spec": "^6.0.0"},
                {"name": "tailwindcss", "version_spec": "^4.0.0"},
                {"name": "zod", "version_spec": "^3.23.0"},
            ],
            "scripts_or_jobs": ["dev", "build"],
        }
    )
    good_equiv = json.dumps(
        {
            "artifact_type": "pyproject.toml",
            "source_file": "pyproject.toml",
            "project_name": "acme-gateway",
            "runtime_or_base": "Python >=3.10",
            "dependencies": [
                {"name": "fastapi", "version_spec": ">=0.115.0"},
                {"name": "httpx", "version_spec": ">=0.27.0"},
                {"name": "pydantic", "version_spec": ">=2.8.0"},
                {"name": "uvicorn", "version_spec": ">=0.30.0"},
            ],
            "scripts_or_jobs": ["acme-gateway"],
        }
    )
    d_lazy = compare_outputs(p_ans, lazy_empty)
    assert d_lazy.status == "diverged" and d_lazy.failure_type == "empty_json_content"

    d_wrong = compare_outputs(p_ans, wrong_file)
    assert d_wrong.status == "diverged" and d_wrong.failure_type == "json_content_mismatch"

    d_good = compare_outputs(p_ans, good_equiv)
    assert d_good.status == "match"


@pytest.mark.asyncio
async def test_qa72_and_qa73_paid_confirmation_cancel_and_unknown_candidates_guard(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """QA-72 & QA-73: Non-interactive paid runs require --yes, cancel stops in-flight runs, and unknown --candidates fail with 0 Primary calls."""
    import asyncio
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from quantserve.cli.main import main
    from quantserve.shadow.config import ShadowConfig, save_shadow_config
    from quantserve.shadow.repo_scanner import run_codebase_scan_comparison
    from quantserve.shadow.store import CaptureStore

    repo = tmp_path / "guard-repo"
    _init_sample_git_repo(repo)
    calls = {"primary": 0}

    async def _slow_model(_req: web.Request) -> web.Response:
        calls["primary"] += 1
        await asyncio.sleep(0.05)
        return web.json_response(
            {
                "id": "m",
                "model": "gpt-4o",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            }
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", _slow_model)
    async with TestServer(app) as srv:
        url = f"http://{srv.host}:{srv.port}/v1"
        cfg_file = tmp_path / "quantserve.yaml"
        db_file = tmp_path / "qa72_73.db"
        cfg = ShadowConfig(
            primary=EndpointTarget(label="Primary", base_url=url, model="gpt-4o", input_price_per_1m=2.5, output_price_per_1m=10.0),
            candidates=[
                EndpointTarget(label="Mini", base_url=url, model="gpt-4.1-mini", input_price_per_1m=0.4, output_price_per_1m=1.6),
            ],
            db_path=str(db_file),
        )
        save_shadow_config(cfg, cfg_file)

        # QA-73: Unknown --candidates must exit 1 BEFORE any Primary call and list configured candidates
        rc_bad = main(["scan", str(repo), "--run", "--yes", "--candidates", "DeepSeek V3,Local Ollama", "--no-agent-sessions", "--config", str(cfg_file), "--agent"])
        assert rc_bad == 1
        out_bad = json.loads(capsys.readouterr().out)
        assert "Mini" in out_bad["error"]
        assert calls["primary"] == 0

        # QA-72: Paid --import-traces AND --run in --agent/--json mode MUST refuse without --yes
        rc_paid_tr = main(["scan", str(repo), "--import-traces", "--no-agent-sessions", "--config", str(cfg_file), "--agent"])
        assert rc_paid_tr == 1
        out_tr = json.loads(capsys.readouterr().out)
        assert "--yes" in out_tr["error"]
        assert out_tr["estimated_usd"] > 0
        assert calls["primary"] == 0

        rc_paid_run = main(["scan", str(repo), "--run", "--no-agent-sessions", "--config", str(cfg_file), "--agent"])
        assert rc_paid_run == 1
        assert "--yes" in json.loads(capsys.readouterr().out)["error"]
        assert calls["primary"] == 0

        # QA-72: Cancelling an in-flight scan stops remaining tasks immediately
        store = CaptureStore(db_file)
        try:
            scan_res = scan_codebase(repo, primary=cfg.primary, candidates=cfg.candidates, include_agent_sessions=False)
            cancel_ev = asyncio.Event()
            cancel_ev.set()  # Pre-cancelled -> 0 upstream calls
            c_res = await run_codebase_scan_comparison(
                store=store,
                config=cfg,
                scan_result=scan_res,
                task_ids=[tk.id for tk in scan_res["tasks"]],
                cancel_event=cancel_ev,
            )
            assert c_res["cancelled"] is True
            assert c_res["primary_captured"] == 0
            assert calls["primary"] == 0
        finally:
            store.close()

