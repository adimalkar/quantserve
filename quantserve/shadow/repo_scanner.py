"""Codebase Auto-Scan & Full-Scale Benchmark Synthesizer.

Points QuantServe at any local codebase directory and automatically:
1. Mode 1 (Zero Primary Cost): Discovers existing LLM traces, eval datasets
   (`.jsonl`, `.json`, `.csv`), matching Claude Code sessions (`~/.claude/projects/`),
   and matching OpenAI Codex rollouts (`~/.codex/sessions/`) with verified baseline outputs.
2. Mode 2 (Full-Scale Repo Benchmarks): Collects substantial real codebase files
   (OpenAPI/JSON schemas, manifests & CI workflows, multi-file `git log -p` commit diffs,
   core source modules, and structured config JSON/YAML files — never tiny stubs) and
   synthesizes full-depth structured-output & coding-agent benchmark tasks for live
   Primary vs. multi-Candidate comparison.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fnmatch
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlparse
import uuid

from quantserve.shadow.config import (
    EndpointTarget,
    ShadowConfig,
    estimate_cost_usd,
    is_private_or_local_url,
    lookup_model_pricing,
    normalize_v1_url,
    redact_payload,
)
from quantserve.shadow.log_importer import parse_uploaded_logs_universal
from quantserve.shadow.workflow_split import fingerprint_workflow

# Directories always pruned during discovery (generated artifacts, deps, VCS, caches)
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".venv",
        "venv",
        "env",
        ".env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".next",
        ".nuxt",
        ".svelte-kit",
        ".turbo",
        ".cache",
        "dist",
        "build",
        "out",
        "target",
        "vendor",
        "third_party",
        ".quantserve",
        "coverage",
        "htmlcov",
        ".idea",
        ".vscode",
        ".gradle",
        "pods",
        ".dart_tool",
        "bower_components",
        "site-packages",
        ".eggs",
    }
)

# Sensitive OS / credential directories refused as scan roots
_BLOCKED_SYSTEM_ROOTS: Tuple[str, ...] = (
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/boot",
    "/root",
)

_BLOCKED_HOME_SUBDIRS: Tuple[str, ...] = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".docker",
    ".config/gcloud",
)

# Extensions that are binary, media, model weights, databases, or private keys
_EXCLUDED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".jks",
        ".keystore",
        ".crt",
        ".cer",
        ".der",
        ".kdbx",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".db-wal",
        ".db-shm",
        ".pyc",
        ".pyo",
        ".so",
        ".dylib",
        ".dll",
        ".exe",
        ".bin",
        ".wasm",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".svg",
        ".bmp",
        ".tiff",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
        ".mp3",
        ".wav",
        ".ogg",
        ".mp4",
        ".mov",
        ".avi",
        ".webm",
        ".parquet",
        ".arrow",
        ".safetensors",
        ".gguf",
        ".pt",
        ".pth",
        ".ckpt",
        ".onnx",
        ".pkl",
        ".pickle",
        ".h5",
        ".hdf5",
        ".map",
        ".lockb",
    }
)

_LOCKFILE_NAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "bun.lock",
        "bun.lockb",
        "poetry.lock",
        "uv.lock",
        "pipfile.lock",
        "cargo.lock",
        "gemfile.lock",
        "composer.lock",
        "go.sum",
        "flake.lock",
        "mix.lock",
        "pubspec.lock",
        "podfile.lock",
        "shrinkwrap.yaml",
        "npm-shrinkwrap.json",
    }
)

_SENSITIVE_NAME_TOKENS: Tuple[str, ...] = (
    "id_rsa",
    "id_ed25519",
    "id_dsa",
    "id_ecdsa",
    "credentials",
    "secret",
    "private_key",
    "private-key",
    "service-account",
    "service_account",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".dockercfg",
    "htpasswd",
    "auth.json",
    "token.json",
    "tokens.json",
)

# Known non-LLM JSON config filenames skipped during Mode 1 trace probing
_NON_TRACE_JSON_NAMES: frozenset[str] = frozenset(
    {
        "package.json",
        "tsconfig.json",
        "jsconfig.json",
        "composer.json",
        "deno.json",
        "deno.jsonc",
        "manifest.json",
        "vercel.json",
        "netlify.json",
        "turbo.json",
        "nx.json",
        "lerna.json",
        "renovate.json",
        "nodemon.json",
        "pyrightconfig.json",
        "biome.json",
        ".eslintrc.json",
        ".prettierrc.json",
        "angular.json",
        "project.json",
        "glama.json",
        "openapi.json",
        "swagger.json",
        "schema.json",
    }
)

_MANIFEST_FILENAMES: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "package.json",
        "cargo.toml",
        "go.mod",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "cmakelists.txt",
        "makefile",
        "dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
        "compose.yml",
        "compose.yaml",
        "action.yml",
        "action.yaml",
        "setup.cfg",
        "setup.py",
        "requirements.txt",
        "requirements-dev.txt",
        "gemfile",
        "composer.json",
        "mix.exs",
        "pubspec.yaml",
        "deno.json",
    }
)

_SCHEMA_FILENAMES: frozenset[str] = frozenset(
    {
        "openapi.json",
        "openapi.yaml",
        "openapi.yml",
        "swagger.json",
        "swagger.yaml",
        "swagger.yml",
        "schema.json",
        "schema.graphql",
        "schema.prisma",
    }
)

_SCHEMA_EXTENSIONS: frozenset[str] = frozenset({".graphql", ".gql", ".proto", ".prisma", ".sql", ".avsc"})

_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".go",
        ".rs",
        ".java",
        ".kt",
        ".rb",
        ".cs",
        ".cpp",
        ".cc",
        ".cxx",
        ".c",
        ".h",
        ".hpp",
        ".php",
        ".swift",
        ".scala",
        ".ex",
        ".exs",
    }
)

_DATA_CONFIG_EXTENSIONS: frozenset[str] = frozenset({".json", ".yaml", ".yml", ".toml"})

_HIGH_SIGNAL_PATH_TOKENS: Tuple[Tuple[str, int], ...] = (
    ("proxy", 25),
    ("server", 24),
    ("router", 24),
    ("routes", 24),
    ("api", 22),
    ("engine", 22),
    ("agent", 22),
    ("workflow", 22),
    ("schema", 20),
    ("model", 18),
    ("config", 18),
    ("store", 18),
    ("database", 18),
    ("auth", 20),
    ("security", 20),
    ("client", 16),
    ("service", 16),
    ("handler", 16),
    ("controller", 16),
    ("worker", 16),
    ("cli", 15),
    ("main", 14),
    ("app", 14),
    ("core", 14),
    ("diff", 14),
    ("replay", 14),
    ("scanner", 14),
    ("tool", 14),
    ("parser", 14),
    ("importer", 14),
)

_TRACE_JSON_HINTS: Tuple[str, ...] = (
    '"messages"',
    '"prompt"',
    '"expected_content"',
    '"primary_content"',
    '"response"',
    '"custom_id"',
    '"session_meta"',
    '"parentUuid"',
    '"choices"',
    '"captures"',
)

_SYMBOL_RE = re.compile(
    r"^\s*(?:async\s+def|def|class|export\s+(?:async\s+)?function|export\s+class|export\s+interface|func|pub\s+fn|pub\s+struct)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)

# Realistic 6-tool coding-agent toolset for repo-grounded agent tasks
_CODING_AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a slice of a repository file by path and 1-indexed line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repository-relative file path."},
                    "start_line": {"type": "integer", "description": "1-indexed start line."},
                    "end_line": {"type": "integer", "description": "1-indexed end line (inclusive)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search repository files with a literal or regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Search pattern or symbol name."},
                    "path": {"type": "string", "description": "Optional directory or file path filter."},
                    "glob": {"type": "string", "description": "Optional filename glob (e.g. '*.py')."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and subdirectories in a repository directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repository-relative directory path."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Inspect git diff for a specific file or commit range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Optional file path filter."},
                    "ref": {"type": "string", "description": "Optional commit or branch ref."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Apply a targeted string replacement in a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the repository test suite or a specific test file/filter.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Test path or selector."},
                    "keyword": {"type": "string", "description": "Optional test name filter."},
                },
            },
        },
    },
]


@dataclass
class DiscoveredTrace:
    """An existing LLM trace file or coding-agent session with replayable baseline outputs ($0 Primary)."""

    id: str
    path: str
    rel_path: str
    source: str  # "repo_trace" | "claude_code" | "codex"
    format: str  # "jsonl" | "json" | "csv" | "claude_code" | "codex"
    row_count: int
    size_bytes: int
    estimated_prompt_tokens: int
    estimated_completion_tokens: int
    has_tools: bool
    models: List[str] = field(default_factory=list)
    preview: str = ""
    modified_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DiscoveredArtifact:
    """A substantial codebase file or git commit diff fetched for full-scale benchmark synthesis."""

    id: str
    category: str  # "schema" | "manifest" | "git_diff" | "source" | "data_json"
    rel_path: str
    path: str
    size_bytes: int
    line_count: int
    char_count: int
    truncated: bool
    language: str
    content: str
    title: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "rel_path": self.rel_path,
            "path": self.path,
            "size_bytes": self.size_bytes,
            "line_count": self.line_count,
            "char_count": self.char_count,
            "truncated": self.truncated,
            "language": self.language,
            "title": self.title,
            "metadata": self.metadata,
        }


@dataclass
class SynthesizedBenchmarkTask:
    """A full-scale benchmark prompt synthesized from a real codebase artifact."""

    id: str
    artifact_id: str
    category: str  # "schema_audit" | "manifest_audit" | "pr_review" | "commit_msg" | "code_audit" | "agent_tool" | "config_audit"
    title: str
    rel_path: str
    size_bytes: int
    char_count: int
    workflow_id: str
    workflow_name: str
    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)
    estimated_prompt_tokens: int = 0
    estimated_completion_tokens: int = 0
    max_tokens: int = 2000

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "artifact_id": self.artifact_id,
            "category": self.category,
            "title": self.title,
            "rel_path": self.rel_path,
            "size_bytes": self.size_bytes,
            "char_count": self.char_count,
            "workflow_id": self.workflow_id,
            "workflow_name": self.workflow_name,
            "has_tools": bool(self.tools),
            "estimated_prompt_tokens": self.estimated_prompt_tokens,
            "estimated_completion_tokens": self.estimated_completion_tokens,
            "max_tokens": self.max_tokens,
        }


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _estimate_messages_tokens(messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> int:
    total_chars = 0
    for m in messages or []:
        c = m.get("content")
        if isinstance(c, str):
            total_chars += len(c) + 16
        elif c is not None:
            total_chars += len(json.dumps(c, ensure_ascii=False))
        if m.get("tool_calls"):
            total_chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    if tools:
        total_chars += len(json.dumps(tools, ensure_ascii=False))
    return max(1, (total_chars + 3) // 4)


def _short_id(prefix: str, key: str) -> str:
    return f"{prefix}_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:10]}"


def _iso_mtime(path: Path) -> str:
    try:
        ts = path.stat().st_mtime
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    except OSError:
        return ""


def _truncate_at_line_boundary(text: str, max_chars: int) -> Tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    cut = text[:max_chars]
    nl = cut.rfind("\n")
    if nl > int(max_chars * 0.6):
        cut = cut[:nl]
    return cut + "\n... [truncated for prompt budget]", True


_SHORTHAND_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_HOST_NO_SCHEME_RE = re.compile(
    r"^(?:www\.)?(?:github\.com|gitlab\.com|bitbucket\.org|codeberg\.org)/.+",
    re.IGNORECASE,
)
_SAFE_GIT_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,119}$")
_MAX_SESSION_DISCOVERY_BYTES = 250 * 1024 * 1024  # 250 MB (QA-78: don't silently drop >25 MB sessions)


def _default_claude_projects_dir() -> Path:
    """Resolve Claude Code projects dir honoring CLAUDE_CONFIG_DIR (QA-78)."""
    env_dir = (os.environ.get("CLAUDE_CONFIG_DIR") or "").strip()
    base = Path(env_dir).expanduser() if env_dir else (Path.home() / ".claude")
    return base / "projects"


def _default_codex_sessions_dir() -> Path:
    """Resolve Codex sessions dir honoring CODEX_HOME (QA-78)."""
    env_dir = (os.environ.get("CODEX_HOME") or "").strip()
    base = Path(env_dir).expanduser() if env_dir else (Path.home() / ".codex")
    return base / "sessions"


def is_repo_url_like(raw: str) -> bool:
    """Return True if `raw` looks like a remote Git URL, schemeless host URL, or `owner/repo` shorthand (QA-79)."""
    s = (raw or "").strip()
    if not s:
        return False
    low = s.lower()
    if low.startswith(("https://", "http://", "git://", "ssh://", "file://", "ext::")):
        return True
    if _HOST_NO_SCHEME_RE.match(s):
        return True
    if _SHORTHAND_REPO_RE.match(s):
        owner, repo = s.split("/", 1)
        if owner not in {".", ".."} and repo not in {".", ".."}:
            return True
    return False


def normalize_repo_url(raw_url: str, ref: Optional[str] = None) -> Tuple[str, str, Optional[str]]:
    """Validate and normalize a public HTTPS Git URL, schemeless `github.com/owner/repo`, or `owner/repo` shorthand (QA-79).

    Returns `(clone_url, display_slug, resolved_ref)`. Rejects non-HTTPS schemes,
    embedded credentials, option-injection strings, and private/loopback/metadata hosts.
    """
    raw = (raw_url or "").strip()
    if not raw:
        raise ValueError("Repository URL must not be empty.")
    if raw.startswith("-") or any(ch.isspace() for ch in raw):
        raise ValueError("Invalid repository URL format.")
    if _HOST_NO_SCHEME_RE.match(raw):
        raw = f"https://{raw}"

    inferred_ref = (ref or "").strip() or None
    if _SHORTHAND_REPO_RE.match(raw):
        owner, repo_name = raw.split("/", 1)
        clean_repo = repo_name[:-4] if repo_name.endswith(".git") else repo_name
        if not owner or not clean_repo or owner in {".", ".."} or clean_repo in {".", ".."}:
            raise ValueError("Invalid GitHub repository shorthand; expected 'owner/repo'.")
        clone_url = f"https://github.com/{owner}/{clean_repo}.git"
        display_slug = f"{owner}/{clean_repo}"
    else:
        parsed = urlparse(raw)
        if parsed.scheme.lower() != "https":
            raise ValueError("Only public HTTPS Git repository URLs (or 'owner/repo' shorthand) are supported.")
        if parsed.username or parsed.password:
            raise ValueError("Credentials in repository URLs are not permitted.")
        host = (parsed.hostname or "").strip().lower()
        if not host or host.startswith("-"):
            raise ValueError("Repository URL must include a valid hostname.")
        if is_private_or_local_url(f"https://{host}"):
            raise ValueError(f"Refusing to clone from private or local address: {host}")
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
                raise ValueError(f"Refusing to clone from restricted IP address: {host}")
        except ValueError as exc:
            if "Refusing to clone" in str(exc):
                raise

        segs = [seg for seg in (parsed.path or "").split("/") if seg]
        if len(segs) < 2:
            raise ValueError("Repository URL must include both owner and repository name (e.g. https://github.com/owner/repo).")
        if any(seg in {".", ".."} or seg.startswith("-") for seg in segs[:2]):
            raise ValueError("Invalid repository path segments in URL.")

        owner, repo_seg = segs[0], segs[1]
        # Handle pasted browser URLs like https://github.com/owner/repo/blob/main/README.md or /tree/main/src (QA-79)
        if len(segs) >= 4 and segs[2] in {"tree", "blob"} and not inferred_ref:
            if segs[2] == "blob":
                inferred_ref = segs[3]
            elif len(segs) == 4:
                inferred_ref = segs[3]
            else:
                # /tree/<branch>/<subdir...> -> take <branch> cleanly instead of treating subdir as branch name
                inferred_ref = segs[3]
        clean_repo = repo_seg[:-4] if repo_seg.endswith(".git") else repo_seg
        port_part = f":{parsed.port}" if parsed.port and parsed.port != 443 else ""
        clone_url = f"https://{host}{port_part}/{owner}/{clean_repo}.git"
        display_slug = f"{owner}/{clean_repo}"

    if inferred_ref is not None:
        if ".." in inferred_ref or not _SAFE_GIT_REF_RE.match(inferred_ref):
            raise ValueError(f"Invalid branch or tag ref: {inferred_ref!r}")

    return clone_url, display_slug, inferred_ref


def _is_valid_git_checkout(dest: Path, git_env: Dict[str, str]) -> bool:
    """Return True iff `dest` is a completed git clone with a valid HEAD and checked-out files (QA-76)."""
    if not (dest / ".git").exists():
        return False
    try:
        has_worktree = any(entry.name != ".git" for entry in dest.iterdir())
        if not has_worktree:
            return False
        head_proc = subprocess.run(
            ["git", "-C", str(dest), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
            env=git_env,
            check=False,
        )
        return head_proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def clone_or_update_repo_url(
    raw_url: str,
    *,
    ref: Optional[str] = None,
    cache_dir: Optional[str | Path] = None,
    timeout_s: float = 45.0,
) -> Tuple[Path, Dict[str, Any]]:
    """Atomically shallow-clone (or refresh) a validated public HTTPS Git repository into a local cache folder (QA-76)."""
    clone_url, display_slug, resolved_ref = normalize_repo_url(raw_url, ref=ref)
    base_cache = Path(cache_dir).expanduser().resolve() if cache_dir else (Path(".quantserve") / "repo_cache").resolve()
    base_cache.mkdir(parents=True, exist_ok=True)

    # Pure hash directory name prevents any path-injection from URL strings
    key_hash = hashlib.sha256(f"{clone_url}@{resolved_ref or ''}".encode("utf-8")).hexdigest()[:12]
    dest = (base_cache / f"repo_{key_hash}").resolve()
    if not dest.is_relative_to(base_cache):
        raise ValueError("Resolved cache path escaped cache root.")

    git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    reused_cache = False

    if dest.exists() and not _is_valid_git_checkout(dest, git_env):
        # QA-76: Purge any half-finished / empty leftover cache directory before retrying
        shutil.rmtree(dest, ignore_errors=True)

    if _is_valid_git_checkout(dest, git_env):
        reused_cache = True
        try:
            fetch_args = ["git", "-C", str(dest), "fetch", "--depth", "8", "origin"]
            if resolved_ref:
                fetch_args.append(resolved_ref)
            f_proc = subprocess.run(fetch_args, capture_output=True, text=True, timeout=timeout_s, env=git_env, check=False)
            if f_proc.returncode == 0:
                subprocess.run(
                    ["git", "-C", str(dest), "reset", "--hard", "FETCH_HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    env=git_env,
                    check=False,
                )
        except (OSError, subprocess.SubprocessError):
            # If offline, continue scanning the existing valid cached checkout cleanly
            pass
    else:
        # QA-76: Clone into a temporary directory and atomically rename ONLY on verified success; delete on any failure
        tmp_dest = (base_cache / f".tmp_{key_hash}_{os.getpid()}_{uuid.uuid4().hex[:6]}").resolve()
        if not tmp_dest.is_relative_to(base_cache):
            raise ValueError("Resolved temporary clone path escaped cache root.")

        def _run_clone(branch_ref: Optional[str]) -> subprocess.CompletedProcess[str]:
            cmd = ["git", "clone", "--depth", "8", "--single-branch"]
            if branch_ref:
                cmd.extend(["--branch", branch_ref])
            cmd.extend(["--", clone_url, str(tmp_dest)])
            return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=git_env, check=False)

        try:
            try:
                proc = _run_clone(resolved_ref)
            except subprocess.TimeoutExpired as exc:
                raise ValueError(f"Timed out cloning {display_slug} after {int(timeout_s)}s.") from exc
            except OSError as exc:
                raise ValueError(f"git is required to clone repository URLs: {exc}") from exc

            # If an inferred /blob/ or /tree/ ref was not found, retry default branch once when ref wasn't explicit
            if proc.returncode != 0 and resolved_ref and ref is None:
                shutil.rmtree(tmp_dest, ignore_errors=True)
                try:
                    proc = _run_clone(None)
                    if proc.returncode == 0:
                        resolved_ref = None
                except subprocess.TimeoutExpired as exc:
                    raise ValueError(f"Timed out cloning {display_slug} after {int(timeout_s)}s.") from exc

            if proc.returncode != 0:
                err_tail = (proc.stderr or proc.stdout or "git clone failed").strip().splitlines()
                short_err = err_tail[-1][:220] if err_tail else "git clone failed"
                raise ValueError(f"Could not clone {display_slug}: {short_err}")

            if not _is_valid_git_checkout(tmp_dest, git_env):
                raise ValueError(f"Cloned {display_slug} but checkout is empty (0 files).")

            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            os.replace(tmp_dest, dest)
        except Exception:
            shutil.rmtree(tmp_dest, ignore_errors=True)
            raise

    return dest, {
        "source_type": "remote_url",
        "repo_url": clone_url,
        "repo_slug": display_slug,
        "ref": resolved_ref,
        "cached": reused_cache,
    }


def _is_blocked_browse_dir(path: Path) -> bool:
    for blocked in _BLOCKED_SYSTEM_ROOTS:
        bp = Path(blocked)
        if bp.exists():
            br = bp.resolve()
            if path == br or path.is_relative_to(br):
                return True
    home = Path.home().resolve()
    for sub in _BLOCKED_HOME_SUBDIRS:
        sp = (home / sub).resolve()
        if path == sp or path.is_relative_to(sp):
            return True
    return False


def browse_local_directory(raw_path: Optional[str | Path] = None, *, max_entries: int = 120) -> Dict[str, Any]:
    """Safely browse local subdirectories & detect git repos for the GUI folder picker."""
    target_raw = str(raw_path).strip() if raw_path is not None else ""
    current = Path(target_raw).expanduser().resolve() if target_raw else Path.cwd().resolve()
    if not current.exists() or not current.is_dir():
        raise ValueError(f"Directory does not exist: {current}")
    if _is_blocked_browse_dir(current):
        raise ValueError(f"Refusing to browse protected directory: {current}")

    home = Path.home().resolve()
    is_fs_root = current == Path(current.anchor)
    can_scan = not is_fs_root and current != home

    dirs: List[Dict[str, Any]] = []
    try:
        for entry in current.iterdir():
            if not entry.is_dir() or entry.is_symlink():
                continue
            name = entry.name
            if name.startswith(".") or name.lower() in SKIP_DIR_NAMES:
                continue
            resolved = entry.resolve()
            if _is_blocked_browse_dir(resolved):
                continue
            is_git = (resolved / ".git").exists()
            dirs.append(
                {
                    "name": name,
                    "path": str(resolved),
                    "is_git_repo": is_git,
                }
            )
    except OSError as exc:
        raise ValueError(f"Cannot list directory {current}: {exc}") from exc

    dirs.sort(key=lambda d: (not d["is_git_repo"], d["name"].lower()))
    dirs = dirs[:max_entries]

    parent_path: Optional[str] = None
    if not is_fs_root:
        cand_parent = current.parent.resolve()
        if not _is_blocked_browse_dir(cand_parent):
            parent_path = str(cand_parent)

    sibling_repos: List[Dict[str, Any]] = []
    if parent_path and not is_fs_root:
        p_dir = Path(parent_path)
        if p_dir != Path(p_dir.anchor):
            try:
                for entry in p_dir.iterdir():
                    if not entry.is_dir() or entry.is_symlink() or entry.name.startswith("."):
                        continue
                    res = entry.resolve()
                    if res == current or _is_blocked_browse_dir(res):
                        continue
                    if (res / ".git").exists():
                        sibling_repos.append({"name": entry.name, "path": str(res)})
            except OSError:
                sibling_repos = []
            sibling_repos.sort(key=lambda d: d["name"].lower())
            sibling_repos = sibling_repos[:16]

    return {
        "current": str(current),
        "name": current.name or str(current),
        "parent": parent_path,
        "can_scan": can_scan,
        "is_git_repo": (current / ".git").exists(),
        "dirs": dirs,
        "sibling_repos": sibling_repos,
    }


_BOILERPLATE_PROMPT_PREFIXES: Tuple[str, ...] = (
    "# agents.md",
    "<environment_context>",
    "<instructions>",
    "<system-reminder>",
    "<permissions",
    "<turn_aborted>",
    "<user_instructions>",
    "contents of /",
    "contents of ~",
)


def _is_boilerplate_session_prompt(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low:
        return True
    if any(low.startswith(pref) for pref in _BOILERPLATE_PROMPT_PREFIXES):
        return True
    if "agents.md instructions" in low[:80]:
        return True
    return False


def _extract_quick_session_preview(jsonl_path: Path, source: str) -> str:
    """Fast header-only preview extraction skipping AGENTS.md/environment boilerplate to show the first real prompt (QA-78)."""
    fallback = ""
    try:
        with jsonl_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for _ in range(160):
                line = fh.readline()
                if not line:
                    break
                texts_found: List[str] = []
                if source == "claude_code":
                    if '"type":"user"' not in line and '"type": "user"' not in line:
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("isMeta") or ev.get("isSidechain"):
                        continue
                    msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
                    c = msg.get("content")
                    if isinstance(c, str) and c.strip():
                        texts_found.append(c.strip())
                    elif isinstance(c, list):
                        for blk in c:
                            if isinstance(blk, dict) and blk.get("type") == "text" and blk.get("text"):
                                texts_found.append(str(blk["text"]).strip())
                else:
                    if '"response_item"' not in line or '"user"' not in line:
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
                    if payload.get("type") == "message" and str(payload.get("role") or "").lower() == "user":
                        c = payload.get("content")
                        if isinstance(c, str) and c.strip():
                            texts_found.append(c.strip())
                        elif isinstance(c, list):
                            for blk in c:
                                if isinstance(blk, dict) and blk.get("text"):
                                    texts_found.append(str(blk["text"]).strip())

                for txt in texts_found:
                    clean = re.sub(r"\s+", " ", txt).strip()
                    if not clean:
                        continue
                    if not fallback:
                        fallback = clean[:140]
                    if not _is_boilerplate_session_prompt(clean):
                        return clean[:140]
    except OSError:
        return fallback
    return fallback


def discover_recent_agent_sessions(
    *,
    limit: int = 8,
    claude_projects_dir: Optional[Path] = None,
    codex_sessions_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Fast discovery of the most recent local Claude Code & Codex sessions across all projects (QA-78)."""
    candidates: List[Tuple[float, str, Path]] = []

    cc_root = (
        Path(claude_projects_dir).expanduser().resolve()
        if claude_projects_dir is not None
        else _default_claude_projects_dir()
    )
    if cc_root.is_dir():
        try:
            for proj in cc_root.iterdir():
                if not proj.is_dir() or proj.is_symlink():
                    continue
                try:
                    for jp in proj.glob("*.jsonl"):
                        if jp.is_file() and not jp.is_symlink():
                            st = jp.stat()
                            if 128 <= st.st_size <= _MAX_SESSION_DISCOVERY_BYTES:
                                candidates.append((st.st_mtime, "claude_code", jp.resolve()))
                except OSError:
                    continue
        except OSError:
            pass

    codex_root = (
        Path(codex_sessions_dir).expanduser().resolve()
        if codex_sessions_dir is not None
        else _default_codex_sessions_dir()
    )
    if codex_root.is_dir():
        try:
            for jp in codex_root.rglob("*.jsonl"):
                if jp.is_file() and not jp.is_symlink():
                    try:
                        st = jp.stat()
                        if 128 <= st.st_size <= _MAX_SESSION_DISCOVERY_BYTES:
                            candidates.append((st.st_mtime, "codex", jp.resolve()))
                    except OSError:
                        continue
        except OSError:
            pass

    candidates.sort(key=lambda item: item[0], reverse=True)
    sessions: List[Dict[str, Any]] = []

    for mtime, source, jp in candidates[: max(limit * 3, 24)]:
        if len(sessions) >= limit:
            break
        cwd_path = _extract_claude_session_cwd(jp) if source == "claude_code" else _extract_codex_rollout_cwd(jp)
        preview = _extract_quick_session_preview(jp, source)
        if not preview and cwd_path is None:
            continue
        project_name = cwd_path.name if cwd_path else jp.parent.name
        if source == "claude_code":
            rel_display = f"~/.claude/projects/{jp.parent.name}/{jp.name}"
        else:
            try:
                rel_display = f"~/.codex/sessions/{jp.relative_to(codex_root).as_posix()}"
            except ValueError:
                rel_display = jp.name
        try:
            size_bytes = jp.stat().st_size
        except OSError:
            size_bytes = 0
        sessions.append(
            {
                "id": _short_id("sess", f"{source}:{jp}"),
                "source": source,
                "project_name": project_name,
                "cwd": str(cwd_path) if cwd_path else "",
                "rel_path": rel_display,
                "path": str(jp),
                "size_bytes": size_bytes,
                "modified_at": datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(),
                "preview": preview or f"{source} session ({jp.name})",
            }
        )

    return sessions


def validate_repo_root(raw_path: str | Path) -> Path:
    """Resolve and validate a local repository root, blocking sensitive system/credential roots."""
    if raw_path is None or not str(raw_path).strip():
        raise ValueError("Repository path must not be empty.")
    resolved = Path(str(raw_path).strip()).expanduser().resolve()
    if not resolved.exists():
        raise ValueError(f"Path does not exist: {resolved}")
    if not resolved.is_dir():
        raise ValueError(f"Path is not a directory: {resolved}")
    if resolved == Path(resolved.anchor):
        raise ValueError("Refusing to scan the filesystem root directory.")
    home = Path.home().resolve()
    if resolved == home:
        raise ValueError("Refusing to scan the entire home directory; point QuantServe at a specific repository directory.")
    for blocked in _BLOCKED_SYSTEM_ROOTS:
        b_path = Path(blocked)
        if b_path.exists():
            b_res = b_path.resolve()
            if resolved == b_res or resolved.is_relative_to(b_res):
                raise ValueError(f"Refusing to scan protected system directory: {resolved}")
    for sub in _BLOCKED_HOME_SUBDIRS:
        sub_path = (home / sub).resolve()
        if resolved == sub_path or resolved.is_relative_to(sub_path):
            raise ValueError(f"Refusing to scan protected credential directory: {resolved}")
    return resolved


def is_sensitive_or_excluded_file(path: Path) -> bool:
    """Return True if a file is a secret, env file, lockfile, database, or binary asset."""
    name_low = path.name.lower()
    if name_low == ".env" or name_low.startswith(".env.") or name_low.endswith(".env"):
        return True
    if name_low in _LOCKFILE_NAMES:
        return True
    if name_low.endswith(".min.js") or name_low.endswith(".min.css") or name_low.endswith(".bundle.js"):
        return True
    if any(tok in name_low for tok in _SENSITIVE_NAME_TOKENS):
        return True
    suffix = path.suffix.lower()
    if suffix in _EXCLUDED_EXTENSIONS:
        return True
    for part in path.parts[:-1]:
        if part.lower() in SKIP_DIR_NAMES:
            return True
    return False


def _load_gitignore_patterns(repo_root: Path) -> List[str]:
    gi = repo_root / ".gitignore"
    if not gi.is_file():
        return []
    patterns: List[str] = []
    try:
        for raw_line in gi.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue
            patterns.append(line.rstrip("/"))
    except OSError:
        return []
    return patterns


def _matches_gitignore(rel_posix: str, patterns: Sequence[str]) -> bool:
    if not patterns:
        return False
    parts = rel_posix.split("/")
    for pat in patterns:
        p = pat.lstrip("/")
        if "/" in p:
            if fnmatch.fnmatch(rel_posix, p) or fnmatch.fnmatch(rel_posix, f"{p}/*"):
                return True
        else:
            if any(fnmatch.fnmatch(part, p) for part in parts):
                return True
    return False


def collect_repo_files(repo_root: Path, max_walk_files: int = 8000) -> List[Path]:
    """List candidate files under `repo_root`, respecting `.gitignore` and security exclusions."""
    files: List[Path] = []
    used_git = False

    if (repo_root / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_root), "ls-files", "-co", "--exclude-standard", "-z"],
                capture_output=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                used_git = True
                for raw_rel in proc.stdout.split(b"\x00"):
                    if not raw_rel:
                        continue
                    rel_str = raw_rel.decode("utf-8", errors="ignore")
                    cand = (repo_root / rel_str)
                    try:
                        if cand.is_symlink():
                            continue
                        resolved = cand.resolve()
                        if not resolved.is_relative_to(repo_root) or not resolved.is_file():
                            continue
                    except OSError:
                        continue
                    rel_path = resolved.relative_to(repo_root)
                    if is_sensitive_or_excluded_file(rel_path):
                        continue
                    files.append(resolved)
                    if len(files) >= max_walk_files:
                        break
        except (OSError, subprocess.SubprocessError):
            used_git = False

    if not used_git:
        gi_patterns = _load_gitignore_patterns(repo_root)
        for root_str, dirnames, filenames in os.walk(repo_root, followlinks=False):
            root_path = Path(root_str)
            rel_dir = root_path.relative_to(repo_root)
            kept_dirs: List[str] = []
            for d in dirnames:
                if d.lower() in SKIP_DIR_NAMES:
                    continue
                d_rel = (rel_dir / d).as_posix() if str(rel_dir) != "." else d
                if _matches_gitignore(d_rel, gi_patterns):
                    continue
                kept_dirs.append(d)
            dirnames[:] = sorted(kept_dirs)
            for fname in sorted(filenames):
                full = root_path / fname
                try:
                    if full.is_symlink():
                        continue
                    resolved = full.resolve()
                    if not resolved.is_relative_to(repo_root) or not resolved.is_file():
                        continue
                except OSError:
                    continue
                rel_path = resolved.relative_to(repo_root)
                if is_sensitive_or_excluded_file(rel_path):
                    continue
                if _matches_gitignore(rel_path.as_posix(), gi_patterns):
                    continue
                files.append(resolved)
                if len(files) >= max_walk_files:
                    break
            if len(files) >= max_walk_files:
                break

    return files


def _encode_claude_project_slug(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9-]", "-", str(path.resolve()))


def _extract_claude_session_cwd(jsonl_path: Path) -> Optional[Path]:
    """Read the first few lines of a Claude Code session JSONL to inspect its `cwd`."""
    try:
        with jsonl_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for _ in range(25):
                line = fh.readline()
                if not line:
                    break
                if '"cwd"' not in line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and isinstance(obj.get("cwd"), str) and obj["cwd"].strip():
                    return Path(obj["cwd"].strip()).expanduser().resolve()
    except OSError:
        return None
    return None


def _extract_codex_rollout_cwd(jsonl_path: Path) -> Optional[Path]:
    """Read the header lines of a Codex rollout JSONL to extract `session_meta.payload.cwd`."""
    try:
        with jsonl_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for _ in range(8):
                line = fh.readline()
                if not line:
                    break
                if "session_meta" not in line and '"cwd"' not in line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}
                raw_cwd = payload.get("cwd") or obj.get("cwd")
                if isinstance(raw_cwd, str) and raw_cwd.strip():
                    return Path(raw_cwd.strip()).expanduser().resolve()
    except OSError:
        return None
    return None


def _summarize_parsed_trace(
    *,
    path: Path,
    rel_path: str,
    source: str,
    fmt: str,
    rows: List[Dict[str, Any]],
) -> DiscoveredTrace:
    in_tok = 0
    out_tok = 0
    models_set = set()
    has_tools = False
    preview = ""

    for r in rows:
        p_t = int(r.get("primary_prompt_tokens") or 0)
        c_t = int(r.get("primary_completion_tokens") or 0)
        if p_t <= 0:
            p_t = _estimate_messages_tokens(r.get("messages") or [], r.get("tools"))
        if c_t <= 0:
            c_t = _estimate_tokens(str(r.get("expected_content") or ""))
            if r.get("expected_tool_calls"):
                c_t += _estimate_tokens(json.dumps(r["expected_tool_calls"], ensure_ascii=False))
        in_tok += p_t
        out_tok += c_t
        if r.get("tools") or r.get("expected_tool_calls"):
            has_tools = True
        pm = str(r.get("primary_model") or "").strip()
        if pm and pm != "uploaded-baseline":
            models_set.add(pm)
        if not preview:
            for m in r.get("messages") or []:
                if isinstance(m, dict) and str(m.get("role") or "").lower() == "user":
                    c = m.get("content")
                    if isinstance(c, str) and c.strip():
                        preview = re.sub(r"\s+", " ", c.strip())[:140]
                        break

    try:
        size_bytes = path.stat().st_size
    except OSError:
        size_bytes = 0

    return DiscoveredTrace(
        id=_short_id("tr", f"{source}:{path}"),
        path=str(path),
        rel_path=rel_path,
        source=source,
        format=fmt,
        row_count=len(rows),
        size_bytes=size_bytes,
        estimated_prompt_tokens=in_tok,
        estimated_completion_tokens=out_tok,
        has_tools=has_tools,
        models=sorted(models_set),
        preview=preview,
        modified_at=_iso_mtime(path),
    )


def _looks_like_trace_file(path: Path) -> bool:
    """Fast structural pre-filter to skip non-LLM JSON/CSV files before full parsing."""
    name_low = path.name.lower()
    if name_low in _NON_TRACE_JSON_NAMES or name_low.endswith(".schema.json"):
        return False
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size < 24 or size > 25 * 1024 * 1024:
        return False
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            head = fh.read(65536)
    except OSError:
        return False
    if not head.strip():
        return False
    if path.suffix.lower() == ".csv":
        first_line = head.splitlines()[0].lower() if head.splitlines() else ""
        has_prompt = any(k in first_line for k in ("prompt", "input", "user"))
        has_resp = any(k in first_line for k in ("response", "expected_content", "output", "primary_output"))
        return has_prompt and has_resp
    return any(hint in head for hint in _TRACE_JSON_HINTS)


def discover_repo_traces(
    repo_root: Path,
    *,
    repo_files: Optional[List[Path]] = None,
    include_agent_sessions: bool = True,
    max_trace_files: int = 50,
    claude_projects_dir: Optional[Path] = None,
    codex_sessions_dir: Optional[Path] = None,
) -> List[DiscoveredTrace]:
    """Mode 1: Auto-discover valid LLM traces/evals in `repo_root` plus matching Claude Code & Codex sessions."""
    discovered: List[DiscoveredTrace] = []
    seen_paths: set[str] = set()

    # 1. In-repo LLM trace & eval files (.jsonl, .json, .csv)
    files = repo_files if repo_files is not None else collect_repo_files(repo_root)
    candidate_traces = [p for p in files if p.suffix.lower() in {".jsonl", ".json", ".csv"}]
    # Sort newest first so recent traces show up first
    candidate_traces.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)

    for fpath in candidate_traces:
        if len(discovered) >= max_trace_files:
            break
        if not _looks_like_trace_file(fpath):
            continue
        try:
            raw_text = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rows, _warnings = parse_uploaded_logs_universal(raw_text, filename=fpath.name)
        if not rows:
            continue
        seen_paths.add(str(fpath))
        rel = fpath.relative_to(repo_root).as_posix()
        fmt = fpath.suffix.lower().lstrip(".")
        discovered.append(
            _summarize_parsed_trace(
                path=fpath,
                rel_path=rel,
                source="repo_trace",
                fmt=fmt,
                rows=rows,
            )
        )

    if not include_agent_sessions or len(discovered) >= max_trace_files:
        return discovered

    # 2. Matching Claude Code sessions (CLAUDE_CONFIG_DIR/projects or ~/.claude/projects)
    cc_root = (
        Path(claude_projects_dir).expanduser().resolve()
        if claude_projects_dir is not None
        else _default_claude_projects_dir()
    )
    if cc_root.is_dir():
        target_slug = _encode_claude_project_slug(repo_root)
        target_slug_low = target_slug.lower()
        matching_dirs: List[Path] = []
        try:
            for entry in cc_root.iterdir():
                if not entry.is_dir():
                    continue
                ename_low = entry.name.lower()
                if ename_low == target_slug_low or ename_low.startswith(target_slug_low + "-"):
                    matching_dirs.append(entry)
        except OSError:
            matching_dirs = []

        cc_files: List[Path] = []
        for mdir in matching_dirs:
            try:
                for jp in mdir.glob("*.jsonl"):
                    if jp.is_file() and not jp.is_symlink():
                        cc_files.append(jp.resolve())
            except OSError:
                continue
        cc_files.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)

        for jp in cc_files[:20]:
            if len(discovered) >= max_trace_files:
                break
            if str(jp) in seen_paths:
                continue
            try:
                if jp.stat().st_size > _MAX_SESSION_DISCOVERY_BYTES:
                    continue
            except OSError:
                continue
            sess_cwd = _extract_claude_session_cwd(jp)
            if sess_cwd is not None and not (sess_cwd == repo_root or sess_cwd.is_relative_to(repo_root)):
                continue
            try:
                raw_text = jp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rows, _warnings = parse_uploaded_logs_universal(raw_text, filename=jp.name)
            if not rows:
                continue
            seen_paths.add(str(jp))
            rel_display = f"~/.claude/projects/{jp.parent.name}/{jp.name}"
            discovered.append(
                _summarize_parsed_trace(
                    path=jp,
                    rel_path=rel_display,
                    source="claude_code",
                    fmt="claude_code",
                    rows=rows,
                )
            )

    # 3. Matching OpenAI Codex rollouts (CODEX_HOME/sessions or ~/.codex/sessions)
    codex_root = (
        Path(codex_sessions_dir).expanduser().resolve()
        if codex_sessions_dir is not None
        else _default_codex_sessions_dir()
    )
    if codex_root.is_dir() and len(discovered) < max_trace_files:
        codex_files: List[Path] = []
        try:
            for jp in codex_root.rglob("*.jsonl"):
                if jp.is_file() and not jp.is_symlink():
                    codex_files.append(jp.resolve())
        except OSError:
            codex_files = []
        codex_files.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)

        matched_codex = 0
        for jp in codex_files[:400]:
            if len(discovered) >= max_trace_files or matched_codex >= 20:
                break
            if str(jp) in seen_paths:
                continue
            try:
                if jp.stat().st_size > _MAX_SESSION_DISCOVERY_BYTES:
                    continue
            except OSError:
                continue
            sess_cwd = _extract_codex_rollout_cwd(jp)
            if sess_cwd is None or not (sess_cwd == repo_root or sess_cwd.is_relative_to(repo_root)):
                continue
            try:
                raw_text = jp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rows, _warnings = parse_uploaded_logs_universal(raw_text, filename=jp.name)
            if not rows:
                continue
            seen_paths.add(str(jp))
            matched_codex += 1
            try:
                rel_codex = jp.relative_to(codex_root).as_posix()
            except ValueError:
                rel_codex = jp.name
            discovered.append(
                _summarize_parsed_trace(
                    path=jp,
                    rel_path=f"~/.codex/sessions/{rel_codex}",
                    source="codex",
                    fmt="codex",
                    rows=rows,
                )
            )

    return discovered


def _detect_language(path: Path) -> str:
    ext = path.suffix.lower()
    mapping = {
        ".py": "python",
        ".ts": "typescript",
        ".tsx": "tsx",
        ".js": "javascript",
        ".jsx": "jsx",
        ".mjs": "javascript",
        ".cjs": "javascript",
        ".go": "go",
        ".rs": "rust",
        ".java": "java",
        ".kt": "kotlin",
        ".rb": "ruby",
        ".cs": "csharp",
        ".cpp": "cpp",
        ".cc": "cpp",
        ".cxx": "cpp",
        ".c": "c",
        ".h": "c",
        ".hpp": "cpp",
        ".php": "php",
        ".swift": "swift",
        ".scala": "scala",
        ".ex": "elixir",
        ".exs": "elixir",
        ".json": "json",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".toml": "toml",
        ".xml": "xml",
        ".sql": "sql",
        ".graphql": "graphql",
        ".gql": "graphql",
        ".proto": "protobuf",
        ".prisma": "prisma",
    }
    if ext in mapping:
        return mapping[ext]
    n_low = path.name.lower()
    if n_low.startswith("dockerfile"):
        return "dockerfile"
    if n_low == "makefile":
        return "makefile"
    return "text"


def _is_test_path(rel_posix: str) -> bool:
    low = rel_posix.lower()
    parts = low.split("/")
    fname = parts[-1]
    if any(p in {"test", "tests", "__tests__", "spec", "specs", "fixtures", "mocks"} for p in parts[:-1]):
        return True
    return (
        fname.startswith("test_")
        or fname.endswith("_test.py")
        or fname.endswith("_test.go")
        or ".test." in fname
        or ".spec." in fname
    )


def _score_source_file(rel_posix: str, size_bytes: int, line_count: int) -> int:
    score = 0
    low = rel_posix.lower()
    if _is_test_path(rel_posix):
        score -= 45
    for token, pts in _HIGH_SIGNAL_PATH_TOKENS:
        if token in low:
            score += pts
    # Sweet spot for full-scale substantial source modules: 2 KB - 28 KB, 60 - 700 lines
    if 2000 <= size_bytes <= 28000:
        score += 20
    elif size_bytes > 28000:
        score += 12
    elif size_bytes >= 1200:
        score += 8
    if 60 <= line_count <= 700:
        score += 12
    # Slightly prefer shallower core package modules over deeply nested helpers
    depth = rel_posix.count("/")
    score -= min(12, max(0, depth - 2) * 3)
    return score


def _collect_git_diff_artifacts(
    repo_root: Path,
    *,
    max_commits: int = 6,
    max_chars_per_diff: int = 6500,
) -> List[DiscoveredArtifact]:
    """Extract real recent multi-file git commit diffs from `repo_root`."""
    if max_commits <= 0 or not (repo_root / ".git").exists():
        return []
    artifacts: List[DiscoveredArtifact] = []
    try:
        log_proc = subprocess.run(
            [
                "git",
                "-C",
                str(repo_root),
                "log",
                f"-n{max(max_commits * 3, 12)}",
                "--no-merges",
                "--format=%H\t%s\t%aI",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if log_proc.returncode != 0 or not log_proc.stdout.strip():
        return []

    for line in log_proc.stdout.splitlines():
        if len(artifacts) >= max_commits:
            break
        parts = line.split("\t", 2)
        if len(parts) < 2:
            continue
        sha = parts[0].strip()
        subject = parts[1].strip()
        authored_at = parts[2].strip() if len(parts) > 2 else ""
        if not sha:
            continue
        try:
            diff_proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo_root),
                    "show",
                    "--no-color",
                    "--stat",
                    "-p",
                    sha,
                    "--",
                    ".",
                    ":(exclude)*.lock",
                    ":(exclude)*package-lock.json",
                    ":(exclude)*.png",
                    ":(exclude)*.jpg",
                    ":(exclude)*.jpeg",
                    ":(exclude)*.svg",
                    ":(exclude)*.min.js",
                ],
                capture_output=True,
                text=True,
                errors="ignore",
                timeout=5.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if diff_proc.returncode != 0:
            continue
        raw_diff = (diff_proc.stdout or "").strip()
        if len(raw_diff) < 350:
            continue
        content, truncated = _truncate_at_line_boundary(raw_diff, max_chars_per_diff)
        short_sha = sha[:8]
        rel = f"git://{short_sha}"
        artifacts.append(
            DiscoveredArtifact(
                id=_short_id("art", f"git:{sha}"),
                category="git_diff",
                rel_path=rel,
                path=str(repo_root),
                size_bytes=len(raw_diff.encode("utf-8", errors="ignore")),
                line_count=raw_diff.count("\n") + 1,
                char_count=len(content),
                truncated=truncated,
                language="diff",
                content=content,
                title=f"Commit {short_sha}: {subject[:72]}",
                metadata={"sha": sha, "short_sha": short_sha, "subject": subject, "authored_at": authored_at},
            )
        )
    return artifacts


def discover_repo_artifacts(
    repo_root: Path,
    *,
    repo_files: Optional[List[Path]] = None,
    trace_paths: Optional[Iterable[str]] = None,
    max_files: int = 24,
    max_git_commits: int = 6,
    max_chars_per_file: int = 7500,
) -> List[DiscoveredArtifact]:
    """Mode 2: Fetch ALL relevant substantial full-size codebase files (schemas, manifests, diffs, code, configs)."""
    files = repo_files if repo_files is not None else collect_repo_files(repo_root)
    trace_set = {str(Path(p).resolve()) for p in (trace_paths or ())}

    schemas: List[Tuple[int, Path, str]] = []
    manifests: List[Tuple[int, Path, str]] = []
    data_configs: List[Tuple[int, Path, str]] = []
    sources: List[Tuple[int, Path, str, int, int]] = []

    for fpath in files:
        if str(fpath) in trace_set:
            continue
        try:
            size_bytes = fpath.stat().st_size
        except OSError:
            continue
        if size_bytes <= 0 or size_bytes > 2 * 1024 * 1024:
            continue

        rel_posix = fpath.relative_to(repo_root).as_posix()
        name_low = fpath.name.lower()
        suffix = fpath.suffix.lower()

        # 1. OpenAPI / JSON Schema / GraphQL / Proto / SQL DDL
        is_schema = (
            name_low in _SCHEMA_FILENAMES
            or name_low.endswith(".schema.json")
            or suffix in _SCHEMA_EXTENSIONS
        )
        if not is_schema and suffix in {".json", ".yaml", ".yml"} and size_bytes >= 250:
            try:
                head = fpath.read_text(encoding="utf-8", errors="ignore")[:2048]
            except OSError:
                head = ""
            if any(k in head for k in ('"$schema"', '"openapi"', '"swagger"', "openapi:", "swagger:")):
                is_schema = True

        if is_schema and size_bytes >= 180:
            schemas.append((size_bytes, fpath, rel_posix))
            continue

        # 2. Manifests, build files, Docker, GitHub Actions CI workflows
        is_ci_workflow = (
            rel_posix.startswith(".github/workflows/") and suffix in {".yml", ".yaml"}
        ) or rel_posix in {".gitlab-ci.yml", "azure-pipelines.yml", ".circleci/config.yml"}
        is_manifest = (
            name_low in _MANIFEST_FILENAMES
            or name_low.startswith("dockerfile")
            or is_ci_workflow
        )
        if is_manifest and size_bytes >= 160:
            # Prioritize top-level manifests & CI workflows
            priority = 100 - min(40, rel_posix.count("/") * 15) + min(25, size_bytes // 400)
            manifests.append((priority, fpath, rel_posix))
            continue

        # 3. Substantial structured JSON/YAML/TOML project configs & data files
        if suffix in _DATA_CONFIG_EXTENSIONS and size_bytes >= 250:
            priority = 50 - min(25, rel_posix.count("/") * 8) + min(25, size_bytes // 500)
            if _is_test_path(rel_posix):
                priority -= 20
            data_configs.append((priority, fpath, rel_posix))
            continue

        # 4. Substantial source code modules (>= 1.2 KB and >= 40 lines)
        if suffix in _SOURCE_EXTENSIONS and size_bytes >= 1200:
            try:
                raw = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            line_count = raw.count("\n") + 1
            if line_count < 40:
                continue
            score = _score_source_file(rel_posix, size_bytes, line_count)
            sources.append((score, fpath, rel_posix, size_bytes, line_count))

    artifacts: List[DiscoveredArtifact] = []
    remaining_file_budget = max(1, int(max_files))

    def _add_file_artifact(category: str, fpath: Path, rel_posix: str) -> None:
        nonlocal remaining_file_budget
        if remaining_file_budget <= 0:
            return
        try:
            raw = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return
        if not raw.strip():
            return
        content, truncated = _truncate_at_line_boundary(raw, max_chars_per_file)
        line_count = raw.count("\n") + 1
        try:
            size_bytes = fpath.stat().st_size
        except OSError:
            size_bytes = len(raw.encode("utf-8", errors="ignore"))
        symbols = _SYMBOL_RE.findall(raw)[:12] if category == "source" else []
        artifacts.append(
            DiscoveredArtifact(
                id=_short_id("art", f"{category}:{rel_posix}"),
                category=category,
                rel_path=rel_posix,
                path=str(fpath),
                size_bytes=size_bytes,
                line_count=line_count,
                char_count=len(content),
                truncated=truncated,
                language=_detect_language(fpath),
                content=content,
                title=rel_posix,
                metadata={"symbols": symbols} if symbols else {},
            )
        )
        remaining_file_budget -= 1

    # Allocate balanced quotas while never dropping schemas or manifests
    schemas.sort(key=lambda item: item[0], reverse=True)
    for _sz, fpath, rel in schemas[: min(8, remaining_file_budget)]:
        _add_file_artifact("schema", fpath, rel)

    manifests.sort(key=lambda item: item[0], reverse=True)
    for _prio, fpath, rel in manifests[: min(8, remaining_file_budget)]:
        _add_file_artifact("manifest", fpath, rel)

    data_configs.sort(key=lambda item: item[0], reverse=True)
    for _prio, fpath, rel in data_configs[: min(5, remaining_file_budget)]:
        _add_file_artifact("data_json", fpath, rel)

    # Pick diverse high-signal source modules across directories
    sources.sort(key=lambda item: item[0], reverse=True)
    per_dir_count: Dict[str, int] = {}
    deferred_sources: List[Tuple[int, Path, str, int, int]] = []
    for item in sources:
        if remaining_file_budget <= 0:
            break
        _score, fpath, rel, _sz, _lc = item
        parent_dir = str(Path(rel).parent)
        if per_dir_count.get(parent_dir, 0) >= 3:
            deferred_sources.append(item)
            continue
        _add_file_artifact("source", fpath, rel)
        per_dir_count[parent_dir] = per_dir_count.get(parent_dir, 0) + 1

    for _score, fpath, rel, _sz, _lc in deferred_sources:
        if remaining_file_budget <= 0:
            break
        _add_file_artifact("source", fpath, rel)

    # 5. Recent multi-file git commit diffs (added alongside repo files)
    artifacts.extend(
        _collect_git_diff_artifacts(
            repo_root,
            max_commits=max_git_commits,
            max_chars_per_diff=min(max_chars_per_file, 6500),
        )
    )

    return artifacts


def build_benchmark_tasks_from_artifacts(
    repo_root: Path,
    artifacts: Sequence[DiscoveredArtifact],
    *,
    include_agent_tasks: bool = True,
    max_agent_tasks: int = 3,
    max_commit_msg_tasks: int = 2,
) -> List[SynthesizedBenchmarkTask]:
    """Synthesize full-depth structured-output & coding-agent benchmark tasks from real codebase artifacts."""
    repo_name = repo_root.name or "repository"
    tasks: List[SynthesizedBenchmarkTask] = []
    agent_tasks_added = 0
    commit_msg_added = 0

    for art in artifacts:
        if art.category == "schema":
            sys_prompt = (
                "Schema Contract Audit. You are a principal API and data-schema architect performing a thorough contract audit. "
                "Return ONLY a valid raw JSON object (no markdown fences) with keys: "
                "`schema_format`, `summary`, `entities` (array of {name, kind, required_fields, constraints}), "
                "`validation_rules` (array of strings), `breaking_change_risks` (array of {severity, field, issue, recommendation}), "
                "`security_checks` (array of strings), `example_test_cases` (array of {name, valid, payload_summary})."
            )
            user_prompt = (
                f"Repository: {repo_name}\n"
                f"File: {art.rel_path} ({art.size_bytes} bytes, {art.line_count} lines)\n\n"
                f"Analyze the complete schema/contract specification below and produce the full structured audit JSON:\n\n"
                f"```{art.language}\n{art.content}\n```"
            )
            messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
            extra = {"response_format": {"type": "json_object"}, "max_tokens": 2400}
            wf = fingerprint_workflow(messages, tools=None, extra_params=extra)
            tasks.append(
                SynthesizedBenchmarkTask(
                    id=_short_id("task", f"schema:{art.id}"),
                    artifact_id=art.id,
                    category="schema_audit",
                    title=f"Schema Audit · {art.rel_path}",
                    rel_path=art.rel_path,
                    size_bytes=art.size_bytes,
                    char_count=art.char_count,
                    workflow_id=wf.workflow_id,
                    workflow_name=wf.name,
                    messages=messages,
                    extra_params=extra,
                    estimated_prompt_tokens=_estimate_messages_tokens(messages),
                    estimated_completion_tokens=1100,
                    max_tokens=2400,
                )
            )

        elif art.category == "manifest":
            sys_prompt = (
                "Manifest & CI Security Audit. You are a staff build-systems and CI security engineer auditing a repository manifest or workflow. "
                "Return ONLY a valid raw JSON object (no markdown fences) with keys: "
                "`artifact_type`, `project_name`, `build_or_runtime`, `entrypoints` (array of strings), "
                "`dependencies` (array of {name, version_spec, scope}), `ci_or_automation_jobs` (array of {name, trigger, risks}), "
                "`security_findings` (array of {severity, title, evidence, remediation}), `upgrade_priorities` (array of strings)."
            )
            user_prompt = (
                f"Repository: {repo_name}\n"
                f"File: {art.rel_path} ({art.size_bytes} bytes, {art.line_count} lines)\n\n"
                f"Extract the full structured build, dependency, and security audit JSON from this file:\n\n"
                f"```{art.language}\n{art.content}\n```"
            )
            messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
            extra = {"response_format": {"type": "json_object"}, "max_tokens": 2800}
            wf = fingerprint_workflow(messages, tools=None, extra_params=extra)
            tasks.append(
                SynthesizedBenchmarkTask(
                    id=_short_id("task", f"manifest:{art.id}"),
                    artifact_id=art.id,
                    category="manifest_audit",
                    title=f"Manifest & CI Audit · {art.rel_path}",
                    rel_path=art.rel_path,
                    size_bytes=art.size_bytes,
                    char_count=art.char_count,
                    workflow_id=wf.workflow_id,
                    workflow_name=wf.name,
                    messages=messages,
                    extra_params=extra,
                    estimated_prompt_tokens=_estimate_messages_tokens(messages),
                    estimated_completion_tokens=1300,
                    max_tokens=2800,
                )
            )

        elif art.category == "data_json":
            sys_prompt = (
                "Config & Data Audit. You are a senior systems engineer auditing a structured configuration or data specification file. "
                "Return ONLY a valid raw JSON object (no markdown fences) with keys: "
                "`config_purpose`, `top_level_sections` (array of {key, value_type, summary}), "
                "`invariants_and_defaults` (array of strings), `misconfiguration_risks` (array of {severity, path, issue, fix}), "
                "`recommended_schema_checks` (array of strings)."
            )
            user_prompt = (
                f"Repository: {repo_name}\n"
                f"File: {art.rel_path} ({art.size_bytes} bytes, {art.line_count} lines)\n\n"
                f"Audit the structured file below and return the complete analysis JSON:\n\n"
                f"```{art.language}\n{art.content}\n```"
            )
            messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
            extra = {"response_format": {"type": "json_object"}, "max_tokens": 2000}
            wf = fingerprint_workflow(messages, tools=None, extra_params=extra)
            tasks.append(
                SynthesizedBenchmarkTask(
                    id=_short_id("task", f"config:{art.id}"),
                    artifact_id=art.id,
                    category="config_audit",
                    title=f"Config & Data Audit · {art.rel_path}",
                    rel_path=art.rel_path,
                    size_bytes=art.size_bytes,
                    char_count=art.char_count,
                    workflow_id=wf.workflow_id,
                    workflow_name=wf.name,
                    messages=messages,
                    extra_params=extra,
                    estimated_prompt_tokens=_estimate_messages_tokens(messages),
                    estimated_completion_tokens=950,
                    max_tokens=2000,
                )
            )

        elif art.category == "git_diff":
            short_sha = str(art.metadata.get("short_sha") or art.rel_path)
            subject = str(art.metadata.get("subject") or "")
            # Task A: Full PR Code Review JSON
            sys_review = (
                "PR Diff Code Review. You are a staff code reviewer performing a strict pull-request diff audit. "
                "Return ONLY a valid raw JSON object (no markdown fences) with keys: "
                "`summary`, `verdict` ('approve' | 'comment' | 'request_changes'), "
                "`risk_level` ('low' | 'medium' | 'high'), `needs_human` (boolean), "
                "`files_impacted` (array of strings), "
                "`findings` (array of {severity, file, category, evidence, recommended_fix}), "
                "`test_gaps` (array of strings)."
            )
            user_review = (
                f"Repository: {repo_name}\n"
                f"Commit: {short_sha} — {subject}\n\n"
                f"Review the full unified diff below and produce the structured code review JSON:\n\n"
                f"```diff\n{art.content}\n```"
            )
            msg_rev = [{"role": "system", "content": sys_review}, {"role": "user", "content": user_review}]
            extra_rev = {"response_format": {"type": "json_object"}, "max_tokens": 2000}
            wf_rev = fingerprint_workflow(msg_rev, tools=None, extra_params=extra_rev)
            tasks.append(
                SynthesizedBenchmarkTask(
                    id=_short_id("task", f"pr_review:{art.id}"),
                    artifact_id=art.id,
                    category="pr_review",
                    title=f"PR Diff Review · {art.title or short_sha}",
                    rel_path=art.rel_path,
                    size_bytes=art.size_bytes,
                    char_count=art.char_count,
                    workflow_id=wf_rev.workflow_id,
                    workflow_name=wf_rev.name,
                    messages=msg_rev,
                    extra_params=extra_rev,
                    estimated_prompt_tokens=_estimate_messages_tokens(msg_rev),
                    estimated_completion_tokens=900,
                    max_tokens=2000,
                )
            )

            # Task B: Conventional Commit & Release-Note Synthesis
            if commit_msg_added < max_commit_msg_tasks:
                commit_msg_added += 1
                sys_cm = (
                    "Conventional Commit Summary. You are a release engineer writing a concise Conventional Commit message and changelog entry from a git diff. "
                    "Return a Conventional Commit header (`type(scope): summary`), followed by 2-4 concise bullet points describing concrete changes."
                )
                user_cm = (
                    f"Repository: {repo_name}\n"
                    f"Write a Conventional Commit message and release bullet summary for this unified diff:\n\n"
                    f"```diff\n{art.content}\n```"
                )
                msg_cm = [{"role": "system", "content": sys_cm}, {"role": "user", "content": user_cm}]
                extra_cm = {"max_tokens": 600}
                wf_cm = fingerprint_workflow(msg_cm, tools=None, extra_params=extra_cm)
                tasks.append(
                    SynthesizedBenchmarkTask(
                        id=_short_id("task", f"commit_msg:{art.id}"),
                        artifact_id=art.id,
                        category="commit_msg",
                        title=f"Commit Summary · {short_sha}",
                        rel_path=art.rel_path,
                        size_bytes=art.size_bytes,
                        char_count=art.char_count,
                        workflow_id=wf_cm.workflow_id,
                        workflow_name=wf_cm.name,
                        messages=msg_cm,
                        extra_params=extra_cm,
                        estimated_prompt_tokens=_estimate_messages_tokens(msg_cm),
                        estimated_completion_tokens=260,
                        max_tokens=600,
                    )
                )

        elif art.category == "source":
            # Task A: Full Source Module Architecture & Edge-Case Audit JSON
            sys_code = (
                "Source Module Audit. You are a staff software architect performing a deep module inspection and reliability audit. "
                "Return ONLY a valid raw JSON object (no markdown fences) with keys: "
                "`module_path`, `responsibility`, `public_symbols` (array of {name, kind, role, side_effects}), "
                "`dependencies` (array of strings), "
                "`edge_cases_and_risks` (array of {severity, area, issue, concrete_fix}), "
                "`concurrency_or_state_notes` (array of strings), "
                "`recommended_tests` (array of {test_name, scenario, assertion})."
            )
            user_code = (
                f"Repository: {repo_name}\n"
                f"File: {art.rel_path} ({art.size_bytes} bytes, {art.line_count} lines)\n\n"
                f"Inspect the full source module below and return the complete structured engineering audit JSON:\n\n"
                f"```{art.language}\n{art.content}\n```"
            )
            msg_code = [{"role": "system", "content": sys_code}, {"role": "user", "content": user_code}]
            extra_code = {"response_format": {"type": "json_object"}, "max_tokens": 2200}
            wf_code = fingerprint_workflow(msg_code, tools=None, extra_params=extra_code)
            tasks.append(
                SynthesizedBenchmarkTask(
                    id=_short_id("task", f"code_audit:{art.id}"),
                    artifact_id=art.id,
                    category="code_audit",
                    title=f"Code Module Audit · {art.rel_path}",
                    rel_path=art.rel_path,
                    size_bytes=art.size_bytes,
                    char_count=art.char_count,
                    workflow_id=wf_code.workflow_id,
                    workflow_name=wf_code.name,
                    messages=msg_code,
                    extra_params=extra_code,
                    estimated_prompt_tokens=_estimate_messages_tokens(msg_code),
                    estimated_completion_tokens=1100,
                    max_tokens=2200,
                )
            )

            # Task B: Repo-grounded Multi-Tool Coding Agent Investigation Task
            if include_agent_tasks and agent_tasks_added < max_agent_tasks and not _is_test_path(art.rel_path):
                agent_tasks_added += 1
                symbols = art.metadata.get("symbols") or []
                sym_hint = f" (specifically around `{symbols[0]}`)" if symbols else ""
                sys_agent = (
                    f"Coding Agent Inspection. You are an autonomous senior coding agent working inside `/workspace/{repo_name}`. "
                    "Use the provided tools carefully to inspect existing callers, verify edge cases, and locate tests before proposing edits."
                )
                user_agent = (
                    f"Before refactoring `{art.rel_path}`{sym_hint}, inspect its callers across the repository "
                    f"and check the relevant test coverage. Start with the best read-only tool call(s) to gather exact context."
                )
                msg_agent = [{"role": "system", "content": sys_agent}, {"role": "user", "content": user_agent}]
                extra_agent = {"max_tokens": 1000}
                wf_agent = fingerprint_workflow(msg_agent, tools=_CODING_AGENT_TOOLS, extra_params=extra_agent)
                tasks.append(
                    SynthesizedBenchmarkTask(
                        id=_short_id("task", f"agent_tool:{art.id}"),
                        artifact_id=art.id,
                        category="agent_tool",
                        title=f"Agent Tool Call · {art.rel_path}",
                        rel_path=art.rel_path,
                        size_bytes=art.size_bytes,
                        char_count=art.char_count,
                        workflow_id=wf_agent.workflow_id,
                        workflow_name=wf_agent.name,
                        messages=msg_agent,
                        tools=_CODING_AGENT_TOOLS,
                        extra_params=extra_agent,
                        estimated_prompt_tokens=_estimate_messages_tokens(msg_agent, _CODING_AGENT_TOOLS),
                        estimated_completion_tokens=240,
                        max_tokens=1000,
                    )
                )

    return tasks


def estimate_scan_costs(
    *,
    traces: Sequence[DiscoveredTrace],
    tasks: Sequence[SynthesizedBenchmarkTask],
    primary: EndpointTarget,
    candidates: Sequence[EndpointTarget],
    max_rows_per_trace: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute exact pre-run token and USD cost estimates for Primary and every Candidate."""
    trace_rows_total = 0
    trace_in_tok = 0
    trace_out_tok = 0
    for tr in traces:
        if max_rows_per_trace and tr.row_count > max_rows_per_trace:
            ratio = max_rows_per_trace / max(1, tr.row_count)
            trace_rows_total += max_rows_per_trace
            trace_in_tok += int(round(tr.estimated_prompt_tokens * ratio))
            trace_out_tok += int(round(tr.estimated_completion_tokens * ratio))
        else:
            trace_rows_total += tr.row_count
            trace_in_tok += tr.estimated_prompt_tokens
            trace_out_tok += tr.estimated_completion_tokens

    task_in_tok = sum(t.estimated_prompt_tokens for t in tasks)
    task_out_tok = sum(t.estimated_completion_tokens for t in tasks)

    _p_rates, p_source = lookup_model_pricing(
        primary.model,
        primary.base_url,
        primary.input_price_per_1m,
        primary.output_price_per_1m,
    )
    primary_tasks_cost = estimate_cost_usd(
        model=primary.model,
        base_url=primary.base_url,
        prompt_tokens=task_in_tok,
        completion_tokens=task_out_tok,
        input_price_per_1m=primary.input_price_per_1m,
        output_price_per_1m=primary.output_price_per_1m,
    )

    cand_estimates: List[Dict[str, Any]] = []
    total_cand_cost = 0.0
    for cand in candidates:
        _c_rates, c_source = lookup_model_pricing(
            cand.model,
            cand.base_url,
            cand.input_price_per_1m,
            cand.output_price_per_1m,
        )
        c_trace_cost = estimate_cost_usd(
            model=cand.model,
            base_url=cand.base_url,
            prompt_tokens=trace_in_tok,
            completion_tokens=trace_out_tok,
            input_price_per_1m=cand.input_price_per_1m,
            output_price_per_1m=cand.output_price_per_1m,
        )
        c_task_cost = estimate_cost_usd(
            model=cand.model,
            base_url=cand.base_url,
            prompt_tokens=task_in_tok,
            completion_tokens=task_out_tok,
            input_price_per_1m=cand.input_price_per_1m,
            output_price_per_1m=cand.output_price_per_1m,
        )
        c_total = round(c_trace_cost + c_task_cost, 6)
        total_cand_cost += c_total
        cand_estimates.append(
            {
                "label": cand.label,
                "model": cand.model,
                "base_url": cand.base_url,
                "pricing_source": c_source,
                "traces_cost_usd": c_trace_cost,
                "tasks_cost_usd": c_task_cost,
                "total_cost_usd": c_total,
            }
        )

    return {
        "trace_files": len(traces),
        "trace_rows": trace_rows_total,
        "trace_prompt_tokens": trace_in_tok,
        "trace_completion_tokens": trace_out_tok,
        "task_count": len(tasks),
        "task_prompt_tokens": task_in_tok,
        "task_completion_tokens": task_out_tok,
        "primary": {
            "label": primary.label,
            "model": primary.model,
            "base_url": primary.base_url,
            "pricing_source": p_source,
            "traces_cost_usd": 0.0,
            "tasks_cost_usd": primary_tasks_cost,
            "total_cost_usd": primary_tasks_cost,
        },
        "candidates": cand_estimates,
        "total_estimated_usd": round(primary_tasks_cost + total_cand_cost, 6),
    }


def scan_codebase(
    repo_path: str | Path,
    *,
    primary: Optional[EndpointTarget] = None,
    candidates: Optional[Sequence[EndpointTarget]] = None,
    include_traces: bool = True,
    include_agent_sessions: bool = True,
    include_code: bool = True,
    max_trace_files: int = 50,
    max_files: int = 24,
    max_git_commits: int = 6,
    max_chars_per_file: int = 7500,
    max_rows_per_trace: Optional[int] = None,
    claude_projects_dir: Optional[Path] = None,
    codex_sessions_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full read-only Codebase Auto-Scan (Mode 1 traces + Mode 2 full repo artifacts & tasks).

    Makes ZERO upstream LLM calls. Returns discovered traces, codebase artifacts, synthesized
    full-scale benchmark tasks, and exact pre-run cost estimates.
    """
    repo_root = validate_repo_root(repo_path)
    repo_files = collect_repo_files(repo_root)

    traces: List[DiscoveredTrace] = []
    if include_traces:
        traces = discover_repo_traces(
            repo_root,
            repo_files=repo_files,
            include_agent_sessions=include_agent_sessions,
            max_trace_files=max_trace_files,
            claude_projects_dir=claude_projects_dir,
            codex_sessions_dir=codex_sessions_dir,
        )

    artifacts: List[DiscoveredArtifact] = []
    tasks: List[SynthesizedBenchmarkTask] = []
    if include_code:
        trace_paths = [t.path for t in traces if t.source == "repo_trace"]
        artifacts = discover_repo_artifacts(
            repo_root,
            repo_files=repo_files,
            trace_paths=trace_paths,
            max_files=max_files,
            max_git_commits=max_git_commits,
            max_chars_per_file=max_chars_per_file,
        )
        tasks = build_benchmark_tasks_from_artifacts(repo_root, artifacts)

    eff_primary = primary or EndpointTarget()
    eff_candidates = list(candidates) if candidates is not None else []
    cost_estimate = estimate_scan_costs(
        traces=traces,
        tasks=tasks,
        primary=eff_primary,
        candidates=eff_candidates,
        max_rows_per_trace=max_rows_per_trace,
    )

    return {
        "scan_id": f"scan_{uuid.uuid4().hex[:12]}",
        "repo_root": str(repo_root),
        "repo_name": repo_root.name,
        "scanned_files_count": len(repo_files),
        "traces": traces,
        "artifacts": artifacts,
        "tasks": tasks,
        "cost_estimate": cost_estimate,
    }


def serialize_scan_result(
    scan_result: Dict[str, Any],
    *,
    primary: Optional[EndpointTarget] = None,
    candidates: Optional[Sequence[EndpointTarget]] = None,
) -> Dict[str, Any]:
    """Convert a `scan_codebase()` result into a JSON-safe payload for REST API & CLI output."""
    traces: Sequence[DiscoveredTrace] = scan_result.get("traces") or []
    artifacts: Sequence[DiscoveredArtifact] = scan_result.get("artifacts") or []
    tasks: Sequence[SynthesizedBenchmarkTask] = scan_result.get("tasks") or []
    return {
        "scan_id": scan_result.get("scan_id"),
        "repo_root": scan_result.get("repo_root"),
        "repo_name": scan_result.get("repo_name"),
        "scanned_files_count": int(scan_result.get("scanned_files_count") or 0),
        "traces": [t.to_dict() for t in traces],
        "artifacts": [a.to_summary_dict() for a in artifacts],
        "tasks": [tk.to_summary_dict() for tk in tasks],
        "cost_estimate": scan_result.get("cost_estimate") or {},
        "primary": {
            "label": primary.label,
            "model": primary.model,
            "base_url": primary.base_url,
        }
        if primary is not None
        else None,
        "candidates": [
            {
                "label": c.label,
                "model": c.model,
                "base_url": c.base_url,
            }
            for c in (candidates or [])
        ],
    }


async def run_codebase_scan_comparison(
    *,
    store: Any,
    config: ShadowConfig,
    scan_result: Dict[str, Any],
    trace_ids: Optional[Sequence[str]] = None,
    task_ids: Optional[Sequence[str]] = None,
    candidate_labels: Optional[Sequence[str]] = None,
    extra_candidates: Optional[Sequence[EndpointTarget]] = None,
    max_rows_per_trace: int = 25,
    include_self_baseline: bool = False,
    use_cache: Optional[bool] = None,
    circuit_breaker: Optional[Any] = None,
    on_start: Optional[Callable[[List[str]], None]] = None,
    on_progress: Optional[Callable[[int, int, str, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute selected Mode 1 traces ($0 Primary) and Mode 2 codebase tasks across 1+ candidates.

    Security note: `trace_ids` and `task_ids` are resolved strictly against the server-validated
    `scan_result` objects; raw client paths are never opened directly.
    """
    from quantserve.shadow.replay import call_candidate_once, replay_captures
    from quantserve.shadow.store import SELF_BASELINE_LABEL

    all_traces: List[DiscoveredTrace] = list(scan_result.get("traces") or [])
    all_tasks: List[SynthesizedBenchmarkTask] = list(scan_result.get("tasks") or [])
    trace_map = {t.id: t for t in all_traces}
    task_map = {tk.id: tk for tk in all_tasks}

    selected_traces: List[DiscoveredTrace] = (
        [trace_map[tid] for tid in trace_ids if tid in trace_map]
        if trace_ids is not None
        else []
    )
    selected_tasks: List[SynthesizedBenchmarkTask] = (
        [task_map[tid] for tid in task_ids if tid in task_map]
        if task_ids is not None
        else []
    )

    if not selected_traces and not selected_tasks:
        raise ValueError("Select at least one trace file or codebase benchmark task to run.")

    # Resolve target candidates (configured + any extra ad-hoc candidates)
    pool: List[EndpointTarget] = list(config.candidates)
    existing_labels = {c.label for c in pool}
    for ec in (extra_candidates or []):
        if ec.label not in existing_labels:
            pool.append(ec)
            existing_labels.add(ec.label)

    if candidate_labels is not None:
        want_labels = [str(lbl).strip() for lbl in candidate_labels if str(lbl).strip()]
        if not want_labels or want_labels == ["all"]:
            target_candidates = list(pool)
        else:
            want_set = set(want_labels)
            target_candidates = [c for c in pool if c.label in want_set or c.model in want_set]
    else:
        target_candidates = list(pool)

    if include_self_baseline:
        self_cand = config.primary.model_copy(update={"label": SELF_BASELINE_LABEL})
        if all(c.label != SELF_BASELINE_LABEL for c in target_candidates):
            target_candidates.append(self_cand)

    eff_use_cache = config.use_cache if use_cache is None else bool(use_cache)
    capture_ids: List[str] = []
    imported_trace_files = 0
    imported_trace_rows = 0
    trace_warnings: List[str] = []

    # --- Mode 1: Import selected traces / agent sessions ($0 Primary cost) ---
    for tr in selected_traces:
        tr_path = Path(tr.path)
        if not tr_path.is_file():
            trace_warnings.append(f"Skipped missing trace file: {tr.rel_path}")
            continue
        try:
            raw_text = tr_path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            trace_warnings.append(f"Failed reading {tr.rel_path}: {exc}")
            continue
        rows, _warns = parse_uploaded_logs_universal(raw_text, filename=tr_path.name)
        if not rows:
            continue
        if max_rows_per_trace > 0 and len(rows) > max_rows_per_trace:
            rows = rows[:max_rows_per_trace]
        imported_trace_files += 1
        for idx, row in enumerate(rows, start=1):
            p_tok = int(row.get("primary_prompt_tokens") or 0)
            c_tok = int(row.get("primary_completion_tokens") or 0)
            if row.get("primary_cost_usd") is not None:
                p_cost = float(row["primary_cost_usd"])
            elif p_tok > 0 or c_tok > 0:
                p_cost = estimate_cost_usd(row["primary_model"], "https://api.openai.com/v1", p_tok, c_tok)
            else:
                p_cost = 0.0
            raw_id = row.get("id")
            cap_id = str(raw_id) if raw_id else f"{tr.id}_{idx}"
            cid = store.insert_capture(
                capture_id=cap_id,
                session_tag="repo_scan_trace",
                session_id=row.get("session_id"),
                primary_label=row["primary_model"],
                primary_url=f"scan://{tr.source}/{tr.rel_path}",
                primary_model=row["primary_model"],
                messages=redact_payload(row["messages"]) if config.redact_pii else row["messages"],
                tools=row.get("tools"),
                temperature=row.get("temperature"),
                extra_params=row.get("extra_params"),
                primary_content=redact_payload(row["expected_content"]) if config.redact_pii else row["expected_content"],
                primary_tool_calls=(
                    redact_payload(row.get("expected_tool_calls"))
                    if config.redact_pii
                    else row.get("expected_tool_calls")
                ),
                primary_e2e_ms=row.get("primary_e2e_ms"),
                primary_prompt_tokens=p_tok,
                primary_completion_tokens=c_tok,
                primary_cost_usd=p_cost,
            )
            capture_ids.append(cid)
            imported_trace_rows += 1

    # --- Mode 2: Run Primary once on each selected full-scale codebase task ---
    primary_captured = 0
    primary_errors: List[Dict[str, str]] = []
    if selected_tasks:
        p_sem = asyncio.Semaphore(config.primary.resolved_max_concurrency())

        async def _capture_task_primary(task: SynthesizedBenchmarkTask) -> Optional[str]:
            async with p_sem:
                res = await call_candidate_once(
                    target=config.primary,
                    messages=task.messages,
                    store=store,
                    tools=task.tools,
                    temperature=0.0,
                    max_tokens=task.max_tokens,
                    use_cache=eff_use_cache,
                    max_daily_spend_usd=1e9,  # User-confirmed primary baseline capture
                    timeout_s=config.candidate_timeout_s,
                    redact_pii=config.redact_pii,
                    extra_params=task.extra_params,
                    role_label="Primary",
                )
            if not res.get("ok"):
                primary_errors.append(
                    {
                        "task_id": task.id,
                        "title": task.title,
                        "error": str(res.get("error") or f"HTTP {res.get('status')}"),
                    }
                )
                return None
            cid = store.insert_capture(
                capture_id=f"scan_{task.id}",
                session_tag="repo_scan_code",
                primary_label=config.primary.label,
                primary_url=normalize_v1_url(config.primary.base_url),
                primary_model=config.primary.model,
                messages=redact_payload(task.messages) if config.redact_pii else task.messages,
                tools=task.tools,
                temperature=0.0,
                extra_params=task.extra_params,
                primary_content=redact_payload(res["content"]) if config.redact_pii else res["content"],
                primary_tool_calls=redact_payload(res["tool_calls"]) if config.redact_pii else res["tool_calls"],
                primary_ttft_ms=res.get("ttft_ms"),
                primary_e2e_ms=res.get("e2e_ms"),
                primary_prompt_tokens=int(res.get("prompt_tokens") or 0),
                primary_completion_tokens=int(res.get("completion_tokens") or 0),
                primary_cost_usd=float(res.get("cost_usd") or 0.0),
                streamed=False,
            )
            return cid

        primary_cids = await asyncio.gather(*(_capture_task_primary(tk) for tk in selected_tasks))
        for cid in primary_cids:
            if cid:
                capture_ids.append(cid)
                primary_captured += 1

    # --- Replay ALL captured items across ALL selected Candidate models in parallel ---
    comparisons: List[Dict[str, Any]] = []
    if capture_ids and target_candidates:
        async def _run_candidate(cand: EndpointTarget) -> Dict[str, Any]:
            is_self = cand.label == SELF_BASELINE_LABEL
            rep = await replay_captures(
                store=store,
                config=config,
                candidate=cand,
                only_diverged=False,
                use_cache=False if is_self else eff_use_cache,
                on_start=on_start,
                on_progress=on_progress,
                circuit_breaker=circuit_breaker,
                capture_ids=capture_ids,
            )
            summ = rep.get("summary") or {}
            wf = store.get_workflow_breakdown(
                candidate_label=cand.label,
                monthly_volume=config.monthly_request_volume,
                split_config=config.workflow_split,
            )
            untested_reasons = summ.get("untested_reasons") or {}
            status_note: Optional[str] = None
            if int(summ.get("compared") or 0) == 0:
                if untested_reasons:
                    top_r = next(iter(untested_reasons.keys()))
                    status_note = f"{top_r.replace('_', ' ')} ({sum(untested_reasons.values())} untested)"
                elif int(summ.get("errors") or 0) > 0:
                    status_note = f"{summ.get('errors')} error(s)"
                elif int(summ.get("incompatible") or 0) > 0:
                    status_note = f"{summ.get('incompatible')} incompatible"
            return {
                "candidate": cand.label,
                "model": cand.model,
                "base_url": cand.base_url,
                "is_self_baseline": is_self,
                "replayed": int(rep.get("replayed") or 0),
                "cache_hits": int(rep.get("cache_hits") or 0),
                "verdict": summ.get("verdict", "NO_DATA"),
                "status_note": status_note,
                "untested": int(summ.get("untested") or 0),
                "untested_reasons": untested_reasons,
                "parity_pct": float(summ.get("parity_pct") or 0.0),
                "matched": int(summ.get("matched") or 0),
                "compared": int(summ.get("compared") or 0),
                "diverged": int(summ.get("diverged") or 0),
                "needs_review": int(summ.get("needs_review") or 0),
                "errors": int(summ.get("errors") or 0),
                "incompatible": int(summ.get("incompatible") or 0),
                "primary_p95_ms": summ.get("primary_p95_ms"),
                "candidate_p95_ms": summ.get("candidate_p95_ms"),
                "est_monthly_savings_usd": float(summ.get("est_monthly_savings_usd") or 0.0),
                "savings_pct": float(summ.get("savings_pct") or 0.0),
                "primary_pricing_unknown": bool(summ.get("primary_pricing_unknown", False)),
                "pricing_note": summ.get("pricing_note"),
                "observed_primary_model": summ.get("observed_primary_model") or config.primary.model,
                "ready_workflows": int(wf.get("ready_count") or 0),
                "ready_monthly_savings_usd": float(wf.get("ready_monthly_savings_usd") or 0.0),
            }

        comparisons = list(await asyncio.gather(*(_run_candidate(c) for c in target_candidates)))
        comparisons.sort(
            key=lambda item: (item["is_self_baseline"], -item["parity_pct"], -item["est_monthly_savings_usd"])
        )

    best_cand = next((c["candidate"] for c in comparisons if not c["is_self_baseline"]), None)
    if best_cand is None and comparisons:
        best_cand = comparisons[0]["candidate"]

    workflows = (
        store.get_workflow_breakdown(
            candidate_label=best_cand,
            monthly_volume=config.monthly_request_volume,
            split_config=config.workflow_split,
        )
        if best_cand
        else None
    )

    return {
        "ok": True,
        "repo_root": scan_result.get("repo_root"),
        "repo_name": scan_result.get("repo_name"),
        "imported_trace_files": imported_trace_files,
        "imported_trace_rows": imported_trace_rows,
        "executed_tasks": len(selected_tasks),
        "primary_captured": primary_captured,
        "primary_errors": primary_errors,
        "trace_warnings": trace_warnings,
        "total_captures_added": len(capture_ids),
        "capture_ids": capture_ids,
        "active_candidate": best_cand,
        "comparisons": comparisons,
        "workflows": workflows,
    }
