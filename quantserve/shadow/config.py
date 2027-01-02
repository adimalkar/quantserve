"""Configuration, pricing catalog, PII redaction, and local LLM server discovery."""
from __future__ import annotations

import asyncio
import copy
import ipaddress
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Literal, Optional, Tuple
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field
import yaml

# Reference token pricing (USD per 1M tokens: input_usd, output_usd).
# Local servers (localhost / 127.0.0.1) automatically default to (0.0, 0.0) unless overridden.
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "o4-mini": (1.10, 4.40),
    "o3-mini": (1.10, 4.40),
    "o3": (2.00, 8.00),
    "o1": (15.00, 60.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-haiku-4": (1.00, 5.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-opus-4": (15.00, 75.00),
    "deepseek-flash": (0.14, 0.28),
    "deepseek-v4-pro": (0.55, 2.19),
    "deepseek-reasoner": (0.55, 2.19),
    "deepseek-r1": (0.55, 2.19),
    "deepseek-v3": (0.27, 1.10),
    "deepseek-chat": (0.27, 1.10),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "qwen3-235b": (0.30, 1.20),
    "qwen3-32b": (0.20, 0.60),
    "qwen3-30b": (0.10, 0.30),
    "qwen3-14b": (0.08, 0.24),
    "qwen3-8b": (0.06, 0.18),
    "qwen2.5-72b": (0.40, 1.20),
    "qwen2.5-32b": (0.20, 0.60),
    "qwen2.5-14b": (0.12, 0.35),
    "qwen2.5-7b": (0.06, 0.18),
    "llama-4-maverick": (0.20, 0.60),
    "llama-4-scout": (0.11, 0.34),
    "llama-3.3-70b": (0.40, 1.20),
    "llama-3.1-70b": (0.40, 1.20),
    "llama-3.1-8b": (0.05, 0.15),
    "mistral-large": (2.00, 6.00),
}

PROVIDER_PRESETS: List[Dict[str, str]] = [
    {"name": "OpenAI", "base_url": "https://api.openai.com/v1", "api_key_env": "OPENAI_API_KEY", "default_model": "gpt-4o"},
    {"name": "Anthropic (Claude)", "base_url": "https://api.anthropic.com", "api_key_env": "ANTHROPIC_API_KEY", "default_model": "claude-sonnet-4-5"},
    {"name": "OpenRouter", "base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY", "default_model": "anthropic/claude-sonnet-4"},
    {"name": "DeepSeek", "base_url": "https://api.deepseek.com/v1", "api_key_env": "DEEPSEEK_API_KEY", "default_model": "deepseek-flash"},
    {"name": "Groq", "base_url": "https://api.groq.com/openai/v1", "api_key_env": "GROQ_API_KEY", "default_model": "llama-3.3-70b-versatile"},
    {"name": "Together AI", "base_url": "https://api.together.xyz/v1", "api_key_env": "TOGETHER_API_KEY", "default_model": "meta-llama/Llama-3.3-70B-Instruct-Turbo"},
    {"name": "Fireworks AI", "base_url": "https://api.fireworks.ai/inference/v1", "api_key_env": "FIREWORKS_API_KEY", "default_model": "accounts/fireworks/models/deepseek-v3"},
    {"name": "Ollama (Local)", "base_url": "http://127.0.0.1:11434/v1", "api_key_env": "", "default_model": "qwen2.5:14b"},
    {"name": "vLLM (Local)", "base_url": "http://127.0.0.1:8000/v1", "api_key_env": "", "default_model": "Qwen/Qwen2.5-14B-Instruct"},
    {"name": "SGLang (Local)", "base_url": "http://127.0.0.1:30000/v1", "api_key_env": "", "default_model": "Qwen/Qwen2.5-14B-Instruct"},
    {"name": "llama.cpp / llama-swap (Local)", "base_url": "http://127.0.0.1:8081/v1", "api_key_env": "", "default_model": "local-model"},
]

# Static cloud provider metadata & constant warning strings (used by `quantserve init`)
# Ordered with direct/lower-cost providers before multi-provider aggregators (OpenRouter) so
# non-interactive auto-detection does not silently pick an expensive default when multiple keys exist.
_CLOUD_PROVIDER_ENV_TABLE: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("deepseek", "DeepSeek", "https://api.deepseek.com/v1", "deepseek-flash", "DEEPSEEK_API_KEY", "openai"),
    ("groq", "Groq", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", "GROQ_API_KEY", "openai"),
    ("openai", "OpenAI", "https://api.openai.com/v1", "gpt-4o", "OPENAI_API_KEY", "openai"),
    ("anthropic", "Anthropic (Claude)", "https://api.anthropic.com", "claude-sonnet-4-5", "ANTHROPIC_API_KEY", "anthropic"),
    ("together", "Together AI", "https://api.together.xyz/v1", "meta-llama/Llama-3.3-70B-Instruct-Turbo", "TOGETHER_API_KEY", "openai"),
    ("fireworks", "Fireworks AI", "https://api.fireworks.ai/inference/v1", "accounts/fireworks/models/deepseek-v3", "FIREWORKS_API_KEY", "openai"),
    ("openrouter", "OpenRouter", "https://openrouter.ai/api/v1", "anthropic/claude-sonnet-4", "OPENROUTER_API_KEY", "openai"),
)

CLOUD_PRESET_SLUGS: Tuple[str, ...] = tuple(row[0] for row in _CLOUD_PROVIDER_ENV_TABLE)

_MISSING_ENV_WARNINGS: Dict[str, str] = {
    "OPENAI_API_KEY": "OPENAI_API_KEY is not set in this shell — export it or switch provider in Web Studio Configure.",
    "ANTHROPIC_API_KEY": "ANTHROPIC_API_KEY is not set in this shell — export it or switch provider in Web Studio Configure.",
    "OPENROUTER_API_KEY": "OPENROUTER_API_KEY is not set in this shell — export it or switch provider in Web Studio Configure.",
    "DEEPSEEK_API_KEY": "DEEPSEEK_API_KEY is not set in this shell — export it or switch provider in Web Studio Configure.",
    "GROQ_API_KEY": "GROQ_API_KEY is not set in this shell — export it or switch provider in Web Studio Configure.",
    "TOGETHER_API_KEY": "TOGETHER_API_KEY is not set in this shell — export it or switch provider in Web Studio Configure.",
    "FIREWORKS_API_KEY": "FIREWORKS_API_KEY is not set in this shell — export it or switch provider in Web Studio Configure.",
}


def get_cloud_provider_preset(slug: str) -> Optional[Tuple[str, "EndpointTarget"]]:
    """Resolve a `--primary-preset` slug (e.g. 'deepseek', 'openrouter', 'openai') to an EndpointTarget."""
    key = (slug or "").strip().lower()
    for p_slug, name, base_url, default_model, env_var, proto in _CLOUD_PROVIDER_ENV_TABLE:
        if key == p_slug or key == name.lower():
            return (
                name,
                EndpointTarget(
                    label=f"Primary ({name})",
                    base_url=base_url,
                    model=default_model,
                    api_key_env=env_var,
                    protocol=proto,  # type: ignore[arg-type]
                ),
            )
    return None


def detect_all_primaries_from_env() -> List[Tuple[str, str, "EndpointTarget"]]:
    """Return all `(slug, provider_name, EndpointTarget)` whose provider env var is set."""
    found: List[Tuple[str, str, EndpointTarget]] = []
    for p_slug, name, base_url, default_model, env_var, proto in _CLOUD_PROVIDER_ENV_TABLE:
        if os.environ.get(env_var, "").strip():
            found.append(
                (
                    p_slug,
                    name,
                    EndpointTarget(
                        label=f"Primary ({name})",
                        base_url=base_url,
                        model=default_model,
                        api_key_env=env_var,
                        protocol=proto,  # type: ignore[arg-type]
                    ),
                )
            )
    return found


def detect_primary_from_env() -> Optional[Tuple[str, "EndpointTarget"]]:
    """Return `(provider_name, EndpointTarget)` for the highest-priority cloud provider whose env var is set."""
    all_found = detect_all_primaries_from_env()
    if not all_found:
        return None
    _slug, name, target = all_found[0]
    return name, target


def infer_provider_env_for_url(base_url: str) -> Tuple[Optional[str], Optional[str]]:
    """Return `(env_var_name, protocol)` matching a known cloud provider hostname, if any."""
    host = (urlparse(base_url).hostname or "").lower()
    for _slug, _name, p_url, _model, env_var, proto in _CLOUD_PROVIDER_ENV_TABLE:
        if (urlparse(p_url).hostname or "").lower() == host:
            return env_var, proto
    return None, None


def check_primary_env_warning(target: "EndpointTarget") -> Optional[str]:
    """Return a static human warning when a remote primary's credential env var is not set."""
    env_var = (target.api_key_env or "").strip()
    if not env_var or is_private_or_local_url(target.base_url):
        return None
    if os.environ.get(env_var, "").strip():
        return None
    return _MISSING_ENV_WARNINGS.get(
        env_var,
        "Configured primary credential environment variable is not set in this shell — export it or switch provider in Web Studio Configure.",
    )

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}

_SECRET_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    # Stripe / OpenAI / Anthropic / GitHub / AWS / Slack / Google / SendGrid / JWT / Bearer
    (re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{12,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"\bsk-(?:proj-|ant-api[0-9]+-)?[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:pk|rk)-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"), "[REDACTED_JWT]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}\b"), "Bearer [REDACTED_TOKEN]"),
    # Database / cache / broker URLs with embedded credentials
    (
        re.compile(
            r"(?i)\b(postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps|mssql|sqlserver)://"
            r"[^\s'\"`<>:@/]{1,80}:[^\s'\"`<>@/]{1,200}@"
        ),
        r"\1://[REDACTED_CREDENTIALS]@",
    ),
    # ADO.NET / SQL Server / ODBC inline connection string passwords
    (re.compile(r"(?i)\b(Password|Pwd)\s*=\s*[^;,\s'\"`]{4,200}"), r"\1=[REDACTED_SECRET]"),
)

_SECRET_KV_TOKENS: Tuple[str, ...] = (
    "password",
    "passwd",
    "db_pass",
    "secret",
    "jwt_key",
    "jwt_secret",
    "signing_key",
    "api_key",
    "apikey",
    "access_token",
    "auth_token",
    "client_secret",
    "private_key",
    "encryption_key",
    "master_key",
    "connectionstring",
    "connection_string",
    "database_url",
)

_PLACEHOLDER_SECRET_MARKERS: Tuple[str, ...] = (
    "[redacted",
    "${",
    "{{",
    "os.environ",
    "os.getenv",
    "process.env",
    "env.",
    "changeme",
    "change_me",
    "change-me",
    "your_",
    "your-",
    "example",
    "placeholder",
    "<your",
    "xxxx",
)

_PII_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), "[REDACTED_PHONE]"),
)


def is_local_url(base_url: str) -> bool:
    try:
        host = (urlparse(base_url).hostname or "").lower()
        return host in _LOCAL_HOSTS
    except ValueError:
        return False


def is_private_or_local_url(base_url: str) -> bool:
    """Return True for loopback, RFC1918/private LAN IPs, Tailscale CGNAT, or .local hosts."""
    if is_local_url(base_url):
        return True
    try:
        host = (urlparse(base_url).hostname or "").lower()
    except ValueError:
        return False
    if not host:
        return False
    if host.endswith(".local") or host.endswith(".internal") or host.endswith(".lan"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_loopback or ip.is_private or ip.is_link_local)
    except ValueError:
        return False


def normalize_v1_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if not url:
        return ""
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def openrouter_extra_headers(base_url: str) -> Dict[str, str]:
    """Attach recommended OpenRouter app-attribution headers when targeting openrouter.ai."""
    try:
        host = (urlparse(base_url).hostname or "").lower()
    except ValueError:
        return {}
    if host == "openrouter.ai" or host.endswith(".openrouter.ai"):
        return {
            "HTTP-Referer": "https://github.com/adimalkar/quantserve",
            "X-Title": "QuantServe",
        }
    return {}


def lookup_model_pricing(
    model: str,
    base_url: str,
    input_price_per_1m: Optional[float] = None,
    output_price_per_1m: Optional[float] = None,
) -> Tuple[Optional[Tuple[float, float]], str]:
    """Resolve (input_usd_per_1m, output_usd_per_1m) and source ('custom'|'local'|'catalog'|'unknown')."""
    if input_price_per_1m is not None or output_price_per_1m is not None:
        return (float(input_price_per_1m or 0.0), float(output_price_per_1m or 0.0)), "custom"

    if is_private_or_local_url(base_url):
        return (0.0, 0.0), "local"

    m_lower = (model or "").strip().lower()
    # Longest key first so gpt-4o-mini beats gpt-4o. A key counts only as a
    # whole segment (o1 matches openai/o1 and o1-2024-12-17, not demo1), while
    # keys ending in a numeric version segment also allow dotted suffixes like
    # anthropic/claude-sonnet-4.5.
    for key in sorted(MODEL_PRICING_PER_1M.keys(), key=len, reverse=True):
        version_suffix = r"(?:\.\d+)*" if re.search(r"[-_]\d+(?:\.\d+)*$", key) else ""
        if re.search(rf"(?:^|[/:\-_]){re.escape(key)}{version_suffix}(?:$|[/:\-_])", m_lower):
            return MODEL_PRICING_PER_1M[key], "catalog"

    return None, "unknown"


def estimate_cost_usd(
    model: str,
    base_url: str,
    prompt_tokens: int,
    completion_tokens: int,
    input_price_per_1m: Optional[float] = None,
    output_price_per_1m: Optional[float] = None,
) -> float:
    """Estimate USD cost for a completion using custom rates, model catalog, or $0 for local servers."""
    rates, _source = lookup_model_pricing(model, base_url, input_price_per_1m, output_price_per_1m)
    if rates is None:
        return 0.0
    in_p, out_p = rates
    return round((prompt_tokens * in_p + completion_tokens * out_p) / 1_000_000.0, 6)


def _redact_pem_blocks(text: str) -> Tuple[str, int]:
    """Linear-time PEM private key block redactor (no regex backtracking)."""
    if "PRIVATE KEY-----" not in text:
        return text, 0
    parts: List[str] = []
    pos = 0
    count = 0
    begin_marker = "-----BEGIN "
    end_marker = "PRIVATE KEY-----"
    while True:
        start = text.find(begin_marker, pos)
        if start == -1:
            parts.append(text[pos:])
            break
        line_end = text.find("\n", start)
        hdr = text[start : (line_end if line_end != -1 else len(text))]
        if end_marker not in hdr:
            parts.append(text[pos : start + len(begin_marker)])
            pos = start + len(begin_marker)
            continue
        end_tag = text.find("-----END ", start + len(begin_marker))
        if end_tag != -1:
            end_close = text.find(end_marker, end_tag)
            if end_close != -1:
                parts.append(text[pos:start])
                parts.append("[REDACTED_PRIVATE_KEY]")
                pos = end_close + len(end_marker)
                count += 1
                continue
        parts.append(text[pos:start])
        parts.append("[REDACTED_PRIVATE_KEY]")
        count += 1
        break
    return "".join(parts), count


def _redact_secret_kv_lines(text: str) -> Tuple[str, int]:
    """Line-by-line O(N) masker for YAML/JSON/env/code secret assignments (QA-68)."""
    if not text or (":" not in text and "=" not in text):
        return text, 0
    out_lines: List[str] = []
    count = 0
    for line in text.splitlines(keepends=True):
        low_line = line.lower()
        if not any(tok in low_line for tok in _SECRET_KV_TOKENS):
            out_lines.append(line)
            continue
        # Find separator (`:` or `=`) outside quotes on the left key
        sep_idx = -1
        for ch in ("=", ":"):
            idx = line.find(ch)
            if idx > 0 and (sep_idx == -1 or idx < sep_idx):
                sep_idx = idx
        if sep_idx <= 0:
            out_lines.append(line)
            continue
        lhs = line[:sep_idx]
        lhs_low = lhs.lower()
        if not any(tok in lhs_low for tok in _SECRET_KV_TOKENS):
            out_lines.append(line)
            continue
        rhs = line[sep_idx + 1 :]
        eol = ""
        if rhs.endswith("\r\n"):
            eol = "\r\n"
            rhs_body = rhs[:-2]
        elif rhs.endswith("\n"):
            eol = "\n"
            rhs_body = rhs[:-1]
        else:
            rhs_body = rhs
        lead_ws_len = len(rhs_body) - len(rhs_body.lstrip(" \t"))
        lead_ws = rhs_body[:lead_ws_len]
        val_part = rhs_body[lead_ws_len:]
        # Preserve trailing comma/semicolon for JSON/JS/Python literals
        trail = ""
        val_stripped = val_part.rstrip()
        if val_stripped.endswith((",", ";")):
            trail = val_stripped[-1]
            val_stripped = val_stripped[:-1].rstrip()
        quote = ""
        inner = val_stripped
        if len(val_stripped) >= 2 and val_stripped[0] == val_stripped[-1] and val_stripped[0] in {"'", '"'}:
            quote = val_stripped[0]
            inner = val_stripped[1:-1]
        inner_low = inner.strip().lower()
        # Skip empty, structural, boolean, null, env-lookup, or obvious non-secret placeholders
        if (
            len(inner.strip()) < 4
            or inner_low in {"true", "false", "null", "none", "{}", "[]", "string", "str"}
            or inner.strip().startswith(("{", "[", "(", "$"))
            or any(m in inner_low for m in _PLACEHOLDER_SECRET_MARKERS)
        ):
            out_lines.append(line)
            continue
        replacement = f"{quote}[REDACTED_SECRET]{quote}"
        out_lines.append(f"{lhs}{line[sep_idx]}{lead_ws}{replacement}{trail}{eol}")
        count += 1
    return "".join(out_lines), count


def redact_secrets_text(text: str) -> Tuple[str, int]:
    """Mask API keys, private keys, JWTs, connection strings, and inline secret assignments (QA-68)."""
    if not text:
        return text, 0
    total = 0
    out, pem_n = _redact_pem_blocks(text)
    total += pem_n
    for pattern, replacement in _SECRET_PATTERNS:
        out, n = pattern.subn(replacement, out)
        total += n
    out, kv_n = _redact_secret_kv_lines(out)
    total += kv_n
    return out, total


def redact_secrets_payload(obj: Any) -> Tuple[Any, int]:
    """Recursively mask secret values inside strings/lists/dicts without mutating input."""
    if isinstance(obj, str):
        return redact_secrets_text(obj)
    if isinstance(obj, list):
        total = 0
        out_list = []
        for item in obj:
            red, n = redact_secrets_payload(item)
            out_list.append(red)
            total += n
        return out_list, total
    if isinstance(obj, dict):
        total = 0
        out_dict = {}
        for k, v in obj.items():
            red, n = redact_secrets_payload(v)
            out_dict[k] = red
            total += n
        return out_dict, total
    return copy.deepcopy(obj), 0


def redact_pii_text(text: str) -> str:
    """Scrub emails, phone numbers, SSNs, API keys, passwords, JWTs, and Bearer tokens before persistence."""
    out, _ = redact_secrets_text(text)
    for pattern, replacement in _PII_PATTERNS:
        out = pattern.sub(replacement, out)
    return out


def redact_payload(obj: Any) -> Any:
    """Recursively redact PII strings inside messages/tool payloads without mutating the input."""
    if isinstance(obj, str):
        return redact_pii_text(obj)
    if isinstance(obj, list):
        return [redact_payload(x) for x in obj]
    if isinstance(obj, dict):
        return {k: redact_payload(v) for k, v in obj.items()}
    return copy.deepcopy(obj)


class BridgeProfile(BaseModel):
    """Transparent, zero-code compatibility & self-healing adapter for a Candidate endpoint."""

    enabled: bool = False
    drop_params: List[str] = Field(default_factory=list)
    min_max_tokens: Optional[int] = Field(default=None, ge=64, le=131072)
    inject_json_schema: bool = False
    inferred_json_schema: Optional[Dict[str, Any]] = None
    system_overlay: Optional[str] = None
    parse_tool_markup: bool = False
    strip_json_fences: bool = False
    coerce_json_types: bool = False
    rationale: List[str] = Field(default_factory=list)

    def has_rules(self) -> bool:
        return bool(
            self.drop_params
            or self.min_max_tokens is not None
            or (self.inject_json_schema and self.inferred_json_schema)
            or (self.system_overlay and self.system_overlay.strip())
            or self.parse_tool_markup
            or self.strip_json_fences
            or self.coerce_json_types
        )

    def is_active(self) -> bool:
        return bool(self.enabled and self.has_rules())

    def fingerprint(self) -> str:
        """Stable hash of active bridge transforms for SQLite cache-key isolation."""
        payload = {
            "drop_params": sorted(set(self.drop_params)),
            "min_max_tokens": self.min_max_tokens,
            "inject_json_schema": self.inject_json_schema,
            "inferred_json_schema": self.inferred_json_schema if self.inject_json_schema else None,
            "system_overlay": (self.system_overlay or "").strip() or None,
            "parse_tool_markup": self.parse_tool_markup,
            "strip_json_fences": self.strip_json_fences,
            "coerce_json_types": self.coerce_json_types,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


class EndpointTarget(BaseModel):
    """Configuration for a Primary or Shadow Candidate OpenAI-compatible model endpoint."""

    label: str = "Primary"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o"
    protocol: Literal["auto", "openai", "anthropic"] = "auto"
    api_key_env: str = ""
    api_key: Optional[str] = Field(default=None, exclude=True)
    input_price_per_1m: Optional[float] = None
    output_price_per_1m: Optional[float] = None
    max_concurrency: Optional[int] = Field(default=None, ge=1, le=64)
    max_queue: int = Field(default=32, ge=0, le=1000)
    timeout_s: Optional[float] = Field(default=None, ge=0.1, le=3600.0)
    bridge: Optional[BridgeProfile] = None

    def resolved_max_concurrency(self) -> int:
        if self.max_concurrency is not None:
            return max(1, int(self.max_concurrency))
        return 1 if is_private_or_local_url(self.base_url) else 4

    def resolved_timeout_s(self, default_timeout_s: float = 120.0) -> float:
        if self.timeout_s is not None:
            return float(self.timeout_s)
        return float(default_timeout_s)

    def resolved_api_key(self, fallback_header: Optional[str] = None) -> Optional[str]:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            val = os.environ.get(self.api_key_env)
            if val:
                return val
        if fallback_header:
            tok = fallback_header.strip()
            if tok.lower().startswith("bearer "):
                return tok[7:].strip()
            return tok
        return None


class WorkflowSplitRule(BaseModel):
    """Per-workflow verified routing rule (Feature 2: Verified Workflow Split)."""

    workflow_id: str
    name: str = ""
    candidate_label: str
    enabled: bool = True
    verified_parity_pct: float = 100.0
    verified_samples: int = 0
    enabled_at: Optional[str] = None
    auto_reverted_at: Optional[str] = None
    auto_revert_reason: Optional[str] = None


class WorkflowSplitConfig(BaseModel):
    """Deterministic Verified Workflow Split routing & self-protecting auto-revert settings."""

    enabled: bool = False
    min_samples: int = Field(default=4, ge=1, le=1000)
    min_parity_pct: float = Field(default=100.0, ge=50.0, le=100.0)
    shadow_sample_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    auto_revert: bool = True
    auto_revert_min_samples: int = Field(default=3, ge=1, le=100)
    auto_revert_min_parity_pct: float = Field(default=95.0, ge=50.0, le=100.0)
    rules: Dict[str, WorkflowSplitRule] = Field(default_factory=dict)

    def active_rule_for(self, workflow_id: str) -> Optional[WorkflowSplitRule]:
        if not self.enabled or not workflow_id:
            return None
        rule = self.rules.get(workflow_id)
        if rule is None or not rule.enabled or rule.auto_reverted_at:
            return None
        return rule


class ShadowConfig(BaseModel):
    """Persistent configuration for QuantServe Shadow Proxy, Replay, and Web UI."""

    primary: EndpointTarget = Field(
        default_factory=lambda: EndpointTarget(
            label="Primary (GPT-4o)",
            base_url="https://api.openai.com/v1",
            model="gpt-4o",
            api_key_env="OPENAI_API_KEY",
        )
    )
    candidates: List[EndpointTarget] = Field(
        default_factory=lambda: [
            EndpointTarget(
                label="Candidate (Local Ollama)",
                base_url="http://127.0.0.1:11434/v1",
                model="qwen2.5:14b",
                api_key_env="",
            )
        ]
    )
    sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    shadow_every_n: int = Field(default=1, ge=1, le=1000)
    candidate_timeout_s: float = Field(default=120.0, ge=0.1, le=3600.0)
    # Latency is reported separately from correctness by default so local GPUs are not marked broken.
    latency_ratio_warn: float = Field(default=2.0, ge=0.0, le=100.0)
    latency_slo_ms: Optional[float] = Field(default=None, ge=1.0)
    fail_on_latency: bool = False
    strict_json_values: bool = False
    canary_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    canary_sticky_sessions: bool = True
    canary_comparison_sample_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    canary_fallback_to_primary: bool = True
    workflow_split: WorkflowSplitConfig = Field(default_factory=WorkflowSplitConfig)
    # Per-candidate outage circuit breaker (0 disables; avoids hanging live turns on dead candidates)
    circuit_breaker_failures: int = Field(default=3, ge=0, le=50)
    circuit_breaker_cooldown_s: float = Field(default=60.0, ge=1.0, le=3600.0)
    max_daily_spend_usd: float = Field(default=2.0, ge=0.0)
    use_cache: bool = True
    # Third-party token & usage-quota savers (recommended safe defaults)
    auto_prompt_cache: bool = True
    loop_guard_max_identical: int = Field(default=3, ge=0, le=50)
    primary_cache_ttl_s: int = Field(default=0, ge=0, le=86400)
    offload_auxiliary: bool = False
    quota_fallback_to_candidate: bool = False
    redact_pii: bool = False
    monthly_request_volume: int = Field(default=100_000, ge=100)
    db_path: str = ".quantserve/captures.db"
    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)


DEFAULT_CONFIG_PATH = Path("quantserve.yaml")


def load_shadow_config(path: Optional[str | Path] = None) -> ShadowConfig:
    """Load quantserve.yaml if present, else return clean defaults."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        return ShadowConfig()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return ShadowConfig.model_validate(raw)


def save_shadow_config(config: ShadowConfig, path: Optional[str | Path] = None) -> Path:
    """Persist ShadowConfig to YAML (API keys are automatically excluded by Pydantic)."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    data = config.model_dump(mode="json")
    cfg_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return cfg_path


async def _probe_single_local(name: str, base_url: str, timeout_s: float = 0.45) -> Optional[Dict[str, Any]]:
    v1 = normalize_v1_url(base_url)
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.get(f"{v1}/models")
            if resp.status_code == 200:
                payload = resp.json()
                data_items = payload.get("data") or []
                models = [
                    str(item["id"])
                    for item in data_items
                    if isinstance(item, dict) and "id" in item
                ]
                detected_name = name
                # Detect llama-swap cleanly when it serves multiple models or identifies itself
                owners = {str(item.get("owned_by") or "").lower() for item in data_items if isinstance(item, dict)}
                srv_hdr = str(resp.headers.get("server") or "").lower()
                if "llama-swap" in owners or "llama-swap" in srv_hdr or (name == "llama.cpp" and len(models) > 1):
                    detected_name = "llama-swap"
                return {"name": detected_name, "base_url": v1, "models": models, "status": "online"}
    except Exception:
        return None
    return None


async def discover_local_servers(timeout_s: float = 0.45) -> List[Dict[str, Any]]:
    """Concurrently discover running local LLM servers (Ollama, vLLM, SGLang, llama.cpp)."""
    targets = [
        ("Ollama", "http://127.0.0.1:11434/v1"),
        ("vLLM", "http://127.0.0.1:8000/v1"),
        ("SGLang", "http://127.0.0.1:30000/v1"),
        ("llama.cpp", "http://127.0.0.1:8081/v1"),
        ("Local Server (:8001)", "http://127.0.0.1:8001/v1"),
    ]
    found = await asyncio.gather(*(_probe_single_local(n, u, timeout_s) for n, u in targets))
    return [item for item in found if item is not None]
