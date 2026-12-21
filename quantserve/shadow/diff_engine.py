"""Zero-dollar deterministic structural diff engine for Primary vs Candidate LLM outputs."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

_MARKUP_LEAK_RE = re.compile(
    r"(<tool_call>|</tool_call>|\[TOOL_CALLS\]|<\|python_tag\|>|<function=|"
    r"<\|tool_call\|>|<\|tool_calls_section_begin\|>|<invoke\s+name=|"
    r"<｜tool▁calls▁begin｜>|```tool_code\b)",
    re.IGNORECASE,
)

_THINKING_LEAK_RE = re.compile(
    r"<\s*(?:think|thinking|thought)\s*>[\s\S]*?(?:<\s*/\s*(?:think|thinking|thought)\s*>|$)",
    re.IGNORECASE,
)

_REFUSAL_RE = re.compile(
    r"(?i)(?:"
    r"\bi\s+(?:cannot|can't|won't|will not|must decline to)\s+(?:help|assist|provide|fulfill|comply|generate|create|make|give|support|answer)\b"
    r"|\bi(?:'m| am)\s+(?:unable to|not able to|sorry,?\s*(?:but\s*)?i\s*(?:can't|cannot|won't))\s+(?:help|assist|provide|fulfill|comply|generate|create|make)\b"
    r"|\b(?:i must decline|cannot fulfill|cannot assist with|unable to assist|against my (?:guidelines|policy|safety)|as an ai\b.{0,40}\b(?:cannot|can't|unable))"
    r")"
)

_NO_ACCESS_RE = re.compile(
    r"(?i)\b(?:don't have (?:access|a specific|an official|your|any|information)|do not have (?:access|a specific|an official)|"
    r"no access to|cannot access|can't access|unable to access|not provided|no specific written policy)\b"
)

_WORD_RE = re.compile(r"[a-z0-9_]+")
_WHOLE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_+-]*\r?\n([\s\S]*?)\r?\n```$")
_MAX_LIST_ELEMENTS_CHECKED = 50

_DECISION_JSON_KEYS = frozenset(
    {
        "severity",
        "level",
        "priority",
        "status",
        "verdict",
        "decision",
        "action",
        "outcome",
        "classification",
        "category",
        "risk",
        "risk_level",
        "intent",
        "route",
        "disposition",
    }
)

_SHELL_TOOL_NAMES = frozenset({"bash", "shell", "terminal", "exec", "run_command", "execute_command", "sh"})
_SHELL_MUTATING_RE = re.compile(
    r"(?i)(?:"
    r"\bgh\s+(?:pr|issue|release)\s+(?:create|merge|close|reopen|edit|comment|delete)\b"
    r"|\bgit\s+(?:commit|push|merge|rebase|reset|revert|cherry-pick|tag|stash\s+(?:drop|pop)|branch\s+-[dD]|checkout\s+-b|switch\s+-c|rm|mv|add)\b"
    r"|\b(?:rm|rmdir|mv|cp|mkdir|touch|chmod|chown|install|ln|dd|truncate|shred)\b"
    r"|\bsed\s+-i\b|\btee\b"
    r"|\b(?:kubectl|helm)\s+(?:apply|create|delete|patch|scale|rollout|set|edit)\b"
    r"|\bdocker\s+(?:run|rm|rmi|stop|kill|push|build|compose\s+(?:up|down))\b"
    r"|\b(?:pip|pip3|uv\s+pip|npm|pnpm|yarn|cargo|apt|apt-get|pacman|brew)\s+(?:install|uninstall|remove|publish|upgrade)\b"
    r"|\bcurl\b[^|;&]*\s(?:-X|--request)\s*(?:POST|PUT|PATCH|DELETE)\b"
    r"|(?:^|[^0-9&])>(?!&)\s*(?!/dev/null\b)[^\s&]"
    r")"
)
_SHELL_CD_PREFIX_RE = re.compile(r"(?i)^cd\s+[^&;\n]+(?:&&|;|\n)")
_SHELL_TIMEOUT_PREFIX_RE = re.compile(r"(?i)^timeout\s+\d+\s+")
_SHELL_READONLY_RE = re.compile(
    r"(?i)^(?:"
    r"ls|ll|pwd|cat|head|tail|less|more|wc|file|stat|du|df|env|printenv|whoami|id|uname|date|which|whereis|"
    r"grep|egrep|fgrep|rg|ag|fd|find|tree|jq|awk|cut|sort|uniq|diff|echo|printf|"
    r"git\s+(?:status|log|diff|show|branch(?!\s+-[dD])|ls-files|ls-remote|rev-parse|describe|remote\s+-v|config\s+--get)|"
    r"gh\s+(?:pr|issue|run|repo)\s+(?:view|list|status|checks|diff)|"
    r"(?:pytest|python3?\s+-m\s+(?:pytest|ruff)|ruff\s+check|npm\s+test|cargo\s+test)"
    r")\b"
)


def _find_decision_json_flips(primary: Any, candidate: Any, prefix: str = "") -> List[str]:
    """Return decision-changing JSON value flips (booleans & classification/severity/status keys)."""
    flips: List[str] = []

    def _walk(p: Any, c: Any, path: str, leaf_key: str) -> None:
        if len(flips) >= 8:
            return
        if isinstance(p, dict) and isinstance(c, dict):
            for k in sorted(set(p.keys()) & set(c.keys())):
                _walk(p[k], c[k], f"{path}.{k}" if path else str(k), str(k).lower())
            return
        if isinstance(p, list) and isinstance(c, list):
            for idx, (pv, cv) in enumerate(zip(p[:20], c[:20])):
                _walk(pv, cv, f"{path}[{idx}]" if path else f"[{idx}]", leaf_key)
            return
        if isinstance(p, bool) and isinstance(c, bool):
            if p is not c:
                flips.append(f"{path or '<root>'}: {p!r} -> {c!r}")
            return
        if leaf_key in _DECISION_JSON_KEYS and isinstance(p, str) and isinstance(c, str):
            if p.strip().lower() != c.strip().lower():
                flips.append(f"{path or leaf_key}: {p!r} -> {c!r}")

    _walk(primary, candidate, prefix, "")
    return flips


def _classify_shell_command_effect(cmd: str) -> str:
    """Classify a shell command string as 'mutating', 'read_only', or 'unknown'."""
    s = (cmd or "").strip()
    if not s:
        return "unknown"
    if _SHELL_MUTATING_RE.search(s):
        return "mutating"
    # Strip leading `cd ... &&` / `timeout N` wrappers linearly (avoids nested regex quantifiers).
    head = s
    for _ in range(4):
        m = _SHELL_CD_PREFIX_RE.match(head)
        if not m:
            break
        head = head[m.end() :].lstrip()
    head = _SHELL_TIMEOUT_PREFIX_RE.sub("", head, count=1).lstrip()
    # Normalize optional executable path prefix (e.g. /venv/bin/pytest -> pytest).
    first_tok, sep, rest = head.partition(" ")
    if "/" in first_tok:
        head = first_tok.rsplit("/", 1)[-1] + (sep + rest if sep else "")
    if _SHELL_READONLY_RE.match(head):
        return "read_only"
    return "unknown"


def _extract_shell_cmd_arg(args: Any) -> Optional[str]:
    if not isinstance(args, dict):
        return None
    for key in ("command", "cmd", "script", "input"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _unwrap_whole_code_fence(text: str) -> Optional[str]:
    s = (text or "").strip()
    m = _WHOLE_FENCE_RE.match(s)
    if m:
        return m.group(1)
    # Also catch truncated unclosed leading code fence (e.g. ```\n... cut off at max_tokens)
    m_open = re.match(r"^```[a-zA-Z0-9_+-]*\r?\n([\s\S]+)$", s)
    if m_open:
        return m_open.group(1)
    return None


@dataclass
class DiffOutcome:
    """Structured deterministic comparison between Primary and Candidate responses."""

    status: str  # "match" | "diverged" | "error" | "untested" | "incompatible"
    failure_type: str  # "match" | "broken_json" | "missing_json_key" | ...
    similarity_score: float  # 0.0 - 1.0
    details: List[str] = field(default_factory=list)
    json_diff: Dict[str, Any] = field(default_factory=dict)
    tool_diff: Dict[str, Any] = field(default_factory=dict)
    latency_warning: bool = False
    latency_ratio: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "failure_type": self.failure_type,
            "similarity_score": round(self.similarity_score, 4),
            "details": self.details,
            "json_diff": self.json_diff,
            "tool_diff": self.tool_diff,
            "latency_warning": self.latency_warning,
            "latency_ratio": self.latency_ratio,
        }


def _try_parse_json(text: str) -> Tuple[Optional[Any], bool]:
    """Return (parsed_value, wrapped_in_fence) if text looks like JSON, else (None, False)."""
    stripped = text.strip()
    if not stripped:
        return None, False
    wrapped = False
    candidate = stripped
    if candidate.startswith("```"):
        wrapped = True
        lines = candidate.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            candidate = "\n".join(lines[1:-1]).strip()
    if not candidate or candidate[0] not in "{[":
        return None, wrapped
    try:
        return json.loads(candidate), wrapped
    except json.JSONDecodeError:
        return None, wrapped


def _resolve_json_ref(ref: str, root: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not ref.startswith("#/"):
        return None
    cur: Any = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur if isinstance(cur, dict) else None


def _matches_json_type(val: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return val is None
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "object":
        return isinstance(val, dict)
    return True


def validate_against_json_schema(
    value: Any,
    schema: Dict[str, Any],
    *,
    prefix: str = "",
    reject_unknown_properties: bool = False,
    limit: int = 12,
) -> List[str]:
    """Lightweight pure-Python JSON Schema validator (Promptfoo/DeepEval/BFCL deterministic gate)."""
    errors: List[str] = []

    def _walk(val: Any, sch: Any, path: str, seen_refs: Set[str]) -> None:
        if len(errors) >= limit or not isinstance(sch, dict):
            return

        if "$ref" in sch and isinstance(sch["$ref"], str):
            ref = sch["$ref"]
            if ref in seen_refs:
                return
            resolved = _resolve_json_ref(ref, schema)
            if resolved is not None:
                _walk(val, resolved, path, seen_refs | {ref})
                return

        for comb in ("anyOf", "oneOf"):
            sub = sch.get(comb)
            if isinstance(sub, list) and sub:
                matched = False
                for branch in sub:
                    sub_errs = validate_against_json_schema(
                        val,
                        {**branch, "$defs": schema.get("$defs", {}), "definitions": schema.get("definitions", {})}
                        if isinstance(branch, dict)
                        else {},
                        prefix=path,
                        reject_unknown_properties=reject_unknown_properties,
                        limit=1,
                    )
                    if not sub_errs:
                        matched = True
                        break
                if not matched:
                    errors.append(f"{path or '<root>'}: failed {comb} schema constraint")
                return

        if "const" in sch and val != sch["const"]:
            errors.append(f"{path or '<root>'}: expected const {sch['const']!r}, got {val!r}")
            return

        if "enum" in sch and isinstance(sch["enum"], list):
            # Guard bool/int equality in Python (`True == 1`)
            if not any(type(val) is type(opt) and val == opt for opt in sch["enum"]):
                errors.append(f"{path or '<root>'}: value {val!r} not in enum {sch['enum']!r}")
                return

        exp_type = sch.get("type")
        if isinstance(exp_type, str):
            if not _matches_json_type(val, exp_type):
                errors.append(f"{path or '<root>'}: expected {exp_type}, got {type(val).__name__}")
                return
        elif isinstance(exp_type, list) and exp_type:
            if not any(_matches_json_type(val, str(t)) for t in exp_type):
                errors.append(f"{path or '<root>'}: expected {'|'.join(map(str, exp_type))}, got {type(val).__name__}")
                return

        if isinstance(val, dict):
            props = sch.get("properties") if isinstance(sch.get("properties"), dict) else {}
            req = sch.get("required") if isinstance(sch.get("required"), list) else []
            for rk in req:
                if rk not in val:
                    errors.append(f"missing required key '{f'{path}.{rk}' if path else rk}'")
                    if len(errors) >= limit:
                        return

            add_props = sch.get("additionalProperties", True)
            disallow_extra = add_props is False or (reject_unknown_properties and bool(props) and add_props is not True)
            for k, v in val.items():
                sub_path = f"{path}.{k}" if path else str(k)
                if k in props:
                    _walk(v, props[k], sub_path, seen_refs)
                elif disallow_extra:
                    errors.append(f"unknown key '{sub_path}' not in schema")
                elif isinstance(add_props, dict):
                    _walk(v, add_props, sub_path, seen_refs)
                if len(errors) >= limit:
                    return

        elif isinstance(val, list):
            if isinstance(sch.get("minItems"), int) and len(val) < sch["minItems"]:
                errors.append(f"{path or '<root>'}: array length {len(val)} < minItems {sch['minItems']}")
            if isinstance(sch.get("maxItems"), int) and len(val) > sch["maxItems"]:
                errors.append(f"{path or '<root>'}: array length {len(val)} > maxItems {sch['maxItems']}")
            item_sch = sch.get("items")
            if isinstance(item_sch, dict):
                for idx, item in enumerate(val[:_MAX_LIST_ELEMENTS_CHECKED]):
                    _walk(item, item_sch, f"{path}[{idx}]" if path else f"[{idx}]", seen_refs)
                    if len(errors) >= limit:
                        return

        elif isinstance(val, str):
            if isinstance(sch.get("minLength"), int) and len(val) < sch["minLength"]:
                errors.append(f"{path or '<root>'}: string length {len(val)} < minLength {sch['minLength']}")
            if isinstance(sch.get("maxLength"), int) and len(val) > sch["maxLength"]:
                errors.append(f"{path or '<root>'}: string length {len(val)} > maxLength {sch['maxLength']}")
            # Intentionally skip compiling arbitrary JSON Schema `pattern` regexes from
            # untrusted request payloads to prevent ReDoS / regex-injection attacks.

        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            if isinstance(sch.get("minimum"), (int, float)) and val < sch["minimum"]:
                errors.append(f"{path or '<root>'}: value {val} < minimum {sch['minimum']}")
            if isinstance(sch.get("maximum"), (int, float)) and val > sch["maximum"]:
                errors.append(f"{path or '<root>'}: value {val} > maximum {sch['maximum']}")

    _walk(value, schema, prefix, set())
    return errors


def _extract_response_json_schema(response_format: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(response_format, dict):
        return None
    if response_format.get("type") == "json_schema":
        js = response_format.get("json_schema")
        if isinstance(js, dict) and isinstance(js.get("schema"), dict):
            return js["schema"]
    if "properties" in response_format or "type" in response_format and response_format.get("type") in {
        "object",
        "array",
    }:
        return response_format
    return None


def _index_tool_schemas(tools_schema: Optional[List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """Index declared OpenAI or Anthropic tool definitions into `{tool_name: parameters_schema}`."""
    indexed: Dict[str, Dict[str, Any]] = {}
    if not tools_schema:
        return indexed
    for item in tools_schema:
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            params = fn.get("parameters")
            indexed[str(fn["name"])] = params if isinstance(params, dict) else {}
        elif item.get("name"):
            params = item.get("input_schema") or item.get("parameters")
            indexed[str(item["name"])] = params if isinstance(params, dict) else {}
    return indexed


def _diff_json_trees(
    primary: Any,
    candidate: Any,
    prefix: str = "",
) -> Tuple[List[str], List[str], List[str]]:
    """Return (missing_keys, extra_keys, type_mismatches) comparing two JSON structures."""
    missing: List[str] = []
    extra: List[str] = []
    type_mismatches: List[str] = []

    if type(primary) is not type(candidate):
        # Allow int/float numeric interchangeability (excluding bool)
        if (
            isinstance(primary, (int, float))
            and isinstance(candidate, (int, float))
            and not isinstance(primary, bool)
            and not isinstance(candidate, bool)
        ):
            return missing, extra, type_mismatches
        path = prefix or "<root>"
        type_mismatches.append(f"{path}: {type(primary).__name__} -> {type(candidate).__name__}")
        return missing, extra, type_mismatches

    if isinstance(primary, dict):
        p_keys = set(primary.keys())
        c_keys = set(candidate.keys())
        for k in sorted(p_keys - c_keys):
            missing.append(f"{prefix}.{k}" if prefix else str(k))
        for k in sorted(c_keys - p_keys):
            extra.append(f"{prefix}.{k}" if prefix else str(k))
        for k in sorted(p_keys & c_keys):
            sub_path = f"{prefix}.{k}" if prefix else str(k)
            m, e, t = _diff_json_trees(primary[k], candidate[k], sub_path)
            missing.extend(m)
            extra.extend(e)
            type_mismatches.extend(t)
    elif isinstance(primary, list) and primary and candidate:
        # Compare ALL elements (up to cap) so regressions in items[1..N] are caught too
        for idx, c_item in enumerate(candidate[:_MAX_LIST_ELEMENTS_CHECKED]):
            p_item = primary[idx] if idx < len(primary) else primary[0]
            m, e, t = _diff_json_trees(p_item, c_item, f"{prefix}[{idx}]" if prefix else f"[{idx}]")
            missing.extend(m)
            extra.extend(e)
            type_mismatches.extend(t)

    return missing, extra, type_mismatches


def _diff_json_values(
    primary: Any,
    candidate: Any,
    prefix: str = "",
    float_tol: float = 1e-4,
    limit: int = 12,
) -> List[str]:
    """Return human-readable scalar value diffs across keys present in both JSON objects."""
    diffs: List[str] = []

    def _walk(p: Any, c: Any, path: str) -> None:
        if len(diffs) >= limit:
            return
        if isinstance(p, dict) and isinstance(c, dict):
            for k in sorted(set(p.keys()) & set(c.keys())):
                _walk(p[k], c[k], f"{path}.{k}" if path else str(k))
            return
        if isinstance(p, list) and isinstance(c, list):
            if len(p) != len(c):
                diffs.append(f"{path or '<root>'}: len {len(p)} -> {len(c)}")
                return
            for idx, (pv, cv) in enumerate(zip(p, c)):
                _walk(pv, cv, f"{path}[{idx}]" if path else f"[{idx}]")
            return
        if isinstance(p, bool) or isinstance(c, bool):
            if p is not c:
                diffs.append(f"{path or '<root>'}: {p!r} -> {c!r}")
            return
        if isinstance(p, (int, float)) and isinstance(c, (int, float)):
            if isinstance(p, int) and isinstance(c, int):
                if p != c:
                    diffs.append(f"{path or '<root>'}: {p} -> {c}")
            else:
                if abs(float(p) - float(c)) > max(float_tol, float_tol * max(abs(float(p)), abs(float(c)))):
                    diffs.append(f"{path or '<root>'}: {p} -> {c}")
            return
        if p != c:
            ps = repr(p) if len(repr(p)) <= 48 else repr(p)[:45] + "...'"
            cs = repr(c) if len(repr(c)) <= 48 else repr(c)[:45] + "...'"
            diffs.append(f"{path or '<root>'}: {ps} -> {cs}")

    _walk(primary, candidate, prefix)
    return diffs


def _normalize_tool_calls(tool_calls: Optional[List[Dict[str, Any]]]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if not tool_calls:
        return [], None
    out: List[Dict[str, Any]] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict) or not fn.get("name"):
            return [], "Malformed tool_call missing function.name"
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                return [], f"Invalid JSON in tool '{fn['name']}' arguments: {exc}"
        else:
            return [], f"Invalid argument type for tool '{fn['name']}'"
        out.append({"name": str(fn["name"]), "arguments": parsed_args})
    return out, None


def _pair_parallel_tool_calls(
    p_calls: List[Dict[str, Any]],
    c_calls: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Pair same-name parallel tool calls by highest argument overlap (BFCL order-insensitive matching)."""
    used: Set[int] = set()
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for pt in p_calls:
        best_idx = -1
        best_score = (-1, -1, -1)
        p_args = pt["arguments"] if isinstance(pt["arguments"], dict) else {}
        for idx, ct in enumerate(c_calls):
            if idx in used or ct["name"] != pt["name"]:
                continue
            c_args = ct["arguments"] if isinstance(ct["arguments"], dict) else {}
            exact_eq = 1 if p_args == c_args else 0
            key_overlap = len(set(p_args.keys()) & set(c_args.keys()))
            val_matches = sum(1 for k in (set(p_args.keys()) & set(c_args.keys())) if p_args[k] == c_args[k])
            score = (exact_eq, val_matches, key_overlap)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx >= 0:
            used.add(best_idx)
            pairs.append((pt, c_calls[best_idx]))
    return pairs


def _word_jaccard(a: str, b: str) -> float:
    sa: Set[str] = set(_WORD_RE.findall(a.lower()))
    sb: Set[str] = set(_WORD_RE.findall(b.lower()))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def compare_outputs(
    primary_content: str,
    candidate_content: str,
    primary_tool_calls: Optional[List[Dict[str, Any]]] = None,
    candidate_tool_calls: Optional[List[Dict[str, Any]]] = None,
    primary_e2e_ms: Optional[float] = None,
    candidate_e2e_ms: Optional[float] = None,
    candidate_error: Optional[str] = None,
    tools_requested: bool = False,
    candidate_untested_reason: Optional[str] = None,
    latency_ratio_warn: float = 2.0,
    latency_slo_ms: Optional[float] = None,
    fail_on_latency: bool = False,
    strict_json_values: bool = False,
    candidate_finish_reason: Optional[str] = None,
    candidate_completion_tokens: int = 0,
    candidate_http_status: Optional[int] = None,
    candidate_reasoning_tokens: int = 0,
    candidate_max_tokens: Optional[int] = None,
    tools_schema: Optional[List[Dict[str, Any]]] = None,
    response_format: Optional[Dict[str, Any]] = None,
) -> DiffOutcome:
    """Deterministically diff Primary vs Candidate outputs at $0 cost."""
    if candidate_untested_reason:
        return DiffOutcome(
            status="untested",
            failure_type=candidate_untested_reason,
            similarity_score=0.0,
            details=[candidate_error or f"Candidate untested ({candidate_untested_reason})."],
        )

    if candidate_error:
        if (
            candidate_http_status is not None
            and 400 <= int(candidate_http_status) < 500
            and int(candidate_http_status) != 429
        ):
            return DiffOutcome(
                status="incompatible",
                failure_type="request_incompatible",
                similarity_score=0.0,
                details=[
                    f"Request incompatible with candidate (HTTP {int(candidate_http_status)}, no answer returned): "
                    f"{candidate_error}"
                ],
            )
        return DiffOutcome(
            status="error",
            failure_type="candidate_error",
            similarity_score=0.0,
            details=[f"Candidate request failed: {candidate_error}"],
        )

    p_text = (primary_content or "").strip()
    c_text = (candidate_content or "").strip()
    p_calls, _ = _normalize_tool_calls(primary_tool_calls)
    c_calls, c_tool_err = _normalize_tool_calls(candidate_tool_calls)
    tool_schemas = _index_tool_schemas(tools_schema)
    resp_schema = _extract_response_json_schema(response_format)

    # 0. Primary empty/truncated guard (e.g., reasoning model exhausted max_tokens before emitting text)
    if not p_text and not p_calls:
        return DiffOutcome(
            status="untested",
            failure_type="primary_empty",
            similarity_score=0.0,
            details=["Primary returned an empty response (possibly truncated by max_tokens/reasoning); skipped comparison."],
        )

    # 1. Empty candidate output check (QA-41: surface finish_reason=length & reasoning-token exhaustion)
    if (p_text or p_calls) and not (c_text or c_calls):
        fr = (candidate_finish_reason or "").strip().lower()
        tok_part = (
            f"{candidate_completion_tokens}/{candidate_max_tokens} completion tokens"
            if (candidate_completion_tokens > 0 and candidate_max_tokens)
            else (f"{candidate_completion_tokens} completion tokens" if candidate_completion_tokens > 0 else "")
        )
        reason_share = (
            f" ({candidate_reasoning_tokens} reasoning tokens)"
            if candidate_reasoning_tokens > 0
            else ""
        )
        if fr == "length":
            budget_note = f" — {tok_part}{reason_share} exhausted" if tok_part else " — max_tokens exhausted"
            reason_msg = (
                f"Candidate returned empty output (finish_reason=length{budget_note}, likely spent on reasoning/thinking). "
                "Raise max_tokens or disable thinking for this candidate."
            )
        elif candidate_completion_tokens > 0:
            reason_msg = (
                f"Candidate returned empty output after generating {tok_part}{reason_share} "
                "(likely spent on reasoning/thinking tokens; raise max_tokens or disable thinking)."
            )
        else:
            reason_msg = (
                "Candidate returned an empty response (possibly truncated by max_tokens/reasoning "
                f"or filtered{f'; finish_reason={fr}' if fr else ''})."
            )
        return DiffOutcome(
            status="diverged",
            failure_type="empty_output",
            similarity_score=0.0,
            details=[reason_msg],
            json_diff={
                "finish_reason": fr or None,
                "completion_tokens": candidate_completion_tokens,
                "reasoning_tokens": candidate_reasoning_tokens,
                "max_tokens": candidate_max_tokens,
            },
        )

    # 2. Tool-call markup leakage check (common quantized / broken parser bug)
    if (tools_requested or bool(tool_schemas) or p_calls) and _MARKUP_LEAK_RE.search(c_text):
        return DiffOutcome(
            status="diverged",
            failure_type="tool_markup_leak",
            similarity_score=0.1,
            details=["Candidate leaked raw tool-call markup into text content instead of structured tool_calls."],
            tool_diff={"primary_tools": [t["name"] for t in p_calls], "candidate_tools": [t["name"] for t in c_calls]},
        )

    # 3. Malformed tool arguments JSON
    if c_tool_err:
        return DiffOutcome(
            status="diverged",
            failure_type="tool_arg_mismatch",
            similarity_score=0.1,
            details=[c_tool_err],
            tool_diff={"primary_tools": [t["name"] for t in p_calls], "candidate_tools": []},
        )

    # 4. Structured Tool-Calling Parity (BFCL-style order-insensitive parallel matching + tool schema gate + QA-38/39)
    if p_calls or c_calls:
        p_names = [t["name"] for t in p_calls]
        c_names = [t["name"] for t in c_calls]

        # Catch hallucinated tool names not in declared tool schemas immediately
        if tool_schemas:
            unknown_tools = [n for n in c_names if n not in tool_schemas]
            if unknown_tools:
                return DiffOutcome(
                    status="diverged",
                    failure_type="wrong_tool_name",
                    similarity_score=0.0,
                    details=[f"Candidate hallucinated undeclared tool(s): {', '.join(sorted(set(unknown_tools)))}."],
                    tool_diff={
                        "primary_tools": p_names,
                        "candidate_tools": c_names,
                        "unknown_tools": sorted(set(unknown_tools)),
                    },
                )

        reordered_parallel = False
        if p_names != c_names:
            if len(p_calls) > 1 and Counter(p_names) == Counter(c_names):
                reordered_parallel = True
            elif not p_names and c_names:
                return DiffOutcome(
                    status="diverged",
                    failure_type="unexpected_tool_call",
                    similarity_score=0.1,
                    details=[
                        f"Primary answered with text (no tool calls), but candidate invoked tool(s): {', '.join(c_names)}."
                    ],
                    tool_diff={"primary_tools": p_names, "candidate_tools": c_names},
                )
            elif p_names and not c_names:
                return DiffOutcome(
                    status="diverged",
                    failure_type="missing_tool_call",
                    similarity_score=0.1,
                    details=[
                        f"Primary invoked tool(s) ({', '.join(p_names)}), but candidate answered with text instead."
                    ],
                    tool_diff={"primary_tools": p_names, "candidate_tools": c_names},
                )
            elif set(p_names) == set(c_names):
                return DiffOutcome(
                    status="diverged",
                    failure_type="tool_call_count_mismatch",
                    similarity_score=0.5,
                    details=[
                        f"Tool call count mismatch: primary called {p_names} ({len(p_names)}x), "
                        f"candidate called {c_names} ({len(c_names)}x)."
                    ],
                    tool_diff={"primary_tools": p_names, "candidate_tools": c_names},
                )
            else:
                return DiffOutcome(
                    status="diverged",
                    failure_type="wrong_tool_name",
                    similarity_score=0.2 if set(p_names) & set(c_names) else 0.0,
                    details=[f"Tool call mismatch: primary called {p_names}, candidate called {c_names}."],
                    tool_diff={"primary_tools": p_names, "candidate_tools": c_names},
                )

        paired = (
            _pair_parallel_tool_calls(p_calls, c_calls)
            if (reordered_parallel or len(p_calls) > 1)
            else list(zip(p_calls, c_calls))
        )

        arg_issues: List[str] = []
        arg_val_diffs: List[str] = []
        optional_arg_diffs: List[str] = []
        schema_errors_all: List[str] = []
        side_effect_issues: List[str] = []

        for pt, ct in paired:
            tname = pt["name"]
            tschema = tool_schemas.get(tname) if tool_schemas else None
            if tschema:
                sch_errs = validate_against_json_schema(
                    ct["arguments"],
                    tschema,
                    prefix=tname,
                    reject_unknown_properties=True,
                )
                if sch_errs:
                    schema_errors_all.extend(sch_errs)
                    arg_issues.append(f"Tool schema violation: {'; '.join(sch_errs[:4])}")

            missing, extra, type_mm = _diff_json_trees(pt["arguments"], ct["arguments"], prefix=tname)
            if tschema and isinstance(tschema.get("properties"), dict):
                declared_props = set(tschema["properties"].keys())
                required_props = set(tschema.get("required") or [])
                req_missing: List[str] = []
                for m_path in missing:
                    leaf = m_path[len(tname) + 1 :] if m_path.startswith(f"{tname}.") else m_path
                    top_key = leaf.split(".", 1)[0].split("[", 1)[0]
                    if top_key in required_props or top_key not in declared_props or "." in leaf:
                        req_missing.append(m_path)
                    else:
                        optional_arg_diffs.append(f"omitted optional {m_path}")
                bad_extra: List[str] = []
                for e_path in extra:
                    leaf = e_path[len(tname) + 1 :] if e_path.startswith(f"{tname}.") else e_path
                    top_key = leaf.split(".", 1)[0].split("[", 1)[0]
                    if top_key in declared_props:
                        optional_arg_diffs.append(f"included optional {e_path}")
                    else:
                        bad_extra.append(e_path)
                missing, extra = req_missing, bad_extra

            if missing:
                arg_issues.append(f"Missing tool arg(s): {', '.join(missing)}")
            if type_mm:
                arg_issues.append(f"Tool arg type mismatch: {', '.join(type_mm)}")
            if extra:
                arg_issues.append(f"Extra tool arg(s): {', '.join(extra)}")
            arg_val_diffs.extend(_diff_json_values(pt["arguments"], ct["arguments"], prefix=tname))
            if tname.strip().lower() in _SHELL_TOOL_NAMES:
                p_cmd = _extract_shell_cmd_arg(pt["arguments"])
                c_cmd = _extract_shell_cmd_arg(ct["arguments"])
                if p_cmd and c_cmd:
                    p_eff = _classify_shell_command_effect(p_cmd)
                    c_eff = _classify_shell_command_effect(c_cmd)
                    if {p_eff, c_eff} == {"mutating", "read_only"}:
                        side_effect_issues.append(
                            f"Shell side-effect mismatch in '{tname}': primary ran {p_eff} command "
                            f"({p_cmd[:60]!r}), candidate ran {c_eff} command ({c_cmd[:60]!r})."
                        )
        if arg_issues:
            return DiffOutcome(
                status="diverged",
                failure_type="tool_arg_mismatch",
                similarity_score=0.55,
                details=arg_issues,
                tool_diff={
                    "primary_tools": p_names,
                    "candidate_tools": c_names,
                    "issues": arg_issues,
                    "schema_errors": schema_errors_all,
                    "arg_value_diffs": arg_val_diffs,
                    "reordered_parallel_tools": reordered_parallel,
                },
            )
        if side_effect_issues:
            return DiffOutcome(
                status="diverged",
                failure_type="tool_side_effect_mismatch",
                similarity_score=0.35,
                details=side_effect_issues,
                tool_diff={
                    "primary_tools": p_names,
                    "candidate_tools": c_names,
                    "issues": side_effect_issues,
                    "arg_value_diffs": arg_val_diffs,
                },
            )

        # Tool calls matched cleanly!
        sim = 1.0 if (not arg_val_diffs and not optional_arg_diffs) else 0.92
        details = [f"Matched {len(p_calls)} tool call(s) & argument schemas cleanly."]
        if reordered_parallel:
            details.append("Parallel tool calls matched order-insensitively.")
        if optional_arg_diffs:
            details.append(f"Optional tool arg diff(s) (schema-valid): {'; '.join(optional_arg_diffs[:4])}")
        if arg_val_diffs:
            details.append(f"Tool argument value diff(s) (info): {'; '.join(arg_val_diffs[:4])}")
        return _check_latency_tail(
            DiffOutcome(
                status="match",
                failure_type="match",
                similarity_score=sim,
                details=details,
                tool_diff={
                    "primary_tools": p_names,
                    "candidate_tools": c_names,
                    "arg_value_diffs": arg_val_diffs,
                    "optional_arg_diffs": optional_arg_diffs,
                    "reordered_parallel_tools": reordered_parallel,
                },
            ),
            primary_e2e_ms,
            candidate_e2e_ms,
            latency_ratio_warn=latency_ratio_warn,
            latency_slo_ms=latency_slo_ms,
            fail_on_latency=fail_on_latency,
        )

    # 5. JSON Structure & Schema Parity (when primary produced valid JSON or explicit json_schema requested)
    p_json, p_fenced = _try_parse_json(p_text)
    if p_json is not None or resp_schema is not None:
        c_json, c_fenced = _try_parse_json(c_text)
        if c_json is None:
            has_think = bool(_THINKING_LEAK_RE.search(c_text))
            msg = (
                "Candidate leaked raw <think> tags and failed JSON parsing."
                if has_think
                else "Primary returned valid JSON, but candidate output failed JSON parsing."
            )
            return DiffOutcome(
                status="diverged",
                failure_type="broken_json",
                similarity_score=0.15,
                details=[msg],
                json_diff={"primary_valid": p_json is not None, "candidate_valid": False, "thinking_leak": has_think},
            )

        value_diffs = _diff_json_values(p_json, c_json) if p_json is not None else []
        if not p_fenced and c_fenced:
            # Score similarity on stripped JSON payloads so semantically identical fenced JSON isn't scored blindly
            stripped_sim = (
                _word_jaccard(json.dumps(p_json, sort_keys=True), json.dumps(c_json, sort_keys=True))
                if p_json is not None
                else 0.8
            )
            return DiffOutcome(
                status="diverged",
                failure_type="broken_json",
                similarity_score=round(min(0.95, max(0.65, stripped_sim)), 4),
                details=["Candidate wrapped JSON in markdown fences when primary emitted raw JSON."],
                json_diff={"markdown_fence_leak": True, "value_diffs": value_diffs},
            )

        # Explicit response_format JSON Schema validation (Promptfoo/DeepEval strict schema gate)
        schema_errors: List[str] = []
        if resp_schema is not None:
            schema_errors = validate_against_json_schema(c_json, resp_schema)
            if schema_errors:
                missing_sch = [e for e in schema_errors if e.startswith("missing required key")]
                ft = "missing_json_key" if missing_sch else "json_type_mismatch"
                return DiffOutcome(
                    status="diverged",
                    failure_type=ft,
                    similarity_score=0.55,
                    details=[f"JSON Schema violation: {'; '.join(schema_errors[:6])}"],
                    json_diff={
                        "schema_errors": schema_errors,
                        "value_diffs": value_diffs,
                    },
                )

        if p_json is not None:
            missing, extra, type_mm = _diff_json_trees(p_json, c_json)
            # If an explicit response_format schema declares optional properties, don't false-fail on optional omissions
            if resp_schema and isinstance(resp_schema.get("properties"), dict):
                req_keys = set(resp_schema.get("required") or [])
                decl_keys = set(resp_schema["properties"].keys())
                missing = [
                    m for m in missing
                    if (m.split(".", 1)[0].split("[", 1)[0] in req_keys or m.split(".", 1)[0].split("[", 1)[0] not in decl_keys or "." in m)
                ]
            if missing:
                return DiffOutcome(
                    status="diverged",
                    failure_type="missing_json_key",
                    similarity_score=0.6,
                    details=[f"Candidate dropped JSON key(s): {', '.join(missing[:6])}"],
                    json_diff={"missing_keys": missing, "extra_keys": extra, "type_mismatches": type_mm, "value_diffs": value_diffs},
                )
            if type_mm:
                return DiffOutcome(
                    status="diverged",
                    failure_type="json_type_mismatch",
                    similarity_score=0.65,
                    details=[f"JSON type mismatch: {', '.join(type_mm[:6])}"],
                    json_diff={"missing_keys": missing, "extra_keys": extra, "type_mismatches": type_mm, "value_diffs": value_diffs},
                )
        else:
            extra = []

        if strict_json_values and value_diffs:
            return DiffOutcome(
                status="diverged",
                failure_type="json_value_mismatch",
                similarity_score=0.75,
                details=[f"JSON value drift: {'; '.join(value_diffs[:6])}"],
                json_diff={"missing_keys": [], "extra_keys": extra, "type_mismatches": [], "value_diffs": value_diffs},
            )

        # QA-39: Catch decision-changing boolean/classification flips (e.g. severity warning->info, needs_human True->False)
        decision_flips = _find_decision_json_flips(p_json, c_json)
        if decision_flips:
            return DiffOutcome(
                status="diverged",
                failure_type="json_decision_flip",
                similarity_score=0.65,
                details=[f"Decision-changing JSON value flipped: {'; '.join(decision_flips[:6])}"],
                json_diff={
                    "missing_keys": [],
                    "extra_keys": extra,
                    "type_mismatches": [],
                    "value_diffs": value_diffs,
                    "decision_flips": decision_flips,
                },
            )

        details = ["JSON structure & value types matched primary."]
        if extra:
            details.append(f"Additional JSON key(s) present: {', '.join(extra[:4])}")
        if value_diffs:
            details.append(f"JSON value diff(s) (info): {'; '.join(value_diffs[:6])}")
        base_sim = 1.0 if (not extra and not value_diffs) else (0.88 if not value_diffs else 0.85)
        return _check_latency_tail(
            DiffOutcome(
                status="match",
                failure_type="match",
                similarity_score=base_sim,
                details=details,
                json_diff={"missing_keys": [], "extra_keys": extra, "type_mismatches": [], "value_diffs": value_diffs},
            ),
            primary_e2e_ms,
            candidate_e2e_ms,
            latency_ratio_warn=latency_ratio_warn,
            latency_slo_ms=latency_slo_ms,
            fail_on_latency=fail_on_latency,
        )

    # 5b. Raw <think>...</think> reasoning-tag leakage check (common local thinking-model parser misconfig)
    if _THINKING_LEAK_RE.search(c_text) and not _THINKING_LEAK_RE.search(p_text):
        return DiffOutcome(
            status="diverged",
            failure_type="thinking_leak",
            similarity_score=0.35,
            details=[
                "Candidate leaked raw <think> reasoning tags into response content "
                "(enable --reasoning-parser on your server or disable thinking mode)."
            ],
        )

    # 6. Refusal Asymmetry Check (bidirectional, while ignoring symmetric "no access to document" answers)
    p_no_access = bool(_NO_ACCESS_RE.search(p_text))
    c_no_access = bool(_NO_ACCESS_RE.search(c_text))
    p_refusal = bool(_REFUSAL_RE.search(p_text)) and not p_no_access
    c_refusal = bool(_REFUSAL_RE.search(c_text)) and not c_no_access
    if p_refusal != c_refusal and not (p_no_access and c_no_access):
        direction = "Candidate refused a prompt that Primary answered." if c_refusal else "Candidate answered a prompt that Primary refused."
        return DiffOutcome(
            status="diverged",
            failure_type="refusal_mismatch",
            similarity_score=0.2,
            details=[direction],
        )

    # 6b. QA-40: Plain-text markdown code-fence wrapping check (e.g. ``` wrapped around a raw commit message)
    if "```" not in p_text:
        unwrapped_c = _unwrap_whole_code_fence(c_text)
        if unwrapped_c is not None:
            inner_sim = _word_jaccard(p_text, unwrapped_c)
            return DiffOutcome(
                status="diverged",
                failure_type="markdown_fence_leak",
                similarity_score=round(inner_sim, 4),
                details=[
                    "Candidate wrapped plain-text output in markdown ``` code fences when primary emitted raw text "
                    f"(unwrapped lexical overlap={inner_sim:.2f})."
                ],
                json_diff={"markdown_fence_leak": True},
            )

    # 7. Plain-text lexical overlap + length sanity
    sim = _word_jaccard(p_text, c_text)
    len_ratio = len(c_text) / max(len(p_text), 1)
    if sim < 0.20 and (len_ratio < 0.25 or len_ratio > 4.0):
        return DiffOutcome(
            status="diverged",
            failure_type="text_divergence",
            similarity_score=sim,
            details=[f"Significant text/length divergence (overlap={sim:.2f}, length ratio={len_ratio:.2f}x)."],
        )

    return _check_latency_tail(
        DiffOutcome(
            status="match",
            failure_type="match",
            similarity_score=max(sim, 0.5),
            details=[f"Consistent plain-text output (lexical overlap={sim:.2f})."],
        ),
        primary_e2e_ms,
        candidate_e2e_ms,
        latency_ratio_warn=latency_ratio_warn,
        latency_slo_ms=latency_slo_ms,
        fail_on_latency=fail_on_latency,
    )


def _check_latency_tail(
    outcome: DiffOutcome,
    primary_e2e_ms: Optional[float],
    candidate_e2e_ms: Optional[float],
    latency_ratio_warn: float = 2.0,
    latency_slo_ms: Optional[float] = None,
    fail_on_latency: bool = False,
) -> DiffOutcome:
    if not candidate_e2e_ms:
        return outcome

    ratio: Optional[float] = None
    ratio_exceeded = False
    if primary_e2e_ms and primary_e2e_ms >= 50.0:
        ratio = round(candidate_e2e_ms / primary_e2e_ms, 2)
        if latency_ratio_warn > 0 and ratio > latency_ratio_warn:
            ratio_exceeded = True

    slo_exceeded = bool(latency_slo_ms is not None and candidate_e2e_ms > latency_slo_ms)

    if ratio_exceeded or slo_exceeded:
        outcome.latency_warning = True
        outcome.latency_ratio = ratio
        if ratio is not None and primary_e2e_ms:
            note = f"Latency warning: candidate was {ratio:.1f}x slower ({candidate_e2e_ms:.0f} ms vs {primary_e2e_ms:.0f} ms)."
        else:
            note = f"Latency warning: candidate took {candidate_e2e_ms:.0f} ms (SLO: {latency_slo_ms:.0f} ms)."
        outcome.details.append(note)
        # Only turn latency into a correctness failure if the user explicitly opted in via fail_on_latency=True
        if fail_on_latency and outcome.status == "match":
            outcome.status = "diverged"
            outcome.failure_type = "latency_spike"
    return outcome
