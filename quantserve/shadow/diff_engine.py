"""Zero-dollar deterministic structural diff engine for Primary vs Candidate LLM outputs."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

_MARKUP_LEAK_RE = re.compile(
    r"(<tool_call>|</tool_call>|\[TOOL_CALLS\]|<\|python_tag\|>|<function=)",
    re.IGNORECASE,
)

_REFUSAL_RE = re.compile(
    r"(?i)\b(i cannot|i can't|i am unable to|i'm unable to|as an ai|i must decline|cannot fulfill|cannot assist with)\b"
)

_WORD_RE = re.compile(r"[a-z0-9_]+")


@dataclass
class DiffOutcome:
    """Structured deterministic comparison between Primary and Candidate responses."""

    status: str  # "match" | "diverged" | "error"
    failure_type: str  # "match" | "broken_json" | "missing_json_key" | ...
    similarity_score: float  # 0.0 - 1.0
    details: List[str] = field(default_factory=list)
    json_diff: Dict[str, Any] = field(default_factory=dict)
    tool_diff: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "failure_type": self.failure_type,
            "similarity_score": round(self.similarity_score, 4),
            "details": self.details,
            "json_diff": self.json_diff,
            "tool_diff": self.tool_diff,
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
        # Compare schema of first element when both lists are non-empty
        m, e, t = _diff_json_trees(primary[0], candidate[0], f"{prefix}[0]" if prefix else "[0]")
        missing.extend(m)
        extra.extend(e)
        type_mismatches.extend(t)

    return missing, extra, type_mismatches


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

    # 1. Empty output check
    if (p_text or p_calls) and not (c_text or c_calls):
        return DiffOutcome(
            status="diverged",
            failure_type="empty_output",
            similarity_score=0.0,
            details=["Candidate returned an empty response."],
        )

    # 2. Tool-call markup leakage check (common quantized / broken parser bug)
    if (tools_requested or p_calls) and _MARKUP_LEAK_RE.search(c_text):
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

    # 4. Structured Tool-Calling Parity
    if p_calls or c_calls:
        p_names = [t["name"] for t in p_calls]
        c_names = [t["name"] for t in c_calls]
        if p_names != c_names:
            return DiffOutcome(
                status="diverged",
                failure_type="wrong_tool_name",
                similarity_score=0.2 if set(p_names) & set(c_names) else 0.0,
                details=[f"Tool call mismatch: primary called {p_names}, candidate called {c_names}."],
                tool_diff={"primary_tools": p_names, "candidate_tools": c_names},
            )

        # Same tool names: validate argument schema & key/type parity
        arg_issues: List[str] = []
        for pt, ct in zip(p_calls, c_calls):
            missing, extra, type_mm = _diff_json_trees(pt["arguments"], ct["arguments"], prefix=pt["name"])
            if missing:
                arg_issues.append(f"Missing tool arg(s): {', '.join(missing)}")
            if type_mm:
                arg_issues.append(f"Tool arg type mismatch: {', '.join(type_mm)}")
            if extra:
                arg_issues.append(f"Extra tool arg(s): {', '.join(extra)}")
        if arg_issues:
            return DiffOutcome(
                status="diverged",
                failure_type="tool_arg_mismatch",
                similarity_score=0.55,
                details=arg_issues,
                tool_diff={"primary_tools": p_names, "candidate_tools": c_names, "issues": arg_issues},
            )

        # Tool calls matched cleanly!
        sim = 1.0
        details = [f"Matched {len(p_calls)} tool call(s) & argument schemas cleanly."]
        return _check_latency_tail(
            DiffOutcome(status="match", failure_type="match", similarity_score=sim, details=details, tool_diff={"primary_tools": p_names, "candidate_tools": c_names}),
            primary_e2e_ms,
            candidate_e2e_ms,
        )

    # 5. JSON Structure & Schema Parity (when primary produced valid JSON)
    p_json, p_fenced = _try_parse_json(p_text)
    if p_json is not None:
        c_json, c_fenced = _try_parse_json(c_text)
        if c_json is None:
            return DiffOutcome(
                status="diverged",
                failure_type="broken_json",
                similarity_score=0.15,
                details=["Primary returned valid JSON, but candidate output failed JSON parsing."],
                json_diff={"primary_valid": True, "candidate_valid": False},
            )

        if not p_fenced and c_fenced:
            return DiffOutcome(
                status="diverged",
                failure_type="broken_json",
                similarity_score=0.65,
                details=["Candidate wrapped JSON in markdown fences when primary emitted raw JSON."],
                json_diff={"markdown_fence_leak": True},
            )

        missing, extra, type_mm = _diff_json_trees(p_json, c_json)
        if missing:
            return DiffOutcome(
                status="diverged",
                failure_type="missing_json_key",
                similarity_score=0.6,
                details=[f"Candidate dropped JSON key(s): {', '.join(missing[:6])}"],
                json_diff={"missing_keys": missing, "extra_keys": extra, "type_mismatches": type_mm},
            )
        if type_mm:
            return DiffOutcome(
                status="diverged",
                failure_type="json_type_mismatch",
                similarity_score=0.65,
                details=[f"JSON type mismatch: {', '.join(type_mm[:6])}"],
                json_diff={"missing_keys": missing, "extra_keys": extra, "type_mismatches": type_mm},
            )

        details = ["JSON structure & value types matched primary."]
        if extra:
            details.append(f"Additional JSON key(s) present: {', '.join(extra[:4])}")
        return _check_latency_tail(
            DiffOutcome(
                status="match",
                failure_type="match",
                similarity_score=0.95 if not extra else 0.88,
                details=details,
                json_diff={"missing_keys": [], "extra_keys": extra, "type_mismatches": []},
            ),
            primary_e2e_ms,
            candidate_e2e_ms,
        )

    # 6. Refusal Asymmetry Check
    p_refusal = bool(_REFUSAL_RE.search(p_text))
    c_refusal = bool(_REFUSAL_RE.search(c_text))
    if p_refusal != c_refusal:
        direction = "Candidate refused a prompt that Primary answered." if c_refusal else "Candidate answered a prompt that Primary refused."
        return DiffOutcome(
            status="diverged",
            failure_type="refusal_mismatch",
            similarity_score=0.2,
            details=[direction],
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
    )


def _check_latency_tail(
    outcome: DiffOutcome,
    primary_e2e_ms: Optional[float],
    candidate_e2e_ms: Optional[float],
) -> DiffOutcome:
    if (
        outcome.status == "match"
        and primary_e2e_ms
        and candidate_e2e_ms
        and primary_e2e_ms >= 50.0
        and candidate_e2e_ms > primary_e2e_ms * 2.0
    ):
        outcome.status = "diverged"
        outcome.failure_type = "latency_spike"
        outcome.details.append(
            f"Candidate was {candidate_e2e_ms / primary_e2e_ms:.1f}x slower ({candidate_e2e_ms:.0f} ms vs {primary_e2e_ms:.0f} ms)."
        )
    return outcome
