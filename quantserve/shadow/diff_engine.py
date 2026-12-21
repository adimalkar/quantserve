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


@dataclass
class DiffOutcome:
    """Structured deterministic comparison between Primary and Candidate responses."""

    status: str  # "match" | "diverged" | "error" | "untested"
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

    # 0. Primary empty/truncated guard (e.g., reasoning model exhausted max_tokens before emitting text)
    if not p_text and not p_calls:
        return DiffOutcome(
            status="untested",
            failure_type="primary_empty",
            similarity_score=0.0,
            details=["Primary returned an empty response (possibly truncated by max_tokens/reasoning); skipped comparison."],
        )

    # 1. Empty candidate output check
    if (p_text or p_calls) and not (c_text or c_calls):
        fr = (candidate_finish_reason or "").strip().lower()
        if fr == "length":
            reason_msg = (
                "Candidate returned an empty response (finish_reason=length — max_tokens exhausted, "
                "likely spent on reasoning/thinking tokens; raise max_tokens or disable thinking)."
            )
        elif candidate_completion_tokens > 0:
            reason_msg = (
                f"Candidate returned an empty response despite generating {candidate_completion_tokens} completion tokens "
                "(likely spent on reasoning/thinking tokens or filtered content)."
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

        # Same tool names: validate argument schema & key/type parity, plus capture value diffs as info
        arg_issues: List[str] = []
        arg_val_diffs: List[str] = []
        for pt, ct in zip(p_calls, c_calls):
            missing, extra, type_mm = _diff_json_trees(pt["arguments"], ct["arguments"], prefix=pt["name"])
            if missing:
                arg_issues.append(f"Missing tool arg(s): {', '.join(missing)}")
            if type_mm:
                arg_issues.append(f"Tool arg type mismatch: {', '.join(type_mm)}")
            if extra:
                arg_issues.append(f"Extra tool arg(s): {', '.join(extra)}")
            arg_val_diffs.extend(_diff_json_values(pt["arguments"], ct["arguments"], prefix=pt["name"]))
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
                    "arg_value_diffs": arg_val_diffs,
                },
            )

        # Tool calls matched cleanly!
        sim = 1.0 if not arg_val_diffs else 0.92
        details = [f"Matched {len(p_calls)} tool call(s) & argument schemas cleanly."]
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
                },
            ),
            primary_e2e_ms,
            candidate_e2e_ms,
            latency_ratio_warn=latency_ratio_warn,
            latency_slo_ms=latency_slo_ms,
            fail_on_latency=fail_on_latency,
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

        value_diffs = _diff_json_values(p_json, c_json)
        if not p_fenced and c_fenced:
            # Score similarity on stripped JSON payloads so semantically identical fenced JSON isn't scored blindly
            stripped_sim = _word_jaccard(json.dumps(p_json, sort_keys=True), json.dumps(c_json, sort_keys=True))
            return DiffOutcome(
                status="diverged",
                failure_type="broken_json",
                similarity_score=round(min(0.95, max(0.65, stripped_sim)), 4),
                details=["Candidate wrapped JSON in markdown fences when primary emitted raw JSON."],
                json_diff={"markdown_fence_leak": True, "value_diffs": value_diffs},
            )

        missing, extra, type_mm = _diff_json_trees(p_json, c_json)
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

        if strict_json_values and value_diffs:
            return DiffOutcome(
                status="diverged",
                failure_type="json_value_mismatch",
                similarity_score=0.75,
                details=[f"JSON value drift: {'; '.join(value_diffs[:6])}"],
                json_diff={"missing_keys": [], "extra_keys": extra, "type_mismatches": [], "value_diffs": value_diffs},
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
