"""Deterministic Verified Workflow Split engine (Feature 2).

Replaces opaque ML difficulty routers with deterministic SHA-256 skeleton fingerprinting
over `(full_normalized_system_prompt, output_contract, full_tool_schemas, full_json_schema, agent_turn_phase)`
(or an explicit `X-QuantServe-Workflow` header) so QuantServe can prove 100%-parity workflows
per candidate with strict JSON value parity and graded plain-text verification, safely offload
ONLY verified workflows to cheaper models, keep generic/risky/unseen prompt shapes on Primary,
and background-shadow offloaded turns with automatic auto-revert on regression.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple


_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_WRITTEN_DATE_RE = re.compile(
    r"\b(?:(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|Mon|Tue|Tues|Wed|Thu|Thur|Thurs|Fri|Sat|Sun),?\s+)?"
    r"(?:(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"
    r"|\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{4})\b",
    re.IGNORECASE,
)
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_HEX_RE = re.compile(r"\b[0-9a-fA-F]{12,64}\b")
_WORKSPACE_PATH_RE = re.compile(r"(/workspace/[A-Za-z0-9._-]+)")
_REPO_SLUG_RE = re.compile(r"\([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\)")
_BILLING_HEADER_LINE_RE = re.compile(r"(?im)^\s*x-anthropic-billing-header\s*:[^\n]*$")
_CC_VERSION_RE = re.compile(r"\bcc_version=[A-Za-z0-9._-]+\b")
_CCH_HASH_RE = re.compile(r"\bcch=[A-Za-z0-9._-]+\b")
_DYNAMIC_CONTEXT_TAGS = (
    "context",
    "retrieved_context",
    "rag_context",
    "documents",
    "document_context",
)
_WS_RE = re.compile(r"\s+")

_READ_TOOLS = frozenset({"read", "read_file", "grep", "grep_files", "glob", "ls", "list_dir", "search_code", "view_image"})
_EDIT_TOOLS = frozenset({"edit", "multiedit", "write", "write_file", "apply_patch", "notebookedit"})
_SHELL_TOOLS = frozenset({"bash", "shell", "shell_command", "exec", "exec_command", "run_command"})

# Generic boilerplate system prompts too broad to safely offload across arbitrary tasks (QA-56)
_GENERIC_SYSTEM_PROMPTS = frozenset(
    {
        "you are a helpful assistant",
        "you are a helpful ai assistant",
        "you are an ai assistant",
        "you are an assistant",
        "helpful assistant",
        "act as a helpful assistant",
        "you are a smart assistant",
        "you are a knowledgeable assistant",
        "answer concisely",
        "be concise",
        "be helpful and concise",
        "answer the user's question",
        "reply in json",
        "return json",
        "respond in json",
        "respond with json",
        "return valid json",
        "output json",
    }
)


@dataclass(frozen=True)
class WorkflowFingerprint:
    workflow_id: str
    name: str
    contract: str
    tool_count: int
    phase: str
    is_generic_prompt: bool = False
    is_explicit: bool = False


def _strip_harness_metadata(text: str) -> str:
    """Remove per-prompt harness billing headers (e.g. Claude Code `x-anthropic-billing-header`) before hashing/naming."""
    if not text:
        return ""
    cleaned = _BILLING_HEADER_LINE_RE.sub("", text)
    cleaned = _CC_VERSION_RE.sub("cc_version=<VER>", cleaned)
    cleaned = _CCH_HASH_RE.sub("cch=<HASH>", cleaned)
    return cleaned.strip()


def _replace_dynamic_context_tags(text: str) -> str:
    """Linear-time replacement of dynamic RAG/context XML blocks without backtracking regex."""
    if "<" not in text:
        return text
    out = text
    for tag in _DYNAMIC_CONTEXT_TAGS:
        open_tok = f"<{tag}>"
        close_tok = f"</{tag}>"
        low = out.lower()
        if open_tok not in low:
            continue
        parts: List[str] = []
        pos = 0
        while True:
            start = low.find(open_tok, pos)
            if start == -1:
                parts.append(out[pos:])
                break
            end = low.find(close_tok, start + len(open_tok))
            if end == -1:
                parts.append(out[pos:])
                break
            parts.append(out[pos:start])
            parts.append(f"<{tag}><CONTEXT></{tag}>")
            pos = end + len(close_tok)
        out = "".join(parts)
    return out


def _normalize_skeleton_text(text: str, max_len: Optional[int] = None) -> str:
    """Normalize dynamic entities (timestamps, written dates, UUIDs, repo paths, dynamic RAG tags) WITHOUT dropping rules or numbers."""
    s = _strip_harness_metadata(text or "")
    if not s:
        return ""
    s = _replace_dynamic_context_tags(s)
    s = _ISO_TS_RE.sub("<TS>", s)
    s = _WRITTEN_DATE_RE.sub("<DATE>", s)
    s = _ISO_DATE_RE.sub("<DATE>", s)
    s = _UUID_RE.sub("<UUID>", s)
    s = _WORKSPACE_PATH_RE.sub("/workspace/<REPO>", s)
    s = _REPO_SLUG_RE.sub("(<REPO>)", s)
    s = _HEX_RE.sub("<HEX>", s)
    s = _WS_RE.sub(" ", s).strip().lower()
    return s[:max_len] if max_len is not None else s


def _extract_system_text(messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        if str(m.get("role") or "").lower() in {"system", "developer"}:
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                parts.append(c.strip())
            elif isinstance(c, list):
                txt = " ".join(
                    str(b.get("text") or "")
                    for b in c
                    if isinstance(b, dict) and b.get("type") in {"text", "input_text"}
                ).strip()
                if txt:
                    parts.append(txt)
    return "\n".join(parts)


def _extract_first_user_text(messages: List[Dict[str, Any]]) -> str:
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        if str(m.get("role") or "").lower() == "user":
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                return c.strip()
            if isinstance(c, list):
                txt = " ".join(
                    str(b.get("text") or "")
                    for b in c
                    if isinstance(b, dict) and b.get("type") in {"text", "input_text"}
                ).strip()
                if txt:
                    return txt
    return ""


def _extract_tool_names(tools: Optional[List[Dict[str, Any]]]) -> List[str]:
    names: List[str] = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if isinstance(t.get("function"), dict) and t["function"].get("name"):
            names.append(str(t["function"]["name"]).strip())
        elif t.get("name"):
            names.append(str(t["name"]).strip())
    return sorted(set(n for n in names if n))


def _canonicalize_tools(tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Canonicalize FULL tool definitions (names, descriptions, parameters/input_schema) so schema changes split workflows (QA-56)."""
    normalized: List[Dict[str, Any]] = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if isinstance(t.get("function"), dict):
            fn = t["function"]
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            normalized.append(
                {
                    "name": name,
                    "description": str(fn.get("description") or "").strip(),
                    "parameters": fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {},
                }
            )
        elif t.get("name"):
            name = str(t["name"]).strip()
            schema = t.get("input_schema") if isinstance(t.get("input_schema"), dict) else (
                t.get("parameters") if isinstance(t.get("parameters"), dict) else {}
            )
            normalized.append(
                {
                    "name": name,
                    "description": str(t.get("description") or "").strip(),
                    "parameters": schema,
                }
            )
    normalized.sort(key=lambda item: item["name"])
    return normalized


def _extract_schema_payload(extra_params: Optional[Dict[str, Any]]) -> Optional[Any]:
    """Extract FULL response_format JSON schema definition so adding/modifying fields splits workflows (QA-56)."""
    if not isinstance(extra_params, dict):
        return None
    rf = extra_params.get("response_format")
    if isinstance(rf, dict) and str(rf.get("type") or "").strip().lower() == "json_schema":
        return rf.get("json_schema")
    return None


def _detect_output_contract(
    sys_text: str,
    tools_names: List[str],
    extra_params: Optional[Dict[str, Any]],
) -> str:
    ep = extra_params if isinstance(extra_params, dict) else {}
    rf = ep.get("response_format")
    if isinstance(rf, dict):
        rtype = str(rf.get("type") or "").strip().lower()
        if rtype == "json_schema":
            js = rf.get("json_schema") if isinstance(rf.get("json_schema"), dict) else {}
            sname = str(js.get("name") or "schema").strip()
            return f"json_schema:{sname}"
        if rtype == "json_object":
            return "json_object"
    if tools_names:
        return "tools"
    low = sys_text.lower()
    if "json" in low and any(k in low for k in ("only", "strict", "raw json", "json object", "reply with")):
        return "raw_json"
    return "text"


def _is_generic_system_prompt(
    norm_sys: str,
    *,
    contract: str,
    tool_count: int,
    has_explicit_workflow: bool,
) -> bool:
    """Return True when the prompt shape is too generic to safely treat future requests as the same task (QA-56)."""
    if has_explicit_workflow or tool_count > 0 or contract.startswith("json_schema:"):
        return False
    stripped = norm_sys.strip(" .!?:;\"'")
    if not stripped:
        return True
    if stripped in _GENERIC_SYSTEM_PROMPTS:
        return True
    for base in _GENERIC_SYSTEM_PROMPTS:
        if stripped == base or (stripped.startswith(base) and len(stripped) <= len(base) + 18):
            return True
    return False


def _detect_agent_turn_phase(messages: List[Dict[str, Any]], has_tools: bool) -> str:
    """Deterministically classify agent conversation turn phase from prior assistant/tool messages."""
    if not has_tools:
        return "single"
    last_tool_name: Optional[str] = None
    has_any_tool_result = False
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "").lower()
        if role == "assistant" and isinstance(m.get("tool_calls"), list) and m["tool_calls"]:
            tc_last = m["tool_calls"][-1]
            if isinstance(tc_last, dict):
                fn = tc_last.get("function") if isinstance(tc_last.get("function"), dict) else tc_last
                if fn.get("name"):
                    last_tool_name = str(fn["name"]).strip().lower()
        elif role == "tool":
            has_any_tool_result = True

    if not has_any_tool_result and last_tool_name is None:
        return "initial"
    if last_tool_name in _READ_TOOLS:
        return "post_read"
    if last_tool_name in _EDIT_TOOLS:
        return "post_edit"
    if last_tool_name in _SHELL_TOOLS:
        return "post_shell"
    return "followup"


def _strip_clause_marker(text: str, marker: str) -> str:
    """Linear-time case-insensitive clause truncation (avoids polynomial ReDoS on uncontrolled strings)."""
    idx = text.lower().find(marker)
    return text[:idx].strip() if idx >= 0 else text


def _replace_clause_marker(text: str, marker: str, replacement: str) -> str:
    idx = text.lower().find(marker)
    if idx < 0:
        return text
    return (text[:idx] + replacement + text[idx + len(marker):]).strip()


def _derive_human_name(
    sys_text: str,
    first_user: str,
    contract: str,
    tool_names: List[str],
    phase: str,
    explicit_workflow: Optional[str] = None,
) -> str:
    """Derive a concise, readable workflow name in strictly linear time (zero LLM/ML, zero ReDoS)."""
    if explicit_workflow and explicit_workflow.strip():
        base = explicit_workflow.strip()[:44]
    else:
        clean_sys = _strip_harness_metadata(sys_text)
        src = (clean_sys or first_user or "General Chat").strip()
        first_line = src.splitlines()[0].strip() if src else "General Chat"
        # Cap length immediately so all subsequent string operations are bounded O(1)
        first_line = first_line[:240]
        first_sent = first_line
        for sep in (". ", "! ", "? ", ": "):
            pos = first_sent.find(sep)
            if 0 < pos < len(first_sent):
                first_sent = first_sent[:pos]
        first_sent = first_sent.strip().rstrip(".:")

        # Strip common boilerplate role lead-ins using simple prefix checks (linear time)
        cleaned = first_sent
        for lead in (
            "you are an autonomous ",
            "you are a ",
            "you are an ",
            "you are ",
            "act as a ",
            "act as an ",
            "act as ",
            "as a ",
            "as an ",
            "you ",
        ):
            if cleaned.lower().startswith(lead):
                cleaned = cleaned[len(lead):].strip()
                break

        for marker in (
            " working inside ",
            " operating inside ",
            " for this open-source repositories",
            " for production open-source repositories",
            " with stack traces",
        ):
            cleaned = _strip_clause_marker(cleaned, marker)
        cleaned = _replace_clause_marker(cleaned, " performing a thorough ", " · ")
        cleaned = _replace_clause_marker(cleaned, " triaging a ", " · ")
        cleaned = " ".join(cleaned.split()).strip(" -·,.:;")

        if not cleaned:
            cleaned = "General Workflow"
        words = cleaned.split()
        titled_words: List[str] = []
        for w in words[:7]:
            if w.isupper() or any(ch.isupper() for ch in w[1:]):
                titled_words.append(w)
            else:
                titled_words.append(w.capitalize())
        base = " ".join(titled_words)
        if len(base) > 44:
            base = base[:41].rstrip() + "…"

    phase_labels = {
        "initial": "Initial",
        "post_read": "Post-Read",
        "post_edit": "Post-Edit",
        "post_shell": "Post-Shell",
        "followup": "Follow-Up",
    }
    if tool_names:
        p_lbl = phase_labels.get(phase, "")
        suffix = f"{p_lbl}, {len(tool_names)} tools" if p_lbl else f"{len(tool_names)} tools"
        return f"{base} ({suffix})"
    if contract == "json_object":
        return f"{base} (JSON)"
    if contract.startswith("json_schema:"):
        return f"{base} (JSON Schema)"
    if contract == "raw_json":
        return f"{base} (Raw JSON)"
    return f"{base} (Text)"


def fingerprint_workflow(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    extra_params: Optional[Dict[str, Any]] = None,
    explicit_workflow: Optional[str] = None,
) -> WorkflowFingerprint:
    """Compute a deterministic `(workflow_id, name, contract, tool_count, phase, is_generic_prompt)` fingerprint."""
    sys_text = _extract_system_text(messages)
    first_user = _extract_first_user_text(messages)
    tool_names = _extract_tool_names(tools)
    canon_tools = _canonicalize_tools(tools)
    schema_payload = _extract_schema_payload(extra_params)
    contract = _detect_output_contract(_strip_harness_metadata(sys_text), tool_names, extra_params)
    phase = _detect_agent_turn_phase(messages, bool(tool_names))

    exp_clean = (explicit_workflow or "").strip()[:64] or None
    norm_sys = _normalize_skeleton_text(sys_text)

    if exp_clean:
        canonical_obj: Dict[str, Any] = {
            "v": 2,
            "explicit": exp_clean.lower(),
            "contract": contract,
            "tools": canon_tools,
            "schema": schema_payload,
            "phase": phase,
        }
        prefix = "wfx_"
        is_generic = False
    else:
        sys_key = norm_sys if norm_sys else ("nosys:" + _normalize_skeleton_text(first_user, max_len=240))
        canonical_obj = {
            "v": 2,
            "sys": sys_key,
            "contract": contract,
            "tools": canon_tools,
            "schema": schema_payload,
            "phase": phase,
        }
        prefix = "wf_"
        is_generic = _is_generic_system_prompt(
            norm_sys,
            contract=contract,
            tool_count=len(tool_names),
            has_explicit_workflow=False,
        )

    digest = hashlib.sha256(json.dumps(canonical_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]
    wf_id = f"{prefix}{digest}"
    name = _derive_human_name(sys_text, first_user, contract, tool_names, phase, explicit_workflow=exp_clean)
    return WorkflowFingerprint(
        workflow_id=wf_id,
        name=name,
        contract=contract,
        tool_count=len(tool_names),
        phase=phase,
        is_generic_prompt=is_generic,
        is_explicit=bool(exp_clean),
    )


def wilson_interval_pct(matched: int, compared: int, z: float = 1.96) -> Tuple[float, float]:
    """Return 95% Wilson score confidence interval `(low_pct, high_pct)` for binomial parity (QA-62)."""
    if compared <= 0:
        return 0.0, 0.0
    n = float(compared)
    p = max(0.0, min(1.0, float(matched) / n))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    low = max(0.0, min(1.0, center - half)) * 100.0
    high = max(0.0, min(1.0, center + half)) * 100.0
    return round(low, 1), round(high, 1)


def evaluate_workflow_eligibility(
    *,
    compared: int,
    matched: int,
    needs_review: int,
    diverged: int,
    errors: int,
    incompatible: int,
    min_samples: int = 20,
    min_parity_pct: float = 98.0,
    is_generic_prompt: bool = False,
    ungraded_text: int = 0,
    contract: str = "text",
    has_dangerous_mismatch: bool = False,
    aa_parity_pct: Optional[float] = None,
    aa_compared: int = 0,
    aa_diverged: int = 0,
) -> Tuple[bool, str, float]:
    """Return `(eligible, status, parity_pct)` for a single fingerprinted workflow (QA-62)."""
    parity_pct = round((matched / compared) * 100.0, 1) if compared > 0 else 0.0
    if is_generic_prompt:
        return False, "generic_prompt", parity_pct
    if errors > 0 or incompatible > 0 or has_dangerous_mismatch:
        return False, "keep_on_primary", parity_pct
    if contract == "text" and ungraded_text > 0:
        return False, "needs_grading", parity_pct
    req_samples = max(1, int(min_samples))
    eff_min = float(min_parity_pct)

    # QA-62: When Primary A/A baseline has solid evidence (>=10 samples, >=75% ceiling, 0 hard divergences),
    # compare candidate parity against Primary's own self-consistency ceiling instead of demanding 100%.
    aa_adjusted = (
        aa_parity_pct is not None
        and aa_compared >= 10
        and float(aa_parity_pct) >= 75.0
        and aa_diverged == 0
        and diverged == 0
    )
    if aa_adjusted:
        eff_min = min(eff_min, float(aa_parity_pct))
        if compared < req_samples:
            return False, "low_sample", parity_pct
        if parity_pct >= eff_min:
            return True, "ready", parity_pct
        return False, "keep_on_primary", parity_pct

    # If hard divergences already make reaching eff_min impossible even at req_samples, flag keep_on_primary immediately.
    if diverged > 0 and compared > 0:
        max_possible_at_req = ((matched + max(0, req_samples - compared)) / float(max(compared, req_samples))) * 100.0
        if max_possible_at_req < eff_min:
            return False, "keep_on_primary", parity_pct

    if compared < req_samples:
        return False, "low_sample", parity_pct

    if eff_min >= 100.0 and (diverged > 0 or needs_review > 0):
        return False, "keep_on_primary", parity_pct
    if parity_pct < eff_min:
        return False, "keep_on_primary", parity_pct
    # QA-62: Guard against lucky small-sample passes when default threshold (>=20) is active
    ci_low, _ci_high = wilson_interval_pct(matched, compared)
    if req_samples >= 20 and ci_low < 80.0:
        return False, "low_sample", parity_pct
    return True, "ready", parity_pct
