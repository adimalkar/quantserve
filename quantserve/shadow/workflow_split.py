"""Deterministic Verified Workflow Split engine (Feature 2).

Replaces opaque ML difficulty routers with deterministic SHA-256 skeleton fingerprinting
over `(system_prompt_skeleton, output_contract, sorted_tool_names, agent_turn_phase)` so
QuantServe can prove 100%-parity workflows per candidate, safely offload ONLY verified
workflows to cheaper models, keep risky & unseen prompt shapes on Primary, and
background-shadow a small slice (default 5%) with automatic auto-revert on regression.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple


_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b")
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_HEX_RE = re.compile(r"\b[0-9a-fA-F]{12,64}\b")
_WORKSPACE_PATH_RE = re.compile(r"(/workspace/[A-Za-z0-9._-]+)")
_REPO_SLUG_RE = re.compile(r"\([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\)")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WS_RE = re.compile(r"\s+")

_READ_TOOLS = frozenset({"read", "read_file", "grep", "grep_files", "glob", "ls", "list_dir", "search_code", "view_image"})
_EDIT_TOOLS = frozenset({"edit", "multiedit", "write", "write_file", "apply_patch", "notebookedit"})
_SHELL_TOOLS = frozenset({"bash", "shell", "shell_command", "exec", "exec_command", "run_command"})


@dataclass(frozen=True)
class WorkflowFingerprint:
    workflow_id: str
    name: str
    contract: str
    tool_count: int
    phase: str


def _normalize_skeleton_text(text: str, max_len: int = 360) -> str:
    """Normalize dynamic entities (timestamps, UUIDs, repo paths, numbers) out of a prompt skeleton."""
    s = (text or "").strip()
    if not s:
        return ""
    s = _ISO_TS_RE.sub("<TS>", s)
    s = _UUID_RE.sub("<UUID>", s)
    s = _WORKSPACE_PATH_RE.sub("/workspace/<REPO>", s)
    s = _REPO_SLUG_RE.sub("(<REPO>)", s)
    s = _HEX_RE.sub("<HEX>", s)
    s = _NUM_RE.sub("<N>", s)
    s = _WS_RE.sub(" ", s).strip().lower()
    return s[:max_len]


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


def _derive_human_name(
    sys_text: str,
    first_user: str,
    contract: str,
    tool_names: List[str],
    phase: str,
) -> str:
    """Derive a concise, readable workflow name without any LLM or ML model."""
    src = (sys_text or first_user or "General Chat").strip()
    # Grab first sentence / clause
    first_line = src.splitlines()[0].strip()
    first_sent = re.split(r"(?<=[.!?:])\s+", first_line, maxsplit=1)[0].strip().rstrip(".:")

    # Strip common boilerplate role lead-ins so the actual task shines
    cleaned = re.sub(
        r"^(?:you are (?:an? )?(?:autonomous )?|act as (?:an? )?|as (?:an? )?|you\s+)",
        "",
        first_sent,
        flags=re.IGNORECASE,
    ).strip()
    # Strip repo-specific paths like "working inside `/workspace/vllm` (vllm-project/vllm)"
    cleaned = re.sub(r"\s+(?:working|operating)\s+inside\s+.*$", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s+for\s+(?:this|production)\s+open-source\s+repositories.*$", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s+with\s+stack\s+traces.*$", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s+performing\s+a\s+thorough\s+", " · ", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s+triaging\s+a\s+", " · ", cleaned, flags=re.IGNORECASE).strip()
    cleaned = _WS_RE.sub(" ", cleaned).strip(" -·,.:;")

    if not cleaned:
        cleaned = "General Workflow"
    # Title-case lightly without mangling acronyms (JSON, PR, SRE, CLI, SQL, API)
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
) -> WorkflowFingerprint:
    """Compute a deterministic `(workflow_id, name, contract, tool_count, phase)` fingerprint."""
    sys_text = _extract_system_text(messages)
    first_user = _extract_first_user_text(messages)
    tool_names = _extract_tool_names(tools)
    contract = _detect_output_contract(sys_text, tool_names, extra_params)
    phase = _detect_agent_turn_phase(messages, bool(tool_names))

    norm_sys = _normalize_skeleton_text(sys_text, max_len=360)
    if not norm_sys:
        norm_sys = "nosys:" + _normalize_skeleton_text(first_user, max_len=120)

    canonical_obj = {
        "v": 1,
        "sys": norm_sys,
        "contract": contract,
        "tools": tool_names,
        "phase": phase,
    }
    digest = hashlib.sha256(json.dumps(canonical_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]
    wf_id = f"wf_{digest}"
    name = _derive_human_name(sys_text, first_user, contract, tool_names, phase)
    return WorkflowFingerprint(
        workflow_id=wf_id,
        name=name,
        contract=contract,
        tool_count=len(tool_names),
        phase=phase,
    )


def evaluate_workflow_eligibility(
    *,
    compared: int,
    matched: int,
    needs_review: int,
    diverged: int,
    errors: int,
    incompatible: int,
    min_samples: int = 4,
    min_parity_pct: float = 100.0,
) -> Tuple[bool, str, float]:
    """Return `(eligible, status, parity_pct)` for a single fingerprinted workflow."""
    parity_pct = round((matched / compared) * 100.0, 1) if compared > 0 else 0.0
    if compared < max(1, int(min_samples)):
        return False, "low_sample", parity_pct
    if diverged > 0 or needs_review > 0 or errors > 0 or incompatible > 0:
        return False, "keep_on_primary", parity_pct
    if parity_pct < float(min_parity_pct):
        return False, "keep_on_primary", parity_pct
    return True, "ready", parity_pct
