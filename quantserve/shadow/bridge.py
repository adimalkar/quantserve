"""1-Click Auto-Bridge: deterministic candidate compatibility adapter synthesized & proven from shadow evidence."""
from __future__ import annotations

import asyncio
import copy
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from quantserve.shadow.config import BridgeProfile, EndpointTarget, ShadowConfig
from quantserve.shadow.diff_engine import _try_parse_json, compare_outputs
from quantserve.shadow.store import CaptureStore, _effective_diff

# Known request parameters commonly rejected by open-weight / third-party OpenAI-compatible servers
_KNOWN_DROPPABLE_PARAMS = (
    "reasoning_effort",
    "store",
    "stream_options",
    "parallel_tool_calls",
    "service_tier",
    "metadata",
    "prediction",
    "audio",
    "modalities",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "max_completion_tokens",
    "response_format",
    "tool_choice",
    "user",
)

_TOOL_CALL_XML_RE = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", re.IGNORECASE)
_FUNCTION_TAG_RE = re.compile(r"<function=([A-Za-z0-9_.\-]+)>\s*(\{[\s\S]*?\})\s*</function>", re.IGNORECASE)
_MISTRAL_TOOL_CALLS_RE = re.compile(r"\[TOOL_CALLS\]\s*(\[[\s\S]*?\]|\{[\s\S]*?\})", re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json|JSON)?\s*\n([\s\S]*?)\n```")
_INT_STR_RE = re.compile(r"^-?\d+$")
_NUM_STR_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_CURRENCY_PREFIX_RE = re.compile(r"^[$€£¥]\s*")


# =============================================================================
# 1. Pure-Python Ground-Truth JSON Schema Inference
# =============================================================================

def _json_type_name(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int):
        return "integer"
    if isinstance(val, float):
        return "number"
    if isinstance(val, str):
        return "string"
    if isinstance(val, list):
        return "array"
    if isinstance(val, dict):
        return "object"
    return "string"


def _merge_schemas(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    ta = a.get("type")
    tb = b.get("type")

    if ta == "object" and tb == "object":
        props_a = a.get("properties") or {}
        props_b = b.get("properties") or {}
        merged_props: Dict[str, Any] = {}
        for k in sorted(set(props_a) | set(props_b)):
            if k in props_a and k in props_b:
                merged_props[k] = _merge_schemas(props_a[k], props_b[k])
            elif k in props_a:
                merged_props[k] = copy.deepcopy(props_a[k])
            else:
                merged_props[k] = copy.deepcopy(props_b[k])
        req_a = set(a.get("required") or [])
        req_b = set(b.get("required") or [])
        out: Dict[str, Any] = {"type": "object", "properties": merged_props}
        req = sorted(req_a & req_b)
        if req:
            out["required"] = req
        out["additionalProperties"] = False
        return out

    if ta == "array" and tb == "array":
        ia = a.get("items")
        ib = b.get("items")
        out_arr: Dict[str, Any] = {"type": "array"}
        if ia and ib:
            out_arr["items"] = _merge_schemas(ia, ib)
        elif ia or ib:
            out_arr["items"] = copy.deepcopy(ia or ib)
        return out_arr

    types_a = set(ta) if isinstance(ta, list) else ({ta} if ta else set())
    types_b = set(tb) if isinstance(tb, list) else ({tb} if tb else set())
    union = types_a | types_b
    if "integer" in union and "number" in union:
        union.discard("integer")
    if len(union) == 1:
        return {"type": next(iter(union))}
    return {"type": sorted(union)}


def _infer_value_schema(val: Any) -> Dict[str, Any]:
    t = _json_type_name(val)
    if t == "object":
        props = {str(k): _infer_value_schema(v) for k, v in sorted(val.items())}
        out: Dict[str, Any] = {"type": "object", "properties": props, "additionalProperties": False}
        if props:
            out["required"] = sorted(props.keys())
        return out
    if t == "array":
        out_arr: Dict[str, Any] = {"type": "array"}
        if val:
            item_schema = _infer_value_schema(val[0])
            for elem in val[1:16]:
                item_schema = _merge_schemas(item_schema, _infer_value_schema(elem))
            out_arr["items"] = item_schema
        return out_arr
    return {"type": t}


def infer_json_schema_from_samples(samples: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Infer a strict JSON Schema from Primary's ground-truth JSON object samples.

    Returns None when samples come from unrelated endpoints (top-level key overlap < 50%)
    so a single schema is never wrongly forced onto heterogeneous JSON routes.
    """
    dict_samples = [s for s in samples if isinstance(s, dict) and s]
    if not dict_samples:
        return None
    if len(dict_samples) >= 2:
        key_sets = [set(s.keys()) for s in dict_samples]
        common = set.intersection(*key_sets)
        all_keys = set.union(*key_sets)
        if not common or (len(common) / max(1, len(all_keys))) < 0.5:
            return None

    schema = _infer_value_schema(dict_samples[0])
    for sample in dict_samples[1:]:
        schema = _merge_schemas(schema, _infer_value_schema(sample))
    return schema


# =============================================================================
# 2. Wire-Level Response Healers (Tool Markup & JSON Fences / Type Coercion)
# =============================================================================

def _extract_allowed_tool_names(tools: Optional[Sequence[Dict[str, Any]]]) -> Set[str]:
    names: Set[str] = set()
    if not tools:
        return names
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            names.add(str(fn["name"]))
        elif t.get("name"):
            names.add(str(t["name"]))
    return names


def _build_openai_tool_call(name: str, arguments: Any, idx: int) -> Dict[str, Any]:
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
            args_str = json.dumps(parsed, separators=(",", ":"))
        except json.JSONDecodeError:
            args_str = arguments
    elif isinstance(arguments, dict):
        args_str = json.dumps(arguments, separators=(",", ":"))
    else:
        args_str = "{}"
    return {
        "id": f"call_bridge_{idx}",
        "type": "function",
        "function": {"name": name, "arguments": args_str},
    }


def extract_leaked_tool_calls(
    content: str,
    allowed_tool_names: Optional[Set[str]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Transpile leaked `<tool_call>`, `<function=...>`, or `[TOOL_CALLS]` text into native OpenAI tool_calls."""
    if not content or not content.strip():
        return content, []

    found: List[Dict[str, Any]] = []
    cleaned = content

    def _accept_name(name: str) -> bool:
        if not name or not isinstance(name, str):
            return False
        if allowed_tool_names:
            return name in allowed_tool_names
        return True

    # 1. <tool_call>{...}</tool_call> (Qwen / Hermes / llama.cpp)
    xml_matches = list(_TOOL_CALL_XML_RE.finditer(cleaned))
    if xml_matches:
        for m in xml_matches:
            try:
                obj = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("name"), str) and _accept_name(obj["name"]):
                args = obj.get("arguments", obj.get("parameters", {}))
                found.append(_build_openai_tool_call(obj["name"], args, len(found)))
        if found:
            cleaned = _TOOL_CALL_XML_RE.sub("", cleaned).strip()
            return cleaned, found

    # 2. <function=tool_name>{...}</function> (Llama / Groq)
    fn_matches = list(_FUNCTION_TAG_RE.finditer(cleaned))
    if fn_matches:
        for m in fn_matches:
            name = m.group(1).strip()
            if not _accept_name(name):
                continue
            try:
                args = json.loads(m.group(2))
            except json.JSONDecodeError:
                continue
            found.append(_build_openai_tool_call(name, args, len(found)))
        if found:
            cleaned = _FUNCTION_TAG_RE.sub("", cleaned).strip()
            return cleaned, found

    # 3. [TOOL_CALLS] [...] or {...} (Mistral)
    m_match = _MISTRAL_TOOL_CALLS_RE.search(cleaned)
    if m_match:
        try:
            raw_obj = json.loads(m_match.group(1))
            items = raw_obj if isinstance(raw_obj, list) else ([raw_obj] if isinstance(raw_obj, dict) else [])
            for obj in items:
                if isinstance(obj, dict) and isinstance(obj.get("name"), str) and _accept_name(obj["name"]):
                    args = obj.get("arguments", obj.get("parameters", {}))
                    found.append(_build_openai_tool_call(obj["name"], args, len(found)))
            if found:
                cleaned = _MISTRAL_TOOL_CALLS_RE.sub("", cleaned).strip()
                return cleaned, found
        except json.JSONDecodeError:
            pass

    # 4. Bare JSON tool-call object when allowed_tool_names explicitly confirms it
    if allowed_tool_names:
        parsed, _wrapped = _try_parse_json(cleaned)
        if isinstance(parsed, dict) and isinstance(parsed.get("name"), str) and parsed["name"] in allowed_tool_names:
            if "arguments" in parsed or "parameters" in parsed:
                args = parsed.get("arguments", parsed.get("parameters", {}))
                found.append(_build_openai_tool_call(parsed["name"], args, 0))
                return "", found

    return content, []


def _coerce_value_to_schema(val: Any, schema: Dict[str, Any]) -> Tuple[Any, bool]:
    """Safely coerce scalar stringified values (e.g. '42' -> 42, 'true' -> True) matching schema."""
    expected_t = schema.get("type")
    expected_types = set(expected_t) if isinstance(expected_t, list) else ({expected_t} if expected_t else set())

    if isinstance(val, dict) and "object" in expected_types:
        props = schema.get("properties") or {}
        changed = False
        new_d: Dict[str, Any] = {}
        for k, v in val.items():
            if k in props and isinstance(props[k], dict):
                nv, ch = _coerce_value_to_schema(v, props[k])
                new_d[k] = nv
                changed = changed or ch
            else:
                new_d[k] = v
        return new_d, changed

    if isinstance(val, list) and "array" in expected_types:
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            changed = False
            new_l = []
            for elem in val:
                ne, ch = _coerce_value_to_schema(elem, item_schema)
                new_l.append(ne)
                changed = changed or ch
            return new_l, changed
        return val, False

    if isinstance(val, str):
        s = val.strip()
        s_num = _CURRENCY_PREFIX_RE.sub("", s).replace(",", "")
        if "integer" in expected_types and "string" not in expected_types and _INT_STR_RE.match(s_num):
            return int(s_num), True
        if "number" in expected_types and "string" not in expected_types and _NUM_STR_RE.match(s_num):
            return (int(s_num) if _INT_STR_RE.match(s_num) else float(s_num)), True
        if "boolean" in expected_types and "string" not in expected_types:
            if s.lower() == "true":
                return True, True
            if s.lower() == "false":
                return False, True
        if "null" in expected_types and "string" not in expected_types and s.lower() in {"null", "none", ""}:
            return None, True

    if isinstance(val, (int, float)) and not isinstance(val, bool) and expected_types == {"string"}:
        return str(val), True

    return val, False


def _extract_embedded_json(text: str) -> Tuple[Optional[Any], bool]:
    """Extract JSON from fenced blocks or short conversational preambles/postambles."""
    parsed, wrapped = _try_parse_json(text)
    if parsed is not None:
        return parsed, wrapped

    fenced = _FENCED_JSON_RE.search(text)
    if fenced:
        try:
            return json.loads(fenced.group(1).strip()), True
        except json.JSONDecodeError:
            pass

    # Look for a single top-level JSON object/array wrapped in short conversational filler
    first_obj = text.find("{")
    last_obj = text.rfind("}")
    if 0 <= first_obj < last_obj:
        snippet = text[first_obj : last_obj + 1].strip()
        try:
            return json.loads(snippet), True
        except json.JSONDecodeError:
            pass

    first_arr = text.find("[")
    last_arr = text.rfind("]")
    if 0 <= first_arr < last_arr:
        snippet = text[first_arr : last_arr + 1].strip()
        try:
            return json.loads(snippet), True
        except json.JSONDecodeError:
            pass

    return None, False


def heal_json_output(
    content: str,
    expected_schema: Optional[Dict[str, Any]] = None,
    strip_fences: bool = True,
    coerce_types: bool = False,
) -> Tuple[str, List[str]]:
    """Strip markdown JSON fences/filler and optionally coerce stringified scalar types."""
    if not content or not content.strip():
        return content, []

    repairs: List[str] = []
    parsed, had_wrapper = _extract_embedded_json(content) if strip_fences else _try_parse_json(content)
    if parsed is None:
        return content, []

    if had_wrapper and strip_fences:
        repairs.append("stripped_json_fence")

    if coerce_types and expected_schema:
        coerced, did_coerce = _coerce_value_to_schema(parsed, expected_schema)
        if did_coerce:
            parsed = coerced
            repairs.append("coerced_json_types")

    if not repairs:
        return content, []
    return json.dumps(parsed, separators=(",", ":")), repairs


# =============================================================================
# 3. Live Request & Response Application Helpers
# =============================================================================

def _extract_schema_from_response_format(response_format: Optional[Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(response_format, dict):
        return None
    if response_format.get("type") == "json_schema":
        js = response_format.get("json_schema")
        if isinstance(js, dict) and isinstance(js.get("schema"), dict):
            return js["schema"]
    return None


def apply_bridge_to_request(
    bridge: Optional[BridgeProfile],
    messages: List[Dict[str, Any]],
    extra_params: Optional[Dict[str, Any]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: Optional[int] = None,
    response_format: Optional[Any] = None,
    *,
    force: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Optional[int], Optional[Any], List[str]]:
    """Apply request-side candidate shims on copies (never mutating Primary or caller dicts)."""
    new_messages = [dict(m) if isinstance(m, dict) else m for m in messages]
    new_extra = dict(extra_params) if isinstance(extra_params, dict) else {}
    new_max_tokens = max_tokens
    new_rf = response_format if response_format is not None else new_extra.get("response_format")
    applied: List[str] = []

    if bridge is None or (not force and not bridge.is_active()):
        return new_messages, new_extra, new_max_tokens, response_format, applied

    # 1. Strip unsupported parameters that caused HTTP 4xx on this candidate
    for p in bridge.drop_params:
        if p in new_extra:
            new_extra.pop(p, None)
            applied.append(f"drop_param:{p}")
        if p == "response_format" and new_rf is not None:
            new_rf = None
            applied.append("drop_param:response_format")

    # 2. Thinking-token max_tokens headroom
    if bridge.min_max_tokens is not None:
        floor = int(bridge.min_max_tokens)
        if new_max_tokens is not None and new_max_tokens < floor:
            new_max_tokens = floor
            applied.append(f"min_max_tokens:{floor}")
        if isinstance(new_extra.get("max_tokens"), int) and new_extra["max_tokens"] < floor:
            new_extra["max_tokens"] = floor
            applied.append(f"min_max_tokens:{floor}")
        if isinstance(new_extra.get("max_completion_tokens"), int) and new_extra["max_completion_tokens"] < floor:
            new_extra["max_completion_tokens"] = floor
            applied.append(f"min_max_tokens:{floor}")

    # 3. Ground-truth JSON schema injection (only when no tools & caller didn't specify response_format)
    if (
        bridge.inject_json_schema
        and bridge.inferred_json_schema
        and not tools
        and new_rf is None
        and "response_format" not in bridge.drop_params
    ):
        new_rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "quantserve_inferred",
                "strict": True,
                "schema": bridge.inferred_json_schema,
            },
        }
        new_extra["response_format"] = new_rf
        applied.append("inject_json_schema")

    # 4. Candidate-only concise formatting overlay (never touches Primary)
    overlay = (bridge.system_overlay or "").strip()
    if overlay:
        sys_idx = next((i for i, m in enumerate(new_messages) if isinstance(m, dict) and m.get("role") == "system"), None)
        if sys_idx is not None:
            existing = new_messages[sys_idx].get("content")
            if isinstance(existing, str):
                if overlay not in existing:
                    new_messages[sys_idx]["content"] = f"{existing.rstrip()}\n\n{overlay}" if existing.strip() else overlay
                    applied.append("system_overlay")
            elif isinstance(existing, list):
                new_messages[sys_idx]["content"] = [*existing, {"type": "text", "text": overlay}]
                applied.append("system_overlay")
        else:
            new_messages.insert(0, {"role": "system", "content": overlay})
            applied.append("system_overlay")

    out_rf = new_rf if (response_format is not None or "inject_json_schema" in applied) else None
    if "drop_param:response_format" in applied:
        out_rf = None
    return new_messages, new_extra, new_max_tokens, out_rf, applied


def _extract_tool_param_schemas(tools: Optional[Sequence[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    schemas: Dict[str, Dict[str, Any]] = {}
    if not tools:
        return schemas
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function")
        if isinstance(fn, dict) and fn.get("name") and isinstance(fn.get("parameters"), dict):
            schemas[str(fn["name"])] = fn["parameters"]
        elif t.get("name") and isinstance(t.get("input_schema"), dict):
            schemas[str(t["name"])] = t["input_schema"]
    return schemas


def _coerce_tool_call_arguments(
    tool_calls: List[Dict[str, Any]],
    tools: Optional[Sequence[Dict[str, Any]]],
) -> Tuple[List[Dict[str, Any]], bool]:
    param_schemas = _extract_tool_param_schemas(tools)
    if not param_schemas or not tool_calls:
        return tool_calls, False
    any_changed = False
    out: List[Dict[str, Any]] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            out.append(tc)
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict) or str(fn.get("name") or "") not in param_schemas:
            out.append(tc)
            continue
        schema = param_schemas[str(fn["name"])]
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                out.append(tc)
                continue
        elif isinstance(raw_args, dict):
            parsed = raw_args
        else:
            out.append(tc)
            continue
        coerced, ch = _coerce_value_to_schema(parsed, {"type": "object", **schema})
        if ch:
            any_changed = True
            new_tc = copy.deepcopy(tc)
            new_tc["function"]["arguments"] = json.dumps(coerced, separators=(",", ":"))
            out.append(new_tc)
        else:
            out.append(tc)
    return out, any_changed


def apply_bridge_to_response(
    bridge: Optional[BridgeProfile],
    content: str,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    *,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    expected_schema: Optional[Dict[str, Any]] = None,
    response_format: Optional[Any] = None,
    expect_json: bool = False,
    force: bool = False,
) -> Tuple[str, List[Dict[str, Any]], List[str]]:
    """Apply wire-level response repairs (tool markup transpiler, JSON fence stripping, scalar coercion)."""
    tc_list = list(tool_calls) if isinstance(tool_calls, list) else []
    applied: List[str] = []

    if bridge is None or (not force and not bridge.is_active()):
        return content, tc_list, applied

    out_content = content or ""

    # 1. Transpile leaked <tool_call> / <function=...> / [TOOL_CALLS] into structured tool_calls
    if bridge.parse_tool_markup and not tc_list and out_content.strip():
        allowed = _extract_allowed_tool_names(tools)
        cleaned, extracted = extract_leaked_tool_calls(out_content, allowed_tool_names=allowed or None)
        if extracted:
            out_content = cleaned
            tc_list = extracted
            applied.append("parse_tool_markup")

    # 1b. Coerce tool_call argument scalar types against declared tool parameter schemas (e.g. "$49.50" -> 49.5)
    if bridge.coerce_json_types and tc_list and tools:
        tc_coerced, did_tc = _coerce_tool_call_arguments(tc_list, tools)
        if did_tc:
            tc_list = tc_coerced
            applied.append("coerced_tool_args")

    # 2. Strip JSON fences / preamble and safely coerce schema-mismatched scalar types
    schema = (
        expected_schema
        or _extract_schema_from_response_format(response_format)
        or (bridge.inferred_json_schema if bridge.inject_json_schema else None)
    )
    wants_json = (
        expect_json
        or schema is not None
        or (isinstance(response_format, dict) and response_format.get("type") in {"json_object", "json_schema"})
        or out_content.lstrip().startswith("```json")
        or out_content.lstrip().startswith("```JSON")
    )
    if (bridge.strip_json_fences or bridge.coerce_json_types) and not tc_list and out_content.strip() and wants_json:
        healed, json_repairs = heal_json_output(
            out_content,
            expected_schema=schema,
            strip_fences=bridge.strip_json_fences,
            coerce_types=bridge.coerce_json_types,
        )
        if json_repairs:
            out_content = healed
            applied.extend(json_repairs)

    return out_content, tc_list, applied


# =============================================================================
# 4. Synthesis from SQLite Shadow Evidence & $0 Replay Proof
# =============================================================================

def _detect_rejected_params_from_error(error_text: str, extra_params: Dict[str, Any]) -> List[str]:
    low = (error_text or "").lower()
    if not low:
        return []
    found: List[str] = []
    # 1. Direct match against keys actually sent on that request
    for key in extra_params.keys():
        if key.lower() in low:
            found.append(key)
    # 2. Fallback match against well-known droppable OpenAI parameters mentioned in the error
    for key in _KNOWN_DROPPABLE_PARAMS:
        if key in low and key not in found:
            found.append(key)
    return found


def synthesize_bridge_profile(
    store: CaptureStore,
    candidate_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministically synthesize a Candidate BridgeProfile from captured shadow failures."""
    labels = store.list_candidate_labels()
    active_label = candidate_label if (candidate_label in labels) else (labels[0] if labels else None)
    if not active_label:
        return {
            "candidate": None,
            "profile": BridgeProfile(enabled=False),
            "fixable_capture_ids": [],
            "observed_failure_counts": {},
        }

    with store._lock:
        rows = store._conn.execute(
            """
            SELECT
                c.id AS capture_id, c.session_tag, c.messages_json, c.tools_json,
                c.temperature, c.extra_params_json, c.primary_content, c.primary_tool_calls_json,
                c.primary_e2e_ms,
                s.candidate_label, s.candidate_url, s.candidate_model, s.content AS cand_content,
                s.tool_calls_json AS cand_tool_calls_json, s.e2e_ms AS cand_e2e_ms,
                s.status AS cand_http_status, s.error AS cand_error,
                s.diff_status, s.failure_type, s.diff_details_json, s.human_verdict
            FROM shadow_results s
            JOIN captures c ON c.id = s.capture_id
            WHERE s.candidate_label = ?
            ORDER BY c.created_at DESC
            """,
            (active_label,),
        ).fetchall()

    drop_params: List[str] = []
    min_max_tokens: Optional[int] = None
    parse_tool_markup = False
    strip_json_fences = False
    coerce_json_types = False
    primary_json_samples: List[Dict[str, Any]] = []
    missing_keys_seen: List[str] = []
    type_mismatches_seen: List[str] = []
    rationale: List[str] = []
    fixable_ids: List[str] = []
    failure_counts: Dict[str, int] = {}

    for r in rows:
        eff, ft = _effective_diff(r)
        if eff in {"match", "untested"}:
            continue

        failure_counts[ft] = failure_counts.get(ft, 0) + 1
        cid = str(r["capture_id"])
        extras = json.loads(r["extra_params_json"]) if r["extra_params_json"] else {}
        dd = json.loads(r["diff_details_json"] or "{}")
        details_blob = " ".join(str(x) for x in (dd.get("details") or []))

        if eff == "incompatible" or ft == "request_incompatible":
            bad_params = _detect_rejected_params_from_error(str(r["cand_error"] or ""), extras)
            for bp in bad_params:
                if bp not in drop_params:
                    drop_params.append(bp)
            if bad_params:
                fixable_ids.append(cid)

        elif ft == "empty_output":
            if "finish_reason=length" in details_blob.lower() or "reasoning" in details_blob.lower() or "max_tokens" in details_blob.lower():
                req_mt = extras.get("max_tokens") or extras.get("max_completion_tokens") or 512
                try:
                    target_mt = min(8192, max(2048, int(req_mt) * 4))
                except (TypeError, ValueError):
                    target_mt = 2048
                min_max_tokens = max(min_max_tokens or 0, target_mt)
                fixable_ids.append(cid)

        elif ft == "tool_markup_leak":
            parse_tool_markup = True
            fixable_ids.append(cid)

        elif ft == "tool_arg_mismatch":
            coerce_json_types = True
            fixable_ids.append(cid)

        elif ft in {"broken_json", "missing_json_key", "json_type_mismatch", "json_value_mismatch"}:
            strip_json_fences = True
            p_parsed, _ = _try_parse_json(str(r["primary_content"] or ""))
            if isinstance(p_parsed, dict):
                primary_json_samples.append(p_parsed)
            jdiff = dd.get("json_diff") or {}
            for mk in jdiff.get("missing_keys") or []:
                if str(mk) not in missing_keys_seen:
                    missing_keys_seen.append(str(mk))
            for tm in jdiff.get("type_mismatches") or []:
                if str(tm) not in type_mismatches_seen:
                    type_mismatches_seen.append(str(tm))
            if ft in {"json_type_mismatch", "broken_json"}:
                coerce_json_types = True
            fixable_ids.append(cid)

    inferred_schema = infer_json_schema_from_samples(primary_json_samples)
    inject_json_schema = inferred_schema is not None and "response_format" not in drop_params

    overlay_parts: List[str] = []
    if parse_tool_markup:
        overlay_parts.append("Invoke tools using native structured tool_calls only; never print raw <tool_call> XML tags in text.")
    if missing_keys_seen:
        keys_str = ", ".join(missing_keys_seen[:8])
        overlay_parts.append(f"When returning JSON, include all required keys ({keys_str}) with exact schema types and no markdown fences.")
    elif strip_json_fences or coerce_json_types:
        overlay_parts.append("When returning JSON, output raw valid JSON only (no markdown code fences) and match exact numeric/boolean types.")
    system_overlay = " ".join(overlay_parts) if overlay_parts else None

    if drop_params:
        rationale.append(f"Drop candidate-rejected request param(s): {', '.join(drop_params)} ({failure_counts.get('request_incompatible', 0)} HTTP 4xx).")
    if min_max_tokens is not None:
        rationale.append(f"Raise min max_tokens to {min_max_tokens} to prevent thinking-token truncation ({failure_counts.get('empty_output', 0)} empty output).")
    if parse_tool_markup:
        rationale.append(f"Transpile leaked <tool_call>/XML markup into native tool_calls ({failure_counts.get('tool_markup_leak', 0)} leak(s)).")
    if inject_json_schema:
        req_keys = (inferred_schema or {}).get("required") or []
        rationale.append(f"Inject ground-truth JSON Schema ({len(req_keys)} required key(s)) via constrained response_format.")
    if strip_json_fences:
        rationale.append("Strip markdown ```json fences & conversational preambles around JSON outputs.")
    if coerce_json_types:
        rationale.append("Coerce stringified numeric/boolean scalars to match expected JSON & tool parameter schemas.")
    if system_overlay:
        rationale.append("Attach candidate-only formatting overlay (Primary prompt & cache untouched).")

    profile = BridgeProfile(
        enabled=False,
        drop_params=drop_params,
        min_max_tokens=min_max_tokens,
        inject_json_schema=inject_json_schema,
        inferred_json_schema=inferred_schema,
        system_overlay=system_overlay,
        parse_tool_markup=parse_tool_markup,
        strip_json_fences=strip_json_fences,
        coerce_json_types=coerce_json_types,
        rationale=rationale,
    )
    return {
        "candidate": active_label,
        "profile": profile,
        "fixable_capture_ids": list(dict.fromkeys(fixable_ids)),
        "observed_failure_counts": failure_counts,
    }


def _compute_verdict(
    *,
    matched: int,
    compared: int,
    errors: int,
    incompatible: int,
    needs_review: int = 0,
    queued_count: int = 0,
    min_ready_samples: int = 5,
) -> Tuple[float, str]:
    parity = round((matched / compared) * 100.0, 1) if compared > 0 else 0.0
    if queued_count > 0:
        return parity, "TESTING"
    if compared == 0 and incompatible > 0:
        return parity, "DO_NOT_SWITCH"
    if compared == 0:
        return parity, "NO_DATA"
    if parity >= 95.0 and errors == 0 and incompatible == 0 and needs_review == 0:
        return parity, ("READY_TO_SWITCH" if compared >= min_ready_samples else "LOW_SAMPLE")
    if parity >= 85.0 or (needs_review > 0 and errors == 0 and incompatible == 0 and (matched + needs_review) == compared):
        return parity, "REVIEW_DIVERGENCES"
    return parity, "DO_NOT_SWITCH"


async def prove_bridge_profile(
    store: CaptureStore,
    config: ShadowConfig,
    *,
    candidate: Optional[EndpointTarget] = None,
    candidate_label: Optional[str] = None,
    profile: Optional[BridgeProfile] = None,
    offline_only: bool = False,
    limit: int = 50,
) -> Dict[str, Any]:
    """Prove a BridgeProfile's parity lift at $0 Primary cost without mutating SQLite captures.

    - Uses `live_replay` against the candidate server when a live candidate target is available
      and `offline_only=False`.
    - Uses `wire_preview` (deterministic offline response-side repair against already-captured
      candidate outputs) when `offline_only=True` or when inspecting demo captures with no live server.
    """
    from quantserve.shadow.replay import call_candidate_once

    resolved_label = candidate_label or (candidate.label if candidate is not None else None)
    synth = synthesize_bridge_profile(store, candidate_label=resolved_label)
    active_label = resolved_label or synth["candidate"]
    bridge = profile if profile is not None else synth["profile"]
    test_bridge = bridge.model_copy(update={"enabled": True})

    before_summary = store.get_summary(candidate_label=active_label, monthly_volume=config.monthly_request_volume)
    before_block = {
        "matched": int(before_summary["matched"]),
        "compared": int(before_summary["compared"]),
        "diverged": int(before_summary["diverged"]),
        "errors": int(before_summary["errors"]),
        "incompatible": int(before_summary.get("incompatible", 0)),
        "untested": int(before_summary["untested"]),
        "parity_pct": float(before_summary["parity_pct"]),
        "verdict": str(before_summary["verdict"]),
    }

    if not active_label or not test_bridge.has_rules():
        return {
            "candidate": active_label,
            "mode": "none",
            "mode_label": "No bridgeable compatibility failures found",
            "before": before_block,
            "after": dict(before_block),
            "tested_count": 0,
            "fixed_count": 0,
            "fixed_by_type": {},
            "fixed_capture_ids": [],
            "remaining_failures": [],
            "profile": bridge.model_dump(mode="json"),
        }

    with store._lock:
        rows = store._conn.execute(
            """
            SELECT
                c.id AS capture_id, c.session_tag, c.messages_json, c.tools_json,
                c.temperature, c.extra_params_json, c.primary_content, c.primary_tool_calls_json,
                c.primary_e2e_ms,
                s.candidate_label, s.candidate_url, s.candidate_model, s.content AS cand_content,
                s.tool_calls_json AS cand_tool_calls_json, s.e2e_ms AS cand_e2e_ms,
                s.status AS cand_http_status, s.error AS cand_error,
                s.diff_status, s.failure_type, s.diff_details_json, s.human_verdict
            FROM shadow_results s
            JOIN captures c ON c.id = s.capture_id
            WHERE s.candidate_label = ?
            ORDER BY c.created_at DESC
            """,
            (active_label,),
        ).fetchall()

    failing_rows = []
    for r in rows:
        eff, ft = _effective_diff(r)
        if eff in {"diverged", "error", "incompatible"}:
            failing_rows.append((r, eff, ft))
    failing_rows = failing_rows[: max(1, int(limit))]

    # Resolve target candidate endpoint for live replay
    target_cand = candidate
    if target_cand is None:
        target_cand = next((c for c in config.candidates if c.label == active_label), None)
    if target_cand is None and failing_rows:
        sample_row = failing_rows[0][0]
        if sample_row["candidate_url"] and sample_row["candidate_model"] and sample_row["session_tag"] != "demo":
            target_cand = EndpointTarget(
                label=active_label,
                base_url=str(sample_row["candidate_url"]),
                model=str(sample_row["candidate_model"]),
            )

    all_demo = bool(failing_rows) and all(str(r["session_tag"] or "") == "demo" for r, _e, _f in failing_rows)
    use_live = (not offline_only) and (not all_demo) and (target_cand is not None)

    after_matched = before_block["matched"]
    after_compared = before_block["compared"]
    after_diverged = before_block["diverged"]
    after_errors = before_block["errors"]
    after_incompatible = before_block["incompatible"]
    fixed_ids: List[str] = []
    fixed_by_type: Dict[str, int] = {}
    remaining: List[Dict[str, Any]] = []
    live_unreachable = 0

    async def _eval_one(r: Any, prev_eff: str, prev_ft: str) -> Tuple[str, str, str, str, List[str], bool]:
        cid = str(r["capture_id"])
        msgs = json.loads(r["messages_json"])
        tools = json.loads(r["tools_json"]) if r["tools_json"] else None
        extras = json.loads(r["extra_params_json"]) if r["extra_params_json"] else {}
        p_content = str(r["primary_content"] or "")
        p_tools = json.loads(r["primary_tool_calls_json"]) if r["primary_tool_calls_json"] else []
        p_parsed, _ = _try_parse_json(p_content)
        row_schema = _infer_value_schema(p_parsed) if isinstance(p_parsed, dict) else None
        expect_json = p_parsed is not None

        if use_live and target_cand is not None:
            res = await call_candidate_once(
                target=target_cand,
                messages=msgs,
                store=store,
                tools=tools,
                temperature=r["temperature"],
                use_cache=False,
                max_daily_spend_usd=config.max_daily_spend_usd,
                timeout_s=target_cand.resolved_timeout_s(config.candidate_timeout_s),
                redact_pii=config.redact_pii,
                extra_params=extras,
                bridge_override=test_bridge,
                expected_json_schema=row_schema,
                expect_json=expect_json,
            )
            if res.get("untested_reason") in {"candidate_unavailable", "candidate_unreachable", "candidate_timeout"}:
                return cid, prev_eff, prev_ft, prev_eff, [], True
            diff = compare_outputs(
                primary_content=p_content,
                candidate_content=str(res.get("content") or ""),
                primary_tool_calls=p_tools,
                candidate_tool_calls=res.get("tool_calls") or [],
                primary_e2e_ms=r["primary_e2e_ms"],
                candidate_e2e_ms=res.get("e2e_ms"),
                candidate_error=res.get("error"),
                tools_requested=bool(tools),
                candidate_untested_reason=res.get("untested_reason"),
                latency_ratio_warn=config.latency_ratio_warn,
                latency_slo_ms=config.latency_slo_ms,
                fail_on_latency=config.fail_on_latency,
                strict_json_values=config.strict_json_values,
                candidate_finish_reason=res.get("finish_reason"),
                candidate_completion_tokens=int(res.get("completion_tokens") or 0),
                candidate_http_status=res.get("status"),
                tools_schema=tools,
                response_format=(extras or {}).get("response_format"),
            )
            return cid, prev_eff, prev_ft, diff.status, res.get("bridge_repairs") or [], False

        # Offline wire-repair preview on already-captured candidate outputs
        c_content = str(r["cand_content"] or "")
        c_tools = json.loads(r["cand_tool_calls_json"]) if r["cand_tool_calls_json"] else []
        healed_content, healed_tools, repairs = apply_bridge_to_response(
            test_bridge,
            c_content,
            c_tools,
            tools=tools,
            expected_schema=row_schema,
            expect_json=expect_json,
            force=True,
        )
        if not repairs:
            return cid, prev_eff, prev_ft, prev_eff, [], False
        diff = compare_outputs(
            primary_content=p_content,
            candidate_content=healed_content,
            primary_tool_calls=p_tools,
            candidate_tool_calls=healed_tools,
            primary_e2e_ms=r["primary_e2e_ms"],
            candidate_e2e_ms=r["cand_e2e_ms"],
            candidate_error=r["cand_error"],
            tools_requested=bool(tools),
            latency_ratio_warn=config.latency_ratio_warn,
            latency_slo_ms=config.latency_slo_ms,
            fail_on_latency=config.fail_on_latency,
            strict_json_values=config.strict_json_values,
            candidate_http_status=r["cand_http_status"],
            tools_schema=tools,
            response_format=(extras or {}).get("response_format"),
        )
        return cid, prev_eff, prev_ft, diff.status, repairs, False

    sem = asyncio.Semaphore(target_cand.resolved_max_concurrency() if (use_live and target_cand) else 8)

    async def _bounded_eval(item: Tuple[Any, str, str]) -> Tuple[str, str, str, str, List[str], bool]:
        async with sem:
            return await _eval_one(*item)

    results = await asyncio.gather(*(_bounded_eval(item) for item in failing_rows))
    for cid, prev_eff, prev_ft, new_status, repairs, unreachable in results:
        if unreachable:
            live_unreachable += 1
            remaining.append({"capture_id": cid, "failure_type": prev_ft, "reason": "candidate_unreachable"})
            continue
        if new_status == "match":
            fixed_ids.append(cid)
            fixed_by_type[prev_ft] = fixed_by_type.get(prev_ft, 0) + 1
            after_matched += 1
            if prev_eff == "incompatible":
                after_incompatible = max(0, after_incompatible - 1)
                after_compared += 1
            elif prev_eff == "diverged":
                after_diverged = max(0, after_diverged - 1)
            elif prev_eff == "error":
                after_errors = max(0, after_errors - 1)
        else:
            remaining.append({"capture_id": cid, "failure_type": prev_ft, "after_status": new_status})

    after_parity, after_verdict = _compute_verdict(
        matched=after_matched,
        compared=after_compared,
        errors=after_errors,
        incompatible=after_incompatible,
        needs_review=int(before_summary.get("needs_review", 0)),
        queued_count=int(before_summary.get("queued_count", 0)),
        min_ready_samples=int(before_summary.get("min_ready_samples", 5)),
    )

    mode = "live_replay" if use_live else "wire_preview"
    if use_live and live_unreachable == len(failing_rows) and failing_rows:
        mode_label = "Candidate unreachable during live proof — check server connection"
    elif use_live:
        mode_label = f"Measured live via candidate replay ({len(failing_rows)} failed capture(s), $0 Primary cost)"
    else:
        mode_label = f"Measured offline wire-repair preview ({len(failing_rows)} captured failure(s), $0 cost; enable & replay live for request shims)"

    return {
        "candidate": active_label,
        "mode": mode,
        "mode_label": mode_label,
        "before": before_block,
        "after": {
            "matched": after_matched,
            "compared": after_compared,
            "diverged": after_diverged,
            "errors": after_errors,
            "incompatible": after_incompatible,
            "untested": before_block["untested"],
            "parity_pct": after_parity,
            "verdict": after_verdict,
        },
        "tested_count": len(failing_rows),
        "fixed_count": len(fixed_ids),
        "fixed_by_type": fixed_by_type,
        "fixed_capture_ids": fixed_ids,
        "remaining_failures": remaining[:20],
        "profile": bridge.model_dump(mode="json"),
    }
