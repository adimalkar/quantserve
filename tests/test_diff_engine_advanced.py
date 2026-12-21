"""Tests for Feature 2 diff engine upgrades: tool/JSON schema validation, parallel tool matching, full array diffing & thinking leaks."""
from __future__ import annotations

import json

from quantserve.shadow.diff_engine import compare_outputs, validate_against_json_schema


_WEATHER_TOOL_OPENAI = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    "include_forecast": {"type": "boolean"},
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
            },
        },
    },
]


def test_tool_schema_catches_enum_hallucinated_params_and_allows_valid_optional_params() -> None:
    p_tc = [{"id": "1", "type": "function", "function": {"name": "get_weather", "arguments": '{"location":"NYC","unit":"celsius"}'}}]

    # 1. Invalid enum value -> caught even though Primary & Candidate both passed strings!
    bad_enum = [{"id": "2", "type": "function", "function": {"name": "get_weather", "arguments": '{"location":"NYC","unit":"kelvin"}'}}]
    res_enum = compare_outputs("", "", primary_tool_calls=p_tc, candidate_tool_calls=bad_enum, tools_schema=_WEATHER_TOOL_OPENAI)
    assert res_enum.status == "diverged"
    assert res_enum.failure_type == "tool_arg_mismatch"
    assert any("enum" in e for e in res_enum.tool_diff.get("schema_errors", []))

    # 2. Hallucinated undeclared tool name
    bad_tool = [{"id": "3", "type": "function", "function": {"name": "delete_database", "arguments": '{"location":"NYC"}'}}]
    res_tool = compare_outputs("", "", primary_tool_calls=p_tc, candidate_tool_calls=bad_tool, tools_schema=_WEATHER_TOOL_OPENAI)
    assert res_tool.status == "diverged"
    assert res_tool.failure_type == "wrong_tool_name"
    assert "delete_database" in res_tool.tool_diff.get("unknown_tools", [])

    # 3. Hallucinated parameter not in schema properties
    bad_param = [{"id": "4", "type": "function", "function": {"name": "get_weather", "arguments": '{"location":"NYC","fake_flag":true}'}}]
    res_param = compare_outputs("", "", primary_tool_calls=p_tc, candidate_tool_calls=bad_param, tools_schema=_WEATHER_TOOL_OPENAI)
    assert res_param.status == "diverged"
    assert res_param.failure_type == "tool_arg_mismatch"

    # 4. Schema-valid optional param omitted or added -> NO false positive!
    opt_omit = [{"id": "5", "type": "function", "function": {"name": "get_weather", "arguments": '{"location":"NYC"}'}}]
    res_omit = compare_outputs("", "", primary_tool_calls=p_tc, candidate_tool_calls=opt_omit, tools_schema=_WEATHER_TOOL_OPENAI)
    assert res_omit.status == "match"
    assert res_omit.tool_diff.get("optional_arg_diffs")

    opt_add = [
        {"id": "6", "type": "function", "function": {"name": "get_weather", "arguments": '{"location":"NYC","unit":"celsius","include_forecast":false}'}}
    ]
    res_add = compare_outputs("", "", primary_tool_calls=p_tc, candidate_tool_calls=opt_add, tools_schema=_WEATHER_TOOL_OPENAI)
    assert res_add.status == "match"

    # 5. Anthropic tool schema format (`input_schema`) works identically
    anth_tools = [
        {
            "name": "get_weather",
            "input_schema": {
                "type": "object",
                "properties": {"location": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                "required": ["location"],
            },
        }
    ]
    res_anth = compare_outputs("", "", primary_tool_calls=p_tc, candidate_tool_calls=bad_enum, tools_schema=anth_tools)
    assert res_anth.status == "diverged" and res_anth.failure_type == "tool_arg_mismatch"


def test_parallel_tool_calls_match_order_insensitively() -> None:
    p_parallel = [
        {"id": "1", "type": "function", "function": {"name": "get_weather", "arguments": '{"location":"NYC"}'}},
        {"id": "2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"app.py"}'}},
    ]
    c_reordered = [
        {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"app.py"}'}},
        {"id": "b", "type": "function", "function": {"name": "get_weather", "arguments": '{"location":"NYC"}'}},
    ]
    res = compare_outputs("", "", primary_tool_calls=p_parallel, candidate_tool_calls=c_reordered, tools_schema=_WEATHER_TOOL_OPENAI)
    assert res.status == "match"
    assert res.tool_diff.get("reordered_parallel_tools") is True
    assert res.tool_diff.get("arg_value_diffs") == []

    # Same-name parallel calls in swapped order pair by argument similarity (0 spurious value diffs!)
    p_dup = [
        {"id": "1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}},
        {"id": "2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"b.py"}'}},
    ]
    c_dup = [
        {"id": "x", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"b.py"}'}},
        {"id": "y", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}},
    ]
    res_dup = compare_outputs("", "", primary_tool_calls=p_dup, candidate_tool_calls=c_dup, tools_schema=_WEATHER_TOOL_OPENAI)
    assert res_dup.status == "match"
    assert res_dup.tool_diff.get("arg_value_diffs") == []


def test_response_format_json_schema_validation_and_refs() -> None:
    rf = {
        "type": "json_schema",
        "json_schema": {
            "name": "invoice_extract",
            "strict": True,
            "schema": {
                "type": "object",
                "$defs": {
                    "LineItem": {
                        "type": "object",
                        "properties": {"sku": {"type": "string"}, "qty": {"type": "integer", "minimum": 1}},
                        "required": ["sku", "qty"],
                        "additionalProperties": False,
                    }
                },
                "properties": {
                    "status": {"type": "string", "enum": ["paid", "pending"]},
                    "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "items": {"type": "array", "items": {"$ref": "#/$defs/LineItem"}, "minItems": 1},
                },
                "required": ["status", "items"],
                "additionalProperties": False,
            },
        },
    }
    p_ok = json.dumps({"status": "paid", "note": "thanks", "items": [{"sku": "A1", "qty": 2}]})

    # Optional nullable field omitted -> valid per schema
    c_opt = json.dumps({"status": "paid", "items": [{"sku": "A1", "qty": 2}]})
    assert compare_outputs(p_ok, c_opt, response_format=rf).status == "match"

    # Decision key flip (status: paid -> pending) is caught by QA-39 json_decision_flip
    c_flip = json.dumps({"status": "pending", "items": [{"sku": "A1", "qty": 2}]})
    r_flip = compare_outputs(p_ok, c_flip, response_format=rf)
    assert r_flip.status == "diverged" and r_flip.failure_type == "json_decision_flip"

    # Enum violation
    c_bad_enum = json.dumps({"status": "refunded", "note": None, "items": [{"sku": "A1", "qty": 2}]})
    r_enum = compare_outputs(p_ok, c_bad_enum, response_format=rf)
    assert r_enum.status == "diverged" and r_enum.failure_type == "json_type_mismatch"
    assert any("enum" in e for e in r_enum.json_diff.get("schema_errors", []))

    # Nested $ref item minimum violation on second item
    c_bad_qty = json.dumps({"status": "paid", "items": [{"sku": "A1", "qty": 2}, {"sku": "B2", "qty": 0}]})
    r_qty = compare_outputs(p_ok, c_bad_qty, response_format=rf)
    assert r_qty.status == "diverged" and r_qty.failure_type == "json_type_mismatch"
    assert any("minimum" in e for e in r_qty.json_diff.get("schema_errors", []))

    # additionalProperties: false violation
    c_extra = json.dumps({"status": "paid", "items": [{"sku": "A1", "qty": 2}], "hallucinated": 1})
    r_extra = compare_outputs(p_ok, c_extra, response_format=rf)
    assert r_extra.status == "diverged" and r_extra.failure_type == "json_type_mismatch"

    # Direct validator checks bool != int
    assert validate_against_json_schema({"n": True}, {"type": "object", "properties": {"n": {"type": "integer"}}})


def test_json_array_checks_all_elements_not_just_index_zero() -> None:
    p = json.dumps({"items": [{"id": 1, "price": 10.0}, {"id": 2, "price": 20.0}, {"id": 3, "price": 30.0}]})
    # Index 0 and 1 are fine; index 2 drops "price"
    c_drop = json.dumps({"items": [{"id": 1, "price": 10.0}, {"id": 2, "price": 20.0}, {"id": 3}]})
    r_drop = compare_outputs(p, c_drop)
    assert r_drop.status == "diverged" and r_drop.failure_type == "missing_json_key"
    assert "items[2].price" in r_drop.json_diff["missing_keys"]

    # Index 2 has string instead of number
    c_type = json.dumps({"items": [{"id": 1, "price": 10.0}, {"id": 2, "price": 20.0}, {"id": 3, "price": "30.00"}]})
    r_type = compare_outputs(p, c_type)
    assert r_type.status == "diverged" and r_type.failure_type == "json_type_mismatch"
    assert any("items[2].price" in m for m in r_type.json_diff["type_mismatches"])


def test_modern_tool_markup_leaks_and_thinking_tag_leak_detection() -> None:
    p_tc = [{"id": "1", "type": "function", "function": {"name": "get_weather", "arguments": '{"location":"NYC"}'}}]
    for leaked in (
        '<|tool_call|>{"name":"get_weather"}',
        '<invoke name="get_weather"><parameter name="location">NYC</parameter></invoke>',
        '<｜tool▁calls▁begin｜>get_weather',
        '```tool_code\nget_weather(location="NYC")\n```',
    ):
        r = compare_outputs("", leaked, primary_tool_calls=p_tc, tools_requested=True)
        assert r.status == "diverged" and r.failure_type == "tool_markup_leak", leaked

    # Raw <think> block leaked into plain-text content
    r_think = compare_outputs(
        "The capital of France is Paris.",
        "<think>The user asks for the capital of France. That is Paris.</think>The capital of France is Paris.",
    )
    assert r_think.status == "diverged" and r_think.failure_type == "thinking_leak"

    # Raw <think> block breaking JSON response
    r_think_json = compare_outputs(
        '{"capital":"Paris"}',
        '<think>Formatting as JSON.</think>{"capital":"Paris"}',
    )
    assert r_think_json.status == "diverged" and r_think_json.failure_type == "broken_json"
    assert r_think_json.json_diff.get("thinking_leak") is True
