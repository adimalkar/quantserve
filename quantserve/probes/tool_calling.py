"""Tool-Calling Fidelity Probe: catches quantization & vLLM tool-parser breakage."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Callable, Dict, List, Optional

from quantserve.bench.client import ChatResponse, OpenAICompatClient
from quantserve.probes.base import BaseProbe
from quantserve.schemas import ProbeCaseResult, ProbeSuiteResult

_MARKUP_LEAK_RE = re.compile(
    r"(<tool_call>|</tool_call>|\[TOOL_CALLS\]|<\|python_tag\|>|<function=)",
    re.IGNORECASE,
)

TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_orders",
            "description": "Query customer orders filtered by status and limit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string", "description": "Unique customer ID"},
                    "status": {"type": "string", "enum": ["pending", "shipped", "cancelled", "refunded"]},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                },
                "required": ["customer_id", "status"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_incident",
            "description": "Create a production incident ticket in PagerDuty.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "severity": {"type": "string", "enum": ["sev1", "sev2", "sev3"]},
                    "summary": {"type": "string"},
                    "notify_oncall": {"type": "boolean"},
                },
                "required": ["service", "severity", "summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_refund",
            "description": "Calculate a prorated refund amount in USD.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount_usd": {"type": "number"},
                    "restocking_fee_pct": {"type": "number"},
                },
                "required": ["order_id", "amount_usd"],
            },
        },
    },
]


@dataclass
class ToolCase:
    case_id: str
    messages: List[Dict[str, Any]]
    expected_tools: List[str]  # empty list => model must NOT call any tool
    arg_validator: Optional[Callable[[List[Dict[str, Any]]], Optional[str]]] = None


def _parse_tool_calls(resp: ChatResponse) -> tuple[List[Dict[str, Any]], Optional[str]]:
    """Extract normalized {name, arguments_dict} list from OpenAI tool_calls."""
    parsed: List[Dict[str, Any]] = []
    for call in resp.tool_calls:
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict) or not fn.get("name"):
            return [], "Malformed tool_call entry missing function.name"
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            args_dict = raw_args
        elif isinstance(raw_args, str):
            try:
                args_dict = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                return [], f"Invalid JSON in tool arguments for '{fn['name']}': {exc}"
            if not isinstance(args_dict, dict):
                return [], f"Tool arguments for '{fn['name']}' must be a JSON object"
        else:
            return [], f"Unexpected arguments type for '{fn['name']}'"
        parsed.append({"name": str(fn["name"]), "arguments": args_dict})
    return parsed, None


def _validate_orders_case(calls: List[Dict[str, Any]]) -> Optional[str]:
    args = calls[0]["arguments"]
    if args.get("customer_id") != "cust_8841":
        return f"Expected customer_id='cust_8841', got {args.get('customer_id')!r}"
    if args.get("status") != "cancelled":
        return f"Expected status='cancelled', got {args.get('status')!r}"
    if "limit" in args and (not isinstance(args["limit"], int) or isinstance(args["limit"], bool) or args["limit"] != 5):
        return f"Expected integer limit=5, got {args.get('limit')!r}"
    return None


def _validate_incident_case(calls: List[Dict[str, Any]]) -> Optional[str]:
    args = calls[0]["arguments"]
    if "billing" not in str(args.get("service", "")).lower():
        return f"Expected service referencing billing, got {args.get('service')!r}"
    if args.get("severity") != "sev1":
        return f"Expected severity='sev1', got {args.get('severity')!r}"
    if not str(args.get("summary", "")).strip():
        return "Missing non-empty summary"
    if "notify_oncall" in args and args["notify_oncall"] is not True:
        return f"Expected notify_oncall=True, got {args.get('notify_oncall')!r}"
    return None


def _validate_parallel_case(calls: List[Dict[str, Any]]) -> Optional[str]:
    by_name = {c["name"]: c["arguments"] for c in calls}
    if "query_orders" not in by_name or "calculate_refund" not in by_name:
        return f"Expected both query_orders and calculate_refund, got {list(by_name)}"
    q_args = by_name["query_orders"]
    r_args = by_name["calculate_refund"]
    if q_args.get("customer_id") != "cust_501":
        return f"query_orders.customer_id mismatch: {q_args}"
    if r_args.get("order_id") != "ord_9912":
        return f"calculate_refund.order_id mismatch: {r_args}"
    amt = r_args.get("amount_usd")
    if not isinstance(amt, (int, float)) or isinstance(amt, bool) or abs(float(amt) - 149.5) > 0.01:
        return f"Expected amount_usd=149.5, got {amt!r}"
    return None


def _build_cases(tier: str) -> List[ToolCase]:
    cases = [
        ToolCase(
            case_id="tool_single_typed_args",
            messages=[
                {"role": "system", "content": "Use the provided tools accurately when needed."},
                {"role": "user", "content": "Fetch the last 5 cancelled orders for customer cust_8841."},
            ],
            expected_tools=["query_orders"],
            arg_validator=_validate_orders_case,
        ),
        ToolCase(
            case_id="tool_enum_and_bool",
            messages=[
                {"role": "system", "content": "Use the provided tools accurately when needed."},
                {
                    "role": "user",
                    "content": "Open a sev1 incident for the billing-api service because checkout latency spiked to 9s, and make sure to notify on-call.",
                },
            ],
            expected_tools=["create_incident"],
            arg_validator=_validate_incident_case,
        ),
        ToolCase(
            case_id="tool_abstention_no_call",
            messages=[
                {"role": "system", "content": "Only call a tool if the user asks for an external lookup or action."},
                {"role": "user", "content": "In one sentence, what is the difference between TCP and UDP?"},
            ],
            expected_tools=[],
        ),
    ]
    if tier in {"standard", "full"}:
        cases.append(
            ToolCase(
                case_id="tool_parallel_multi_call",
                messages=[
                    {"role": "system", "content": "You may call multiple tools in parallel when the user asks for multiple actions."},
                    {
                        "role": "user",
                        "content": "Check pending orders for customer cust_501 AND calculate a refund for order ord_9912 of $149.50 with a 10% restocking fee.",
                    },
                ],
                expected_tools=["query_orders", "calculate_refund"],
                arg_validator=_validate_parallel_case,
            )
        )
    return cases


class ToolCallingProbe(BaseProbe):
    name = "tool_calling"
    description = "Validates OpenAI tool-call schema fidelity, types, abstention, and zero raw markup leakage."

    async def run(self, client: OpenAICompatClient, model: str, tier: str = "fast") -> ProbeSuiteResult:
        results: List[ProbeCaseResult] = []
        for case in _build_cases(tier):
            resp = await client.chat_complete(
                model=model,
                messages=case.messages,
                tools=TOOLS_SCHEMA,
                tool_choice="auto",
                max_tokens=256,
                temperature=0.0,
            )
            if not resp.ok:
                results.append(
                    ProbeCaseResult(
                        case_id=case.case_id,
                        probe_name=self.name,
                        passed=False,
                        score=0.0,
                        latency_ms=resp.latency_ms,
                        failure_reason=resp.error or "Request failed",
                    )
                )
                continue

            # Check for raw markup leakage in content (classic vLLM parser / 4-bit quant failure)
            if _MARKUP_LEAK_RE.search(resp.content):
                results.append(
                    ProbeCaseResult(
                        case_id=case.case_id,
                        probe_name=self.name,
                        passed=False,
                        score=0.0,
                        latency_ms=resp.latency_ms,
                        failure_reason="Raw tool-call markup leaked into assistant message content",
                        raw_excerpt=resp.content[:200],
                    )
                )
                continue

            parsed_calls, parse_err = _parse_tool_calls(resp)
            if parse_err:
                results.append(
                    ProbeCaseResult(
                        case_id=case.case_id,
                        probe_name=self.name,
                        passed=False,
                        score=0.0,
                        latency_ms=resp.latency_ms,
                        failure_reason=parse_err,
                        raw_excerpt=str(resp.tool_calls)[:200],
                    )
                )
                continue

            actual_names = [c["name"] for c in parsed_calls]
            if not case.expected_tools:
                passed = len(actual_names) == 0 and bool(resp.content.strip())
                reason = None if passed else f"Expected no tool call, got {actual_names}"
            else:
                missing = [t for t in case.expected_tools if t not in actual_names]
                if missing:
                    passed = False
                    reason = f"Missing expected tool call(s) {missing}; got {actual_names}"
                elif case.arg_validator:
                    err = case.arg_validator(parsed_calls)
                    passed = err is None
                    reason = err
                else:
                    passed = True
                    reason = None

            results.append(
                ProbeCaseResult(
                    case_id=case.case_id,
                    probe_name=self.name,
                    passed=passed,
                    score=1.0 if passed else 0.0,
                    latency_ms=resp.latency_ms,
                    failure_reason=reason,
                    raw_excerpt=(json.dumps(parsed_calls) if parsed_calls else resp.content)[:200],
                )
            )

        return self.summarize(self.name, results)
