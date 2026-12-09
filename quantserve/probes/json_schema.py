"""Structured Output / JSON Schema Probe: validates strict JSON grammar & schema compliance."""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable, Dict, List, Optional

from quantserve.bench.client import OpenAICompatClient
from quantserve.probes.base import BaseProbe
from quantserve.schemas import ProbeCaseResult, ProbeSuiteResult


@dataclass
class JsonCase:
    case_id: str
    prompt: str
    validator: Callable[[Any], Optional[str]]


def _validate_nested_invoice(obj: Any) -> Optional[str]:
    if not isinstance(obj, dict):
        return "Root must be a JSON object"
    if obj.get("invoice_id") != "INV-2026-042":
        return f"invoice_id mismatch: {obj.get('invoice_id')!r}"
    if obj.get("currency") != "USD":
        return f"currency mismatch: {obj.get('currency')!r}"
    items = obj.get("items")
    if not isinstance(items, list) or len(items) != 2:
        return f"Expected 2 items in 'items' array, got {items!r}"
    for it in items:
        if not isinstance(it, dict):
            return "Each item must be an object"
        if not isinstance(it.get("sku"), str) or not isinstance(it.get("qty"), int) or isinstance(it.get("qty"), bool):
            return f"Invalid item schema: {it!r}"
        if not isinstance(it.get("unit_price"), (int, float)) or isinstance(it.get("unit_price"), bool):
            return f"Invalid unit_price: {it!r}"
    total = obj.get("total")
    if not isinstance(total, (int, float)) or isinstance(total, bool) or abs(float(total) - 125.0) > 0.01:
        return f"Expected total=125.0, got {total!r}"
    return None


def _validate_escaped_log(obj: Any) -> Optional[str]:
    if not isinstance(obj, dict):
        return "Root must be a JSON object"
    if obj.get("status") not in {"ok", "degraded", "down"}:
        return f"status must be enum ok|degraded|down, got {obj.get('status')!r}"
    if obj.get("status") != "degraded":
        return f"Expected status='degraded', got {obj.get('status')!r}"
    msg = obj.get("error_message")
    if not isinstance(msg, str) or 'timeout "upstream"' not in msg:
        return f"Escaped quote missing in error_message: {msg!r}"
    tags = obj.get("tags")
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags) or len(tags) < 2:
        return f"Expected list of >=2 string tags, got {tags!r}"
    return None


def _validate_policy_matrix(obj: Any) -> Optional[str]:
    if not isinstance(obj, dict):
        return "Root must be a JSON object"
    rules = obj.get("rules")
    if not isinstance(rules, list) or len(rules) != 3:
        return f"Expected 3 rules, got {rules!r}"
    priorities = [r.get("priority") for r in rules if isinstance(r, dict)]
    if priorities != [1, 2, 3]:
        return f"Expected integer priorities [1, 2, 3], got {priorities!r}"
    if not all(isinstance(r.get("allow"), bool) for r in rules if isinstance(r, dict)):
        return "Every rule must have a boolean 'allow' field"
    return None


def _build_cases(tier: str) -> List[JsonCase]:
    cases = [
        JsonCase(
            case_id="json_nested_invoice",
            prompt=(
                "Return ONLY raw JSON (no markdown fences, no commentary) representing invoice INV-2026-042 in USD "
                "with 2 items: SKU 'GPU-HR' qty 2 unit_price 50.0, and SKU 'STORAGE' qty 5 unit_price 5.0, "
                "and field 'total' equal to 125.0. Keys: invoice_id, currency, items (array of {sku, qty, unit_price}), total."
            ),
            validator=_validate_nested_invoice,
        ),
        JsonCase(
            case_id="json_escaped_quotes_enum",
            prompt=(
                'Return ONLY raw JSON (no markdown fences, no commentary) with keys: '
                '"status" (one of "ok", "degraded", "down" — set to "degraded"), '
                '"error_message" (must literally contain: timeout "upstream"), '
                'and "tags" (array of at least 2 lowercase strings like ["api", "latency"]).'
            ),
            validator=_validate_escaped_log,
        ),
    ]
    if tier in {"standard", "full"}:
        cases.append(
            JsonCase(
                case_id="json_typed_array_booleans",
                prompt=(
                    'Return ONLY raw JSON (no markdown fences, no commentary) with key "rules": an array of 3 objects, '
                    'each having integer "priority" (1, 2, 3 in order), string "role", and boolean "allow" (true/false).'
                ),
                validator=_validate_policy_matrix,
            )
        )
    return cases


class JsonSchemaProbe(BaseProbe):
    name = "json_schema"
    description = "Tests strict raw JSON generation, nested typed arrays, enums, and quote escaping."

    async def run(self, client: OpenAICompatClient, model: str, tier: str = "fast") -> ProbeSuiteResult:
        results: List[ProbeCaseResult] = []
        for case in _build_cases(tier):
            resp = await client.chat_complete(
                model=model,
                messages=[
                    {"role": "system", "content": "Output strictly valid raw JSON with no markdown code fences or extra prose."},
                    {"role": "user", "content": case.prompt},
                ],
                max_tokens=300,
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

            text = resp.content.strip()
            if text.startswith("```"):
                results.append(
                    ProbeCaseResult(
                        case_id=case.case_id,
                        probe_name=self.name,
                        passed=False,
                        score=0.0,
                        latency_ms=resp.latency_ms,
                        failure_reason="Output wrapped in markdown code fence despite raw JSON requirement",
                        raw_excerpt=text[:200],
                    )
                )
                continue

            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                results.append(
                    ProbeCaseResult(
                        case_id=case.case_id,
                        probe_name=self.name,
                        passed=False,
                        score=0.0,
                        latency_ms=resp.latency_ms,
                        failure_reason=f"Invalid JSON: {exc}",
                        raw_excerpt=text[:200],
                    )
                )
                continue

            err = case.validator(parsed)
            results.append(
                ProbeCaseResult(
                    case_id=case.case_id,
                    probe_name=self.name,
                    passed=err is None,
                    score=1.0 if err is None else 0.0,
                    latency_ms=resp.latency_ms,
                    failure_reason=err,
                    raw_excerpt=text[:200],
                )
            )

        return self.summarize(self.name, results)
