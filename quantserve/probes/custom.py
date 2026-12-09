"""Custom user JSONL probe loader with deterministic assertion checks."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from quantserve.bench.client import OpenAICompatClient
from quantserve.probes.base import BaseProbe
from quantserve.schemas import ProbeCaseResult, ProbeSuiteResult


def evaluate_custom_assertions(content: str, row: Dict[str, Any]) -> Optional[str]:
    """Evaluate deterministic assertions on model text output; returns error string or None."""
    stripped = content.strip()

    if "exact" in row and stripped != str(row["exact"]).strip():
        return f"Expected exact match {row['exact']!r}, got {stripped[:120]!r}"

    if "contains" in row:
        needles = row["contains"] if isinstance(row["contains"], list) else [row["contains"]]
        for needle in needles:
            if str(needle) not in content:
                return f"Missing required substring {needle!r}"

    if "not_contains" in row:
        forbidden = row["not_contains"] if isinstance(row["not_contains"], list) else [row["not_contains"]]
        for bad in forbidden:
            if str(bad) in content:
                return f"Found forbidden substring {bad!r}"

    if "regex" in row:
        if re.search(str(row["regex"]), content) is None:
            return f"Output did not match regex {row['regex']!r}"

    if row.get("valid_json") or "required_keys" in row:
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return f"Expected valid JSON: {exc}"
        if "required_keys" in row:
            if not isinstance(parsed, dict):
                return "Expected top-level JSON object for required_keys check"
            missing = [k for k in row["required_keys"] if k not in parsed]
            if missing:
                return f"Missing required JSON keys: {missing}"

    return None


class CustomDatasetProbe(BaseProbe):
    name = "custom"
    description = "User-supplied JSONL prompt & deterministic assertion dataset."

    def __init__(self, dataset_path: str):
        self.dataset_path = dataset_path

    async def run(self, client: OpenAICompatClient, model: str, tier: str = "fast") -> ProbeSuiteResult:
        path = Path(self.dataset_path)
        if not path.is_file():
            raise FileNotFoundError(f"Custom probe dataset not found: {self.dataset_path}")

        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

        results: List[ProbeCaseResult] = []
        for idx, row in enumerate(rows):
            case_id = str(row.get("id", f"custom_{idx:03d}"))
            if "messages" in row and isinstance(row["messages"], list):
                messages = row["messages"]
            else:
                messages = [{"role": "user", "content": str(row["prompt"])}]
            max_tokens = int(row.get("max_tokens", 256))

            resp = await client.chat_complete(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.0,
            )
            if not resp.ok:
                results.append(
                    ProbeCaseResult(
                        case_id=case_id,
                        probe_name=self.name,
                        passed=False,
                        score=0.0,
                        latency_ms=resp.latency_ms,
                        failure_reason=resp.error or "Request failed",
                    )
                )
                continue

            err = evaluate_custom_assertions(resp.content, row)
            results.append(
                ProbeCaseResult(
                    case_id=case_id,
                    probe_name=self.name,
                    passed=err is None,
                    score=1.0 if err is None else 0.0,
                    latency_ms=resp.latency_ms,
                    failure_reason=err,
                    raw_excerpt=resp.content.strip()[:200],
                )
            )

        return self.summarize(self.name, results)
