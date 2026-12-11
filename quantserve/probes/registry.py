"""Probe registry and suite executor."""
from __future__ import annotations

from typing import Dict, List, Optional, Type

from quantserve.bench.client import OpenAICompatClient
from quantserve.probes.base import BaseProbe
from quantserve.probes.coding_canary import CodingCanaryProbe
from quantserve.probes.custom import CustomDatasetProbe
from quantserve.probes.json_schema import JsonSchemaProbe
from quantserve.probes.long_context import LongContextProbe
from quantserve.probes.tool_calling import ToolCallingProbe
from quantserve.schemas import ProbeSuiteResult, QualitySummary

PROBE_REGISTRY: Dict[str, Type[BaseProbe]] = {
    "tool_calling": ToolCallingProbe,
    "json_schema": JsonSchemaProbe,
    "long_context": LongContextProbe,
    "coding_canary": CodingCanaryProbe,
}

DEFAULT_PROBES: List[str] = ["tool_calling", "json_schema", "long_context", "coding_canary"]
SAFE_DEFAULT_PROBES: List[str] = ["tool_calling", "json_schema", "long_context"]


def resolve_probe_names(requested: List[str]) -> List[str]:
    names: List[str] = []
    for raw in requested:
        for part in raw.split(","):
            key = part.strip().lower()
            if not key or key == "none":
                continue
            if key == "all":
                for p in DEFAULT_PROBES:
                    if p not in names:
                        names.append(p)
            elif key in PROBE_REGISTRY:
                if key not in names:
                    names.append(key)
            else:
                valid = ", ".join(["all", "none", *sorted(PROBE_REGISTRY)])
                raise ValueError(f"Unknown probe '{key}'. Valid probes: {valid}")
    return names


async def run_probe_suites(
    client: OpenAICompatClient,
    model: str,
    probe_names: List[str],
    tier: str = "fast",
    custom_dataset_path: Optional[str] = None,
) -> QualitySummary:
    """Run all selected deterministic probes and return an aggregated QualitySummary."""
    suites: Dict[str, ProbeSuiteResult] = {}
    for name in resolve_probe_names(probe_names):
        probe = PROBE_REGISTRY[name]()
        suites[name] = await probe.run(client=client, model=model, tier=tier)

    if custom_dataset_path:
        custom_probe = CustomDatasetProbe(custom_dataset_path)
        suites[custom_probe.name] = await custom_probe.run(client=client, model=model, tier=tier)

    total_cases = sum(s.total_cases for s in suites.values())
    passed_cases = sum(s.passed_cases for s in suites.values())
    overall = (passed_cases / total_cases) if total_cases > 0 else 0.0

    return QualitySummary(
        overall_pass_rate=round(overall, 4),
        total_cases=total_cases,
        passed_cases=passed_cases,
        suites=suites,
    )
