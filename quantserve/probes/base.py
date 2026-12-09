"""Base protocol and helpers for deterministic quantization-canary probes."""
from __future__ import annotations

import abc
from typing import List

from quantserve.bench.client import OpenAICompatClient
from quantserve.schemas import ProbeCaseResult, ProbeSuiteResult


class BaseProbe(abc.ABC):
    """Interface for deterministic, LLM-judge-free quantization regression probes."""

    name: str = "base"
    description: str = ""

    @abc.abstractmethod
    async def run(self, client: OpenAICompatClient, model: str, tier: str = "fast") -> ProbeSuiteResult:
        """Execute probe test cases against a live OpenAI-compatible client."""

    @staticmethod
    def summarize(probe_name: str, cases: List[ProbeCaseResult]) -> ProbeSuiteResult:
        total = len(cases)
        passed = sum(1 for c in cases if c.passed)
        pass_rate = (passed / total) if total > 0 else 0.0
        mean_score = (sum(c.score for c in cases) / total) if total > 0 else 0.0
        return ProbeSuiteResult(
            probe_name=probe_name,
            total_cases=total,
            passed_cases=passed,
            pass_rate=round(pass_rate, 4),
            mean_score=round(mean_score, 4),
            cases=cases,
        )
