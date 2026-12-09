"""Long-Context Needle Probe: detects KV-cache quantization (FP8/INT8) & context truncation loss."""
from __future__ import annotations

from typing import List, Tuple

from quantserve.bench.client import OpenAICompatClient
from quantserve.probes.base import BaseProbe
from quantserve.schemas import ProbeCaseResult, ProbeSuiteResult

_FILLER_LINE = (
    "2026-10-14T08:12:04Z INFO worker=node-{i:03d} region=us-east-1 "
    "event=healthcheck_ok queue_depth=0 mem_free_mb=14208 latency_ms=1.42 "
    "checksum=8f3c91a0d4e2 status=nominal"
)


def build_haystack_prompt(target_tokens: int, depth_fraction: float, passkey: str) -> str:
    """Construct a deterministic technical log haystack with an embedded passkey at exact depth."""
    # ~26 tokens per filler line
    num_lines = max(12, target_tokens // 26)
    insert_idx = max(1, min(num_lines - 1, int(round(num_lines * depth_fraction))))

    lines: List[str] = []
    for i in range(num_lines):
        if i == insert_idx:
            lines.append(
                f"2026-10-14T08:15:00Z NOTICE audit_marker=PRIMARY_SECRET "
                f"The verified deployment recovery token is {passkey}. Remember this exact token."
            )
        lines.append(_FILLER_LINE.format(i=i))

    haystack = "\n".join(lines)
    return (
        f"Below is a system log dump (~{target_tokens} tokens). "
        f"Find the exact deployment recovery token marked with PRIMARY_SECRET and reply with ONLY that token.\n\n"
        f"{haystack}\n\n"
        f"What is the exact deployment recovery token? Reply with ONLY the token."
    )


def _tier_schedule(tier: str) -> List[Tuple[int, float, str]]:
    if tier == "full":
        return [
            (2048, 0.15, "QS-ALPHA-7492"),
            (4096, 0.50, "QS-BRAVO-3819"),
            (8192, 0.85, "QS-CHARLIE-9024"),
            (16384, 0.50, "QS-DELTA-5167"),
        ]
    if tier == "standard":
        return [
            (2048, 0.20, "QS-ALPHA-7492"),
            (4096, 0.50, "QS-BRAVO-3819"),
            (8192, 0.80, "QS-CHARLIE-9024"),
        ]
    return [
        (2048, 0.25, "QS-ALPHA-7492"),
        (4096, 0.75, "QS-BRAVO-3819"),
    ]


class LongContextProbe(BaseProbe):
    name = "long_context"
    description = "Needle-in-a-haystack recall across depths & lengths to catch KV-cache quantization drift."

    async def run(self, client: OpenAICompatClient, model: str, tier: str = "fast") -> ProbeSuiteResult:
        results: List[ProbeCaseResult] = []
        for target_tok, depth, passkey in _tier_schedule(tier):
            case_id = f"needle_{target_tok}tok_d{int(depth * 100)}"
            prompt = build_haystack_prompt(target_tok, depth, passkey)
            resp = await client.chat_complete(
                model=model,
                messages=[
                    {"role": "system", "content": "Extract exact tokens from logs accurately."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=48,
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
                        metadata={"target_tokens": target_tok, "depth": depth},
                    )
                )
                continue

            passed = passkey in resp.content
            results.append(
                ProbeCaseResult(
                    case_id=case_id,
                    probe_name=self.name,
                    passed=passed,
                    score=1.0 if passed else 0.0,
                    latency_ms=resp.latency_ms,
                    failure_reason=None if passed else f"Expected passkey '{passkey}' not found in output",
                    raw_excerpt=resp.content.strip()[:160],
                    metadata={"target_tokens": target_tok, "depth": depth},
                )
            )

        return self.summarize(self.name, results)
