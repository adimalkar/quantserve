"""Deterministic Coding Canary Probe: executes generated Python in an isolated subprocess."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import re
import subprocess
import sys
import tempfile
from typing import List, Tuple

try:
    import resource as _resource
except ImportError:  # pragma: no cover - Windows
    _resource = None  # type: ignore[assignment]

from quantserve.bench.client import OpenAICompatClient
from quantserve.probes.base import BaseProbe
from quantserve.schemas import ProbeCaseResult, ProbeSuiteResult

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class CodingTask:
    case_id: str
    prompt: str
    test_harness: str


_TASKS: List[CodingTask] = [
    CodingTask(
        case_id="code_merge_intervals",
        prompt=(
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges all overlapping or adjacent touching intervals (e.g. [1,3] and [3,5] merge to [1,5]) "
            "and returns them sorted by start. Return only valid Python code."
        ),
        test_harness=(
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]\n"
            "assert merge_intervals([[4, 5], [1, 4]]) == [[1, 5]]\n"
            "assert merge_intervals([[1, 10], [2, 3], [4, 5]]) == [[1, 10]]\n"
        ),
    ),
    CodingTask(
        case_id="code_rle_decode",
        prompt=(
            "Write a Python function `decode_rle(s: str) -> str` that decodes run-length encoded strings "
            "where multi-digit counts precede a single character, e.g. '12a3b' -> 'aaaaaaaaaaaabbb' and '' -> ''. "
            "Return only valid Python code."
        ),
        test_harness=(
            "assert decode_rle('') == ''\n"
            "assert decode_rle('3a2b1c') == 'aaabbc'\n"
            "assert decode_rle('12x1y') == 'xxxxxxxxxxxxy'\n"
            "assert decode_rle('10a2b') == 'aaaaaaaaaabb'\n"
        ),
    ),
    CodingTask(
        case_id="code_balanced_brackets",
        prompt=(
            "Write a Python function `is_balanced(s: str) -> bool` that checks if (), [], and {} brackets "
            "are properly balanced, ignoring any bracket characters that appear inside double-quoted strings "
            '(supporting escaped quotes \\" inside strings). Return only valid Python code.'
        ),
        test_harness=(
            "assert is_balanced('({[]})') is True\n"
            "assert is_balanced('([)]') is False\n"
            "assert is_balanced('{\"a\": \"[not closed\"}') is True\n"
            "assert is_balanced('[\"a\\\\\"[\", (1)]') is True\n"
            "assert is_balanced('(\"unclosed\"') is False\n"
        ),
    ),
]


def extract_python_code(text: str) -> str:
    """Extract Python source from a markdown code fence or return stripped raw text."""
    match = _CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _apply_posix_limits(cpu_s: int) -> None:
    """Apply conservative POSIX rlimits inside the coding-canary child process."""
    if _resource is None:  # pragma: no cover
        return
    for res_name, soft_limit in (
        ("RLIMIT_CPU", max(2, cpu_s)),
        ("RLIMIT_FSIZE", 1 * 1024 * 1024),  # 1 MiB max file write
        ("RLIMIT_NOFILE", 64),
    ):
        res_id = getattr(_resource, res_name, None)
        if res_id is None:
            continue
        try:
            _, hard = _resource.getrlimit(res_id)
            if hard != _resource.RLIM_INFINITY:
                soft_limit = min(soft_limit, hard)
            _resource.setrlimit(res_id, (soft_limit, hard))
        except (ValueError, OSError):
            pass


def _execute_code_isolated(code: str, harness: str, timeout_s: float = 3.0) -> Tuple[bool, str]:
    """Run candidate Python code + assertions in a scrubbed, resource-limited temp subprocess."""
    script = f"{code}\n\n# --- quantserve assertions ---\n{harness}\n"
    # Scrub inherited host secrets (API keys, tokens, HOME, PATH) from child env
    safe_env = {"PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"}
    preexec = (lambda: _apply_posix_limits(int(timeout_s) + 1)) if _resource is not None else None
    try:
        with tempfile.TemporaryDirectory(prefix="qs_canary_") as sandbox_dir:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=sandbox_dir,
                env=safe_env,
                preexec_fn=preexec,
                check=False,
            )
    except subprocess.TimeoutExpired:
        return False, f"Execution timed out after {timeout_s}s"
    except OSError as exc:
        return False, f"Subprocess execution error: {exc}"

    if proc.returncode == 0:
        return True, ""
    err = (proc.stderr or proc.stdout or f"Exit code {proc.returncode}").strip()
    return False, err.splitlines()[-1][:240]


class CodingCanaryProbe(BaseProbe):
    name = "coding_canary"
    description = "Execution-verified Python edge-case tasks where aggressive 4-bit quantization degrades first."

    async def run(self, client: OpenAICompatClient, model: str, tier: str = "fast") -> ProbeSuiteResult:
        tasks = _TASKS[:2] if tier == "fast" else _TASKS
        results: List[ProbeCaseResult] = []

        for task in tasks:
            resp = await client.chat_complete(
                model=model,
                messages=[
                    {"role": "system", "content": "Return concise, self-contained Python 3 code with no external libraries or long prose."},
                    {"role": "user", "content": task.prompt},
                ],
                max_tokens=1024,
                temperature=0.0,
            )
            if not resp.ok:
                results.append(
                    ProbeCaseResult(
                        case_id=task.case_id,
                        probe_name=self.name,
                        passed=False,
                        score=0.0,
                        latency_ms=resp.latency_ms,
                        failure_reason=resp.error or "Request failed",
                    )
                )
                continue

            code = extract_python_code(resp.content)
            passed, err = await asyncio.to_thread(_execute_code_isolated, code, task.test_harness)
            if not passed and resp.finish_reason == "length":
                err = f"Output truncated (hit max_tokens=1024; finish_reason=length): {err}"
            results.append(
                ProbeCaseResult(
                    case_id=task.case_id,
                    probe_name=self.name,
                    passed=passed,
                    score=1.0 if passed else 0.0,
                    latency_ms=resp.latency_ms,
                    failure_reason=None if passed else err,
                    raw_excerpt=code[:200],
                )
            )

        return self.summarize(self.name, results)
