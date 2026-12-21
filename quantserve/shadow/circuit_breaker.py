"""Per-candidate outage circuit breaker (closed -> open -> half_open) for zero-latency failover."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Dict, Optional, Tuple


def is_outage_status(status_code: Optional[int]) -> bool:
    """Return True for transport/timeout (None), HTTP 429 rate limits, or HTTP 5xx server outages.

    Client schema/auth errors (400, 401, 403, 404, 422) do NOT trip the outage circuit breaker.
    """
    if status_code is None:
        return True
    return status_code == 429 or status_code >= 500


@dataclass
class _CircuitEntry:
    consecutive_failures: int = 0
    open_until: float = 0.0
    probe_in_flight: bool = False
    total_trips: int = 0
    last_error: str = ""
    last_tripped_at: float = 0.0


class CandidateCircuitBreaker:
    """In-memory per-candidate circuit breaker preventing dead candidates from stalling live traffic."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._entries: Dict[str, _CircuitEntry] = {}

    def _entry(self, key: str) -> _CircuitEntry:
        ent = self._entries.get(key)
        if ent is None:
            ent = _CircuitEntry()
            self._entries[key] = ent
        return ent

    def is_open(self, key: str) -> bool:
        """Return True when `key` is currently inside an active open cooldown window (non-mutating)."""
        ent = self._entries.get(key)
        if ent is None or ent.open_until <= 0.0:
            return False
        return self._clock() < ent.open_until

    def try_acquire(
        self,
        key: str,
        *,
        failure_threshold: int = 3,
        cooldown_s: float = 60.0,
    ) -> Tuple[bool, str]:
        """Check whether a live request may try `key`.

        Returns `(allowed, state)` where `state` is `"closed"`, `"half_open"`, or `"open"`.
        """
        if failure_threshold <= 0:
            return True, "closed"
        ent = self._entries.get(key)
        if ent is None or ent.open_until <= 0.0:
            return True, "closed"

        now = self._clock()
        if now < ent.open_until:
            return False, "open"

        # Cooldown elapsed: allow exactly one half-open probe; keep concurrent callers bypassed.
        if ent.probe_in_flight:
            return False, "open"
        ent.probe_in_flight = True
        return True, "half_open"

    def record_success(self, key: str) -> None:
        """Close the circuit and reset consecutive failures after a healthy response."""
        ent = self._entries.get(key)
        if ent is None:
            return
        ent.consecutive_failures = 0
        ent.open_until = 0.0
        ent.probe_in_flight = False
        ent.last_error = ""

    def release_probe(self, key: str) -> None:
        """Release a half-open probe slot when a non-outage error (e.g. HTTP 400) occurred."""
        ent = self._entries.get(key)
        if ent is None:
            return
        ent.probe_in_flight = False

    def record_failure(
        self,
        key: str,
        *,
        failure_threshold: int = 3,
        cooldown_s: float = 60.0,
        reason: str = "",
    ) -> bool:
        """Record an outage failure; returns True if the circuit is now open."""
        if failure_threshold <= 0:
            return False
        ent = self._entry(key)
        now = self._clock()
        was_half_open = ent.probe_in_flight
        ent.probe_in_flight = False
        ent.consecutive_failures += 1
        if reason:
            ent.last_error = reason[:200]

        if was_half_open or ent.consecutive_failures >= failure_threshold:
            ent.open_until = now + max(1.0, float(cooldown_s))
            ent.last_tripped_at = now
            ent.total_trips += 1
            return True
        return False

    def reset(self, key: Optional[str] = None) -> None:
        """Clear circuit state for one candidate or all candidates (e.g. on config change)."""
        if key is None:
            self._entries.clear()
        else:
            self._entries.pop(key, None)

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        """Return JSON-serializable state for all tracked candidates."""
        now = self._clock()
        out: Dict[str, Dict[str, Any]] = {}
        for key, ent in self._entries.items():
            if ent.open_until > 0.0 and now < ent.open_until:
                st = "open"
                remaining = round(max(0.0, ent.open_until - now), 1)
            elif ent.open_until > 0.0:
                st = "half_open"
                remaining = 0.0
            else:
                st = "closed"
                remaining = 0.0
            out[key] = {
                "state": st,
                "consecutive_failures": ent.consecutive_failures,
                "cooldown_remaining_s": remaining,
                "total_trips": ent.total_trips,
                "last_error": ent.last_error or None,
            }
        return out
