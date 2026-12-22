"""Half-open circuit breaker with sliding-window failure accounting."""

from __future__ import annotations

import enum
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

ERR_CIRCUIT_OPEN = "HL-3012"
ERR_PROBE_REJECTED = "HL-3019"

DEFAULT_FAILURE_THRESHOLD = 0.50
DEFAULT_MIN_SAMPLES = 20
DEFAULT_WINDOW_SECONDS = 30.0
DEFAULT_COOLDOWN_SECONDS = 15.0
HALF_OPEN_PROBE_LIMIT = 3


class BreakerState(str, enum.Enum):
    """Lifecycle states of a downstream dependency breaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """Raised immediately when calls are short-circuited to protect upstream pools."""


@dataclass
class BreakerSnapshot:
    """Point-in-time telemetry snapshot exported to metrics scraping."""

    dependency: str
    state: BreakerState
    failure_rate: float
    sample_count: int
    opened_at: Optional[float]


class SlidingWindowCircuitBreaker:
    """Protects Helios workers from cascading stalls on slow or failing dependencies."""

    def __init__(
        self,
        dependency: str,
        failure_threshold: float = DEFAULT_FAILURE_THRESHOLD,
        min_samples: int = DEFAULT_MIN_SAMPLES,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
    ) -> None:
        self.dependency = dependency
        self.failure_threshold = failure_threshold
        self.min_samples = min_samples
        self.window_seconds = window_seconds
        self.cooldown_seconds = cooldown_seconds
        self._state = BreakerState.CLOSED
        self._events: Deque[tuple[float, bool]] = deque()
        self._opened_at: Optional[float] = None
        self._half_open_probes_inflight = 0
        self._half_open_successes = 0

    def _evict_stale(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def allow_request(self, now: Optional[float] = None) -> bool:
        """Check whether a call may proceed under the current breaker state."""
        current = time.monotonic() if now is None else now
        if self._state == BreakerState.CLOSED:
            return True

        if self._state == BreakerState.OPEN:
            assert self._opened_at is not None
            if (current - self._opened_at) >= self.cooldown_seconds:
                self._state = BreakerState.HALF_OPEN
                self._half_open_probes_inflight = 1
                self._half_open_successes = 0
                return True
            raise CircuitOpenError(
                f"{ERR_CIRCUIT_OPEN}: breaker for '{self.dependency}' is OPEN; "
                f"retry after {self.cooldown_seconds:.1f}s cooldown"
            )

        # HALF_OPEN allows a strict quota of concurrent canary probes.
        if self._half_open_probes_inflight >= HALF_OPEN_PROBE_LIMIT:
            raise CircuitOpenError(
                f"{ERR_PROBE_REJECTED}: half-open probe budget exhausted for '{self.dependency}'"
            )
        self._half_open_probes_inflight += 1
        return True

    def record_outcome(self, succeeded: bool, now: Optional[float] = None) -> None:
        """Update sliding window statistics and apply state transitions."""
        current = time.monotonic() if now is None else now
        if self._state == BreakerState.HALF_OPEN:
            self._half_open_probes_inflight = max(0, self._half_open_probes_inflight - 1)
            if succeeded:
                self._half_open_successes += 1
                if self._half_open_successes >= HALF_OPEN_PROBE_LIMIT:
                    self._state = BreakerState.CLOSED
                    self._events.clear()
                    self._opened_at = None
            else:
                self._trip_open(current)
            return

        self._evict_stale(current)
        self._events.append((current, succeeded))

        if len(self._events) < self.min_samples:
            return
        failures = sum(1 for _, ok in self._events if not ok)
        failure_rate = failures / len(self._events)
        if failure_rate >= self.failure_threshold:
            self._trip_open(current)

    def _trip_open(self, now: float) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = now
        self._half_open_probes_inflight = 0
        self._half_open_successes = 0

    def snapshot(self, now: Optional[float] = None) -> BreakerSnapshot:
        """Expose current breaker metrics without mutating state transitions."""
        current = time.monotonic() if now is None else now
        self._evict_stale(current)
        count = len(self._events)
        rate = 0.0 if count == 0 else sum(1 for _, ok in self._events if not ok) / count
        return BreakerSnapshot(
            dependency=self.dependency,
            state=self._state,
            failure_rate=round(rate, 4),
            sample_count=count,
            opened_at=self._opened_at,
        )
