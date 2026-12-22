"""OpenTelemetry span batching, tail-sampling rules, and cardinality guardrails."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

ERR_CARDINALITY_EXCEEDED = "HL-5023"
ERR_EXPORT_DROPPED = "HL-5027"

MAX_LABEL_CARDINALITY = 500
SPAN_BATCH_MAX_SIZE = 512
SPAN_BATCH_FLUSH_INTERVAL_MS = 2500
SLOW_TRACE_THRESHOLD_MS = 250.0
BASELINE_SAMPLE_RATE = 0.05  # Keep 5% of healthy fast traces.


@dataclass
class SpanRecord:
    """Lightweight representation of a single distributed tracing span."""

    trace_id: str
    span_id: str
    operation: str
    duration_ms: float
    status_code: int = 200
    attributes: Dict[str, str] = field(default_factory=dict)


class CardinalityGuard:
    """Caps unique label values per metric series to prevent TSDB OOM crashes."""

    def __init__(self, max_unique_values: int = MAX_LABEL_CARDINALITY) -> None:
        self.max_unique_values = max_unique_values
        self._seen: Dict[str, Set[str]] = {}
        self.overflow_events = 0

    def sanitize(self, metric_name: str, label_value: str) -> str:
        """Return label_value if within budget, otherwise collapse to '__other__'."""
        bucket = self._seen.setdefault(metric_name, set())
        if label_value in bucket:
            return label_value
        if len(bucket) >= self.max_unique_values:
            self.overflow_events += 1
            return "__other__"
        bucket.add(label_value)
        return label_value


class TailSampler:
    """Retains 100% of errors and slow traces while down-sampling nominal traffic."""

    def __init__(
        self,
        slow_threshold_ms: float = SLOW_TRACE_THRESHOLD_MS,
        baseline_rate: float = BASELINE_SAMPLE_RATE,
    ) -> None:
        self.slow_threshold_ms = slow_threshold_ms
        self.baseline_rate = baseline_rate

    def should_keep(self, span: SpanRecord) -> bool:
        """Decide whether a completed span should be exported to durable trace storage."""
        if span.status_code >= 500:
            return True
        if span.duration_ms >= self.slow_threshold_ms:
            return True
        bucket = hash(span.trace_id) % 1000
        return bucket < int(self.baseline_rate * 1000)


class SpanBatcher:
    """Buffers sampled spans until size limit or periodic flush fires."""

    def __init__(self, max_batch_size: int = SPAN_BATCH_MAX_SIZE) -> None:
        self.max_batch_size = max_batch_size
        self._buffer: List[SpanRecord] = []
        self.dropped_count = 0

    def add(self, span: SpanRecord) -> bool:
        """Append a span; returns True when caller should trigger an immediate flush."""
        if len(self._buffer) >= self.max_batch_size * 4:
            self.dropped_count += 1
            return True
        self._buffer.append(span)
        return len(self._buffer) >= self.max_batch_size

    def drain(self) -> List[SpanRecord]:
        """Atomically swap out buffered spans for export."""
        batch = self._buffer
        self._buffer = []
        return batch
