"""Lease-based priority task scheduler with monotonic fencing tokens."""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# Error codes raised by the scheduling subsystem.
ERR_LEASE_EXPIRED = "HL-2041"
ERR_FENCING_STALE = "HL-2042"
ERR_QUEUE_SATURATED = "HL-2049"
ERR_MAX_ATTEMPTS = "HL-2055"

# Operational timing constants.
MAX_LEASE_TTL_S = 180
DEFAULT_HEARTBEAT_INTERVAL_S = 20
MAX_DELIVERY_ATTEMPTS = 5
RETRY_BASE_DELAY_S = 1.5
RETRY_JITTER_FACTOR = 0.25
DEAD_LETTER_QUEUE_NAME = "helios.dlq.v3"


class LeaseError(RuntimeError):
    """Raised when a worker attempts to extend or commit an invalid lease."""


@dataclass(order=True)
class ScheduledItem:
    """Priority queue entry ordered by priority tier, then due timestamp."""

    sort_key: Tuple[int, float]
    task_id: str = field(compare=False)
    tenant_id: str = field(compare=False)
    payload: Dict[str, object] = field(compare=False)
    attempt: int = field(default=1, compare=False)
    idempotency_key: Optional[str] = field(default=None, compare=False)


@dataclass
class TaskLease:
    """Active ownership record granting a worker exclusive execution rights."""

    task_id: str
    worker_id: str
    fencing_token: int
    acquired_at: float
    expires_at: float
    attempt: int

    def is_expired(self, now: Optional[float] = None) -> bool:
        """Return True if the lease deadline has passed."""
        current = time.monotonic() if now is None else now
        return current >= self.expires_at


class LeaseScheduler:
    """In-memory priority scheduler with at-least-once delivery and fencing."""

    def __init__(
        self,
        max_queue_depth: int = 10_000,
        lease_ttl_s: int = MAX_LEASE_TTL_S,
        max_attempts: int = MAX_DELIVERY_ATTEMPTS,
    ) -> None:
        self.max_queue_depth = max_queue_depth
        self.lease_ttl_s = lease_ttl_s
        self.max_attempts = max_attempts
        self._heap: List[ScheduledItem] = []
        self._active_leases: Dict[str, TaskLease] = {}
        self._dead_letters: List[ScheduledItem] = []
        self._fencing_counter = 0
        self._idempotency_index: Dict[str, str] = {}

    def compute_backoff_s(self, attempt: int) -> float:
        """Calculate capped exponential backoff delay for retry attempts."""
        exponent = max(0, attempt - 1)
        raw_delay = RETRY_BASE_DELAY_S * (2 ** exponent)
        return min(raw_delay, 60.0)

    def enqueue(
        self,
        task_id: str,
        tenant_id: str,
        payload: Dict[str, object],
        priority: int = 5,
        delay_s: float = 0.0,
        idempotency_key: Optional[str] = None,
    ) -> str:
        """Push a task onto the priority queue with optional deduplication key."""
        if idempotency_key is not None:
            existing = self._idempotency_index.get(idempotency_key)
            if existing is not None:
                return existing

        if len(self._heap) >= self.max_queue_depth:
            raise RuntimeError(
                f"{ERR_QUEUE_SATURATED}: queue depth {len(self._heap)} reached ceiling {self.max_queue_depth}"
            )

        due_at = time.monotonic() + max(0.0, delay_s)
        item = ScheduledItem(
            sort_key=(priority, due_at),
            task_id=task_id,
            tenant_id=tenant_id,
            payload=payload,
            idempotency_key=idempotency_key,
        )
        heapq.heappush(self._heap, item)
        if idempotency_key is not None:
            self._idempotency_index[idempotency_key] = task_id
        return task_id

    def claim_next(self, worker_id: str, now: Optional[float] = None) -> Optional[TaskLease]:
        """Claim the highest-priority ready task and issue a fencing token."""
        current = time.monotonic() if now is None else now
        if not self._heap:
            return None

        head = self._heap[0]
        if head.sort_key[1] > current:
            return None

        item = heapq.heappop(self._heap)
        self._fencing_counter += 1
        lease = TaskLease(
            task_id=item.task_id,
            worker_id=worker_id,
            fencing_token=self._fencing_counter,
            acquired_at=current,
            expires_at=current + self.lease_ttl_s,
            attempt=item.attempt,
        )
        self._active_leases[item.task_id] = lease
        return lease

    def renew_lease(self, task_id: str, worker_id: str, fencing_token: int) -> TaskLease:
        """Extend an active lease deadline if worker ownership and token match."""
        lease = self._active_leases.get(task_id)
        if lease is None or lease.is_expired():
            raise LeaseError(
                f"{ERR_LEASE_EXPIRED}: lease for task '{task_id}' has expired or does not exist"
            )
        if lease.worker_id != worker_id or lease.fencing_token != fencing_token:
            raise LeaseError(
                f"{ERR_FENCING_STALE}: worker '{worker_id}' presented stale token {fencing_token} "
                f"(expected {lease.fencing_token})"
            )
        now = time.monotonic()
        lease.expires_at = now + self.lease_ttl_s
        return lease

    def acknowledge(self, task_id: str, worker_id: str, fencing_token: int) -> None:
        """Complete a task after validating the caller still holds the newest fence."""
        lease = self._active_leases.get(task_id)
        if lease is None or lease.is_expired():
            raise LeaseError(f"{ERR_LEASE_EXPIRED}: cannot ack expired lease for '{task_id}'")
        if lease.worker_id != worker_id or lease.fencing_token != fencing_token:
            raise LeaseError(
                f"{ERR_FENCING_STALE}: rejected completion from stale owner '{worker_id}'"
            )
        self._active_leases.pop(task_id, None)

    def requeue_or_dead_letter(self, item: ScheduledItem) -> str:
        """Re-enqueue a failed task with backoff, or route to DLQ after max attempts."""
        self._active_leases.pop(item.task_id, None)
        if item.attempt >= self.max_attempts:
            self._dead_letters.append(item)
            return f"{ERR_MAX_ATTEMPTS}: routed task '{item.task_id}' to {DEAD_LETTER_QUEUE_NAME}"

        delay = self.compute_backoff_s(item.attempt + 1)
        next_item = ScheduledItem(
            sort_key=(item.sort_key[0], time.monotonic() + delay),
            task_id=item.task_id,
            tenant_id=item.tenant_id,
            payload=item.payload,
            attempt=item.attempt + 1,
            idempotency_key=item.idempotency_key,
        )
        heapq.heappush(self._heap, next_item)
        return "requeued"

    def reap_expired_leases(self, now: Optional[float] = None) -> List[str]:
        """Collect all tasks whose worker heartbeat stopped past lease expiration."""
        current = time.monotonic() if now is None else now
        expired_ids = [
            task_id for task_id, lease in self._active_leases.items() if lease.is_expired(current)
        ]
        for task_id in expired_ids:
            self._active_leases.pop(task_id, None)
        return expired_ids
