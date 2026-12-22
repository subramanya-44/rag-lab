"""Runtime configuration, environment overrides, and plan tier quotas for Helios."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict

# Configuration error code emitted when startup validation fails.
ERR_INVALID_CONFIG = "HL-0091"
ERR_UNKNOWN_TIER = "HL-0094"

# Environment variable prefix shared across all Helios services.
ENV_PREFIX = "HELIOS_"

# Default operational ceilings.
DEFAULT_MAX_INFLIGHT_TASKS = 256
DEFAULT_HTTP_TIMEOUT_S = 12.0
DEFAULT_GRACEFUL_DRAIN_S = 45
DEFAULT_CLOCK_SKEW_S = 30


@dataclass(frozen=True)
class TierQuota:
    """Hard resource limits enforced per tenant subscription SKU."""

    sku: str
    display_name: str
    max_tasks_per_sec: int
    max_concurrent_leases: int
    max_payload_bytes: int
    retention_days_hot: int
    audit_retention_days: int
    allow_priority_queues: bool


# Authoritative SKU definitions referenced by the API gateway and scheduler.
TIER_QUOTAS: Dict[str, TierQuota] = {
    "HL-TIER-FREE": TierQuota(
        sku="HL-TIER-FREE",
        display_name="Developer",
        max_tasks_per_sec=25,
        max_concurrent_leases=10,
        max_payload_bytes=64 * 1024,
        retention_days_hot=7,
        audit_retention_days=30,
        allow_priority_queues=False,
    ),
    "HL-TIER-PRO": TierQuota(
        sku="HL-TIER-PRO",
        display_name="Pro",
        max_tasks_per_sec=500,
        max_concurrent_leases=250,
        max_payload_bytes=512 * 1024,
        retention_days_hot=30,
        audit_retention_days=365,
        allow_priority_queues=True,
    ),
    "HL-TIER-ENT": TierQuota(
        sku="HL-TIER-ENT",
        display_name="Enterprise",
        max_tasks_per_sec=5000,
        max_concurrent_leases=2500,
        max_payload_bytes=2 * 1024 * 1024,
        retention_days_hot=90,
        audit_retention_days=2555,  # 7 years cold compliance archive.
        allow_priority_queues=True,
    ),
}


@dataclass
class HeliosConfig:
    """Validated runtime settings loaded from environment variables."""

    node_id: str = "helios-node-01"
    cluster_region: str = "us-west-2"
    listen_host: str = "0.0.0.0"
    listen_port: int = 8443
    max_inflight_tasks: int = DEFAULT_MAX_INFLIGHT_TASKS
    lease_ttl_s: int = 180
    heartbeat_interval_s: int = 20
    wal_dir: str = "/var/lib/helios/wal"
    wal_segment_mb: int = 64
    wal_fsync_mode: str = "group_commit"
    drain_timeout_s: int = DEFAULT_GRACEFUL_DRAIN_S
    tls_min_version: str = "1.3"
    enable_tail_sampling: bool = True
    feature_flags: Dict[str, bool] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "HeliosConfig":
        """Construct and validate a HeliosConfig from process environment variables."""
        cfg = cls(
            node_id=os.getenv(f"{ENV_PREFIX}NODE_ID", cls.node_id),
            cluster_region=os.getenv(f"{ENV_PREFIX}REGION", cls.cluster_region),
            listen_port=int(os.getenv(f"{ENV_PREFIX}PORT", str(cls.listen_port))),
            max_inflight_tasks=int(
                os.getenv(f"{ENV_PREFIX}MAX_INFLIGHT", str(cls.max_inflight_tasks))
            ),
            lease_ttl_s=int(os.getenv(f"{ENV_PREFIX}LEASE_TTL_S", str(cls.lease_ttl_s))),
            heartbeat_interval_s=int(
                os.getenv(f"{ENV_PREFIX}HEARTBEAT_S", str(cls.heartbeat_interval_s))
            ),
            wal_dir=os.getenv(f"{ENV_PREFIX}WAL_DIR", cls.wal_dir),
            wal_segment_mb=int(
                os.getenv(f"{ENV_PREFIX}WAL_SEGMENT_MB", str(cls.wal_segment_mb))
            ),
            wal_fsync_mode=os.getenv(f"{ENV_PREFIX}WAL_FSYNC_MODE", cls.wal_fsync_mode),
            drain_timeout_s=int(
                os.getenv(f"{ENV_PREFIX}DRAIN_TIMEOUT_S", str(cls.drain_timeout_s))
            ),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Raise ValueError tagged with HL-0091 when invariants are violated."""
        if self.lease_ttl_s < 15 or self.lease_ttl_s > 600:
            raise ValueError(
                f"{ERR_INVALID_CONFIG}: lease_ttl_s must be between 15 and 600, got {self.lease_ttl_s}"
            )
        if self.heartbeat_interval_s * 3 > self.lease_ttl_s:
            raise ValueError(
                f"{ERR_INVALID_CONFIG}: heartbeat_interval_s ({self.heartbeat_interval_s}) "
                f"must be at most one-third of lease_ttl_s ({self.lease_ttl_s})"
            )
        if self.wal_fsync_mode not in {"always", "group_commit", "os_managed"}:
            raise ValueError(
                f"{ERR_INVALID_CONFIG}: unsupported wal_fsync_mode '{self.wal_fsync_mode}'"
            )
        if self.wal_segment_mb < 8 or self.wal_segment_mb > 512:
            raise ValueError(
                f"{ERR_INVALID_CONFIG}: wal_segment_mb must be between 8 and 512"
            )
        if self.drain_timeout_s < 5:
            raise ValueError(
                f"{ERR_INVALID_CONFIG}: drain_timeout_s must be >= 5 seconds"
            )


def get_tier_quota(sku: str) -> TierQuota:
    """Look up the resource quota for a subscription SKU."""
    quota = TIER_QUOTAS.get(sku)
    if quota is None:
        raise KeyError(f"{ERR_UNKNOWN_TIER}: unrecognized tier SKU '{sku}'")
    return quota
