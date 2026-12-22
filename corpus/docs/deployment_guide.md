# Helios Deployment Guide

This guide covers production rollout mechanics, container sizing, and health probes for deploying Helios nodes on Kubernetes.

## Container Sizing and Memory Limits

Helios keeps hot priority queues and active lease maps in memory, while WAL segments use sequential page-cache writes.

- **Small / Edge Profile:** 2 vCPU, `2 GiB` memory request / `4 GiB` limit, `20 GiB` fast SSD volume for WAL segments.
- **Standard Production Profile:** 4 vCPU, `8 GiB` memory request / `12 GiB` limit, `100 GiB` NVMe volume with provisioned IOPS.
- Always mount `/var/lib/helios/wal` on persistent local NVMe or dedicated SSD volumes rather than shared network filesystems to avoid unpredictable fsync tail spikes.

## Health Probes

Configure liveness and readiness separately so transient downstream failures do not trigger cascading pod restarts:

- **Readiness Probe (`/healthz/ready`):** Returns `200` only when WAL replay has completed, disk utilization is below `85%`, and the node holds active shard assignments. Failing readiness removes the pod from ingress rotation cleanly.
- **Liveness Probe (`/healthz/live`):** Checks only that the main event loop and internal heartbeat ticker remain responsive. Do not tie liveness to external dependencies or circuit breaker state (`HL-3012`).

## Rolling Upgrades and Graceful Drain

During rolling deployments, terminate pods in order using `terminationGracePeriodSeconds: 60`:

1. Pod receives `SIGTERM` and immediately fails its readiness probe so the gateway stops routing new claims to it.
2. Active workers have `HELIOS_DRAIN_TIMEOUT_S` (default `45` seconds) to acknowledge or cleanly release in-flight leases.
3. Unfinished leases expire naturally on the replacement shard owner without losing durability because the WAL already persisted enqueue records.
4. Keep `HELIOS_DRAIN_TIMEOUT_S` strictly less than Kubernetes' `terminationGracePeriodSeconds` so the final WAL fsync finishes before `SIGKILL`.

## Environment Configuration Checklist

Required overrides per environment:

- `HELIOS_NODE_ID` — unique DNS-safe node identifier used in lease diagnostics.
- `HELIOS_REGION` — deployment region tag stamped onto telemetry spans.
- `HELIOS_WAL_FSYNC_MODE` — use `group_commit` in production; `always` is reserved for strict financial ledgers with lower throughput targets.
- `HELIOS_WAL_SEGMENT_MB` — default `64` MB; valid range is `8` to `512` MB.
