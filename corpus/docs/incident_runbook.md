# Helios Incident Runbook

This runbook documents triage and recovery procedures for the highest-frequency production alerts in Helios clusters. Always verify the affected `shard_id` and `tenant_id` before executing state-mutating commands.

## HL-2041: Lease Expiration Spike

### Symptoms
- Workers log repeated `HL-2041` errors when calling `renew_lease` or `acknowledge`.
- Task redelivery count climbs while active worker CPU remains elevated or stalled on garbage collection.

### Root Cause
A worker failed to emit a heartbeat within the configured lease TTL (default `180` seconds). Common triggers include long blocking I/O inside user handlers, noisy-neighbor CPU throttling, or network partition between the worker pool and shard leader.

### Remediation
1. Confirm the worker heartbeat interval is at most one-third of `HELIOS_LEASE_TTL_S` (default `20s` heartbeat for `180s` lease).
2. Inspect worker pause metrics (`process_gc_pause_seconds`) for stop-the-world stalls exceeding 30 seconds.
3. If the task legitimately runs longer than 3 minutes, split it into idempotent subtasks rather than blindly raising the lease TTL above 600 seconds.
4. Drain stuck pods cleanly so `reap_expired_leases` hands work back to healthy peers with a newer fencing token.

## HL-3012: Circuit Breaker Open

### Symptoms
- Outbound worker calls fail immediately with `HL-3012` without hitting the downstream socket timeout.
- Breaker telemetry reports state `open` after at least 20 samples in a 30-second sliding window crossed the 50% failure rate threshold.

### Remediation
1. Do not force-reset the breaker during an active downstream outage; doing so causes retry storms.
2. Verify downstream health independently using curl or synthetic probes.
3. After the 15-second cooldown elapses, Helios transitions automatically to `half_open` and admits up to 3 canary probes. If all 3 succeed, traffic resumes normally.
4. If probes repeatedly fail with `HL-3019`, page the downstream service owner and pause affected tenant queues.

## HL-4088: WAL Frame Corruption

### Symptoms
- Node startup aborts during `verify_replay` with `HL-4088` citing magic byte mismatch or CRC32C discrepancy.

### Remediation
1. Quarantine the damaged segment file immediately; never delete it before capturing checksums for postmortem analysis.
2. Check host disk SMART status and kernel dmesg logs for I/O errors or unclean power loss.
3. Restart the node from the last verified snapshot offset prior to the corrupted frame and replay healthy successor replicas.
4. Verify disk utilization remains below the `85%` high-watermark (`HL-4097`) to prevent partial segment writes.

## Escalation Policy

- **SEV-1 (Global outage or WAL corruption):** Page the Helios storage on-call within 5 minutes and post status updates every 15 minutes.
- **SEV-2 (Single shard degradation or persistent HL-3012):** Acknowledge within 15 minutes; mitigate before root-cause deep dive.
- **SEV-3 (Cardinality overflow HL-5023):** Handle during business hours by auditing new metric label deployments.
