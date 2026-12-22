# Migration Guide: Helios v2 to v3

Helios v3 introduces monotonic fencing tokens, BLAKE2b shard routing, and stricter WAL integrity checks. Plan migrations per cluster during a low-traffic window.

## Breaking Changes

1. **Removed Offset Pagination:** `GET /v3/tasks?offset=` is no longer supported. Update all client integrations to pass the opaque `next_cursor` token returned by the previous page.
2. **Mandatory Fencing Tokens:** v2 allowed workers to acknowledge tasks with only `task_id` and `worker_id`. v3 requires `fencing_token` on both `renew_lease` and `acknowledge`; stale writers fail with HTTP `409` (`HL-2042`).
3. **WAL Binary Format Upgrade:** Segment magic bytes changed from `HLW2` to `HLW3` to carry explicit 64-bit sequence numbers and shard IDs. v3 nodes refuse to replay `HLW2` segments directly and emit `HL-4088`.
4. **Dead-Letter Queue Rename:** Failed tasks exceeding 5 attempts now route to `helios.dlq.v3` instead of `helios.dead_letters`.

## Deprecated Environment Variables

| Legacy v2 Variable | v3 Replacement | Removal Target |
| :--- | :--- | :--- |
| `HELIOS_LEASE_TIMEOUT_SEC` | `HELIOS_LEASE_TTL_S` | v3.2 (removed) |
| `HELIOS_WAL_SYNC_POLICY` | `HELIOS_WAL_FSYNC_MODE` | v3.2 (removed) |
| `HELIOS_MAX_QUEUE_SIZE` | `HELIOS_MAX_INFLIGHT` | v3.3 (compatibility shim active) |
| `HELIOS_TOKEN_EXPIRY_SEC` | Configured via `TOKEN_TTL_SECONDS` (`900s`) | v3.2 (removed) |

## Safe Rollback Procedure

Because `HLW3` segments cannot be parsed by v2 binaries, follow this sequence when rolling back before cutover completes:

1. Pause new task ingestion at the ingress gateway and wait for active queues to drain below 5%.
2. Capture a clean snapshot export in JSONL format from the v3 cluster using the snapshot tool.
3. Re-enable v2 nodes pointing to an empty WAL directory (do not mount the `HLW3` directory).
4. Replay the exported pending tasks through the v2 ingress API with original `Idempotency-Key` headers to prevent duplicates.
5. Re-open traffic once error rates stay below `0.1%` for 10 consecutive minutes.

## Post-Migration Verification

After upgrading, verify three invariants:
- Readiness endpoint `/healthz/ready` reports `200` on all shard owners.
- Zero `HL-2042` spikes from un-upgraded workers still running v2 SDKs.
- Audit log export confirms `HL-TIER-ENT` retention remains set to `2555` days.
