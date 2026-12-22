# ADR-004: Tiered WAL Compaction Over LSM Trees

- **Status:** Accepted
- **Date:** 2026-06-14
- **Owners:** Core Storage Team

## Context

Helios needs durable append-only persistence for task enqueue events, lease transitions, and acknowledgements. Because active working sets live inside shard memory, disk storage exists strictly for crash recovery and audit replay rather than ad-hoc range scans.

We evaluated two storage layouts:
1. **Embedded LSM Tree (RocksDB-style):** Excellent point lookup and sorted range query speed, plus built-in compaction and bloom filters.
2. **Custom Tiered Write-Ahead Log (WAL) with Periodic Snapshots:** Sequential binary frames guarded by magic bytes (`HLW3`) and trailing CRC32C checksums.

## Decision

Helios adopts a **tiered WAL with periodic snapshots every 10,000 entries** and drops fully superseded closed segments once a durable snapshot covers their highest sequence number.

## Rationale

- **Lower Write Amplification:** LSM trees rewrite immutable SSTables across multiple levels, creating 8x–12x write amplification and unpredictable compaction I/O stalls during bursts. Sequential WAL appends achieve ~1.1x write amplification.
- **Deterministic Integrity Verification:** Every frame carries an explicit 32-bit CRC so corrupt bytes after unclean shutdowns trigger `HL-4088` immediately during replay instead of silently poisoning in-memory queues.
- **Simpler Memory Footprint:** Running Helios on constrained 8 GB edge nodes leaves no room for large LSM block caches and memtables alongside worker runtimes.
- **Fast Compaction Trigger:** Closing segments at 64 MB and compacting once 8 closed segments accumulate keeps disk usage predictable without blocking active appends.

## Consequences and Trade-offs

- **No Historical Range Queries on Disk:** Auditing old task state requires shipping events to the external archive pipeline rather than querying local WAL segments.
- **Snapshot Discipline Required:** If snapshot generation stalls, closed WAL segments accumulate and can push disk usage above the `85%` high-watermark (`HL-4097`).
- **Operational Simplicity:** Operators can inspect, copy, or quarantine individual segment files using standard Unix tools without specialized compaction repair CLIs.
