# Helios System Architecture

Helios is a distributed task execution and telemetry platform built for multi-tenant workloads requiring at-least-once task delivery, bounded tail latency, and verifiable durability without external message broker dependencies.

## Topology Overview

A Helios cluster consists of three cooperating planes:

1. **Ingress Gateway:** Terminates TLS 1.3, validates tenant HMAC bearer tokens, checks subscription SKU quotas (`HL-TIER-FREE`, `HL-TIER-PRO`, `HL-TIER-ENT`), and hashes tenant identifiers to virtual shards.
2. **Scheduler Nodes:** Maintain in-memory priority queues backed by a tiered write-ahead log (WAL). Each node owns a disjoint subset of the 128 virtual shards.
3. **Observability Pipeline:** Buffers OpenTelemetry spans with tail-based sampling and enforces label cardinality limits before flushing to time-series storage.

## Write Path and Consistency Model

Helios intentionally separates control-plane consistency from observability consistency:

- **Task Leases (Linearizable per Shard):** When a worker claims a task, the shard leader increments a monotonic fencing token and records the assignment in the active WAL segment before responding. Any downstream storage write or completion acknowledgement carrying an older fencing token is rejected with `HL-2042`.
- **Group Commit Durability:** Writes are appended sequentially using `group_commit` fsync mode by default. Multiple concurrent client writes share a single disk barrier, yielding predictable throughput while surviving single-process crashes.
- **Telemetry Streams (Eventual):** Metrics and traces are buffered asynchronously and dropped under extreme backpressure (`HL-5027`) rather than blocking task dispatch.

## Shard Routing and Failure Isolation

Tenant traffic is partitioned deterministically across `128` virtual shards using BLAKE2b hashing on the prefixed key `hl_shard:<tenant_id>`. Keeping shard ownership stateless inside the routing function allows ingress gateways to route requests identically without coordinating over a central directory.

Downstream dependencies—such as webhook targets and artifact stores—are wrapped behind per-dependency sliding-window circuit breakers so a stalled external endpoint cannot exhaust worker threads across unrelated tenants.

## Key Design Constraints

- **No Shared Mutable Queue:** Workers never poll a central relational table; lease claims happen strictly in memory on the shard owner.
- **Bounded Recovery Time:** Periodic snapshots every 10,000 entries cap WAL replay time after node restarts.
- **Explicit Backpressure:** When queue depth reaches capacity, Helios fails fast with `HL-2049` instead of growing heap usage until the kernel OOM killer terminates the process.
