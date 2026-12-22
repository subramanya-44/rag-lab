# Helios Performance Tuning Guide

This guide summarizes latency budgets, sampling economics, and operational tuning knobs validated on production Helios clusters.

## Latency Targets and Tail Behavior

Nominal enqueue-to-claim latency stays below `12 ms` P50 and `35 ms` P99 under balanced load. When tail latency degrades above `100 ms`, inspect these three bottlenecks first:

1. **WAL Fsync Contention:** Switching from `always` to `group_commit` cuts disk flush stalls by 4x–7x on NVMe SSDs while preserving crash durability across committed batches.
2. **Garbage Collection Pauses:** Unbounded in-flight payloads bloat heap pressure. Keep payload ceilings enforced per SKU (`64 KiB` / `512 KiB` / `2 MiB`) and monitor stop-the-world pauses exceeding `30s`, which trigger lease expiration spikes (`HL-2041`).
3. **Queue Depth Saturation:** Alert at `70%` of `max_queue_depth` (`7,000` pending tasks on the default `10,000` ceiling) so operators scale workers before producers receive `HL-2049`.

## Telemetry Cost and Cardinality Tuning

Unbounded metric labels—such as raw `task_id` or user emails—can crash the time-series database during traffic spikes. Helios enforces `MAX_LABEL_CARDINALITY = 500` unique values per metric series via `CardinalityGuard`; overflow values collapse safely into `__other__` and increment the overflow counter (`HL-5023`).

### Tail-Based Span Sampling

Head-based sampling misses rare latency outliers. Helios uses `TailSampler` to:
- Retain **100%** of error spans (`status_code >= 500`).
- Retain **100%** of slow traces exceeding `250 ms`.
- Down-sample healthy fast traces to **5%** (`BASELINE_SAMPLE_RATE = 0.05`).

Spans are buffered in batches of up to `512` records and flushed every `2,500 ms` to amortize network overhead.

## Backoff and Retry Tuning

Default retry policy starts at `1.5s`, doubles on every subsequent failure attempt, and caps at `60.0s` with `25%` jitter. Adding jitter prevents synchronized retry waves ("thundering herds") from slamming a shard immediately after recovery. Tasks exhausting all `5` delivery attempts route deterministically to `helios.dlq.v3` (`HL-2055`).
