# Helios REST API Reference

All Helios endpoints require HTTPS with TLS 1.3 and a valid bearer token issued by the token service. Responses return JSON with an `X-Request-Id` header for trace correlation.

## Authentication and Headers

Pass the short-lived HMAC token in the `Authorization` header:

```text
Authorization: Bearer <payload>.<signature>
Idempotency-Key: <client-generated-uuid>
```

Tokens expire after 15 minutes (`900` seconds). Clients must refresh proactively; the server permits at most 30 seconds of clock skew before returning `HL-1008`.

## Task Endpoints

### POST /v3/tasks
Enqueues a new background task onto the tenant's assigned virtual shard.

- **Idempotency:** Supplying `Idempotency-Key` guarantees that retried requests after network timeouts return the original `task_id` without creating duplicate executions.
- **Priority:** Integer from `0` (highest) to `9` (lowest). Priority tiers below `5` require `HL-TIER-PRO` or `HL-TIER-ENT`.
- **Payload Limits:** `64 KiB` on Free, `512 KiB` on Pro, and `2 MiB` on Enterprise plans.

### GET /v3/tasks
Lists tasks using opaque cursor pagination. Pass `limit` (default `50`, max `200`) and `next_cursor` from the prior response. Offset-based pagination (`?offset=`) was removed in v3 to prevent deep-scan latency spikes.

### POST /v3/tasks/{task_id}/ack
Marks a leased task complete. Requests must supply both `worker_id` and `fencing_token`. Stale fencing tokens fail with HTTP `409 Conflict` and error code `HL-2042`.

## Rate Limits and Error Matrix

| HTTP Status | Error Code | Meaning | Client Action |
| :---: | :---: | :--- | :--- |
| 400 | `HL-0091` | Invalid request parameter or config invariant | Fix payload; do not retry |
| 401 | `HL-1007` | Malformed token, unknown key ID, or bad signature | Re-authenticate and rotate client token cache |
| 401 | `HL-1008` | Bearer token expired beyond 30s clock skew window | Refresh token immediately |
| 403 | `HL-1014` | Token lacks required scope for endpoint | Check tenant role bindings |
| 409 | `HL-2042` | Stale fencing token presented during ack or renew | Stop processing task; another worker owns it |
| 429 | `HL-2049` | Queue saturated or tenant RPS quota exceeded | Back off with jitter using `Retry-After` header |
| 503 | `HL-3012` | Downstream dependency circuit breaker is open | Retry after cooldown period expires |

## Retry Guidance

Clients should retry only `429`, `502`, `503`, and `504` responses using exponential backoff with jitter (base `1.5s`, factor `2x`, cap `60s`). Never blindly retry `409` (`HL-2042`) or `400` (`HL-0091`).
