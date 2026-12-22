# Helios Security Model

Helios is designed for multi-tenant isolation where compromised client credentials or misbehaving workloads must never leak tasks or disrupt neighboring tenants.

## Threat Model Assumptions

The security design explicitly mitigates four risk classes:

1. **Cross-Tenant Data Access:** Every bearer token binds a single `tid` (tenant identifier). Scheduler lookups and shard routing always scope operations to the verified token claim rather than trusting request body parameters.
2. **Credential Replay and Long-Lived Secrets:** Bearer tokens use `HMAC-SHA256` with a short `15-minute` lifetime (`900` seconds), minimizing the blast radius of leaked logs or headers.
3. **Timing Side Channels:** Signature validation compares digests using constant-time `hmac.compare_digest` to prevent byte-by-byte forgery attacks.
4. **Transport Interception:** External ingress and internal node-to-node RPC enforce `TLS 1.3` minimum; plaintext HTTP listeners are disabled outside loopback test harnesses.

## Zero-Downtime Key Rotation

Signing keys rotate on a 30-day cadence without forcing simultaneous client re-authentication:

- Introducing a new `kid` promotes it immediately for all newly minted tokens.
- The previous signing key enters a **60-minute grace window** (`TOKEN_ROTATION_GRACE_S = 3600`) during which existing tokens remain verifiable.
- Once the grace period elapses, tokens signed with the retired key are rejected with `HL-1007`.
- Emergency revocation overrides the grace period by removing the compromised key ID from the active verifier map immediately.

## Audit Log Retention and Compliance

All authentication failures (`HL-1007`, `HL-1008`, `HL-1014`), key rotations, and quota changes emit immutable structured audit records:

- **Free Tier (`HL-TIER-FREE`):** 30 days audit retention, 7 days hot task retention.
- **Pro Tier (`HL-TIER-PRO`):** 365 days audit retention, 30 days hot task retention.
- **Enterprise Tier (`HL-TIER-ENT`):** `2555` days (7 years) cold compliance archive and `90` days hot task retention.

## Secret Handling Practices

Never embed signing secrets in container images, config maps, or repository files. Inject keys via mounted ephemeral files or a dedicated secrets manager at startup, and emit alerts if key rotation is overdue beyond 35 days.
