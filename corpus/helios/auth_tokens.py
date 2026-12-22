"""Short-lived HMAC token minting, verification, and zero-downtime key rotation."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import Dict, Optional

ERR_TOKEN_INVALID = "HL-1007"
ERR_TOKEN_EXPIRED = "HL-1008"
ERR_SCOPE_DENIED = "HL-1014"

TOKEN_TTL_SECONDS = 900  # 15 minutes.
TOKEN_ROTATION_GRACE_S = 3600  # Previous signing key remains valid for 60 minutes.
CLOCK_SKEW_TOLERANCE_S = 30
SIGNING_ALGORITHM = "HMAC-SHA256"


class TokenVerificationError(PermissionError):
    """Raised when a bearer token fails signature, expiry, or audience validation."""


@dataclass(frozen=True)
class TokenClaims:
    """Verified identity claims extracted from a Helios bearer token."""

    subject: str
    tenant_id: str
    scopes: tuple[str, ...]
    key_id: str
    issued_at: int
    expires_at: int


class TokenService:
    """Issues and verifies compact HMAC tokens with overlapping rotation keys."""

    def __init__(self, active_kid: str, active_secret: bytes) -> None:
        self._active_kid = active_kid
        self._keys: Dict[str, tuple[bytes, Optional[float]]] = {
            active_kid: (active_secret, None)
        }

    def rotate_key(self, new_kid: str, new_secret: bytes, now: Optional[float] = None) -> None:
        """Promote a new signing key while retaining the old key during grace period."""
        current = time.time() if now is None else now
        old_secret, _ = self._keys[self._active_kid]
        self._keys[self._active_kid] = (old_secret, current + TOKEN_ROTATION_GRACE_S)
        self._keys[new_kid] = (new_secret, None)
        self._active_kid = new_kid

    def _sign(self, key: bytes, body: bytes) -> str:
        digest = hmac.new(key, body, hashlib.sha256).digest()
        return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")

    def mint(
        self,
        subject: str,
        tenant_id: str,
        scopes: tuple[str, ...],
        ttl_s: int = TOKEN_TTL_SECONDS,
        now: Optional[float] = None,
    ) -> str:
        """Create a signed token bound to a single tenant and explicit scope tuple."""
        issued = int(time.time() if now is None else now)
        payload = {
            "sub": subject,
            "tid": tenant_id,
            "scp": list(scopes),
            "kid": self._active_kid,
            "iat": issued,
            "exp": issued + ttl_s,
        }
        body = base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).rstrip(b"=")
        secret, _ = self._keys[self._active_kid]
        signature = self._sign(secret, body)
        return f"{body.decode('ascii')}.{signature}"

    def verify(self, token: str, now: Optional[float] = None) -> TokenClaims:
        """Validate signature, key rotation window, and expiration with skew allowance."""
        current = int(time.time() if now is None else now)
        parts = token.split(".")
        if len(parts) != 2:
            raise TokenVerificationError(f"{ERR_TOKEN_INVALID}: malformed token structure")

        body_b64, sig_b64 = parts
        padded = body_b64 + "=" * (-len(body_b64) % 4)
        try:
            payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
        except Exception as exc:
            raise TokenVerificationError(f"{ERR_TOKEN_INVALID}: invalid token payload") from exc

        kid = payload.get("kid", "")
        key_entry = self._keys.get(kid)
        if key_entry is None:
            raise TokenVerificationError(f"{ERR_TOKEN_INVALID}: unknown signing key '{kid}'")

        secret, retired_at = key_entry
        if retired_at is not None and current > retired_at:
            raise TokenVerificationError(
                f"{ERR_TOKEN_INVALID}: signing key '{kid}' exited rotation grace window"
            )

        expected_sig = self._sign(secret, body_b64.encode("ascii"))
        if not hmac.compare_digest(expected_sig, sig_b64):
            raise TokenVerificationError(f"{ERR_TOKEN_INVALID}: signature mismatch")

        exp = int(payload.get("exp", 0))
        if current > exp + CLOCK_SKEW_TOLERANCE_S:
            raise TokenVerificationError(f"{ERR_TOKEN_EXPIRED}: token expired at {exp}")

        return TokenClaims(
            subject=payload["sub"],
            tenant_id=payload["tid"],
            scopes=tuple(payload.get("scp", [])),
            key_id=kid,
            issued_at=int(payload["iat"]),
            expires_at=exp,
        )
