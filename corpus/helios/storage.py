"""Tiered write-ahead log (WAL), CRC32C checksum verification, and shard routing."""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

ERR_WAL_CORRUPT = "HL-4088"
ERR_SHARD_UNAVAILABLE = "HL-4092"
ERR_DISK_HIGH_WATERMARK = "HL-4097"

SHARD_KEY_PREFIX = "hl_shard:"
TOTAL_VIRTUAL_SHARDS = 128
WAL_MAGIC_BYTES = b"HLW3"
WAL_COMPACTION_TRIGGER_SEGMENTS = 8
DISK_HIGH_WATERMARK_PCT = 85.0
SNAPSHOT_INTERVAL_ENTRIES = 10_000


class WalCorruptionError(RuntimeError):
    """Raised when a WAL frame fails header magic or CRC32C integrity checks."""


@dataclass(frozen=True)
class WalFrame:
    """Single durable append entry written to the active segment file."""

    sequence: int
    shard_id: int
    payload: bytes
    checksum: int


def compute_checksum(data: bytes) -> int:
    """Compute a 32-bit CRC checksum used to guard every WAL record."""
    return zlib.crc32(data) & 0xFFFFFFFF


def route_shard(tenant_id: str, total_shards: int = TOTAL_VIRTUAL_SHARDS) -> int:
    """Map a tenant identifier deterministically to a virtual shard using BLAKE2b."""
    scoped_key = f"{SHARD_KEY_PREFIX}{tenant_id}".encode("utf-8")
    digest = hashlib.blake2b(scoped_key, digest_size=8).digest()
    numeric = int.from_bytes(digest, byteorder="big", signed=False)
    return numeric % total_shards


def encode_wal_frame(sequence: int, shard_id: int, payload: bytes) -> bytes:
    """Serialize a WAL entry with magic prefix, length header, and trailing CRC."""
    header = struct.pack(">4sQHI", WAL_MAGIC_BYTES, sequence, shard_id, len(payload))
    body = header + payload
    crc = compute_checksum(body)
    return body + struct.pack(">I", crc)


def decode_wal_frame(raw: bytes) -> WalFrame:
    """Deserialize and verify a WAL record; raises HL-4088 on corruption."""
    min_size = 4 + 8 + 2 + 4 + 4
    if len(raw) < min_size:
        raise WalCorruptionError(f"{ERR_WAL_CORRUPT}: truncated WAL frame ({len(raw)} bytes)")

    body, crc_bytes = raw[:-4], raw[-4:]
    magic, sequence, shard_id, length = struct.unpack(">4sQHI", body[:18])
    if magic != WAL_MAGIC_BYTES:
        raise WalCorruptionError(f"{ERR_WAL_CORRUPT}: unexpected WAL magic {magic!r}")

    payload = body[18:]
    if len(payload) != length:
        raise WalCorruptionError(
            f"{ERR_WAL_CORRUPT}: payload length mismatch (expected {length}, got {len(payload)})"
        )

    expected_crc = struct.unpack(">I", crc_bytes)[0]
    actual_crc = compute_checksum(body)
    if expected_crc != actual_crc:
        raise WalCorruptionError(
            f"{ERR_WAL_CORRUPT}: CRC mismatch at sequence {sequence} "
            f"(expected {expected_crc:#x}, got {actual_crc:#x})"
        )
    return WalFrame(sequence=sequence, shard_id=shard_id, payload=payload, checksum=actual_crc)


class TieredWalManager:
    """Coordinates group-commit appends, compaction thresholds, and replay offsets."""

    def __init__(self, compaction_threshold: int = WAL_COMPACTION_TRIGGER_SEGMENTS) -> None:
        self.compaction_threshold = compaction_threshold
        self._sequence = 0
        self._closed_segments: List[List[WalFrame]] = []
        self._active_segment: List[WalFrame] = []
        self._last_snapshot_seq = 0

    def append(self, tenant_id: str, payload: bytes) -> Tuple[int, int]:
        """Append a record and return its monotonic sequence number and shard id."""
        self._sequence += 1
        shard_id = route_shard(tenant_id)
        frame = decode_wal_frame(encode_wal_frame(self._sequence, shard_id, payload))
        self._active_segment.append(frame)
        return self._sequence, shard_id

    def rotate_segment(self) -> bool:
        """Freeze the active segment and report whether compaction should trigger."""
        if self._active_segment:
            self._closed_segments.append(self._active_segment)
            self._active_segment = []
        return len(self._closed_segments) >= self.compaction_threshold

    def compact_until(self, snapshot_seq: int) -> int:
        """Drop closed segments fully superseded by a verified durable snapshot."""
        if snapshot_seq < self._last_snapshot_seq:
            return 0
        self._last_snapshot_seq = snapshot_seq
        retained: List[List[WalFrame]] = []
        dropped = 0
        for segment in self._closed_segments:
            if segment and segment[-1].sequence <= snapshot_seq:
                dropped += 1
            else:
                retained.append(segment)
        self._closed_segments = retained
        return dropped

    def verify_replay(self, raw_frames: List[bytes]) -> Dict[str, Optional[int]]:
        """Validate a stream of serialized WAL entries and summarize replay state."""
        last_valid_seq: Optional[int] = None
        for raw in raw_frames:
            frame = decode_wal_frame(raw)
            last_valid_seq = frame.sequence
        return {"frames_checked": len(raw_frames), "last_valid_sequence": last_valid_seq}
