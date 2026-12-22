"""Token-budget context packer with overlapping line-range deduplication."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

from rag.models import PackedContext, RetrievedChunk

MAX_CONTEXT_TOKENS = 2000


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator calibrated closely to cl100k_base (~3.8 chars/tok)."""
    if not text:
        return 0
    # Code and punctuation use slightly more tokens per character than plain prose.
    symbols = sum(1 for ch in text if ch in "{}[]():;.,=<>_-/\\|`'\"")
    base = len(text) / 4.0
    return max(1, int(math.ceil(base + symbols * 0.12)))


def _ranges_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _overlap_ratio(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    inter = min(a[1], b[1]) - max(a[0], b[0]) + 1
    if inter <= 0:
        return 0.0
    smaller = min(a[1] - a[0] + 1, b[1] - b[0] + 1)
    return inter / max(1, smaller)


def pack_context(
    candidates: List[RetrievedChunk],
    budget_tokens: int = MAX_CONTEXT_TOKENS,
    include_prefix: bool = False,
) -> PackedContext:
    """Greedily pack highest-ranked chunks up to budget_tokens while deduplicating overlaps.

    Deduplication rule: if a lower-ranked chunk comes from the same file and overlaps >= 60%
    with an already-packed chunk's line range, it is skipped (preserving the higher-ranked span)
    so local 4K/8K models never waste context window on repeated parent sections.
    """
    packed: List[RetrievedChunk] = []
    dropped: List[RetrievedChunk] = []
    seen_ranges: Dict[str, List[Tuple[int, int]]] = {}
    deduped = 0
    total_tokens = 0
    blocks: List[str] = []

    for rc in candidates:
        c = rc.chunk
        rng = (c.line_start, c.line_end)
        existing = seen_ranges.get(c.file_path, [])
        if any(_overlap_ratio(rng, prev) >= 0.60 for prev in existing):
            deduped += 1
            continue

        body = f"{c.context_prefix}\n{c.text}" if (include_prefix and c.context_prefix) else c.text
        block = f"### Source {c.citation}\n{body}"
        tok_cost = estimate_tokens(block)

        if total_tokens + tok_cost > budget_tokens:
            dropped.append(rc)
            continue

        packed.append(rc)
        seen_ranges.setdefault(c.file_path, []).append(rng)
        total_tokens += tok_cost
        blocks.append(block)

    formatted = "\n\n---\n\n".join(blocks)
    return PackedContext(
        chunks=packed,
        dropped_chunks=dropped,
        deduped_count=deduped,
        total_tokens=total_tokens,
        budget_tokens=budget_tokens,
        formatted_text=formatted,
    )
