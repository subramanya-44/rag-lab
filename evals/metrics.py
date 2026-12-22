"""Pure IR and RAG evaluation metrics: Recall@K, MRR@K, NDCG@K, failure-rate reduction, diagnostics."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from rag.models import RetrievedChunk


def chunk_matches_gt(rc: RetrievedChunk, gt_item: Dict[str, Any]) -> bool:
    """Return True if a retrieved chunk overlaps the ground-truth (file, line_start, line_end) span."""
    c = rc.chunk
    if c.file_path != gt_item["file"]:
        return False
    gt_s = int(gt_item.get("line_start", 1))
    gt_e = int(gt_item.get("line_end", 10**9))
    return c.line_start <= gt_e and gt_s <= c.line_end


def _matched_gt_indices(rc: RetrievedChunk, ground_truth: Sequence[Dict[str, Any]]) -> List[int]:
    return [idx for idx, gt in enumerate(ground_truth) if chunk_matches_gt(rc, gt)]


def recall_at_k(
    results: Sequence[RetrievedChunk],
    ground_truth: Sequence[Dict[str, Any]],
    k: int = 5,
) -> float:
    """Fraction of ground-truth spans covered by at least one chunk in top-k."""
    if not ground_truth:
        return 0.0
    covered: Set[int] = set()
    for rc in results[:k]:
        for idx in _matched_gt_indices(rc, ground_truth):
            covered.add(idx)
    return len(covered) / len(ground_truth)


def hit_at_k(
    results: Sequence[RetrievedChunk],
    ground_truth: Sequence[Dict[str, Any]],
    k: int = 5,
) -> float:
    """Binary indicator: 1.0 if at least one ground-truth span appears in top-k."""
    if not ground_truth:
        return 0.0
    for rc in results[:k]:
        if _matched_gt_indices(rc, ground_truth):
            return 1.0
    return 0.0


def mrr_at_k(
    results: Sequence[RetrievedChunk],
    ground_truth: Sequence[Dict[str, Any]],
    k: int = 5,
) -> float:
    """Mean Reciprocal Rank contribution (1/rank of first relevant hit within top-k)."""
    if not ground_truth:
        return 0.0
    for rank, rc in enumerate(results[:k], start=1):
        if _matched_gt_indices(rc, ground_truth):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    results: Sequence[RetrievedChunk],
    ground_truth: Sequence[Dict[str, Any]],
    k: int = 5,
) -> float:
    """Normalized Discounted Cumulative Gain @k with unique ground-truth span credit."""
    if not ground_truth:
        return 0.0

    used_gt: Set[int] = set()
    dcg = 0.0
    for rank, rc in enumerate(results[:k], start=1):
        matches = [idx for idx in _matched_gt_indices(rc, ground_truth) if idx not in used_gt]
        if matches:
            # Credit highest relevance span matched by this chunk (and mark matched spans used).
            best_rel = max(float(ground_truth[idx].get("relevance", 1.0)) for idx in matches)
            for idx in matches:
                used_gt.add(idx)
            dcg += (2.0**best_rel - 1.0) / math.log2(rank + 1)

    ideal_rels = sorted(
        (float(gt.get("relevance", 1.0)) for gt in ground_truth),
        reverse=True,
    )[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    if idcg == 0.0:
        return 0.0
    return min(1.0, dcg / idcg)


def failure_rate_reduction(baseline_recall: float, strategy_recall: float) -> float:
    """Compute industry-standard failure rate reduction (%) vs baseline.

    Formula: ((FailRate_base - FailRate_strat) / FailRate_base) * 100
    where FailRate = 1 - Recall@5.
    Positive value means fewer failures (improvement); negative means regression.
    """
    base_fail = max(0.0, 1.0 - baseline_recall)
    strat_fail = max(0.0, 1.0 - strategy_recall)
    if base_fail == 0.0:
        return 0.0 if strat_fail == 0.0 else -100.0
    return ((base_fail - strat_fail) / base_fail) * 100.0


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile over a sequence of numeric values."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    rank = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(s[lo])
    frac = rank - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


def classify_failure(
    answerable: bool,
    abstained: bool,
    top_k_results: Sequence[RetrievedChunk],
    full_candidates: Sequence[RetrievedChunk],
    packed_chunks: Sequence[RetrievedChunk],
    dropped_by_budget: Sequence[RetrievedChunk],
    ground_truth: Sequence[Dict[str, Any]],
    citation_accuracy: float,
    answer_text: str,
    expected_terms: Sequence[str],
    k: int = 5,
) -> Optional[Tuple[str, str]]:
    """Return (failure_stage, detail_message) for any failed query, or None if fully passed."""
    if not answerable:
        if not abstained:
            top_cite = top_k_results[0].chunk.citation if top_k_results else "none"
            return (
                "FALSE_ANSWER",
                f"Unanswerable query was answered instead of abstaining (top retrieved: {top_cite}).",
            )
        return None

    if abstained:
        return (
            "FALSE_ABSTENTION",
            "Answerable query was incorrectly abstained before generation.",
        )

    rec_k = recall_at_k(top_k_results, ground_truth, k=k)
    rec_pool = recall_at_k(full_candidates, ground_truth, k=len(full_candidates))

    if rec_k < 1.0:
        if rec_pool < 1.0:
            missing = [
                f"{gt['file']}:{gt.get('line_start')}-{gt.get('line_end')}"
                for gt in ground_truth
                if not any(chunk_matches_gt(rc, gt) for rc in full_candidates)
            ]
            return (
                "RETRIEVAL_MISS",
                f"Missed in top-{len(full_candidates)} candidate pool: {', '.join(missing)}",
            )
        dropped_gt = [
            f"{gt['file']}:{gt.get('line_start')}-{gt.get('line_end')}"
            for gt in ground_truth
            if not any(chunk_matches_gt(rc, gt) for rc in top_k_results[:k])
        ]
        return (
            "RANKING_MISS",
            f"Found in top-{len(full_candidates)} pool but ranked below top-{k}: {', '.join(dropped_gt)}",
        )

    # Check if token budget packer dropped any relevant chunk that made top-k
    packed_rec = recall_at_k(packed_chunks, ground_truth, k=max(1, len(packed_chunks)))
    if packed_rec < rec_k and dropped_by_budget:
        return (
            "CONTEXT_BUDGET_DROP",
            f"Token budget dropped relevant chunk(s) ({len(dropped_by_budget)} chunk(s) truncated).",
        )

    # Generation / citation check
    if citation_accuracy < 1.0:
        return (
            "GENERATION_MISS",
            f"Citation verification accuracy was {citation_accuracy:.0%} (< 100%).",
        )
    if expected_terms:
        ans_low = answer_text.lower()
        missing_terms = [t for t in expected_terms if t.lower() not in ans_low]
        if len(missing_terms) == len(expected_terms):
            return (
                "GENERATION_MISS",
                f"Answer missed all expected key terms: {', '.join(missing_terms)}",
            )

    return None
