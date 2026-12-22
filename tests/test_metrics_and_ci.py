"""Tests for IR evaluation metrics math, failure diagnostics, and CI regression gate."""

from __future__ import annotations

import json
import math
from pathlib import Path

from evals.benchmark import compare_against_baseline
from evals.metrics import (
    classify_failure,
    failure_rate_reduction,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from rag.models import Chunk, RetrievedChunk


def _rc(file_path: str, s: int, e: int, rank: int = 1, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=f"{file_path}:{s}-{e}",
            file_path=file_path,
            text="sample",
            line_start=s,
            line_end=e,
            doc_type="markdown",
        ),
        score=score,
        rank=rank,
    )


def test_recall_hit_mrr_math():
    gt = [
        {"file": "a.md", "line_start": 10, "line_end": 20, "relevance": 2},
        {"file": "b.md", "line_start": 5, "line_end": 15, "relevance": 2},
    ]
    results = [
        _rc("x.md", 1, 10, rank=1),
        _rc("a.md", 12, 25, rank=2),
        _rc("y.md", 1, 10, rank=3),
        _rc("b.md", 1, 8, rank=4),
    ]
    assert recall_at_k(results, gt, k=1) == 0.0
    assert recall_at_k(results, gt, k=2) == 0.5
    assert recall_at_k(results, gt, k=5) == 1.0
    assert hit_at_k(results, gt, k=2) == 1.0
    assert mrr_at_k(results, gt, k=5) == 0.5  # first hit at rank 2


def test_ndcg_does_not_double_credit_duplicate_spans():
    gt = [{"file": "a.md", "line_start": 1, "line_end": 10, "relevance": 2}]
    dup_results = [
        _rc("a.md", 1, 5, rank=1),
        _rc("a.md", 6, 10, rank=2),
    ]
    assert math.isclose(ndcg_at_k(dup_results, gt, k=5), 1.0, rel_tol=1e-6)

    second_rank = [
        _rc("other.md", 1, 10, rank=1),
        _rc("a.md", 1, 10, rank=2),
    ]
    expected = ((2**2 - 1) / math.log2(3)) / ((2**2 - 1) / math.log2(2))
    assert math.isclose(ndcg_at_k(second_rank, gt, k=5), expected, rel_tol=1e-6)


def test_failure_rate_reduction_formula():
    # Matches spec example: 68% -> 84% cuts failures (32% -> 16%) by 50.0%
    assert math.isclose(failure_rate_reduction(0.68, 0.84), 50.0, rel_tol=1e-4)
    # 68% -> 68% = 0%
    assert math.isclose(failure_rate_reduction(0.68, 0.68), 0.0, abs_tol=1e-6)
    # Regression
    assert failure_rate_reduction(0.80, 0.70) < 0.0


def test_percentile():
    assert percentile([10, 20, 30, 40, 50], 50) == 30.0
    assert math.isclose(percentile([10, 20, 30, 40, 50], 95), 48.0, rel_tol=1e-6)
    assert percentile([], 50) == 0.0


def test_classify_failure_stages():
    gt = [{"file": "a.md", "line_start": 1, "line_end": 10}]
    miss = _rc("other.md", 1, 10, rank=1)
    hit_low = _rc("a.md", 2, 8, rank=8)
    hit_top = _rc("a.md", 2, 8, rank=1)

    assert classify_failure(False, False, [miss], [miss], [miss], [], [], 1.0, "ans", [])[0] == "FALSE_ANSWER"
    assert classify_failure(False, True, [], [], [], [], [], 1.0, "refused", []) is None
    assert classify_failure(True, True, [], [], [], [], gt, 1.0, "refused", [])[0] == "FALSE_ABSTENTION"
    assert classify_failure(True, False, [miss], [miss], [miss], [], gt, 1.0, "ans", [])[0] == "RETRIEVAL_MISS"
    assert classify_failure(True, False, [miss], [miss, hit_low], [miss], [], gt, 1.0, "ans", [])[0] == "RANKING_MISS"
    assert classify_failure(True, False, [hit_top], [hit_top], [], [hit_top], gt, 1.0, "ans", [])[0] == "CONTEXT_BUDGET_DROP"
    assert classify_failure(True, False, [hit_top], [hit_top], [hit_top], [], gt, 0.5, "ans", [])[0] == "GENERATION_MISS"
    assert classify_failure(True, False, [hit_top], [hit_top], [hit_top], [], gt, 1.0, "contains HL-2041", ["HL-2041"]) is None


def test_ci_regression_gate(tmp_path: Path):
    baseline = {
        "strategies": [
            {"strategy": "naive", "level": "L1", "recall_at_5": 0.70, "mrr_at_5": 0.60},
            {"strategy": "adaptive_crag", "level": "L6", "recall_at_5": 0.92, "mrr_at_5": 0.85},
        ]
    }
    bp = tmp_path / "baseline.json"
    bp.write_text(json.dumps(baseline), encoding="utf-8")

    # Pass within 2% tolerance
    ok_res = {
        "strategies": [
            {"strategy": "naive", "level": "L1", "recall_at_5": 0.69, "mrr_at_5": 0.59},
            {"strategy": "adaptive_crag", "level": "L6", "recall_at_5": 0.91, "mrr_at_5": 0.84},
        ]
    }
    assert compare_against_baseline(ok_res, bp, max_drop=0.02) == []

    # Fail when Recall@5 drops > 2%
    bad_res = {
        "strategies": [
            {"strategy": "naive", "level": "L1", "recall_at_5": 0.70, "mrr_at_5": 0.60},
            {"strategy": "adaptive_crag", "level": "L6", "recall_at_5": 0.87, "mrr_at_5": 0.80},
        ]
    }
    regs = compare_against_baseline(bad_res, bp, max_drop=0.02)
    assert len(regs) == 2
