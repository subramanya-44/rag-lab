# RAG-Lab Measured Benchmark Results

- **Generated:** `2026-12-21T11:33:03.887051+00:00`
- **Corpus:** 14 files (117 L1 chunks / 210 child / 102 parent AST+Header chunks)
- **Dataset:** 40 labeled queries (10 exact_keyword, 10 semantic_conceptual, 10 multi_section, 10 unanswerable)
- **Embedder:** `BAAI/bge-small-en-v1.5` | **Reranker:** `cross-encoder/ms-marco-MiniLM-L6-v2` | **Generator:** `extractive`
- **Context Budget:** `2000` tokens

## Headline Results

| Strategy | Recall@5 | Recall@10 | Failure Rate vs L1 | MRR@5 | NDCG@5 | Citation Acc | Abstention Acc | False Abst | P50 / P95 (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| L1: Naive (Dense Only) | 73.9% | 86.7% | Baseline (0%) | 0.737 | 0.658 | 100.0% | 0.0% | 0.0% | 11 / 14 ms | 693 |
| L2: Parent-Child AST | 80.0% | 88.9% | -23.4% failures | 0.738 | 0.695 | 100.0% | 0.0% | 0.0% | 13 / 16 ms | 912 |
| L3: Hybrid (Dense + BM25 RRF) | 82.8% | 90.0% | -34.0% failures | 0.833 | 0.765 | 100.0% | 0.0% | 0.0% | 14 / 16 ms | 823 |
| L4: Contextual Hybrid | 88.9% | 91.7% | -57.4% failures | 0.854 | 0.806 | 100.0% | 0.0% | 0.0% | 13 / 15 ms | 1224 |
| L5: Contextual + Reranker | 85.6% | 91.7% | -44.7% failures | 0.839 | 0.776 | 100.0% | 0.0% | 0.0% | 342 / 352 ms | 1195 |
| L6: Adaptive CRAG + HyDE | 82.8% | 93.3% | -34.0% failures | 0.848 | 0.777 | 100.0% | 100.0% | 0.0% | 360 / 381 ms | 875 |
| L7: Pareto CRAG (No Reranker) | 84.4% | 93.3% | -40.4% failures | 0.857 | 0.785 | 100.0% | 100.0% | 0.0% | 30 / 52 ms | 891 |
| L8: Knowledge Graph + CRAG | 86.1% | 90.6% | -46.8% failures | 0.804 | 0.753 | 100.0% | 100.0% | 0.0% | 16 / 18 ms | 915 |

## Per-Category Breakdown

| Strategy | `exact_keyword` (R@5) | `semantic_conceptual` (R@5) | `multi_section` (R@5) | `unanswerable` (Abst Acc) |
| :--- | :---: | :---: | :---: | :---: |
| L1: Naive (Dense Only) | 85.0% | 65.0% | 71.7% | 0.0% |
| L2: Parent-Child AST | 90.0% | 70.0% | 80.0% | 0.0% |
| L3: Hybrid (Dense + BM25 RRF) | 95.0% | 75.0% | 78.3% | 0.0% |
| L4: Contextual Hybrid | 90.0% | 85.0% | 91.7% | 0.0% |
| L5: Contextual + Reranker | 85.0% | 85.0% | 86.7% | 0.0% |
| L6: Adaptive CRAG + HyDE | 80.0% | 85.0% | 83.3% | 100.0% |
| L7: Pareto CRAG (No Reranker) | 80.0% | 85.0% | 88.3% | 100.0% |
| L8: Knowledge Graph + CRAG | 90.0% | 85.0% | 83.3% | 100.0% |
