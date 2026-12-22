"""Head-to-head benchmark runner for L1-L6 RAG strategies, diagnostics, and CI regression gate."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from evals.metrics import (
    classify_failure,
    failure_rate_reduction,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from rag.generator import LocalGenerator
from rag.models import STRATEGY_METADATA, STRATEGY_ORDER, StrategyName
from rag.packer import MAX_CONTEXT_TOKENS, pack_context
from rag.retrievers import RAGIndex, RAGPipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_DIR = ROOT_DIR / "corpus"
DEFAULT_DATASET_PATH = ROOT_DIR / "evals" / "golden_dataset.json"
DEFAULT_RESULTS_JSON = ROOT_DIR / "evals" / "results.json"
DEFAULT_RESULTS_MD = ROOT_DIR / "evals" / "results.md"
DEFAULT_FAILURES_MD = ROOT_DIR / "evals" / "failures.md"
DEFAULT_BASELINE_JSON = ROOT_DIR / "evals" / "baseline.json"
HISTORY_DIR = ROOT_DIR / "evals" / "history"
README_PATH = ROOT_DIR / "README.md"


def save_run_snapshot(results: Dict[str, Any], history_dir: Path = HISTORY_DIR) -> Path:
    """Persist a compact timestamped snapshot to evals/history/ for run-over-run diffs."""
    history_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = history_dir / f"run_{ts}.json"
    compact = {
        "generated_at": results["generated_at"],
        "embedder_model": results.get("embedder_model"),
        "generator_backend": results.get("generator_backend"),
        "total_queries": results.get("total_queries"),
        "strategies": [
            {
                "strategy": s["strategy"],
                "level": s["level"],
                "short_name": s["short_name"],
                "recall_at_5": s["recall_at_5"],
                "recall_at_10": s["recall_at_10"],
                "mrr_at_5": s["mrr_at_5"],
                "ndcg_at_5": s["ndcg_at_5"],
                "abstention_accuracy": s["abstention_accuracy"],
                "false_abstention_rate": s["false_abstention_rate"],
                "p95_latency_ms": s["p95_latency_ms"],
                "avg_context_tokens": s["avg_context_tokens"],
            }
            for s in results.get("strategies", [])
        ],
    }
    out_path.write_text(json.dumps(compact, indent=2), encoding="utf-8")
    return out_path

BENCH_START_MARKER = "<!-- BENCHMARK_TABLE_START -->"
BENCH_END_MARKER = "<!-- BENCHMARK_TABLE_END -->"


def load_dataset(dataset_path: Path) -> List[Dict[str, Any]]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    return raw["queries"]


def run_benchmark(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    strategies: Optional[List[StrategyName]] = None,
    embedder_backend: str = "auto",
    offline_reranker: bool = False,
    generator_backend: str = "extractive",
    context_budget: int = MAX_CONTEXT_TOKENS,
    candidate_pool: int = 25,
    top_k: int = 5,
    index: Optional[RAGIndex] = None,
    warmup: bool = True,
) -> Dict[str, Any]:
    """Run selected strategies across the golden dataset and return structured metrics."""
    selected = strategies or list(STRATEGY_ORDER)
    queries = load_dataset(dataset_path)

    if index is None:
        t_idx = time.perf_counter()
        index = RAGIndex(
            corpus_dir=corpus_dir,
            embedder_backend=embedder_backend,
            offline_reranker=offline_reranker,
            context_cache_path=ROOT_DIR / ".cache" / "context_cache.json",
        )
        index_time_s = round(time.perf_counter() - t_idx, 2)
    else:
        index_time_s = 0.0

    pipeline = RAGPipeline(index=index, candidate_pool=candidate_pool)
    generator = LocalGenerator(backend=generator_backend)

    # Warmup avoids polluting P50/P95 latency with first-run torch/MPS/ONNX initialization.
    if warmup and queries:
        sample_q = queries[0]["query"]
        for strat in selected:
            pipeline.retrieve(sample_q, strategy=strat, top_k=top_k, pool_k=candidate_pool)

    strategy_summaries: List[Dict[str, Any]] = []
    all_failures: List[Dict[str, Any]] = []
    baseline_recall_5: Optional[float] = None

    for strat in selected:
        meta = STRATEGY_METADATA[strat.value]
        rec5_list: List[float] = []
        rec10_list: List[float] = []
        hit5_list: List[float] = []
        mrr5_list: List[float] = []
        ndcg5_list: List[float] = []
        latencies: List[float] = []
        ctx_tokens: List[int] = []
        cit_accs: List[float] = []

        unans_total = 0
        unans_abstained = 0
        ans_total = 0
        ans_abstained = 0

        cat_buckets: Dict[str, List[float]] = {}
        per_query: List[Dict[str, Any]] = []
        failure_counts: Dict[str, int] = {}

        for item in queries:
            q = item["query"]
            category = item["category"]
            answerable = bool(item["answerable"])
            gt = item.get("ground_truth", [])
            expected_terms = item.get("expected_terms", [])

            # Retrieve up to max(top_k, 10) in candidate pool so Recall@10 is real.
            res = pipeline.retrieve(q, strategy=strat, top_k=top_k, pool_k=max(candidate_pool, 10))
            latencies.append(res.total_latency_ms)

            # Pack top-k (unless abstained)
            if res.abstained:
                packed = pack_context([], budget_tokens=context_budget)
            else:
                packed = pack_context(
                    res.results,
                    budget_tokens=context_budget,
                    include_prefix=(
                        strat
                        in {
                            StrategyName.CONTEXTUAL_HYBRID,
                            StrategyName.HYBRID_RERANK,
                            StrategyName.ADAPTIVE_CRAG,
                            StrategyName.PARETO_CRAG,
                            StrategyName.GRAPH_HYBRID,
                        }
                    ),
                )

            ans = generator.generate(
                q,
                packed,
                abstained=res.abstained,
                abstention_reason=res.abstention_reason,
            )

            ctx_tokens.append(packed.total_tokens)
            cit_accs.append(ans.citations.accuracy)

            if answerable:
                ans_total += 1
                if res.abstained:
                    ans_abstained += 1
                r5 = 0.0 if res.abstained else recall_at_k(res.results, gt, k=5)
                # For Recall@10 evaluate un-abstained candidate ordering up to 10.
                r10 = 0.0 if res.abstained else recall_at_k(res.candidates, gt, k=10)
                h5 = 0.0 if res.abstained else hit_at_k(res.results, gt, k=5)
                m5 = 0.0 if res.abstained else mrr_at_k(res.results, gt, k=5)
                n5 = 0.0 if res.abstained else ndcg_at_k(res.results, gt, k=5)

                rec5_list.append(r5)
                rec10_list.append(r10)
                hit5_list.append(h5)
                mrr5_list.append(m5)
                ndcg5_list.append(n5)
                cat_buckets.setdefault(category, []).append(r5)
            else:
                unans_total += 1
                if res.abstained:
                    unans_abstained += 1
                cat_buckets.setdefault(category, []).append(1.0 if res.abstained else 0.0)
                r5 = r10 = h5 = m5 = n5 = None

            failure = classify_failure(
                answerable=answerable,
                abstained=res.abstained,
                top_k_results=res.results,
                full_candidates=res.candidates,
                packed_chunks=packed.chunks,
                dropped_by_budget=packed.dropped_chunks,
                ground_truth=gt,
                citation_accuracy=ans.citations.accuracy,
                answer_text=ans.answer,
                expected_terms=expected_terms,
                k=5,
            )

            if failure is not None:
                stage, detail = failure
                failure_counts[stage] = failure_counts.get(stage, 0) + 1
                all_failures.append(
                    {
                        "strategy": strat.value,
                        "level": meta["level"],
                        "query_id": item["id"],
                        "category": category,
                        "query": q,
                        "stage": stage,
                        "detail": detail,
                        "top_retrieved": [rc.chunk.citation for rc in res.results[:3]],
                    }
                )

            per_query.append(
                {
                    "id": item["id"],
                    "category": category,
                    "query": q,
                    "answerable": answerable,
                    "abstained": res.abstained,
                    "recall_at_5": round(r5, 4) if r5 is not None else None,
                    "recall_at_10": round(r10, 4) if r10 is not None else None,
                    "mrr_at_5": round(m5, 4) if m5 is not None else None,
                    "ndcg_at_5": round(n5, 4) if n5 is not None else None,
                    "citation_accuracy": round(ans.citations.accuracy, 4),
                    "context_tokens": packed.total_tokens,
                    "latency_ms": res.total_latency_ms,
                    "failure_stage": failure[0] if failure else None,
                    "failure_detail": failure[1] if failure else None,
                    "top_files": [rc.chunk.citation for rc in res.results[:3]],
                }
            )

        mean_rec5 = sum(rec5_list) / max(1, len(rec5_list))
        mean_rec10 = sum(rec10_list) / max(1, len(rec10_list))
        mean_hit5 = sum(hit5_list) / max(1, len(hit5_list))
        mean_mrr5 = sum(mrr5_list) / max(1, len(mrr5_list))
        mean_ndcg5 = sum(ndcg5_list) / max(1, len(ndcg5_list))
        abs_acc = unans_abstained / max(1, unans_total)
        false_abs = ans_abstained / max(1, ans_total)
        mean_cit = sum(cit_accs) / max(1, len(cit_accs))
        mean_tokens = sum(ctx_tokens) / max(1, len(ctx_tokens))

        if baseline_recall_5 is None:
            baseline_recall_5 = mean_rec5
        fail_red = failure_rate_reduction(baseline_recall_5, mean_rec5)

        cat_scores = {
            cat: round(sum(vals) / max(1, len(vals)), 4)
            for cat, vals in sorted(cat_buckets.items())
        }

        strategy_summaries.append(
            {
                "strategy": strat.value,
                "level": meta["level"],
                "name": meta["name"],
                "short_name": meta["short_name"],
                "recall_at_5": round(mean_rec5, 4),
                "recall_at_10": round(mean_rec10, 4),
                "hit_at_5": round(mean_hit5, 4),
                "failure_rate_reduction_pct": round(fail_red, 1),
                "mrr_at_5": round(mean_mrr5, 4),
                "ndcg_at_5": round(mean_ndcg5, 4),
                "citation_accuracy": round(mean_cit, 4),
                "abstention_accuracy": round(abs_acc, 4),
                "false_abstention_rate": round(false_abs, 4),
                "p50_latency_ms": round(percentile(latencies, 50), 1),
                "p95_latency_ms": round(percentile(latencies, 95), 1),
                "avg_context_tokens": round(mean_tokens, 0),
                "category_scores": cat_scores,
                "failure_counts": failure_counts,
                "per_query": per_query,
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus_files": len(index.documents),
        "fixed_chunks": len(index.fixed_chunks),
        "parent_chunks": len(index.parents),
        "child_chunks": len(index.children),
        "total_queries": len(queries),
        "embedder_model": index.embedder.model_name,
        "reranker_model": index.reranker.model_name if not offline_reranker else "offline-heuristic",
        "generator_backend": generator.backend,
        "context_budget_tokens": context_budget,
        "index_time_s": index_time_s,
        "strategies": strategy_summaries,
        "failures": all_failures,
    }


def format_markdown_table(results: Dict[str, Any]) -> str:
    """Format the headline benchmark comparison table."""
    lines = [
        "| Strategy | Recall@5 | Recall@10 | Failure Rate vs L1 | MRR@5 | NDCG@5 | Citation Acc | Abstention Acc | False Abst | P50 / P95 (ms) | Avg Tokens |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for idx, s in enumerate(results["strategies"]):
        if idx == 0:
            delta_str = "Baseline (0%)"
        else:
            val = s["failure_rate_reduction_pct"]
            delta_str = f"-{val:.1f}% failures" if val > 0 else (f"+{abs(val):.1f}% failures" if val < 0 else "0.0%")
        lines.append(
            f"| {s['level']}: {s['name']} "
            f"| {s['recall_at_5']*100:.1f}% "
            f"| {s['recall_at_10']*100:.1f}% "
            f"| {delta_str} "
            f"| {s['mrr_at_5']:.3f} "
            f"| {s['ndcg_at_5']:.3f} "
            f"| {s['citation_accuracy']*100:.1f}% "
            f"| {s['abstention_accuracy']*100:.1f}% "
            f"| {s['false_abstention_rate']*100:.1f}% "
            f"| {s['p50_latency_ms']:.0f} / {s['p95_latency_ms']:.0f} ms "
            f"| {int(s['avg_context_tokens'])} |"
        )
    return "\n".join(lines)


def format_results_markdown(results: Dict[str, Any]) -> str:
    """Full Markdown report written to evals/results.md."""
    table = format_markdown_table(results)
    cat_lines = [
        "| Strategy | `exact_keyword` (R@5) | `semantic_conceptual` (R@5) | `multi_section` (R@5) | `unanswerable` (Abst Acc) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for s in results["strategies"]:
        cs = s["category_scores"]
        cat_lines.append(
            f"| {s['level']}: {s['name']} "
            f"| {cs.get('exact_keyword', 0.0)*100:.1f}% "
            f"| {cs.get('semantic_conceptual', 0.0)*100:.1f}% "
            f"| {cs.get('multi_section', 0.0)*100:.1f}% "
            f"| {cs.get('unanswerable', 0.0)*100:.1f}% |"
        )

    return (
        "# RAG-Lab Measured Benchmark Results\n\n"
        f"- **Generated:** `{results['generated_at']}`\n"
        f"- **Corpus:** {results['corpus_files']} files ({results['fixed_chunks']} L1 chunks / {results['child_chunks']} child / {results['parent_chunks']} parent AST+Header chunks)\n"
        f"- **Dataset:** {results['total_queries']} labeled queries (10 exact_keyword, 10 semantic_conceptual, 10 multi_section, 10 unanswerable)\n"
        f"- **Embedder:** `{results['embedder_model']}` | **Reranker:** `{results['reranker_model']}` | **Generator:** `{results['generator_backend']}`\n"
        f"- **Context Budget:** `{results['context_budget_tokens']}` tokens\n\n"
        "## Headline Results\n\n"
        f"{table}\n\n"
        "## Per-Category Breakdown\n\n"
        + "\n".join(cat_lines)
        + "\n"
    )


def format_failures_markdown(results: Dict[str, Any]) -> str:
    """Detailed per-strategy failure diagnostics written to evals/failures.md."""
    lines = [
        "# RAG-Lab Failure Diagnostics",
        "",
        f"Generated: `{results['generated_at']}` across {results['total_queries']} queries.",
        "",
        "Failure stages:",
        "- `RETRIEVAL_MISS`: Ground-truth span absent from top-25 candidate pool.",
        "- `RANKING_MISS`: Found in top-25 pool, dropped below top-5 cutoff.",
        "- `CONTEXT_BUDGET_DROP`: Present in top-5, evicted by `MAX_CONTEXT_TOKENS`.",
        "- `GENERATION_MISS`: In prompt context, but citation check or key terms failed.",
        "- `FALSE_ABSTENTION`: Answerable query incorrectly refused.",
        "- `FALSE_ANSWER`: Unanswerable query answered instead of abstaining.",
        "",
    ]
    for s in results["strategies"]:
        strat_fails = [f for f in results["failures"] if f["strategy"] == s["strategy"]]
        lines.append(f"## {s['level']}: {s['name']} ({len(strat_fails)} failures)")
        lines.append("")
        if not strat_fails:
            lines.append("Zero failures recorded.")
            lines.append("")
            continue
        counts = ", ".join(f"`{k}`: {v}" for k, v in sorted(s["failure_counts"].items()))
        lines.append(f"Summary: {counts}")
        lines.append("")
        lines.append("| Query ID | Category | Stage | Query | Detail |")
        lines.append("| :--- | :--- | :---: | :--- | :--- |")
        for f in strat_fails:
            safe_q = f["query"].replace("|", "\\|")
            safe_d = f["detail"].replace("|", "\\|")
            lines.append(f"| `{f['query_id']}` | `{f['category']}` | `{f['stage']}` | {safe_q} | {safe_d} |")
        lines.append("")
    return "\n".join(lines)


def update_readme_table(readme_path: Path, table_md: str) -> bool:
    if not readme_path.exists():
        return False
    text = readme_path.read_text(encoding="utf-8")
    if BENCH_START_MARKER not in text or BENCH_END_MARKER not in text:
        return False
    pre, rest = text.split(BENCH_START_MARKER, 1)
    _, post = rest.split(BENCH_END_MARKER, 1)
    updated = f"{pre}{BENCH_START_MARKER}\n{table_md}\n{BENCH_END_MARKER}{post}"
    readme_path.write_text(updated, encoding="utf-8")
    return True


def compare_against_baseline(
    results: Dict[str, Any],
    baseline_path: Path,
    max_drop: float = 0.02,
) -> List[str]:
    """Return list of regression messages if Recall@5 or MRR@5 dropped by > max_drop (default 2%)."""
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_map = {s["strategy"]: s for s in baseline.get("strategies", [])}
    regressions: List[str] = []

    for cur in results["strategies"]:
        key = cur["strategy"]
        if key not in base_map:
            continue
        prev = base_map[key]
        r_drop = prev["recall_at_5"] - cur["recall_at_5"]
        m_drop = prev["mrr_at_5"] - cur["mrr_at_5"]
        if r_drop > max_drop:
            regressions.append(
                f"{cur['level']} ({key}): Recall@5 dropped {prev['recall_at_5']*100:.1f}% -> "
                f"{cur['recall_at_5']*100:.1f}% (-{r_drop*100:.1f}% > {max_drop*100:.1f}%)"
            )
        if m_drop > max_drop:
            regressions.append(
                f"{cur['level']} ({key}): MRR@5 dropped {prev['mrr_at_5']:.3f} -> "
                f"{cur['mrr_at_5']:.3f} (-{m_drop:.3f} > {max_drop:.3f})"
            )
    return regressions


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark RAG-Lab L1-L6 strategies.")
    parser.add_argument("--strategy", type=str, default="all", help="Single strategy name or 'all'.")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--embedder", type=str, default="auto", choices=["auto", "sentence_transformers", "offline_hash"])
    parser.add_argument("--offline-reranker", action="store_true")
    parser.add_argument("--generator", type=str, default="extractive", choices=["auto", "extractive", "ollama", "llama_server", "mlx"])
    parser.add_argument("--save-baseline", action="store_true", help="Write results to evals/baseline.json.")
    parser.add_argument("--compare-baseline", action="store_true", help="Fail with exit code 1 if Recall@5 or MRR@5 drops > 2%.")
    parser.add_argument("--baseline-path", type=Path, default=DEFAULT_BASELINE_JSON)
    parser.add_argument("--update-readme", action="store_true", help="Inject measured table into README.md.")
    args = parser.parse_args(argv)

    if args.strategy == "all":
        strats = list(STRATEGY_ORDER)
    else:
        strats = [StrategyName(args.strategy)]

    results = run_benchmark(
        corpus_dir=args.corpus_dir,
        dataset_path=args.dataset,
        strategies=strats,
        embedder_backend=args.embedder,
        offline_reranker=args.offline_reranker,
        generator_backend=args.generator,
    )

    table_md = format_markdown_table(results)
    print("\n" + table_md + "\n")

    DEFAULT_RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    DEFAULT_RESULTS_MD.write_text(format_results_markdown(results), encoding="utf-8")
    DEFAULT_FAILURES_MD.write_text(format_failures_markdown(results), encoding="utf-8")
    snap = save_run_snapshot(results)
    print(f"Wrote {DEFAULT_RESULTS_MD}, {DEFAULT_FAILURES_MD}, {DEFAULT_RESULTS_JSON}, and {snap}")

    if args.save_baseline:
        args.baseline_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved baseline to {args.baseline_path}")

    if args.update_readme:
        if update_readme_table(README_PATH, table_md):
            print(f"Updated benchmark table in {README_PATH}")

    if args.compare_baseline:
        if not args.baseline_path.exists():
            print(f"ERROR: baseline file not found at {args.baseline_path}", file=sys.stderr)
            return 1
        regressions = compare_against_baseline(results, args.baseline_path, max_drop=0.02)
        if regressions:
            print("CI REGRESSION GATE FAILED:", file=sys.stderr)
            for msg in regressions:
                print(f"  - {msg}", file=sys.stderr)
            return 1
        print("CI regression gate passed (no Recall@5 or MRR@5 drop > 2%).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
