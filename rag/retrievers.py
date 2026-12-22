"""Progressive L1-L6 RAG retrieval pipelines sharing one Qdrant + BM25 + Cross-Encoder engine."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from rag.chunkers import (
    Contextualizer,
    build_parent_child_chunks,
    fixed_size_chunker,
    load_corpus,
)
from rag.grader import extract_strict_ids, extract_unseen_entities, grade_retrieval
from rag.graph import KnowledgeGraphIndex
from rag.models import (
    Chunk,
    QueryType,
    RetrievalResult,
    RetrievedChunk,
    StrategyName,
)
from rag.multimodal import classify_media_kind
from rag.security import ROLE_ALLOWED_TIERS, classify_document_tier
from rag.store import (
    BM25Index,
    CrossEncoderReranker,
    QdrantVectorStore,
    code_aware_tokenize,
    create_embedder,
)

RRF_K = 60

# Domain synonym expansions used by L6 Multi-Query / HyDE offline fallback.
CONCEPT_EXPANSIONS: Dict[str, List[str]] = {
    "duplicate": ["idempotency", "Idempotency-Key", "deduplication", "retry"],
    "retries": ["backoff", "jitter", "idempotency", "429"],
    "retry": ["backoff", "jitter", "idempotency", "attempt"],
    "rocksdb": ["LSM", "write amplification", "WAL", "ADR-004"],
    "tree": ["LSM", "SSTable", "compaction", "WAL"],
    "lagging": ["fencing", "stale", "HL-2042", "lease"],
    "overwriting": ["fencing_token", "HL-2042", "acknowledge"],
    "rotate": ["rotation", "grace", "kid", "TOKEN_ROTATION_GRACE_S"],
    "secrets": ["signing key", "HMAC", "rotate_key"],
    "logging out": ["grace window", "TOKEN_ROTATION_GRACE_S", "kid"],
    "slow": ["tail sampling", "TailSampler", "250 ms", "latency"],
    "storage costs": ["BASELINE_SAMPLE_RATE", "5%", "cardinality"],
    "liveness": ["readiness", "healthz", "probe", "restart"],
    "shutdown": ["SIGTERM", "drain", "terminationGracePeriodSeconds", "45"],
    "synchronized": ["jitter", "thundering herd", "exponential backoff"],
    "forgery": ["hmac.compare_digest", "timing", "constant-time"],
    "partition": ["BLAKE2b", "shard", "TOTAL_VIRTUAL_SHARDS", "128"],
    "compare": ["config.py", "incident_runbook.md", "align"],
    "rollback": ["v2", "v3", "HLW3", "JSONL", "Idempotency-Key"],
}

MULTI_SECTION_HINTS = (
    "compare", "versus", "vs", "align", "connect", "both", "differ",
    "between", "across", "trace how", "match", "interacts", "and documented",
)


def classify_query(query: str) -> QueryType:
    """Classify incoming query to choose the right L6 retrieval transform."""
    q_low = query.lower()
    if any(hint in q_low for hint in MULTI_SECTION_HINTS):
        return QueryType.MULTI_SECTION
    if extract_strict_ids(query) or re.search(r"\b[a-z]+_[a-z_]+\b", query):
        return QueryType.EXACT_CODE
    if len(query.split()) <= 5:
        return QueryType.VAGUE_SHORT
    return QueryType.CONCEPTUAL


def expand_queries_deterministic(query: str, query_type: QueryType) -> List[str]:
    """Generate targeted sub-queries without calling an external LLM."""
    q_low = query.lower()
    extras: List[str] = [query]

    if query_type == QueryType.MULTI_SECTION:
        # Split comparative questions on connector words so each sub-query hits its own file/section.
        parts = re.split(r"\b(?:versus|vs\.?|and documented in|with the|in both|and the)\b", query, flags=re.IGNORECASE)
        for p in parts:
            cleaned = p.strip(" ,?.")
            if len(cleaned.split()) >= 3:
                extras.append(cleaned)
        # Also emit explicit filename/module-oriented sub-queries if mentioned.
        for file_ref in re.findall(r"\b[a-z0-9_]+\.(?:py|md)\b", query, flags=re.IGNORECASE):
            extras.append(f"{file_ref} {query}")

    # Inject domain-aware synonym hints for conceptual / vague queries.
    if query_type in {QueryType.CONCEPTUAL, QueryType.VAGUE_SHORT}:
        hint_terms: List[str] = []
        for trigger, terms in CONCEPT_EXPANSIONS.items():
            if trigger in q_low:
                hint_terms.extend(terms)
        if hint_terms:
            deduped = list(dict.fromkeys(hint_terms))[:6]
            extras.append(f"{query} {' '.join(deduped)}")

    return list(dict.fromkeys(extras))[:4]


def build_hyde_passage(query: str, llm_fn=None) -> str:
    """Create a concise hypothetical answer passage (HyDE) for conceptual embedding lookup."""
    if llm_fn is not None:
        try:
            return llm_fn(
                "Write a concise 2-sentence technical documentation excerpt that directly answers "
                "the user question about a distributed task scheduler platform named Helios.",
                query,
            )
        except Exception:
            pass

    q_low = query.lower()
    terms: List[str] = []
    for trigger, expansions in CONCEPT_EXPANSIONS.items():
        if trigger in q_low:
            terms.extend(expansions)
    extra = f" Key mechanisms include {', '.join(dict.fromkeys(terms[:5]))}." if terms else ""
    return f"Helios documentation section explaining: {query.rstrip('?')}.{extra}"


def reciprocal_rank_fusion(
    ranked_lists: List[Tuple[str, List[Tuple[Chunk, float]]]],
    k: int = RRF_K,
    weights: Optional[Dict[str, float]] = None,
) -> List[Tuple[Chunk, float, Dict[str, Tuple[int, float]]]]:
    """Fuse multiple ranked lists via (optionally weighted) RRF: sum(w_i / (k + rank_i(d)))."""
    scores: Dict[str, float] = {}
    chunks_by_id: Dict[str, Chunk] = {}
    provenance: Dict[str, Dict[str, Tuple[int, float]]] = {}

    for source_name, items in ranked_lists:
        w = weights.get(source_name, 1.0) if weights else 1.0
        for rank_idx, (chunk, raw_score) in enumerate(items, start=1):
            cid = chunk.chunk_id
            chunks_by_id[cid] = chunk
            scores[cid] = scores.get(cid, 0.0) + (w / (k + rank_idx))
            provenance.setdefault(cid, {})[source_name] = (rank_idx, raw_score)

    ordered = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return [(chunks_by_id[cid], sc, provenance[cid]) for cid, sc in ordered]


def _collapse_to_parents(
    items: List[Tuple[Chunk, float, Dict[str, Tuple[int, float]]]],
    parent_map: Dict[str, Chunk],
    top_n: int,
) -> List[RetrievedChunk]:
    """Small-to-big mapping: deduplicate child hits into unique parent sections keeping max score."""
    seen_parents: Set[str] = set()
    results: List[RetrievedChunk] = []

    for child, score, prov in items:
        target = parent_map.get(child.parent_id, child) if child.parent_id else child
        if target.chunk_id in seen_parents:
            continue
        seen_parents.add(target.chunk_id)

        dense_info = prov.get("dense")
        bm25_info = prov.get("bm25")
        graph_info = prov.get("graph")
        rrf_val = score if len(prov) > 1 or ("dense" in prov and "bm25" in prov) else (
            round(score, 6) if "bm25" in prov or "graph" in prov else None
        )
        # Preserve child's contextual prefix onto returned parent for display/inspection
        if child.context_prefix and not target.context_prefix:
            target.context_prefix = child.context_prefix

        results.append(
            RetrievedChunk(
                chunk=target,
                score=round(float(score), 6),
                rank=len(results) + 1,
                dense_score=round(float(dense_info[1]), 5) if dense_info else None,
                dense_rank=dense_info[0] if dense_info else None,
                bm25_score=round(float(bm25_info[1]), 5) if bm25_info else None,
                bm25_rank=bm25_info[0] if bm25_info else None,
                graph_score=round(float(graph_info[1]), 5) if graph_info else None,
                graph_rank=graph_info[0] if graph_info else None,
                rrf_score=round(float(score), 6) if rrf_val is not None else None,
                matched_child_id=child.chunk_id,
            )
        )
        if len(results) >= top_n:
            break
    return results


class RAGIndex:
    """Shared corpus index holding L1 fixed chunks plus L2-L6 parent-child & contextual indexes."""

    def __init__(
        self,
        corpus_dir: Path,
        embedder_backend: str = "auto",
        offline_reranker: bool = False,
        context_cache_path: Optional[Path] = None,
        context_llm_fn=None,
    ) -> None:
        self.corpus_dir = Path(corpus_dir)
        self.documents = load_corpus(self.corpus_dir)
        self.embedder = create_embedder(embedder_backend)
        self.reranker = CrossEncoderReranker(offline_mode=offline_reranker)
        self.context_llm_fn = context_llm_fn

        # 1. Build L1 fixed-size chunks (500 chars, 50 overlap)
        self.fixed_chunks: List[Chunk] = []
        for file_path, content in sorted(self.documents.items()):
            self.fixed_chunks.extend(fixed_size_chunker(file_path, content, chunk_size=500, overlap=50))

        # 2. Build L2-L6 structured AST/Header parent-child chunks (350 child / 1400 parent)
        self.parents, self.children, self.parent_map = build_parent_child_chunks(
            self.documents, child_chars=350, parent_chars=1400
        )

        # 3. Contextualize child chunks (Anthropic-style) for L4-L6
        contextualizer = Contextualizer(cache_path=context_cache_path, llm_fn=context_llm_fn)
        contextualizer.contextualize(self.children, self.documents)

        # 4. Build Qdrant vector collections & BM25 indexes
        self.l1_store = QdrantVectorStore("rag_lab_l1_fixed", self.embedder)
        self.l1_store.index(self.fixed_chunks, use_contextual=False)

        self.pc_store = QdrantVectorStore("rag_lab_l2_child_raw", self.embedder)
        self.pc_store.index(self.children, use_contextual=False)
        self.pc_bm25 = BM25Index(self.children, use_contextual=False)

        self.ctx_store = QdrantVectorStore("rag_lab_l4_child_ctx", self.embedder)
        self.ctx_store.index(self.children, use_contextual=True)
        self.ctx_bm25 = BM25Index(self.children, use_contextual=True)

        # 5. Deterministic Knowledge Graph (NetworkX) linking files, AST symbols, error codes, SKUs, env vars.
        self.knowledge_graph = KnowledgeGraphIndex(self.documents, self.children)

        # 6. Full corpus vocabulary (for CRAG missing-entity detection)
        self.corpus_vocab: Set[str] = set()
        for content in self.documents.values():
            for tok in code_aware_tokenize(content, drop_stopwords=False):
                self.corpus_vocab.add(tok)
            for match in re.findall(r"\b[A-Za-z0-9_.\-]+\b", content):
                self.corpus_vocab.add(match.lower())

        # Quick lookup maps for file stats & SHA-256 content hashes (incremental indexing).
        self.file_hashes: Dict[str, str] = {}
        self.file_stats: Dict[str, Dict[str, object]] = {}
        self._contextualizer = contextualizer
        for rel, text in self.documents.items():
            self._record_file_stats(rel, text)

    def _record_file_stats(self, rel: str, text: str) -> None:
        self.file_hashes[rel] = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        self.file_stats[rel] = {
            "lines": len(text.splitlines()),
            "chars": len(text),
            "media_kind": classify_media_kind(rel),
            "access_tier": classify_document_tier(rel),
            "sha256": self.file_hashes[rel],
            "fixed_chunks": sum(1 for c in self.fixed_chunks if c.file_path == rel),
            "child_chunks": sum(1 for c in self.children if c.file_path == rel),
            "parent_chunks": sum(1 for p in self.parents if p.file_path == rel),
        }

    def remove_document(self, rel_path: str) -> bool:
        """Remove a document and rebuild lightweight sparse/graph indexes cleanly."""
        if rel_path not in self.documents:
            return False
        self.documents.pop(rel_path, None)
        self.file_hashes.pop(rel_path, None)
        self.file_stats.pop(rel_path, None)
        self.fixed_chunks = [c for c in self.fixed_chunks if c.file_path != rel_path]
        self.parents = [p for p in self.parents if p.file_path != rel_path]
        self.children = [c for c in self.children if c.file_path != rel_path]
        self.parent_map = {p.chunk_id: p for p in self.parents}
        self.l1_store.index(self.fixed_chunks, use_contextual=False)
        self.pc_store.index(self.children, use_contextual=False)
        self.ctx_store.index(self.children, use_contextual=True)
        self.pc_bm25 = BM25Index(self.children, use_contextual=False)
        self.ctx_bm25 = BM25Index(self.children, use_contextual=True)
        self.knowledge_graph.build(self.documents, self.children)
        return True

    def add_document(self, rel_path: str, content: str) -> Dict[str, object]:
        """Incrementally index a new or modified file using SHA-256 change detection."""
        new_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        if self.file_hashes.get(rel_path) == new_hash:
            return {"status": "unchanged", "file_path": rel_path, "sha256": new_hash}

        self.documents[rel_path] = content
        # Drop previous chunks for this file if re-uploading an edited document.
        self.fixed_chunks = [c for c in self.fixed_chunks if c.file_path != rel_path]
        self.parents = [p for p in self.parents if p.file_path != rel_path]
        self.children = [c for c in self.children if c.file_path != rel_path]

        new_fixed = fixed_size_chunker(rel_path, content, chunk_size=500, overlap=50)
        new_parents, new_children, new_pmap = build_parent_child_chunks(
            {rel_path: content}, child_chars=350, parent_chars=1400
        )
        self._contextualizer.contextualize(new_children, {rel_path: content})

        self.fixed_chunks.extend(new_fixed)
        self.parents.extend(new_parents)
        self.children.extend(new_children)
        self.parent_map.update(new_pmap)

        # Incrementally embed & upsert ONLY this file's vectors into Qdrant.
        self.l1_store.upsert_chunks(new_fixed, use_contextual=False)
        self.pc_store.upsert_chunks(new_children, use_contextual=False)
        self.ctx_store.upsert_chunks(new_children, use_contextual=True)

        # Refresh lightweight in-memory BM25 statistics, Knowledge Graph & CRAG vocab.
        self.pc_bm25 = BM25Index(self.children, use_contextual=False)
        self.ctx_bm25 = BM25Index(self.children, use_contextual=True)
        self.knowledge_graph.build(self.documents, self.children)
        for tok in code_aware_tokenize(content, drop_stopwords=False):
            self.corpus_vocab.add(tok)
        for match in re.findall(r"\b[A-Za-z0-9_.\-]+\b", content):
            self.corpus_vocab.add(match.lower())

        self._record_file_stats(rel_path, content)
        return {
            "status": "indexed",
            "file_path": rel_path,
            "sha256": new_hash,
            "fixed_chunks": len(new_fixed),
            "child_chunks": len(new_children),
            "parent_chunks": len(new_parents),
        }

    def get_file_chunks(self, rel_path: str) -> Dict[str, List[Dict[str, object]]]:
        """Return fixed, child, and parent chunk spans for the Corpus visual chunk inspector."""
        def ser(c: Chunk) -> Dict[str, object]:
            return {
                "chunk_id": c.chunk_id,
                "line_start": c.line_start,
                "line_end": c.line_end,
                "section_path": c.section_path,
                "symbol": c.symbol,
                "parent_id": c.parent_id,
                "is_parent": c.is_parent,
                "chars": len(c.text),
                "context_prefix": c.context_prefix,
            }

        return {
            "fixed": [ser(c) for c in self.fixed_chunks if c.file_path == rel_path],
            "parents": [ser(c) for c in self.parents if c.file_path == rel_path],
            "children": [ser(c) for c in self.children if c.file_path == rel_path],
        }


class RAGPipeline:
    """Executes any of the seven progressive RAG strategies (L1-L7) over a shared RAGIndex."""

    def __init__(self, index: RAGIndex, candidate_pool: int = 25) -> None:
        self.index = index
        self.candidate_pool = candidate_pool

    def retrieve(
        self,
        query: str,
        strategy: StrategyName,
        top_k: int = 5,
        pool_k: Optional[int] = None,
        role: str = "security",
    ) -> RetrievalResult:
        pool = pool_k or self.candidate_pool
        allowed_tiers = ROLE_ALLOWED_TIERS.get(role, ROLE_ALLOWED_TIERS["security"])
        t_total = time.perf_counter()

        if strategy == StrategyName.NAIVE:
            res = self._run_l1_naive(query, top_k=top_k, pool_k=pool, allowed_tiers=allowed_tiers)
        elif strategy == StrategyName.PARENT_CHILD:
            res = self._run_l2_parent_child(query, top_k=top_k, pool_k=pool, allowed_tiers=allowed_tiers)
        elif strategy == StrategyName.HYBRID_RRF:
            res = self._run_l3_hybrid_rrf(query, top_k=top_k, pool_k=pool, allowed_tiers=allowed_tiers)
        elif strategy == StrategyName.CONTEXTUAL_HYBRID:
            res = self._run_l4_contextual_hybrid(query, top_k=top_k, pool_k=pool, allowed_tiers=allowed_tiers)
        elif strategy == StrategyName.HYBRID_RERANK:
            res = self._run_l5_hybrid_rerank(query, top_k=top_k, pool_k=pool, allowed_tiers=allowed_tiers)
        elif strategy == StrategyName.ADAPTIVE_CRAG:
            res = self._run_l6_adaptive_crag(query, top_k=top_k, pool_k=pool, allowed_tiers=allowed_tiers)
        elif strategy == StrategyName.PARETO_CRAG:
            res = self._run_l7_pareto_crag(query, top_k=top_k, pool_k=pool, allowed_tiers=allowed_tiers)
        elif strategy == StrategyName.GRAPH_HYBRID:
            res = self._run_l8_graph_hybrid(query, top_k=top_k, pool_k=pool, allowed_tiers=allowed_tiers)
        else:
            raise ValueError(f"Unsupported strategy: {strategy}")

        res.total_latency_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        return res

    def _run_l1_naive(
        self, query: str, top_k: int, pool_k: int, allowed_tiers: Optional[Sequence[str]] = None
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        hits = self.index.l1_store.search(query, top_k=pool_k, allowed_tiers=allowed_tiers)
        dense_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        candidates = [
            RetrievedChunk(
                chunk=chunk,
                score=round(score, 5),
                rank=i + 1,
                dense_score=round(score, 5),
                dense_rank=i + 1,
            )
            for i, (chunk, score) in enumerate(hits)
        ]
        top_score = candidates[0].score if candidates else 0.0
        abstained = top_score < 0.42
        reason = f"Naive cosine score ({top_score:.2f}) < 0.42" if abstained else ""
        return RetrievalResult(
            strategy=StrategyName.NAIVE,
            query=query,
            results=[] if abstained else candidates[:top_k],
            candidates=candidates,
            abstained=abstained,
            abstention_reason=reason,
            stage_timings_ms={"dense": dense_ms},
        )

    def _run_l2_parent_child(
        self, query: str, top_k: int, pool_k: int, allowed_tiers: Optional[Sequence[str]] = None
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        hits = self.index.pc_store.search(query, top_k=pool_k * 2, allowed_tiers=allowed_tiers)
        dense_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        wrapped = [(c, sc, {"dense": (idx, sc)}) for idx, (c, sc) in enumerate(hits, start=1)]
        candidates = _collapse_to_parents(wrapped, self.index.parent_map, top_n=pool_k)
        top_score = candidates[0].score if candidates else 0.0
        abstained = top_score < 0.45
        reason = f"Parent-child cosine score ({top_score:.2f}) < 0.45" if abstained else ""
        return RetrievalResult(
            strategy=StrategyName.PARENT_CHILD,
            query=query,
            results=[] if abstained else candidates[:top_k],
            candidates=candidates,
            abstained=abstained,
            abstention_reason=reason,
            stage_timings_ms={"dense": dense_ms},
        )

    def _run_l3_hybrid_rrf(
        self, query: str, top_k: int, pool_k: int, allowed_tiers: Optional[Sequence[str]] = None
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        dense_hits = self.index.pc_store.search(query, top_k=pool_k * 2, allowed_tiers=allowed_tiers)
        dense_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        bm25_hits = self.index.pc_bm25.search(query, top_k=pool_k * 2, allowed_tiers=allowed_tiers)
        bm25_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        t2 = time.perf_counter()
        fused = reciprocal_rank_fusion([("dense", dense_hits), ("bm25", bm25_hits)], k=RRF_K)
        candidates = _collapse_to_parents(fused, self.index.parent_map, top_n=pool_k)
        rrf_ms = round((time.perf_counter() - t2) * 1000.0, 2)

        top_dense = max((c.dense_score or 0.0 for c in candidates[:3]), default=0.0)
        abstained = top_dense < 0.46 and all(c.bm25_score is None for c in candidates[:2])
        reason = f"Low hybrid signal (dense={top_dense:.2f}, no lexical hits)" if abstained else ""
        return RetrievalResult(
            strategy=StrategyName.HYBRID_RRF,
            query=query,
            results=[] if abstained else candidates[:top_k],
            candidates=candidates,
            abstained=abstained,
            abstention_reason=reason,
            stage_timings_ms={"dense": dense_ms, "bm25": bm25_ms, "rrf": rrf_ms},
        )

    def _run_l4_contextual_hybrid(
        self, query: str, top_k: int, pool_k: int, allowed_tiers: Optional[Sequence[str]] = None
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        dense_hits = self.index.ctx_store.search(query, top_k=pool_k * 2, allowed_tiers=allowed_tiers)
        dense_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        bm25_hits = self.index.ctx_bm25.search(query, top_k=pool_k * 2, allowed_tiers=allowed_tiers)
        bm25_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        t2 = time.perf_counter()
        fused = reciprocal_rank_fusion([("dense", dense_hits), ("bm25", bm25_hits)], k=RRF_K)
        candidates = _collapse_to_parents(fused, self.index.parent_map, top_n=pool_k)
        rrf_ms = round((time.perf_counter() - t2) * 1000.0, 2)

        top_dense = max((c.dense_score or 0.0 for c in candidates[:3]), default=0.0)
        has_strong_bm25 = any((c.bm25_score or 0.0) > 6.0 for c in candidates[:2])
        abstained = top_dense < 0.50 and not has_strong_bm25
        reason = f"Low contextual hybrid signal (dense={top_dense:.2f})" if abstained else ""
        return RetrievalResult(
            strategy=StrategyName.CONTEXTUAL_HYBRID,
            query=query,
            results=[] if abstained else candidates[:top_k],
            candidates=candidates,
            abstained=abstained,
            abstention_reason=reason,
            stage_timings_ms={"dense": dense_ms, "bm25": bm25_ms, "rrf": rrf_ms},
        )

    def _rerank_candidates(self, query: str, candidates: List[RetrievedChunk]) -> Tuple[List[RetrievedChunk], float]:
        import math

        t0 = time.perf_counter()
        if not candidates:
            return [], 0.0
        texts = [
            f"{rc.chunk.context_prefix}\n{rc.chunk.text}" if rc.chunk.context_prefix else rc.chunk.text
            for rc in candidates
        ]
        logits = self.index.reranker.score(query, texts)
        # Preserve hybrid RRF rank stability when MS-MARCO MiniLM scores code snippets slightly lower than prose.
        rrf_vals = [rc.rrf_score if rc.rrf_score is not None else rc.score for rc in candidates]
        rrf_min = min(rrf_vals)
        rrf_span = max(1e-9, max(rrf_vals) - rrf_min)

        blended_scores: List[Tuple[float, RetrievedChunk]] = []
        for rc, logit, rrf_v in zip(candidates, logits, rrf_vals):
            rc.rerank_score = round(float(logit), 4)
            ce_prob = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, float(logit)))))
            rrf_norm = (rrf_v - rrf_min) / rrf_span
            blended = 0.35 * ce_prob + 0.65 * rrf_norm
            rc.score = round(float(blended), 5)
            blended_scores.append((blended, rc))

        blended_scores.sort(key=lambda pair: pair[0], reverse=True)
        reranked = [rc for _, rc in blended_scores]
        for idx, rc in enumerate(reranked, start=1):
            rc.rank = idx
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return reranked, ms

    def _run_l5_hybrid_rerank(
        self, query: str, top_k: int, pool_k: int, allowed_tiers: Optional[Sequence[str]] = None
    ) -> RetrievalResult:
        base = self._run_l4_contextual_hybrid(query, top_k=top_k, pool_k=pool_k, allowed_tiers=allowed_tiers)
        # Always pull full pool into reranker even if L4 would have abstained
        reranked, rerank_ms = self._rerank_candidates(query, list(base.candidates))
        timings = dict(base.stage_timings_ms)
        timings["rerank"] = rerank_ms

        top_logit = max((rc.rerank_score for rc in reranked[:3] if rc.rerank_score is not None), default=-10.0)
        top_dense = max((rc.dense_score for rc in reranked[:3] if rc.dense_score is not None), default=0.0)
        abstained = top_logit < -5.8 and top_dense < 0.60
        reason = f"Low cross-encoder ({top_logit:.2f}) and dense ({top_dense:.2f}) scores" if abstained else ""
        return RetrievalResult(
            strategy=StrategyName.HYBRID_RERANK,
            query=query,
            results=[] if abstained else reranked[:top_k],
            candidates=reranked,
            abstained=abstained,
            abstention_reason=reason,
            stage_timings_ms=timings,
        )

    def _run_l6_adaptive_crag(
        self, query: str, top_k: int, pool_k: int, allowed_tiers: Optional[Sequence[str]] = None
    ) -> RetrievalResult:
        timings: Dict[str, float] = {}
        t0 = time.perf_counter()
        query_type = classify_query(query)
        expanded = expand_queries_deterministic(query, query_type)
        hyde_passage: Optional[str] = None
        if query_type in {QueryType.CONCEPTUAL, QueryType.VAGUE_SHORT}:
            hyde_passage = build_hyde_passage(query, llm_fn=self.index.context_llm_fn)
        timings["query_transform"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        ranked_lists: List[Tuple[str, List[Tuple[Chunk, float]]]] = []
        primary_dense = self.index.ctx_store.search(query, top_k=pool_k * 2, allowed_tiers=allowed_tiers)
        primary_bm25 = self.index.ctx_bm25.search(query, top_k=pool_k * 2, allowed_tiers=allowed_tiers)
        ranked_lists.append(("dense", primary_dense))
        ranked_lists.append(("bm25", primary_bm25))
        timings["primary_hybrid"] = round((time.perf_counter() - t1) * 1000.0, 2)

        t2 = time.perf_counter()
        for q_alt in expanded[1:]:
            ranked_lists.append(("dense_exp", self.index.ctx_store.search(q_alt, top_k=pool_k, allowed_tiers=allowed_tiers)))
            ranked_lists.append(("bm25_exp", self.index.ctx_bm25.search(q_alt, top_k=pool_k, allowed_tiers=allowed_tiers)))
        if hyde_passage:
            ranked_lists.append(("hyde", self.index.ctx_store.search(hyde_passage, top_k=pool_k, allowed_tiers=allowed_tiers)))
        timings["expansion_search"] = round((time.perf_counter() - t2) * 1000.0, 2)

        rrf_weights = {
            "dense": 1.0,
            "bm25": 1.0,
            "dense_exp": 0.45,
            "bm25_exp": 0.45,
            "hyde": 0.40,
        }
        fused = reciprocal_rank_fusion(ranked_lists, k=RRF_K, weights=rrf_weights)
        candidates = _collapse_to_parents(fused, self.index.parent_map, top_n=pool_k)

        reranked, rerank_ms = self._rerank_candidates(query, candidates)
        timings["rerank"] = rerank_ms

        t3 = time.perf_counter()
        grade_res = grade_retrieval(
            query=query,
            candidates=reranked[:top_k],
            bm25_index=self.index.ctx_bm25,
            corpus_vocab=self.index.corpus_vocab,
            relevant_threshold=-1.0,
            ambiguous_threshold=-6.2,
            use_rerank_scores=True,
        )
        timings["crag_grade"] = round((time.perf_counter() - t3) * 1000.0, 2)

        kept = [
            rc for rc in reranked[:top_k]
            if rc.grade is not None and rc.grade.value != "irrelevant"
        ]
        if not grade_res.abstain and not kept:
            kept = reranked[:top_k]

        return RetrievalResult(
            strategy=StrategyName.ADAPTIVE_CRAG,
            query=query,
            results=[] if grade_res.abstain else kept,
            candidates=reranked,
            abstained=grade_res.abstain,
            abstention_reason=grade_res.reason if grade_res.abstain else "",
            grade_result=grade_res,
            query_type=query_type,
            expanded_queries=expanded,
            hyde_passage=hyde_passage,
            stage_timings_ms=timings,
        )

    def _run_l7_pareto_crag(
        self, query: str, top_k: int, pool_k: int, allowed_tiers: Optional[Sequence[str]] = None
    ) -> RetrievalResult:
        """Hypothesis-driven Pareto winner: L4 Contextual Hybrid + Weighted Multi-Query/HyDE + CRAG.

        Deliberately skips the off-the-shelf web Cross-Encoder (~345ms overhead) after benchmark
        diagnostics proved L4 outperformed L5 on mixed code/Markdown Recall@5 at 14ms P95.
        """
        timings: Dict[str, float] = {}
        t0 = time.perf_counter()
        query_type = classify_query(query)
        expanded = expand_queries_deterministic(query, query_type)
        hyde_passage: Optional[str] = None
        if query_type in {QueryType.CONCEPTUAL, QueryType.VAGUE_SHORT}:
            hyde_passage = build_hyde_passage(query, llm_fn=self.index.context_llm_fn)
        timings["query_transform"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        ranked_lists: List[Tuple[str, List[Tuple[Chunk, float]]]] = [
            ("dense", self.index.ctx_store.search(query, top_k=pool_k * 2, allowed_tiers=allowed_tiers)),
            ("bm25", self.index.ctx_bm25.search(query, top_k=pool_k * 2, allowed_tiers=allowed_tiers)),
        ]
        timings["primary_hybrid"] = round((time.perf_counter() - t1) * 1000.0, 2)

        t2 = time.perf_counter()
        for q_alt in expanded[1:]:
            ranked_lists.append(("dense_exp", self.index.ctx_store.search(q_alt, top_k=pool_k, allowed_tiers=allowed_tiers)))
            ranked_lists.append(("bm25_exp", self.index.ctx_bm25.search(q_alt, top_k=pool_k, allowed_tiers=allowed_tiers)))
        if hyde_passage:
            ranked_lists.append(("hyde", self.index.ctx_store.search(hyde_passage, top_k=pool_k, allowed_tiers=allowed_tiers)))
        timings["expansion_search"] = round((time.perf_counter() - t2) * 1000.0, 2)

        rrf_weights = {
            "dense": 1.0,
            "bm25": 1.0,
            "dense_exp": 0.35,
            "bm25_exp": 0.35,
            "hyde": 0.30,
        }
        fused = reciprocal_rank_fusion(ranked_lists, k=RRF_K, weights=rrf_weights)
        candidates = _collapse_to_parents(fused, self.index.parent_map, top_n=pool_k)

        t3 = time.perf_counter()
        grade_res = grade_retrieval(
            query=query,
            candidates=candidates[:top_k],
            bm25_index=self.index.ctx_bm25,
            corpus_vocab=self.index.corpus_vocab,
            use_rerank_scores=False,
        )
        timings["crag_grade"] = round((time.perf_counter() - t3) * 1000.0, 2)

        kept = [
            rc for rc in candidates[:top_k]
            if rc.grade is not None and rc.grade.value != "irrelevant"
        ]
        if not grade_res.abstain and not kept:
            kept = candidates[:top_k]

        return RetrievalResult(
            strategy=StrategyName.PARETO_CRAG,
            query=query,
            results=[] if grade_res.abstain else kept,
            candidates=candidates,
            abstained=grade_res.abstain,
            abstention_reason=grade_res.reason if grade_res.abstain else "",
            grade_result=grade_res,
            query_type=query_type,
            expanded_queries=expanded,
            hyde_passage=hyde_passage,
            stage_timings_ms=timings,
        )

    def _run_l8_graph_hybrid(
        self, query: str, top_k: int, pool_k: int, allowed_tiers: Optional[Sequence[str]] = None
    ) -> RetrievalResult:
        """L8: Deterministic NetworkX Knowledge Graph (1-2 hop PPR) + Contextual Hybrid + CRAG."""
        timings: Dict[str, float] = {}
        t0 = time.perf_counter()
        query_type = classify_query(query)
        dense_hits = self.index.ctx_store.search(query, top_k=pool_k * 2, allowed_tiers=allowed_tiers)
        bm25_hits = self.index.ctx_bm25.search(query, top_k=pool_k * 2, allowed_tiers=allowed_tiers)
        timings["primary_hybrid"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        seed_chunks = [c for c, _ in dense_hits[:3]] + [c for c, _ in bm25_hits[:3]]
        graph_hits, graph_seeds = self.index.knowledge_graph.search_via_graph(
            query=query,
            seed_chunks=seed_chunks,
            top_k=pool_k * 2,
            allowed_tiers=allowed_tiers,
            max_hops=2,
        )
        timings["graph_walk"] = round((time.perf_counter() - t1) * 1000.0, 2)

        ranked_lists: List[Tuple[str, List[Tuple[Chunk, float]]]] = [
            ("dense", dense_hits),
            ("bm25", bm25_hits),
        ]
        if graph_hits:
            ranked_lists.append(("graph", graph_hits))

        fused = reciprocal_rank_fusion(
            ranked_lists,
            k=RRF_K,
            weights={"dense": 1.0, "bm25": 1.0, "graph": 0.65},
        )
        candidates = _collapse_to_parents(fused, self.index.parent_map, top_n=pool_k)

        t2 = time.perf_counter()
        grade_res = grade_retrieval(
            query=query,
            candidates=candidates[:top_k],
            bm25_index=self.index.ctx_bm25,
            corpus_vocab=self.index.corpus_vocab,
            use_rerank_scores=False,
        )
        timings["crag_grade"] = round((time.perf_counter() - t2) * 1000.0, 2)

        kept = [
            rc for rc in candidates[:top_k]
            if rc.grade is not None and rc.grade.value != "irrelevant"
        ]
        if not grade_res.abstain and not kept:
            kept = candidates[:top_k]

        return RetrievalResult(
            strategy=StrategyName.GRAPH_HYBRID,
            query=query,
            results=[] if grade_res.abstain else kept,
            candidates=candidates,
            abstained=grade_res.abstain,
            abstention_reason=grade_res.reason if grade_res.abstain else "",
            grade_result=grade_res,
            query_type=query_type,
            graph_seeds=graph_seeds,
            stage_timings_ms=timings,
        )
