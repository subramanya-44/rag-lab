"""Core data models shared across chunking, retrieval, grading, packing, and evals."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class StrategyName(str, enum.Enum):
    """The six progressive RAG strategies benchmarked head-to-head."""

    NAIVE = "naive"
    PARENT_CHILD = "structured_parent_child"
    HYBRID_RRF = "hybrid_rrf"
    CONTEXTUAL_HYBRID = "contextual_hybrid"
    HYBRID_RERANK = "hybrid_rerank"
    ADAPTIVE_CRAG = "adaptive_crag"
    PARETO_CRAG = "pareto_crag"
    GRAPH_HYBRID = "graph_hybrid"


STRATEGY_ORDER: List[StrategyName] = [
    StrategyName.NAIVE,
    StrategyName.PARENT_CHILD,
    StrategyName.HYBRID_RRF,
    StrategyName.CONTEXTUAL_HYBRID,
    StrategyName.HYBRID_RERANK,
    StrategyName.ADAPTIVE_CRAG,
    StrategyName.PARETO_CRAG,
    StrategyName.GRAPH_HYBRID,
]

STRATEGY_METADATA: Dict[str, Dict[str, Any]] = {
    StrategyName.NAIVE.value: {
        "level": "L1",
        "name": "Naive (Dense Only)",
        "short_name": "Basic",
        "plain_summary": "Chops files into equal slices and searches by meaning only — our simple starting point.",
        "summary": "Fixed 500-char windows (50 overlap) with cosine dense search only.",
        "technique": "Baseline bi-encoder",
        "interview_note": "Establishes the baseline failure rate so every architectural upgrade is measured honestly.",
    },
    StrategyName.PARENT_CHILD.value: {
        "level": "L2",
        "name": "Parent-Child AST",
        "short_name": "Smart Split",
        "plain_summary": "Splits code by function/class and docs by heading; searches small pieces, returns the full section.",
        "summary": "AST chunking for Python and header chunking for Markdown; indexes 350-char children, returns 1400-char parents.",
        "technique": "Small-to-big retrieval",
        "interview_note": "Solves the chunk-size tradeoff: sharp vector matching on small spans, complete surrounding code/section context for the LLM.",
    },
    StrategyName.HYBRID_RRF.value: {
        "level": "L3",
        "name": "Hybrid (Dense + BM25 RRF)",
        "short_name": "Meaning+Exact",
        "plain_summary": "Combines meaning search with exact keyword search so error codes like HL-2041 never get missed.",
        "summary": "Fuses dense cosine ranks and code-aware BM25Okapi ranks via Reciprocal Rank Fusion (k=60).",
        "technique": "Dense + sparse RRF",
        "interview_note": "Eliminates dense embeddings' blind spot on exact error codes (HL-2041), SKUs, env vars, and function identifiers.",
    },
    StrategyName.CONTEXTUAL_HYBRID.value: {
        "level": "L4",
        "name": "Contextual Hybrid",
        "short_name": "Contextual",
        "plain_summary": "Adds a 1-sentence note to each slice saying which file and section it came from before indexing.",
        "summary": "Prepends a document-situating 1-2 sentence header to every child chunk before both dense embedding and BM25 indexing.",
        "technique": "Anthropic-style contextual retrieval",
        "interview_note": "Rescues orphaned chunks that lose their file, class, or Markdown header identity when split apart.",
    },
    StrategyName.HYBRID_RERANK.value: {
        "level": "L5",
        "name": "Contextual + Reranker",
        "short_name": "Reranker",
        "plain_summary": "Pulls 25 candidates, then uses a second AI scorer to double-check and reorder the best 5 (slower).",
        "summary": "Two-stage retrieval: fetches top-25 contextual hybrid candidates, then re-scores (query, chunk) pairs with a local Cross-Encoder.",
        "technique": "Bi-encoder + Cross-Encoder",
        "interview_note": "Balances recall speed with full token-level cross-attention precision to push relevant chunks to rank #1.",
    },
    StrategyName.ADAPTIVE_CRAG.value: {
        "level": "L6",
        "name": "Adaptive CRAG + HyDE",
        "short_name": "Self-Check",
        "plain_summary": "Rewrites vague questions, grades every match, and refuses to guess when the docs don't have the answer.",
        "summary": "Classifies queries, applies Multi-Query expansion or HyDE on conceptual/multi-section queries, reranks, grades relevance, and abstains safely.",
        "technique": "Corrective RAG + query transform",
        "interview_note": "Stops hallucinations before generation by catching missing entities and unanswerable requests.",
    },
    StrategyName.PARETO_CRAG.value: {
        "level": "L7",
        "name": "Pareto CRAG (No Reranker)",
        "short_name": "Fast + Safe",
        "plain_summary": "Our best speed-vs-accuracy balance: keeps L6's safety checks and refusal logic, but skips the slow reranker.",
        "summary": "Hypothesis-driven winner: L4 Contextual Hybrid + weighted Multi-Query/HyDE + bi-encoder CRAG gating, skipping the slow web Cross-Encoder.",
        "technique": "Measured Pareto ablation",
        "interview_note": "Built directly from benchmark evidence: keeps ~29ms P50 speed and #1 MRR@5 while preserving 100% abstention accuracy.",
    },
    StrategyName.GRAPH_HYBRID.value: {
        "level": "L8",
        "name": "Knowledge Graph + CRAG",
        "short_name": "GraphRAG",
        "plain_summary": "Follows links between error codes, Python functions, env vars, and docs to connect multi-file answers.",
        "summary": "Adds a deterministic NetworkX entity-relation graph (1-2 hop Personalized PageRank) fused with L4 Contextual Hybrid and CRAG gating.",
        "technique": "Deterministic GraphRAG + RRF",
        "interview_note": "Bridges multi-hop cross-file relationships (code ↔ ADR ↔ runbook) with zero LLM indexing cost.",
    },
}


class GradeLabel(str, enum.Enum):
    """CRAG relevance classification for a retrieved chunk."""

    RELEVANT = "relevant"
    AMBIGUOUS = "ambiguous"
    IRRELEVANT = "irrelevant"


class QueryType(str, enum.Enum):
    """Lightweight query classification driving adaptive L6 retrieval."""

    EXACT_CODE = "exact_code"
    CONCEPTUAL = "conceptual"
    MULTI_SECTION = "multi_section"
    VAGUE_SHORT = "vague_short"


@dataclass
class Chunk:
    """Single indexed or returned document chunk anchored to immutable line numbers."""

    chunk_id: str
    file_path: str
    text: str
    line_start: int
    line_end: int
    doc_type: str  # "python" | "markdown" | "text"
    section_path: str = ""
    symbol: str = ""
    parent_id: Optional[str] = None
    is_parent: bool = False
    context_prefix: str = ""
    contextual_text: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        """Canonical inline citation string used by generator and verifier."""
        return f"[{self.file_path}:{self.line_start}-{self.line_end}]"

    @property
    def indexed_text(self) -> str:
        """Text used when contextual indexing is enabled."""
        return self.contextual_text if self.contextual_text else self.text


@dataclass
class RetrievedChunk:
    """A chunk accompanied by full multi-stage scoring and rank explainability."""

    chunk: Chunk
    score: float
    rank: int
    dense_score: Optional[float] = None
    dense_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    graph_score: Optional[float] = None
    graph_rank: Optional[int] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    matched_child_id: Optional[str] = None
    grade: Optional[GradeLabel] = None
    grade_confidence: Optional[float] = None
    grade_reason: str = ""


@dataclass
class GradeResult:
    """Aggregate CRAG decision over retrieved candidates."""

    abstain: bool
    reason: str
    top_label: GradeLabel
    confidence: float
    missing_entities: List[str] = field(default_factory=list)
    relevant_count: int = 0
    ambiguous_count: int = 0
    irrelevant_count: int = 0


@dataclass
class PackedContext:
    """Token-budget-bounded context assembled for LLM generation."""

    chunks: List[RetrievedChunk]
    dropped_chunks: List[RetrievedChunk]
    deduped_count: int
    total_tokens: int
    budget_tokens: int
    formatted_text: str


@dataclass
class CitationCheck:
    """Result of regex-verifying inline [file:start-end] citations against packed context."""

    total_citations: int
    verified_citations: int
    invalid_citations: List[str]
    verified_list: List[str]
    accuracy: float  # 0.0 - 1.0 (1.0 when abstained or zero invalid claims with citations)


@dataclass
class RetrievalResult:
    """Complete output of a strategy retrieval run including trace metadata."""

    strategy: StrategyName
    query: str
    results: List[RetrievedChunk]
    candidates: List[RetrievedChunk]  # Full top-25 pool prior to final top-k cut
    abstained: bool
    abstention_reason: str
    grade_result: Optional[GradeResult] = None
    query_type: Optional[QueryType] = None
    expanded_queries: List[str] = field(default_factory=list)
    graph_seeds: List[str] = field(default_factory=list)
    hyde_passage: Optional[str] = None
    stage_timings_ms: Dict[str, float] = field(default_factory=dict)
    total_latency_ms: float = 0.0


@dataclass
class GeneratedAnswer:
    """Final answer returned to users and evaluated in benchmarks."""

    answer: str
    abstained: bool
    backend: str  # "ollama" | "llama_server" | "extractive" | "abstained"
    citations: CitationCheck
    context_tokens: int
    generation_latency_ms: float
    prompt_preview: str = ""
