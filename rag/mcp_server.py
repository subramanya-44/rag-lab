"""Model Context Protocol (MCP) server exposing RAG-Lab to Cursor, Claude Desktop, and agents.

Run over stdio:
    rag-lab-mcp
    # or: .venv/bin/python -m rag.mcp_server
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Dict, List

from rag.generator import LocalGenerator
from rag.models import STRATEGY_METADATA, StrategyName
from rag.packer import MAX_CONTEXT_TOKENS, pack_context
from rag.retrievers import RAGIndex, RAGPipeline
from rag.security import ROLE_ALLOWED_TIERS, scan_for_prompt_injection

ROOT_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT_DIR / "corpus"

_LOCK = threading.Lock()
_ENGINE: tuple[RAGIndex, RAGPipeline, LocalGenerator] | None = None

PREFIX_STRATEGIES = {
    StrategyName.CONTEXTUAL_HYBRID,
    StrategyName.HYBRID_RERANK,
    StrategyName.ADAPTIVE_CRAG,
    StrategyName.PARETO_CRAG,
    StrategyName.GRAPH_HYBRID,
}


def get_engine() -> tuple[RAGIndex, RAGPipeline, LocalGenerator]:
    """Lazily load and cache the shared RAG-Lab engine inside the MCP process."""
    global _ENGINE
    if _ENGINE is None:
        with _LOCK:
            if _ENGINE is None:
                index = RAGIndex(
                    corpus_dir=CORPUS_DIR,
                    embedder_backend=os.getenv("RAG_LAB_EMBEDDER", "auto"),
                    offline_reranker=os.getenv("RAG_LAB_OFFLINE_RERANKER", "0") == "1",
                    context_cache_path=ROOT_DIR / ".cache" / "context_cache.json",
                )
                pipeline = RAGPipeline(index, candidate_pool=25)
                generator = LocalGenerator(backend=os.getenv("RAG_LAB_GENERATOR", "auto"))
                _ENGINE = (index, pipeline, generator)
    return _ENGINE


def _normalize_role(role: str) -> str:
    return role if role in ROLE_ALLOWED_TIERS else "public"


def _normalize_strategy(strategy: str) -> StrategyName:
    try:
        return StrategyName(strategy)
    except ValueError:
        return StrategyName.PARETO_CRAG


def search_corpus_impl(
    query: str,
    strategy: str = "pareto_crag",
    role: str = "public",
    top_k: int = 5,
) -> Dict[str, Any]:
    """Pure implementation of the search_corpus MCP tool (directly unit-testable)."""
    _, pipeline, _ = get_engine()
    strat = _normalize_strategy(strategy)
    safe_role = _normalize_role(role)
    k = max(1, min(15, int(top_k)))

    res = pipeline.retrieve(query, strategy=strat, top_k=k, role=safe_role)
    sec = scan_for_prompt_injection([] if res.abstained else res.results, quarantine=True)
    packed = pack_context(
        sec.clean_chunks,
        budget_tokens=MAX_CONTEXT_TOKENS,
        include_prefix=(strat in PREFIX_STRATEGIES),
    )
    return {
        "query": query,
        "strategy": strat.value,
        "role": safe_role,
        "allowed_tiers": ROLE_ALLOWED_TIERS[safe_role],
        "abstained": res.abstained,
        "abstention_reason": res.abstention_reason,
        "total_latency_ms": res.total_latency_ms,
        "graph_seeds": res.graph_seeds,
        "quarantined_injections": len(sec.flagged_chunks),
        "results": [
            {
                "rank": rc.rank,
                "citation": rc.chunk.citation,
                "file_path": rc.chunk.file_path,
                "line_start": rc.chunk.line_start,
                "line_end": rc.chunk.line_end,
                "section_path": rc.chunk.section_path,
                "score": rc.score,
                "text": rc.chunk.text,
            }
            for rc in packed.chunks
        ],
    }


def ask_grounded_impl(
    query: str,
    strategy: str = "pareto_crag",
    role: str = "public",
    top_k: int = 5,
) -> Dict[str, Any]:
    """Pure implementation of the ask_grounded MCP tool (directly unit-testable)."""
    _, pipeline, generator = get_engine()
    strat = _normalize_strategy(strategy)
    safe_role = _normalize_role(role)
    k = max(1, min(15, int(top_k)))

    res = pipeline.retrieve(query, strategy=strat, top_k=k, role=safe_role)
    sec = scan_for_prompt_injection([] if res.abstained else res.results, quarantine=True)
    packed = pack_context(
        sec.clean_chunks,
        budget_tokens=MAX_CONTEXT_TOKENS,
        include_prefix=(strat in PREFIX_STRATEGIES),
    )
    ans = generator.generate(
        query,
        packed,
        abstained=res.abstained,
        abstention_reason=res.abstention_reason,
    )
    return {
        "query": query,
        "strategy": strat.value,
        "strategy_level": STRATEGY_METADATA[strat.value]["level"],
        "role": safe_role,
        "answer": ans.answer,
        "abstained": ans.abstained,
        "abstention_reason": res.abstention_reason,
        "backend": ans.backend,
        "citation_accuracy": ans.citations.accuracy,
        "verified_citations": ans.citations.verified_list,
        "quarantined_injections": len(sec.flagged_chunks),
        "total_latency_ms": res.total_latency_ms,
        "context_tokens": packed.total_tokens,
    }


def graph_neighbors_impl(
    entity_name: str,
    hops: int = 1,
    role: str = "public",
) -> Dict[str, Any]:
    """Pure implementation of the graph_neighbors MCP tool (directly unit-testable)."""
    index, _, _ = get_engine()
    safe_role = _normalize_role(role)
    allowed_tiers = ROLE_ALLOWED_TIERS[safe_role]
    sub = index.knowledge_graph.export_subgraph(
        focus_node=entity_name,
        hops=max(1, min(3, int(hops))),
        allowed_tiers=allowed_tiers,
        max_nodes=50,
    )
    neighbors: List[Dict[str, Any]] = [
        n for n in sub["nodes"] if n["id"] != entity_name
    ]
    return {
        "entity": entity_name,
        "hops": max(1, min(3, int(hops))),
        "role": safe_role,
        "found": any(n["id"] == entity_name for n in sub["nodes"]),
        "neighbor_count": len(neighbors),
        "neighbors": neighbors,
        "edges": sub["edges"],
    }


def create_mcp_server():
    """Construct the MCP server (supports mcp 2.x MCPServer and 1.x FastMCP)."""
    try:
        from mcp.server.mcpserver import MCPServer as ServerCls
    except ImportError:
        from mcp.server.fastmcp import FastMCP as ServerCls

    mcp = ServerCls("rag-lab")

    @mcp.tool()
    def search_corpus(
        query: str,
        strategy: str = "pareto_crag",
        role: str = "public",
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Search the Helios corpus using any RAG-Lab strategy (L1-L8) with RBAC pre-filtering."""
        return search_corpus_impl(query=query, strategy=strategy, role=role, top_k=top_k)

    @mcp.tool()
    def ask_grounded(
        query: str,
        strategy: str = "pareto_crag",
        role: str = "public",
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Return a strictly grounded answer with verified [file:line] citations or safe abstention."""
        return ask_grounded_impl(query=query, strategy=strategy, role=role, top_k=top_k)

    @mcp.tool()
    def graph_neighbors(
        entity_name: str,
        hops: int = 1,
        role: str = "public",
    ) -> Dict[str, Any]:
        """Traverse the deterministic NetworkX Knowledge Graph around an entity (e.g. HL-2041)."""
        return graph_neighbors_impl(entity_name=entity_name, hops=hops, role=role)

    return mcp


def main() -> None:
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
