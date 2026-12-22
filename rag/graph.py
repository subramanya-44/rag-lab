"""Deterministic code + documentation Knowledge Graph powered by NetworkX.

Extracts zero-hallucination entities and explicit cross-file relationships from
Python AST definitions and Markdown engineering docs in <50 ms without an LLM:
  - Entities: error_code (HL-2041), sku (HL-TIER-PRO), env_var (HELIOS_*),
              symbol (LeaseScheduler.renew_lease), endpoint (POST /v3/tasks), file
  - Relations: DEFINES, DOCUMENTS, REFERENCES, LINKS_TO
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx

from rag.models import Chunk
from rag.security import classify_document_tier

ERROR_CODE_RE = re.compile(r"\bHL-\d{4}\b")
SKU_RE = re.compile(r"\bHL-TIER-[A-Z]+\b")
ENV_VAR_RE = re.compile(r"\bHELIOS_[A-Z0-9_]+\b")
ENDPOINT_RE = re.compile(r"\b(?:GET|POST|PUT|DELETE|PATCH)\s+/[A-Za-z0-9_/{}\-]+")
FILE_REF_RE = re.compile(r"\b([A-Za-z0-9_]+\.(?:py|md))\b")
MAGIC_RE = re.compile(r"\bHLW\d\b")

# Friendly labels for entity types displayed in the Studio Graph Explorer.
ENTITY_TYPE_LABELS = {
    "error_code": "Error Code",
    "sku": "Plan SKU",
    "env_var": "Env Variable",
    "symbol": "Code Symbol",
    "endpoint": "API Endpoint",
    "file": "Source File",
    "magic": "WAL Format",
}


def extract_entities(text: str) -> List[Tuple[str, str]]:
    """Extract canonical (node_id, entity_type) pairs from text."""
    found: List[Tuple[str, str]] = []
    for m in ERROR_CODE_RE.findall(text):
        found.append((m, "error_code"))
    for m in SKU_RE.findall(text):
        found.append((m, "sku"))
    for m in ENV_VAR_RE.findall(text):
        found.append((m, "env_var"))
    for m in ENDPOINT_RE.findall(text):
        norm = " ".join(m.split())
        found.append((norm, "endpoint"))
    for m in MAGIC_RE.findall(text):
        found.append((m, "magic"))
    return list(dict.fromkeys(found))


def _extract_python_defined_symbols(file_path: str, content: str) -> List[Tuple[str, int, int]]:
    """Return (symbol_name, line_start, line_end) for top-level classes, functions, and UPPER constants."""
    symbols: List[Tuple[str, int, int]] = []
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return symbols
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append((node.name, node.lineno, node.end_lineno or node.lineno))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.isupper() and len(target.id) >= 4:
                    symbols.append((target.id, node.lineno, node.end_lineno or node.lineno))
    return symbols


class KnowledgeGraphIndex:
    """In-memory bidirectional Knowledge Graph linking corpus files, symbols, and entities."""

    def __init__(self, documents: Dict[str, str], chunks: List[Chunk]) -> None:
        self.graph = nx.Graph()
        self.entity_to_chunks: Dict[str, Set[str]] = defaultdict(set)
        self.chunk_to_entities: Dict[str, Set[str]] = defaultdict(set)
        self.chunks_by_id: Dict[str, Chunk] = {c.chunk_id: c for c in chunks}
        self._file_by_basename: Dict[str, str] = {
            Path(rel).name: rel for rel in documents.keys()
        }
        self._defined_symbols: Dict[str, str] = {}  # symbol -> defining file_path
        self.build(documents, chunks)

    def _add_node(self, node_id: str, node_type: str, label: Optional[str] = None, **attrs) -> None:
        if node_id not in self.graph:
            self.graph.add_node(
                node_id,
                type=node_type,
                label=label or node_id,
                type_label=ENTITY_TYPE_LABELS.get(node_type, node_type),
                **attrs,
            )

    def _add_edge(self, src: str, dst: str, relation: str, file_path: str = "", line_start: int = 1, line_end: int = 1) -> None:
        if src == dst:
            return
        if not self.graph.has_edge(src, dst):
            self.graph.add_edge(
                src,
                dst,
                relation=relation,
                weight=1.0,
                evidence={"file_path": file_path, "line_start": line_start, "line_end": line_end},
            )

    def build(self, documents: Dict[str, str], chunks: List[Chunk]) -> None:
        """Populate nodes and edges deterministically from documents and AST/Header chunks."""
        self.graph.clear()
        self.entity_to_chunks.clear()
        self.chunk_to_entities.clear()
        self.chunks_by_id = {c.chunk_id: c for c in chunks}
        self._file_by_basename = {Path(rel).name: rel for rel in documents.keys()}
        self._defined_symbols.clear()

        # Pass 1: Register file nodes and Python AST defined symbols.
        for rel, content in sorted(documents.items()):
            tier = classify_document_tier(rel)
            self._add_node(
                rel,
                "file",
                label=Path(rel).name,
                file_path=rel,
                line_start=1,
                line_end=max(1, len(content.splitlines())),
                access_tier=tier,
            )
            if rel.endswith(".py"):
                for sym, ls, le in _extract_python_defined_symbols(rel, content):
                    # Skip noisy boilerplate symbols
                    if sym.startswith("ERR_"):
                        continue
                    self._add_node(
                        sym,
                        "symbol",
                        label=sym,
                        file_path=rel,
                        line_start=ls,
                        line_end=le,
                        access_tier=tier,
                    )
                    self._add_edge(rel, sym, "DEFINES", rel, ls, le)
                    self._defined_symbols[sym] = rel

        # Pass 2: Link every chunk to its entities, symbols, and cross-file references.
        sym_names = list(self._defined_symbols.keys())
        for chunk in chunks:
            f_path = chunk.file_path
            tier = classify_document_tier(f_path)
            self.chunk_to_entities[chunk.chunk_id].add(f_path)
            self.entity_to_chunks[f_path].add(chunk.chunk_id)

            for ent_id, ent_type in extract_entities(chunk.text):
                self._add_node(
                    ent_id,
                    ent_type,
                    label=ent_id,
                    file_path=f_path,
                    line_start=chunk.line_start,
                    line_end=chunk.line_end,
                    access_tier=tier,
                )
                rel_name = "DEFINES" if f_path.endswith(".py") else "DOCUMENTS"
                self._add_edge(f_path, ent_id, rel_name, f_path, chunk.line_start, chunk.line_end)
                self.entity_to_chunks[ent_id].add(chunk.chunk_id)
                self.chunk_to_entities[chunk.chunk_id].add(ent_id)

            # Link cross-mentions of Python symbols (e.g. Markdown docs mentioning TailSampler or TIER_QUOTAS).
            for sym in sym_names:
                if len(sym) >= 6 and re.search(rf"\b{re.escape(sym)}\b", chunk.text):
                    self.entity_to_chunks[sym].add(chunk.chunk_id)
                    self.chunk_to_entities[chunk.chunk_id].add(sym)
                    if f_path != self._defined_symbols[sym]:
                        self._add_edge(f_path, sym, "REFERENCES", f_path, chunk.line_start, chunk.line_end)

            # Link explicit filename mentions (e.g. "in config.py" or "api_reference.md").
            for ref_name in FILE_REF_RE.findall(chunk.text):
                target = self._file_by_basename.get(ref_name)
                if target and target != f_path:
                    self._add_edge(f_path, target, "LINKS_TO", f_path, chunk.line_start, chunk.line_end)

            # Link co-occurring entities within the same chunk (enables true 2-hop bridging!).
            local_ents = [e for e in self.chunk_to_entities[chunk.chunk_id] if e != f_path]
            for i in range(len(local_ents)):
                for j in range(i + 1, len(local_ents)):
                    self._add_edge(local_ents[i], local_ents[j], "CO_OCCURS", f_path, chunk.line_start, chunk.line_end)

    def extract_query_seeds(self, query: str) -> List[str]:
        """Find graph entity/symbol/file nodes directly referenced by a user query."""
        seeds: List[str] = []
        for ent_id, _ in extract_entities(query):
            if ent_id in self.graph:
                seeds.append(ent_id)
        for ref in FILE_REF_RE.findall(query):
            target = self._file_by_basename.get(ref)
            if target and target in self.graph:
                seeds.append(target)
        q_low = query.lower()
        for sym in self._defined_symbols.keys():
            if len(sym) >= 6 and sym.lower() in q_low:
                seeds.append(sym)
        return list(dict.fromkeys(seeds))

    def search_via_graph(
        self,
        query: str,
        seed_chunks: Sequence[Chunk] = (),
        top_k: int = 25,
        allowed_tiers: Optional[Sequence[str]] = None,
        max_hops: int = 2,
    ) -> Tuple[List[Tuple[Chunk, float]], List[str]]:
        """Walk 1-2 hops from query entities + seed chunks to rank bridged candidate chunks."""
        tier_set = set(allowed_tiers) if allowed_tiers is not None else None
        query_seeds = self.extract_query_seeds(query)

        # Combine explicit query entity seeds (strongest) with entities from top dense/BM25 hits.
        personalization: Dict[str, float] = {}
        for node in query_seeds:
            personalization[node] = personalization.get(node, 0.0) + 3.0
        for rank_idx, ch in enumerate(seed_chunks[:4], start=1):
            decay = 1.0 / rank_idx
            for ent in self.chunk_to_entities.get(ch.chunk_id, ()):
                if ent in self.graph and self.graph.nodes[ent].get("type") != "file":
                    personalization[ent] = personalization.get(ent, 0.0) + 0.6 * decay

        if not personalization:
            return [], query_seeds

        # Extract local ego subgraph (up to max_hops) for fast, crisp scoring.
        frontier = set(personalization.keys())
        visited = set(frontier)
        for _ in range(max_hops):
            nxt: Set[str] = set()
            for node in frontier:
                if node in self.graph:
                    nxt.update(self.graph.neighbors(node))
            visited.update(nxt)
            frontier = nxt

        subgraph = self.graph.subgraph(visited)
        # Hop-weighted propagation via Personalized PageRank on the local neighborhood.
        try:
            ppr = nx.pagerank(subgraph, alpha=0.72, personalization=personalization, max_iter=40)
        except Exception:
            ppr = {n: 1.0 / max(1, len(visited)) for n in visited}

        # Aggregate entity graph weights back onto chunk spans (favoring cross-file bridges).
        chunk_scores: Dict[str, float] = defaultdict(float)
        for node, weight in ppr.items():
            node_type = self.graph.nodes[node].get("type", "")
            # Down-weight bare file hubs so specific entities/error codes drive precision.
            type_mult = 0.25 if node_type == "file" else 1.0
            for cid in self.entity_to_chunks.get(node, ()):
                ch = self.chunks_by_id.get(cid)
                if ch is None:
                    continue
                if tier_set is not None and classify_document_tier(ch.file_path) not in tier_set:
                    continue
                chunk_scores[cid] += weight * type_mult

        ranked = sorted(chunk_scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]
        return [(self.chunks_by_id[cid], round(float(sc), 6)) for cid, sc in ranked], query_seeds

    def export_subgraph(
        self,
        focus_node: Optional[str] = None,
        hops: int = 2,
        allowed_tiers: Optional[Sequence[str]] = None,
        max_nodes: int = 65,
    ) -> Dict[str, object]:
        """Serialize nodes + edges cleanly for the Studio interactive SVG Graph Explorer."""
        tier_set = set(allowed_tiers) if allowed_tiers is not None else None

        def allowed(nid: str) -> bool:
            if tier_set is None:
                return True
            t = self.graph.nodes[nid].get("access_tier", "eng")
            return t in tier_set

        if focus_node and focus_node in self.graph and allowed(focus_node):
            chosen = {focus_node}
            frontier = {focus_node}
            for _ in range(hops):
                nxt = set()
                for n in frontier:
                    for nb in self.graph.neighbors(n):
                        if allowed(nb):
                            nxt.add(nb)
                chosen.update(nxt)
                frontier = nxt
            node_ids = sorted(chosen, key=lambda n: (n != focus_node, -self.graph.degree(n)))[:max_nodes]
        else:
            # Show most connected files, error codes, SKUs, env vars, and key symbols.
            candidates = [n for n in self.graph.nodes if allowed(n)]
            candidates.sort(
                key=lambda n: (
                    0 if self.graph.nodes[n].get("type") in {"file", "error_code", "sku"} else 1,
                    -self.graph.degree(n),
                )
            )
            node_ids = candidates[:max_nodes]

        node_set = set(node_ids)
        nodes = []
        for nid in node_ids:
            attrs = self.graph.nodes[nid]
            nodes.append(
                {
                    "id": nid,
                    "label": attrs.get("label", nid),
                    "type": attrs.get("type", "entity"),
                    "type_label": attrs.get("type_label", "Entity"),
                    "degree": int(self.graph.degree(nid)),
                    "file_path": attrs.get("file_path", ""),
                    "line_start": int(attrs.get("line_start", 1)),
                    "line_end": int(attrs.get("line_end", 1)),
                    "access_tier": attrs.get("access_tier", "eng"),
                    "is_focus": nid == focus_node,
                }
            )

        edges = []
        for u, v, data in self.graph.edges(data=True):
            if u in node_set and v in node_set:
                edges.append(
                    {
                        "source": u,
                        "target": v,
                        "relation": data.get("relation", "RELATED"),
                        "evidence": data.get("evidence", {}),
                    }
                )

        type_counts: Dict[str, int] = defaultdict(int)
        for n in self.graph.nodes:
            if allowed(n):
                type_counts[self.graph.nodes[n].get("type", "entity")] += 1

        return {
            "total_nodes": sum(type_counts.values()),
            "total_edges": int(self.graph.number_of_edges()),
            "type_counts": dict(type_counts),
            "focus": focus_node,
            "nodes": nodes,
            "edges": edges,
        }
