"""Tests for fixed, AST Python, Markdown header, Parent-Child chunkers, Contextualizer, and BM25."""

from __future__ import annotations

from pathlib import Path

from rag.chunkers import (
    Contextualizer,
    ast_python_chunker,
    build_parent_child_chunks,
    fixed_size_chunker,
    markdown_header_chunker,
)
from rag.store import BM25Index, code_aware_tokenize


def test_fixed_size_chunker_overlap_and_lines():
    content = "\n".join(f"line {i:02d} " + ("x" * 60) for i in range(1, 25))
    chunks = fixed_size_chunker("sample.txt", content, chunk_size=500, overlap=50)
    assert len(chunks) >= 3
    assert chunks[0].line_start == 1
    assert chunks[-1].line_end == 24
    # Overlapping boundary: second chunk starts at or before first chunk's end line.
    assert chunks[1].line_start <= chunks[0].line_end


def test_ast_python_chunker_parent_child_linkage():
    code = '''"""Scheduler module summary."""

ERR_CODE = "HL-2041"

class Worker:
    """Executes leased tasks."""

    def start(self):
        return "started"

    def stop(self):
        return "stopped"
'''
    parents, children = ast_python_chunker("helios/worker.py", code, child_chars=120, parent_chars=1000)
    parent_ids = {p.chunk_id for p in parents}
    assert len(parents) >= 2
    assert len(children) >= 3
    for child in children:
        assert child.parent_id in parent_ids
    symbols = {c.symbol for c in children}
    assert any("start" in s for s in symbols)
    assert any("stop" in s for s in symbols)
    assert all(c.line_start >= 1 and c.line_end >= c.line_start for c in children)


def test_markdown_header_chunker_breadcrumbs():
    md = """# Runbook

Intro paragraph for triage.

## HL-2041 Lease Expiry

### Remediation
1. Check heartbeat interval.
2. Drain stuck pods cleanly.

## HL-3012 Breaker Open
Wait 15 seconds for cooldown.
"""
    parents, children = markdown_header_chunker("docs/runbook.md", md, child_chars=180, parent_chars=1000)
    assert parents and children
    paths = [c.section_path for c in children]
    assert any("HL-2041 Lease Expiry > Remediation" in p for p in paths)
    assert any("HL-3012 Breaker Open" in p for p in paths)


def test_contextualizer_prepends_prefix_and_caches(tmp_path: Path):
    docs = {"docs/a.md": "# Guide\n\nHelios retries failed jobs with jitter."}
    _, children, _ = build_parent_child_chunks(docs)
    cache_file = tmp_path / "ctx_cache.json"
    ctx = Contextualizer(cache_path=cache_file)
    ctx.contextualize(children, docs)

    assert cache_file.exists()
    for c in children:
        assert c.context_prefix.startswith("Source: docs/a.md")
        assert c.contextual_text.startswith(c.context_prefix)
        assert c.text in c.contextual_text


def test_code_aware_tokenize_preserves_ids_and_splits_identifiers():
    toks = code_aware_tokenize("Error HL-2041 in decode_wal_frame and TailSampler")
    assert "hl-2041" in toks
    assert "2041" in toks
    assert "decode_wal_frame" in toks
    assert "decode" in toks
    assert "wal" in toks
    assert "frame" in toks
    assert "tailsampler" in toks
    assert "tail" in toks
    assert "sampler" in toks


def test_bm25_matches_exact_error_code():
    docs = {
        "a.md": "# One\nGeneral scheduling overview and priorities.",
        "b.md": "# Two\nCRC corruption raises error HL-4088 during WAL replay.",
    }
    _, children, _ = build_parent_child_chunks(docs)
    bm25 = BM25Index(children)
    hits = bm25.search("HL-4088", top_k=2)
    assert hits
    assert hits[0][0].file_path == "b.md"
    assert bm25.has_term("HL-4088")
    assert not bm25.has_term("HL-9999")
