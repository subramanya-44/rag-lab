"""Chunking strategies: fixed-size, Python AST, Markdown header, Parent-Child, and Contextualizer."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from rag.models import Chunk

HEADER_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


def _hash_id(prefix: str, file_path: str, line_start: int, line_end: int, text: str) -> str:
    digest = hashlib.sha1(f"{file_path}:{line_start}:{line_end}:{text[:120]}".encode("utf-8")).hexdigest()[:10]
    return f"{prefix}-{digest}"


def _line_number_at(line_starts: List[int], char_offset: int) -> int:
    """Return 1-based line number for a character offset via binary search."""
    lo, hi = 0, len(line_starts) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if line_starts[mid] <= char_offset:
            lo = mid + 1
        else:
            hi = mid - 1
    return max(1, hi + 1)


def _compute_line_starts(text: str) -> List[int]:
    starts = [0]
    for idx, ch in enumerate(text):
        if ch == "\n":
            starts.append(idx + 1)
    return starts


def _detect_doc_type(file_path: str) -> str:
    suffix = Path(file_path).suffix.lower()
    if suffix == ".py":
        return "python"
    if suffix in {".md", ".markdown"}:
        return "markdown"
    return "text"


def fixed_size_chunker(
    file_path: str,
    content: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> List[Chunk]:
    """L1 baseline: fixed-size character windows with overlap and exact line tracking."""
    if not content.strip():
        return []
    line_starts = _compute_line_starts(content)
    doc_type = _detect_doc_type(file_path)
    step = max(1, chunk_size - overlap)
    chunks: List[Chunk] = []

    for start in range(0, len(content), step):
        end = min(len(content), start + chunk_size)
        snippet = content[start:end]
        if not snippet.strip():
            continue
        l_start = _line_number_at(line_starts, start)
        l_end = _line_number_at(line_starts, max(start, end - 1))
        chunks.append(
            Chunk(
                chunk_id=_hash_id("fix", file_path, l_start, l_end, snippet),
                file_path=file_path,
                text=snippet.strip(),
                line_start=l_start,
                line_end=l_end,
                doc_type=doc_type,
                section_path=Path(file_path).stem,
            )
        )
        if end >= len(content):
            break
    return chunks


def _split_lines_into_windows(
    lines: List[str],
    base_line: int,
    max_chars: int,
) -> List[Tuple[str, int, int]]:
    """Split a block of lines into clean line-aligned windows <= max_chars."""
    windows: List[Tuple[str, int, int]] = []
    cur_lines: List[str] = []
    cur_len = 0
    win_start = base_line

    for offset, line in enumerate(lines):
        line_no = base_line + offset
        line_len = len(line) + 1
        if cur_lines and cur_len + line_len > max_chars:
            text = "\n".join(cur_lines).strip()
            if text:
                windows.append((text, win_start, line_no - 1))
            cur_lines = [line]
            cur_len = line_len
            win_start = line_no
        else:
            if not cur_lines:
                win_start = line_no
            cur_lines.append(line)
            cur_len += line_len

    if cur_lines:
        text = "\n".join(cur_lines).strip()
        if text:
            windows.append((text, win_start, base_line + len(lines) - 1))
    return windows


def _extract_python_module_summary(tree: ast.Module) -> str:
    doc = ast.get_docstring(tree)
    if doc:
        first_sentence = doc.strip().splitlines()[0].strip()
        return first_sentence.rstrip(".")
    return "Python module"


def ast_python_chunker(
    file_path: str,
    content: str,
    child_chars: int = 350,
    parent_chars: int = 1400,
) -> Tuple[List[Chunk], List[Chunk]]:
    """Parse Python via AST into parent (class/section) and child (function/method) chunks."""
    lines = content.splitlines()
    if not lines:
        return [], []

    try:
        tree = ast.parse(content)
    except SyntaxError:
        fallback = fixed_size_chunker(file_path, content, chunk_size=child_chars, overlap=40)
        return fallback, fallback

    module_summary = _extract_python_module_summary(tree)
    parents: List[Chunk] = []
    children: List[Chunk] = []

    def add_parent_and_children(
        block_start: int,
        block_end: int,
        section_path: str,
        symbol: str,
        sub_nodes: Optional[List[ast.AST]] = None,
    ) -> None:
        block_lines = lines[block_start - 1 : block_end]
        block_text = "\n".join(block_lines).strip()
        if not block_text:
            return

        p_windows = _split_lines_into_windows(block_lines, block_start, parent_chars)
        local_parents: List[Chunk] = []
        for p_text, p_s, p_e in p_windows:
            parent = Chunk(
                chunk_id=_hash_id("par", file_path, p_s, p_e, p_text),
                file_path=file_path,
                text=p_text,
                line_start=p_s,
                line_end=p_e,
                doc_type="python",
                section_path=section_path,
                symbol=symbol,
                is_parent=True,
                metadata={"module_summary": module_summary},
            )
            parents.append(parent)
            local_parents.append(parent)

        def nearest_parent_id(line_no: int) -> str:
            for p in local_parents:
                if p.line_start <= line_no <= p.line_end:
                    return p.chunk_id
            return local_parents[0].chunk_id

        if sub_nodes:
            for node in sub_nodes:
                ns = getattr(node, "lineno", block_start)
                ne = getattr(node, "end_lineno", ns)
                sub_name = getattr(node, "name", symbol)
                sub_sym = f"{symbol}.{sub_name}" if symbol and sub_name != symbol else sub_name
                sub_lines = lines[ns - 1 : ne]
                for c_text, c_s, c_e in _split_lines_into_windows(sub_lines, ns, child_chars):
                    children.append(
                        Chunk(
                            chunk_id=_hash_id("chd", file_path, c_s, c_e, c_text),
                            file_path=file_path,
                            text=c_text,
                            line_start=c_s,
                            line_end=c_e,
                            doc_type="python",
                            section_path=f"{section_path} > {sub_name}",
                            symbol=sub_sym,
                            parent_id=nearest_parent_id(c_s),
                            is_parent=False,
                            metadata={"module_summary": module_summary},
                        )
                    )
        else:
            for c_text, c_s, c_e in _split_lines_into_windows(block_lines, block_start, child_chars):
                children.append(
                    Chunk(
                        chunk_id=_hash_id("chd", file_path, c_s, c_e, c_text),
                        file_path=file_path,
                        text=c_text,
                        line_start=c_s,
                        line_end=c_e,
                        doc_type="python",
                        section_path=section_path,
                        symbol=symbol,
                        parent_id=nearest_parent_id(c_s),
                        is_parent=False,
                        metadata={"module_summary": module_summary},
                    )
                )

    # Walk top-level AST nodes in source order so NO module-level constants/dicts
    # between classes or functions (e.g. TIER_QUOTAS) are ever silently skipped.
    pending_non_defs: List[ast.AST] = []

    def flush_non_defs() -> None:
        if not pending_non_defs:
            return
        start = min(getattr(n, "lineno", 1) for n in pending_non_defs)
        end = max(getattr(n, "end_lineno", getattr(n, "lineno", 1)) for n in pending_non_defs)
        if end >= start:
            # Label block with assigned constant name when helpful for context prefixing.
            first_sym = "module_constants"
            for n in pending_non_defs:
                if isinstance(n, ast.Assign) and n.targets and isinstance(n.targets[0], ast.Name):
                    first_sym = n.targets[0].id
                    break
                if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                    first_sym = n.target.id
                    break
            add_parent_and_children(
                start,
                end,
                section_path=f"{Path(file_path).stem} > {first_sym}",
                symbol=first_sym,
                sub_nodes=None,
            )
        pending_non_defs.clear()

    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            flush_non_defs()
            ns = node.lineno
            ne = node.end_lineno or ns
            if isinstance(node, ast.ClassDef):
                methods = [
                    item
                    for item in node.body
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                if methods and methods[0].lineno > ns:
                    header_end = methods[0].lineno - 1
                    header_text = "\n".join(lines[ns - 1 : header_end]).strip()
                    if header_text:
                        parent = Chunk(
                            chunk_id=_hash_id("par", file_path, ns, ne, "\n".join(lines[ns - 1 : ne])),
                            file_path=file_path,
                            text="\n".join(lines[ns - 1 : min(ne, ns + 40)]).strip(),
                            line_start=ns,
                            line_end=min(ne, ns + 40),
                            doc_type="python",
                            section_path=f"{Path(file_path).stem} > {node.name}",
                            symbol=node.name,
                            is_parent=True,
                            metadata={"module_summary": module_summary},
                        )
                        parents.append(parent)
                        for c_text, c_s, c_e in _split_lines_into_windows(lines[ns - 1 : header_end], ns, child_chars):
                            children.append(
                                Chunk(
                                    chunk_id=_hash_id("chd", file_path, c_s, c_e, c_text),
                                    file_path=file_path,
                                    text=c_text,
                                    line_start=c_s,
                                    line_end=c_e,
                                    doc_type="python",
                                    section_path=f"{Path(file_path).stem} > {node.name}",
                                    symbol=node.name,
                                    parent_id=parent.chunk_id,
                                    is_parent=False,
                                    metadata={"module_summary": module_summary},
                                )
                            )
                add_parent_and_children(
                    ns,
                    ne,
                    section_path=f"{Path(file_path).stem} > {node.name}",
                    symbol=node.name,
                    sub_nodes=methods if methods else None,
                )
            else:
                add_parent_and_children(
                    ns,
                    ne,
                    section_path=f"{Path(file_path).stem} > {node.name}",
                    symbol=node.name,
                    sub_nodes=None,
                )
        else:
            pending_non_defs.append(node)

    flush_non_defs()

    return parents, children


def _extract_markdown_title(content: str, fallback: str) -> str:
    for line in content.splitlines()[:10]:
        m = HEADER_RE.match(line)
        if m and len(m.group(1)) == 1:
            return m.group(2).strip()
    return fallback


def markdown_header_chunker(
    file_path: str,
    content: str,
    child_chars: int = 350,
    parent_chars: int = 1400,
) -> Tuple[List[Chunk], List[Chunk]]:
    """Split Markdown by heading hierarchy into parent sections and child spans."""
    lines = content.splitlines()
    if not lines:
        return [], []

    doc_title = _extract_markdown_title(content, Path(file_path).stem)
    # Build (header_path, start_line_1idx, end_line_1idx) sections
    header_stack: List[Tuple[int, str]] = []
    sections: List[Tuple[str, int, List[str]]] = []
    cur_path = doc_title
    cur_start = 1
    cur_lines: List[str] = []

    in_code_fence = False
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
        m = None if in_code_fence else HEADER_RE.match(line)
        if m:
            if cur_lines and "\n".join(cur_lines).strip():
                sections.append((cur_path, cur_start, cur_lines))
            level = len(m.group(1))
            title = m.group(2).strip()
            while header_stack and header_stack[-1][0] >= level:
                header_stack.pop()
            header_stack.append((level, title))
            cur_path = " > ".join(h for _, h in header_stack)
            cur_start = idx
            cur_lines = [line]
        else:
            cur_lines.append(line)

    if cur_lines and "\n".join(cur_lines).strip():
        sections.append((cur_path, cur_start, cur_lines))

    # Extract concise 1-sentence doc summary from first prose line
    doc_summary = doc_title
    for line in lines[1:15]:
        s = line.strip()
        if s and not s.startswith("#") and not s.startswith("-") and not s.startswith("|"):
            doc_summary = s.split(".")[0].strip()
            break

    parents: List[Chunk] = []
    children: List[Chunk] = []

    for sec_path, sec_start, sec_lines in sections:
        p_windows = _split_lines_into_windows(sec_lines, sec_start, parent_chars)
        local_parents: List[Chunk] = []
        for p_text, p_s, p_e in p_windows:
            parent = Chunk(
                chunk_id=_hash_id("par", file_path, p_s, p_e, p_text),
                file_path=file_path,
                text=p_text,
                line_start=p_s,
                line_end=p_e,
                doc_type="markdown",
                section_path=sec_path,
                symbol=sec_path.split(" > ")[-1],
                is_parent=True,
                metadata={"doc_title": doc_title, "doc_summary": doc_summary},
            )
            parents.append(parent)
            local_parents.append(parent)

        for c_text, c_s, c_e in _split_lines_into_windows(sec_lines, sec_start, child_chars):
            owner = local_parents[0]
            for p in local_parents:
                if p.line_start <= c_s <= p.line_end:
                    owner = p
                    break
            children.append(
                Chunk(
                    chunk_id=_hash_id("chd", file_path, c_s, c_e, c_text),
                    file_path=file_path,
                    text=c_text,
                    line_start=c_s,
                    line_end=c_e,
                    doc_type="markdown",
                    section_path=sec_path,
                    symbol=sec_path.split(" > ")[-1],
                    parent_id=owner.chunk_id,
                    is_parent=False,
                    metadata={"doc_title": doc_title, "doc_summary": doc_summary},
                )
            )

    return parents, children


def build_parent_child_chunks(
    documents: Dict[str, str],
    child_chars: int = 350,
    parent_chars: int = 1400,
) -> Tuple[List[Chunk], List[Chunk], Dict[str, Chunk]]:
    """Build AST/Markdown parent-child chunks for every document in the corpus."""
    all_parents: List[Chunk] = []
    all_children: List[Chunk] = []

    for file_path, content in sorted(documents.items()):
        doc_type = _detect_doc_type(file_path)
        if doc_type == "python":
            parents, children = ast_python_chunker(file_path, content, child_chars, parent_chars)
        elif doc_type == "markdown":
            parents, children = markdown_header_chunker(file_path, content, child_chars, parent_chars)
        else:
            fixed = fixed_size_chunker(file_path, content, chunk_size=child_chars, overlap=40)
            parents, children = fixed, fixed
        all_parents.extend(parents)
        all_children.extend(children)

    parent_map = {p.chunk_id: p for p in all_parents}
    return all_parents, all_children, parent_map


def build_structural_context_prefix(chunk: Chunk) -> str:
    """Create a concise 1-2 sentence document-situating prefix (Anthropic-style, deterministic)."""
    if chunk.doc_type == "python":
        mod_summary = chunk.metadata.get("module_summary", "Helios Python module")
        symbol = f" in symbol `{chunk.symbol}`" if chunk.symbol else ""
        return (
            f"Source: {chunk.file_path} (lines {chunk.line_start}-{chunk.line_end}). "
            f"Module covers {mod_summary}{symbol} under {chunk.section_path}."
        )
    if chunk.doc_type == "markdown":
        doc_summary = chunk.metadata.get("doc_summary", "")
        summary_clause = f" Document overview: {doc_summary}." if doc_summary else ""
        return (
            f"Source: {chunk.file_path} (lines {chunk.line_start}-{chunk.line_end}), "
            f"section '{chunk.section_path}'.{summary_clause}"
        )
    return f"Source: {chunk.file_path} (lines {chunk.line_start}-{chunk.line_end})."


class Contextualizer:
    """Prepends document-situating context to chunks before Dense + BM25 indexing.

    Defaults to deterministic structural contextualization (zero latency, offline,
    zero hallucination). Can optionally invoke a local LLM callback with on-disk caching.
    """

    def __init__(
        self,
        cache_path: Optional[Path] = None,
        llm_fn: Optional[Callable[[str, str], str]] = None,
    ) -> None:
        self.cache_path = cache_path
        self.llm_fn = llm_fn
        self._cache: Dict[str, str] = {}
        if cache_path and cache_path.exists():
            try:
                self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

    def contextualize(self, chunks: List[Chunk], documents: Optional[Dict[str, str]] = None) -> List[Chunk]:
        """Populate context_prefix and contextual_text on every chunk."""
        dirty = False
        for chunk in chunks:
            cache_key = f"{chunk.chunk_id}:{'llm' if self.llm_fn else 'struct'}"
            prefix = self._cache.get(cache_key)
            if not prefix:
                if self.llm_fn and documents and chunk.file_path in documents:
                    try:
                        prefix = self.llm_fn(documents[chunk.file_path][:3000], chunk.text).strip()
                    except Exception:
                        prefix = build_structural_context_prefix(chunk)
                else:
                    prefix = build_structural_context_prefix(chunk)
                self._cache[cache_key] = prefix
                dirty = True
            chunk.context_prefix = prefix
            chunk.contextual_text = f"{prefix}\n\n{chunk.text}"

        if dirty and self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")
        return chunks


def load_corpus(corpus_dir: Path) -> Dict[str, str]:
    """Load all text/code files and extracted multimodal sidecars under corpus_dir."""
    docs: Dict[str, str] = {}
    if not corpus_dir.exists():
        return docs
    text_suffixes = {
        ".py", ".md", ".markdown", ".txt", ".json", ".csv", ".yaml", ".yml",
        ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".sql", ".sh", ".html", ".css",
    }
    for path in sorted(corpus_dir.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or ".meta" in path.parts or ".extracted" in path.parts:
            continue
        if path.suffix.lower() not in text_suffixes:
            continue
        rel = path.relative_to(corpus_dir).as_posix()
        docs[rel] = path.read_text(encoding="utf-8", errors="replace")

    # Load extracted text sidecars for uploaded PDFs, DOCX, images, audio, and video.
    extracted_dir = corpus_dir / "uploads" / ".extracted"
    if extracted_dir.exists():
        for sc in sorted(extracted_dir.glob("*.md")):
            orig_name = sc.name[:-3]  # strip trailing '.md'
            rel = f"uploads/{orig_name}"
            docs[rel] = sc.read_text(encoding="utf-8", errors="replace")
    return docs
