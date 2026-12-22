"""Vector store (Qdrant :memory:/Docker), code-aware BM25 index, embedder, and Cross-Encoder."""

from __future__ import annotations

import hashlib
import math
import os
import re
import uuid
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchAny, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from rag.models import Chunk
from rag.security import classify_document_tier

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"

# Matches error codes (HL-2041), SKUs (HL-TIER-PRO), dotted names (helios.dlq.v3), snake_case, words.
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "into", "when", "where", "which", "what",
        "how", "does", "why", "can", "will", "should", "would", "could", "about", "after",
        "before", "their", "there", "then", "than", "each", "also", "only", "more", "some",
        "such", "both", "any", "all", "its", "via", "per", "used", "using", "is", "in",
        "to", "of", "on", "at", "by", "an", "as", "or", "be", "it", "if", "do",
    }
)


def code_aware_tokenize(text: str, drop_stopwords: bool = True) -> List[str]:
    """Tokenize prose + source code while preserving exact IDs (HL-2041) and sub-tokens."""
    tokens: List[str] = []
    for raw in TOKEN_PATTERN.findall(text):
        low = raw.lower()
        if not drop_stopwords or low not in STOPWORDS:
            tokens.append(low)
        # Emit sub-tokens for snake_case, kebab-case, dot.paths, and camelCase so partial matches hit.
        if any(sep in raw for sep in ("_", "-", ".")):
            for part in re.split(r"[_.\-]+", raw):
                p_low = part.lower()
                if len(p_low) >= 2 and (not drop_stopwords or p_low not in STOPWORDS):
                    tokens.append(p_low)
        camel_parts = CAMEL_SPLIT_RE.split(raw)
        if len(camel_parts) > 1:
            for part in camel_parts:
                p_low = part.lower()
                if len(p_low) >= 2 and (not drop_stopwords or p_low not in STOPWORDS):
                    tokens.append(p_low)
    return tokens


def _chunk_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


def _hf_model_is_cached(model_name: str) -> bool:
    hf_home = os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    slug = "models--" + model_name.replace("/", "--")
    return os.path.isdir(os.path.join(hf_home, "hub", slug))


class OfflineHashEmbedder:
    """Deterministic lightweight 384-d bag-of-ngrams embedder for fast offline unit tests."""

    dim: int = 384
    model_name: str = "offline-hash-384"

    def embed(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        del is_query
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            toks = code_aware_tokenize(text, drop_stopwords=True)
            for tok in toks:
                h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
                vectors[row_idx, h % self.dim] += 1.0
                # Character trigram signal gives mild fuzzy matching offline.
                if len(tok) >= 4:
                    for i in range(len(tok) - 2):
                        tri = tok[i : i + 3]
                        ht = int(hashlib.blake2b(tri.encode("utf-8"), digest_size=4).hexdigest(), 16)
                        vectors[row_idx, ht % self.dim] += 0.2
            norm = float(np.linalg.norm(vectors[row_idx]))
            if norm > 0:
                vectors[row_idx] /= norm
        return vectors


class SentenceTransformerEmbedder:
    """Local dense embedder powered by BAAI/bge-small-en-v1.5 (384-d normalized cosine)."""

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        local_only = _hf_model_is_cached(model_name)
        self._model = SentenceTransformer(model_name, local_files_only=local_only)
        if hasattr(self._model, "get_embedding_dimension"):
            self.dim = int(self._model.get_embedding_dimension() or 384)
        else:
            self.dim = int(self._model.get_sentence_embedding_dimension() or 384)
        self._is_bge = "bge-" in model_name.lower()

    def embed(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        payload = list(texts)
        if is_query and self._is_bge:
            payload = [f"Represent this sentence for searching relevant passages: {t}" for t in payload]
        vecs = self._model.encode(
            payload,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
            batch_size=32,
        )
        return np.asarray(vecs, dtype=np.float32)


class CrossEncoderReranker:
    """Local Cross-Encoder reranker (cross-encoder/ms-marco-MiniLM-L6-v2)."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL, offline_mode: bool = False) -> None:
        self.model_name = model_name
        self.offline_mode = offline_mode
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None or self.offline_mode:
            return
        from sentence_transformers import CrossEncoder

        local_only = _hf_model_is_cached(self.model_name)
        self._model = CrossEncoder(self.model_name, local_files_only=local_only)

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        """Return relevance logits for each (query, text) pair."""
        if not texts:
            return []
        if self.offline_mode:
            q_toks = set(code_aware_tokenize(query, drop_stopwords=True))
            out: List[float] = []
            for text in texts:
                d_toks = code_aware_tokenize(text, drop_stopwords=True)
                d_set = set(d_toks)
                overlap = len(q_toks & d_set) / max(1, len(q_toks))
                exact_bonus = 0.0
                for qt in q_toks:
                    if "-" in qt and qt in text.lower():
                        exact_bonus += 2.5
                # Map into realistic MS-MARCO logit range roughly [-8, +8]
                logit = -6.0 + (11.5 * overlap) + exact_bonus
                out.append(float(logit))
            return out

        self._ensure_loaded()
        pairs = [[query, t[:1600]] for t in texts]
        scores = self._model.predict(pairs, show_progress_bar=False, batch_size=32)
        return [float(s) for s in scores]


class BM25Index:
    """Code-aware BM25Okapi sparse lexical index with IDF lookup for CRAG entity checks."""

    def __init__(self, chunks: List[Chunk], use_contextual: bool = False) -> None:
        self.chunks = chunks
        self.use_contextual = use_contextual
        self._tokenized: List[List[str]] = [
            code_aware_tokenize(c.indexed_text if use_contextual else c.text)
            for c in chunks
        ]
        self._bm25 = BM25Okapi(self._tokenized) if self._tokenized else None
        self._df: Counter[str] = Counter()
        for doc_toks in self._tokenized:
            for t in set(doc_toks):
                self._df[t] += 1
        self._num_docs = max(1, len(self._tokenized))
        # Ensure non-negative Lucene-style IDF even on tiny corpora where N=2, df=1
        # (standard BM25Okapi produces log(1)=0.0 or negative IDF in that edge case).
        if self._bm25 is not None:
            for term in list(self._bm25.idf.keys()):
                self._bm25.idf[term] = self.idf(term)

    def idf(self, term: str) -> float:
        df = self._df.get(term.lower(), 0)
        return math.log((self._num_docs - df + 0.5) / (df + 0.5) + 1.0)

    def has_term(self, term: str) -> bool:
        return self._df.get(term.lower(), 0) > 0

    def search(
        self,
        query: str,
        top_k: int = 25,
        allowed_tiers: Optional[Sequence[str]] = None,
    ) -> List[Tuple[Chunk, float]]:
        if not self._bm25 or not self.chunks:
            return []
        q_toks = code_aware_tokenize(query)
        if not q_toks:
            return []
        tier_set = set(allowed_tiers) if allowed_tiers is not None else None
        scores = self._bm25.get_scores(q_toks)
        order = np.argsort(scores)[::-1]
        results: List[Tuple[Chunk, float]] = []
        for idx in order:
            sc = float(scores[idx])
            if sc <= 0.0:
                break
            chunk = self.chunks[int(idx)]
            if tier_set is not None and classify_document_tier(chunk.file_path) not in tier_set:
                continue
            results.append((chunk, sc))
            if len(results) >= top_k:
                break
        return results


class QdrantVectorStore:
    """Wrapper over Qdrant (:memory: or remote Docker URL) supporting cosine dense search."""

    def __init__(
        self,
        collection_name: str,
        embedder,
        url: Optional[str] = None,
    ) -> None:
        self.collection_name = collection_name
        self.embedder = embedder
        qdrant_url = url or os.getenv("QDRANT_URL")
        self.client = QdrantClient(url=qdrant_url) if qdrant_url else QdrantClient(":memory:")
        self._chunks_by_id: Dict[str, Chunk] = {}
        self._indexed = False

    def index(self, chunks: List[Chunk], use_contextual: bool = False) -> None:
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE),
        )
        if not chunks:
            self._indexed = True
            return

        texts = [c.indexed_text if use_contextual else c.text for c in chunks]
        vectors = self.embedder.embed(texts, is_query=False)
        points = []
        for chunk, vec in zip(chunks, vectors):
            self._chunks_by_id[chunk.chunk_id] = chunk
            points.append(
                PointStruct(
                    id=_chunk_uuid(chunk.chunk_id),
                    vector=vec.tolist(),
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "file_path": chunk.file_path,
                        "line_start": chunk.line_start,
                        "line_end": chunk.line_end,
                        "section_path": chunk.section_path,
                        "parent_id": chunk.parent_id,
                        "access_tier": classify_document_tier(chunk.file_path),
                    },
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)
        self._indexed = True

    def upsert_chunks(self, chunks: List[Chunk], use_contextual: bool = False) -> None:
        """Incrementally add/update vectors for a subset of chunks without rebuilding the collection."""
        if not self._indexed:
            self.index(chunks, use_contextual=use_contextual)
            return
        if not chunks:
            return
        texts = [c.indexed_text if use_contextual else c.text for c in chunks]
        vectors = self.embedder.embed(texts, is_query=False)
        points = []
        for chunk, vec in zip(chunks, vectors):
            self._chunks_by_id[chunk.chunk_id] = chunk
            points.append(
                PointStruct(
                    id=_chunk_uuid(chunk.chunk_id),
                    vector=vec.tolist(),
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "file_path": chunk.file_path,
                        "line_start": chunk.line_start,
                        "line_end": chunk.line_end,
                        "section_path": chunk.section_path,
                        "parent_id": chunk.parent_id,
                        "access_tier": classify_document_tier(chunk.file_path),
                    },
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)

    def search_vector(
        self,
        query_vec: np.ndarray,
        top_k: int = 25,
        allowed_tiers: Optional[Sequence[str]] = None,
    ) -> List[Tuple[Chunk, float]]:
        if not self._indexed or not self._chunks_by_id:
            return []
        q_filter = None
        if allowed_tiers is not None:
            q_filter = Filter(
                must=[FieldCondition(key="access_tier", match=MatchAny(any=list(allowed_tiers)))]
            )
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec.tolist(),
            query_filter=q_filter,
            limit=top_k,
        )
        out: List[Tuple[Chunk, float]] = []
        for point in response.points:
            cid = point.payload.get("chunk_id")
            if cid and cid in self._chunks_by_id:
                out.append((self._chunks_by_id[cid], float(point.score)))
        return out

    def search(
        self,
        query: str,
        top_k: int = 25,
        allowed_tiers: Optional[Sequence[str]] = None,
    ) -> List[Tuple[Chunk, float]]:
        vec = self.embedder.embed([query], is_query=True)[0]
        return self.search_vector(vec, top_k=top_k, allowed_tiers=allowed_tiers)


def create_embedder(backend: str = "auto"):
    """Select dense embedding backend ('auto' | 'sentence_transformers' | 'offline_hash')."""
    if backend == "offline_hash":
        return OfflineHashEmbedder()
    if backend in {"auto", "sentence_transformers"}:
        return SentenceTransformerEmbedder(DEFAULT_EMBED_MODEL)
    raise ValueError(f"Unknown embedder backend: {backend}")
