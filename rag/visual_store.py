"""CLIP 512-d multimodal visual index (Qdrant :memory:) for Reverse Image Search & Video Frame Search.

Embeds BOTH images (uploaded photos, screenshots, video keyframes) AND text queries
into the exact same 512-dimensional cosine space using `clip-ViT-B-32`:
  - Image -> Image / Video Frame (true Reverse Image Search)
  - Text  -> Image / Video Frame (even with zero OCR text in the image)
"""

from __future__ import annotations

import hashlib
import os
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchAny, PointStruct, VectorParams

from rag.security import classify_document_tier

DEFAULT_CLIP_MODEL = "clip-ViT-B-32"
CLIP_DIM = 512


@dataclass
class VisualHit:
    """Single image or video-keyframe match returned by CLIP search."""

    item_id: str
    file_path: str
    media_kind: str  # "image" | "video_frame"
    preview_url: str
    media_url: str
    score: float
    timestamp_s: Optional[float] = None
    timestamp_label: str = ""
    label: str = ""


def _clip_uuid(item_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"visual:{item_id}"))


def _clip_is_cached(model_name: str) -> bool:
    hf_home = os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    slug = "models--sentence-transformers--" + model_name.replace("/", "--")
    return os.path.isdir(os.path.join(hf_home, "hub", slug))


class OfflineVisualEmbedder:
    """Fast deterministic color-histogram + filename embedder for 100% offline unit tests."""

    dim: int = CLIP_DIM
    model_name: str = "offline-visual-hist"

    def embed_images(self, image_paths: Sequence[Path]) -> np.ndarray:
        from PIL import Image

        vecs = np.zeros((len(image_paths), self.dim), dtype=np.float32)
        for i, p in enumerate(image_paths):
            try:
                with Image.open(p) as im:
                    rgb = im.convert("RGB").resize((64, 64))
                    arr = np.asarray(rgb, dtype=np.float32)
                    # Compact 3-channel 8-bin normalized color histogram + spatial 4x4 RGB layout
                    for ch in range(3):
                        hist, _ = np.histogram(arr[:, :, ch], bins=8, range=(0, 256))
                        vecs[i, ch * 8 : (ch + 1) * 8] = hist / max(1.0, float(hist.sum()))
                    quads = arr.reshape(4, 16, 4, 16, 3).mean(axis=(1, 3)).flatten() / 255.0
                    vecs[i, 32 : 32 + len(quads)] = quads
            except Exception:
                h = int(hashlib.sha1(p.name.encode("utf-8")).hexdigest()[:8], 16)
                vecs[i, h % self.dim] = 1.0
            norm = float(np.linalg.norm(vecs[i]))
            if norm > 0:
                vecs[i] /= norm
        return vecs

    def embed_text(self, query: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in query.lower().split():
            h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec


class ClipVisualEmbedder:
    """Lazy-loaded sentence-transformers CLIP ViT-B/32 embedder (512-d shared text/image space)."""

    dim: int = CLIP_DIM

    def __init__(self, model_name: str = DEFAULT_CLIP_MODEL) -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _ensure_loaded(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    local_only = _clip_is_cached(self.model_name)
                    self._model = SentenceTransformer(self.model_name, local_files_only=local_only)
        return self._model

    def embed_images(self, image_paths: Sequence[Path]) -> np.ndarray:
        from PIL import Image

        if not image_paths:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._ensure_loaded()
        imgs = []
        for p in image_paths:
            with Image.open(p) as im:
                imgs.append(im.convert("RGB").copy())
        vecs = model.encode(imgs, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def embed_text(self, query: str) -> np.ndarray:
        model = self._ensure_loaded()
        vec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]
        return np.asarray(vec, dtype=np.float32)


class VisualVectorStore:
    """Qdrant collection indexing uploaded images AND sampled video keyframes in CLIP space."""

    def __init__(
        self,
        collection_name: str = "rag_lab_visual_clip",
        offline_mode: bool = False,
        url: Optional[str] = None,
    ) -> None:
        self.collection_name = collection_name
        self.offline_mode = offline_mode
        self.embedder = OfflineVisualEmbedder() if offline_mode else ClipVisualEmbedder()
        qdrant_url = url or os.getenv("QDRANT_URL")
        self.client = QdrantClient(url=qdrant_url) if qdrant_url else QdrantClient(":memory:")
        self._items: Dict[str, Dict[str, object]] = {}
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE),
        )

    @property
    def count(self) -> int:
        return len(self._items)

    def index_image(
        self,
        item_id: str,
        image_path: Path,
        file_path: str,
        media_kind: str,
        preview_url: str,
        media_url: str,
        timestamp_s: Optional[float] = None,
        timestamp_label: str = "",
        label: str = "",
    ) -> None:
        """Embed one image or video keyframe and upsert it into Qdrant."""
        vec = self.embedder.embed_images([image_path])[0]
        payload = {
            "item_id": item_id,
            "file_path": file_path,
            "media_kind": media_kind,
            "preview_url": preview_url,
            "media_url": media_url,
            "timestamp_s": timestamp_s,
            "timestamp_label": timestamp_label,
            "label": label or Path(file_path).name,
            "access_tier": classify_document_tier(file_path),
        }
        self._items[item_id] = payload
        self.client.upsert(
            collection_name=self.collection_name,
            points=[PointStruct(id=_clip_uuid(item_id), vector=vec.tolist(), payload=payload)],
        )

    def remove_file(self, file_path: str) -> int:
        """Remove all visual vectors associated with a deleted image or video."""
        to_remove = [iid for iid, meta in self._items.items() if meta["file_path"] == file_path]
        if not to_remove:
            return 0
        for iid in to_remove:
            self._items.pop(iid, None)
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=[_clip_uuid(iid) for iid in to_remove],
        )
        return len(to_remove)

    def _query_vec(
        self,
        vec: np.ndarray,
        top_k: int = 8,
        allowed_tiers: Optional[Sequence[str]] = None,
        min_score: float = 0.0,
    ) -> List[VisualHit]:
        if not self._items:
            return []
        q_filter = None
        if allowed_tiers is not None:
            q_filter = Filter(
                must=[FieldCondition(key="access_tier", match=MatchAny(any=list(allowed_tiers)))]
            )
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=vec.tolist(),
            query_filter=q_filter,
            limit=top_k,
        )
        hits: List[VisualHit] = []
        for pt in resp.points:
            sc = float(pt.score)
            if sc < min_score:
                continue
            p = pt.payload or {}
            hits.append(
                VisualHit(
                    item_id=str(p.get("item_id", "")),
                    file_path=str(p.get("file_path", "")),
                    media_kind=str(p.get("media_kind", "image")),
                    preview_url=str(p.get("preview_url", "")),
                    media_url=str(p.get("media_url", "")),
                    score=round(sc, 4),
                    timestamp_s=p.get("timestamp_s"),
                    timestamp_label=str(p.get("timestamp_label", "")),
                    label=str(p.get("label", "")),
                )
            )
        return hits

    def search_by_image(
        self,
        image_path: Path,
        top_k: int = 8,
        allowed_tiers: Optional[Sequence[str]] = None,
    ) -> List[VisualHit]:
        """True Reverse Image Search: find visually similar images & video frames."""
        if not self._items:
            return []
        vec = self.embedder.embed_images([image_path])[0]
        return self._query_vec(vec, top_k=top_k, allowed_tiers=allowed_tiers, min_score=0.05)

    def search_by_text(
        self,
        query: str,
        top_k: int = 6,
        allowed_tiers: Optional[Sequence[str]] = None,
        min_score: float = 0.21,
    ) -> List[VisualHit]:
        """Cross-modal Text -> Image/Video Frame search via CLIP shared embedding space."""
        if not self._items:
            return []
        vec = self.embedder.embed_text(query)
        floor = 0.05 if self.offline_mode else min_score
        return self._query_vec(vec, top_k=top_k, allowed_tiers=allowed_tiers, min_score=floor)
