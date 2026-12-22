# RAG-Lab

**Local-first, multimodal RAG engine, 8-strategy benchmark suite, MCP server, and minimal inspection studio.**

Instead of building another black-box chatbot, **RAG-Lab** implements **8 progressive retrieval architectures (`L1–L8`)** side-by-side on the exact same corpus, measures every technique with **real local benchmarks** (never hardcoded), diagnoses every failure by exact pipeline stage, enforces pre-retrieval RBAC and indirect prompt-injection quarantine, supports **PDF, image (OCR + CLIP reverse image search), audio, and video (keyframe OCR + Whisper timestamps)**, and exposes the whole engine natively to coding agents via **MCP**.

![Python 3.12](https://img.shields.io/badge/Python-3.12-111113?style=flat-square)
![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-0071e3?style=flat-square)
![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20SSE-16a34a?style=flat-square)
![MCP](https://img.shields.io/badge/Protocol-MCP%20Server-7c3aed?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-52525b?style=flat-square)

---

## Live Demo

[![RAG-Lab live screen recording](demo/rag_lab_demo.gif)](https://github.com/subramanya-44/rag-lab/releases/download/v1.0.0/rag_lab_screen_recording.mp4)

> **[▶ Watch / Download Full HD Live Screen Recording (1280×720 MP4, 39s)](https://github.com/subramanya-44/rag-lab/releases/download/v1.0.0/rag_lab_screen_recording.mp4)** · Also in repo at [demo/rag_lab_screen_recording.mp4](demo/rag_lab_screen_recording.mp4) · Release: [v1.0.0](https://github.com/subramanya-44/rag-lab/releases/tag/v1.0.0)

## Screenshots

| Ask + Live Sources & Visual Matches | CLIP Reverse Image Search (Images + Video Frames) |
| :---: | :---: |
| ![Ask view with live citations and visual matches](docs/screenshots/ask_multimodal.png) | ![CLIP reverse image search](docs/screenshots/reverse_image_search.png) |

| Prompt-Injection Red-Team Quarantine | Multimodal Files Library (PDF · Image · Audio · Video) |
| :---: | :---: |
| ![Red-team injection blocked](docs/screenshots/redteam_injection.png) | ![Files library preview](docs/screenshots/files_library.png) |

| Measured L1–L8 Benchmarks | Interactive Knowledge Graph |
| :---: | :---: |
| ![Measured L1-L8 benchmarks](docs/screenshots/benchmarks.png) | ![Interactive Knowledge Graph](docs/screenshots/knowledge_graph.png) |

---

## Measured Benchmark Results (`L1–L8`)

All numbers below are **measured live** by `python evals/benchmark.py` on the 14-file **Helios** corpus (6 Python modules + 8 Markdown docs) across **40 labeled queries** (`exact_keyword`, `semantic_conceptual`, `multi_section`, `unanswerable`) using `BAAI/bge-small-en-v1.5`, code-aware `BM25Okapi`, `cross-encoder/ms-marco-MiniLM-L6-v2`, and a deterministic **NetworkX** Knowledge Graph.

<!-- BENCHMARK_TABLE_START -->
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
<!-- BENCHMARK_TABLE_END -->

> Full per-category breakdown: [evals/results.md](evals/results.md) · Stage-tagged failure log: [evals/failures.md](evals/failures.md)

### What the Real Numbers Taught Us (Key Takeaways)

1. **Failure diagnostics caught a silent AST chunking bug:** Initially skipping module-level assignments placed *between* Python classes dropped `TIER_QUOTAS` (`helios/config.py:36-70`). Fixing that single AST walker bug jumped `L2` from `73.9%` → `80.0%` and `L4` to **`88.9%` Recall@5 (`-57.4%` failures at `15 ms` P95)**.
2. **Always measure a reranker on your own domain:** Off-the-shelf `ms-marco-MiniLM-L6-v2` added `~340 ms` P95 and scored *below* `L4` (`85.6%` vs `88.9%`). It even scored unanswerable `HL-9999` at **`+3.58`** against a real `HL-4088` chunk while scoring paraphrased conceptual hits at `-8.79`—proving a web Cross-Encoder alone is not a safe abstention gate.
3. **Hypothesis-driven ablation produced `L7` & `L8`:**
   - **`L7: Pareto CRAG` (no web reranker)** hit **`#1` MRR@5 (`0.857`)**, tied `#1` **Recall@10 (`93.3%`)**, kept **`100%` abstention / `0%` false refusals**, and ran **~11× faster** than `L6`.
   - **`L8: Deterministic GraphRAG + CRAG`** fused 1–2 hop NetworkX Personalized PageRank with `L4`, achieving **`86.1%` Recall@5** (beating L5/L6/L7), **`100%` abstention / `0%` false refusals**, **`-25%` fewer prompt tokens than L4**, and **`16 / 18 ms` P50/P95 latency**.

---

## Architecture

```mermaid
flowchart LR
    A["Files (PDF / DOCX / Image / Audio / Video / Code / MD)"] --> B["Multimodal Extractor\npypdf · python-docx · Tesseract OCR · ffmpeg · faster-whisper"]
    B --> C["AST + Header Chunker\n& Contextualizer"]
    C --> D["Qdrant (384-d BGE)\n+ Code-Aware BM25"]
    C --> E["NetworkX Knowledge Graph\n(entities, symbols, refs)"]
    A --> F["CLIP ViT-B/32\n(512-d Qdrant Visual Index)"]

    Q["Query (Text or Image)"] --> G["RBAC Pre-Filter\n(Public / Eng / Security)"]
    G --> D
    G --> E
    G --> F

    D & E --> H["L1–L8 Fusion & CRAG Grader\n(Weighted RRF + Entity Gate)"]
    H --> I["Prompt-Injection Guard\n& Token-Budget Packer"]
    I --> J["Local Generator (MLX / Ollama / llama-server / Extractive)\n+ SSE Stream + Citation Verifier"]
    J --> K["Studio UI · FastAPI · MCP Server"]
```

---

## Features

| Category | What's Built |
| :--- | :--- |
| **8 Retrieval Pipelines (`L1–L8`)** | Fixed Dense → Parent-Child AST/Header → Hybrid Dense+BM25 RRF (`k=60`) → Anthropic Contextual Hybrid → Cross-Encoder Rerank → Adaptive CRAG + HyDE → Pareto CRAG → Deterministic GraphRAG + CRAG |
| **Multimodal Ingestion & Search** | **PDF** (page-by-page), **DOCX**, **Images** (Tesseract OCR + **CLIP reverse image search**), **Audio** (`ffprobe` + local `faster-whisper`), **Video** (`ffmpeg` keyframe thumbnails + OCR + Whisper + **seekable timestamp playback**), **Code & Docs** |
| **Production Security** | Pre-retrieval **RBAC filtering** (`Public` / `Eng` / `Security`) inside Qdrant, BM25, and Graph **before** ranking + **indirect prompt-injection quarantine** with live Red-Team demos |
| **Deterministic Knowledge Graph** | Zero-LLM `NetworkX` extractor (`105+` nodes, `308+` edges on Helios) powering `L8` 1–2 hop Personalized PageRank and an interactive radial SVG Graph explorer |
| **Incremental Indexing** | SHA-256 content-hash tracking upserts only new/edited files without re-embedding the corpus (`Edit & Save` directly in `Files` tab) |
| **MCP Server (`rag-lab-mcp`)** | Stdio Model Context Protocol server (`mcp 2.x` `MCPServer` + `1.x` `FastMCP`) exposing `search_corpus`, `ask_grounded`, and `graph_neighbors` to Cursor / Claude Desktop |
| **Live SSE Streaming** | `POST /api/ask/stream` emits live `stage`, `token`, and `verified` events with verified `[file:line_start-line_end]` inline citations |
| **Minimal Studio UI** | Zero-build Apple-inspired light/dark UI across **Ask** (live pinned `Sources` reader + Markdown rendering + reverse image camera/paste), **Files** (drag-and-drop multimodal library + live editor), and **Benchmarks** (`Results`, `Compare`, `Graph`) |
| **Eval Suite & CI Gate** | Immutable span-based 40-query golden dataset, `evals/failures.md` stage diagnostics, timestamped run history (`evals/history/`), and GitHub Actions CI gate (`--compare-baseline` exits `1` on `> 2%` Recall@5/MRR@5 drop) |

---

## Quick Start

```bash
# 1. Clone and install (Python 3.11–3.13, Apple Silicon or CPU)
git clone https://github.com/subramanya-44/rag-lab.git
cd rag-lab
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Run the 100% offline test suite
.venv/bin/pytest -v

# 3. Run the live L1–L8 benchmark & update this README
.venv/bin/python evals/benchmark.py --update-readme

# 4. Run the CI regression gate check
.venv/bin/python evals/benchmark.py --compare-baseline

# 5. Launch the Studio UI & FastAPI server
.venv/bin/rag-lab-api
# Open http://127.0.0.1:8000
```

### Connect to Cursor / Claude Desktop (MCP)

```json
{
  "mcpServers": {
    "rag-lab": {
      "command": "/ABSOLUTE/PATH/TO/rag-lab/.venv/bin/rag-lab-mcp"
    }
  }
}
```

### Optional Local Backends

- **Apple Silicon MLX:** `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (auto-enabled in the UI dropdown when `mlx-lm` and the model are cached locally)
- **Ollama:** `OLLAMA_URL=http://localhost:11434`
- **llama-server:** `LLAMA_SERVER_URL=http://localhost:8080`
- **Qdrant Docker:** `QDRANT_URL=http://localhost:6333`

---

## Repository Structure

```text
rag-lab/
├── corpus/                 # 14-file Helios benchmark corpus + persistent uploads/
├── demo/                   # Live screen recording MP4, README GIF & recorder scripts
├── demo_assets/            # Realistic sample PDF, MD, photos, voice memo & video
├── rag/
│   ├── models.py           # Dataclasses, StrategyName enum, plain-English metadata
│   ├── chunkers.py         # Fixed, Python AST, Markdown Header, Parent-Child, Contextualizer
│   ├── store.py            # Qdrant (:memory:/Docker), code-aware BM25, BGE & Cross-Encoder
│   ├── visual_store.py     # CLIP ViT-B/32 512-d Qdrant index for reverse image & video frames
│   ├── multimodal.py       # PDF, DOCX, Tesseract OCR, ffmpeg keyframes & faster-whisper STT
│   ├── graph.py            # Deterministic NetworkX Knowledge Graph + Personalized PageRank
│   ├── retrievers.py       # L1–L8 progressive strategies + weighted RRF + incremental sync
│   ├── grader.py           # CRAG relevance grader + strict entity/domain verification
│   ├── security.py         # RBAC document tiers + indirect prompt-injection quarantine
│   ├── packer.py           # Token-budget packer + overlapping line-range deduplicator
│   ├── generator.py        # MLX / Ollama / llama-server / extractive + citation verifier
│   ├── mcp_server.py       # Stdio MCP server for Cursor & Claude Desktop
│   ├── api.py              # FastAPI REST + SSE streaming + multimodal upload/media server
│   └── static/             # Zero-build Apple-minimal Studio UI (HTML / CSS / JS)
├── evals/
│   ├── golden_dataset.json # 40 labeled queries across 4 categories
│   ├── metrics.py          # Recall@K, MRR@K, NDCG@K, failure reduction & stage tagging
│   ├── benchmark.py        # Head-to-head CLI runner, run history & CI regression gate
│   ├── results.md          # Latest measured benchmark report
│   └── failures.md         # Per-query failure stage diagnostics
├── tests/                  # 100% offline pytest suite
└── .github/workflows/      # CI test + benchmark gate workflow
```

## License

[MIT](LICENSE)
