"""Multimodal file ingestion pipeline: PDF, DOCX, Image, Audio, Video, Code & Text.

Runs 100% locally on Apple Silicon using installed tools:
  - PDF: pypdf page-by-page (with `pdftotext` fallback)
  - DOCX: python-docx (paragraphs + tables)
  - Image: Pillow metadata + `tesseract` OCR (screenshot/photo text search)
  - Audio: `ffprobe` metadata/tags + optional local Whisper transcription
  - Video: `ffprobe` metadata + `ffmpeg` keyframe sampling + `tesseract` frame OCR
           + optional local Whisper audio transcription
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TEXT_EXTENSIONS = frozenset(
    {
        ".py", ".md", ".markdown", ".txt", ".json", ".csv", ".yaml", ".yml",
        ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".c", ".cpp",
        ".h", ".sql", ".sh", ".toml", ".ini", ".html", ".css",
    }
)
PDF_EXTENSIONS = frozenset({".pdf"})
DOCX_EXTENSIONS = frozenset({".docx"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff"})
AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"})

SUPPORTED_EXTENSIONS = (
    TEXT_EXTENSIONS
    | PDF_EXTENSIONS
    | DOCX_EXTENSIONS
    | IMAGE_EXTENSIONS
    | AUDIO_EXTENSIONS
    | VIDEO_EXTENSIONS
)


def classify_media_kind(file_path: str | Path) -> str:
    """Map any filename to a simple human-friendly kind label."""
    ext = Path(file_path).suffix.lower()
    if ext in PDF_EXTENSIONS:
        return "pdf"
    if ext in DOCX_EXTENSIONS:
        return "doc"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".c", ".cpp", ".h", ".sql", ".sh", ".html", ".css"}:
        return "code"
    if ext in {".md", ".markdown", ".txt"}:
        return "doc"
    return "data"


def _fmt_ts(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    m, s = divmod(total, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _run_tesseract(image_path: Path) -> str:
    if not shutil.which("tesseract"):
        return ""
    try:
        proc = subprocess.run(
            ["tesseract", str(image_path), "stdout", "--psm", "3"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except Exception:
        return ""


def _ffprobe_metadata(media_path: Path) -> Dict[str, object]:
    if not shutil.which("ffprobe"):
        return {}
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v", "quiet",
                "-print_format", "json",
                "-show_format",
                "-show_streams",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except Exception:
        pass
    return {}


def _extract_audio_wav(video_or_audio: Path, out_wav: Path) -> bool:
    """Use ffmpeg to convert any video/audio file into 16 kHz mono WAV for fast Whisper STT."""
    if not shutil.which("ffmpeg"):
        return False
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(video_or_audio),
                "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(out_wav),
            ],
            capture_output=True,
            timeout=60,
        )
        return proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 100
    except Exception:
        return False


def _try_local_whisper(media_path: Path) -> Tuple[str, str]:
    """Transcribe speech to timestamped [MM:SS] lines using faster-whisper (cached locally) or mlx-whisper."""
    with tempfile.TemporaryDirectory(prefix="raglab_stt_") as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        target = wav_path if _extract_audio_wav(media_path, wav_path) else media_path

        # 1. faster-whisper (installed in .venv; int8 CPU, ~75 MB tiny model)
        try:
            from faster_whisper import WhisperModel  # type: ignore

            model = WhisperModel("tiny", device="cpu", compute_type="int8")
            segments, _ = model.transcribe(str(target), vad_filter=True)
            lines = [
                f"- [{_fmt_ts(seg.start)}-{_fmt_ts(seg.end)}] {seg.text.strip()}"
                for seg in segments
                if seg.text.strip()
            ]
            if lines:
                return "\n".join(lines), "faster-whisper"
        except Exception:
            pass

        # 2. Apple Silicon mlx-whisper (if installed)
        try:
            import mlx_whisper  # type: ignore

            res = mlx_whisper.transcribe(str(target))
            text = (res.get("text") or "").strip()
            if text:
                return text, "mlx-whisper"
        except Exception:
            pass

        # 3. openai-whisper fallback
        try:
            import whisper  # type: ignore

            model = whisper.load_model("tiny")
            res = model.transcribe(str(target))
            text = (res.get("text") or "").strip()
            if text:
                return text, "whisper"
        except Exception:
            pass

    return "", "none"


def extract_pdf(file_path: Path) -> Tuple[str, Dict[str, object]]:
    """Extract PDF page-by-page with Markdown page anchors so citations identify exact pages."""
    pages: List[str] = []
    page_count = 0
    method = "pypdf"

    try:
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        page_count = len(reader.pages)
        for idx, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(f"## Page {idx}\n\n{txt}")
    except Exception:
        pages = []

    if not pages and shutil.which("pdftotext"):
        method = "pdftotext"
        try:
            proc = subprocess.run(
                ["pdftotext", "-layout", str(file_path), "-"],
                capture_output=True,
                text=True,
                timeout=25,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                raw_pages = [p.strip() for p in proc.stdout.split("\x0c") if p.strip()]
                page_count = max(page_count, len(raw_pages))
                for idx, txt in enumerate(raw_pages, start=1):
                    pages.append(f"## Page {idx}\n\n{txt}")
        except Exception:
            pass

    if not pages:
        header = f"# PDF Document: {file_path.name}\n\n(No embedded text found; scanned PDF with {page_count or 'unknown'} page(s).)"
        return header, {"kind": "pdf", "pages": page_count, "method": "metadata_only"}

    body = f"# PDF Document: {file_path.name}\n\n" + "\n\n".join(pages)
    return body, {"kind": "pdf", "pages": page_count, "method": method}


def extract_docx(file_path: Path) -> Tuple[str, Dict[str, object]]:
    """Extract paragraphs and tables from a Word .docx file."""
    from docx import Document

    doc = Document(str(file_path))
    blocks: List[str] = [f"# Document: {file_path.name}"]
    for p in doc.paragraphs:
        txt = p.text.strip()
        if not txt:
            continue
        style = (p.style.name if p.style else "").lower()
        if "heading 1" in style:
            blocks.append(f"## {txt}")
        elif "heading 2" in style:
            blocks.append(f"### {txt}")
        else:
            blocks.append(txt)
    for tbl in doc.tables:
        for row in tbl.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                blocks.append("| " + " | ".join(cells) + " |")
    return "\n\n".join(blocks), {"kind": "doc", "method": "python-docx", "paragraphs": len(doc.paragraphs)}


def extract_image(file_path: Path) -> Tuple[str, Dict[str, object]]:
    """Extract image metadata via Pillow and all visible text via Tesseract OCR."""
    dims = ""
    img_fmt = file_path.suffix.lstrip(".").upper()
    mode = ""
    try:
        from PIL import Image

        with Image.open(file_path) as img:
            dims = f"{img.width}x{img.height}"
            img_fmt = img.format or img_fmt
            mode = img.mode
    except Exception:
        pass

    ocr_text = _run_tesseract(file_path)
    lines = [
        f"# Image: {file_path.name}",
        "",
        f"- **Format:** {img_fmt}",
        f"- **Dimensions:** {dims or 'unknown'}",
        f"- **Color mode:** {mode or 'unknown'}",
        f"- **Size:** {file_path.stat().st_size:,} bytes",
    ]
    if ocr_text:
        lines.extend(["", "## Extracted Text (OCR)", "", ocr_text])
    else:
        lines.extend(["", "## Extracted Text (OCR)", "", "No legible text detected in this image. Filename and metadata remain searchable."])

    return "\n".join(lines), {
        "kind": "image",
        "dimensions": dims,
        "format": img_fmt,
        "ocr_chars": len(ocr_text),
        "method": "tesseract" if ocr_text else "metadata",
    }


def extract_audio(file_path: Path) -> Tuple[str, Dict[str, object]]:
    """Extract audio stream metadata, tags, and optional local Whisper transcript."""
    info = _ffprobe_metadata(file_path)
    fmt = info.get("format", {}) if isinstance(info, dict) else {}
    tags = fmt.get("tags", {}) if isinstance(fmt, dict) else {}
    duration = float(fmt.get("duration", 0.0) or 0.0) if isinstance(fmt, dict) else 0.0
    streams = info.get("streams", []) if isinstance(info, dict) else []
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), {}) if isinstance(streams, list) else {}

    transcript, whisper_backend = _try_local_whisper(file_path)
    lines = [
        f"# Audio: {file_path.name}",
        "",
        f"- **Duration:** {_fmt_ts(duration)}" if duration else "- **Duration:** unknown",
        f"- **Codec:** {audio_stream.get('codec_name', 'unknown')}",
        f"- **Sample rate:** {audio_stream.get('sample_rate', 'unknown')} Hz",
        f"- **Channels:** {audio_stream.get('channels', 'unknown')}",
    ]
    if isinstance(tags, dict):
        for k, v in tags.items():
            if v and len(str(v)) < 200:
                lines.append(f"- **{k}:** {v}")

    if transcript:
        lines.extend(["", f"## Transcript ({whisper_backend})", "", transcript])
    else:
        lines.extend([
            "",
            "## Transcript",
            "",
            "Audio file indexed with stream metadata and tags. Install `mlx-whisper` or `faster-whisper` to enable automatic speech-to-text transcription.",
        ])

    return "\n".join(lines), {
        "kind": "audio",
        "duration_s": round(duration, 1),
        "duration_label": _fmt_ts(duration) if duration else "",
        "transcribed": bool(transcript),
        "method": whisper_backend if transcript else "ffprobe",
    }


def extract_video(
    file_path: Path,
    max_frames: int = 8,
    frames_out_dir: Optional[Path] = None,
) -> Tuple[str, Dict[str, object]]:
    """Extract video metadata, persistent keyframe JPEGs, OCR on-screen text, and Whisper speech transcript."""
    info = _ffprobe_metadata(file_path)
    fmt = info.get("format", {}) if isinstance(info, dict) else {}
    tags = fmt.get("tags", {}) if isinstance(fmt, dict) else {}
    duration = float(fmt.get("duration", 0.0) or 0.0) if isinstance(fmt, dict) else 0.0
    streams = info.get("streams", []) if isinstance(info, dict) else []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {}) if isinstance(streams, list) else {}
    resolution = f"{v_stream.get('width', '?')}x{v_stream.get('height', '?')}" if v_stream else "unknown"

    lines = [
        f"# Video: {file_path.name}",
        "",
        f"- **Duration:** {_fmt_ts(duration)}" if duration else "- **Duration:** unknown",
        f"- **Resolution:** {resolution}",
        f"- **Codec:** {v_stream.get('codec_name', 'unknown')}",
    ]
    if isinstance(tags, dict):
        for k, v in tags.items():
            if v and len(str(v)) < 200:
                lines.append(f"- **{k}:** {v}")

    frame_texts: List[str] = []
    saved_frames: List[Dict[str, object]] = []
    if shutil.which("ffmpeg") and duration > 0:
        step = max(1.0, duration / max_frames)
        tmp_ctx = tempfile.TemporaryDirectory(prefix="raglab_frames_") if frames_out_dir is None else None
        work_dir = frames_out_dir if frames_out_dir is not None else Path(tmp_ctx.name)
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            for i in range(max_frames):
                ts = min(max(0.0, duration - 0.3), i * step + 0.2)
                frame_name = f"{file_path.name}__f{i:02d}_{int(round(ts))}s.jpg"
                out_img = work_dir / frame_name
                try:
                    proc = subprocess.run(
                        [
                            "ffmpeg", "-y", "-ss", f"{ts:.2f}",
                            "-i", str(file_path),
                            "-frames:v", "1",
                            "-q:v", "4",
                            str(out_img),
                        ],
                        capture_output=True,
                        timeout=15,
                    )
                    if proc.returncode == 0 and out_img.exists():
                        if frames_out_dir is not None:
                            saved_frames.append(
                                {
                                    "path": str(out_img),
                                    "name": frame_name,
                                    "timestamp_s": round(ts, 1),
                                    "timestamp_label": _fmt_ts(ts),
                                }
                            )
                        txt = _run_tesseract(out_img)
                        if txt and len(txt) >= 4:
                            frame_texts.append(f"### Frame [{_fmt_ts(ts)}]\n{txt}")
                except Exception:
                    continue
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    if frame_texts:
        lines.extend(["", "## On-Screen Text (Keyframe OCR)", "", *frame_texts])

    transcript, whisper_backend = _try_local_whisper(file_path)
    if transcript:
        lines.extend(["", f"## Audio Transcript ({whisper_backend})", "", transcript])
    elif not frame_texts:
        lines.extend([
            "",
            "## Notes",
            "",
            "Video indexed with stream metadata and keyframes for visual search.",
        ])

    return "\n".join(lines), {
        "kind": "video",
        "duration_s": round(duration, 1),
        "duration_label": _fmt_ts(duration) if duration else "",
        "resolution": resolution,
        "frames_saved": saved_frames,
        "frames_ocr": len(frame_texts),
        "transcribed": bool(transcript),
        "method": "+".join(
            p for p in [
                "ffmpeg+clip" if saved_frames else ("ffmpeg+ocr" if frame_texts else "ffprobe"),
                whisper_backend if transcript else "",
            ] if p
        ),
    }


def extract_any_file(file_path: Path, frames_out_dir: Optional[Path] = None) -> Tuple[str, Dict[str, object]]:
    """Extract searchable text + metadata (+ persistent video frames) from any supported file type."""
    ext = file_path.suffix.lower()
    if ext in PDF_EXTENSIONS:
        return extract_pdf(file_path)
    if ext in DOCX_EXTENSIONS:
        return extract_docx(file_path)
    if ext in IMAGE_EXTENSIONS:
        return extract_image(file_path)
    if ext in AUDIO_EXTENSIONS:
        return extract_audio(file_path)
    if ext in VIDEO_EXTENSIONS:
        return extract_video(file_path, frames_out_dir=frames_out_dir)
    text = file_path.read_text(encoding="utf-8", errors="replace")
    return text, {"kind": classify_media_kind(file_path), "method": "utf8"}
