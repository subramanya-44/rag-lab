"""Records a sharp 1280x720 narrated product demo video of RAG-Lab using Chrome + Playwright + ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import List, Tuple

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "demo"
SHOTS_DIR = DEMO_DIR / "shots"
ASSETS = ROOT / "demo_assets"
URL = "http://127.0.0.1:8000"


def make_scene_audio(text: str, out_m4a: Path) -> float:
    aiff = out_m4a.with_suffix(".aiff")
    subprocess.run(["say", "-v", "Samantha", "-r", "178", "-o", str(aiff), text], check=True)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(aiff), "-c:a", "aac", "-b:a", "128k", str(out_m4a)],
        check=True,
        capture_output=True,
    )
    aiff.unlink(missing_ok=True)
    dur_str = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(out_m4a),
        ],
        text=True,
    ).strip()
    return float(dur_str)


def main() -> None:
    if SHOTS_DIR.exists():
        shutil.rmtree(SHOTS_DIR)
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)

    scenes: List[Tuple[str, str]] = [
        ("01_hero", "Meet RAG-Lab. A calm, local-first search engine for PDFs, images, audio, video, code, and docs."),
        ("02_answer", "Ask a natural question across your roadmap PDF and onboarding notes. Every answer streams live with clean Markdown and verified citations."),
        ("03_inline_pdf", "Click any source on the right to preview the exact PDF page or highlighted file directly beside the answer."),
        ("04_visual_text", "Search for a whiteboard diagram, and CLIP automatically surfaces matching photos and exact video timestamps."),
        ("05_video_seek", "Click a video match to open the player jumped straight to that frame."),
        ("06_reverse_img", "Paste any screenshot or click the camera icon for true reverse image search combining CLIP similarity and OCR."),
        ("07_injection", "Security is built in. Malicious prompt injections are quarantined automatically before reaching the model."),
        ("08_files_img", "Browse every uploaded PDF, photo, audio memo, video, and doc inside the minimal Files library."),
        ("09_benchmarks", "Compare all eight retrieval architectures head-to-head with real measured benchmarks and zero hardcoded numbers."),
        ("10_graph", "And inspect how entities, people, and documents connect across files in the interactive Knowledge Graph."),
    ]

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 720}, device_scale_factor=2)
        page = context.new_page()

        def shot(name: str) -> Path:
            out = SHOTS_DIR / f"{name}.png"
            page.screenshot(path=str(out), full_page=False)
            print("Captured", out.name)
            return out

        # 01: Calm Hero
        page.goto(URL, wait_until="networkidle")
        page.wait_for_timeout(600)
        shot("01_hero")

        # 02: Natural question across Q4 PDF + onboarding doc
        page.fill("#query-input", "When are mobile beta invites launching and what is the home office budget?")
        page.click("#ask-btn")
        page.wait_for_selector("#ans-body ul, #ans-body p", timeout=25000)
        page.wait_for_timeout(1200)
        shot("02_answer")

        # 03: Click PDF source inline beside answer
        pdf_src = page.locator("#side-sources-list button.src-card", has_text="roadmap").first
        if pdf_src.count() > 0:
            pdf_src.click()
        else:
            page.locator("#side-sources-list button.src-card").first.click()
        page.wait_for_timeout(1500)
        shot("03_inline_pdf")

        # 04: Text -> Image / Video frame search
        page.click("#reader-back-btn")
        page.fill("#query-input", "whiteboard diagram document search flow")
        page.click("#ask-btn")
        page.wait_for_selector("#side-sources-list .vis-card, #ans-body ul, #ans-body p", timeout=30000)
        page.wait_for_timeout(1500)
        shot("04_visual_text")

        # 05: Click video frame match (seekable video preview)
        vid_card = page.locator("#side-sources-list .vis-card", has_text="launch_recap_clip").first
        if vid_card.count() > 0:
            vid_card.click()
            page.wait_for_timeout(1600)
        elif page.locator("#side-sources-list .vis-card").count() > 0:
            page.locator("#side-sources-list .vis-card").first.click()
            page.wait_for_timeout(1600)
        shot("05_video_seek")

        # 06: True Reverse Image Search
        page.set_input_files("#reverse-img-input", str(ASSETS / "document_search_whiteboard.jpg"))
        page.wait_for_selector("#ans-body .query-img-banner", timeout=30000)
        page.wait_for_timeout(1200)
        shot("06_reverse_img")

        # 07: Red-team Prompt Injection Quarantine
        page.click("#btn-test-injection")
        page.wait_for_selector("#side-sources-list .src-card.quarantined", timeout=20000)
        page.wait_for_timeout(1200)
        shot("07_injection")

        # 08: Files library with gorgeous real photo
        page.click(".nav-tab[data-view='files']")
        page.wait_for_selector("#files-list .file-item", timeout=15000)
        img_item = page.locator("#files-list .file-item", has_text="coffee_workspace_setup").first
        if img_item.count() > 0:
            img_item.click()
        page.wait_for_timeout(1000)
        shot("08_files_img")

        # 09: Benchmarks Results
        page.click(".nav-tab[data-view='benchmarks']")
        page.wait_for_selector("#bench-table tbody tr", timeout=15000)
        page.wait_for_timeout(800)
        shot("09_benchmarks")

        # 10: Knowledge Graph
        page.click(".sub-tab[data-sub='graph']")
        page.wait_for_selector("#graph-svg-host svg", timeout=15000)
        page.wait_for_timeout(800)
        shot("10_graph")

        context.close()
        browser.close()

    # Build per-scene HD video segments synced precisely to narration audio.
    seg_paths: List[Path] = []
    for name, narration in scenes:
        png = SHOTS_DIR / f"{name}.png"
        m4a = SHOTS_DIR / f"{name}.m4a"
        seg = SHOTS_DIR / f"{name}.mp4"
        dur = make_scene_audio(narration, m4a) + 0.55
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-loop", "1", "-t", f"{dur:.2f}", "-i", str(png),
                "-i", str(m4a),
                "-vf", "scale=1280:720:flags=lanczos,format=yuv420p",
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-r", "30",
                "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
                "-af", "apad=pad_dur=0.55",
                "-shortest",
                str(seg),
            ],
            check=True,
            capture_output=True,
        )
        seg_paths.append(seg)
        print(f"Segment {name}: {dur:.1f}s")

    concat_list = SHOTS_DIR / "concat.txt"
    concat_list.write_text("\n".join(f"file '{p.name}'" for p in seg_paths), encoding="utf-8")
    final_mp4 = DEMO_DIR / "rag_lab_demo.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(final_mp4),
        ],
        check=True,
        capture_output=True,
    )
    print(f"\nDONE -> {final_mp4} ({final_mp4.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
