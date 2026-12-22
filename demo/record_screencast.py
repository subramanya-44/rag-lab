"""Genuine continuous live screen recording of RAG-Lab using Chrome + CDP Page.startScreencast.

Records real mouse movements (with a subtle cursor + click ripple), real key-by-key typing,
real live SSE streaming, real Reverse Image Search, inline PDF/video preview, red-team
injection quarantine, Files library, Benchmarks, and Knowledge Graph — zero stitched slides,
zero AI voiceover.

Outputs:
  - demo/rag_lab_screen_recording.mp4  (1280x720 crisp H.264)
  - demo/rag_lab_demo.gif              (optimized README auto-play GIF)
"""

from __future__ import annotations

import base64
import shutil
import subprocess
import time
from pathlib import Path
from typing import List, Tuple

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "demo"
FRAMES_DIR = DEMO_DIR / "sc_frames"
ASSETS = ROOT / "demo_assets"
URL = "http://127.0.0.1:8000"

CURSOR_JS = """
(() => {
  if (window.__rlCursorInstalled) return;
  window.__rlCursorInstalled = true;
  const dot = document.createElement('div');
  dot.id = '__rl_cursor';
  Object.assign(dot.style, {
    position: 'fixed', left: '-40px', top: '-40px', width: '16px', height: '16px',
    borderRadius: '50%', background: 'rgba(0, 113, 227, 0.24)',
    border: '2px solid rgba(0, 113, 227, 0.92)', pointerEvents: 'none',
    transform: 'translate(-50%, -50%)', zIndex: '2147483647',
    transition: 'transform 0.12s ease, opacity 0.2s ease',
  });
  document.documentElement.appendChild(dot);

  window.__rlMoveCursor = (x, y) => {
    dot.style.left = x + 'px';
    dot.style.top = y + 'px';
  };
  window.__rlClickRipple = (x, y) => {
    window.__rlMoveCursor(x, y);
    const rip = document.createElement('div');
    Object.assign(rip.style, {
      position: 'fixed', left: x + 'px', top: y + 'px', width: '14px', height: '14px',
      borderRadius: '50%', border: '2px solid rgba(0, 113, 227, 0.85)',
      pointerEvents: 'none', transform: 'translate(-50%, -50%) scale(1)',
      opacity: '1', zIndex: '2147483646',
      transition: 'transform 0.45s cubic-bezier(0.22,1,0.36,1), opacity 0.45s ease',
    });
    document.documentElement.appendChild(rip);
    requestAnimationFrame(() => {
      rip.style.transform = 'translate(-50%, -50%) scale(3.2)';
      rip.style.opacity = '0';
    });
    setTimeout(() => rip.remove(), 500);
  };
})();
"""


class SmoothMouse:
    def __init__(self, page) -> None:
        self.page = page
        self.x = 640.0
        self.y = 360.0

    def move_to(self, tx: float, ty: float, steps: int = 16, dur_s: float = 0.38) -> None:
        sx, sy = self.x, self.y
        for i in range(1, steps + 1):
            t = i / steps
            # Cubic ease-in-out
            e = t * t * (3 - 2 * t)
            nx = sx + (tx - sx) * e
            ny = sy + (ty - sy) * e
            self.page.mouse.move(nx, ny)
            self.page.evaluate(f"window.__rlMoveCursor && window.__rlMoveCursor({nx:.1f}, {ny:.1f})")
            time.sleep(dur_s / steps)
        self.x, self.y = tx, ty

    def click_selector(self, selector: str, index: int = 0, wait_after_s: float = 0.3) -> None:
        loc = self.page.locator(selector).nth(index)
        loc.scroll_into_view_if_needed()
        box = loc.bounding_box()
        if not box:
            loc.click()
            time.sleep(wait_after_s)
            return
        tx = box["x"] + box["width"] / 2
        ty = box["y"] + box["height"] / 2
        self.move_to(tx, ty)
        self.page.evaluate(f"window.__rlClickRipple && window.__rlClickRipple({tx:.1f}, {ty:.1f})")
        self.page.mouse.click(tx, ty)
        time.sleep(wait_after_s)


def smooth_scroll(page, delta_y: int, steps: int = 10, dur_s: float = 0.45) -> None:
    per = delta_y / steps
    for _ in range(steps):
        page.mouse.wheel(0, per)
        time.sleep(dur_s / steps)


def main() -> None:
    if FRAMES_DIR.exists():
        shutil.rmtree(FRAMES_DIR)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    frames: List[Tuple[float, Path]] = []
    start_ts = time.monotonic()

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 720}, device_scale_factor=1)
        page = context.new_page()
        cdp = context.new_cdp_session(page)

        def on_frame(event) -> None:
            idx = len(frames)
            data = base64.b64decode(event["data"])
            fpath = FRAMES_DIR / f"f_{idx:05d}.jpg"
            fpath.write_bytes(data)
            ts = float(event.get("metadata", {}).get("timestamp") or time.monotonic())
            frames.append((ts, fpath))
            try:
                cdp.send("Page.screencastFrameAck", {"sessionId": event["sessionId"]})
            except Exception:
                pass

        cdp.on("Page.screencastFrame", on_frame)
        page.goto(URL, wait_until="networkidle")
        page.evaluate(CURSOR_JS)
        page.wait_for_timeout(400)

        cdp.send(
            "Page.startScreencast",
            {"format": "jpeg", "quality": 88, "maxWidth": 1280, "maxHeight": 720, "everyNthFrame": 1},
        )
        t0 = time.monotonic()
        mouse = SmoothMouse(page)

        # 1. Calm hero hold
        page.wait_for_timeout(1800)

        # 2. Type natural question live across PDF + Onboarding Doc
        mouse.click_selector("#query-input", wait_after_s=0.2)
        page.type(
            "#query-input",
            "When are mobile beta invites launching and what is the home office budget?",
            delay=28,
        )
        page.wait_for_timeout(300)
        mouse.click_selector("#ask-btn", wait_after_s=0.2)
        page.wait_for_selector("#ans-body ul, #ans-body p", timeout=25000)
        page.wait_for_timeout(2400)

        # 3. Click real PDF source card to preview inline beside answer
        pdf_btn = page.locator("#side-sources-list button.src-card", has_text="q4_product_roadmap").first
        if pdf_btn.count() > 0:
            box = pdf_btn.bounding_box()
            if box:
                mouse.move_to(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
                page.evaluate(f"window.__rlClickRipple({box['x']+box['width']/2:.1f},{box['y']+box['height']/2:.1f})")
            pdf_btn.click()
            page.wait_for_timeout(2600)

        # 4. Back to sources & run Reverse Image Search with whiteboard diagram
        if page.locator("#reader-back-btn").is_visible():
            mouse.click_selector("#reader-back-btn", wait_after_s=0.4)
        mouse.move_to(115, 112, steps=12, dur_s=0.35)
        page.set_input_files("#reverse-img-input", str(ASSETS / "document_search_whiteboard.jpg"))
        page.wait_for_selector("#ans-body .query-img-banner", timeout=30000)
        page.wait_for_timeout(2600)
        smooth_scroll(page, 260, steps=10, dur_s=0.5)
        page.wait_for_timeout(1200)
        smooth_scroll(page, -260, steps=8, dur_s=0.35)

        # 5. Click matching video frame thumbnail from reverse image search!
        vid_card = page.locator("#side-sources-list .vis-card", has_text="launch_recap_clip").first
        if vid_card.count() > 0:
            box = vid_card.bounding_box()
            if box:
                mouse.move_to(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
                page.evaluate(f"window.__rlClickRipple({box['x']+box['width']/2:.1f},{box['y']+box['height']/2:.1f})")
            vid_card.click()
            page.wait_for_timeout(2500)

        # 6. Trigger Red-Team Prompt Injection Quarantine
        mouse.click_selector("#btn-test-injection", wait_after_s=0.2)
        page.wait_for_selector("#side-sources-list .src-card.quarantined", timeout=20000)
        page.wait_for_timeout(2400)

        # 7. Switch to Files tab and click real workspace photo
        mouse.click_selector(".nav-tab[data-view='files']", wait_after_s=0.6)
        page.wait_for_selector("#files-list .file-item", timeout=15000)
        page.wait_for_timeout(700)
        img_item = page.locator("#files-list .file-item", has_text="coffee_workspace_setup").first
        if img_item.count() > 0:
            box = img_item.bounding_box()
            if box:
                mouse.move_to(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
                page.evaluate(f"window.__rlClickRipple({box['x']+box['width']/2:.1f},{box['y']+box['height']/2:.1f})")
            img_item.click()
            page.wait_for_timeout(1900)

        # 8. Switch to Benchmarks -> Results -> scroll gently -> Graph
        mouse.click_selector(".nav-tab[data-view='benchmarks']", wait_after_s=0.6)
        page.wait_for_selector("#bench-table tbody tr", timeout=15000)
        page.wait_for_timeout(1400)
        smooth_scroll(page, 380, steps=12, dur_s=0.6)
        page.wait_for_timeout(1500)
        smooth_scroll(page, -380, steps=8, dur_s=0.35)
        mouse.click_selector(".sub-tab[data-sub='graph']", wait_after_s=0.8)
        page.wait_for_selector("#graph-svg-host svg", timeout=15000)
        page.wait_for_timeout(900)
        hl_chip = page.locator("#graph-focus-chips .f-chip", has_text="HL-2041").first
        if hl_chip.count() > 0:
            mouse.click_selector("#graph-focus-chips .f-chip >> nth=1", wait_after_s=1.8)

        page.wait_for_timeout(800)
        cdp.send("Page.stopScreencast")
        elapsed_real = time.monotonic() - t0
        context.close()
        browser.close()

    print(f"Captured {len(frames)} real screencast frames over {elapsed_real:.1f}s")
    if len(frames) < 10:
        raise RuntimeError("Too few screencast frames captured.")

    # Normalize timestamps into a concat demuxer script with exact frame durations!
    concat_file = FRAMES_DIR / "concat.txt"
    lines: List[str] = []
    # Use monotonic CDP timestamps clamped safely for smooth real-time playback.
    for i in range(len(frames)):
        fpath = frames[i][1]
        if i + 1 < len(frames):
            dt = frames[i + 1][0] - frames[i][0]
            dt = max(0.02, min(1.5, dt))
        else:
            dt = 0.8
        lines.append(f"file '{fpath.name}'")
        lines.append(f"duration {dt:.4f}")
    lines.append(f"file '{frames[-1][1].name}'")
    concat_file.write_text("\n".join(lines), encoding="utf-8")

    out_mp4 = DEMO_DIR / "rag_lab_screen_recording.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(concat_file),
            "-vf", "fps=30,scale=1280:720:flags=lanczos,format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
        capture_output=True,
    )
    print(f"Live screen recording MP4 ready: {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB)")

    # Build a crisp compact GIF preview for the GitHub README (first 24s @ 10fps, 960px wide)
    out_gif = DEMO_DIR / "rag_lab_demo.gif"
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(out_mp4),
            "-t", "26",
            "-vf", "fps=10,scale=900:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
            str(out_gif),
        ],
        check=True,
        capture_output=True,
    )
    print(f"README demo GIF ready: {out_gif} ({out_gif.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
