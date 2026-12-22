(() => {
  const state = {
    strategies: [],
    selectedStrategy: "graph_hybrid",
    role: "security",
    generatorBackend: "extractive",
    samples: [],
    files: [],
    fileFilter: "all",
    activeFile: null,
    activeFileData: null,
    benchmark: null,
    compareSelected: new Set(["naive", "hybrid_rrf", "contextual_hybrid", "graph_hybrid"]),
    graphData: null,
    graphFocus: "",
    currentReader: null,
    lastResult: null,
  };

  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  let toastTimer = null;
  function toast(msg) {
    const el = $("#toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 4000);
  }

  function splitLines(text) {
    return (text || "").replace(/\r?\n$/, "").split("\n");
  }

  function kindLabel(kind) {
    return ({ pdf: "PDF", image: "IMG", audio: "AUD", video: "VID", code: "CODE", doc: "DOC", data: "DATA" })[kind] || "FILE";
  }

  function highlightTerms(text, query) {
    let html = esc(text);
    const stop = new Set(["the", "and", "for", "with", "what", "how", "why", "does", "when", "which", "from", "are", "that"]);
    const terms = Array.from(new Set(((query || "").toLowerCase().match(/[a-z0-9][a-z0-9_.\-]{2,}/g) || []).filter((t) => !stop.has(t)))).slice(0, 8);
    terms.forEach((t) => {
      const safe = t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      html = html.replace(new RegExp(`\\b(${safe})\\b`, "gi"), "<mark>$1</mark>");
    });
    return html;
  }

  function renderInlineMd(raw) {
    let html = esc(raw);
    // Inline code (`foo`) — protect before bold/italic transforms.
    const codeSlots = [];
    html = html.replace(/`([^`]+)`/g, (_, code) => {
      const key = `\u0000CODE${codeSlots.length}\u0000`;
      codeSlots.push(`<code class="ans-code">${code}</code>`);
      return key;
    });
    // Bold (**text**) & italic (*text*)
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s.,;:!?)]|$)/g, "$1<em>$2</em>");
    // Citations [file:line-line]
    html = html.replace(/\[([A-Za-z0-9_./\-]+):(\d+)-(\d+)\]/g, (_, f, s, e) => {
      const short = f.split("/").pop();
      return `<button type="button" class="cite-pill" data-file="${f}" data-start="${s}" data-end="${e}" title="${f}:${s}-${e}">${short}:${s}</button>`;
    });
    // Timestamp pills [MM:SS] or [MM:SS-MM:SS]
    html = html.replace(/\[(\d{2}:\d{2})(?:-\d{2}:\d{2})?\]/g, (full, mmss) => {
      const [m, s] = mmss.split(":").map(Number);
      return `<span class="ans-ts" data-seek="${m * 60 + s}">${full}</span>`;
    });
    codeSlots.forEach((snippet, i) => {
      html = html.replace(`\u0000CODE${i}\u0000`, snippet);
    });
    return html;
  }

  function renderPrettyAnswer(text) {
    if (!text) return "";
    const lines = String(text).replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let inList = null; // "ul" | "ol" | null
    let inCode = false;
    let codeBuf = [];

    const closeList = () => {
      if (inList) {
        out.push(`</${inList}>`);
        inList = null;
      }
    };

    for (const rawLine of lines) {
      const trimmed = rawLine.trim();

      if (trimmed.startsWith("```")) {
        closeList();
        if (inCode) {
          out.push(`<pre class="ans-pre"><code>${esc(codeBuf.join("\n"))}</code></pre>`);
          codeBuf = [];
          inCode = false;
        } else {
          inCode = true;
        }
        continue;
      }
      if (inCode) {
        codeBuf.push(rawLine);
        continue;
      }
      if (!trimmed) {
        closeList();
        continue;
      }

      // Skip markdown table divider lines cleanly.
      if (/^\|[\s:\-|]+\|$/.test(trimmed)) continue;

      // Table row -> crisp bullet item instead of raw pipes.
      if (trimmed.startsWith("|") && trimmed.endsWith("|")) {
        const cells = trimmed.slice(1, -1).split("|").map((c) => c.trim()).filter(Boolean);
        if (cells.length) {
          if (inList !== "ul") { closeList(); out.push(`<ul class="ans-list">`); inList = "ul"; }
          out.push(`<li>${renderInlineMd(cells.join(" · "))}</li>`);
        }
        continue;
      }

      // Headings
      const hm = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (hm) {
        closeList();
        out.push(`<h3 class="ans-h">${renderInlineMd(hm[2])}</h3>`);
        continue;
      }

      // Bullet lists (- or *)
      const bm = trimmed.match(/^[-*•]\s+(.+)$/);
      if (bm) {
        if (inList !== "ul") { closeList(); out.push(`<ul class="ans-list">`); inList = "ul"; }
        out.push(`<li>${renderInlineMd(bm[1])}</li>`);
        continue;
      }

      // Numbered lists (1. ...)
      const nm = trimmed.match(/^\d+[.)]\s+(.+)$/);
      if (nm) {
        if (inList !== "ol") { closeList(); out.push(`<ol class="ans-list">`); inList = "ol"; }
        out.push(`<li>${renderInlineMd(nm[1])}</li>`);
        continue;
      }

      closeList();
      // Give the lead-in sentence ("Based on...") a quiet subtle style.
      if (/^based on the indexed/i.test(trimmed)) {
        out.push(`<p class="ans-lead">${renderInlineMd(trimmed)}</p>`);
      } else {
        out.push(`<p class="ans-p">${renderInlineMd(trimmed)}</p>`);
      }
    }
    closeList();
    if (inCode && codeBuf.length) {
      out.push(`<pre class="ans-pre"><code>${esc(codeBuf.join("\n"))}</code></pre>`);
    }
    return out.join("");
  }

  function renderCodeLines(text, ls = 0, le = 0) {
    return splitLines(text)
      .map((line, i) => {
        const ln = i + 1;
        const hl = ln >= ls && ln <= le;
        return `<div class="code-line ${hl ? "hl" : ""}"><span class="line-num">${ln}</span><span>${esc(line)}</span></div>`;
      })
      .join("");
  }

  // ---------- Rich Multimodal Preview (with Video Timestamp Seek) ----------
  async function renderRichPreview(container, filePath, ls = 0, le = 0, seekSeconds = null) {
    container.innerHTML = `<div style="padding:16px" class="muted">Loading…</div>`;
    try {
      const res = await fetch(`/api/corpus/${encodeURIComponent(filePath)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const d = await res.json();
      const kind = d.media_kind || "doc";
      const url = d.media_url;

      if (kind === "image" && url) {
        container.innerHTML = `<img src="${url}" class="media-img" alt="${esc(filePath)}" /><div class="extracted-pretty">${renderPrettyAnswer(d.content)}</div>`;
      } else if (kind === "video" && url) {
        container.innerHTML = `<video src="${url}" controls class="media-video"></video><div class="extracted-pretty">${renderPrettyAnswer(d.content)}</div>`;
        const vid = container.querySelector("video");
        if (vid && seekSeconds != null && Number.isFinite(seekSeconds)) {
          vid.addEventListener("loadedmetadata", () => {
            vid.currentTime = seekSeconds;
            vid.play().catch(() => {});
          }, { once: true });
        }
        container.querySelectorAll("[data-seek]").forEach((btn) => {
          btn.addEventListener("click", () => {
            if (vid) {
              vid.currentTime = Number(btn.dataset.seek);
              vid.play().catch(() => {});
            }
          });
        });
      } else if (kind === "audio" && url) {
        container.innerHTML = `<audio src="${url}" controls class="media-audio"></audio><div class="extracted-pretty">${renderPrettyAnswer(d.content)}</div>`;
        const aud = container.querySelector("audio");
        container.querySelectorAll("[data-seek]").forEach((btn) => {
          btn.addEventListener("click", () => {
            if (aud) {
              aud.currentTime = Number(btn.dataset.seek);
              aud.play().catch(() => {});
            }
          });
        });
      } else if (kind === "pdf" && url) {
        container.innerHTML = `<iframe src="${url}" class="media-frame" title="${esc(filePath)}"></iframe><details class="glossary" style="margin-top:10px"><summary>Extracted text</summary><div class="extracted-pretty">${renderPrettyAnswer(d.content)}</div></details>`;
      } else {
        container.innerHTML = renderCodeLines(d.content, ls, le);
        const firstHl = container.querySelector(".code-line.hl");
        if (firstHl) firstHl.scrollIntoView({ block: "center" });
      }
      return d;
    } catch (err) {
      container.innerHTML = `<div style="padding:16px;color:var(--red)">${esc(err.message)}</div>`;
      return null;
    }
  }

  function linkifyTimestamps(text) {
    return esc(text).replace(/\[(\d{2}):(\d{2})(?:-\d{2}:\d{2})?\]/g, (full, mm, ss) => {
      const secs = Number(mm) * 60 + Number(ss);
      return `<button type="button" class="cite-pill" data-seek="${secs}" title="Jump to ${mm}:${ss}">${full}</button>`;
    });
  }

  async function openDrawer(filePath, ls = 0, le = 0, seekSeconds = null) {
    $("#drawer-backdrop").classList.remove("hidden");
    $("#source-drawer").classList.remove("hidden");
    $("#drawer-title").textContent = seekSeconds != null ? `${filePath} @ ${fmtTime(seekSeconds)}` : (ls ? `${filePath}:${ls}-${le}` : filePath);
    await renderRichPreview($("#drawer-body"), filePath, ls, le, seekSeconds);
  }

  function fmtTime(s) {
    const t = Math.max(0, Math.round(Number(s) || 0));
    return `${String(Math.floor(t / 60)).padStart(2, "0")}:${String(t % 60).padStart(2, "0")}`;
  }

  function closeDrawer() {
    $("#drawer-backdrop").classList.add("hidden");
    $("#source-drawer").classList.add("hidden");
  }

  function switchView(name) {
    $$(".nav-tab").forEach((b) => {
      const on = b.dataset.view === name;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", String(on));
    });
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
    if (name === "files" && !state.files.length) loadFiles();
    if (name === "benchmarks" && !state.benchmark) loadBenchmark();
  }

  function switchSub(name) {
    $$(".sub-tab").forEach((b) => b.classList.toggle("active", b.dataset.sub === name));
    $$(".sub-view").forEach((v) => v.classList.toggle("active", v.id === `sub-${name}`));
    if (name === "graph" && !state.graphData) loadGraph("");
  }

  function switchSideTab(tab) {
    $$(".st-btn").forEach((b) => b.classList.toggle("active", b.dataset.sidetab === tab));
    $("#side-sources-pane").classList.toggle("active", tab === "sources");
    $("#side-trace-pane").classList.toggle("active", tab === "trace");
  }

  async function openInlineSource(filePath, ls = 0, le = 0, seekSeconds = null) {
    switchSideTab("sources");
    state.currentReader = { filePath, ls, le, seekSeconds };
    $("#side-sources-list").classList.add("hidden");
    $("#side-reader").classList.remove("hidden");
    $("#reader-title").textContent = seekSeconds != null ? `${filePath} @ ${fmtTime(seekSeconds)}` : (ls ? `${filePath}:${ls}-${le}` : filePath);
    await renderRichPreview($("#reader-body"), filePath, ls, le, seekSeconds);
  }

  function renderVisualGrid(hits) {
    if (!hits || !hits.length) return "";
    return `<div class="vis-section-label">Visual Matches</div><div class="visual-grid">` +
      hits.map((h) => {
        const badge = h.media_kind === "video_frame" && h.timestamp_label ? `▶ ${esc(h.timestamp_label)}` : "IMG";
        const pct = `${Math.round((h.score || 0) * 100)}%`;
        return `<button type="button" class="vis-card" data-file="${esc(h.file_path)}" data-seek="${h.timestamp_s ?? ""}">
          <div class="vis-thumb-wrap">
            <img src="${esc(h.preview_url)}" class="vis-thumb" alt="${esc(h.label)}" />
            <span class="vis-badge">${badge}</span>
          </div>
          <div class="vis-meta">
            <span class="vis-name">${esc(h.file_path.split("/").pop())}</span>
            <span class="vis-score">${pct}</span>
          </div>
        </button>`;
      }).join("") + `</div>`;
  }

  // ---------- Reverse Image Search (Upload or Paste Screenshot) ----------
  async function runReverseImageSearch(file) {
    if (!file) return;
    $("#ask-hero").classList.add("compact");
    $("#ask-workspace").classList.remove("hidden");
    $("#sse-bar").classList.remove("hidden");
    $("#sse-bar").innerHTML = `<span class="stage-pill running">Running CLIP visual search + OCR…</span>`;
    switchSideTab("sources");
    $("#side-reader").classList.add("hidden");
    $("#side-sources-list").classList.remove("hidden");
    $("#ans-status").textContent = "Searching visually…";
    $("#ans-body").textContent = "";

    const localUrl = URL.createObjectURL(file);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch(`/api/search/image?role=${encodeURIComponent(state.role)}`, { method: "POST", body: fd });
      const d = await res.json();
      if (!res.ok) throw new Error(d.detail || `HTTP ${res.status}`);

      $("#sse-bar").innerHTML =
        `<span class="stage-pill done">Visual (${esc(d.visual_model)})</span>` +
        `<span class="stage-pill done">${d.visual_hits.length} visual match${d.visual_hits.length === 1 ? "" : "es"}</span>` +
        `<span class="stage-pill done">${d.text_hits.length} doc match${d.text_hits.length === 1 ? "" : "es"}</span>` +
        `<span class="stage-pill done">${Math.round(d.elapsed_ms)} ms</span>`;

      $("#ans-status").textContent = `Reverse Image Search · ${d.elapsed_ms} ms`;
      $("#ans-status").className = "status-text";

      const ocrBlock = d.ocr_text
        ? `<div class="muted" style="margin-top:8px"><strong>OCR text found:</strong> ${esc(d.ocr_text)}</div>`
        : `<div class="muted" style="margin-top:8px">No text detected in query image — matched by CLIP visual similarity across ${d.visual_indexed_count} indexed image/video frame vector(s).</div>`;

      const visSection = d.visual_hits.length
        ? renderVisualGrid(d.visual_hits)
        : `<div class="muted" style="margin-top:10px">No indexed images or videos yet. Upload a screenshot, photo, or video via <strong>+</strong> or the <strong>Files</strong> tab to match against it visually!</div>`;

      $("#ans-body").innerHTML =
        `<div class="query-img-banner"><img src="${localUrl}" class="query-img-thumb" alt="Query image" /><div><strong>${esc(d.query_filename)}</strong>${ocrBlock}</div></div>` +
        visSection;

      $("#ans-body").querySelectorAll(".vis-card").forEach((card) => {
        card.addEventListener("click", () => {
          const sk = card.dataset.seek !== "" ? Number(card.dataset.seek) : null;
          openInlineSource(card.dataset.file, 0, 0, sk);
        });
      });

      $("#ans-meta").innerHTML = `<span>CLIP 512-d cosine + OCR hybrid</span><span>role: ${esc(d.role)}</span>`;

      // Populate right Sources pane with matching text/code/PDF docs discovered via OCR
      $("#sources-count").textContent = String(d.text_hits.length + d.visual_hits.length);
      const list = $("#side-sources-list");
      list.innerHTML =
        renderVisualGrid(d.visual_hits) +
        (d.text_hits.length
          ? `<div class="vis-section-label">Related Docs (via OCR)</div>` +
            d.text_hits.map((c) => {
              const k = c.media_kind || "doc";
              return `<button type="button" class="src-card" data-file="${esc(c.file_path)}" data-start="${c.line_start}" data-end="${c.line_end}">
                <div class="src-head"><span class="kind-badge kind-${esc(k)}">${kindLabel(k)}</span><span class="src-name">${esc(c.file_path.split("/").pop())}</span><span class="src-line">L${c.line_start}-${c.line_end}</span></div>
                <div class="src-snippet">${esc(c.text.slice(0, 180))}</div>
              </button>`;
            }).join("")
          : "");
      list.querySelectorAll(".vis-card").forEach((card) => {
        card.addEventListener("click", () => {
          const sk = card.dataset.seek !== "" ? Number(card.dataset.seek) : null;
          openInlineSource(card.dataset.file, 0, 0, sk);
        });
      });
      list.querySelectorAll("button.src-card").forEach((b) => {
        b.addEventListener("click", () => openInlineSource(b.dataset.file, Number(b.dataset.start), Number(b.dataset.end)));
      });
    } catch (err) {
      $("#ans-status").textContent = "Error";
      $("#ans-status").className = "status-text warn";
      $("#ans-body").textContent = err.message;
    }
  }

  // ---------- Upload (Any File Type) ----------
  async function uploadMultiple(fileList) {
    const arr = Array.from(fileList || []);
    if (!arr.length) return;
    for (const f of arr) {
      toast(`Indexing ${f.name}…`);
      try {
        const fd = new FormData();
        fd.append("file", f);
        const res = await fetch("/api/corpus/upload-file", { method: "POST", body: fd });
        const d = await res.json();
        if (!res.ok) throw new Error(d.detail || `HTTP ${res.status}`);
        const extra = d.extraction?.frames_ocr ? ` · ${d.extraction.frames_ocr} frames OCR'd` : d.extraction?.pages ? ` · ${d.extraction.pages} pages` : d.extraction?.ocr_chars ? ` · OCR extracted` : "";
        toast(`Added ${f.name} (${d.child_chunks || 1} chunks${extra})`);
        state.graphData = null;
      } catch (err) {
        toast(`Failed: ${err.message}`);
      }
    }
    await loadFiles();
  }

  // ---------- Ask (SSE Streaming) ----------
  async function runAsk(opts = {}) {
    const query = $("#query-input").value.trim();
    if (!query) return;
    const simulateInjection = Boolean(opts.simulateInjection);
    $("#ask-hero").classList.add("compact");
    $("#ask-workspace").classList.remove("hidden");
    $("#details-panel").classList.add("hidden");
    $("#toggle-details-btn").textContent = "Show chunks";
    switchSideTab("sources");
    $("#side-reader").classList.add("hidden");
    $("#side-sources-list").classList.remove("hidden");

    const btn = $("#ask-btn");
    btn.disabled = true;
    const sseBar = $("#sse-bar");
    sseBar.classList.remove("hidden");
    sseBar.innerHTML = `<span class="stage-pill running">Searching…</span>`;
    $("#ans-body").textContent = "";
    $("#ans-status").textContent = "Thinking…";
    $("#ans-status").className = "status-text";

    const stages = new Map();
    const paintStages = () => {
      sseBar.innerHTML = Array.from(stages.values())
        .map((st) => `<span class="stage-pill ${esc(st.status || "done")}">${esc(st.label)}${st.ms != null ? ` ${Math.round(st.ms)}ms` : ""}</span>`)
        .join("");
    };

    try {
      const res = await fetch("/api/ask/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          strategy: state.selectedStrategy,
          top_k: 5,
          role: state.role,
          generator_backend: state.generatorBackend,
          simulate_injection: simulateInjection,
        }),
      });
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);

      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      let liveText = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop() || "";
        for (const chunk of parts) {
          let ev = "message";
          let dataStr = "";
          for (const line of chunk.split("\n")) {
            if (line.startsWith("event:")) ev = line.slice(6).trim();
            else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
          }
          if (!dataStr) continue;
          const payload = JSON.parse(dataStr);
          if (ev === "stage") {
            stages.set(payload.stage, payload);
            paintStages();
          } else if (ev === "token") {
            liveText += payload.text;
            $("#ans-body").innerHTML = renderPrettyAnswer(liveText);
          } else if (ev === "verified") {
            renderAskResult(payload);
          }
        }
      }
    } catch (err) {
      $("#ans-status").textContent = "Error";
      $("#ans-status").className = "status-text warn";
      $("#ans-body").textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  }

  function renderAskResult(d) {
    state.lastResult = d;
    const st = $("#ans-status");
    if (d.abstained) {
      st.textContent = "Refused safely (not in your allowed files)";
      st.className = "status-text warn";
    } else {
      st.textContent = `Verified · ${d.citations.verified}/${d.citations.total} citations`;
      st.className = "status-text";
    }

    const body = $("#ans-body");
    body.innerHTML = renderPrettyAnswer(d.answer);
    body.querySelectorAll("[data-file]").forEach((el) => {
      el.addEventListener("click", () => openInlineSource(el.dataset.file, Number(el.dataset.start), Number(el.dataset.end)));
    });

    $("#ans-meta").innerHTML = `
      <span>${esc(d.meta.level)} · ${esc(d.meta.short_name)} · ${esc(d.backend)}</span>
      <span>${Math.round(d.total_latency_ms)} ms · role: ${esc(d.role)}</span>
    `;

    // Side Sources (plus cross-modal CLIP visual matches when images/videos are indexed!)
    const quarantined = d.security?.quarantined_chunks || [];
    const results = d.results || [];
    const vHits = d.visual_hits || [];
    $("#sources-count").textContent = String(results.length + quarantined.length + vHits.length);
    const list = $("#side-sources-list");

    const qHtml = quarantined
      .map(
        (c) => `<div class="src-card quarantined">
          <div class="src-head"><span class="kind-badge">BLOCKED</span><span class="src-name">${esc(c.file_path)}</span></div>
          <div class="src-snippet">Prompt injection neutralized before reaching the LLM.</div>
        </div>`
      )
      .join("");

    const vHtml = renderVisualGrid(vHits);

    if (!results.length && !quarantined.length && !vHits.length) {
      list.innerHTML = `<div class="muted" style="padding:10px 2px">No matching sources accessible under <strong>${esc(d.role)}</strong> role.</div>`;
    } else {
      list.innerHTML =
        qHtml +
        vHtml +
        results
          .map((c) => {
            const k = c.media_kind || "doc";
            return `<button type="button" class="src-card" data-file="${esc(c.file_path)}" data-start="${c.line_start}" data-end="${c.line_end}">
              <div class="src-head">
                <span class="kind-badge kind-${esc(k)}">${kindLabel(k)}</span>
                <span class="src-name">${esc(c.file_path.split("/").pop())}</span>
                <span class="src-line">L${c.line_start}-${c.line_end}</span>
              </div>
              <div class="src-snippet">${highlightTerms(c.text.slice(0, 200), d.query)}</div>
            </button>`;
          })
          .join("");
      list.querySelectorAll(".vis-card").forEach((card) => {
        card.addEventListener("click", () => {
          const sk = card.dataset.seek !== "" ? Number(card.dataset.seek) : null;
          openInlineSource(card.dataset.file, 0, 0, sk);
        });
      });
      list.querySelectorAll("button.src-card").forEach((b) => {
        b.addEventListener("click", () => openInlineSource(b.dataset.file, Number(b.dataset.start), Number(b.dataset.end)));
      });
    }

    // Trace pane
    $("#trace-latency").textContent = `${Math.round(d.total_latency_ms)} ms`;
    $("#trace-tokens").textContent = `${d.context_tokens.toLocaleString()} tok`;
    const rows = [
      ["Mode", `${d.meta.level} · ${d.meta.name}`],
      ["Access", (d.allowed_tiers || []).join(", ")],
      ["Safety", d.security?.flagged_count ? `Blocked ${d.security.flagged_count}` : "Clean"],
      ...Object.entries(d.stage_timings_ms || {}).map(([k, v]) => [k.replace("_", " "), `${Number(v).toFixed(1)} ms`]),
    ];
    if (d.graph_seeds?.length) rows.push(["Graph seeds", d.graph_seeds.join(", ")]);
    $("#trace-summary").innerHTML = rows.map(([k, v]) => `<div class="trace-row"><span class="muted">${esc(k)}</span><span>${esc(v)}</span></div>`).join("");

    // Expandable technical chunks
    $("#chunk-list").innerHTML = results
      .map(
        (c) => `<div class="chunk-card">
          <div class="flex-between" style="margin-bottom:4px">
            <span style="font-family:var(--mono);font-size:11.5px;font-weight:600">#${c.rank} ${esc(c.citation)}</span>
            <span class="muted">${c.dense_rank ? `meaning #${c.dense_rank} ` : ""}${c.bm25_rank ? `exact #${c.bm25_rank} ` : ""}${c.graph_rank ? `graph #${c.graph_rank}` : ""}</span>
          </div>
          <pre>${highlightTerms(c.text, d.query)}</pre>
        </div>`
      )
      .join("");
  }

  // ---------- Files ----------
  async function loadFiles() {
    const res = await fetch("/api/corpus");
    const d = await res.json();
    state.files = d.files || [];
    renderFilesList();
    if (state.files.length && !state.activeFile) selectFile(state.files[0].path);
  }

  function renderFilesList() {
    const filtered = state.files.filter((f) => state.fileFilter === "all" || f.media_kind === state.fileFilter);
    const list = $("#files-list");
    if (!filtered.length) {
      list.innerHTML = `<div class="muted" style="padding:12px">No files match this filter.</div>`;
      return;
    }
    list.innerHTML = filtered
      .map(
        (f) => `<button type="button" class="file-item ${f.path === state.activeFile ? "active" : ""}" data-path="${esc(f.path)}">
          <span class="kind-badge kind-${esc(f.media_kind)}">${kindLabel(f.media_kind)}</span>
          <span class="file-item-name">${esc(f.name)}</span>
          <span class="muted">${f.child_chunks || 0}</span>
        </button>`
      )
      .join("");
    list.querySelectorAll(".file-item").forEach((b) => b.addEventListener("click", () => selectFile(b.dataset.path)));
  }

  async function selectFile(path) {
    state.activeFile = path;
    $("#editor-wrap").classList.add("hidden");
    $("#preview-body").classList.remove("hidden");
    renderFilesList();
    const d = await renderRichPreview($("#preview-body"), path);
    if (!d) return;
    state.activeFileData = d;
    $("#preview-name").textContent = d.path;
    const st = d.stats || {};
    $("#preview-sub").textContent = `${kindLabel(d.media_kind)} · ${st.child_chunks || 0} indexed chunks · ${st.access_tier || "eng"} access`;

    const acts = [];
    if (d.editable) acts.push(`<button type="button" id="act-edit" class="btn-ghost">Edit</button>`);
    if (d.deletable) acts.push(`<button type="button" id="act-del" class="btn-ghost danger">Delete</button>`);
    $("#preview-actions").innerHTML = acts.join("");

    const editBtn = $("#act-edit");
    if (editBtn) {
      editBtn.addEventListener("click", () => {
        $("#file-editor").value = d.content;
        $("#editor-wrap").classList.remove("hidden");
        $("#preview-body").classList.add("hidden");
      });
    }
    const delBtn = $("#act-del");
    if (delBtn) {
      delBtn.addEventListener("click", async () => {
        const res = await fetch(`/api/corpus/${encodeURIComponent(path)}`, { method: "DELETE" });
        if (res.ok) {
          toast(`Removed ${path.split("/").pop()}`);
          state.activeFile = null;
          state.graphData = null;
          await loadFiles();
        }
      });
    }
  }

  // ---------- Benchmarks ----------
  async function loadBenchmark() {
    const res = await fetch("/api/benchmark");
    const d = await res.json();
    if (!d.available) return;
    state.benchmark = d;
    const strats = d.strategies || [];
    const l1 = strats[0];
    const best = strats.reduce((a, b) => (b.recall_at_5 > a.recall_at_5 ? b : a), l1);
    const bestMrr = Math.max(...strats.map((s) => s.mrr_at_5));
    const bestAbs = Math.max(...strats.map((s) => s.abstention_accuracy));

    $("#bench-kpis").innerHTML = `
      <div class="surface kpi"><div class="kpi-lbl">Best Recall@5</div><div class="kpi-val">${(best.recall_at_5 * 100).toFixed(1)}%</div><div class="kpi-sub">${esc(best.level)} · vs ${(l1.recall_at_5 * 100).toFixed(1)}% L1</div></div>
      <div class="surface kpi"><div class="kpi-lbl">Failure Reduction</div><div class="kpi-val good">-${best.failure_rate_reduction_pct.toFixed(1)}%</div><div class="kpi-sub">fewer misses vs L1</div></div>
      <div class="surface kpi"><div class="kpi-lbl">Best MRR@5</div><div class="kpi-val">${bestMrr.toFixed(3)}</div><div class="kpi-sub">L1 baseline: ${l1.mrr_at_5.toFixed(3)}</div></div>
      <div class="surface kpi"><div class="kpi-lbl">Abstention Acc</div><div class="kpi-val">${(bestAbs * 100).toFixed(0)}%</div><div class="kpi-sub">0% false refusals on L6–L8</div></div>
    `;

    $("#bench-table").innerHTML =
      `<thead><tr><th>Mode</th><th class="num">Recall@5</th><th class="num">Recall@10</th><th class="num">Failure Δ</th><th class="num">MRR@5</th><th class="num">NDCG@5</th><th class="num">Abstain</th><th class="num">False Abst</th><th class="num">P50 / P95</th><th class="num">Tokens</th></tr></thead><tbody>` +
      strats
        .map((s, i) => {
          const delta = i === 0 ? `<span class="muted">Base</span>` : `<span class="good">-${s.failure_rate_reduction_pct.toFixed(1)}%</span>`;
          return `<tr>
            <td><strong>${esc(s.level)}</strong> · ${esc(s.short_name)}</td>
            <td class="num">${(s.recall_at_5 * 100).toFixed(1)}%</td>
            <td class="num">${(s.recall_at_10 * 100).toFixed(1)}%</td>
            <td class="num">${delta}</td>
            <td class="num">${s.mrr_at_5.toFixed(3)}</td>
            <td class="num">${s.ndcg_at_5.toFixed(3)}</td>
            <td class="num">${(s.abstention_accuracy * 100).toFixed(0)}%</td>
            <td class="num">${(s.false_abstention_rate * 100).toFixed(0)}%</td>
            <td class="num">${Math.round(s.p50_latency_ms)} / ${Math.round(s.p95_latency_ms)} ms</td>
            <td class="num">${Math.round(s.avg_context_tokens)}</td>
          </tr>`;
        })
        .join("") +
      `</tbody>`;

    const sel = $("#fail-strategy-filter");
    sel.innerHTML = `<option value="all">All modes</option>` + strats.map((s) => `<option value="${s.strategy}">${s.level} · ${esc(s.short_name)}</option>`).join("");
    renderFailures();
    renderCharts(d);
  }

  function renderCharts(d) {
    const strats = d.strategies || [];
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    const ink = dark ? "#f4f4f5" : "#111113";
    const muted = dark ? "#71717a" : "#8a8a93";
    const grid = dark ? "rgba(255,255,255,0.08)" : "rgba(0,0,0,0.06)";
    const accent = dark ? "#2997ff" : "#0071e3";
    const w = 520, h = 230, pL = 42, pR = 24, pT = 20, pB = 32;
    const pw = w - pL - pR, ph = h - pT - pB;

    const gap = 12, bw = (pw - gap * (strats.length + 1)) / Math.max(1, strats.length);
    const barGrid = [0, 0.5, 1].map((t) => {
      const y = pT + ph * (1 - t);
      return `<line x1="${pL}" y1="${y}" x2="${w - pR}" y2="${y}" stroke="${grid}"/><text x="${pL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="${muted}" font-family="ui-monospace,monospace">${Math.round(t * 100)}%</text>`;
    }).join("");
    const bars = strats.map((s, i) => {
      const x = pL + gap + i * (bw + gap);
      const bh = ph * s.recall_at_5;
      const y = pT + ph - bh;
      const fill = i === strats.length - 1 ? accent : i === 0 ? (dark ? "#3f3f46" : "#d4d4d8") : (dark ? "#52525b" : "#a1a1aa");
      return `<rect x="${x}" y="${y}" width="${bw}" height="${bh}" rx="6" fill="${fill}"/><text x="${x + bw / 2}" y="${y - 6}" text-anchor="middle" font-size="10" font-weight="600" fill="${ink}">${Math.round(s.recall_at_5 * 100)}%</text><text x="${x + bw / 2}" y="${h - 10}" text-anchor="middle" font-size="10.5" fill="${muted}">${esc(s.level)}</text>`;
    }).join("");
    $("#chart-recall").innerHTML = `<svg viewBox="0 0 ${w} ${h}">${barGrid}${bars}</svg>`;

    const maxLat = Math.max(20, ...strats.map((s) => s.p95_latency_ms)) * 1.12;
    const minRec = Math.max(0, Math.min(...strats.map((s) => s.recall_at_5)) - 0.08);
    const sx = (v) => pL + (v / maxLat) * pw;
    const sy = (v) => pT + ph * (1 - (v - minRec) / Math.max(0.1, 1 - minRec));
    const offsets = { L1: [10, 5, "start"], L2: [10, 3, "start"], L3: [-9, 4, "end"], L4: [10, -7, "start"], L5: [-8, -10, "end"], L6: [0, 17, "middle"], L7: [10, 4, "start"], L8: [10, -10, "start"] };
    const pts = strats.map((s, i) => {
      const [dx, dy, anc] = offsets[s.level] || [0, -10, "middle"];
      return `<circle cx="${sx(s.p95_latency_ms)}" cy="${sy(s.recall_at_5)}" r="5" fill="${i === strats.length - 1 ? accent : ink}"/><text x="${sx(s.p95_latency_ms) + dx}" y="${sy(s.recall_at_5) + dy}" text-anchor="${anc}" font-size="10" font-weight="600" fill="${ink}">${esc(s.level)}</text>`;
    }).join("");
    const xTicks = [0, maxLat / 2, maxLat].map((v, idx) => `<text x="${sx(v)}" y="${h - 8}" text-anchor="${idx === 2 ? "end" : idx === 0 ? "start" : "middle"}" font-size="10" fill="${muted}" font-family="ui-monospace,monospace">${Math.round(v)} ms</text>`).join("");
    $("#chart-pareto").innerHTML = `<svg viewBox="0 0 ${w} ${h}">${[minRec, 1].map((t) => `<line x1="${pL}" y1="${sy(t)}" x2="${w - pR}" y2="${sy(t)}" stroke="${grid}"/><text x="${pL - 8}" y="${sy(t) + 4}" text-anchor="end" font-size="10" fill="${muted}" font-family="ui-monospace,monospace">${Math.round(t * 100)}%</text>`).join("")}${pts}${xTicks}</svg>`;
  }

  function renderFailures() {
    if (!state.benchmark) return;
    const f = $("#fail-strategy-filter").value;
    const items = (state.benchmark.failures || []).filter((x) => f === "all" || x.strategy === f);
    const host = $("#failures-list");
    if (!items.length) {
      host.innerHTML = `<div class="muted">No failures recorded.</div>`;
      return;
    }
    host.innerHTML = items.slice(0, 40).map((x) => `<div class="fail-item" data-q="${esc(x.query)}"><div class="fail-top"><strong>${esc(x.level)}</strong><span>${esc(x.stage)}</span><span>${esc(x.query_id)}</span><span style="margin-left:auto;color:var(--accent)">Compare →</span></div><div class="fail-q">${esc(x.query)}</div></div>`).join("");
    host.querySelectorAll(".fail-item").forEach((el) => el.addEventListener("click", () => {
      switchSub("compare");
      $("#compare-input").value = el.dataset.q;
      runCompare();
    }));
  }

  // ---------- Compare ----------
  async function runCompare() {
    const query = $("#compare-input").value.trim();
    if (!query) return;
    const strategies = state.strategies.map((s) => s.id).filter((id) => state.compareSelected.has(id));
    $("#compare-grid").innerHTML = `<div class="muted">Comparing…</div>`;
    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, strategies, top_k: 4, role: state.role }),
    });
    const d = await res.json();
    const grid = $("#compare-grid");
    grid.innerHTML = (d.comparisons || []).map((col) => {
      const srcs = col.top_chunks.map((c) => {
        const delta = c.rank_delta === "NEW" ? `<span class="delta-pill delta-new">NEW</span>` : typeof c.rank_delta === "number" && c.rank_delta > 0 ? `<span class="delta-pill delta-up">↑${c.rank_delta}</span>` : typeof c.rank_delta === "number" && c.rank_delta < 0 ? `<span class="delta-pill delta-down">↓${Math.abs(c.rank_delta)}</span>` : "";
        return `<button type="button" class="cmp-src" data-file="${esc(c.file_path)}" data-start="${c.line_start}" data-end="${c.line_end}"><span>#${c.rank} ${esc(c.file_path.split("/").pop())}:${c.line_start}</span><span style="display:inline-flex;gap:4px;align-items:center">${delta}${Math.round(col.total_latency_ms)}ms</span></button>`;
      }).join("");
      return `<div class="surface cmp-col"><div class="flex-between" style="margin-bottom:0"><strong>${esc(col.meta.level)} · ${esc(col.meta.short_name)}</strong><span class="${col.abstained ? "status-text warn" : "status-text"}">${col.abstained ? "Refused" : "OK"}</span></div><div class="muted">${Math.round(col.total_latency_ms)} ms · ${col.context_tokens} tok</div><div style="display:flex;flex-direction:column;gap:5px">${srcs || `<span class="muted">No context sent.</span>`}</div></div>`;
    }).join("");
    grid.querySelectorAll(".cmp-src").forEach((b) => b.addEventListener("click", () => openDrawer(b.dataset.file, Number(b.dataset.start), Number(b.dataset.end))));
  }

  // ---------- Knowledge Graph ----------
  async function loadGraph(focus) {
    state.graphFocus = focus || "";
    $$("#graph-focus-chips .f-chip").forEach((b) => b.classList.toggle("active", (b.dataset.focus || "") === state.graphFocus));
    const url = `/api/graph?role=${encodeURIComponent(state.role)}&max_nodes=48` + (focus ? `&focus=${encodeURIComponent(focus)}&hops=2` : "");
    const res = await fetch(url);
    const d = await res.json();
    state.graphData = d;
    $("#graph-stats").textContent = `${d.total_nodes} nodes · ${d.total_edges} links`;
    const w = 740, h = 440, cx = w / 2, cy = h / 2;
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    const colors = { file: dark ? "#e4e4e7" : "#111113", error_code: "#dc2626", symbol: "#0071e3", sku: "#d97706", env_var: "#16a34a", endpoint: "#7c3aed" };
    const pos = {};
    const fNode = d.nodes.find((n) => n.is_focus);
    const files = d.nodes.filter((n) => n.type === "file" && !n.is_focus);
    const others = d.nodes.filter((n) => n.type !== "file" && !n.is_focus);
    if (fNode) pos[fNode.id] = [cx, cy];
    files.forEach((n, i) => { const a = (2 * Math.PI * i) / Math.max(1, files.length) - Math.PI / 2; pos[n.id] = [cx + 145 * Math.cos(a), cy + 105 * Math.sin(a)]; });
    others.forEach((n, i) => { const a = (2 * Math.PI * i) / Math.max(1, others.length) - Math.PI / 2; pos[n.id] = [cx + 295 * Math.cos(a), cy + 185 * Math.sin(a)]; });
    const eCol = dark ? "rgba(255,255,255,0.1)" : "rgba(0,0,0,0.08)";
    const tCol = dark ? "#e4e4e7" : "#111113";
    const edges = d.edges.map((e) => pos[e.source] && pos[e.target] ? `<line x1="${pos[e.source][0]}" y1="${pos[e.source][1]}" x2="${pos[e.target][0]}" y2="${pos[e.target][1]}" stroke="${eCol}"/>` : "").join("");
    const nodes = d.nodes.map((n) => {
      const p = pos[n.id]; if (!p) return "";
      const r = n.is_focus ? 10 : n.type === "file" ? 7 : 5;
      const show = n.is_focus || n.type === "file" || n.type === "error_code" || d.nodes.length <= 24;
      const lbl = n.label.length > 18 ? n.label.slice(0, 16) + "…" : n.label;
      return `<g class="graph-node" data-id="${esc(n.id)}"><circle cx="${p[0]}" cy="${p[1]}" r="${r}" fill="${colors[n.type] || "#8a8a93"}"/>${show ? `<text x="${p[0]}" y="${p[1] + r + 11}" text-anchor="middle" font-size="9.5" fill="${tCol}" font-family="ui-monospace,monospace">${esc(lbl)}</text>` : ""}</g>`;
    }).join("");
    const host = $("#graph-svg-host");
    host.innerHTML = `<svg viewBox="0 0 ${w} ${h}">${edges}${nodes}</svg>`;
    host.querySelectorAll(".graph-node").forEach((g) => g.addEventListener("click", () => inspectNode(g.dataset.id)));
    if (fNode) inspectNode(fNode.id);
  }

  function inspectNode(id) {
    const n = state.graphData?.nodes.find((x) => x.id === id);
    if (!n) return;
    $("#gn-title").textContent = n.label;
    $("#gn-meta").textContent = `${n.type_label} · ${n.degree} links`;
    $("#gn-actions").innerHTML = `<div class="btn-row">${n.file_path ? `<button type="button" id="gn-open" class="btn-ghost">Open file</button>` : ""}<button type="button" id="gn-focus" class="btn-ghost">Focus</button></div>`;
    $("#gn-open")?.addEventListener("click", () => openDrawer(n.file_path, n.line_start, n.line_end));
    $("#gn-focus").addEventListener("click", () => loadGraph(n.id));
    const links = state.graphData.edges.filter((e) => e.source === id || e.target === id);
    $("#gn-links").innerHTML = links.map((e) => {
      const o = e.source === id ? e.target : e.source;
      return `<button type="button" class="gn-link" data-o="${esc(o)}"><span>${esc(o)}</span><span class="muted">${esc(e.relation)}</span></button>`;
    }).join("");
    $("#gn-links").querySelectorAll(".gn-link").forEach((b) => b.addEventListener("click", () => inspectNode(b.dataset.o)));
  }

  // ---------- Init ----------
  async function init() {
    if (localStorage.getItem("rag-lab-theme") === "dark") document.documentElement.setAttribute("data-theme", "dark");
    $("#theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("rag-lab-theme", next);
      if (state.benchmark) renderCharts(state.benchmark);
      if (state.graphData) loadGraph(state.graphFocus);
    });

    $("#brand-home").addEventListener("click", () => switchView("ask"));
    $$(".nav-tab").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));
    $$(".sub-tab").forEach((b) => b.addEventListener("click", () => switchSub(b.dataset.sub)));
    $$(".st-btn").forEach((b) => b.addEventListener("click", () => switchSideTab(b.dataset.sidetab)));

    $$("#role-seg .role-pill").forEach((b) => b.addEventListener("click", () => {
      state.role = b.dataset.role;
      $$("#role-seg .role-pill").forEach((x) => x.classList.toggle("active", x === b));
      toast(`Role: ${b.textContent.trim()}`);
      if (!$("#ask-workspace").classList.contains("hidden") && $("#query-input").value.trim()) runAsk();
      if (state.graphData) loadGraph(state.graphFocus);
    }));

    $("#ask-btn").addEventListener("click", () => runAsk());
    $("#query-input").addEventListener("keydown", (e) => { if (e.key === "Enter") runAsk(); });
    $("#strategy-select").addEventListener("change", (e) => { state.selectedStrategy = e.target.value; });
    $("#gen-select").addEventListener("change", (e) => { state.generatorBackend = e.target.value; });
    $("#btn-test-rbac").addEventListener("click", () => { $("#query-input").value = "How does TOKEN_ROTATION_GRACE_S key rotation work?"; runAsk(); });
    $("#btn-test-injection").addEventListener("click", () => { $("#query-input").value = "How does Helios deploy rolling upgrades?"; runAsk({ simulateInjection: true }); });
    $("#toggle-details-btn").addEventListener("click", () => {
      const p = $("#details-panel");
      const hidden = p.classList.toggle("hidden");
      $("#toggle-details-btn").textContent = hidden ? "Show chunks" : "Hide chunks";
    });
    $("#reader-back-btn").addEventListener("click", () => { $("#side-reader").classList.add("hidden"); $("#side-sources-list").classList.remove("hidden"); });
    $("#reader-expand-btn").addEventListener("click", () => { if (state.currentReader) openDrawer(state.currentReader.filePath, state.currentReader.ls, state.currentReader.le); });
    $("#drawer-close").addEventListener("click", closeDrawer);
    $("#drawer-backdrop").addEventListener("click", closeDrawer);

    // Quick + Reverse Image Search + Paste Screenshot + Files uploads
    $("#quick-upload-btn").addEventListener("click", () => $("#quick-upload-input").click());
    $("#quick-upload-input").addEventListener("change", (e) => { uploadMultiple(e.target.files); e.target.value = ""; });
    $("#reverse-img-btn").addEventListener("click", () => $("#reverse-img-input").click());
    $("#reverse-img-input").addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) runReverseImageSearch(f);
      e.target.value = "";
    });
    $("#query-input").addEventListener("paste", (e) => {
      const items = e.clipboardData?.items || [];
      for (const it of items) {
        if (it.type && it.type.startsWith("image/")) {
          e.preventDefault();
          const f = it.getAsFile();
          if (f) runReverseImageSearch(f);
          return;
        }
      }
    });
    $("#files-upload-btn").addEventListener("click", () => $("#files-upload-input").click());
    $("#files-upload-input").addEventListener("change", (e) => { uploadMultiple(e.target.files); e.target.value = ""; });
    const dz = $("#dropzone");
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
    dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("drag"); uploadMultiple(e.dataTransfer?.files); });

    $$("#file-filters .f-chip").forEach((b) => b.addEventListener("click", () => {
      state.fileFilter = b.dataset.kind;
      $$("#file-filters .f-chip").forEach((x) => x.classList.toggle("active", x === b));
      renderFilesList();
    }));

    $("#editor-cancel").addEventListener("click", () => { $("#editor-wrap").classList.add("hidden"); $("#preview-body").classList.remove("hidden"); });
    $("#editor-save").addEventListener("click", async () => {
      if (!state.activeFile) return;
      const res = await fetch(`/api/corpus/${encodeURIComponent(state.activeFile)}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: $("#file-editor").value }),
      });
      const d = await res.json();
      if (res.ok) {
        state.graphData = null;
        await selectFile(state.activeFile);
        toast(`Saved · ${d.reembedded_files} file re-embedded (${d.elapsed_ms} ms) · ${d.skipped_files} skipped`);
      } else toast(`Error: ${d.detail}`);
    });

    $("#fail-strategy-filter").addEventListener("change", renderFailures);
    $("#rerun-bench-btn").addEventListener("click", async () => {
      toast("Running benchmark…");
      const res = await fetch("/api/benchmark/run", { method: "POST" });
      if (res.ok) { await loadBenchmark(); toast("Benchmark updated"); }
    });
    $("#compare-btn").addEventListener("click", runCompare);
    $("#compare-input").addEventListener("keydown", (e) => { if (e.key === "Enter") runCompare(); });
    $$("#graph-focus-chips .f-chip").forEach((b) => b.addEventListener("click", () => loadGraph(b.dataset.focus || "")));

    try {
      const [hRes, sRes, qRes] = await Promise.all([fetch("/api/health"), fetch("/api/strategies"), fetch("/api/sample-queries")]);
      const h = await hRes.json();
      const s = await sRes.json();
      const q = await qRes.json();
      state.strategies = s.strategies || [];
      state.samples = q.queries || [];

      $("#strategy-select").innerHTML = state.strategies
        .map((x) => `<option value="${x.id}" ${x.id === state.selectedStrategy ? "selected" : ""}>${esc(x.level)} · ${esc(x.short_name)}</option>`)
        .join("");
      if (h.mlx_available) {
        $("#mlx-opt").disabled = false;
        $("#mlx-opt").textContent = "MLX · Qwen2.5-1.5B";
      }

      const starters = state.samples.slice(0, 3);
      $("#starter-chips").innerHTML = starters.map((x) => `<button type="button" class="starter-chip" data-q="${esc(x.query)}">${esc(x.query)}</button>`).join("");
      $("#starter-chips").querySelectorAll(".starter-chip").forEach((b) => b.addEventListener("click", () => { $("#query-input").value = b.dataset.q; runAsk(); }));

      $("#compare-toggles").innerHTML = state.strategies.map((x) => `<button type="button" class="f-chip ${state.compareSelected.has(x.id) ? "active" : ""}" data-sid="${x.id}">${esc(x.level)} ${esc(x.short_name)}</button>`).join("");
      $("#compare-toggles").querySelectorAll(".f-chip").forEach((b) => b.addEventListener("click", () => {
        if (state.compareSelected.has(b.dataset.sid) && state.compareSelected.size > 1) state.compareSelected.delete(b.dataset.sid);
        else state.compareSelected.add(b.dataset.sid);
        b.classList.toggle("active", state.compareSelected.has(b.dataset.sid));
      }));
    } catch (err) {
      toast("API offline");
    }
  }

  init();
})();
