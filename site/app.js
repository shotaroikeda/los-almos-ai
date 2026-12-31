/* Los Alamos AlphaZero — Static GitHub Pages Frontend (Web Worker + WASM SIMD) */

const FILES = ["a", "b", "c", "d", "e", "f"];
const SVG_NS = "http://www.w3.org/2000/svg";
const MODEL_CACHE_NAME = "los-alamos-zero-models-v1";

// Normalized Staunton (Cburnett 45x45) inline SVG piece geometry — identical across platforms
function createPieceSvgGroup(ch) {
  const isWhite = ch === ch.toUpperCase();
  const pt = ch.toUpperCase();
  const fillCol = isWhite ? "#f8f9fb" : "#1a1f29";
  const strokeCol = isWhite ? "#181c24" : "#0c0f14";
  const detailCol = isWhite ? "#181c24" : "#dce4ef";
  const g = svgEl("g", {
    fill: fillCol,
    stroke: strokeCol,
    "stroke-width": 1.5,
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
  });

  if (pt === "P") {
    g.appendChild(
      svgEl("path", {
        d: "M 22.5,9 C 20.29,9 18.5,10.79 18.5,13 C 18.5,13.89 18.79,14.71 19.28,15.38 C 17.33,16.5 16,18.59 16,21 C 16,23.03 16.94,24.84 18.41,26.03 C 15.41,27.09 11,31.58 11,39.5 L 34,39.5 C 34,31.58 29.59,27.09 26.59,26.03 C 28.06,24.84 29,23.03 29,21 C 29,18.59 27.67,16.5 25.72,15.38 C 26.21,14.71 26.5,13.89 26.5,13 C 26.5,10.79 24.71,9 22.5,9 z",
      })
    );
    g.appendChild(svgEl("path", { d: "M 18.7,26.1 C 21.2,25.5 23.8,25.5 26.3,26.1", fill: "none", stroke: detailCol, "stroke-width": 1.2 }));
    g.appendChild(svgEl("path", { d: "M 13.5,36.8 L 31.5,36.8", fill: "none", stroke: detailCol, "stroke-width": 1.2 }));
  } else if (pt === "R") {
    [
      "M 9,39 L 36,39 L 36,36 L 9,36 L 9,39 z",
      "M 12,36 L 12,32 L 33,32 L 33,36 L 12,36 z",
      "M 12.5,32 L 14,29.5 L 31,29.5 L 32.5,32 L 12.5,32 z",
      "M 14,29.5 L 14,16.5 L 31,16.5 L 31,29.5 L 14,29.5 z",
      "M 14,16.5 L 11,14 L 34,14 L 31,16.5 L 14,16.5 z",
      "M 11,14 L 11,9 L 15,9 L 15,11 L 20,11 L 20,9 L 25,9 L 25,11 L 30,11 L 30,9 L 34,9 L 34,14 L 11,14 z",
    ].forEach((d) => g.appendChild(svgEl("path", { d })));
    if (!isWhite) {
      ["M 12,35.5 L 33,35.5", "M 13,31.5 L 32,31.5", "M 14,29.5 L 31,29.5", "M 14,16.5 L 31,16.5", "M 11,14 L 34,14"].forEach((d) =>
        g.appendChild(svgEl("path", { d, fill: "none", stroke: detailCol, "stroke-width": 1.15 }))
      );
    }
  } else if (pt === "N") {
    g.appendChild(svgEl("path", { d: "M 22,10 C 32.5,11 38.5,18 38,39 L 15,39 C 15,30 25,32.5 23,18" }));
    g.appendChild(
      svgEl("path", {
        d: "M 24,18 C 24.38,20.91 18.45,25.37 16,27 C 13,29 13.18,31.34 11,31 C 9.958,30.06 12.41,27.96 11,28 C 10,28 11.19,29.23 10,30 C 9,30 5.997,31 6,26 C 6,24 12,14 12,14 C 12,14 13.89,12.1 14,10.5 C 13.27,9.506 13.5,8.5 13.5,7.5 C 14.5,6.5 16.5,10 16.5,10 L 18.5,10 C 18.5,10 19.28,8.008 21,7 C 22,7 22,10 22,10",
      })
    );
    g.appendChild(svgEl("circle", { cx: 9, cy: 25.5, r: 0.85, fill: detailCol, stroke: detailCol, "stroke-width": 0.4 }));
    g.appendChild(svgEl("ellipse", { cx: 14.7, cy: 15.5, rx: 0.9, ry: 1.6, transform: "rotate(-30 14.7 15.5)", fill: detailCol, stroke: detailCol, "stroke-width": 0.4 }));
    g.appendChild(svgEl("path", { d: "M 16.8,36.8 L 36.2,36.8", fill: "none", stroke: detailCol, "stroke-width": 1.15 }));
    if (!isWhite) {
      g.appendChild(svgEl("path", { d: "M 24.55,10.4 L 24.1,11.85 L 24.6,12 C 27.75,13 30.25,14.49 32.5,18.75 C 34.75,23.01 35.75,29.06 35.25,38.2", fill: "none", stroke: detailCol, "stroke-width": 1.15 }));
    }
  } else if (pt === "Q") {
    [[6, 12], [14, 9], [22.5, 7.5], [31, 9], [39, 12]].forEach(([cx, cy]) => g.appendChild(svgEl("circle", { cx, cy, r: 2.1 })));
    g.appendChild(svgEl("path", { d: "M 9,26 C 17.5,24.5 27.5,24.5 36,26 L 38,14 L 31,25 L 31,11 L 25.5,24.5 L 22.5,9.5 L 19.5,24.5 L 14,11 L 14,25 L 7,14 L 9,26 z" }));
    g.appendChild(svgEl("path", { d: "M 9,26 C 9,28 10.5,28 11.5,30 C 12.5,31.5 12.5,31 12,33.5 C 10.5,34.5 10.5,36 10.5,36 C 9,37.5 11,38.5 11,38.5 C 17.5,39.5 27.5,39.5 34,38.5 C 34,38.5 35.5,37.5 34,36 C 34,36 34.5,34.5 33,33.5 C 32.5,31 32.5,31.5 33.5,30 C 34.5,28 36,28 36,26 C 27.5,24.5 17.5,24.5 9,26 z" }));
    ["M 11.5,30 C 15,29 30,29 33.5,30", "M 12,33.5 C 18,32.5 27,32.5 33,33.5", "M 11,36.2 C 18,35.2 27,35.2 34,36.2"].forEach((d) =>
      g.appendChild(svgEl("path", { d, fill: "none", stroke: detailCol, "stroke-width": 1.25 }))
    );
  } else if (pt === "K") {
    if (!isWhite) {
      ["M 22.5,11.63 L 22.5,6", "M 20,8 L 25,8"].forEach((d) =>
        g.appendChild(svgEl("path", { d, fill: "none", stroke: detailCol, "stroke-width": 2.8, opacity: 0.65 }))
      );
    }
    ["M 22.5,11.63 L 22.5,6", "M 20,8 L 25,8"].forEach((d) =>
      g.appendChild(svgEl("path", { d, fill: "none", stroke: strokeCol, "stroke-width": 1.8 }))
    );
    g.appendChild(svgEl("path", { d: "M 22.5,25 C 22.5,25 27,17.5 25.5,14.5 C 25.5,14.5 24.5,12 22.5,12 C 20.5,12 19.5,14.5 19.5,14.5 C 18,17.5 22.5,25 22.5,25" }));
    g.appendChild(svgEl("path", { d: "M 12,37 C 17.5,40.5 27.5,40.5 33,37 L 33,30 C 33,30 41.5,25.5 38.5,19.5 C 35,13 25.5,16 22.5,23.5 L 22.5,27 L 22.5,23.5 C 19.5,16 10,13 6.5,19.5 C 3.5,25.5 12,30 12,30 L 12,37 z" }));
    ["M 12,30 C 17.5,27 27.5,27 33,30", "M 12,33.5 C 17.5,30.5 27.5,30.5 33,33.5", "M 12,37 C 17.5,34 27.5,34 33,37"].forEach((d) =>
      g.appendChild(svgEl("path", { d, fill: "none", stroke: detailCol, "stroke-width": 1.25 }))
    );
  }
  return g;
}

// ============================================================
// Worker RPC client
// ============================================================

let worker = null;
let rpcSeq = 0;
const rpcPending = new Map();

function initWorker() {
  worker = new Worker("./engine_worker.js?v=6");
  worker.onmessage = (evt) => {
    const { id, ok, result, error } = evt.data || {};
    const entry = rpcPending.get(id);
    if (!entry) return;
    rpcPending.delete(id);
    if (ok) entry.resolve(result);
    else entry.reject(new Error(error || "Worker error"));
  };
  worker.onerror = (evt) => {
    console.error("Worker error:", evt);
  };
}

function workerCall(action, payload = {}, transfer = []) {
  return new Promise((resolve, reject) => {
    const id = ++rpcSeq;
    rpcPending.set(id, { resolve, reject });
    worker.postMessage({ id, action, payload }, transfer);
  });
}

// ============================================================
// App State
// ============================================================

let manifest = null;
let appState = null;
let trainingMetrics = null;
let metricsLoading = false;
let modelLoading = false;
let flipped = false;
let selectedSq = null;
let dragFromSq = null;
let dragGhostEl = null;
let aiBusy = false;
let expandedMctsPaths = new Set();
let hoveredMove = null;
let pendingDownloadAction = null;

const el = (id) => document.getElementById(id);

function fmtMiB(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function getNeuralCheckpointEntry(ckptId = null) {
  const list = manifest?.checkpoints || [];
  if (ckptId) {
    const match = list.find((c) => c.id === ckptId && c.kind === "neural_laz1_fp16");
    if (match) return match;
  }
  return list.find((c) => c.kind === "neural_laz1_fp16") || null;
}

function isModelLoaded(ckptId) {
  if (!ckptId || ckptId === "uniform-mcts") return true;
  return Boolean(appState?.model_status?.loaded_ids?.includes(ckptId));
}

function needsCheckpointDownload(ckptId = null) {
  const id = ckptId || el("sel-checkpoint")?.value || appState?.settings?.checkpoint;
  return Boolean(id && id !== "uniform-mcts" && !isModelLoaded(id));
}

function shortCkptLabel(ckptId) {
  const id = ckptId || appState?.settings?.checkpoint || "uniform-mcts";
  if (id === "uniform-mcts") return "Uniform MCTS";
  const found = (manifest?.checkpoints || []).find((c) => c.id === id);
  if (found && found.short_label) return found.short_label;
  return id;
}

function updateMatchSummary() {
  const summaryEl = el("match-summary-text");
  if (!summaryEl || !appState) return;
  const sideMap = {
    white: "White",
    black: "Black",
    both: "Human vs Human",
    none: "AI vs AI",
  };
  const side = el("sel-side")?.value || appState.settings?.human_side || "white";
  const ckpt = el("sel-checkpoint")?.value || appState.settings?.checkpoint || "uniform-mcts";
  const sims = Number(el("rng-sims")?.value || appState.settings?.simulations || 100);
  const temp = Number(el("rng-temp")?.value ?? appState.settings?.temperature ?? 0);
  const parts = [sideMap[side] || side, shortCkptLabel(ckpt), `${sims} sims`];
  if (temp > 0.001) parts.push(`T=${temp.toFixed(2)}`);
  summaryEl.textContent = parts.join(" · ");
}

function openSettingsModal() {
  const modal = el("settings-modal");
  if (!modal) return;
  modal.classList.remove("hidden");
}

function closeSettingsModal() {
  const modal = el("settings-modal");
  if (!modal) return;
  modal.classList.add("hidden");
}

function openDownloadModal(reasonText, onReady = null) {
  const modal = el("download-modal");
  if (!modal) return;
  closeSettingsModal();
  const entry = getNeuralCheckpointEntry(el("sel-checkpoint")?.value);
  const tag = manifest?.model_tag || "v5";
  const name = entry ? entry.short_label : `${tag} AI`;
  const sizeLabel = entry ? entry.fp16_size_label : "10.6 MB";
  const reason = reasonText || "start playing";
  el("dl-modal-msg").textContent = `A neural-network checkpoint (${name}, ${sizeLabel}) needs to be downloaded before you can ${reason}. It runs locally in your browser via WASM SIMD and is cached for future visits.`;
  const confirmBtn = el("btn-dl-modal-confirm");
  confirmBtn.disabled = false;
  confirmBtn.textContent = `Download & Load ${name} (${sizeLabel})`;
  el("btn-dl-modal-uniform").disabled = false;
  el("btn-dl-modal-cancel").disabled = false;
  if (!modelLoading) {
    el("dl-modal-progress-wrap").classList.add("hidden");
    el("dl-modal-progress-fill").style.width = "0%";
    el("dl-modal-progress-text").textContent = `0.0 / ${sizeLabel} (0%)`;
  }
  pendingDownloadAction = onReady;
  modal.classList.remove("hidden");
}

function closeDownloadModal(force = false) {
  if (modelLoading && !force) return;
  const modal = el("download-modal");
  if (!modal) return;
  modal.classList.add("hidden");
  pendingDownloadAction = null;
}

function initTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });
      if (target === "train") {
        ensureTrainingMetricsLoaded();
      }
    });
  });
}

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

// ============================================================
// Model Loader with Streaming Progress + Browser Cache API
// ============================================================

async function ensureModelLoaded(ckptId = null) {
  const entry = getNeuralCheckpointEntry(ckptId);
  if (!entry) return false;
  if (isModelLoaded(entry.id)) return true;
  if (modelLoading) return false;

  modelLoading = true;
  const loadBtn = el("btn-load-model");
  const progWrap = el("model-progress-wrap");
  const progFill = el("model-progress-fill");
  const progText = el("model-progress-text");
  const dlWrap = el("dl-modal-progress-wrap");
  const dlFill = el("dl-modal-progress-fill");
  const dlText = el("dl-modal-progress-text");
  const dlConfirm = el("btn-dl-modal-confirm");
  const dlUniform = el("btn-dl-modal-uniform");
  const dlCancel = el("btn-dl-modal-cancel");
  const badge = el("model-status-badge");
  const topPill = el("topbar-model-pill");
  const totalBytes = entry.fp16_size_bytes || 11095050;

  const setProgress = (pct, txt) => {
    progFill.style.width = `${pct}%`;
    progText.textContent = txt;
    if (dlFill) dlFill.style.width = `${pct}%`;
    if (dlText) dlText.textContent = txt;
  };

  loadBtn.disabled = true;
  loadBtn.textContent = `Downloading ${entry.short_label}...`;
  if (dlConfirm) {
    dlConfirm.disabled = true;
    dlConfirm.textContent = `Downloading ${entry.short_label}...`;
  }
  if (dlUniform) dlUniform.disabled = true;
  if (dlCancel) dlCancel.disabled = true;
  progWrap.classList.remove("hidden");
  if (dlWrap) dlWrap.classList.remove("hidden");
  setProgress(0, `0.0 / ${entry.fp16_size_label} (0%)`);
  badge.textContent = `Loading · ${entry.fp16_size_label}`;
  badge.className = "pill loading";
  topPill.textContent = `Loading ${entry.fp16_size_label}...`;
  topPill.className = "pill loading";

  try {
    let buffer = null;
    let fromCache = false;

    if (typeof caches !== "undefined") {
      try {
        const cache = await caches.open(MODEL_CACHE_NAME);
        const cachedResp = await cache.match(entry.fp16_url);
        if (cachedResp) {
          buffer = await cachedResp.arrayBuffer();
          fromCache = true;
          setProgress(100, `${entry.fp16_size_label} (from cache)`);
        }
      } catch (_err) {
        // Cache API unavailable (e.g. strict privacy mode) — fall back to network fetch
      }
    }

    if (!buffer) {
      const resp = await fetch(entry.fp16_url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} while downloading ${entry.fp16_filename}`);
      const contentLen = Number(resp.headers.get("content-length")) || totalBytes;
      if (resp.body && typeof resp.body.getReader === "function") {
        const reader = resp.body.getReader();
        const chunks = [];
        let received = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          received += value.byteLength;
          const pct = Math.min(99, Math.round((received / contentLen) * 100));
          setProgress(pct, `${fmtMiB(received)} / ${fmtMiB(contentLen)} (${pct}%)`);
          badge.textContent = `Loading ${fmtMiB(received)} / ${fmtMiB(contentLen)}`;
        }
        const merged = new Uint8Array(received);
        let offset = 0;
        for (const chunk of chunks) {
          merged.set(chunk, offset);
          offset += chunk.byteLength;
        }
        buffer = merged.buffer;
      } else {
        buffer = await resp.arrayBuffer();
      }

      if (typeof caches !== "undefined") {
        try {
          const cache = await caches.open(MODEL_CACHE_NAME);
          await cache.put(entry.fp16_url, new Response(buffer.slice(0), { headers: { "Content-Type": "application/octet-stream" } }));
        } catch (_err) {
          // ignore cache write failure
        }
      }
    }

    setProgress(100, `Initializing WASM SIMD engine...`);

    const res = await workerCall("load_model", { model_id: entry.id, buffer }, [buffer]);
    appState = res.state;
    const modeLabel = res.simd_enabled ? "WASM SIMD" : "JS Fallback";
    el("model-cache-hint").textContent = `${fromCache ? "Loaded from browser cache" : "Cached for offline reuse"} · unpacked in ${res.unpack_ms} ms (${modeLabel})`;
    renderAll();
    return true;
  } catch (err) {
    console.error("Failed to load model:", err);
    setProgress(0, `Error: ${err.message}`);
    badge.textContent = "Load Failed";
    badge.className = "pill";
    topPill.textContent = "Load Failed";
    topPill.className = "pill";
    loadBtn.disabled = false;
    loadBtn.textContent = `Retry Load (${entry.fp16_size_label})`;
    if (dlConfirm) {
      dlConfirm.disabled = false;
      dlConfirm.textContent = `Retry Download (${entry.fp16_size_label})`;
    }
    if (dlUniform) dlUniform.disabled = false;
    if (dlCancel) dlCancel.disabled = false;
    return false;
  } finally {
    modelLoading = false;
  }
}

function renderModelPanel() {
  const entry = getNeuralCheckpointEntry();
  if (!entry) return;
  el("model-title").textContent = `${entry.short_label} · 8L d=256 Transformer`;
  el("model-subtitle").textContent = `${entry.elapsed_hours}h · ${Number(entry.total_games || 0).toLocaleString()} games · ${(entry.num_parameters / 1e6).toFixed(2)}M params · ${(entry.flops_per_pos / 1e6).toFixed(1)} MFLOPs/pos`;

  const tag = manifest?.model_tag || "v5";
  const ptText = `Download ${tag} Checkpoint (.pt · ${entry.pt_size_label})`;
  const binText = `Download Browser Weights (.bin fp16 · ${entry.fp16_size_label})`;
  ["btn-dl-pt", "btn-dl-pt-train"].forEach((id) => {
    const a = el(id);
    if (a) {
      a.href = entry.pt_url;
      a.download = entry.pt_filename;
      a.textContent = ptText;
    }
  });
  ["btn-dl-bin", "btn-dl-bin-train"].forEach((id) => {
    const a = el(id);
    if (a) {
      a.href = entry.fp16_url;
      a.download = entry.fp16_filename;
      a.textContent = binText;
    }
  });

  if (modelLoading) return;
  const loadBtn = el("btn-load-model");
  const badge = el("model-status-badge");
  const topPill = el("topbar-model-pill");
  const progWrap = el("model-progress-wrap");
  const loaded = isModelLoaded(entry.id);
  const simdLabel = appState?.model_status?.simd_enabled ? "WASM SIMD" : "JS Fallback";

  if (loaded) {
    loadBtn.disabled = true;
    loadBtn.textContent = `${tag} Loaded in Browser (${entry.fp16_size_label})`;
    badge.textContent = `Active · ${simdLabel}`;
    badge.className = "pill running";
    topPill.textContent = `${tag} Ready · ${simdLabel}`;
    topPill.className = "pill pill-btn running";
    progWrap.classList.add("hidden");
  } else {
    loadBtn.disabled = false;
    loadBtn.textContent = `Load ${tag} AI in Browser (${entry.fp16_size_label})`;
    badge.textContent = "Not Loaded · 0 MB";
    badge.className = "pill";
    topPill.textContent = `${tag} Not Loaded · ${entry.fp16_size_label}`;
    topPill.className = "pill pill-btn";
  }
}

// ============================================================
// Board Rendering & Pointer Interaction
// ============================================================

function legalTargetsFrom(sq) {
  if (!appState || !appState.legal_moves) return new Set();
  const s = new Set();
  for (const m of appState.legal_moves) if (m.from_sq === sq) s.add(m.to_sq);
  return s;
}

function pieceBelongsToSideToMove(ch) {
  if (!ch || ch === "." || !appState) return false;
  const isWhitePiece = ch === ch.toUpperCase();
  return appState.player_to_move === "white" ? isWhitePiece : !isWhitePiece;
}

function canHumanMoveNow() {
  if (!appState || appState.termination || aiBusy || modelLoading) return false;
  return appState.settings.human_side !== "none";
}

function shouldAiMoveNow() {
  if (!appState || appState.termination || aiBusy) return false;
  const side = appState.settings.human_side;
  if (side === "none") return true;
  if (side === "both") return false;
  return side !== appState.player_to_move;
}

function displayToSq(col, row) {
  const x = flipped ? 5 - col : col;
  const y = flipped ? row : 5 - row;
  return y * 6 + x;
}

function sqToDisplay(sq) {
  const x = sq % 6;
  const y = Math.floor(sq / 6);
  return { col: flipped ? 5 - x : x, row: flipped ? y : 5 - y };
}

function clientToSquare(clientX, clientY) {
  const svg = el("board-container").querySelector("svg");
  if (!svg) return null;
  const rect = svg.getBoundingClientRect();
  const relX = (clientX - rect.left) / rect.width;
  const relY = (clientY - rect.top) / rect.height;
  if (relX < 0 || relX >= 1 || relY < 0 || relY >= 1) return null;
  return displayToSq(Math.floor(relX * 6), Math.floor(relY * 6));
}

function renderBoard() {
  const container = el("board-container");
  container.innerHTML = "";
  if (!appState) return;

  const size = 600;
  const sqSize = size / 6;
  const svg = svgEl("svg", { viewBox: `0 0 ${size} ${size}`, class: "board-svg" });

  const defs = svgEl("defs");
  const pieceShadow = svgEl("filter", { id: "pieceShadow", x: "-15%", y: "-15%", width: "130%", height: "135%" });
  pieceShadow.appendChild(svgEl("feDropShadow", { dx: 0, dy: 1.4, stdDeviation: 1.1, "flood-color": "#000000", "flood-opacity": 0.32 }));
  defs.appendChild(pieceShadow);

  const grad = svgEl("radialGradient", { id: "kingDangerGrad", cx: "50%", cy: "50%", r: "55%" });
  grad.appendChild(svgEl("stop", { offset: "0%", "stop-color": "#ff3b30", "stop-opacity": "0.85" }));
  grad.appendChild(svgEl("stop", { offset: "100%", "stop-color": "#ff3b30", "stop-opacity": "0.0" }));
  defs.appendChild(grad);

  const arrowMarker = svgEl("marker", { id: "previewArrowHead", markerWidth: 8, markerHeight: 8, refX: 5.5, refY: 3, orient: "auto" });
  arrowMarker.appendChild(svgEl("path", { d: "M0,0 L0,6 L6,3 z", fill: "#58a6ff" }));
  defs.appendChild(arrowMarker);
  svg.appendChild(defs);

  if (selectedSq !== null && (appState.termination || !pieceBelongsToSideToMove(appState.squares[selectedSq]))) {
    selectedSq = null;
  }
  const targets = selectedSq !== null ? legalTargetsFrom(selectedSq) : new Set();
  const last = appState.last_move;
  const dangerWhite = appState.king_in_danger?.white ? appState.king_sq?.white : null;
  const dangerBlack = appState.king_in_danger?.black ? appState.king_sq?.black : null;

  for (let row = 0; row < 6; row++) {
    for (let col = 0; col < 6; col++) {
      const sq = displayToSq(col, row);
      const x = sq % 6;
      const y = Math.floor(sq / 6);
      const isLight = (x + y) % 2 === 1;
      const px = col * sqSize;
      const py = row * sqSize;

      svg.appendChild(svgEl("rect", { x: px, y: py, width: sqSize, height: sqSize, fill: isLight ? "var(--sq-light)" : "var(--sq-dark)" }));
      if (last && (last.from_sq === sq || last.to_sq === sq)) {
        svg.appendChild(svgEl("rect", { x: px, y: py, width: sqSize, height: sqSize, fill: "var(--sq-last)" }));
      }
      if (sq === selectedSq) {
        svg.appendChild(svgEl("rect", { x: px, y: py, width: sqSize, height: sqSize, fill: "var(--sq-sel)" }));
      }
      if (sq === dangerWhite || sq === dangerBlack) {
        svg.appendChild(svgEl("rect", { x: px, y: py, width: sqSize, height: sqSize, fill: "url(#kingDangerGrad)" }));
      }

      if (col === 0) {
        const rankTxt = svgEl("text", { x: px + 6, y: py + 16, "font-size": 12, "font-weight": 700, fill: isLight ? "#6b4f35" : "#efe2cd" });
        rankTxt.textContent = String(y + 1);
        svg.appendChild(rankTxt);
      }
      if (row === 5) {
        const fileTxt = svgEl("text", { x: px + sqSize - 14, y: py + sqSize - 6, "font-size": 12, "font-weight": 700, fill: isLight ? "#6b4f35" : "#efe2cd" });
        fileTxt.textContent = FILES[x];
        svg.appendChild(fileTxt);
      }

      const ch = appState.squares[sq];
      if (ch && ch !== "." && sq !== dragFromSq) {
        const pad = sqSize * 0.07;
        const scale = (sqSize - pad * 2) / 45;
        const pieceGroup = svgEl("g", {
          transform: `translate(${(px + pad).toFixed(2)}, ${(py + pad).toFixed(2)}) scale(${scale.toFixed(4)})`,
          filter: "url(#pieceShadow)",
          style: "cursor: grab;",
        });
        pieceGroup.appendChild(createPieceSvgGroup(ch));
        svg.appendChild(pieceGroup);
      }

      if (targets.has(sq)) {
        const hasEnemy = ch && ch !== ".";
        if (hasEnemy) {
          svg.appendChild(svgEl("circle", { cx: px + sqSize / 2, cy: py + sqSize / 2, r: sqSize * 0.42, fill: "none", stroke: "rgba(76, 154, 255, 0.72)", "stroke-width": 7 }));
        } else {
          svg.appendChild(svgEl("circle", { cx: px + sqSize / 2, cy: py + sqSize / 2, r: sqSize * 0.16, fill: "rgba(30, 35, 45, 0.42)" }));
        }
      }
    }
  }

  if (hoveredMove) {
    const fPos = sqToDisplay(hoveredMove.from_sq);
    const tPos = sqToDisplay(hoveredMove.to_sq);
    svg.appendChild(
      svgEl("line", {
        x1: (fPos.col + 0.5) * sqSize,
        y1: (fPos.row + 0.5) * sqSize,
        x2: (tPos.col + 0.5) * sqSize,
        y2: (tPos.row + 0.5) * sqSize,
        stroke: "rgba(88, 166, 255, 0.88)",
        "stroke-width": 10,
        "stroke-linecap": "round",
        "marker-end": "url(#previewArrowHead)",
        "pointer-events": "none",
      })
    );
  }

  svg.addEventListener("pointerdown", onBoardPointerDown);
  container.appendChild(svg);
}

function removeDragGhost() {
  if (dragGhostEl) {
    dragGhostEl.remove();
    dragGhostEl = null;
  }
}

function clearBoardInteractionState() {
  selectedSq = null;
  hoveredMove = null;
  dragFromSq = null;
  removeDragGhost();
  const tip = el("debug-tooltip");
  if (tip) tip.classList.add("hidden");
}

function onBoardPointerDown(evt) {
  if (!canHumanMoveNow()) return;
  evt.preventDefault();
  if (needsCheckpointDownload()) {
    openDownloadModal("start playing against the AI", null);
    return;
  }
  const sq = clientToSquare(evt.clientX, evt.clientY);
  if (sq === null) return;

  if (selectedSq !== null && legalTargetsFrom(selectedSq).has(sq)) {
    const fromSq = selectedSq;
    selectedSq = null;
    commitHumanMove(fromSq, sq);
    return;
  }

  const ch = appState.squares[sq];
  if (!pieceBelongsToSideToMove(ch)) {
    selectedSq = null;
    renderBoard();
    return;
  }

  selectedSq = sq;
  dragFromSq = sq;
  renderBoard();

  dragGhostEl = document.createElement("div");
  dragGhostEl.style.position = "fixed";
  dragGhostEl.style.left = `${evt.clientX}px`;
  dragGhostEl.style.top = `${evt.clientY}px`;
  dragGhostEl.style.width = "74px";
  dragGhostEl.style.height = "74px";
  dragGhostEl.style.transform = "translate(-50%, -55%)";
  dragGhostEl.style.pointerEvents = "none";
  dragGhostEl.style.zIndex = "999";
  dragGhostEl.style.filter = "drop-shadow(0 4px 8px rgba(0, 0, 0, 0.55))";
  const ghostSvg = svgEl("svg", { viewBox: "0 0 45 45", width: 74, height: 74 });
  ghostSvg.appendChild(createPieceSvgGroup(ch));
  dragGhostEl.appendChild(ghostSvg);
  document.body.appendChild(dragGhostEl);

  const onMove = (e) => {
    if (dragGhostEl) {
      dragGhostEl.style.left = `${e.clientX}px`;
      dragGhostEl.style.top = `${e.clientY}px`;
    }
  };
  const onUp = (e) => {
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    window.removeEventListener("pointercancel", onUp);
    removeDragGhost();
    const dropSq = e.type === "pointercancel" ? null : clientToSquare(e.clientX, e.clientY);
    const fromSq = dragFromSq;
    dragFromSq = null;
    if (dropSq !== null && dropSq !== fromSq && legalTargetsFrom(fromSq).has(dropSq)) {
      selectedSq = null;
      commitHumanMove(fromSq, dropSq);
    } else {
      renderBoard();
    }
  };
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  window.addEventListener("pointercancel", onUp);
}

async function commitHumanMove(fromSq, toSq) {
  clearBoardInteractionState();
  try {
    appState = await workerCall("move", { node_id: appState.current_node_id, from_sq: fromSq, to_sq: toSq });
    renderAll();
    if (shouldAiMoveNow()) {
      await triggerAiMove();
    }
  } catch (err) {
    console.error(err);
    renderBoard();
  }
}

async function triggerAiMove() {
  if (!appState || appState.termination || aiBusy) return;
  clearBoardInteractionState();
  renderBoard();
  const selCkpt = el("sel-checkpoint").value || appState.settings.checkpoint;
  if (needsCheckpointDownload(selCkpt)) {
    openDownloadModal("run Force AI Move", () => triggerAiMove());
    return;
  }
  aiBusy = true;
  renderStatus();
  try {
    appState = await workerCall("ai_move", {
      node_id: appState.current_node_id,
      checkpoint: selCkpt,
      simulations: Number(el("rng-sims").value),
      c_puct: Number(el("rng-cpuct").value),
      temperature: Number(el("rng-temp").value),
    });
    clearBoardInteractionState();
    renderAll();
  } catch (err) {
    console.error(err);
  } finally {
    aiBusy = false;
    renderStatus();
  }
  if (appState.settings.human_side === "none" && !appState.termination) {
    setTimeout(triggerAiMove, 180);
  }
}

async function triggerAnalyze() {
  if (!appState || aiBusy) return;
  clearBoardInteractionState();
  renderBoard();
  const selCkpt = el("sel-checkpoint").value || appState.settings.checkpoint;
  if (needsCheckpointDownload(selCkpt)) {
    openDownloadModal("analyze this position", () => triggerAnalyze());
    return;
  }
  aiBusy = true;
  renderStatus();
  el("mcts-meta").textContent = "Searching MCTS branches...";
  try {
    appState = await workerCall("analyze", {
      node_id: appState.current_node_id,
      checkpoint: selCkpt,
      simulations: Number(el("rng-sims").value),
      c_puct: Number(el("rng-cpuct").value),
    });
    clearBoardInteractionState();
    renderAll();
  } catch (err) {
    el("mcts-meta").textContent = `Error: ${err.message}`;
  } finally {
    aiBusy = false;
    renderStatus();
  }
}

// ============================================================
// Status, Eval Bar, MCTS Explorer, Variation Tree, Checkpoints
// ============================================================

function renderStatus() {
  const banner = el("status-banner");
  const dot = el("turn-indicator");
  const text = el("status-text");
  const danger = el("danger-pill");
  if (!appState) return;

  el("fen-readout").textContent = appState.fen6;
  el("fen-readout").title = appState.fen6;
  dot.className = `turn-dot ${appState.player_to_move}`;

  if (appState.termination) {
    banner.classList.add("terminal");
    text.textContent = appState.termination.label;
    danger.classList.add("hidden");
  } else {
    banner.classList.remove("terminal");
    const sideLabel = appState.player_to_move === "white" ? "White" : "Black";
    text.textContent = aiBusy ? `${sideLabel} thinking (MCTS)...` : `${sideLabel} to move`;
    const inDanger = appState.king_in_danger?.white || appState.king_in_danger?.black;
    danger.classList.toggle("hidden", !inDanger);
  }
}

function renderEvalBar() {
  const fill = el("eval-bar-white");
  const label = el("eval-label");
  const dbg = appState?.debug_eval;
  let wp = null;
  if (appState?.mcts && appState.mcts.fen6 === appState.fen6 && typeof appState.mcts.root_win_prob_white === "number") {
    wp = appState.mcts.root_win_prob_white;
  } else if (typeof dbg?.inherited_mcts_q === "number") {
    const qWhite = appState.player_to_move === "white" ? dbg.inherited_mcts_q : -dbg.inherited_mcts_q;
    wp = 0.5 * (qWhite + 1);
  } else if (typeof dbg?.one_ply_value_white === "number") {
    wp = 0.5 * (dbg.one_ply_value_white + 1);
  } else if (typeof dbg?.nn_value_white === "number") {
    wp = 0.5 * (dbg.nn_value_white + 1);
  }
  if (typeof wp === "number") {
    const pct = Math.max(2, Math.min(98, Math.round(wp * 100)));
    fill.style.height = `${pct}%`;
    label.textContent = `${pct}%`;
  } else {
    fill.style.height = "50%";
    label.textContent = "50%";
  }
}

function renderMctsBranchNode(branch, pathKey, playedUci, aiPickUci = null) {
  const wrap = document.createElement("div");
  wrap.className = "mcts-node";

  const hasKids = branch.children && branch.children.length > 0;
  const isOpen = expandedMctsPaths.has(pathKey);
  const isPlayed = branch.move_uci === playedUci;
  const isAiPick = !playedUci && aiPickUci !== null && branch.move_uci === aiPickUci;
  const row = document.createElement("div");
  row.className = "mcts-row" + (isPlayed ? " played" : isAiPick ? " aipick" : "");

  const toggle = document.createElement("span");
  toggle.className = "mcts-toggle";
  toggle.textContent = hasKids ? (isOpen ? "▾" : "▸") : "·";

  const mvWrap = document.createElement("span");
  mvWrap.className = "mcts-move-wrap";
  const mv = document.createElement("span");
  mv.className = "mcts-move";
  mv.textContent = branch.notation;
  mvWrap.appendChild(mv);
  if (isPlayed) {
    const b = document.createElement("span");
    b.className = "mcts-badge played";
    b.textContent = "Played";
    mvWrap.appendChild(b);
  } else if (isAiPick) {
    const b = document.createElement("span");
    b.className = "mcts-badge aipick";
    b.textContent = "AI Pick";
    mvWrap.appendChild(b);
  }

  const barWrap = document.createElement("div");
  barWrap.className = "visit-bar-wrap";
  const bar = document.createElement("div");
  bar.className = "visit-bar";
  const fill = document.createElement("span");
  fill.style.width = `${Math.round((branch.visit_share || 0) * 100)}%`;
  bar.appendChild(fill);
  const vTxt = document.createElement("span");
  vTxt.className = "mcts-visits";
  vTxt.textContent = `${branch.visits} (${Math.round((branch.visit_share || 0) * 100)}%)`;
  barWrap.append(bar, vTxt);

  const qEl = document.createElement("span");
  if (!branch.visits || branch.visits === 0) {
    qEl.className = "mcts-q unvisited";
    qEl.textContent = "unvisited";
  } else {
    const q = branch.q_value || 0;
    qEl.className = "mcts-q " + (q > 0.05 ? "pos" : q < -0.05 ? "neg" : "neu");
    qEl.textContent = `${q >= 0 ? "+" : ""}${q.toFixed(2)} (${Math.round((branch.win_prob ?? 0.5) * 100)}% win)`;
  }

  const pEl = document.createElement("span");
  pEl.className = "mcts-prior";
  pEl.textContent = `Prior ${Math.round((branch.prior || 0) * 100)}%`;

  row.append(toggle, mvWrap, barWrap, qEl, pEl);
  wrap.appendChild(row);

  if (branch.pv && branch.pv.length > 0) {
    const pv = document.createElement("div");
    pv.className = "mcts-pv";
    pv.textContent = `Line: ${branch.pv.join(" ")}${branch.termination_label ? ` [${branch.termination_label}]` : ""}`;
    wrap.appendChild(pv);
  }

  if (hasKids) {
    const childrenBox = document.createElement("div");
    childrenBox.className = "mcts-children" + (isOpen ? "" : " hidden");
    branch.children.forEach((kid, idx) => {
      childrenBox.appendChild(renderMctsBranchNode(kid, `${pathKey}.${idx}`, null, null));
    });
    wrap.appendChild(childrenBox);
    row.addEventListener("click", () => {
      if (expandedMctsPaths.has(pathKey)) expandedMctsPaths.delete(pathKey);
      else expandedMctsPaths.add(pathKey);
      toggle.textContent = expandedMctsPaths.has(pathKey) ? "▾" : "▸";
      childrenBox.classList.toggle("hidden", !expandedMctsPaths.has(pathKey));
    });
  }
  return wrap;
}

function renderMctsTree() {
  const box = el("mcts-tree-view");
  const meta = el("mcts-meta");
  box.innerHTML = "";
  const mcts = appState?.mcts;
  if (!mcts || !mcts.branches) {
    meta.textContent = "No search data";
    box.innerHTML = '<p class="empty-hint">No MCTS search data for this board yet. Click <strong>Analyze Position</strong> to inspect candidate branches.</p>';
    return;
  }
  const s = mcts.stats;
  meta.textContent = s
    ? `${mcts.checkpoint} · ${mcts.root_visits} total sims · ${s.sims_per_sec} sims/s · ${s.elapsed_ms}ms`
    : `${mcts.checkpoint} · ${mcts.root_visits} total sims`;
  const played = mcts.played_move_uci || null;
  const temp = Number(el("rng-temp")?.value || 0);
  const topBranch = mcts.branches.find((b) => b.visits > 0) || null;
  const aiPickUci = !played && temp <= 0.001 && topBranch ? topBranch.move_uci : null;
  mcts.branches.forEach((b, i) => box.appendChild(renderMctsBranchNode(b, `b${i}`, played, aiPickUci)));
}

function renderVariationBranch(nodeId, nodes, activeSet, currentId) {
  const wrap = document.createElement("div");
  wrap.className = "var-branch";
  const line = document.createElement("div");
  line.className = "var-line";

  let curId = nodeId;
  while (curId) {
    const n = nodes[curId];
    if (!n) break;
    const chip = document.createElement("button");
    chip.className = "move-chip" + (activeSet.has(n.id) ? " on-line" : "") + (n.id === currentId ? " current" : "");
    chip.textContent = n.move_label;
    chip.title = n.fen6;
    chip.addEventListener("click", async () => {
      appState = await workerCall("select_node", { node_id: n.id });
      clearBoardInteractionState();
      expandedMctsPaths.clear();
      renderAll();
    });
    line.appendChild(chip);

    if (n.children_ids.length === 0) break;
    if (n.children_ids.length === 1) {
      curId = n.children_ids[0];
    } else {
      wrap.appendChild(line);
      const sub = document.createElement("div");
      sub.className = "var-sub";
      n.children_ids.slice(1).forEach((forkId) => sub.appendChild(renderVariationBranch(forkId, nodes, activeSet, currentId)));
      wrap.appendChild(sub);
      wrap.appendChild(renderVariationBranch(n.children_ids[0], nodes, activeSet, currentId));
      return wrap;
    }
  }
  wrap.appendChild(line);
  return wrap;
}

function renderVariationTree() {
  const box = el("variation-tree-view");
  box.innerHTML = "";
  const vt = appState?.variation_tree;
  if (!vt) return;
  const activeSet = new Set(vt.active_line_ids || []);
  box.appendChild(renderVariationBranch(vt.root_id, vt.nodes, activeSet, appState.current_node_id));
}

function formatCheckpointTs(tsSeconds, shortOnly = false) {
  if (!tsSeconds || tsSeconds <= 0) return "";
  const d = new Date(tsSeconds * 1000);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  if (shortOnly) return `· ${months[d.getMonth()]} ${d.getDate()} ${hh}:${mm}`;
  return `${months[d.getMonth()]} ${d.getDate()} ${hh}:${mm}`;
}

function renderCheckpoints() {
  const sel = el("sel-checkpoint");
  const prev = sel.value || appState?.settings?.checkpoint;
  sel.innerHTML = "";
  (manifest?.checkpoints || appState?.checkpoints || []).forEach((c) => {
    const opt = document.createElement("option");
    opt.value = c.id || c.name;
    opt.textContent = c.label;
    sel.appendChild(opt);
  });
  if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
  const badge = el("ckpt-published");
  const found = (manifest?.checkpoints || []).find((c) => c.id === sel.value);
  badge.textContent = found && found.modified_ts ? formatCheckpointTs(found.modified_ts, true) : "";
}

// ============================================================
// Policy Prediction & Q-Value Debugger + Eval Timeline
// ============================================================

function renderPolicyQDebugger() {
  const wrap = el("debug-policy-q-chart");
  const summary = el("debug-eval-summary");
  const qBadge = el("debug-q-source");
  const statsEl = el("debug-eval-stats");
  const tip = el("debug-tooltip");
  wrap.innerHTML = "";
  tip.classList.add("hidden");

  const dbg = appState?.debug_eval;
  if (!dbg) return;
  const rawSource = dbg.q_source || "";
  const lowerSrc = rawSource.toLowerCase();
  if (lowerSrc.includes("inherited")) {
    qBadge.textContent = `Inherited MCTS (${dbg.inherited_mcts_visits} sims)`;
  } else if (lowerSrc.includes("mcts")) {
    const sims = dbg.mcts_root_visits ?? dbg.inherited_mcts_visits;
    qBadge.textContent = sims != null ? `MCTS Search (${sims} sims)` : "MCTS Search";
  } else if (lowerSrc.includes("terminal")) {
    qBadge.textContent = "Game Over";
  } else {
    qBadge.textContent = "1-Turn Lookahead";
  }

  const moves = dbg.moves || [];
  if (!moves.length) {
    summary.textContent = `${dbg.checkpoint} · Game Over (Score: ${Number(dbg.nn_value || 0).toFixed(2)})`;
    wrap.innerHTML = '<p class="empty-hint" style="padding:12px;">No legal moves at this position.</p>';
    renderEvalTimeline();
    return;
  }

  const temp = Number(el("rng-temp")?.value || 0);
  const targetSims = Number(el("rng-sims")?.value || 100);
  const hasMctsBars = moves.some((m) => m.mcts_visit_share != null);
  const hasVisitedMcts = moves.some((m) => (m.mcts_visits || 0) > 0);
  const aiPickUci = dbg.ai_pick_uci || (hasVisitedMcts ? moves[0].move_uci : null);
  const pickMove = aiPickUci ? moves.find((m) => m.move_uci === aiPickUci) : null;
  const existingBoardSims = lowerSrc.includes("inherited")
    ? Math.max(0, (dbg.inherited_mcts_visits || 0) - 1)
    : lowerSrc.includes("mcts")
      ? Math.max(0, (dbg.mcts_root_visits || 0) - 1)
      : 0;
  const extraSims = Math.max(0, targetSims - existingBoardSims);

  const fmtSigned = (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(2)}`;
  const sideLabel = dbg.player_to_move === "white" ? "White" : "Black";
  const topP = [...moves].sort((a, b) => b.policy_prob - a.policy_prob)[0];
  const topQ = [...moves].sort((a, b) => b.effective_q - a.effective_q)[0];
  const tag = manifest?.model_tag || "v5";
  const fallbackNote = dbg.checkpoint === "uniform-mcts" && appState?.settings?.checkpoint !== "uniform-mcts" ? ` (load ${tag} for neural priors)` : "";
  const onePlyStr = typeof dbg.one_ply_value === "number" ? ` · 1-Turn: ${fmtSigned(dbg.one_ply_value)}` : "";
  let pickHint = "";
  if (hasVisitedMcts && temp > 0.001) {
    pickHint = ` · Force AI Move → sampling MCTS % (T=${temp.toFixed(2)})`;
  } else if (pickMove) {
    const extraTxt = extraSims > 0 ? `, +${extraSims} sims on click` : "";
    pickHint = ` · Force AI Move → ${pickMove.notation} (${Math.round((pickMove.mcts_visit_share || 0) * 100)}% visits, ${pickMove.mcts_visits} visits${extraTxt})`;
  } else {
    pickHint = " · No MCTS on this board yet — click Analyze Position to preview AI Pick";
  }
  summary.textContent = `${dbg.checkpoint}${fallbackNote} · ${sideLabel}'s turn · Instant Guess: ${fmtSigned(dbg.nn_value)}${onePlyStr}${pickHint}`;
  statsEl.textContent = `Top Pick: ${topP.notation} (${(topP.policy_prob * 100).toFixed(1)}%) · Best Score: ${topQ.notation} (${fmtSigned(topQ.effective_q)})`;

  const colW = 62;
  const padL = 44;
  const padR = 16;
  const svgW = Math.max(680, padL + padR + moves.length * colW);
  const pTop = 32;
  const pH = 90;
  const midGap = 24;
  const qTop = pTop + pH + midGap;
  const qH = 104;
  const qZeroY = qTop + qH / 2;
  const svgH = qTop + qH + 34;

  const svg = svgEl("svg", { viewBox: `0 0 ${svgW} ${svgH}`, style: `width:100%;min-width:${Math.min(svgW, 680)}px;height:${svgH}px;display:block;` });
  const maxProb = Math.max(0.2, ...moves.map((m) => Math.max(m.policy_prob || 0, m.mcts_visit_share || 0)));
  svg.appendChild(svgEl("line", { x1: padL, y1: pTop + pH, x2: svgW - padR, y2: pTop + pH, stroke: "#30363d" }));
  const pTitle = svgEl("text", { x: 4, y: pTop + 10, fill: "#8b949e", "font-size": 10, "font-weight": 600 });
  pTitle.textContent = `${Math.round(maxProb * 100)}%`;
  svg.appendChild(pTitle);
  const pZero = svgEl("text", { x: 18, y: pTop + pH + 3, fill: "#8b949e", "font-size": 10 });
  pZero.textContent = "0%";
  svg.appendChild(pZero);

  svg.appendChild(svgEl("line", { x1: padL, y1: qTop, x2: svgW - padR, y2: qTop, stroke: "#232a35", "stroke-dasharray": "3 3" }));
  svg.appendChild(svgEl("line", { x1: padL, y1: qZeroY, x2: svgW - padR, y2: qZeroY, stroke: "#485261" }));
  svg.appendChild(svgEl("line", { x1: padL, y1: qTop + qH, x2: svgW - padR, y2: qTop + qH, stroke: "#232a35", "stroke-dasharray": "3 3" }));
  [["+1.0", qTop + 4], [" 0.0", qZeroY + 4], ["-1.0", qTop + qH + 3]].forEach(([txt, y]) => {
    const lbl = svgEl("text", { x: 4, y, fill: "#8b949e", "font-size": 10 });
    lbl.textContent = txt;
    svg.appendChild(lbl);
  });

  moves.forEach((m, idx) => {
    const cx = padL + idx * colW + colW / 2;
    const isAiPickCol = aiPickUci !== null && temp <= 0.001 && m.move_uci === aiPickUci;
    const g = svgEl("g", { style: "cursor:pointer;" });
    const bg = svgEl("rect", {
      x: padL + idx * colW + 2,
      y: 2,
      width: colW - 4,
      height: svgH - 4,
      rx: 6,
      fill: isAiPickCol ? "rgba(179, 136, 255, 0.11)" : "transparent",
      stroke: isAiPickCol ? "rgba(179, 136, 255, 0.65)" : "transparent",
      "stroke-width": isAiPickCol ? 1.2 : 0,
    });
    g.appendChild(bg);

    if (isAiPickCol) {
      g.appendChild(svgEl("rect", { x: cx - 22, y: 4, width: 44, height: 14, rx: 4, fill: "#b388ff" }));
      const badgeTxt = svgEl("text", { x: cx, y: 14, "text-anchor": "middle", fill: "#0e1116", "font-size": 8.5, "font-weight": 800 });
      badgeTxt.textContent = "AI PICK";
      g.appendChild(badgeTxt);
    }

    const pRatio = Math.min(1, (m.policy_prob || 0) / maxProb);
    const barH = Math.max(2, pRatio * pH);
    const barW = hasMctsBars ? 14 : 22;
    const pX = hasMctsBars ? cx - 15 : cx - 11;
    g.appendChild(svgEl("rect", { x: pX, y: pTop + pH - barH, width: barW, height: barH, rx: 3, fill: "#4c9aff" }));

    if (hasMctsBars) {
      const pLbl = svgEl("text", { x: cx - 8, y: Math.max(pTop - 2, pTop + pH - barH - 3), "text-anchor": "middle", fill: "#9ecbff", "font-size": 8.5 });
      pLbl.textContent = `${Math.round((m.policy_prob || 0) * 100)}%`;
      g.appendChild(pLbl);

      if ((m.mcts_visits || 0) > 0 && m.mcts_visit_share != null) {
        const mRatio = Math.min(1, m.mcts_visit_share / maxProb);
        const mH = Math.max(2, mRatio * pH);
        g.appendChild(svgEl("rect", { x: cx + 1, y: pTop + pH - mH, width: 14, height: mH, rx: 3, fill: "#b388ff" }));
        const mLbl = svgEl("text", { x: cx + 8, y: Math.max(pTop - 2, pTop + pH - mH - 3), "text-anchor": "middle", fill: "#d2a8ff", "font-size": 8.5, "font-weight": 700 });
        mLbl.textContent = `${Math.round(m.mcts_visit_share * 100)}%`;
        g.appendChild(mLbl);
      }
    } else {
      const pLbl = svgEl("text", { x: cx, y: Math.max(pTop - 2, pTop + pH - barH - 3), "text-anchor": "middle", fill: "#9ecbff", "font-size": 9.5 });
      pLbl.textContent = `${Math.round((m.policy_prob || 0) * 100)}%`;
      g.appendChild(pLbl);
    }

    const q = Math.max(-1, Math.min(1, m.effective_q || 0));
    const qBarH = Math.max(2, Math.abs(q) * (qH / 2));
    const qY = q >= 0 ? qZeroY - qBarH : qZeroY;
    g.appendChild(svgEl("rect", { x: cx - 11, y: qY, width: 22, height: qBarH, rx: 3, fill: q >= 0 ? "#3fb950" : "#f85149" }));

    const qLbl = svgEl("text", { x: cx, y: q >= 0 ? Math.max(qTop - 2, qY - 3) : Math.min(qTop + qH + 11, qY + qBarH + 10), "text-anchor": "middle", fill: q >= 0 ? "#7ee787" : "#ff948d", "font-size": 9 });
    qLbl.textContent = `${q >= 0 ? "+" : ""}${q.toFixed(2)}`;
    g.appendChild(qLbl);

    const mLbl = svgEl("text", { x: cx, y: svgH - 8, "text-anchor": "middle", fill: isAiPickCol ? "#d2a8ff" : "#e6edf3", "font-size": 11, "font-weight": isAiPickCol ? 700 : 600 });
    mLbl.textContent = m.notation;
    g.appendChild(mLbl);

    g.addEventListener("mouseenter", () => {
      bg.setAttribute("fill", isAiPickCol ? "rgba(179, 136, 255, 0.22)" : "rgba(76, 154, 255, 0.14)");
      hoveredMove = m;
      renderBoard();
      let mctsLine = "";
      if (m.mcts_q_value != null && (m.mcts_visits || 0) > 0) {
        mctsLine = `<br>MCTS Visits: <strong>${m.mcts_visits} (${(m.mcts_visit_share * 100).toFixed(1)}%)</strong> · Score: <strong>${m.mcts_q_value >= 0 ? "+" : ""}${m.mcts_q_value.toFixed(3)}</strong>`;
      } else if (hasMctsBars) {
        mctsLine = "<br>MCTS: <em>unvisited (0 visits)</em>";
      }
      const aiTag = isAiPickCol ? ' <span style="color:#d2a8ff;font-weight:700;">· AI Pick</span>' : "";
      tip.innerHTML = `<strong>${m.notation}</strong> (${m.move_uci})${aiTag}<br>Model Pick: <strong>${(m.policy_prob * 100).toFixed(2)}%</strong> · 1-Turn Score: <strong>${m.nn_q_value >= 0 ? "+" : ""}${m.nn_q_value.toFixed(3)}</strong>${mctsLine}`;
      tip.classList.remove("hidden");
    });
    g.addEventListener("mouseleave", () => {
      bg.setAttribute("fill", isAiPickCol ? "rgba(179, 136, 255, 0.11)" : "transparent");
      hoveredMove = null;
      tip.classList.add("hidden");
      renderBoard();
    });
    g.addEventListener("click", () => {
      if (!canHumanMoveNow()) return;
      if (needsCheckpointDownload()) {
        openDownloadModal("start playing against the AI", null);
        return;
      }
      hoveredMove = null;
      selectedSq = null;
      commitHumanMove(m.from_sq, m.to_sq);
    });
    svg.appendChild(g);
  });

  wrap.appendChild(svg);
  renderEvalTimeline();
}

function formatTimelinePoint(p) {
  if (!p) return "";
  const fmt = (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(2)}`;
  const srcMap = { terminal: "Game Over", mcts: "MCTS", "mcts-reuse": "MCTS", "1-ply": "1-Turn Lookahead", nn: "Instant Guess" };
  const srcName = srcMap[p.source] || p.source;
  const srcLabel = p.visits ? `${srcName}, ${p.visits} sims` : srcName;
  const turnLabel = p.ply === 0 ? "Start (Turn 0)" : `${p.move_label} (Turn ${p.ply})`;
  const parts = [`${turnLabel}: Eval ${p.eval_white != null ? fmt(p.eval_white) : "-"} [${srcLabel}]`];
  if (p.one_ply_white != null && p.source !== "1-ply") parts.push(`1-Turn Lookahead ${fmt(p.one_ply_white)}`);
  if (p.nn_raw_white != null) {
    let rawStr = `Instant Guess ${fmt(p.nn_raw_white)}`;
    if (p.eval_white != null && Math.abs(p.eval_white - p.nn_raw_white) >= 0.01) rawStr += ` (diff ${fmt(p.eval_white - p.nn_raw_white)})`;
    parts.push(rawStr);
  }
  return parts.join(" · ");
}

function renderEvalTimeline() {
  const box = el("eval-timeline-chart");
  const statsEl = el("debug-eval-stats");
  box.innerHTML = "";
  const hist = appState?.eval_history || [];
  if (!hist.length) return;

  const w = 960;
  const h = 124;
  const padL = 42;
  const padR = 16;
  const padY = 12;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, style: "width:100%;height:100%;display:block;" });
  const midY = h / 2;
  svg.appendChild(svgEl("line", { x1: padL, y1: padY, x2: w - padR, y2: padY, stroke: "#232a35", "stroke-dasharray": "3 3" }));
  svg.appendChild(svgEl("line", { x1: padL, y1: midY, x2: w - padR, y2: midY, stroke: "#485261" }));
  svg.appendChild(svgEl("line", { x1: padL, y1: h - padY, x2: w - padR, y2: h - padY, stroke: "#232a35", "stroke-dasharray": "3 3" }));
  [["+1.0", padY + 3], [" 0.0", midY + 3], ["-1.0", h - padY + 3]].forEach(([txt, y]) => {
    const t = svgEl("text", { x: 4, y, fill: "#8b949e", "font-size": 10 });
    t.textContent = txt;
    svg.appendChild(t);
  });

  const xForIdx = (idx) => (hist.length === 1 ? (padL + w - padR) / 2 : padL + (idx / (hist.length - 1)) * (w - padL - padR));
  const yForVal = (val) => midY - Math.max(-1, Math.min(1, val)) * (midY - padY);
  const pts = [];
  const rawPts = [];
  hist.forEach((p, idx) => {
    const x = xForIdx(idx);
    if (p.eval_white != null) pts.push({ x, y: yForVal(p.eval_white), p });
    if (p.nn_raw_white != null) rawPts.push({ x, y: yForVal(p.nn_raw_white), p });
  });

  if (rawPts.length >= 2) {
    svg.appendChild(svgEl("polyline", { points: rawPts.map((d) => `${d.x.toFixed(1)},${d.y.toFixed(1)}`).join(" "), fill: "none", stroke: "#3fb950", "stroke-width": 1.7, "stroke-dasharray": "4 3", opacity: 0.85 }));
  }
  if (pts.length >= 2) {
    svg.appendChild(svgEl("polyline", { points: pts.map((d) => `${d.x.toFixed(1)},${d.y.toFixed(1)}`).join(" "), fill: "none", stroke: "#4c9aff", "stroke-width": 2.4 }));
  }

  const currentPt = hist.find((p) => p.node_id === appState.current_node_id);
  const defaultStats = currentPt ? formatTimelinePoint(currentPt) : (statsEl ? statsEl.textContent : "");
  if (statsEl && currentPt) statsEl.textContent = defaultStats;

  pts.forEach(({ x, y, p }) => {
    const isCurrent = p.node_id === appState.current_node_id;
    const isMcts = p.source === "mcts" || p.source === "mcts-reuse";
    const fillCol = isMcts ? "#b388ff" : p.source === "terminal" ? "#3fb950" : "#4c9aff";
    const dot = svgEl("circle", { cx: x, cy: y, r: isCurrent ? 6.0 : 3.8, fill: fillCol, stroke: isCurrent ? "#ffffff" : "#0e1116", "stroke-width": isCurrent ? 1.8 : 1.2, style: "cursor:pointer;" });
    const title = svgEl("title");
    title.textContent = formatTimelinePoint(p);
    dot.appendChild(title);
    dot.addEventListener("mouseenter", () => { if (statsEl) statsEl.textContent = formatTimelinePoint(p); });
    dot.addEventListener("mouseleave", () => { if (statsEl) statsEl.textContent = defaultStats; });
    dot.addEventListener("click", async () => {
      appState = await workerCall("select_node", { node_id: p.node_id });
      clearBoardInteractionState();
      expandedMctsPaths.clear();
      renderAll();
    });
    svg.appendChild(dot);
  });

  box.appendChild(svg);
}

// ============================================================
// Static Training Studio Archive (lazy-loaded JSON)
// ============================================================

async function ensureTrainingMetricsLoaded() {
  if (trainingMetrics || metricsLoading) return;
  metricsLoading = true;
  el("metrics-chart").innerHTML = `<p class="empty-hint" style="padding:16px;">Loading ${manifest?.iteration ? `${manifest.iteration}-epoch ` : ""}training archive...</p>`;
  try {
    const url = manifest?.training_metrics_url || "./data/training_metrics.json";
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    trainingMetrics = await resp.json();
    renderTraining();
  } catch (err) {
    el("metrics-chart").innerHTML = `<p class="empty-hint" style="padding:16px;">Failed to load metrics: ${err.message}</p>`;
  } finally {
    metricsLoading = false;
  }
}

function renderArenaSummary() {
  const box = el("arena-summary-grid");
  if (!box) return;
  box.innerHTML = "";
  const tag = manifest?.model_tag || "v5";
  const matches = manifest?.arena_summary?.matches || [];
  matches.forEach((m) => {
    const card = document.createElement("div");
    card.className = "telemetry-card";
    const gLabel = m.games ? `${m.games}-game Score` : "Score";
    const eloTxt = m.elo_diff >= 0 ? `+${m.elo_diff.toFixed(1)}` : m.elo_diff.toFixed(1);
    card.innerHTML = `
      <h3>${tag} Best vs ${m.opponent}</h3>
      <div class="t-row"><span>${gLabel}</span><strong>${m.score}</strong></div>
      <div class="t-row"><span>Score %</span><strong>${m.score_pct}%</strong></div>
      <div class="t-row"><span>Elo Diff</span><strong>${eloTxt}</strong></div>
    `;
    box.appendChild(card);
  });
}

function renderTraining() {
  renderArenaSummary();
  const metrics = trainingMetrics || [];
  if (!metrics.length) return;
  renderTelemetryCards(metrics[metrics.length - 1]);
  const tbody = el("metrics-tbody");
  tbody.innerHTML = "";
  metrics.slice().reverse().slice(0, 120).forEach((m) => {
    const tr = document.createElement("tr");
    const elapsed = m.total_elapsed_sec != null ? `${m.total_elapsed_sec}s` : `${m.elapsed_sec ?? "-"}s`;
    const freshPl = m.fresh_policy_loss != null ? Number(m.fresh_policy_loss).toFixed(3) : "-";
    const kl = m.policy_kl != null ? Number(m.policy_kl).toFixed(3) : "-";
    const top1 = m.policy_top1_acc != null ? `${(Number(m.policy_top1_acc) * 100).toFixed(1)}%` : "-";
    const freshTop1 = m.fresh_top1_acc != null ? `${(Number(m.fresh_top1_acc) * 100).toFixed(1)}%` : "-";
    const freshWdl = m.fresh_value_loss != null
      ? `${Number(m.fresh_value_loss).toFixed(3)}${m.fresh_value_wdl_acc != null ? ` / ${(Number(m.fresh_value_wdl_acc) * 100).toFixed(1)}%` : ""}`
      : "-";
    const oc = m.outcomes;
    const ex = m.exploration;
    const ro = m.rollouts;
    const wbsText = oc ? `${oc.white_wins}/${oc.black_wins}/${oc.stalemates} (${oc.king_vs_king}·${oc.repetition})` : `${m.white_wins}/${m.black_wins}/${m.draws}`;
    const expText = ex ? `${(ex.model_top1_rate * 100).toFixed(0)}% / ${ex.random_temp_deviations}` : "-";
    const roText = ro ? `${ro.avg_depth} / ${(ro.terminal_leaf_rate * 100).toFixed(0)}% / ${(ro.cache_hit_rate * 100).toFixed(0)}%` : "-";
    tr.innerHTML = `<td>${m.iteration}</td><td>${elapsed}</td><td>${wbsText}</td><td>${expText}</td><td>${roText}</td><td>${Number(m.policy_loss ?? 0).toFixed(3)}</td><td>${freshPl}</td><td>${kl}</td><td>${top1}</td><td>${freshTop1}</td><td>${Number(m.value_loss ?? 0).toFixed(3)}</td><td>${freshWdl}</td>`;
    tbody.appendChild(tr);
  });
  renderMetricsChart(metrics);
}

function renderTelemetryCards(latest) {
  const box = el("epoch-telemetry-cards");
  if (!box || !latest) return;
  box.innerHTML = "";
  const oc = latest.outcomes || {};
  const ex = latest.exploration || {};
  const ro = latest.rollouts || {};
  const pct = (v) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "-");
  const isMseVal = latest.value_head === "spatial_tanh";
  const cards = [
    {
      title: `1. Loss (Iter ${latest.iteration} · ${latest.activation || "silu"})`,
      rows: [
        ["Policy Loss", Number(latest.policy_loss ?? 0).toFixed(4)],
        ["Fresh Policy L", latest.fresh_policy_loss != null ? Number(latest.fresh_policy_loss).toFixed(4) : "-"],
        ["KL Error", latest.policy_kl != null ? Number(latest.policy_kl).toFixed(4) : "-"],
        ...(latest.avg_policy_surprise != null
          ? [["Policy Surprise", `${Number(latest.avg_policy_surprise).toFixed(3)} / ${latest.sampled_policy_surprise != null ? Number(latest.sampled_policy_surprise).toFixed(3) : "-"}`]]
          : []),
        ["Top-1 / Fresh", latest.policy_top1_acc != null ? `${pct(latest.policy_top1_acc)} / ${pct(latest.fresh_top1_acc)}` : "-"],
        [isMseVal ? "Value Loss (MSE)" : "Value L (WDL CE)", Number(latest.value_loss ?? 0).toFixed(4)],
        [isMseVal ? "Fresh MSE / Sign Acc" : "Fresh WDL / Acc", latest.fresh_value_loss != null ? `${Number(latest.fresh_value_loss).toFixed(3)} / ${pct(latest.fresh_value_wdl_acc)}` : "-"],
      ],
    },
    {
      title: "2. Outcomes & Stalemates",
      rows: [
        ["White / Black W", `${latest.white_wins ?? 0} / ${latest.black_wins ?? 0}`],
        ["Draws", `${oc.stalemates ?? latest.draws ?? 0}`],
        ["King vs King / Repeat", oc.king_vs_king != null ? `${oc.king_vs_king} / ${oc.repetition}` : "-"],
        ["Turns (avg)", latest.min_plies != null ? `${latest.avg_plies} [${latest.min_plies}..${latest.max_plies}]` : `${latest.avg_plies ?? "-"}`],
      ],
    },
    {
      title: "3. Model vs. Random Explore",
      rows: [
        ["Matched Model #1", ex.model_top1_rate != null ? pct(ex.model_top1_rate) : "-"],
        ["Explored Off-Model", ex.explored_off_model_rate != null ? pct(ex.explored_off_model_rate) : "-"],
        ["Noise Flipped #1", ex.dirichlet_prior_flips != null ? `${ex.dirichlet_prior_flips} (${pct(ex.dirichlet_flip_rate)})` : "-"],
        ["Exploration %", ex.puct_explore_override_rate != null ? pct(ex.puct_explore_override_rate) : "-"],
      ],
    },
    {
      title: "4. Rollout & Tree Stats",
      rows: [
        ["Throughput", ro.games_per_sec != null ? `${ro.games_per_sec.toFixed(2)} g/s · ${Math.round(ro.nn_pos_per_sec)} pos/s` : "-"],
        ["Depth (avg / max)", ro.avg_depth != null ? `${ro.avg_depth} / ${ro.max_depth}` : "-"],
        ["Term / Cache Hit", ro.terminal_leaf_rate != null ? `${pct(ro.terminal_leaf_rate)} / ${pct(ro.cache_hit_rate)}` : "-"],
        ["Reuse / H(π):H(P)", ro.tree_reuse_rate != null ? `${pct(ro.tree_reuse_rate)} · ${ro.avg_mcts_entropy.toFixed(2)}:${ro.avg_model_entropy.toFixed(2)}` : "-"],
      ],
    },
  ];
  cards.forEach((c) => {
    const div = document.createElement("div");
    div.className = "telemetry-card";
    div.innerHTML = `<h3>${c.title}</h3>` + c.rows.map(([k, v]) => `<div class="t-row"><span>${k}</span><strong>${v}</strong></div>`).join("");
    box.appendChild(div);
  });
}

function rollingMean(vals, win) {
  const out = new Array(vals.length).fill(null);
  for (let i = 0; i < vals.length; i++) {
    let sum = 0;
    let cnt = 0;
    for (let j = Math.max(0, i - win + 1); j <= i; j++) {
      const v = vals[j];
      if (typeof v === "number" && Number.isFinite(v)) { sum += v; cnt += 1; }
    }
    if (cnt > 0) out[i] = sum / cnt;
  }
  return out;
}

function buildCumTimeAxis(metrics) {
  const cum = [];
  let offset = 0;
  let prev = 0;
  metrics.forEach((m, i) => {
    const s = Number(m.total_elapsed_sec);
    if (Number.isFinite(s)) {
      if (i > 0 && s + offset < prev) offset = prev;
      const cur = s + offset;
      cum.push(cur);
      prev = cur;
    } else cum.push(prev);
  });
  const total = cum.length ? cum[cum.length - 1] : 0;
  const useHours = total >= 7200;
  return {
    xs: cum.map((s) => (useHours ? s / 3600 : s / 60)),
    label: useHours ? "hrs" : "min",
    totalLabel: useHours ? `${(total / 3600).toFixed(2)} hr` : `${(total / 60).toFixed(1)} min`,
  };
}

function autoRange(arrays, clampMin = null, clampMax = null, padFrac = 0.08) {
  let lo = Infinity;
  let hi = -Infinity;
  arrays.forEach((arr) => arr.forEach((v) => {
    if (typeof v === "number" && Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
  }));
  if (!Number.isFinite(lo)) return [0, 1];
  if (clampMin !== null) lo = Math.max(clampMin, lo);
  if (clampMax !== null) hi = Math.min(clampMax, hi);
  const span = Math.max(0.05, hi - lo);
  return [
    clampMin !== null ? Math.max(clampMin, lo - span * padFrac) : lo - span * padFrac,
    clampMax !== null ? Math.min(clampMax, hi + span * padFrac) : hi + span * padFrac,
  ];
}

function renderMetricPanel(container, cfg) {
  const { title, badge, xs, xUnit, series, yMin, yMax, yFmt, rMin, rMax, rFmt, rColor, refs } = cfg;
  const card = document.createElement("div");
  card.className = "metric-panel";
  const hdr = document.createElement("div");
  hdr.className = "metric-panel-title";
  hdr.innerHTML = `<span>${title}</span><span class="meta-text" style="font-size:10px;font-weight:500;">${badge || xUnit}</span>`;
  card.appendChild(hdr);

  const w = 380, h = 152, padL = 36, hasRight = rMin !== undefined && rMax !== undefined;
  const padR = hasRight ? 36 : 12, padT = 10, padB = 20, plotW = w - padL - padR, plotH = h - padT - padB;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, style: "width:100%;height:auto;display:block;" });
  const xMin = xs.length ? xs[0] : 0;
  const xMax = xs.length ? Math.max(xs[xs.length - 1], xMin + 0.01) : 1;
  const toX = (x) => (xs.length === 1 ? padL + plotW / 2 : padL + ((x - xMin) / (xMax - xMin)) * plotW);
  const toY = (v, lo, hi) => padT + plotH - ((Math.max(lo, Math.min(hi, v)) - lo) / Math.max(1e-9, hi - lo)) * plotH;

  for (let i = 0; i <= 2; i++) {
    const t = i / 2;
    const y = padT + plotH * (1 - t);
    svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: w - padR, y2: y, stroke: "#232a35", "stroke-dasharray": i === 0 ? "" : "3 3" }));
    const lt = svgEl("text", { x: 2, y: y + 3, fill: "#8b949e", "font-size": 9 });
    lt.textContent = yFmt(yMin + (yMax - yMin) * t);
    svg.appendChild(lt);
    if (hasRight) {
      const rt = svgEl("text", { x: w - 2, y: y + 3, fill: rColor || "#8b949e", "font-size": 9, "text-anchor": "end" });
      rt.textContent = rFmt(rMin + (rMax - rMin) * t);
      svg.appendChild(rt);
    }
  }
  [xMin, (xMin + xMax) / 2, xMax].forEach((xv, idx) => {
    const xt = svgEl("text", { x: toX(xv), y: h - 5, fill: "#7d8590", "font-size": 8.5, "text-anchor": idx === 0 ? "start" : idx === 2 ? "end" : "middle" });
    xt.textContent = `${xv.toFixed(xUnit === "hrs" ? 1 : 0)}${xUnit === "hrs" ? "h" : "m"}`;
    svg.appendChild(xt);
  });
  (refs || []).forEach((ref) => {
    const ry = toY(ref.value, ref.right ? rMin : yMin, ref.right ? rMax : yMax);
    svg.appendChild(svgEl("line", { x1: padL, y1: ry, x2: w - padR, y2: ry, stroke: ref.color, "stroke-dasharray": "3 3", "stroke-width": 1, opacity: 0.75 }));
  });
  const makePts = (arr, lo, hi) => arr.map((v, i) => (typeof v === "number" && Number.isFinite(v) ? `${toX(xs[i]).toFixed(1)},${toY(v, lo, hi).toFixed(1)}` : null)).filter(Boolean).join(" ");
  series.forEach((s) => {
    const lo = s.right ? rMin : yMin, hi = s.right ? rMax : yMax;
    if (s.raw) {
      const rp = makePts(s.raw, lo, hi);
      if (rp) svg.appendChild(svgEl("polyline", { points: rp, fill: "none", stroke: s.color, "stroke-width": 1, opacity: 0.25 }));
    }
    const lp = makePts(s.vals, lo, hi);
    if (lp) {
      const attrs = { points: lp, fill: "none", stroke: s.color, "stroke-width": s.width || 2.0 };
      if (s.dash) attrs["stroke-dasharray"] = s.dash;
      svg.appendChild(svgEl("polyline", attrs));
    }
  });
  card.appendChild(svg);
  const leg = document.createElement("div");
  leg.className = "metric-panel-legend";
  series.forEach((s) => {
    const item = document.createElement("span");
    item.innerHTML = `<i style="background:${s.color}"></i>${s.label}`;
    leg.appendChild(item);
  });
  card.appendChild(leg);
  container.appendChild(card);
}

function renderMetricsChart(metrics) {
  const box = el("metrics-chart");
  box.innerHTML = "";
  const { xs, label: xUnit, totalLabel } = buildCumTimeAxis(metrics);
  const win = Math.max(5, Math.min(25, Math.floor(metrics.length / 35)));
  const get = (fn) => metrics.map((m) => { try { const v = fn(m); return v == null ? null : Number(v); } catch (_e) { return null; } });

  const pTr = get((m) => m.policy_loss), pFr = get((m) => m.fresh_policy_loss);
  const [pLo, pHi] = autoRange([pTr, pFr]);
  renderMetricPanel(box, {
    title: "Policy Cross-Entropy (↓)", badge: `${win}-ep · ${totalLabel}`, xs, xUnit, yMin: pLo, yMax: pHi, yFmt: (v) => v.toFixed(2),
    series: [{ label: "Train", color: "#4c9aff", raw: pTr, vals: rollingMean(pTr, win) }, { label: "Fresh", color: "#b388ff", raw: pFr, vals: rollingMean(pFr, win), dash: "4 3" }],
  });

  const tTr = get((m) => (m.policy_top1_acc != null ? m.policy_top1_acc * 100 : null));
  const tFr = get((m) => (m.fresh_top1_acc != null ? m.fresh_top1_acc * 100 : null));
  const tMod = get((m) => (m.exploration?.model_top1_rate != null ? m.exploration.model_top1_rate * 100 : null));
  const [tLo, tHi] = autoRange([tTr, tFr, tMod], 0, 100);
  renderMetricPanel(box, {
    title: "Policy Top-1 Accuracy (↑)", badge: `${win}-ep`, xs, xUnit, yMin: tLo, yMax: tHi, yFmt: (v) => `${v.toFixed(0)}%`,
    series: [{ label: "Train", color: "#4c9aff", raw: tTr, vals: rollingMean(tTr, win) }, { label: "Fresh", color: "#b388ff", raw: tFr, vals: rollingMean(tFr, win), dash: "4 3" }, { label: "Matched #1", color: "#f2c94c", raw: tMod, vals: rollingMean(tMod, win), dash: "2 2" }],
  });

  const vTr = get((m) => m.value_loss), vFr = get((m) => m.fresh_value_loss);
  const [, vHi] = autoRange([vTr, vFr], 0, 1.5);
  renderMetricPanel(box, {
    title: "Value MSE Loss (v - z_γ)² (↓)", badge: "zero≈0.50", xs, xUnit, yMin: 0, yMax: Math.max(0.6, vHi), yFmt: (v) => v.toFixed(2),
    refs: [{ value: 0.5, color: "#8b949e" }],
    series: [{ label: "Train", color: "#3fb950", raw: vTr, vals: rollingMean(vTr, win) }, { label: "Fresh", color: "#ff7b72", raw: vFr, vals: rollingMean(vFr, win), dash: "4 3" }],
  });

  const mseTr = get((m) => m.value_mse), mseFr = get((m) => m.fresh_value_mse);
  const accFr = get((m) => (m.fresh_value_wdl_acc != null ? m.fresh_value_wdl_acc * 100 : null));
  const [, mseHi] = autoRange([mseTr, mseFr], 0, 1.2);
  renderMetricPanel(box, {
    title: "Value MSE (↓) & Fresh WDL Acc", badge: `${win}-ep`, xs, xUnit, yMin: 0, yMax: Math.max(0.6, mseHi), yFmt: (v) => v.toFixed(2),
    rMin: 0, rMax: 100, rFmt: (v) => `${v.toFixed(0)}%`, rColor: "#e3b341", refs: [{ value: 33.3, color: "#e3b341", right: true }],
    series: [{ label: "Train MSE", color: "#3fb950", raw: mseTr, vals: rollingMean(mseTr, win) }, { label: "Fresh MSE", color: "#56d364", raw: mseFr, vals: rollingMean(mseFr, win), dash: "4 3" }, { label: "Fresh Acc%(R)", color: "#e3b341", raw: accFr, vals: rollingMean(accFr, win), dash: "5 2 2 2", right: true }],
  });

  const plies = get((m) => m.avg_plies);
  const depth10 = get((m) => (m.rollouts?.avg_depth != null ? m.rollouts.avg_depth * 10 : null));
  const wPct = get((m) => (m.games ? (m.white_wins / m.games) * 100 : null));
  const bPct = get((m) => (m.games ? (m.black_wins / m.games) * 100 : null));
  const sPct = get((m) => (m.games ? (m.draws / m.games) * 100 : null));
  const [plLo, plHi] = autoRange([plies, depth10], 0, 120);
  renderMetricPanel(box, {
    title: "Game Length, Depth & Outcomes", badge: `${win}-ep`, xs, xUnit, yMin: plLo, yMax: plHi, yFmt: (v) => v.toFixed(0),
    rMin: 0, rMax: 75, rFmt: (v) => `${v.toFixed(0)}%`, rColor: "#8b949e",
    series: [{ label: "Turns(L)", color: "#58a6ff", raw: plies, vals: rollingMean(plies, win) }, { label: "Depth×10(L)", color: "#3fb950", raw: depth10, vals: rollingMean(depth10, win) }, { label: "White%(R)", color: "#e6edf3", vals: rollingMean(wPct, win), dash: "4 3", width: 1.5, right: true }, { label: "Black%(R)", color: "#8b949e", vals: rollingMean(bPct, win), dash: "4 3", width: 1.5, right: true }, { label: "Draw%(R)", color: "#f78166", vals: rollingMean(sPct, win), dash: "2 2", width: 1.5, right: true }],
  });

  const flip = get((m) => (m.exploration?.dirichlet_flip_rate != null ? m.exploration.dirichlet_flip_rate * 100 : null));
  const puct = get((m) => (m.exploration?.puct_explore_override_rate != null ? m.exploration.puct_explore_override_rate * 100 : null));
  const lrM = get((m) => (m.lr != null ? m.lr * 1000 : null));
  const [, lrHi] = autoRange([lrM], 0, 5);
  renderMetricPanel(box, {
    title: "Exploration Decay & LR", badge: `buf=${metrics[metrics.length - 1].buffer_size ?? "-"}`, xs, xUnit, yMin: 0, yMax: 100, yFmt: (v) => `${v.toFixed(0)}%`,
    rMin: 0, rMax: Math.max(0.4, lrHi), rFmt: (v) => `${v.toFixed(1)}`, rColor: "#79c0ff",
    series: [{ label: "Noise Flip%(L)", color: "#ff7b72", raw: flip, vals: rollingMean(flip, win) }, { label: "Explore%(L)", color: "#d2a8ff", raw: puct, vals: rollingMean(puct, win), dash: "4 3" }, { label: "LR×1e-3(R)", color: "#79c0ff", vals: lrM, dash: "5 2 2 2", width: 1.8, right: true }],
  });
}

function renderAll() {
  renderStatus();
  renderEvalBar();
  renderBoard();
  renderCheckpoints();
  renderModelPanel();
  updateMatchSummary();
  renderMctsTree();
  renderVariationTree();
  renderPolicyQDebugger();
  renderArenaSummary();
}

function bindControls() {
  el("rng-sims").addEventListener("input", (e) => {
    el("val-sims").textContent = e.target.value;
    updateMatchSummary();
    renderPolicyQDebugger();
  });
  el("rng-cpuct").addEventListener("input", (e) => {
    el("val-cpuct").textContent = Number(e.target.value).toFixed(2);
  });
  el("rng-temp").addEventListener("input", (e) => {
    el("val-temp").textContent = Number(e.target.value).toFixed(2);
    updateMatchSummary();
    renderMctsTree();
    renderPolicyQDebugger();
  });
  el("btn-flip").addEventListener("click", () => { flipped = !flipped; renderBoard(); });
  el("btn-load-model").addEventListener("click", () => ensureModelLoaded());
  el("btn-analyze").addEventListener("click", triggerAnalyze);
  el("btn-ai-move").addEventListener("click", triggerAiMove);

  // Settings Modal
  el("btn-open-settings").addEventListener("click", openSettingsModal);
  el("match-summary-btn").addEventListener("click", openSettingsModal);
  el("btn-close-settings").addEventListener("click", closeSettingsModal);
  el("btn-settings-done").addEventListener("click", closeSettingsModal);
  el("settings-modal").addEventListener("click", (e) => {
    if (e.target === el("settings-modal")) closeSettingsModal();
  });

  // Topbar status pill shortcut
  el("topbar-model-pill").addEventListener("click", () => {
    if (needsCheckpointDownload()) openDownloadModal("play against the AI", null);
    else openSettingsModal();
  });

  // Download Prompt Modal
  el("btn-close-download").addEventListener("click", () => closeDownloadModal());
  el("btn-dl-modal-cancel").addEventListener("click", () => closeDownloadModal());
  el("download-modal").addEventListener("click", (e) => {
    if (e.target === el("download-modal")) closeDownloadModal();
  });
  el("btn-dl-modal-confirm").addEventListener("click", async () => {
    const selCkpt = el("sel-checkpoint").value || appState?.settings?.checkpoint;
    const ok = await ensureModelLoaded(selCkpt);
    if (ok) {
      const next = pendingDownloadAction;
      closeDownloadModal(true);
      if (next) await next();
    }
  });
  el("btn-dl-modal-uniform").addEventListener("click", async () => {
    if (modelLoading) return;
    el("sel-checkpoint").value = "uniform-mcts";
    appState = await workerCall("settings", { checkpoint: "uniform-mcts" });
    const next = pendingDownloadAction;
    closeDownloadModal(true);
    renderAll();
    if (next) await next();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!el("download-modal").classList.contains("hidden")) closeDownloadModal();
      else if (!el("settings-modal").classList.contains("hidden")) closeSettingsModal();
    }
  });

  el("sel-side").addEventListener("change", async () => {
    const side = el("sel-side").value;
    clearBoardInteractionState();
    appState = await workerCall("settings", { human_side: side });
    renderAll();
    if (side === "none" && shouldAiMoveNow()) await triggerAiMove();
  });

  el("sel-checkpoint").addEventListener("change", async () => {
    if (!appState || aiBusy) return;
    appState = await workerCall("settings", { checkpoint: el("sel-checkpoint").value });
    renderAll();
  });

  el("btn-new-game").addEventListener("click", async () => {
    const side = el("sel-side").value;
    flipped = side === "black";
    clearBoardInteractionState();
    expandedMctsPaths.clear();
    appState = await workerCall("new_game", {
      human_side: side,
      checkpoint: el("sel-checkpoint").value || manifest?.default_checkpoint || "uniform-mcts",
      simulations: Number(el("rng-sims").value),
      c_puct: Number(el("rng-cpuct").value),
      temperature: Number(el("rng-temp").value),
    });
    renderAll();
    if (shouldAiMoveNow()) await triggerAiMove();
  });
}

async function boot() {
  initTabs();
  bindControls();
  if (location.protocol === "file:") {
    el("file-proto-banner").classList.remove("hidden");
    return;
  }
  initWorker();
  const resp = await fetch("./models/manifest.json");
  manifest = await resp.json();
  appState = await workerCall("init_manifest", manifest);
  el("sel-side").value = appState.settings.human_side;
  el("rng-sims").value = appState.settings.simulations;
  el("val-sims").textContent = String(appState.settings.simulations);
  el("rng-cpuct").value = appState.settings.c_puct;
  el("val-cpuct").textContent = Number(appState.settings.c_puct).toFixed(2);
  el("rng-temp").value = appState.settings.temperature;
  el("val-temp").textContent = Number(appState.settings.temperature).toFixed(2);
  renderAll();

  // For returning visitors who already cached the checkpoint, silently load from local Cache API (0 network bytes)
  const entry = getNeuralCheckpointEntry(appState.settings.checkpoint);
  if (entry && typeof caches !== "undefined") {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cachedResp = await cache.match(entry.fp16_url);
      if (cachedResp) {
        await ensureModelLoaded(entry.id);
      }
    } catch (_err) {
      // Cache API unavailable — wait for explicit user action to open Download Modal
    }
  }
}

boot().catch((err) => console.error("Boot failed:", err));
