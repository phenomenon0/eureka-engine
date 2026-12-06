// Eureka Engine v2 Studio — Interactive Controller
// Wires WebGPU Chat, GGUF Inspector, Explicit-Connect Local Bridge (LLM + 20 Creative / 45 Recipes + SAM 3 Vision), and Phase A v2 Proofs.

import {
  CURATED_MODELS,
  EurekaWebSession,
  clearOpfsCache,
  formatBytes,
  getOpfsCacheStats,
  inspectGguf,
  probeWebGpu,
} from "./runtime/session.js";

const $ = (id) => document.getElementById(id);

const session = new EurekaWebSession();
let selectedSource = {
  kind: "preset",
  id: CURATED_MODELS[0].id,
  label: `${CURATED_MODELS[0].name} ${CURATED_MODELS[0].quant}`,
  quant: CURATED_MODELS[0].quant,
  url: CURATED_MODELS[0].url,
  sizeBytes: CURATED_MODELS[0].sizeBytes,
};

let chatHistory = [];
let genAbort = null;
let loadAbort = null;
let webGpuInfo = null;
let lastInspectedSource = null;
let liveRecipes = [];
let lastVisionHealth = null;
let lastArchitectures = null;

// ── Routing (Theme is managed uniformly by web/site.js via eureka-theme) ─────
function switchView(viewName) {
  const valid = ["chat", "inspector", "bridge", "proofs"];
  const target = valid.includes(viewName) ? viewName : "chat";
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    const active = btn.dataset.view === target;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".view").forEach((el) => {
    el.classList.toggle("active", el.id === `view-${target}`);
  });
  if (location.hash !== `#${target}`) {
    history.replaceState(null, "", `#${target}`);
  }
}

function initNav() {
  const tabs = Array.from(document.querySelectorAll(".nav-tab"));
  tabs.forEach((btn, idx) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const nextIdx = e.key === "ArrowRight" ? (idx + 1) % tabs.length : (idx - 1 + tabs.length) % tabs.length;
        switchView(tabs[nextIdx].dataset.view);
        tabs[nextIdx].focus();
      }
    });
  });
  const initial = location.hash.replace(/^#/, "");
  if (initial) switchView(initial);
}

// ── Safe Markdown / Think Rendering ──────────────────────────────────────────
function escHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderFormattedText(raw) {
  const parts = String(raw).split(/(```[\s\S]*?```)/g);
  return parts
    .map((seg) => {
      if (seg.startsWith("```") && seg.endsWith("```")) {
        const inner = seg.slice(3, -3).replace(/^[a-zA-Z0-9_+-]+\n/, "");
        return `<pre><code>${escHtml(inner)}</code></pre>`;
      }
      return escHtml(seg).replace(/`([^`\n]+)`/g, "<code>$1</code>");
    })
    .join("");
}

function splitThinking(text, startedInThink) {
  const src = String(text || "");
  if (!startedInThink) {
    const m = /^<think>([\s\S]*?)(?:<\/think>([\s\S]*))?$/.exec(src);
    if (!m) return { think: "", answer: src, thinkingOpen: false };
    return { think: m[1].trim(), answer: (m[2] ?? "").trimStart(), thinkingOpen: m[2] === undefined };
  }
  const endIdx = src.indexOf("</think>");
  if (endIdx < 0) {
    return { think: src, answer: "", thinkingOpen: true };
  }
  return {
    think: src.slice(0, endIdx).trim(),
    answer: src.slice(endIdx + 8).trimStart(),
    thinkingOpen: false,
  };
}

// ── Notices & Telemetry ──────────────────────────────────────────────────────
function showNotice(text, kind = "warn") {
  const bar = $("chat-notice");
  bar.className = `notice-bar visible ${kind}`;
  $("chat-notice-text").textContent = text;
}

function hideNotice() {
  $("chat-notice").className = "notice-bar";
}

function updateTelemetry({ status, model, vram, kv, ttft, tps } = {}) {
  if (status !== undefined) $("tele-status").textContent = status;
  if (model !== undefined) $("tele-model").textContent = model;
  if (vram !== undefined) $("tele-vram").textContent = vram;
  if (kv !== undefined) $("tele-kv").textContent = kv;
  if (ttft !== undefined) $("tele-ttft").textContent = ttft;
  if (tps !== undefined) $("tele-tps").textContent = tps;
}

async function refreshCacheStats() {
  const st = await getOpfsCacheStats();
  $("cache-size-label").textContent = st.available ? formatBytes(st.bytes) : "Unavailable";
}

// ── Curated Model Selector ───────────────────────────────────────────────────
function renderModelCards() {
  const wrap = $("curated-model-list");
  wrap.innerHTML = "";
  for (const m of CURATED_MODELS) {
    // Keep top-row size compact so all 5 model buttons align cleanly on desktop & mobile (P1-4)
    let compactSize = m.sizeLabel;
    let extraNote = "";
    const parenIdx = m.sizeLabel.indexOf(" (");
    if (parenIdx > 0) {
      compactSize = m.sizeLabel.slice(0, parenIdx).replace(/\s+GPU$/i, "");
      extraNote = m.sizeLabel.slice(parenIdx + 2).replace(/\)$/, "").replace(/10\.7 GiB\s*/i, "");
    }
    const metaLine = extraNote ? `${m.tier} · ${extraNote}` : m.tier;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `model-card${selectedSource.kind === "preset" && selectedSource.id === m.id ? " selected" : ""}`;
    btn.innerHTML = `
      <div class="model-card-top">
        <span class="model-name">${escHtml(m.name)} <span class="model-quant-inline">${escHtml(m.quant)}</span></span>
        <span class="model-size">${escHtml(compactSize)}</span>
      </div>
      <div class="model-meta">${escHtml(metaLine)}</div>
    `;
    btn.addEventListener("click", () => {
      selectedSource = {
        kind: "preset",
        id: m.id,
        label: `${m.name} ${m.quant}`,
        quant: m.quant,
        url: m.url,
        urls: m.urls || null,
        sizeBytes: m.sizeBytes,
      };
      $("selected-quant-tag").textContent = m.quant;
      renderModelCards();
    });
    wrap.appendChild(btn);
  }
}

function selectLocalFile(fileOrFiles) {
  const list = Array.isArray(fileOrFiles) ? fileOrFiles : (fileOrFiles ? [fileOrFiles] : []);
  if (!list.length) return;
  const sorted = [...list].sort((a, b) => a.name.localeCompare(b.name));
  const totalBytes = sorted.reduce((a, f) => a + f.size, 0);
  const label = sorted.length > 1 ? `${sorted[0].name} (+${sorted.length - 1} shard${sorted.length > 2 ? "s" : ""})` : sorted[0].name;
  selectedSource = {
    kind: "file",
    label,
    quant: sorted.length > 1 ? `${sorted.length} SHARDS` : "LOCAL",
    file: sorted.length === 1 ? sorted[0] : null,
    files: sorted.length > 1 ? sorted : null,
    sizeBytes: totalBytes,
  };
  $("selected-quant-tag").textContent = formatBytes(totalBytes);
  $("gguf-dropzone").innerHTML = `<strong>${escHtml(label)}</strong> (${formatBytes(totalBytes)}) · ready to load`;
  renderModelCards();
}

function selectCustomUrl(url) {
  const clean = (url || "").trim();
  if (!clean) return;
  const tail = clean.split("/").pop() || "custom.gguf";
  selectedSource = {
    kind: "url",
    label: tail,
    quant: "URL",
    url: clean,
  };
  $("selected-quant-tag").textContent = "CUSTOM URL";
  renderModelCards();
  showNotice(`Selected custom GGUF URL: ${tail}. Click "Load in WebGPU" to stream weights.`, "ok");
}

// ── Model Loading ────────────────────────────────────────────────────────────
async function loadSelectedModel() {
  if (webGpuInfo && !webGpuInfo.supported) {
    showNotice(webGpuInfo.reason, "err");
    return false;
  }
  if (session.busy) return false;
  if (loadAbort) loadAbort.abort();
  loadAbort = new AbortController();

  const ctx = Number($("ctx-select").value) || 4096;
  const useCache = $("opfs-toggle").checked;
  const progressBox = $("load-progress-box");
  const progressText = $("load-progress-text");
  const progressFill = $("load-progress-fill");

  progressBox.classList.add("visible");
  progressFill.style.width = "4%";
  progressText.textContent = `Opening ${selectedSource.label}…`;
  $("load-model-btn").disabled = true;
  $("unload-model-btn").disabled = true;
  hideNotice();
  updateTelemetry({ status: "Loading…", model: selectedSource.label });

  try {
    const meta = await session.open(selectedSource, {
      ctx,
      useCache,
      signal: loadAbort.signal,
      onProgress: ({ ratio, message, netStats }) => {
        const pct = Math.max(2, Math.min(100, Math.round((ratio || 0) * 100)));
        progressFill.style.width = `${pct}%`;
        let netNote = "";
        if (netStats && (netStats.fetchedBytes > 0 || netStats.cachedBytes > 0)) {
          const mbps = netStats.elapsedMs > 250
            ? ((netStats.fetchedBytes + netStats.cachedBytes) / 1048576 / (netStats.elapsedMs / 1000)).toFixed(1)
            : null;
          const srcTag = netStats.cachedBytes > 0 && netStats.fetchedBytes === 0 ? "OPFS cache" : "HTTPS range";
          netNote = mbps ? ` · ${srcTag} (${mbps} MiB/s)` : ` · ${srcTag}`;
        }
        progressText.textContent = `${pct}% · ${message}${netNote}`;
      },
    });

    progressFill.style.width = "100%";
    progressText.textContent = `Ready in ${(meta.openMs / 1000).toFixed(1)}s · ${meta.layers}L d${meta.width} · ${meta.dispatches} GPU ops/tok`;
    updateTelemetry({
      status: "Ready",
      model: meta.label,
      vram: formatBytes(meta.residentBytes),
      kv: `0 / ${meta.ctx}`,
      ttft: "—",
      tps: "—",
    });
    $("unload-model-btn").disabled = false;
    $("chat-input").placeholder = `Message ${meta.label} (runs locally on WebGPU)…`;
    await refreshCacheStats();
    return true;
  } catch (err) {
    if (err?.name === "AbortError") {
      progressText.textContent = "Load cancelled.";
      updateTelemetry({ status: "Idle" });
    } else {
      const msg = String(err?.message || err);
      progressText.textContent = `Error: ${msg}`;
      showNotice(msg, "err");
      updateTelemetry({ status: "Error" });
    }
    return false;
  } finally {
    $("load-model-btn").disabled = false;
    loadAbort = null;
  }
}

function unloadModel() {
  if (genAbort) genAbort.abort();
  if (loadAbort) loadAbort.abort();
  session.unload();
  $("unload-model-btn").disabled = true;
  $("load-progress-box").classList.remove("visible");
  updateTelemetry({
    status: "Idle",
    model: "Not loaded",
    vram: "—",
    kv: `0 / ${$("ctx-select").value}`,
    ttft: "—",
    tps: "—",
  });
}

// ── Chat Message UI & Execution ──────────────────────────────────────────────
function appendMessageElement(role, initialText = "") {
  const empty = $("chat-empty");
  if (empty) empty.style.display = "none";
  const wrap = document.createElement("article");
  wrap.className = `msg ${role}`;
  wrap.innerHTML = `
    <div class="msg-head">
      <span class="msg-role">${role === "user" ? "User" : "Eureka · WebGPU"}</span>
      <span class="msg-meta"></span>
    </div>
    <div class="msg-think-slot"></div>
    <div class="msg-body"></div>
  `;
  const body = wrap.querySelector(".msg-body");
  if (initialText) body.innerHTML = renderFormattedText(initialText);
  $("chat-messages").appendChild(wrap);
  $("chat-messages").scrollTop = $("chat-messages").scrollHeight;
  return wrap;
}

async function sendPrompt(overrideText = null) {
  const input = $("chat-input");
  const text = (overrideText ?? input.value).trim();
  if (!text || session.busy) return;

  if (!session.loaded) {
    const ok = await loadSelectedModel();
    if (!ok) return;
  }

  if (overrideText === null) {
    input.value = "";
    autoResizeTextarea(input);
  }
  hideNotice();

  chatHistory.push({ role: "user", content: text });
  appendMessageElement("user", text);

  const asstEl = appendMessageElement("assistant", "");
  const metaEl = asstEl.querySelector(".msg-meta");
  const thinkSlot = asstEl.querySelector(".msg-think-slot");
  const bodyEl = asstEl.querySelector(".msg-body");

  const temperature = Number($("temp-slider").value) || 0;
  const topP = Number($("topp-slider").value) || 0.9;
  const maxNew = Number($("max-tok-select").value) || 512;
  const systemPrompt = $("system-prompt").value || "";
  const enableThinking = $("thinking-toggle").checked;

  genAbort = new AbortController();
  $("send-btn").disabled = true;
  $("stop-gen-btn").style.display = "inline-flex";
  updateTelemetry({ status: "Prefill…" });

  let rawAcc = "";
  let frameScheduled = false;
  const flushRender = () => {
    frameScheduled = false;
    const { think, answer, thinkingOpen } = splitThinking(rawAcc, enableThinking);
    if (think) {
      let det = thinkSlot.querySelector("details");
      if (!det) {
        det = document.createElement("details");
        det.className = "think-details";
        det.open = thinkingOpen;
        det.innerHTML = `<summary>Thinking trace</summary><div class="think-body"></div>`;
        thinkSlot.appendChild(det);
      }
      det.querySelector(".think-body").textContent = think;
    }
    bodyEl.innerHTML = renderFormattedText(answer || (thinkingOpen ? "" : rawAcc));
    $("chat-messages").scrollTop = $("chat-messages").scrollHeight;
  };

  try {
    const stats = await session.chat(chatHistory, {
      systemPrompt,
      maxNew,
      temperature,
      topP,
      enableThinking,
      signal: genAbort.signal,
      onPhase: (p) => {
        if (p.phase === "prefill") {
          metaEl.textContent = `prefill ${p.newPromptTokens} tok (${p.reusedTokens} reused)…`;
          updateTelemetry({ status: "Prefill…" });
        } else if (p.phase === "decode") {
          updateTelemetry({ status: "Decoding", ttft: `${p.ttftMs} ms` });
        }
      },
      onToken: (tk) => {
        rawAcc += tk.text;
        if (!frameScheduled) {
          frameScheduled = true;
          requestAnimationFrame(flushRender);
        }
        if (tk.decodeTokPerSec > 0) {
          updateTelemetry({
            tps: `${tk.decodeTokPerSec.toFixed(1)} tok/s`,
            kv: `${tk.pos} / ${session.ctx}`,
          });
        }
      },
    });

    flushRender();
    const { answer } = splitThinking(rawAcc, enableThinking);
    const finalAnswer = answer || rawAcc;
    chatHistory.push({ role: "assistant", content: finalAnswer });

    metaEl.textContent = `${stats.generatedTokens} tok · TTFT ${stats.ttftMs} ms · ${stats.decodeTokPerSec} tok/s · ${stats.reason}`;
    updateTelemetry({
      status: "Ready",
      ttft: `${stats.ttftMs} ms`,
      tps: `${stats.decodeTokPerSec} tok/s`,
      kv: `${stats.pos} / ${session.ctx}`,
    });
  } catch (err) {
    const msg = String(err?.message || err);
    metaEl.textContent = "error";
    bodyEl.textContent = msg;
    showNotice(msg, "err");
    updateTelemetry({ status: "Error" });
  } finally {
    genAbort = null;
    $("send-btn").disabled = false;
    $("stop-gen-btn").style.display = "none";
  }
}

async function resetChat() {
  if (genAbort) genAbort.abort();
  chatHistory = [];
  if (session.loaded) {
    await session.resetContext();
    updateTelemetry({ kv: `0 / ${session.ctx}`, ttft: "—", tps: "—", status: "Ready" });
  }
  const box = $("chat-messages");
  box.querySelectorAll(".msg").forEach((n) => n.remove());
  const empty = $("chat-empty");
  if (empty) empty.style.display = "block";
}

function autoResizeTextarea(el) {
  el.style.height = "auto";
  el.style.height = `${Math.min(180, Math.max(38, el.scrollHeight))}px`;
}

// ── Mode 02: GGUF Inspector ──────────────────────────────────────────────────
function initInspector() {
  const sel = $("inspector-preset");
  sel.innerHTML = CURATED_MODELS.map((m) => `<option value="${escHtml(m.url)}">${escHtml(m.name)} ${escHtml(m.quant)} (${escHtml(m.sizeLabel)})</option>`).join("");
  $("inspector-url").value = CURATED_MODELS[0].url;
  sel.addEventListener("change", () => {
    $("inspector-url").value = sel.value;
  });

  $("inspector-run-btn").addEventListener("click", () => {
    const url = $("inspector-url").value.trim();
    if (!url) return;
    runInspector({ kind: "url", url, label: url.split("/").pop() || "model.gguf" });
  });

  $("inspector-file-input").addEventListener("change", (ev) => {
    const fl = Array.from(ev.target.files || []);
    if (fl.length === 1) runInspector({ kind: "file", file: fl[0], label: fl[0].name });
    else if (fl.length > 1) runInspector({ kind: "file", files: fl, label: `${fl[0].name} (${fl.length} shards)` });
  });

  $("inspect-selected-btn").addEventListener("click", () => {
    switchView("inspector");
    if (selectedSource.url) $("inspector-url").value = selectedSource.url;
    runInspector(selectedSource);
  });

  $("inspector-load-chat-btn").addEventListener("click", () => {
    if (!lastInspectedSource) return;
    if (lastInspectedSource.files) {
      selectLocalFile(lastInspectedSource.files);
    } else if (lastInspectedSource.file) {
      selectLocalFile(lastInspectedSource.file);
    } else if (lastInspectedSource.url) {
      const preset = CURATED_MODELS.find((m) => m.url === lastInspectedSource.url);
      if (preset) {
        selectedSource = { kind: "preset", id: preset.id, label: `${preset.name} ${preset.quant}`, quant: preset.quant, url: preset.url, urls: preset.urls || null, sizeBytes: preset.sizeBytes };
        $("selected-quant-tag").textContent = preset.quant;
        renderModelCards();
      } else {
        selectCustomUrl(lastInspectedSource.url);
      }
    }
    switchView("chat");
    loadSelectedModel();
  });
}

async function runInspector(source) {
  const notice = $("inspector-notice");
  const noticeText = $("inspector-notice-text");
  notice.className = "notice-bar visible";
  noticeText.textContent = `Reading GGUF header for ${source.label || source.url}…`;
  $("inspector-run-btn").disabled = true;

  try {
    const info = await inspectGguf(source);
    lastInspectedSource = source;
    notice.className = "notice-bar";
    $("inspector-empty").style.display = "none";
    $("inspector-results").style.display = "block";
    $("inspector-load-chat-btn").disabled = !info.check.ok;

    const badge = $("insp-verdict-badge");
    badge.className = `badge ${info.check.ok ? "ok" : "err"}`;
    badge.textContent = info.check.ok ? `WEBGPU READY · ${info.inspectMs} ms` : "UNSUPPORTED SHAPE";

    const rows = [
      ["Name", info.name],
      ["Architecture", info.arch],
      ["File Type", info.fileType],
      ["Layers / Width", `${info.layers ?? "—"} layers · d = ${info.width ?? "—"}`],
      ["Attention Heads", `${info.heads ?? "—"} Q / ${info.kvHeads ?? "—"} KV`],
      ["MoE Routing", info.experts ? `${info.experts} experts (top-${info.expertsUsed ?? "?"})` : "Dense"],
      ["BPE Tokenizer", `${(info.vocab ?? 0).toLocaleString()} tokens · ${(info.merges ?? 0).toLocaleString()} merges`],
      ["Total Weights", formatBytes(info.totalWeightBytes)],
      ...(info.pleStreamed ? [["Layer-1 PLE / Engram", `${formatBytes(info.pleBytes)} (0 B GPU VRAM · streamed)`]] : []),
    ];
    $("insp-meta-table").innerHTML = rows
      .map(([k, v]) => `<tr><th>${escHtml(k)}</th><td class="num">${escHtml(v)}</td></tr>`)
      .join("");

    $("insp-problems").textContent = info.check.ok ? "" : info.check.problems.join(" ");

    $("insp-tensor-total").textContent = `${info.tensors} tensors`;
    const entries = Object.entries(info.quantHistogram).sort((a, b) => b[1].bytes - a[1].bytes);
    const maxBytes = entries[0]?.[1]?.bytes || 1;
    $("insp-quant-bars").innerHTML = entries
      .map(([q, st]) => {
        const pct = Math.max(2, Math.round((st.bytes / maxBytes) * 100));
        return `
          <div class="quant-row">
            <span>${escHtml(q)}</span>
            <div class="quant-bar-bg"><div class="quant-bar-fg" style="width:${pct}%"></div></div>
            <span style="text-align:right;color:var(--ink-muted);">${st.count} · ${formatBytes(st.bytes)}</span>
          </div>
        `;
      })
      .join("");

    $("insp-kv-rate").textContent = info.kvPerToken ? `${formatBytes(info.kvPerToken)} / tok` : "—";
    if (info.residentByCtx.length) {
      $("insp-vram-table").innerHTML =
        `<thead><tr><th>Context</th><th class="num">KV Cache</th><th class="num">Total GPU Resident</th></tr></thead><tbody>` +
        info.residentByCtx
          .map((row) => `<tr><td>${row.ctx.toLocaleString()} tok</td><td class="num">${formatBytes(row.ctx * info.kvPerToken)}</td><td class="num"><strong>${formatBytes(row.bytes)}</strong></td></tr>`)
          .join("") +
        `</tbody>`;
    } else {
      $("insp-vram-table").innerHTML = `<tr><td style="color:var(--ink-muted);">Residency estimation requires a compatible Qwen3.5 / Qwen4 GGUF.</td></tr>`;
    }
  } catch (err) {
    notice.className = "notice-bar visible err";
    noticeText.textContent = `Inspection failed: ${String(err?.message || err)}`;
  } finally {
    $("inspector-run-btn").disabled = false;
  }
}

// ── Mode 03: Local Native Bridge (Explicit-Connect + Vision/Creative Probe) ──
function bridgeHeaders() {
  const h = { "Content-Type": "application/json" };
  const key = $("bridge-key").value.trim();
  if (key) {
    h["Authorization"] = `Bearer ${key}`;
    h["X-Api-Key"] = key;
  }
  return h;
}

function bridgeBase() {
  return $("bridge-url").value.trim().replace(/\/+$/, "");
}

function setBridgeMode(mode) {
  const modes = [
    ["chat", "bridge-chat-panel", "bridge-mode-chat"],
    ["image", "bridge-image-panel", "bridge-mode-image"],
    ["vision", "bridge-vision-panel", "bridge-mode-vision"],
  ];
  modes.forEach(([key, panelId, btnId]) => {
    const active = key === mode;
    $(panelId).style.display = active ? "block" : "none";
    $(btnId).classList.toggle("btn-active", active);
    $(btnId).setAttribute("aria-selected", active ? "true" : "false");
  });
}

async function fetchJsonWithTimeout(url, opts = {}, timeoutMs = 4500) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...opts, signal: ctrl.signal });
    const text = await res.text();
    let json = null;
    try { json = JSON.parse(text); } catch (_) {}
    if (!res.ok) throw new Error(`HTTP ${res.status}: ${text.slice(0, 160)}`);
    return json ?? { raw: text };
  } finally {
    clearTimeout(timer);
  }
}

async function probeLocalBridge() {
  const base = bridgeBase();
  const badge = $("bridge-status-badge");
  const info = $("bridge-info");
  const primaryLbl = $("probe-primary-label");
  const mBadge = $("probe-models-badge");
  const vBadge = $("probe-vision-badge");
  const aBadge = $("probe-arch-badge");
  const rBadge = $("probe-recipes-badge");
  const vSum = $("bridge-vision-summary");

  badge.className = "badge";
  badge.textContent = "Probing…";
  [mBadge, vBadge, aBadge, rBadge].forEach((b) => { b.className = "badge"; b.textContent = "Probing…"; });

  const hdrs = bridgeHeaders();
  // Probe Creative & Vision health/discovery routes first (supported by BOTH standalone
  // eureka-creative-serve and unified eureka serve) to avoid HTTP 404 console errors (P0-3).
  const [rCreativeHealth, rVision, rArchs, rRecipes] = await Promise.allSettled([
    fetchJsonWithTimeout(`${base}/v1/creative/health`, { headers: hdrs }),
    fetchJsonWithTimeout(`${base}/v1/vision/health`, { headers: hdrs }),
    fetchJsonWithTimeout(`${base}/v1/creative/architectures`, { headers: hdrs }),
    fetchJsonWithTimeout(`${base}/v1/creative/recipes`, { headers: hdrs }),
  ]);

  let anyOk = false;
  let creativeHealth = null;
  const summaryParts = [];

  const isStandaloneCreative =
    rCreativeHealth.status === "fulfilled" &&
    String(rCreativeHealth.value?.engine || "").startsWith("eureka-creative-native");

  if (rCreativeHealth.status === "fulfilled" && (rCreativeHealth.value?.status === "ok" || rCreativeHealth.value?.ok)) {
    anyOk = true;
    creativeHealth = rCreativeHealth.value;
    const be = String(creativeHealth.backend || "native").toUpperCase();
    if (primaryLbl) primaryLbl.textContent = "/v1/creative/health";
    mBadge.className = "badge ok";
    mBadge.textContent = `${be} · Ready`;
    summaryParts.push(`Creative ${be}`);
  }

  // Only query /v1/models when NOT talking to standalone eureka-creative-serve (prevents 404).
  if (!isStandaloneCreative) {
    try {
      const mData = await fetchJsonWithTimeout(`${base}/v1/models`, { headers: hdrs });
      anyOk = true;
      const ids = (mData?.data || mData?.models || []).map((m) => m.id || m.name).filter(Boolean);
      if (ids[0]) $("bridge-model").value = ids[0];
      if (primaryLbl) primaryLbl.textContent = "/v1/models";
      mBadge.className = "badge ok";
      mBadge.textContent = ids.length ? `${ids.length} model(s)` : "200 OK";
      summaryParts.push(`LLM (${ids.length || "OK"})`);
    } catch (_) {
      if (!creativeHealth) {
        mBadge.className = "badge";
        mBadge.textContent = "N/A";
      }
    }
  }

  if (rVision.status === "fulfilled" && rVision.value?.ok) {
    anyOk = true;
    lastVisionHealth = rVision.value;
    const be = String(rVision.value.backend || "cpu").toUpperCase();
    const nArch = Array.isArray(rVision.value.architectures) ? rVision.value.architectures.length : 17;
    const sess = `${rVision.value.active_track_sessions ?? 0}/${rVision.value.max_track_sessions ?? 8}`;
    vBadge.className = "badge ok";
    vBadge.textContent = `${be} · ${nArch} archs`;
    vSum.textContent = `Vision LIVE (${be}): ${nArch} paradigms (YOLO-World, DEIM, SAM 3, ByteTrack+SAM3, Depth-Pro/V3) · tracker sessions ${sess}.`;
    $("bridge-open-vision-wb").href = `./vision.html?endpoint=${encodeURIComponent(base)}`;
    summaryParts.push(`Vision ${be} (${nArch})`);
  } else {
    vBadge.className = "badge";
    vBadge.textContent = "N/A";
  }

  if (rArchs.status === "fulfilled" && Array.isArray(rArchs.value?.architectures)) {
    anyOk = true;
    lastArchitectures = rArchs.value;
    const n = rArchs.value.count ?? rArchs.value.architectures.length;
    aBadge.className = "badge ok";
    aBadge.textContent = `${n} families`;
    summaryParts.push(`Creative (${n} families)`);
  } else {
    aBadge.className = "badge";
    aBadge.textContent = "N/A";
  }

  if (rRecipes.status === "fulfilled" && Array.isArray(rRecipes.value?.recipes)) {
    anyOk = true;
    liveRecipes = rRecipes.value.recipes;
    const n = rRecipes.value.count ?? liveRecipes.length;
    rBadge.className = "badge ok";
    rBadge.textContent = `${n} recipes`;
    $("bridge-recipe-count").textContent = `${n} live recipes loaded`;
    const sel = $("bridge-recipe-select");
    sel.innerHTML = liveRecipes
      .map((r, i) => `<option value="${i}">[${escHtml(r.modality)}] ${escHtml(r.name)} (${escHtml(r.checkpoint)})</option>`)
      .join("");
    $("bridge-apply-recipe").disabled = liveRecipes.length === 0;
    summaryParts.push(`${n} recipes`);
  } else {
    rBadge.className = "badge";
    rBadge.textContent = "N/A";
  }

  if (anyOk) {
    badge.className = "badge ok";
    badge.textContent = "Connected";
    info.textContent = `Connected to ${base} · ${summaryParts.join(" · ")}`;
    const snapshot = {
      endpoint: base,
      vision_health: lastVisionHealth,
      creative_architectures_count: lastArchitectures?.count ?? null,
      creative_recipes_count: liveRecipes.length || null,
    };
    $("bridge-discovery-json").textContent = JSON.stringify(snapshot, null, 2);
  } else {
    badge.className = "badge err";
    badge.textContent = "Unreachable";
    info.textContent = `Could not reach ${base}. Ensure llb-serve (:8080), eureka-creative-serve (:8099), or eureka serve (:9932) is running locally with CORS enabled.`;
  }
}

function initBridge() {
  $("bridge-port-8080").addEventListener("click", () => { $("bridge-url").value = "http://127.0.0.1:8099"; });
  $("bridge-port-9932").addEventListener("click", () => { $("bridge-url").value = "http://127.0.0.1:8080"; });
  $("bridge-port-34279").addEventListener("click", () => { $("bridge-url").value = "http://127.0.0.1:9932"; });

  $("bridge-mode-chat").addEventListener("click", () => setBridgeMode("chat"));
  $("bridge-mode-image").addEventListener("click", () => setBridgeMode("image"));
  $("bridge-mode-vision").addEventListener("click", () => setBridgeMode("vision"));

  $("bridge-connect-btn").addEventListener("click", () => probeLocalBridge());

  $("bridge-apply-recipe").addEventListener("click", () => {
    const idx = Number($("bridge-recipe-select").value);
    const rec = liveRecipes[idx];
    if (!rec) return;
    $("bridge-img-prompt").value = rec.prompt || "";
    $("bridge-img-seed").value = rec.seed || 0;
    const sel = $("bridge-img-model");
    if (rec.checkpoint && !Array.from(sel.options).some((o) => o.value === rec.checkpoint)) {
      const opt = document.createElement("option");
      opt.value = rec.checkpoint;
      opt.textContent = rec.checkpoint;
      sel.appendChild(opt);
    }
    if (rec.checkpoint) sel.value = rec.checkpoint;
    $("bridge-img-status").textContent = `Applied recipe: ${rec.id} (${rec.steps} steps)`;
  });

  $("bridge-inspect-vision-health").addEventListener("click", async () => {
    const out = $("bridge-discovery-json");
    out.textContent = `GET ${bridgeBase()}/v1/vision/health…`;
    try {
      const data = await fetchJsonWithTimeout(`${bridgeBase()}/v1/vision/health`, { headers: bridgeHeaders() });
      out.textContent = JSON.stringify(data, null, 2);
    } catch (err) {
      out.textContent = `Error: ${err?.message || err}`;
    }
  });

  $("bridge-inspect-archs").addEventListener("click", async () => {
    const out = $("bridge-discovery-json");
    out.textContent = `GET ${bridgeBase()}/v1/creative/architectures…`;
    try {
      const data = await fetchJsonWithTimeout(`${bridgeBase()}/v1/creative/architectures`, { headers: bridgeHeaders() });
      out.textContent = JSON.stringify(data, null, 2);
    } catch (err) {
      out.textContent = `Error: ${err?.message || err}`;
    }
  });

  $("bridge-inspect-recipes").addEventListener("click", async () => {
    const out = $("bridge-discovery-json");
    out.textContent = `GET ${bridgeBase()}/v1/creative/recipes…`;
    try {
      const data = await fetchJsonWithTimeout(`${bridgeBase()}/v1/creative/recipes`, { headers: bridgeHeaders() });
      out.textContent = JSON.stringify({ count: data.count, sample: (data.recipes || []).slice(0, 6) }, null, 2);
    } catch (err) {
      out.textContent = `Error: ${err?.message || err}`;
    }
  });

  $("bridge-smoke-sam3").addEventListener("click", async () => {
    const out = $("bridge-discovery-json");
    out.textContent = `POST ${bridgeBase()}/v1/vision/segment (SAM 3 synthetic "red ball")…`;
    try {
      const data = await fetchJsonWithTimeout(`${bridgeBase()}/v1/vision/segment`, {
        method: "POST",
        headers: bridgeHeaders(),
        body: JSON.stringify({ model: "sam3", image: "synthetic", prompt: "red ball", presence_thresh: 0.45 }),
      }, 15000);
      out.textContent = JSON.stringify(data, null, 2);
    } catch (err) {
      out.textContent = `Error: ${err?.message || err}`;
    }
  });

  $("bridge-send-chat").addEventListener("click", async () => {
    const prompt = $("bridge-chat-input").value.trim();
    if (!prompt) return;
    const log = $("bridge-chat-log");
    log.textContent = `> ${prompt}\n\nRunning on ${bridgeBase()}…`;
    $("bridge-send-chat").disabled = true;
    try {
      const data = await fetchJsonWithTimeout(`${bridgeBase()}/v1/chat/completions`, {
        method: "POST",
        headers: bridgeHeaders(),
        body: JSON.stringify({
          model: $("bridge-model").value.trim() || "default",
          messages: [{ role: "user", content: prompt }],
          max_tokens: Number($("bridge-max-tokens").value) || 512,
          stream: false,
        }),
      }, 60000);
      const reply = data?.choices?.[0]?.message?.content ?? JSON.stringify(data, null, 2);
      log.textContent = `> ${prompt}\n\n${reply}`;
    } catch (err) {
      log.textContent = `Error calling ${bridgeBase()}/v1/chat/completions:\n${err?.message || err}`;
    } finally {
      $("bridge-send-chat").disabled = false;
    }
  });

  $("bridge-gen-img").addEventListener("click", async () => {
    const prompt = $("bridge-img-prompt").value.trim();
    if (!prompt) return;
    const batch = Number($("bridge-img-batch").value) || 1;
    const div = Number($("bridge-img-div").value) || 0.35;
    const baseSeed = Number($("bridge-img-seed").value) || 0;
    const checkpoint = $("bridge-img-model").value;
    const status = $("bridge-img-status");
    const grid = $("bridge-img-grid");
    $("bridge-gen-img").disabled = true;
    status.textContent = `Generating ${batch} image(s) on local GPU…`;

    try {
      for (let i = 0; i < batch; i++) {
        const seed = baseSeed > 0 ? (baseSeed + i * 2654435761) >>> 0 : (crypto.getRandomValues(new Uint32Array(1))[0] & 0x7fffffff) || 1;
        const data = await fetchJsonWithTimeout(`${bridgeBase()}/v1/images/generations`, {
          method: "POST",
          headers: bridgeHeaders(),
          body: JSON.stringify({ prompt, checkpoint, seed, diversity: div, width: 1024, height: 1024 }),
        }, 120000);
        const rawUrl = data?.artifact_url || data?.data?.[0]?.url || "";
        const src = rawUrl
          ? (rawUrl.startsWith("http") ? rawUrl : `${bridgeBase()}${rawUrl}`)
          : data?.data?.[0]?.b64_json
            ? `data:image/png;base64,${data.data[0].b64_json}`
            : "";
        if (src) {
          const card = document.createElement("div");
          card.className = "creative-card";
          card.innerHTML = `<img src="${escHtml(src)}" alt="Generated frame"><div class="creative-card-meta">${escHtml(checkpoint)} · seed ${seed} · div ${div.toFixed(2)}</div>`;
          grid.prepend(card);
        }
      }
      status.textContent = `Completed ${batch} frame(s).`;
    } catch (err) {
      status.textContent = `Error: ${err?.message || err}`;
    } finally {
      $("bridge-gen-img").disabled = false;
    }
  });

  // Explicit opt-in auto-probe ONLY when ?endpoint=<url> query param is supplied
  const ep = new URLSearchParams(location.search).get("endpoint");
  if (ep) {
    $("bridge-url").value = ep;
    switchView("bridge");
    probeLocalBridge();
  }
}

// ── Boot & Event Wiring ──────────────────────────────────────────────────────
async function boot() {
  initNav();
  renderModelCards();
  initInspector();
  initBridge();
  await refreshCacheStats();

  // Probe browser WebGPU
  webGpuInfo = await probeWebGpu();
  const dot = $("gpu-dot");
  const pill = $("gpu-pill-text");
  if (webGpuInfo.supported) {
    dot.className = "sq-dot ok";
    const name = [webGpuInfo.vendor, webGpuInfo.architecture].filter(Boolean).join(" ") || "WebGPU Ready";
    pill.textContent = name.toUpperCase();
  } else {
    dot.className = "sq-dot warn";
    pill.textContent = "NO WEBGPU";
    showNotice(webGpuInfo.reason, "warn");
  }

  // Controls
  $("load-model-btn").addEventListener("click", () => loadSelectedModel());
  $("unload-model-btn").addEventListener("click", () => unloadModel());
  $("chat-notice-close").addEventListener("click", hideNotice);

  $("use-custom-url-btn").addEventListener("click", () => selectCustomUrl($("custom-url-input").value));
  $("gguf-file-input").addEventListener("change", (ev) => selectLocalFile(Array.from(ev.target.files || [])));

  const dz = $("gguf-dropzone");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    const fl = Array.from(e.dataTransfer?.files || []);
    if (fl.length) selectLocalFile(fl);
  });

  $("ctx-select").addEventListener("change", (e) => {
    $("ctx-readout").textContent = e.target.value;
    if (!session.loaded) updateTelemetry({ kv: `0 / ${e.target.value}` });
  });
  $("max-tok-select").addEventListener("change", (e) => {
    $("max-tok-readout").textContent = e.target.value;
  });

  $("temp-slider").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    $("temp-val").textContent = v.toFixed(2);
    $("mode-indicator").textContent = v > 0 ? "SAMPLED" : "GREEDY";
  });
  $("topp-slider").addEventListener("input", (e) => {
    $("topp-val").textContent = Number(e.target.value).toFixed(2);
  });

  $("clear-cache-btn").addEventListener("click", async () => {
    await clearOpfsCache();
    await refreshCacheStats();
    showNotice("Cleared local OPFS weight cache.", "ok");
  });

  $("send-btn").addEventListener("click", () => sendPrompt());
  $("stop-gen-btn").addEventListener("click", () => { if (genAbort) genAbort.abort(); });
  $("reset-chat-btn").addEventListener("click", () => resetChat());

  const input = $("chat-input");
  input.addEventListener("input", () => autoResizeTextarea(input));
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendPrompt();
    } else if (e.key === "Escape" && genAbort) {
      genAbort.abort();
    }
  });

  document.querySelectorAll(".starter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const prompt = btn.dataset.prompt;
      if (prompt) sendPrompt(prompt);
    });
  });
}

boot();
