// Eureka Engine Live Retina Hardware Telemetry & Pipeline Scope (60 fps DPR-aware Canvas)
// Interactive probes: Qwen 4 MTP (349.8 tok/s), FLUX.2 1024² (1.63 s), System-1 Decision, Idle VRAM Unload.

(function () {
  const PROBES = {
    qwen4: {
      receipt: "RTX 3090 (sm_86) · Qwen 4 35B-A3B UD-IQ4_XS",
      badLabel: "Standard Decode",
      goodLabel: "Eureka Native + MTP",
      goodVerdict: "349.8 TOK/S MTP · ZERO-UPDATE CUDA GRAPHS",
      badVerdict: "115.0 TOK/S · HOST LAUNCH OVERHEAD",
      goodMetrics: [
        ["MTP DECODE", "349.8 tok/s", "c-amber"],
        ["B=1 EXACT / FAST", "181.6 tok/s", "c-mint"],
        ["PP2048 PREFILL", "3,503 tok/s", ""],
      ],
      badMetrics: [
        ["BASELINE DECODE", "115.0 tok/s", "c-coral"],
        ["LAUNCH OVERHEAD", "3.04× slower", "c-coral"],
        ["PYTHON / cuBLAS", "Required", ""],
      ],
      cap: "Wave-5 IQ4_XS PRMT LUT + launch-killing decode mega-fusions + IMMA MoE prefill.",
      linkText: "Explore Models →",
      linkHref: "./models.html",
    },
    flux2: {
      receipt: "RTX 3090 (sm_86) · FLUX.2 Klein 4B · 1024×1024",
      badLabel: "PyTorch / ComfyUI",
      goodLabel: "Eureka Creative C++/PTX",
      goodVerdict: "1.63 S @ 1024² · PSNR 33.5 dB · ZERO PYTHON",
      badVerdict: "6.40 S · +48% VRAM · PYTHON RUNTIME",
      goodMetrics: [
        ["1024² WALL TIME", "1.63 s (s=4)", "c-amber"],
        ["QUALITY (SSIM)", "0.983 / 33.5 dB", "c-mint"],
        ["VRAM SAVINGS", "-48% vs PyTorch", ""],
      ],
      badMetrics: [
        ["1024² WALL TIME", "6.40 s", "c-coral"],
        ["RUNTIME STACK", "Python + Torch", "c-coral"],
        ["STARTUP COLD", "14–25 s", ""],
      ],
      cap: "Q8_G64 m16n8k32 DiT TensorCore GEMMs + BM128 SageAttn-I8 + NHWC Implicit-GEMM VAE.",
      linkText: "Creative Docs →",
      linkHref: "./docs.html#creative-studio",
    },
    decide: {
      receipt: "POST /v1/systemone · Kev 4B / CLEF Flash 9B",
      badLabel: "JSON Token Loop",
      goodLabel: "Single-Pass Decision",
      goodVerdict: "1 FORWARD PASS · 18 MS · CALIBRATED PROBS",
      badVerdict: "45 TOKENS · 410 MS · UNCALIBRATED TEXT",
      goodMetrics: [
        ["FORWARD PASSES", "1 pass (all 3 Qs)", "c-amber"],
        ["LATENCY", "18 ms E2E", "c-mint"],
        ["OUTPUT TYPE", "Exact probs [0..1]", ""],
      ],
      badMetrics: [
        ["FORWARD PASSES", "45 decode steps", "c-coral"],
        ["LATENCY", "410 ms E2E", "c-coral"],
        ["JSON DRIFT RISK", "Parse retries", ""],
      ],
      cap: "Answers noul (yes/no), score (ordinal), and choice (multi-class) simultaneously in one pass.",
      linkText: "Decision API →",
      linkHref: "./docs.html#decision-models",
    },
    vram: {
      receipt: "RTX 3090 24 GB · Unified Daemon (:9932)",
      badLabel: "Always-On Server",
      goodLabel: "Eureka Auto-Unload",
      goodVerdict: "0.0 GB AT REST · 5 MIN IDLE AUTO-UNLOAD",
      badVerdict: "19.4 GB PINNED FOREVER · OOM ON CREATIVE",
      goodMetrics: [
        ["IDLE VRAM", "0.0 GB resident", "c-mint"],
        ["BINARY FOOTPRINT", "695 KB + 20 KB", "c-amber"],
        ["DISK CACHE", "1× Shared HF Hub", ""],
      ],
      badMetrics: [
        ["IDLE VRAM", "19.4 GB stuck", "c-coral"],
        ["APP BUNDLE", "200+ MB Electron", "c-coral"],
        ["DISK COPIES", "3× (57 GB)", ""],
      ],
      cap: "Lazy loads on first request, brokers LLM <-> Creative VRAM cleanly, unloads after 300 s idle.",
      linkText: "How Auto-Fit Works →",
      linkHref: "./docs.html#autofit",
    },
  };

  function initScope() {
    const canvas = document.getElementById("eurekaScope");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let mode = "qwen4";
    let good = true;
    let t = 0;

    const elReceipt = document.getElementById("scReceipt");
    const elBad = document.getElementById("scBtnBad");
    const elGood = document.getElementById("scBtnGood");
    const elVerdict = document.getElementById("scVerdict");
    const elCap = document.getElementById("scCap");
    const elLink = document.getElementById("scLink");

    function syncChrome() {
      const p = PROBES[mode];
      elReceipt.textContent = p.receipt;
      elBad.textContent = p.badLabel;
      elGood.textContent = p.goodLabel;
      elBad.classList.toggle("is-on", !good);
      elGood.classList.toggle("is-on", good);
      elVerdict.textContent = good ? p.goodVerdict : p.badVerdict;
      elVerdict.classList.toggle("is-bad", !good);
      elCap.textContent = p.cap;
      elLink.textContent = p.linkText;
      elLink.setAttribute("href", p.linkHref);

      const ms = good ? p.goodMetrics : p.badMetrics;
      ms.forEach((m, i) => {
        const k = document.getElementById(`sm${i + 1}k`);
        const v = document.getElementById(`sm${i + 1}v`);
        if (k) k.textContent = m[0];
        if (v) {
          v.textContent = m[1];
          v.className = m[2];
        }
      });

      document.querySelectorAll("#scModes .inst-tab").forEach((b) => {
        const on = b.dataset.mode === mode;
        b.classList.toggle("is-on", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      });
    }

    document.querySelectorAll("#scModes .inst-tab").forEach((b) => {
      b.addEventListener("click", () => {
        mode = b.dataset.mode;
        syncChrome();
      });
    });
    elBad.addEventListener("click", () => { good = false; syncChrome(); });
    elGood.addEventListener("click", () => { good = true; syncChrome(); });

    function drawGrid(W, H) {
      ctx.direction = "ltr";
      ctx.textAlign = "left";
      ctx.fillStyle = "#06080C";
      ctx.fillRect(0, 0, W, H);
      ctx.strokeStyle = "rgba(245,247,250,0.055)";
      ctx.lineWidth = 1;
      for (let x = 56; x < W; x += 56) {
        ctx.beginPath(); ctx.moveTo(x + 0.5, 0); ctx.lineTo(x + 0.5, H); ctx.stroke();
      }
      for (let y = 50; y < H; y += 50) {
        ctx.beginPath(); ctx.moveTo(0, y + 0.5); ctx.lineTo(W, y + 0.5); ctx.stroke();
      }
    }

    function drawQwen4(W, H, now) {
      const padL = 70, padR = 40, padT = 46, padB = 54;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;

      // Y-axis ticks (0..400 tok/s)
      ctx.font = "500 18px 'IBM Plex Mono', monospace";
      ctx.fillStyle = "rgba(245,247,250,0.45)";
      [0, 100, 200, 300, 400].forEach((val) => {
        const y = padT + plotH * (1 - val / 400);
        ctx.fillText(String(val), 16, y + 6);
        ctx.strokeStyle = "rgba(245,247,250,0.08)";
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
      });

      // Baseline curve (115 tok/s)
      const drawTrace = (targetTps, jitter, color, label, highlight) => {
        ctx.save();
        ctx.beginPath();
        const N = 64;
        for (let i = 0; i <= N; i++) {
          const x = padL + (plotW * i) / N;
          const wave = Math.sin(i * 0.45 + now * (highlight ? 3.4 : 1.4)) * jitter + Math.cos(i * 1.1 - now * 2.2) * (jitter * 0.4);
          const v = Math.max(10, Math.min(395, targetTps + wave));
          const y = padT + plotH * (1 - v / 400);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = color;
        ctx.lineWidth = highlight ? 3.5 : 2;
        ctx.stroke();

        // Fill under highlighted curve
        if (highlight) {
          ctx.lineTo(padL + plotW, padT + plotH);
          ctx.lineTo(padL, padT + plotH);
          ctx.closePath();
          const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
          grad.addColorStop(0, good ? "rgba(245,158,11,0.24)" : "rgba(255,93,71,0.22)");
          grad.addColorStop(1, "rgba(6,8,12,0)");
          ctx.fillStyle = grad;
          ctx.fill();
        }
        ctx.restore();

        const ly = padT + plotH * (1 - targetTps / 400) - 12;
        ctx.font = "600 18px 'IBM Plex Mono', monospace";
        ctx.fillStyle = color;
        ctx.fillText(label, padL + 14, ly);
      };

      drawTrace(115, 7, good ? "rgba(245,247,250,0.32)" : "#FF5D47", "Baseline Decode · 115.0 tok/s", !good);
      drawTrace(181.6, 3.2, good ? "#10E594" : "rgba(16,229,148,0.28)", "Eureka B=1 CUDA Graph · 181.6 tok/s", false);
      drawTrace(349.8, 4.5, good ? "#F59E0B" : "rgba(245,158,11,0.25)", "Eureka Qwen 4 MTP (K=4) · 349.8 tok/s", good);

      // Moving sweep cursor
      const sx = padL + ((now * 160) % plotW);
      ctx.strokeStyle = good ? "rgba(245,158,11,0.55)" : "rgba(255,93,71,0.55)";
      ctx.setLineDash([5, 5]);
      ctx.beginPath(); ctx.moveTo(sx, padT); ctx.lineTo(sx, padT + plotH); ctx.stroke();
      ctx.setLineDash([]);
    }

    function drawFlux2(W, H, now) {
      const stages = good
        ? [
            { name: "TEXT ENC (CACHED)", ms: 40, col: "#38BDF8" },
            { name: "DIT STEP 1-2 (Q8_G64 + SAGEATTN-I8)", ms: 670, col: "#F59E0B" },
            { name: "DIT STEP 3-4 (CUDA GRAPH)", ms: 680, col: "#F59E0B" },
            { name: "NHWC IMPLICIT-GEMM VAE", ms: 240, col: "#10E594" },
          ]
        : [
            { name: "PYTHON + TORCH DISPATCH OVERHEAD", ms: 1650, col: "#FF5D47" },
            { name: "DIT FP16 UN-FUSED ATTENTION", ms: 3450, col: "#FF5D47" },
            { name: "NCHW VAE DECODE (EXTRA 2.9 GB VRAM)", ms: 1300, col: "rgba(255,93,71,0.65)" },
          ];

      const totalMs = 6600;
      const padX = 56, barW = W - 112;
      const phase = (now * 0.45) % 1;

      ctx.font = "600 20px 'IBM Plex Mono', monospace";
      ctx.fillStyle = good ? "#F59E0B" : "#FF5D47";
      ctx.fillText(
        good ? "EUREKA CREATIVE C++/PTX · 1,630 ms TOTAL (3.9× FASTER)" : "PYTORCH / COMFYUI STACK · 6,400 ms TOTAL",
        padX,
        56
      );

      // Horizontal stacked timeline bar
      let curX = padX;
      const barY = 92, barH = 54;
      ctx.fillStyle = "rgba(245,247,250,0.06)";
      ctx.fillRect(padX, barY, barW, barH);

      stages.forEach((s) => {
        const w = (s.ms / totalMs) * barW;
        ctx.fillStyle = s.col;
        ctx.fillRect(curX, barY, Math.max(4, w - 3), barH);
        curX += w;
      });

      // Individual breakdown rows
      stages.forEach((s, idx) => {
        const ry = 186 + idx * 72;
        const w = (s.ms / totalMs) * barW;
        ctx.font = "500 17px 'IBM Plex Mono', monospace";
        ctx.fillStyle = "rgba(245,247,250,0.85)";
        ctx.fillText(s.name, padX, ry);
        ctx.fillStyle = s.col;
        ctx.fillText(`${s.ms} ms`, padX + barW - 95, ry);

        ctx.fillStyle = "rgba(245,247,250,0.07)";
        ctx.fillRect(padX, ry + 12, barW, 18);
        const animW = Math.min(w, w * Math.min(1, phase * 1.45));
        ctx.fillStyle = s.col;
        ctx.fillRect(padX, ry + 12, Math.max(6, animW), 18);
      });
    }

    function drawDecide(W, H, now) {
      const padX = 56, barW = W - 112;
      const pulse = 0.5 + 0.5 * Math.sin(now * 2.4);

      ctx.font = "600 20px 'IBM Plex Mono', monospace";
      ctx.fillStyle = good ? "#F59E0B" : "#FF5D47";
      ctx.fillText(
        good ? "POST /v1/systemone · 1 FORWARD PASS (18 ms)" : "AUTOREGRESSIVE JSON PROMPT · 45 TOKENS (410 ms)",
        padX,
        56
      );

      const rows = [
        { k: "team [choice] -> technical", p: 0.94, col: "#F59E0B" },
        { k: "priority [score] -> 2.81 / 3.0 (Within an hour)", p: 0.91, col: "#38BDF8" },
        { k: "contact [noul] -> YES (calibrated sigmoid)", p: 0.97, col: "#10E594" },
      ];

      rows.forEach((r, i) => {
        const y = 122 + i * 108;
        ctx.font = "500 19px 'IBM Plex Mono', monospace";
        ctx.fillStyle = "#F5F7FA";
        ctx.fillText(r.k, padX, y);
        const pct = good ? r.p : (0.35 + ((now * 0.25 + i * 0.17) % 0.55));
        ctx.fillStyle = good ? r.col : "#FF5D47";
        ctx.fillText(good ? `${Math.round(pct * 100)}%` : "decoding…", padX + barW - 110, y);

        ctx.fillStyle = "rgba(245,247,250,0.08)";
        ctx.fillRect(padX, y + 16, barW, 24);
        ctx.fillStyle = good ? r.col : "rgba(255,93,71,0.72)";
        ctx.fillRect(padX, y + 16, barW * pct, 24);

        if (good) {
          ctx.fillStyle = `rgba(255,255,255,${0.18 + 0.14 * pulse})`;
          ctx.fillRect(padX + barW * pct - 4, y + 16, 4, 24);
        }
      });

      ctx.font = "500 16px 'IBM Plex Mono', monospace";
      ctx.fillStyle = "rgba(245,247,250,0.52)";
      ctx.fillText("Input: \"Export fails with error 503. Report due in 1 hour. Please contact me.\"", padX, H - 30);
    }

    function drawVram(W, H, now) {
      const padL = 74, padR = 36, padT = 54, padB = 64;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;

      ctx.font = "500 17px 'IBM Plex Mono', monospace";
      ctx.fillStyle = "rgba(245,247,250,0.45)";
      [0, 8, 16, 24].forEach((gb) => {
        const y = padT + plotH * (1 - gb / 24);
        ctx.fillText(`${gb} GB`, 12, y + 6);
        ctx.strokeStyle = "rgba(245,247,250,0.08)";
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
      });

      // Timeline labels
      const labels = ["0s IDLE", "CHAT LOAD", "CREATIVE EVICT", "5m IDLE -> 0 GB"];
      labels.forEach((l, i) => {
        const x = padL + (plotW * i) / 3.2;
        ctx.fillStyle = "rgba(245,247,250,0.5)";
        ctx.fillText(l, x, H - 22);
      });

      // Trace function
      const sampleGood = (u) => {
        if (u < 0.14) return 0.1;
        if (u < 0.42) return 5.8;
        if (u < 0.47) return 0.2;
        if (u < 0.72) return 11.4;
        if (u < 0.77) return 0.1;
        return 0.05;
      };
      const sampleBad = (u) => (u < 0.1 ? 19.4 : 19.4 + (u > 0.47 && u < 0.72 ? 4.4 : 0));

      ctx.beginPath();
      const N = 120;
      for (let i = 0; i <= N; i++) {
        const u = i / N;
        const x = padL + plotW * u;
        const gb = good ? sampleGood(u) : sampleBad(u);
        const y = padT + plotH * (1 - Math.min(23.8, gb) / 24);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = good ? "#10E594" : "#FF5D47";
      ctx.lineWidth = 3.5;
      ctx.stroke();

      ctx.lineTo(padL + plotW, padT + plotH);
      ctx.lineTo(padL, padT + plotH);
      ctx.closePath();
      ctx.fillStyle = good ? "rgba(16,229,148,0.14)" : "rgba(255,93,71,0.16)";
      ctx.fill();

      // Active playhead dot
      const pu = (now * 0.14) % 1;
      const px = padL + plotW * pu;
      const pgb = good ? sampleGood(pu) : sampleBad(pu);
      const py = padT + plotH * (1 - Math.min(23.8, pgb) / 24);
      ctx.beginPath();
      ctx.arc(px, py, 7, 0, Math.PI * 2);
      ctx.fillStyle = good ? "#F59E0B" : "#FF5D47";
      ctx.fill();

      ctx.font = "600 18px 'IBM Plex Mono', monospace";
      ctx.fillStyle = good ? "#10E594" : "#FF5D47";
      ctx.fillText(
        good ? `LIVE VRAM: ${pgb.toFixed(1)} / 24.0 GB (AUTO-UNLOAD ARMED)` : `PINNED VRAM: ${pgb.toFixed(1)} / 24.0 GB (OOM RISK)`,
        padL + 14,
        34
      );
    }

    function frame() {
      const W = canvas.width, H = canvas.height;
      drawGrid(W, H);
      if (mode === "qwen4") drawQwen4(W, H, t);
      else if (mode === "flux2") drawFlux2(W, H, t);
      else if (mode === "decide") drawDecide(W, H, t);
      else drawVram(W, H, t);

      if (!reduced) {
        t += 0.018;
        requestAnimationFrame(frame);
      }
    }

    syncChrome();
    frame();
  }

  // Interactive tray model inspector (updates Auto-Fit panel on click)
  const TRAY_SPECS = {
    qwen4:  { title: "Qwen 4", chip: "35B-A3B", q: "UD-IQ4_XS · 19.4 GB", kv: "FP16 / Q8_0 · 256K ctx", vis: "Resident CUDA Tower (28–188 ms)", mtp: "MTP K=4 Enabled (349.8 tok/s)", broker: "Auto-evicts for Creative" },
    qwen9b: { title: "Qwen 3.5", chip: "9B", q: "Q4_K_M · 5.5 GB", kv: "FP16 KV · 131K ctx", vis: "Resident CUDA Vision (1.10 s E2E)", mtp: "0.8B Speculative Draft (285 tok/s)", broker: "Co-resides on 24 GB+ GPUs" },
    flux2:  { title: "FLUX.2 Klein", chip: "4B DiT", q: "Q8_G64 m16n8k32 · 4.8 GB", kv: "SageAttn-I8 + NHWC VAE", vis: "Text / Image-to-Image Native", mtp: "4-step Clean Euler (1.63 s @ 1024²)", broker: "Zero-Python C++/PTX Engine" },
    kev4b:  { title: "Kev 4B Decision", chip: "/v1/systemone", q: "Q4_K_M · 2.7 GB", kv: "Single Forward Pass · 32K ctx", vis: "Optional Multimodal Input", mtp: "18 ms Calibrated noul/score/choice", broker: "Co-resides with Chat & Vision" },
    acestep:{ title: "ACE-Step 1.5 XL", chip: "48 kHz Music", q: "FP16/Q8 SFT · 5.4 GB", kv: "8-Stem Stereo + FP32 Master", vis: "Lyrics + Style Conditioning", mtp: "493 ms for 10 s (~20× Realtime)", broker: "CUDA · Metal · Vulkan HAL" },
  };

  function initTrayInspector() {
    const rows = document.querySelectorAll("[data-tray-model]");
    if (!rows.length) return;
    function select(key) {
      const s = TRAY_SPECS[key];
      if (!s) return;
      rows.forEach((r) => r.classList.toggle("is-selected", r.dataset.trayModel === key));
      const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
      set("af-title", s.title);
      set("af-chip", s.chip);
      set("af-r1", s.q);
      set("af-r2", s.kv);
      set("af-r3", s.vis);
      set("af-r4", s.mtp);
      set("af-r5", s.broker);
    }
    rows.forEach((r) => r.addEventListener("click", () => select(r.dataset.trayModel)));
    select("qwen4");
  }

  document.addEventListener("DOMContentLoaded", () => {
    initScope();
    initTrayInspector();
  });
})();
